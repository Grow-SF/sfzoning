import numpy as np
import cv2
import pytest

from sfzmaps import llm, reading
from sfzmaps.reading import Box, Label, PageInfo, _Labels


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(reading.config, "VISION_CONCURRENCY", 1)  # call-order-dependent fakes
    llm.CallCounter.reset()


T = dict(tile=1568, overlap=160)  # geometry these tests were written for


class Fake:
    def __init__(self, fn):
        self.fn, self.shapes, self.calls = fn, [], 0

    def call(self, png, prompt, schema):
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
        self.shapes.append(img.shape[:2])
        self.calls += 1
        return self.fn(img, prompt, schema, self.calls)


def page(tmp_path, w, h, ink=lambda a: None):
    a = np.full((h, w), 255, np.uint8)
    ink(a)
    p = tmp_path / "p.png"
    cv2.imwrite(str(p), a)
    return p


def lab(x, y, text="26", conf=0.9, kind="block_number"):
    return Label(kind=kind, text=text, x=x, y=y, confidence=conf)


def full_ink(a):
    a[::20, :] = 0
    a[:, ::20] = 0


def test_read_labels_offsets_tile_coords(tmp_path):
    p = page(tmp_path, 3600, 400, full_ink)  # scale .5 -> two tile columns
    seen = []

    def fn(img, prompt, schema, n):
        seen.append(n)
        return _Labels(labels=[lab(10, 10, f"t{n}")])

    out = reading.read_labels(p, scale=0.5, client=Fake(fn), **T)
    col1 = [l for l in out if l.text == "t2"][0]
    assert (col1.x, col1.y) == (round((10 + 1568 - 160) / 0.5), 20)
    assert [l.text for l in out if l.text == "t1"][0] and \
        [l for l in out if l.text == "t1"][0].x == 20


def test_read_labels_dedupes_overlap(tmp_path):
    p = page(tmp_path, 3600, 400, full_ink)  # tiles at x0=0 and 1408 (scaled)
    # same physical label seen from both tiles: scaled x 1450 in tile0, 42 in tile1
    def fn(img, prompt, schema, n):
        return _Labels(labels=[lab(1450, 50) if n == 1 else lab(42, 50)])

    out = reading.read_labels(p, scale=0.5, client=Fake(fn), **T)
    assert len(out) == 1


def test_blank_tiles_not_sent(tmp_path):
    def corner(a):
        a[:300, :300] = 0
    p = page(tmp_path, 4000, 4000, corner)
    c = Fake(lambda *a: _Labels(labels=[]))
    reading.read_labels(p, scale=1.0, client=c, **T)
    assert c.calls == 1  # only the tile touching the top-left corner


def sent(p, skip):
    llm.CallCounter.reset()
    reading.read_labels(p, scale=0.5, skip=skip, client=Fake(lambda *a: _Labels(labels=[])), **T)
    return llm.CallCounter.live + llm.CallCounter.hits


def test_masked_tiles_not_sent(tmp_path):
    p = page(tmp_path, 3600, 400, full_ink)  # scaled tiles cover full-res x 0..3136 and 2816..3600
    skip = np.zeros((400, 3600), bool)
    assert sent(p, skip) == 2
    skip[:, :2000] = True
    assert sent(p, skip) == 2  # left tile still has unmasked pixels
    skip[:, :3200] = True
    assert sent(p, skip) == 1  # left tile fully masked
    skip[:, :] = True
    assert sent(p, skip) == 0


def test_classify_thumbnail_max_1024(tmp_path):
    p = page(tmp_path, 4000, 2000, full_ink)
    c = Fake(lambda *a: PageInfo(kind="map", sheet_number="7",
                                 mask_boxes=[Box(x0=0, y0=0, x1=512, y1=256)]))
    info = reading.classify_page(p, client=c)
    assert max(c.shapes[0]) <= 1024
    assert info.mask_boxes == [Box(x0=0, y0=0, x1=2000, y1=1000)]


def test_frame_outside_reads_cut_and_checks_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(reading.config, "DATA_DIR", tmp_path / "data")
    out = np.zeros((200, 300), np.uint8)
    out[20:60, 10:50] = 255
    f = tmp_path / "data" / "frame" / "1960" / "s1" / "outside.png"
    f.parent.mkdir(parents=True)
    cv2.imwrite(str(f), out)
    m = reading.frame_outside("1960", "s1", (200, 300))
    assert m[30, 20] and not m[100, 200]
    with pytest.raises(ValueError, match="expected"):
        reading.frame_outside("1960", "s1", (201, 300))
    with pytest.raises(FileNotFoundError, match="sfzmaps build frame"):
        reading.frame_outside("1960", "missing")


def test_calibrate_picks_smallest_adequate_scale(tmp_path):
    p = page(tmp_path, 700, 700, full_ink)  # single tile at every scale
    truth = [(50 + 60 * i, 100 + 50 * i) for i in range(10)]

    def fn(img, prompt, schema, n):
        s = img.shape[0] / 700
        keep = 8 if abs(s - 0.4) < 0.01 or abs(s - 0.33) < 0.01 else 10
        return _Labels(labels=[lab(round(x * s), round(y * s), str(i))
                               for i, (x, y) in enumerate(truth[:keep])])

    rep = {}
    assert reading.calibrate_scale(p, client=Fake(fn), report=rep) == 0.5
    assert rep[0.4] == 0.8


def test_label_scale_persisted_and_fallbacks(tmp_path, monkeypatch):
    from sfzmaps import config
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    assert config.label_scale("1948") == 0.5  # missing file
    config.save_label_scale("1948", 0.4)
    config.save_label_scale("1921", 0.6)  # merges
    assert config.label_scale("1948") == 0.4 and config.label_scale("1921") == 0.6
    assert config.label_scale("1960") == 0.5
    config._scale_file().write_text("{not json")
    assert config.label_scale("1948") == 0.5  # corrupt file
    assert not list((tmp_path / "work").glob("*.tmp"))


def test_out_of_bounds_labels_dropped(tmp_path):
    p = page(tmp_path, 1000, 1000, full_ink)  # scale 1.0 -> one 1000x1000 tile
    c = Fake(lambda *a: _Labels(labels=[lab(500, 500, "ok"), lab(1500, 10, "far"),
                                        lab(-5, 10, "neg")]))
    out = reading.read_labels(p, scale=1.0, client=c, **T)
    assert [l.text for l in out] == ["ok"]


def test_prompt_states_image_size(tmp_path):
    p = page(tmp_path, 1000, 600, full_ink)
    seen = []
    c = Fake(lambda img, prompt, s, n: (seen.append(prompt), _Labels(labels=[]))[1])
    reading.read_labels(p, scale=1.0, client=c, **T)
    assert "1000 pixels wide and 600 pixels high" in seen[0]
    assert "Claude" not in reading.LABEL_PROMPT + reading.CLASSIFY_PROMPT


def test_concurrent_read_matches_sequential(tmp_path, monkeypatch):
    import random
    import time
    from sfzmaps import config

    p = page(tmp_path, 3600, 1800, full_ink)

    def fn(img, prompt, schema, n):
        time.sleep(random.random() * 0.02)
        h, w = img.shape[:2]
        # deterministic from tile content, not call order
        k = int(img.sum()) % 97
        return _Labels(labels=[lab(10 + k % 50, 10 + k % 30, f"b{k}"), lab(w // 2, h // 2, f"c{w}x{h}")])

    monkeypatch.setattr(config, "VISION_CONCURRENCY", 1)
    seq = reading.read_labels(p, scale=0.5, client=Fake(fn), **T)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache2")
    monkeypatch.setattr(config, "VISION_CONCURRENCY", 8)
    par = reading.read_labels(p, scale=0.5, client=Fake(fn), **T)
    assert seq == par and len(seq) > 2
