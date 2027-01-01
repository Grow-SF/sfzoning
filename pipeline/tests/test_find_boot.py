"""Tests for Pass-1 bootstrap pipeline (`sfzmaps.find.boot`): single model load, throwaway artifact cleanup,
ground deduplication across shared lot tables, and `write_rasters=False` placement."""
from __future__ import annotations

import numpy as np

from place_synthetic import plus_mask
from sfzmaps.find import boot, data as find_data, lotlabels, pages, read, wholesheet
from sfzmaps.place import streets, warp

SIZE = 201
STREET_PX = 14


def test_run_boot_labels_loads_model_once_dedups_grounds_and_cleans_throwaways(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    boot_root = data_root / "find" / "boot"
    model_path = data_root / "find" / "runs" / "boot" / "model.pt"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"boot-weights")

    # Pre-seed stale throwaway heatmaps and crossings (simulating DVC persist: true from an older build).
    stale_heat = boot_root / "find" / "runs" / "boot" / "sheets" / "s1" / "a.npz"
    stale_heat.parent.mkdir(parents=True)
    stale_heat.write_bytes(b"stale-heatmap")
    stale_street = boot_root / "streets" / "stale_series" / "old.npz"
    stale_street.parent.mkdir(parents=True)
    stale_street.write_bytes(b"stale-crossings")

    cut = tmp_path / "outside.png"
    cut.write_bytes(b"cut")

    # Two series sharing `"table"` lots + one non-train series.
    sources_csv = tmp_path / "label_sources.csv"
    sources_csv.write_text("series,era,lots\ns_tab1,lined-1bit,table\ns_tab2,lined-1bit,table\ns_other,hatched-grey,\n")
    monkeypatch.setattr(pages, "SOURCES", sources_csv)
    monkeypatch.setattr(pages, "OUT", data_root / "find")
    monkeypatch.setattr(find_data, "BOOT_SERIES", ("s_other", "s_tab1", "s_tab2"))
    monkeypatch.setattr(find_data, "TRAIN_SHEETS", (("s_tab1", "p1"), ("s_tab2", "p2")))
    monkeypatch.setattr(streets, "series_sheets", lambda s: ["p1"] if s != "s_tab2" else ["p2"])
    monkeypatch.setattr(streets, "frame_cut_path", lambda s, sh: cut)
    monkeypatch.setattr(wholesheet, "check", lambda sid: None)

    net_loads = 0

    def fake_network(path):
        nonlocal net_loads
        net_loads += 1
        return "fake-net"

    monkeypatch.setattr(streets, "_network", fake_network)

    def fake_predict(net, sid, device, *, lum=None, keep=None):
        assert net == "fake-net"
        street = plus_mask(SIZE, (100, 100), STREET_PX).astype(np.float32)
        return read.levels(np.stack([street, np.zeros_like(street)])), 0.0

    monkeypatch.setattr(wholesheet, "predict_sheet", fake_predict)

    placed_calls: list[tuple[str, bool]] = []

    def fake_place(series, *, out_root, streets_root, write_rasters=True):
        # Crossings must exist while place_series runs!
        sh = "p2" if series == "s_tab2" else "p1"
        assert (Path_s := streets_root / series / f"{sh}.npz").is_file(), f"missing {Path_s}"
        placed_calls.append((series, write_rasters))
        (out_root / "warp" / series / sh).mkdir(parents=True, exist_ok=True)
        (out_root / "warp" / series / sh / "transform.json").write_text("{}")
        return {"series": series}

    monkeypatch.setattr(warp, "place_series", fake_place)

    ground_builds: list[str] = []

    def fake_make_ground(series):
        ground_builds.append(series)
        g = lotlabels.Ground(
            lot=np.zeros((2, 2), np.int32),
            block=np.zeros((2, 2), bool),
            street=np.zeros((2, 2), np.uint8),
            weight=np.zeros((2, 2), np.float16),
            unlabelled=np.zeros((2, 2), bool),
            unlabelled_ids=(),
        )
        lotlabels.write_ground(series, g)
        return g

    monkeypatch.setattr(lotlabels, "make_ground", fake_make_ground)

    label_calls: list[tuple[tuple[str, str], str, bool]] = []

    class _FakeCuts:
        weight = np.ones(3, np.float32)

    def fake_sheet_labels(sid, which="warp", *, ground_data=None):
        label_calls.append((sid, which, ground_data is not None))
        return {"sigma": 1.25, "cuts": _FakeCuts()}

    monkeypatch.setattr(lotlabels, "sheet_labels", fake_sheet_labels)

    boot.run_boot_labels(device="cpu", root=data_root)

    # Model loaded exactly once across all 3 series.
    assert net_loads == 1
    # Every series placed with write_rasters=False.
    assert {s for s, _ in placed_calls} == {"s_other", "s_tab1", "s_tab2"}
    assert all(wr is False for _, wr in placed_calls)
    # Shared `"table"` lot source built once, copied to sibling.
    assert len(ground_builds) == 1
    assert lotlabels.grid_path("s_tab1").read_bytes() == lotlabels.grid_path("s_tab2").read_bytes()
    # Both TRAIN_SHEETS received prebuilt in-memory ground_data.
    assert sorted(label_calls) == [(("s_tab1", "p1"), "boot", True), (("s_tab2", "p2"), "boot", True)]
    # Throwaway boot/find and boot/streets trees removed completely; boot/warp preserved.
    assert not (boot_root / "find").exists()
    assert not (boot_root / "streets").exists()
    assert (boot_root / "warp" / "s_other" / "p1" / "transform.json").is_file()
    assert (boot_root / "warp" / "s_tab1" / "p1" / "transform.json").is_file()
    assert (boot_root / "warp" / "s_tab2" / "p2" / "transform.json").is_file()


def test_run_boot_labels_refuses_missing_sheet_before_loading_model_or_touching_stale(tmp_path, monkeypatch):
    import pytest

    data_root = tmp_path / "data"
    boot_root = data_root / "find" / "boot"
    model_path = data_root / "find" / "runs" / "boot" / "model.pt"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"boot-weights")
    stale = boot_root / "find" / "stale.npz"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"keep-on-refusal")

    monkeypatch.setattr(find_data, "BOOT_SERIES", ("s1",))
    monkeypatch.setattr(find_data, "TRAIN_SHEETS", (("s1", "p1"),))
    monkeypatch.setattr(streets, "series_sheets", lambda s: ["p1"])
    monkeypatch.setattr(wholesheet, "check", lambda sid: f"{sid[0]}/{sid[1]}: no frame cut")
    monkeypatch.setattr(streets, "_network", lambda p: (_ for _ in ()).throw(AssertionError("loaded model")))

    with pytest.raises(ValueError, match="s1/p1: no frame cut"):
        boot.run_boot_labels(device="cpu", root=data_root)
    assert stale.is_file()


def test_run_boot_labels_tears_down_cleanly_when_gpu_fails_mid_flight(tmp_path, monkeypatch):
    import threading
    import time
    import pytest

    data_root = tmp_path / "data"
    model_path = data_root / "find" / "runs" / "boot" / "model.pt"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"boot-weights")
    cut = tmp_path / "outside.png"
    cut.write_bytes(b"cut")
    sources_csv = tmp_path / "label_sources.csv"
    sources_csv.write_text("series,era,lots\ns_train,lined-1bit,table\ns_fail,hatched-grey,\n")
    monkeypatch.setattr(pages, "SOURCES", sources_csv)
    monkeypatch.setattr(pages, "OUT", data_root / "find")
    monkeypatch.setattr(find_data, "BOOT_SERIES", ("s_train", "s_fail"))
    monkeypatch.setattr(find_data, "TRAIN_SHEETS", (("s_train", "p1"),))
    monkeypatch.setattr(streets, "series_sheets", lambda s: ["p1"])
    monkeypatch.setattr(streets, "frame_cut_path", lambda s, sh: cut)
    monkeypatch.setattr(wholesheet, "check", lambda sid: None)
    monkeypatch.setattr(streets, "_network", lambda p: "fake-net")

    place_started = threading.Event()
    label_called = False

    def fake_predict(net, sid, device, *, lum=None, keep=None):
        if sid[0] == "s_fail":
            place_started.wait(timeout=2.0)
            raise RuntimeError("boom on GPU")
        street = plus_mask(SIZE, (100, 100), STREET_PX).astype(np.float32)
        return read.levels(np.stack([street, np.zeros_like(street)])), 0.0

    def fake_place(series, *, out_root, streets_root, write_rasters=True):
        place_started.set()
        time.sleep(0.05)  # stay in-flight while s_fail raises on the main thread
        return {"series": series}

    def fake_make_ground(series):
        g = lotlabels.Ground(
            lot=np.zeros((2, 2), np.int32), block=np.zeros((2, 2), bool),
            street=np.zeros((2, 2), np.uint8), weight=np.zeros((2, 2), np.float16),
            unlabelled=np.zeros((2, 2), bool), unlabelled_ids=(),
        )
        lotlabels.write_ground(series, g)
        return g

    def fake_sheet_labels(*a, **k):
        nonlocal label_called
        label_called = True
        return {"sigma": 1.0, "cuts": type("C", (), {"weight": []})()}

    monkeypatch.setattr(wholesheet, "predict_sheet", fake_predict)
    monkeypatch.setattr(warp, "place_series", fake_place)
    monkeypatch.setattr(lotlabels, "make_ground", fake_make_ground)
    monkeypatch.setattr(lotlabels, "sheet_labels", fake_sheet_labels)

    with pytest.raises(RuntimeError, match="boom on GPU"):
        boot.run_boot_labels(device="cpu", root=data_root)
    assert not label_called
