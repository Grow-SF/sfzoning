import io
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import rasterio
from PIL import Image
from pmtiles.reader import MmapSource, Reader, all_tiles
from rasterio.transform import from_origin

from sfzmaps import config, tiles


def _synthetic_rgba_tif(path: Path, x0: float = 6_006_000.0, y0: float = 2_115_000.0, size: int = 256) -> Path:
    """Small RGBA GeoTIFF in EPSG:2227 (San Francisco) with solid ink + transparent margin."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rgba = np.zeros((4, size, size), dtype=np.uint8)
    rgba[:3, 32:224, 32:224] = 20
    rgba[3, 32:224, 32:224] = 255
    with rasterio.open(
        path, "w", driver="GTiff", width=size, height=size, count=4, dtype="uint8",
        crs="EPSG:2227", transform=from_origin(x0, y0, 2.0, 2.0),
    ) as ds:
        ds.write(rgba)
        ds.colorinterp = [
            rasterio.enums.ColorInterp.red,
            rasterio.enums.ColorInterp.green,
            rasterio.enums.ColorInterp.blue,
            rasterio.enums.ColorInterp.alpha,
        ]
    return path


def test_missing_gdal_tools_point_to_pixi_and_no_pmtiles_cli_is_needed(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda n: None)
    with pytest.raises(RuntimeError, match="pixi shell") as e:
        tiles.require_tools()
    assert "pmtiles" not in str(e.value)


def test_run_uses_posix_spawn(monkeypatch):
    """`_run` must resolve the executable path and pass `close_fds=False` so macOS uses `posix_spawn`."""
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    tiles._run(["sh", "-c", "true"])
    assert os.path.dirname(seen["cmd"][0])
    assert seen["kwargs"].get("close_fds") is False


def test_make_pmtiles_builds_valid_webp_pyramid_and_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    src = _synthetic_rgba_tif(tmp_path / "src.tif")
    out = tmp_path / "out" / "1948.pmtiles"

    rep = tiles.make_pmtiles(
        src, out, min_zoom=14, max_zoom=17, quality=85,
        name="SF zoning 1948", attribution="credit",
    )
    assert out.is_file()
    assert set(rep.bytes_by_zoom) == {14, 15, 16, 17}
    assert rep.bytes_total == sum(rep.bytes_by_zoom.values()) and rep.bytes_total > 0

    with open(out, "rb") as f:
        ms = MmapSource(f)
        r = Reader(ms)
        h = r.header()
        md = r.metadata()
        assert h["min_zoom"] == 14 and h["max_zoom"] == 17
        assert h["center_zoom"] == 14
        assert -123.0 < h["center_lon_e7"] / 1e7 < -122.0
        assert 37.0 < h["center_lat_e7"] / 1e7 < 38.0
        assert md["name"] == "SF zoning 1948" and md["attribution"] == "credit"
        decoded = list(all_tiles(ms))
        assert decoded
        # Verify every stored tile decodes as valid WebP with non-zero alpha (blank tiles skipped)
        for (_, _, _), payload in decoded:
            arr = np.asarray(Image.open(io.BytesIO(payload)).convert("RGBA"))
            assert arr.shape == (256, 256, 4) and arr[..., 3].max() > 0


def test_default_max_zoom_is_18():
    import inspect
    from sfzmaps import stitch
    assert inspect.signature(tiles.make_pmtiles).parameters["max_zoom"].default == 18
    assert (stitch.MIN_ZOOM, stitch.MAX_ZOOM) == (11, 18)


def test_publishing_without_a_zoom_uses_the_stitch_zoom_constants(monkeypatch):
    # the constants are given other values here, so the zooms the layer gets can only have come from them
    import types
    from sfzmaps import cli, manifest, reviewpage, stitch
    seen = []
    report = types.SimpleNamespace(bytes_total=0, bytes_by_zoom={})

    def layer(series, scores=None, paper=False, min_zoom=None, max_zoom=None, force=False):
        seen.append((min_zoom, max_zoom))
        return "out.pmtiles", report, True
    monkeypatch.setattr(stitch, "MIN_ZOOM", 3)
    monkeypatch.setattr(stitch, "MAX_ZOOM", 5)
    monkeypatch.setattr(stitch, "load_scores", lambda series: {})
    monkeypatch.setattr(stitch, "publish_layer", layer)
    monkeypatch.setattr(manifest, "write", lambda series, scores, rep: "manifest.json")
    monkeypatch.setattr(reviewpage, "write", lambda series: "review.html")
    cli._publish("1948", paper=True)
    assert seen == [(3, 5), (3, 5)]                       # the ink layer and the paper layer
    seen.clear()
    cli._publish("1948", 12, 14)
    assert seen == [(12, 14)]                             # a zoom given is kept


def test_failed_write_keeps_old_pmtiles(tmp_path, monkeypatch):
    """The old PMTiles survives a failing archive write; a good run replaces it atomically."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    src = _synthetic_rgba_tif(tmp_path / "src.tif")
    out = tmp_path / "1948.pmtiles"
    out.write_bytes(b"OLD")

    def boom(*a, **k):
        raise RuntimeError("write failed: boom")

    monkeypatch.setattr(tiles, "_write_pmtiles", boom)
    with pytest.raises(RuntimeError, match="write failed"):
        tiles.make_pmtiles(src, out, min_zoom=16, max_zoom=17)
    assert out.read_bytes() == b"OLD"
    assert list((tmp_path / "data" / "tmp").iterdir()) == []      # scratch cleaned up

    monkeypatch.undo()
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    tiles.make_pmtiles(src, out, min_zoom=16, max_zoom=17)
    assert out.read_bytes() != b"OLD"
    assert list((tmp_path / "data" / "tmp").iterdir()) == []


def test_tiling_scratch_never_lands_beside_the_output(tmp_path, monkeypatch):
    """data/out is versioned by DVC: a crash mid-tiling must leave nothing in it."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    src = _synthetic_rgba_tif(tmp_path / "src.tif")
    out_dir = tmp_path / "data" / "out" / "1948"
    out_dir.mkdir(parents=True)
    seen = []
    real_run = tiles._run

    def spy_run(cmd):
        seen.append(Path(cmd[-1]).parent)
        real_run(cmd)
        raise RuntimeError("mid-tiling crash")

    monkeypatch.setattr(tiles, "_run", spy_run)
    with pytest.raises(RuntimeError, match="mid-tiling crash"):
        tiles.make_pmtiles(src, out_dir / "1948.pmtiles", min_zoom=16, max_zoom=17)
    assert seen and all((tmp_path / "data" / "tmp") in p.parents for p in seen)
    assert list(out_dir.iterdir()) == []


def test_downsample_2x_is_seam_free_across_block_boundaries():
    """Splitting an RGBA image into quadrants and downsampling each with `_downsample_2x` must
    match downsampling the whole image identically (catches 4x4 tent / BILINEAR boundary seams)."""
    rng = np.random.default_rng(123)
    full = rng.integers(0, 256, size=(32, 32, 4), dtype=np.uint8)
    expected = tiles._downsample_2x(full)
    stitched = np.zeros((16, 16, 4), dtype=np.uint8)
    for r in range(2):
        for c in range(2):
            q = full[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16]
            stitched[r * 8:(r + 1) * 8, c * 8:(c + 1) * 8] = tiles._downsample_2x(q)
    assert np.array_equal(stitched, expected)


def test_make_pmtiles_handles_1band_3band_empty_and_keep_mbtiles_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    tf = from_origin(6_006_000.0, 2_115_000.0, 2.0, 2.0)

    # 1-band grayscale: gray value copied to R=G=B (not cyan/magenta), outside pixels stay transparent
    g1 = tmp_path / "gray.tif"
    with rasterio.open(g1, "w", driver="GTiff", width=64, height=64, count=1, dtype="uint8",
                       crs="EPSG:2227", transform=tf) as ds:
        ds.write(np.full((1, 64, 64), 80, dtype=np.uint8))
    out1 = tmp_path / "gray.pmtiles"
    mb1 = tmp_path / "keep.mbtiles"
    mb1.write_bytes(b"stale-non-sqlite")
    tiles.make_pmtiles(g1, out1, min_zoom=16, max_zoom=17, keep_mbtiles=mb1)
    # Overwriting an existing SQLite MBTiles must also succeed cleanly
    tiles.make_pmtiles(g1, out1, min_zoom=16, max_zoom=17, keep_mbtiles=mb1)
    assert mb1.is_file() and mb1.stat().st_size > 0
    with open(out1, "rb") as f:
        ms = MmapSource(f)
        for (_, _, _), payload in all_tiles(ms):
            arr = np.asarray(Image.open(io.BytesIO(payload)).convert("RGBA"))
            opaque = arr[arr[..., 3] > 200]
            if len(opaque):
                # Grayscale must stay neutral (R == G == B within WebP lossy tolerance)
                assert np.abs(opaque[:, 0].astype(int) - opaque[:, 1].astype(int)).max() < 15
                assert np.abs(opaque[:, 1].astype(int) - opaque[:, 2].astype(int)).max() < 15

    # 3-band RGB: -dstalpha adds clean transparency outside extent
    g3 = tmp_path / "rgb.tif"
    with rasterio.open(g3, "w", driver="GTiff", width=64, height=64, count=3, dtype="uint8",
                       crs="EPSG:2227", transform=tf) as ds:
        rgb = np.zeros((3, 64, 64), dtype=np.uint8)
        rgb[0], rgb[1], rgb[2] = 200, 150, 100
        ds.write(rgb)
    out3 = tmp_path / "rgb.pmtiles"
    rep3 = tiles.make_pmtiles(g3, out3, min_zoom=16, max_zoom=17)
    assert rep3.bytes_total > 0 and set(rep3.bytes_by_zoom) == {16, 17}

    # All-transparent RGBA: raises without touching existing output and cleans up scratch
    empty = tmp_path / "empty.tif"
    with rasterio.open(empty, "w", driver="GTiff", width=64, height=64, count=4, dtype="uint8",
                       crs="EPSG:2227", transform=tf) as ds:
        ds.write(np.zeros((4, 64, 64), dtype=np.uint8))
    out_empty = tmp_path / "empty.pmtiles"
    out_empty.write_bytes(b"KEEP")
    with pytest.raises(RuntimeError, match="zero non-blank tiles"):
        tiles.make_pmtiles(empty, out_empty, min_zoom=16, max_zoom=17)
    assert out_empty.read_bytes() == b"KEEP"
    assert list((tmp_path / "data" / "tmp").iterdir()) == []

