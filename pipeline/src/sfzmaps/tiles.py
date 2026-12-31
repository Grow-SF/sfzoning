"""Default max_zoom is 18: the scans are about 0.63 m/px and z18 is 0.60 m/px at SF's latitude,
so z18 is native resolution; z19 only upsamples 2x for about 44% of the bytes (1948: 140 of 316
MB).  The site can overzoom z18 client-side.  Pass --max-zoom 19 to build it anyway.

VRT -> strip-parallel snapped EPSG:3857 warp -> in-memory premultiplied-alpha pyramid (WEBP) -> PMTiles."""
from __future__ import annotations

import io
import math
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from sfzmaps import config

WEB_HALF = math.pi * 6378137.0               # half-circumference of Web Mercator (m)
WEB_EXTENT = 2.0 * WEB_HALF
WEB_ORIGIN_RES = WEB_EXTENT / 256.0          # metres per pixel at zoom 0 (256 px tiles)
STAGE_THREADS_ENV = "SFZMAPS_STAGE_THREADS"


@dataclass
class TileReport:
    bytes_total: int
    bytes_by_zoom: dict[int, int]


def require_tools() -> None:
    missing = [t for t in ("gdalwarp",) if shutil.which(t) is None]
    if missing:
        raise RuntimeError("missing tool(s): " + "; ".join(
            f"{t}: run inside `pixi shell` (pixi.toml pins GDAL)" for t in missing))


def _stage_threads(default_cap: int = 8) -> int:
    raw = os.environ.get(STAGE_THREADS_ENV)
    if raw:
        try:
            n = int(raw)
            if n >= 1:
                return n
        except ValueError:
            pass
    return max(1, min(default_cap, os.cpu_count() or 4))


def _run(cmd: list[str]) -> None:
    """Run an external GDAL CLI via `os.posix_spawn` (resolved executable + `close_fds=False`)."""
    exe = shutil.which(cmd[0]) or cmd[0]
    r = subprocess.run([exe, *cmd[1:]], close_fds=False, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr.strip() or r.stdout.strip()}")


def _tile_grid(vrt: Path, max_zoom: int) -> tuple[int, int, int, int, tuple[float, float, float, float], bool]:
    """Covering WebMercator XYZ tile range `(x0, y0, x1, y1)` at `max_zoom`, WGS84 bounds, and `has_alpha`."""
    import rasterio
    from rasterio.warp import transform_bounds

    with rasterio.open(vrt) as ds:
        if ds.crs is None:
            raise RuntimeError(f"{vrt} has no CRS")
        w3857, s3857, e3857, n3857 = transform_bounds(ds.crs, "EPSG:3857", *ds.bounds, densify_pts=21)
        w4326, s4326, e4326, n4326 = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=21)
        has_alpha = ds.count in (2, 4)

    n_tiles = 1 << max_zoom
    tile_m = WEB_EXTENT / n_tiles
    x0 = max(0, int(math.floor((w3857 + WEB_HALF) / tile_m)))
    x1 = min(n_tiles, int(math.ceil((e3857 + WEB_HALF) / tile_m)))
    y0 = max(0, int(math.floor((WEB_HALF - n3857) / tile_m)))
    y1 = min(n_tiles, int(math.ceil((WEB_HALF - s3857) / tile_m)))
    return x0, y0, x1, y1, (w4326, s4326, e4326, n4326), has_alpha


def _encode_tile(rgba, tile_format: str, quality: int) -> bytes:
    from PIL import Image

    fmt = tile_format.upper()
    buf = io.BytesIO()
    im = Image.fromarray(rgba, mode="RGBA")
    if fmt == "WEBP":
        im.save(buf, format="WEBP", quality=quality, method=4)
    elif fmt == "PNG":
        im.save(buf, format="PNG")
    elif fmt in ("JPEG", "JPG"):
        im.convert("RGB").save(buf, format="JPEG", quality=quality)
    else:
        raise ValueError(f"unsupported tile_format {tile_format!r}")
    return buf.getvalue()


def _downsample_2x(rgba):
    """Exact 2x2 premultiplied-alpha box downsample `(H, W, 4)` -> `(H//2, W//2, 4)` uint8.

    Uses `BOX` (support=1, strict 2x2 block average) rather than `BILINEAR` (4x4 tent) so
    independent macro-blocks and upper-zoom tiles downsample identically to a full mosaic with
    zero cross-tile boundary seams."""
    import numpy as np
    from PIL import Image

    h, w = rgba.shape[:2]
    im = Image.fromarray(rgba, mode="RGBA")
    return np.asarray(im.resize((w // 2, h // 2), resample=Image.Resampling.BOX))


def _write_pmtiles(
    tiles_list: list[tuple[int, int, bytes]],
    out: Path,
    *,
    bounds_wgs84: tuple[float, float, float, float],
    min_zoom: int,
    max_zoom: int,
    tile_format: str,
    name: str,
    attribution: str | None,
) -> TileReport:
    from pmtiles.tile import Compression, TileType
    from pmtiles.writer import write as pm_write

    fmt = tile_format.lower()
    tile_type = {
        "webp": TileType.WEBP,
        "png": TileType.PNG,
        "jpeg": TileType.JPEG,
        "jpg": TileType.JPEG,
    }.get(fmt, TileType.UNKNOWN)

    tiles_list.sort(key=lambda t: t[0])
    by_zoom: dict[int, int] = {}
    for _, z, data in tiles_list:
        by_zoom[z] = by_zoom.get(z, 0) + len(data)
    actual_min_zoom = min(by_zoom) if by_zoom else min_zoom
    actual_max_zoom = max(by_zoom) if by_zoom else max_zoom

    w, s, e, n = bounds_wgs84
    header = {
        "min_zoom": actual_min_zoom,
        "max_zoom": actual_max_zoom,
        "min_lon_e7": int(w * 1e7),
        "min_lat_e7": int(s * 1e7),
        "max_lon_e7": int(e * 1e7),
        "max_lat_e7": int(n * 1e7),
        "center_lon_e7": int(((w + e) / 2.0) * 1e7),
        "center_lat_e7": int(((s + n) / 2.0) * 1e7),
        "center_zoom": actual_min_zoom,
        "tile_type": tile_type,
        "tile_compression": Compression.NONE,
    }
    metadata: dict[str, str] = {
        "name": name,
        "description": name,
        "format": "jpeg" if fmt == "jpg" else fmt,
        "minzoom": str(actual_min_zoom),
        "maxzoom": str(actual_max_zoom),
        "bounds": f"{w:.7f},{s:.7f},{e:.7f},{n:.7f}",
        "center": f"{(w + e) / 2.0:.6f},{(s + n) / 2.0:.6f},{actual_min_zoom}",
    }
    if attribution:
        metadata["attribution"] = attribution

    with pm_write(str(out)) as writer:
        for tid, _, data in tiles_list:
            writer.write_tile(tid, data)
        writer.finalize(header, metadata)
    return TileReport(sum(by_zoom.values()), by_zoom)


def make_pmtiles(vrt: Path, out: Path, *, min_zoom: int = 11, max_zoom: int = 18,
                 tile_format: str = "WEBP", name: str = "sfzmaps",
                 attribution: str | None = None, keep_mbtiles: Path | None = None,
                 quality: int = 85) -> TileReport:
    """Warp `vrt` directly onto the WebMercator XYZ grid in parallel macro-row strips, build the
    full tile pyramid in memory (z=`max_zoom` down to `min_zoom`), and write an atomic PMTiles
    archive. Avoids throwaway COG/MBTiles intermediates and single-threaded GDAL tile encoding."""
    import numpy as np
    import rasterio
    from pmtiles.tile import zxy_to_tileid
    from rasterio.windows import Window

    if min_zoom > max_zoom:
        raise ValueError(f"min_zoom ({min_zoom}) > max_zoom ({max_zoom})")
    require_tools()
    out.parent.mkdir(parents=True, exist_ok=True)

    x0, y0, x1, y1, bounds_wgs84, has_alpha = _tile_grid(vrt, max_zoom)
    if x0 >= x1 or y0 >= y1:
        raise RuntimeError(f"{vrt} covers no WebMercator tiles at z{max_zoom}")

    n_tiles = 1 << max_zoom
    tile_m = WEB_EXTENT / n_tiles
    te_xmin = -WEB_HALF + x0 * tile_m
    te_xmax = -WEB_HALF + x1 * tile_m
    strip_w = (x1 - x0) * 256

    # Group max_zoom tiles into 8x8 (2048x2048) macro-blocks aligned to z_mid = max(min_zoom, max_zoom - 3).
    # Each horizontal macro-row is warped by its own short-lived gdalwarp process (parallelizing VRT I/O
    # and keeping each uncompressed sparse strip small enough to stay hot in OS page cache), then encoded
    # in memory and unlinked immediately.
    z_mid = max(min_zoom, max_zoom - 3)
    shift = max_zoom - z_mid
    block_tiles = 1 << shift
    block_px = block_tiles * 256

    mx0 = x0 >> shift
    mx1 = (x1 - 1) >> shift
    my0 = y0 >> shift
    my1 = (y1 - 1) >> shift
    macro_rows = list(range(my0, my1 + 1))

    budget = _stage_threads()
    n_workers = min(len(macro_rows), budget)
    warp_threads = max(1, budget // max(1, n_workers))
    cache_mb = str(max(64, min(256, 512 // max(1, n_workers))))

    # scratch outside the tracked outputs (data/out is versioned by DVC; a crash must not leave
    # scratch files there), but on the same filesystem, so the final rename is atomic
    scratch = config.DATA_DIR / "tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sfzmaps-tiles-", dir=scratch) as tmp_str:
        tmp = Path(tmp_str)

        def process_row(my: int):
            ty_start = my << shift
            sy0 = max(ty_start, y0)
            sy1 = min(ty_start + block_tiles, y1)
            if sy0 >= sy1:
                return {}, []

            strip_ymax = WEB_HALF - sy0 * tile_m
            strip_ymin = WEB_HALF - sy1 * tile_m
            strip_h = (sy1 - sy0) * 256
            strip_tif = tmp / f"row_{my}.tif"

            cmd = [
                "gdalwarp", "-q",
                "--config", "GDAL_NUM_THREADS", str(warp_threads),
                "--config", "GDAL_CACHEMAX", cache_mb,
                "-wm", cache_mb,
                "-wo", f"NUM_THREADS={warp_threads}",
                "-t_srs", "EPSG:3857",
                "-te", repr(te_xmin), repr(strip_ymin), repr(te_xmax), repr(strip_ymax),
                "-ts", str(strip_w), str(strip_h),
                "-r", "bilinear",
            ]
            if warp_threads > 1:
                cmd.append("-multi")
            if not has_alpha:
                cmd.append("-dstalpha")
            cmd += [
                "-of", "GTiff", "-co", "TILED=YES", "-co", "COMPRESS=NONE",
                "-co", "BLOCKXSIZE=256", "-co", "BLOCKYSIZE=256",
                "-co", "SPARSE_OK=TRUE", "-co", "BIGTIFF=IF_SAFER",
                "-overwrite", str(vrt), str(strip_tif),
            ]

            row_mid: dict[tuple[int, int], np.ndarray] = {}
            row_tiles: list[tuple[int, int, bytes]] = []
            try:
                _run(cmd)
                with rasterio.open(strip_tif) as ds:
                    dy0 = (sy0 - ty_start) * 256
                    for mx in range(mx0, mx1 + 1):
                        tx_start = mx << shift
                        ox0 = max(tx_start, x0)
                        ox1 = min(tx_start + block_tiles, x1)
                        if ox0 >= ox1:
                            continue
                        win = Window(
                            col_off=(ox0 - x0) * 256,
                            row_off=0,
                            width=(ox1 - ox0) * 256,
                            height=strip_h,
                        )
                        arr = ds.read(window=win)
                        if arr.shape[0] >= 4:
                            if arr[3].max() == 0:
                                continue
                            rgba_blk = np.moveaxis(arr[:4], 0, 2)
                        elif arr.shape[0] == 3:
                            rgba_blk = np.empty((arr.shape[1], arr.shape[2], 4), dtype=np.uint8)
                            rgba_blk[..., :3] = np.moveaxis(arr, 0, 2)
                            rgba_blk[..., 3] = 255
                        elif arr.shape[0] == 2:
                            if arr[1].max() == 0:
                                continue
                            rgba_blk = np.empty((arr.shape[1], arr.shape[2], 4), dtype=np.uint8)
                            rgba_blk[..., 0] = arr[0]
                            rgba_blk[..., 1] = arr[0]
                            rgba_blk[..., 2] = arr[0]
                            rgba_blk[..., 3] = arr[1]
                        elif arr.shape[0] == 1:
                            rgba_blk = np.empty((arr.shape[1], arr.shape[2], 4), dtype=np.uint8)
                            rgba_blk[..., :3] = arr[0][..., None]
                            rgba_blk[..., 3] = 255
                        else:
                            raise RuntimeError(f"unsupported band count {arr.shape[0]} in {vrt}")

                        buf = np.zeros((block_px, block_px, 4), dtype=np.uint8)
                        dx0 = (ox0 - tx_start) * 256
                        buf[dy0:dy0 + strip_h, dx0:dx0 + rgba_blk.shape[1]] = rgba_blk

                        cur = buf
                        cur_z = max_zoom
                        cur_tx0, cur_ty0 = tx_start, ty_start
                        cur_nt = block_tiles
                        while True:
                            for ty in range(cur_nt):
                                row_slice = cur[ty * 256:(ty + 1) * 256]
                                for tx in range(cur_nt):
                                    tile = row_slice[:, tx * 256:(tx + 1) * 256]
                                    if tile[..., 3].max() == 0:
                                        continue
                                    tid = zxy_to_tileid(cur_z, cur_tx0 + tx, cur_ty0 + ty)
                                    row_tiles.append((tid, cur_z, _encode_tile(tile, tile_format, quality)))
                            if cur_z == z_mid:
                                break
                            cur = _downsample_2x(cur)
                            cur_z -= 1
                            cur_tx0 >>= 1
                            cur_ty0 >>= 1
                            cur_nt >>= 1
                        row_mid[(mx, my)] = cur
            finally:
                strip_tif.unlink(missing_ok=True)
            return row_mid, row_tiles

        all_tiles: list[tuple[int, int, bytes]] = []
        mid_rgba: dict[tuple[int, int], np.ndarray] = {}
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                for r_mid, r_tiles in ex.map(process_row, macro_rows):
                    mid_rgba.update(r_mid)
                    all_tiles.extend(r_tiles)
        else:
            for my in macro_rows:
                r_mid, r_tiles = process_row(my)
                mid_rgba.update(r_mid)
                all_tiles.extend(r_tiles)

        # Build upper zooms (z_mid - 1 down to min_zoom) in memory from z_mid RGBA tiles
        cur_level = mid_rgba
        for z in range(z_mid - 1, min_zoom - 1, -1):
            parents: dict[tuple[int, int], list[tuple[int, int, np.ndarray]]] = {}
            for (cx, cy), arr in cur_level.items():
                parents.setdefault((cx >> 1, cy >> 1), []).append((cx & 1, cy & 1, arr))
            next_level: dict[tuple[int, int], np.ndarray] = {}
            for (px, py), children in parents.items():
                canvas = np.zeros((512, 512, 4), dtype=np.uint8)
                for qx, qy, arr in children:
                    canvas[qy * 256:(qy + 1) * 256, qx * 256:(qx + 1) * 256] = arr
                down = _downsample_2x(canvas)
                if down[..., 3].max() > 0:
                    next_level[(px, py)] = down
                    tid = zxy_to_tileid(z, px, py)
                    all_tiles.append((tid, z, _encode_tile(down, tile_format, quality)))
            cur_level = next_level

        if not all_tiles:
            raise RuntimeError(f"{vrt} produced zero non-blank tiles")

        # write next to `out` in scratch dir, then atomically replace it: a failure keeps the old PMTiles
        part = tmp / out.name
        report = _write_pmtiles(
            all_tiles, part,
            bounds_wgs84=bounds_wgs84, min_zoom=min_zoom, max_zoom=max_zoom,
            tile_format=tile_format, name=name, attribution=attribution,
        )
        part.replace(out)
        if keep_mbtiles:
            from pmtiles.convert import pmtiles_to_mbtiles

            keep_path = Path(keep_mbtiles)
            keep_path.parent.mkdir(parents=True, exist_ok=True)
            mb_tmp = keep_path.with_name(f".{keep_path.name}.{os.getpid()}.tmp")
            try:
                mb_tmp.unlink(missing_ok=True)
                pmtiles_to_mbtiles(str(out), str(mb_tmp))
                mb_tmp.replace(keep_path)
            except BaseException:
                mb_tmp.unlink(missing_ok=True)
                raise
    return report
