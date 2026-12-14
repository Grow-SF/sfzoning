"""The 2000 map's fitted models applied to another series: one model learned from the April 2000 table, used on
every line-map series.

  walls      the 4 quarter calibration weight vectors from 2000's `BoundaryNet` walls (`walls/weights.npz`),
             applied directly to the series' own native-resolution `BoundaryNet` probability maps
  trust      the trust of each reading, fitted on the 2000 prints with only the reads the series has (READ_SETS)
  streetside the four rates of each held-out quarter, from the same masked 2000 readings
  lotsize    the 2000 table's lot-size evidence (a code of another era carries none)
  placement  the four held-out conditional logits, fitted on the 2000 labels (`placement.fit_model`)

`build_models` (`sfzmaps zonereader transfer-models`) writes them into `paths.TRANSFER_DIR`; transfer series
read them via `sfzmaps zonereader --series S labels`, `walls`, `solve`."""
from __future__ import annotations

import json
import logging
import shutil
import time

import numpy as np

from sfzmaps.zonereader import paths

log = logging.getLogger(__name__)

READ_SETS = {"sol": ("sol_code",), "sol+terra": ("sol_code", "terra_code")}


def mask_reads(prints, reads):
    """The prints as a series with only `reads` (columns of trust.READS) would have them."""
    from sfzmaps.zonereader import trust
    p = prints.copy()
    for col in trust.READS:
        if col not in reads:
            p[col] = ""
    if "terra_code" not in reads:
        for c in ("box_x0", "box_y0", "box_x1", "box_y1"):
            p[c] = np.nan
    p["third_confidence"] = np.nan
    p["third_found"] = False
    p["third_leader"] = False
    p["recheck_asked"] = False
    p["recheck_found"] = False
    p["recheck_confidence"] = np.nan
    p["turned_edge"] = np.nan
    has = np.zeros(len(p), bool)
    for col in reads:
        has |= (p[col].astype(str) != "").to_numpy()
    kept = np.flatnonzero(has)
    p = p.iloc[kept].reset_index(drop=True)
    p["kind"] = np.where(p["terra_code"].astype(str) != "", np.where(p["sol_code"].astype(str) != "", 0, 1),
                         2).astype("int8")
    return p, kept


def read_set(prints) -> str:
    """The READ_SETS name of a series' prints: Sol's and Terra's when Terra read any of them, else Sol's alone."""
    return "sol+terra" if (prints["terra_code"].astype(str) != "").any() else "sol"


def _trust_models(lots_) -> dict:
    """Per READ_SETS name: the four quarters' trust weights fitted on masked 2000 prints and street-side rates."""
    from sfzmaps.zonereader import streetside, trust
    prints = trust.load_prints()
    sides = {q: np.load(paths.LABELS_DIR / f"streetside_{q}.npz") for q in paths.QUARTERS}
    out = {}
    for name, reads in READ_SETS.items():
        p, kept = mask_reads(prints, reads)
        table = trust.features(p, lots_)
        weights, rates, loss = [], [], {}
        for qi, q in enumerate(paths.QUARTERS):
            w = trust.fit(table, q)
            chance = trust.trust(table, w)
            held = table.known & (table.quarter == qi)
            loss[q] = round(trust.log_loss(chance[held], table.target[held]), 4)
            top = streetside.top_codes(table.names, table.print_index, table.code_index, chance, len(p))
            S = sides[q]
            r = streetside.rates(top, p["lab_lot"].to_numpy(np.int64), S["lotB"][kept], S["onst"][kept],
                                 S["isfw"][kept], lots_.codes, lots_.known, lots_.quarter, q)
            weights.append(w)
            rates.append([r[k] for k in ("rA_st", "rB_st", "rA_fw", "rB_fw")])
        out[name] = {"weights": np.array(weights), "rates": np.array(rates), "held_out_log_loss": loss,
                     "prints": len(p), "readings": len(table.print_index)}
        log.info("trust %s: %d prints, held-out log loss %s", name, len(p), loss)
    return out


def build_models() -> dict:
    """Package the 2000 map's models for every other series into `paths.TRANSFER_DIR`:
    `walls.npz`, `trust_<read set>.npz`, `lotsize.npz`, `placement.npz`, and `models.json`."""
    from sfzmaps.zonereader import lots, placement, runs
    if not paths.is_2000():
        raise ValueError("the transfer models are fitted on the 2000 map: run without --series")
    t0 = time.perf_counter()
    walls_weights = runs.WALLS_DIR / "weights.npz"
    if not walls_weights.is_file():
        raise FileNotFoundError(f"missing {walls_weights}: run `sfzmaps zonereader walls` on 2000 first")

    out = paths.TRANSFER_DIR
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    lots_ = lots.load_lots()
    for name, m in _trust_models(lots_).items():
        np.savez_compressed(out / f"trust_{name}.npz", weights=m["weights"], rates=m["rates"])
        summary[f"trust_{name}"] = {k: v for k, v in m.items() if k not in ("weights", "rates")}
    shutil.copyfile(paths.LABELS_DIR / "lotsize.npz", out / "lotsize.npz")
    rows = placement._options()
    models = [placement.fit_model(rows, qi) for qi in range(4)]
    np.savez_compressed(out / "placement.npz", mu=np.array([m[0] for m in models]),
                        sd=np.array([m[1] for m in models]), w=np.array([m[2] for m in models]))
    summary["placement"] = {"labels": len(rows)}

    shutil.copyfile(walls_weights, out / "walls.npz")
    wall_eval = json.loads((runs.WALLS_DIR / "evaluation.json").read_text())
    summary["walls"] = {
        "model": wall_eval.get("model", "BoundaryNet"),
        "features": wall_eval["features"],
        "quarters": wall_eval["quarters"],
    }
    (out / "models.json").write_text(json.dumps(summary, indent=1) + "\n")
    seconds = round(time.perf_counter() - t0, 1)
    log.info("transfer models written (%.1f s)", seconds)
    return {**summary, "seconds": seconds}


def _models(name: str):
    f = paths.TRANSFER_DIR / name
    if not f.is_file():
        raise FileNotFoundError(f"can't read {f}: run `sfzmaps zonereader transfer-models` (on the 2000 map)")
    return np.load(f)


def placement_models() -> list:
    """The 2000 map's four placement models, (mu, sd, w) each, nw ne sw se."""
    P = _models("placement.npz")
    return [(P["mu"][qi], P["sd"][qi], P["w"][qi]) for qi in range(len(paths.QUARTERS))]


def build_labels() -> dict:
    """A transfer series' labels from the 2000 map's models, plus ink strokes for leader-line placement."""
    import geopandas as gpd
    from sfzmaps.zonereader import lots, page, streetside, strokes, trust
    t0 = time.perf_counter()
    prints = trust.load_prints()
    lots_ = lots.load_lots()
    name = read_set(prints)
    T = _models(f"trust_{name}.npz")
    table = trust.features(prints, lots_)
    paths.LABELS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"read_set": name, "prints": len(prints), "readings": len(table.print_index),
               "names": len(table.names), "quarters": {}}
    for qi, q in enumerate(paths.QUARTERS):
        chance = trust.trust(table, T["weights"][qi])
        np.savez_compressed(paths.LABELS_DIR / f"readings_{q}.npz", names=np.array(table.names),
                            print_index=table.print_index, code_index=table.code_index, trust=chance)
        held = table.known & (table.quarter == qi)
        summary["quarters"][q] = {"held_out": int(held.sum()),
                                  "held_out_log_loss": round(trust.log_loss(chance[held], table.target[held]), 4)}
    (paths.LABELS_DIR / "trust.json").write_text(json.dumps(summary, indent=1) + "\n")
    xy = prints[["x", "y"]].to_numpy(float)
    under = prints["lab_lot"].to_numpy(np.int64)
    street = prints["street"].to_numpy(bool)
    geoms = gpd.read_parquet(paths.LOTS_DIR / "table.parquet").geometry.values
    streets = streetside.load_streets()
    far, nearest = streetside.far_side(xy, under, geoms, streets.geometry.values)
    freeway = streetside.freeways(streets)[nearest] if len(nearest) else np.zeros(0, bool)
    for qi, q in enumerate(paths.QUARTERS):
        rates = dict(zip(("rA_st", "rB_st", "rA_fw", "rB_fw"), map(float, T["rates"][qi])))
        np.savez_compressed(paths.LABELS_DIR / f"streetside_{q}.npz", lotB=far, onst=street, isfw=freeway, **rates)
    shutil.copyfile(paths.TRANSFER_DIR / "lotsize.npz", paths.LABELS_DIR / "lotsize.npz")
    s = strokes.strokes(page.load_ink())
    np.savez_compressed(paths.LABELS_DIR / "strokes.npz", **s)
    summary["strokes"] = int(len(s["length"]))
    summary["seconds"] = round(time.perf_counter() - t0, 1)
    return summary


def build_walls(device: str | None = None, overwrite_maps: bool = False, maps_dir=None) -> dict:
    """Apply the 2000 `BoundaryNet` + calibration weights zero-shot to another line-map series."""
    import tempfile
    from pathlib import Path
    from sfzmaps import threads
    from sfzmaps.zonereader import lots as lots_mod, runs, walls
    from sfzmaps.zonereader.boundary import features as bfeat

    threads.limit_pools()
    t0 = time.perf_counter()
    W = _models("walls.npz")["weights"]
    lots_ = lots_mod.load_lots()
    log_area, ctx = walls.parcel_geometry_features(lots_)
    crossings = bfeat.extract_pair_crossings(lots_)
    y = walls.table_lines(lots_)

    odds: dict[str, np.ndarray] = {}
    quarters: dict[str, dict] = {}
    n_features = 0
    with tempfile.TemporaryDirectory(prefix="boundary_maps_") as tmp:
        root_maps = Path(maps_dir) if maps_dir is not None else Path(tmp)
        for qi, q in enumerate(paths.QUARTERS):
            q_maps = bfeat.infer_series_maps(
                paths.SERIES, q, paths.BOUNDARY_MODEL_DIR, root_maps,
                device=device, overwrite=overwrite_maps,
            )
            cnn_f = bfeat.extract_all_cnn_features(paths.SERIES, q_maps, lots_, crossings)
            X = walls.design(cnn_f, lots_, log_area, ctx)
            n_features = int(X.shape[1])
            if n_features != W.shape[1]:
                raise ValueError(f"{n_features} wall features, the 2000 model has {W.shape[1]}")
            lo = X @ W[qi]
            odds[q] = lo.astype(np.float32)
            held = walls.held_out_pairs(lots_, qi)
            quarters[q] = {
                "held_out_log_loss": round(walls.log_loss(lo[held], y[held]), 6) if held.any() else None,
                "held_out_pairs": int(held.sum()),
            }

    evaluation = {
        "pairs": len(y),
        "features": n_features,
        "model": "BoundaryNet",
        "weights": "2000 (transfer)",
        "quarters": quarters,
    }
    part = runs.fresh_folder(runs.WALLS_DIR)
    walls.write_walls(part, odds, evaluation)
    runs.replace_folder(part, runs.WALLS_DIR)
    return {**evaluation, "folder": str(runs.WALLS_DIR), "seconds": round(time.perf_counter() - t0, 1)}


def era_canon(code: str) -> str:
    """Canonical code spelling for `paths.SERIES` (`codes.canon_for_series`)."""
    from sfzmaps.zonereader.codes import canon_for_series
    return canon_for_series(code, paths.SERIES)


def series_vocabulary() -> set[str]:
    """The codes a series' labels may name (the solve drops readings of any other): the codes of its published map
    (the pipeline's reader, held to the era's legend and code list) with every code read on its prints that the era's
    research list knows (`districts.rules.rule_for` in the series' year); on a height map, the period's published
    heights and Sol's reads of that form.  Never the April 2000 table's codes."""
    import pandas as pd

    from sfzmaps import config
    from sfzmaps.districts.rules import rule_for
    from sfzmaps.districts.series import SERIES
    from sfzmaps.zonereader.codes import canon
    from sfzmaps.zonereader.trust import READS, load_prints
    if paths.SERIES.endswith("-height"):             # a height map: the period's published heights, and Sol's reads
        period = SERIES[paths.SERIES].period          # of the same form (a number, a dash and a letter; OS)
        import re
        heights = pd.read_parquet(config.OUT_DIR / f"{period}-zoning" / "districts" / "height.parquet",
                                  columns=["height_code"])["height_code"].dropna().astype(str)
        out = {canon(c) for c in heights if c}
        prints = load_prints()
        out |= {canon(c) for c in set(prints["sol_code"].astype(str)) - {""}
                if re.fullmatch(r"\d+(-[A-Z])?|OS", canon(c))}
        return out
    year = SERIES[paths.SERIES].year
    out = set()
    f = config.WORK_DIR / paths.SERIES / "districts_raw.parquet"
    if f.is_file():
        out |= {era_canon(c) for c in pd.read_parquet(f, columns=["code"])["code"].dropna().astype(str) if c}
    prints = load_prints()
    for col in READS:
        for c in set(prints[col].astype(str)) - {""}:
            if rule_for(c, year) is not None:
                out.add(era_canon(c))
    return out
