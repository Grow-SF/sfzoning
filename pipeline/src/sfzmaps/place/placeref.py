"""What the rough start and the stitch read about today's map and the training sheets: today's crossings (`City`), the
allowances measured on the training sheets (`Allowances`) and the warp's stretch spread, and the `data/placeref/`
files that hold them (design §6). The formats only: what measures them is `place.reference` (stage
`place-reference`), so a stage that reads these files does not import the finder or the warp.

  today.npz        `xy` (n, 2) ft, today's and retired crossings; `status` (n,) fixed-width unicode, "today" or
                   "retired"; the active street centre lines stored flat, line k `lines_flat[lines_offsets[k]:
                   lines_offsets[k + 1]]` ((m, 2) ft); `join_ft` and `split_ft`, the two splits the crossings were
                   built with. No arms (the approved reference had none). Members dated `crossings.NPZ_DATE`.
  allowances.json  `table` (`{"bands": [the one band every reader takes]}`), `extra`, `training` (the sheets,
                   "<series>/<sheet>"), and the measurement's record: `truth` (the placement the crossings were
                   matched under, relative to `config.DATA_DIR`), `found`, `real`, `fd` (the distance fit, less its
                   per-crossing chances), `fd_stop` and `em_stops` (how each EM fit stopped), `band_edges_ft`.
  stretch.json     `stretch_spread`, `nodes`, `per_sheet`, `source`.

Both JSON files are written with sorted keys and nothing time-dependent, so the same numbers give the same bytes.
"""
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from sfzmaps import config
from sfzmaps.place import fingerprint
from sfzmaps.place.crossings import save_npz

ROOT = config.DATA_DIR / "placeref"
TODAY, ALLOWANCES, STRETCH = "today.npz", "allowances.json", "stretch.json"


@dataclass
class City:
    """Today's map: `xy` (n, 2) ft, today's and retired crossings; `status` (n,) str, "today" or why not; `lines` the
    active street centre lines, each (m, 2) ft."""
    xy: np.ndarray
    status: np.ndarray
    lines: list[np.ndarray]

    @cached_property
    def tree(self) -> cKDTree:
        """`xy`'s k-d tree, built once."""
        return cKDTree(self.xy)


@dataclass
class Allowances:
    """How far a well-drawn crossing lands from its place, measured on the training sheets: `table` the allowance
    table (`{"bands": [{"cells": [{r_mid, core, broad, broad_share, ...}]}]}`, every reader takes its last band),
    `extra` the share of found crossings that are no real crossing, `training` the sheets they were measured on."""
    table: dict
    extra: float
    training: tuple[str, ...]

    @cached_property
    def cvec(self) -> Callable:
        """(core, broad, broad_share) at distances r, from the table's last band (`fingerprint.cells_vec`)."""
        return fingerprint.cells_vec(self.table)

    @cached_property
    def tol(self) -> float:
        """The vote's key tolerance, ft: 3 x sqrt 2 x the smallest core of the table's last band (the spread of a
        difference of two points, with the inherited factor 3: audit rows 7, 8)."""
        core = min(c["core"] for c in self.table["bands"][-1]["cells"] if "core" in c)
        return 3 * math.sqrt(2) * core                  # inherited: the factor 3 (audit rows 7, 8)

    @cached_property
    def keep_share(self) -> float:
        """The share of a sheet's crossings the trimmed crossing fit keeps: 1 - extra (audit row 9)."""
        return 1 - self.extra


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, sort_keys=True, indent=1, allow_nan=False) + "\n")


def save_city(root: Path, city: City, join_ft: float, split_ft: float) -> None:
    """`root`/today.npz (see the module)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lines = [np.asarray(ln, np.float64).reshape(-1, 2) for ln in city.lines]
    offsets = np.concatenate([[0], np.cumsum([len(ln) for ln in lines])]).astype(np.int64)
    flat = np.concatenate(lines) if lines else np.zeros((0, 2), np.float64)
    save_npz(root / TODAY, xy=np.asarray(city.xy, np.float64).reshape(-1, 2),
             status=np.asarray(city.status).astype(str),
             lines_flat=flat, lines_offsets=offsets, join_ft=np.float64(join_ft), split_ft=np.float64(split_ft))


def load_city(root: Path) -> City:
    """The `City` `save_city` wrote under `root`."""
    with np.load(Path(root) / TODAY, allow_pickle=False) as z:
        flat, offsets = z["lines_flat"], z["lines_offsets"]
        return City(xy=z["xy"], status=z["status"], lines=[flat[a:b] for a, b in zip(offsets[:-1], offsets[1:])])


def save_allowances(root: Path, allow: Allowances, record: dict) -> None:
    """`root`/allowances.json: `allow` and the measurement's `record` (`truth`, `found`, `real`, `fd`)."""
    clash = {"table", "extra", "training"} & set(record)
    if clash:
        raise ValueError(f"save_allowances: the record may not hold {sorted(clash)} (they come from the allowances)")
    _write_json(Path(root) / ALLOWANCES, {"table": allow.table, "extra": float(allow.extra),
                                          "training": list(allow.training), **record})


def load_allowances(root: Path) -> Allowances:
    """The `Allowances` `save_allowances` wrote under `root`."""
    d = json.loads((Path(root) / ALLOWANCES).read_text())
    return Allowances(table=d["table"], extra=float(d["extra"]), training=tuple(d["training"]))


def save_stretch(root: Path, record: dict) -> None:
    """`root`/stretch.json: `record` (`stretch_spread`, `nodes`, `per_sheet`, `source`)."""
    missing = {"stretch_spread", "nodes", "per_sheet", "source"} - set(record)
    if missing:
        raise ValueError(f"save_stretch: the record lacks {sorted(missing)}")
    _write_json(Path(root) / STRETCH, record)


def load_stretch(root: Path) -> float:
    """The stretch spread `save_stretch` wrote under `root`."""
    return float(json.loads((Path(root) / STRETCH).read_text())["stretch_spread"])


def load(root: Path = ROOT) -> tuple[City, Allowances, float]:
    """Everything the placement reads from `root` (default `data/placeref`): today's crossings, the allowances and
    the stretch spread."""
    return load_city(root), load_allowances(root), load_stretch(root)
