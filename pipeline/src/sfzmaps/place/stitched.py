"""A stitched sheet as a placement into the series frame (ft), and saving a joint fit's placements.

`Stitched` is a placement into frame ft: the sheet's jointly fitted similarity followed by its bend, the bend held
as a `transform.Correction` whose grid is in frame ft on nodes every `probabilistic.GRID_SPACING` page px covering
the page (inherited: the warp's own grid; design §7 replaces it in the per-sheet files with the bend evaluated
exactly).  `to_page` inverts it by damped fixed-point steps as `finefit.Corrected.to_world` does (the best
point kept, `finefit.INVERSE_STEPS`, `finefit.INVERSE_TOL_PX`).  An untied sheet (design §12) is its rough start
with a zero bend.

A saved fit's folder holds fit.json (the fit's numbers), <sheet>.npz (each sheet's similarity and bend grid) and
weights.json (each tie's weight, per evidence class).
"""
import json
import math
from pathlib import Path

import numpy as np

from sfzmaps.place import finefit
from sfzmaps.place.crossings import save_npz
from sfzmaps.place.similarity import Similarity
from sfzmaps.place.stitch import JointFit
from sfzmaps.sheetwarp.probabilistic import GRID_SPACING
from sfzmaps.transform import Correction

NOT_CONVERGED = "the joint fit did not converge (its EM reached the guard)"


class Stitched:
    """a sheet placed into frame ft by its stitch: page px -> sim(px) + bend(px)"""

    def __init__(self, sim: Similarity, bend: Correction, page_shape: tuple[int, int]):
        self.sim = sim
        self.bend = bend
        self.page_shape = tuple(int(v) for v in page_shape)

    def to_world(self, px) -> np.ndarray:
        p = np.atleast_2d(np.asarray(px, float))
        return self.sim.to_world(p) + self.bend.u(p)

    def to_page(self, ft) -> np.ndarray:
        """the px with sim(px) + bend(px) = ft, by damped fixed-point steps (best kept), as finefit.Corrected"""
        w = np.atleast_2d(np.asarray(ft, float))
        if not len(w):
            return np.zeros((0, 2))
        s = self.sim.scale_ft_per_px
        u = self.bend.u
        p = self.sim.to_page(w)

        def err(q, uq):
            return np.linalg.norm(self.sim.to_world(q) + uq - w, axis=1) / s        # page px

        p = self.sim.to_page(w - u(p))
        up = u(p)                     # the bend at the latest p, used by its error and by the next step alike
        best, e = p.copy(), err(p, up)
        for _ in range(finefit.INVERSE_STEPS):
            p = p + 0.5 * (self.sim.to_page(w - up) - p)
            up = u(p)
            ep = err(p, up)
            better = ep < e
            best[better], e[better] = p[better], ep[better]
            if e.max() < finefit.INVERSE_TOL_PX:
                break
        return best


def bend_grid(fit: JointFit, sid: str, page_shape: tuple[int, int]) -> Correction:
    """the sheet's bend in frame ft on nodes every GRID_SPACING page px from (0, 0) past the page's last px (zeros
    for an untied sheet or a fit without a bend)"""
    h, w = page_shape
    cols = math.ceil((w - 1) / GRID_SPACING) + 1
    rows = math.ceil((h - 1) / GRID_SPACING) + 1
    gx, gy = np.meshgrid(np.arange(cols) * float(GRID_SPACING), np.arange(rows) * float(GRID_SPACING))
    u = fit.bend_ft(sid, np.c_[gx.ravel(), gy.ravel()])
    grid = np.stack([u[:, 0].reshape(rows, cols), u[:, 1].reshape(rows, cols)])
    return Correction(grid, float(GRID_SPACING), np.zeros(2))


def _refuse_unconverged(fit: JointFit, what: str) -> None:
    if fit.fitted and not fit.converged:
        raise ValueError(f"{NOT_CONVERGED}: refused for {what}")


def placements(fit: JointFit, sheets: dict) -> dict[str, Stitched]:
    """each sheet's placement; a fit that was fitted and did not converge (its EM reached the guard) is refused"""
    _refuse_unconverged(fit, "placements")
    return {k: Stitched(fit.sims[k], bend_grid(fit, k, sheets[k].shape), sheets[k].shape) for k in fit.names}


def _sheet_file(sid: str) -> str:
    return f"{sid.split('/')[-1]}.npz"


def _without_seconds(families: dict) -> dict:
    """the families' record with each run's wall time left out"""
    return {name: {**fam, "runs": [{k: v for k, v in run.items() if k != "seconds"} for run in fam["runs"]]}
            for name, fam in families.items()}


def save(fit: JointFit, placed: dict[str, Stitched], folder: Path) -> None:
    """fit.json, <sheet>.npz, weights.json; a fit that was fitted and did not converge is refused.  The same fit gives
    the same bytes: no wall times are written (they stay on the JointFit), and the .npz members are dated
    `crossings.NPZ_DATE`."""
    _refuse_unconverged(fit, "saving")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    doc = {"names": fit.names, "bend": fit.bend, "hyper": fit.hyper.as_dict(),
           "bound_F": fit.loglik, "family_bound_F": fit.family_loglik, "families": _without_seconds(fit.families),
           "rounds": fit.rounds, "converged": fit.converged, "fitted": fit.fitted, "untied": fit.untied,
           "components": fit.components,
           "corner_check": fit.corner_check, "bounds": fit.bounds, "on_bound": fit.on_bound,
           "sims": {k: fit.sims[k].as_dict() for k in fit.names},
           "corrections": {k: [float(v) for v in fit.corrections[k]] for k in fit.names},
           "files": {k: _sheet_file(k) for k in fit.names}}
    (folder / "fit.json").write_text(json.dumps(doc, indent=1))
    for k in fit.names:
        st = placed[k]
        save_npz(folder / _sheet_file(k), Gc=st.bend.grid, spacing=st.bend.spacing, origin=st.bend.origin,
                 page_shape=np.array(st.page_shape), ft_per_px=st.sim.scale_ft_per_px,
                 rotation_rad=st.sim.rotation_rad, shift_ft=st.sim.shift_ft, sid=k)
    (folder / "weights.json").write_text(json.dumps({c: [float(v) for v in w] for c, w in fit.weights.items()}))

