"""Human review constraints (`pipeline/inputs/zonereader-reviews/<series>.csv`) and ranked district/block
review queue + static HTML adjudication UI (`review_queue.json`, `review_queue.html`).

Review CSV schema (committed in git under `pipeline/inputs/zonereader-reviews/<series>.csv`):
  kind    'block' | 'blklot' | 'district'
  target  block number (4-digit), single blklot, or semicolon-separated blklots
  code    canonical zoning/height code for this series
  note    optional explanation
"""
from __future__ import annotations

import base64
import csv
import html
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sfzmaps import config
from sfzmaps.zonereader import codes, grid, paths

HARD_OVERRIDE_COST = 500.0


@dataclass(frozen=True)
class ReviewConstraint:
    kind: str       # "block" | "blklot" | "district"
    target: str
    code: str
    note: str = ""


def reviews_csv_path(series: str | None = None) -> Path:
    return paths.REVIEWS_DIR / f"{series or paths.SERIES}.csv"


def load_reviews(series: str | None = None, path: Path | None = None) -> list[ReviewConstraint]:
    """Load hand-verified review constraints for `series` (empty list if CSV does not exist)."""
    s = series or paths.SERIES
    f = Path(path) if path is not None else reviews_csv_path(s)
    if not f.is_file():
        return []
    out: list[ReviewConstraint] = []
    with f.open(newline="") as fh:
        for r in csv.DictReader(fh):
            kind = str(r.get("kind", "")).strip().lower()
            target = str(r.get("target", "")).strip()
            raw_code = str(r.get("code", "")).strip()
            if not kind or not target or not raw_code:
                continue
            code = codes.canon_for_series(raw_code, s)
            if not code:
                continue
            out.append(ReviewConstraint(kind=kind, target=target, code=code, note=str(r.get("note", "")).strip()))
    return out


def resolve_constraint_lots(constraint: ReviewConstraint, blklots: np.ndarray) -> np.ndarray:
    """Return integer lot indices matched by `constraint`."""
    b_arr = np.asarray(blklots, dtype=str)
    if constraint.kind == "block":
        blk = constraint.target.zfill(4)
        return np.flatnonzero(np.char.startswith(b_arr, blk))
    if constraint.kind == "blklot":
        return np.flatnonzero(b_arr == constraint.target)
    if constraint.kind == "district":
        targets = {t.strip() for t in constraint.target.split(";") if t.strip()}
        return np.flatnonzero(np.isin(b_arr, list(targets)))
    raise ValueError(f"unknown review constraint kind {constraint.kind!r}")


def apply_review_constraints(
    U: np.ndarray,
    names: list[str],
    blklots: np.ndarray,
    constraints: list[ReviewConstraint],
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Apply hard unary constraints onto `(U, names)`.  Returns `(U_new, names_new, constrained_lot_mask)`."""
    n = len(U)
    names_out = list(names)
    c2i = {c: i for i, c in enumerate(names_out)}
    constrained = np.zeros(n, dtype=bool)
    if not constraints:
        return U, names_out, constrained

    extra_codes = [c.code for c in constraints if c.code not in c2i]
    if extra_codes:
        for c in dict.fromkeys(extra_codes):
            c2i[c] = len(names_out)
            names_out.append(c)
        pad = np.full((n, len(names_out) - U.shape[1]), 50.0, dtype=U.dtype)
        U = np.concatenate([U, pad], axis=1)
    else:
        U = U.copy()

    for con in constraints:
        idx = resolve_constraint_lots(con, blklots)
        if not len(idx):
            continue
        ci = c2i[con.code]
        U[idx, :] = HARD_OVERRIDE_COST
        U[idx, ci] = 0.0
        constrained[idx] = True
    return U, names_out, constrained


def rank_line_review_queue(
    pdist: np.ndarray,
    pred_codes: np.ndarray,
    blklots: np.ndarray,
    centroids: np.ndarray,
    sup_cnt: np.ndarray,
    con_cnt: np.ndarray,
    conflict_codes: dict[int, list[str]],
    scored_mask: np.ndarray | None = None,
    max_items: int = 300,
) -> list[dict]:
    """Rank solved line-map district components for human review by conflict, missing label, or weak support."""
    n_pd = len(sup_cnt)
    mask = np.ones(len(pdist), dtype=bool) if scored_mask is None else np.asarray(scored_mask, dtype=bool)
    items: list[dict] = []
    for d_id in range(n_pd):
        idx = np.flatnonzero((pdist == d_id) & mask)
        sz = len(idx)
        if sz == 0:
            continue
        is_unk = str(pred_codes[idx[0]]) == "UNKNOWN"
        unlab = is_unk or (sup_cnt[d_id] == 0.0)
        conflicted = (not is_unk) and (con_cnt[d_id] > 0.0)
        weak_sup = (not unlab) and (sup_cnt[d_id] < 10.0) and (sz >= 40)
        risk = (
            (60.0 * sz if is_unk else 0.0)
            + (45.0 * sz * (con_cnt[d_id] / (1.0 + sup_cnt[d_id])) if conflicted else 0.0)
            + (25.0 * sz if (unlab and not is_unk) else 0.0)
            + (12.0 * sz if weak_sup else 0.0)
        )
        if risk <= 0.0:
            continue
        pts = centroids[idx]
        ok = np.all(np.isfinite(pts), axis=1)
        cx, cy = (float(np.median(pts[ok, 0])), float(np.median(pts[ok, 1]))) if ok.any() else (0.0, 0.0)
        blks = sorted({str(b)[:4] for b in blklots[idx]})
        reason = "unknown" if is_unk else ("conflict" if conflicted else ("unlabeled" if unlab else "weak_support"))
        items.append({
            "rank": 0,
            "kind": "district",
            "reason": reason,
            "risk": round(float(risk), 2),
            "lots": int(sz),
            "predicted": str(pred_codes[idx[0]]),
            "alternatives": sorted(set(conflict_codes.get(d_id, []))),
            "blocks": blks[:12],
            "sample_blklots": [str(b) for b in blklots[idx[:20]]],
            "target": ";".join(str(b) for b in blklots[idx]),
            "x": round(cx, 1),
            "y": round(cy, 1),
        })
    items.sort(key=lambda d: -d["risk"])
    out = items[:max_items]
    for rank, it in enumerate(out, 1):
        it["rank"] = rank
    return out


def rank_pattern_review_queue(
    prob: np.ndarray,
    pred_cls: np.ndarray,
    classes: tuple[str, ...],
    blklots: np.ndarray,
    centroids: np.ndarray,
    nbr_prob: np.ndarray | None = None,
    max_items: int = 300,
) -> list[dict]:
    """Rank city blocks of a pattern map (`1921`..`1948`) by posterior entropy, margin, and cross-era disagreement."""
    p = np.clip(prob, 1e-6, 1.0)
    ent = -np.sum(p * np.log(p), axis=1)
    top2 = np.sort(p, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    diff_nbr = np.zeros(len(p), dtype=np.float64)
    if nbr_prob is not None and nbr_prob.shape == p.shape:
        diff_nbr = ((p.argmax(axis=1) != nbr_prob.argmax(axis=1)) & (nbr_prob.max(axis=1) >= 0.85)).astype(np.float64)
    lot_risk = ent + 0.5 * (1.0 - margin) + 0.35 * diff_nbr

    blocks = np.array([str(b)[:4] for b in blklots])
    uniq_blks, inv = np.unique(blocks, return_inverse=True)
    items: list[dict] = []
    for bi, blk in enumerate(uniq_blks):
        idx = np.flatnonzero(inv == bi)
        sz = len(idx)
        score = float(lot_risk[idx].mean()) * float(np.log1p(sz))
        if score <= 0.15:
            continue
        vals, cnts = np.unique(pred_cls[idx], return_counts=True)
        maj = int(vals[int(np.argmax(cnts))])
        mean_p = p[idx].mean(axis=0)
        alt_order = np.argsort(-mean_p)
        alts = [classes[int(c)] for c in alt_order[:3] if int(c) != maj and mean_p[int(c)] >= 0.10]
        pts = centroids[idx]
        ok = np.all(np.isfinite(pts), axis=1)
        cx, cy = (float(np.median(pts[ok, 0])), float(np.median(pts[ok, 1]))) if ok.any() else (0.0, 0.0)
        items.append({
            "rank": 0,
            "kind": "block",
            "reason": "cross_era_change" if diff_nbr[idx].mean() > 0.3 else "low_confidence",
            "risk": round(score, 3),
            "lots": int(sz),
            "predicted": classes[maj],
            "alternatives": alts,
            "blocks": [str(blk)],
            "sample_blklots": [str(b) for b in blklots[idx[:10]]],
            "target": str(blk),
            "x": round(cx, 1),
            "y": round(cy, 1),
        })
    items.sort(key=lambda d: -d["risk"])
    out = items[:max_items]
    for rank, it in enumerate(out, 1):
        it["rank"] = rank
    return out


def _crop_data_uri(ink_img: np.ndarray | None, wx: float, wy: float, half_px: int = 120) -> str:
    if ink_img is None:
        return ""
    cr = grid.to_grid(np.array([[wx, wy]]))[0]
    cx, cy = int(round(cr[0])), int(round(cr[1]))
    h, w = ink_img.shape[:2]
    r0, r1 = max(0, cy - half_px), min(h, cy + half_px)
    c0, c1 = max(0, cx - half_px), min(w, cx + half_px)
    if r1 <= r0 or c1 <= c0:
        return ""
    patch = cv2.cvtColor(ink_img[r0:r1, c0:c1], cv2.COLOR_GRAY2BGR)
    cv2.circle(patch, (cx - c0, cy - r0), 5, (0, 0, 220), 2)
    ok, buf = cv2.imencode(".png", patch)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def write_review_queue(
    folder: Path,
    series: str,
    items: list[dict],
    ink_path: Path | None = None,
    html_limit: int = 100,
) -> tuple[Path, Path]:
    """Write `review_queue.json` and self-contained interactive `review_queue.html` into `folder`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    json_path = folder / "review_queue.json"
    # Keep JSON compact: omit full target lot list when huge (still keep blocks & sample_blklots + target for export)
    json_path.write_text(json.dumps({"series": series, "count": len(items), "items": items}, indent=1) + "\n")

    ink_img = cv2.imread(str(ink_path), cv2.IMREAD_GRAYSCALE) if (ink_path is not None and ink_path.is_file()) else None
    cards = []
    for it in items[:html_limit]:
        uri = _crop_data_uri(ink_img, it["x"], it["y"])
        img_tag = f'<img src="{uri}" width="240" height="240" alt="scan crop">' if uri else ""
        alts = ", ".join(it.get("alternatives") or []) or "none"
        blks = ", ".join(it.get("blocks") or [])
        cards.append(
            f'<div class="card" data-kind="{html.escape(it["kind"])}" data-target="{html.escape(it["target"])}">'
            f'{img_tag}<div class="meta">'
            f'<h3>#{it["rank"]} &middot; {html.escape(it["predicted"])} ({it["lots"]} lots)</h3>'
            f'<p><b>Reason:</b> {html.escape(it["reason"])} (risk {it["risk"]}) &middot; <b>Alts:</b> {html.escape(alts)}</p>'
            f'<p><b>Blocks:</b> {html.escape(blks)}</p>'
            f'<label>Override code: <input class="code-in" value="{html.escape(it["predicted"])}" size="14"></label> '
            f'<label>Note: <input class="note-in" placeholder="optional" size="24"></label> '
            f'<label><input type="checkbox" class="keep-cb"> Save override</label>'
            f'</div></div>'
        )

    doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Zone Reader Review Queue — {html.escape(series)}</title>
<style>
body {{ font-family: -apple-system, system-ui, sans-serif; margin: 20px; background: #f8f7f3; color: #222; }}
.bar {{ position: sticky; top: 0; background: #fff; padding: 12px 16px; border: 1px solid #ddd; margin-bottom: 16px; display: flex; gap: 12px; align-items: center; }}
.card {{ display: flex; gap: 16px; background: #fff; border: 1px solid #ddd; padding: 12px; margin-bottom: 12px; border-radius: 6px; }}
.card img {{ border: 1px solid #ccc; image-rendering: pixelated; }}
button {{ padding: 8px 14px; font-weight: 600; cursor: pointer; }}
</style></head><body>
<div class="bar">
  <strong>{html.escape(series)} Review Queue ({len(items)} flagged, showing top {min(len(items), html_limit)})</strong>
  <button onclick="exportCsv()">Download inputs/zonereader-reviews/{html.escape(series)}.csv</button>
</div>
{"".join(cards)}
<script>
function exportCsv() {{
  const rows = [["kind","target","code","note"]];
  document.querySelectorAll(".card").forEach(c => {{
    if (!c.querySelector(".keep-cb").checked) return;
    const esc = s => '"' + String(s).replace(/"/g, '""') + '"';
    rows.push([c.dataset.kind, c.dataset.target, c.querySelector(".code-in").value.trim(), c.querySelector(".note-in").value.trim()].map(esc));
  }});
  const blob = new Blob([rows.map(r => r.join(",")).join("\\n") + "\\n"], {{type: "text/csv"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "{html.escape(series)}.csv";
  a.click();
}}
</script></body></html>
"""
    html_path = folder / "review_queue.html"
    html_path.write_text(doc)
    return json_path, html_path
