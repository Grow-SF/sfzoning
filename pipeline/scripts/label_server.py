"""Fast local keyboard-driven labeling app for all three human-ground-truth training queues:
  1. Pattern Areas  (`pipeline/inputs/hand-labels-training/pattern_areas/*.png` + `index.csv`)
  2. Leader Arrows  (`pipeline/inputs/hand-labels-training/leader_arrows.csv`)
  3. Printed Codes  (`pipeline/inputs/hand-labels-training/code_crops.csv`)

Usage:
  cd pipeline && uv run python scripts/label_server.py [--port 8765]

Every answer/mask is written atomically under `pipeline/inputs/hand-labels-training/` the instant you
finish a rectangle, polygon, brush stroke, fill, keypress, or click.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
import os
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from sfzmaps import config

QUEUE_DIR = config.DATA_DIR / "hand-label-queues"
PROPOSALS_DIR = QUEUE_DIR / "pattern_areas" / "proposals"
SAVE_DIR = config.INPUTS_DIR / "hand-labels-training"
AREAS_DIR = SAVE_DIR / "pattern_areas"
LOCK = threading.Lock()
AUTH_TOKEN = ""

AREA_CLASSES = ["1R", "2R", "C", "LI", "HI", "U"]

SCHEMAS = {
    "leaders": (
        "leader_arrows.csv",
        ["id", "series", "sheet", "wx", "wy", "page_x", "page_y", "quarter", "print_idx",
         "status", "dx_ft", "dy_ft", "at"],
    ),
    "codes": (
        "code_crops.csv",
        ["id", "series", "sheet", "wx", "wy", "page_x", "page_y", "quarter", "print_idx",
         "is_height", "code", "rot_deg", "status", "at"],
    ),
}

AREA_INDEX_COLS = ["id", "series", "sheet", "quarter", "status", "labeled_pct", "classes", "at"]


def _load_answers(queue: str) -> dict[str, dict]:
    if queue == "areas":
        f = AREAS_DIR / "index.csv"
        if not f.is_file():
            return {}
        out: dict[str, dict] = {}
        with f.open(newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("id"):
                    out[row["id"]] = row
        return out
    fname, _ = SCHEMAS[queue]
    f = SAVE_DIR / fname
    if not f.is_file():
        return {}
    out = {}
    with f.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("id"):
                out[row["id"]] = row
    return out


def _save_answer(queue: str, row: dict) -> dict[str, dict]:
    fname, cols = SCHEMAS[queue]
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    f = SAVE_DIR / fname
    with LOCK:
        cur = _load_answers(queue)
        row = {c: str(row.get(c, "")) for c in cols}
        row["at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cur[row["id"]] = row
        tmp = f.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for cid in sorted(cur.keys()):
                w.writerow({c: cur[cid].get(c, "") for c in cols})
        os.replace(tmp, f)
        return cur


def _save_area_mask(body: dict) -> dict[str, dict]:
    tid = str(body["id"])
    size = int(body.get("size_px", 400))
    status = str(body.get("status", "ok"))
    raw = base64.b64decode(body["mask_b64"]) if body.get("mask_b64") else None

    AREAS_DIR.mkdir(parents=True, exist_ok=True)
    with LOCK:
        mask_path = AREAS_DIR / f"{tid}.png"
        labeled_pct = 0.0
        present: list[str] = []
        if raw is not None and len(raw) == size * size:
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(size, size)
            valid = arr < len(AREA_CLASSES)
            clean = np.where(valid, arr, np.uint8(255))
            tmp_png = AREAS_DIR / f".{tid}.png.tmp"
            Image.fromarray(clean, mode="L").save(tmp_png, format="PNG")
            os.replace(tmp_png, mask_path)
            labeled_pct = float(valid.mean() * 100.0)
            present = [AREA_CLASSES[c] for c in range(len(AREA_CLASSES)) if (clean == c).any()]
        elif status == "skip":
            clean = np.full((size, size), 255, dtype=np.uint8)
            tmp_png = AREAS_DIR / f".{tid}.png.tmp"
            Image.fromarray(clean, mode="L").save(tmp_png, format="PNG")
            os.replace(tmp_png, mask_path)

        cur = _load_answers("areas")
        if status == "ok" and labeled_pct < 0.1:
            cur.pop(tid, None)
            if mask_path.is_file():
                mask_path.unlink()
        else:
            cur[tid] = {
                "id": tid,
                "series": str(body.get("series", "")),
                "sheet": str(body.get("sheet", "")),
                "quarter": str(body.get("quarter", "")),
                "status": status,
                "labeled_pct": f"{labeled_pct:.1f}",
                "classes": "+".join(present),
                "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        idx_file = AREAS_DIR / "index.csv"
        tmp_csv = idx_file.with_suffix(".csv.tmp")
        with tmp_csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=AREA_INDEX_COLS)
            w.writeheader()
            for cid in sorted(cur.keys()):
                w.writerow({c: cur[cid].get(c, "") for c in AREA_INDEX_COLS})
        os.replace(tmp_csv, idx_file)
        return cur


def _load_area_mask_b64(tid: str) -> str | None:
    p = AREAS_DIR / f"{tid}.png"
    if not p.is_file():
        return None
    arr = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _load_area_proposal_b64(tid: str) -> str | None:
    p = PROPOSALS_DIR / f"{tid}.png"
    if not p.is_file():
        return None
    arr = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
    return base64.b64encode(arr.tobytes()).decode("ascii")


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>SF Zoning — Hand-Labeling Studio</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #14161a; color: #eceef2; }
  header { display: flex; align-items: center; gap: 12px; padding: 10px 18px; background: #1d2128; border-bottom: 1px solid #2e3440; position: sticky; top: 0; z-index: 10; }
  .tab { padding: 7px 14px; border-radius: 6px; border: 1px solid #353c4a; background: #242933; color: #cfd6e4; cursor: pointer; font-weight: 600; font-size: 13px; }
  .tab.active { background: #3b82f6; border-color: #60a5fa; color: #fff; }
  .pill { margin-left: auto; font-size: 13px; color: #9fb0c8; }
  .pill b { color: #fff; }
  main { max-width: 1340px; margin: 14px auto; padding: 0 18px 40px; }
  .toolbar { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; background: #1d2128; padding: 9px 14px; border-radius: 8px; border: 1px solid #2e3440; font-size: 13px; }
  .toolbar button, .btn { padding: 6px 11px; border-radius: 5px; border: 1px solid #3d4656; background: #272d38; color: #e6ebf5; cursor: pointer; font-size: 13px; font-weight: 600; }
  .toolbar button:hover, .btn:hover { background: #343d4d; }
  .btn.primary { background: #2563eb; border-color: #60a5fa; color: #fff; }
  .btn.danger { background: #7f1d1d; border-color: #ef4444; color: #fecaca; }
  .btn.ok { background: #15803d; border-color: #22c55e; color: #fff; }
  .btn.active-tool { background: #2563eb; border-color: #93c5fd; color: #fff; }
  .stage { display: flex; gap: 18px; align-items: flex-start; flex-wrap: wrap; }
  .canvas-box { position: relative; background: #fff; border: 2px solid #3b4454; overflow: hidden; user-select: none; }
  .canvas-box img, .canvas-box canvas { display: block; }
  .side { flex: 1; min-width: 340px; max-width: 520px; background: #1d2128; border: 1px solid #2e3440; border-radius: 8px; padding: 14px; }
  .meta-line { font-size: 13px; color: #a7b4c9; margin: 0 0 10px; line-height: 1.5; }
  .meta-line b { color: #f3f6fb; }
  .keys { display: grid; grid-template-columns: repeat(2, minmax(135px, 1fr)); gap: 7px; margin: 10px 0; }
  .key-btn { display: flex; align-items: center; gap: 8px; padding: 8px 10px; border-radius: 6px; border: 1px solid #3d4656; background: #252b36; color: #f1f5f9; cursor: pointer; font-weight: 600; font-size: 13px; text-align: left; }
  .key-btn:hover { background: #334155; border-color: #60a5fa; }
  .key-btn.selected { background: #1e3a8a; border-color: #93c5fd; box-shadow: 0 0 0 1px #93c5fd; }
  .swatch { width: 14px; height: 14px; border-radius: 3px; flex-shrink: 0; border: 1px solid rgba(255,255,255,0.45); }
  kbd { display: inline-block; min-width: 22px; text-align: center; padding: 2px 5px; border-radius: 4px; background: #0f172a; border: 1px solid #475569; color: #93c5fd; font-family: ui-monospace, monospace; font-size: 11px; }
  .code-input { width: 100%; padding: 11px 12px; font-size: 20px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; border-radius: 6px; border: 2px solid #475569; background: #0f172a; color: #fff; outline: none; }
  .code-input:focus { border-color: #60a5fa; }
  .quick-grid { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
  .quick-chip { padding: 5px 9px; border-radius: 5px; border: 1px solid #3d4656; background: #252b36; color: #e2e8f0; cursor: pointer; font-family: ui-monospace, monospace; font-size: 12px; font-weight: 600; }
  .quick-chip:hover { background: #334155; border-color: #60a5fa; }
  .legend-img { width: 100%; border-radius: 6px; border: 1px solid #3d4656; margin-top: 8px; cursor: zoom-in; }
  .dual-wrap { display: flex; gap: 12px; flex-wrap: wrap; }
  .crop-panel { position: relative; background: #fff; border: 2px solid #3b4454; border-radius: 8px; overflow: hidden; width: 320px; height: 320px; }
  .crop-panel img { width: 100%; height: 100%; display: block; object-fit: contain; }
  .crop-label { position: absolute; top: 6px; left: 8px; background: rgba(15,23,42,0.82); color: #e2e8f0; padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 600; pointer-events: none; }
  .crosshair { position: absolute; left: 50%; top: 50%; width: 18px; height: 18px; margin: -9px 0 0 -9px; pointer-events: none; }
  .crosshair::before, .crosshair::after { content: ""; position: absolute; background: rgba(220, 38, 38, 0.85); }
  .crosshair::before { left: 8px; top: 0; width: 2px; height: 18px; }
  .crosshair::after { top: 8px; left: 0; height: 2px; width: 18px; }
  .status-banner { padding: 8px 11px; border-radius: 6px; background: #1e293b; border: 1px solid #334155; font-size: 12px; margin-top: 9px; color: #cbd5e1; line-height: 1.5; }
  .row-controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin: 8px 0; }
  .flash { position: fixed; bottom: 18px; right: 18px; background: #16a34a; color: #fff; padding: 8px 14px; border-radius: 6px; font-weight: 600; font-size: 13px; opacity: 0; transition: opacity 0.15s; pointer-events: none; z-index: 50; }
  .flash.show { opacity: 1; }
  svg.overlay { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
  @media (max-width: 720px) {
    header { padding: 8px 10px; gap: 6px; flex-wrap: wrap; }
    .tab { padding: 7px 10px; font-size: 12px; flex: 1; text-align: center; }
    .pill, kbd { display: none; }
    main { margin: 8px auto; padding: 0 8px 28px; }
    .toolbar { padding: 7px 8px; gap: 6px; font-size: 12px; }
    .toolbar button { padding: 8px 10px; font-size: 12px; }
    .stage { flex-direction: column; gap: 10px; }
    .dual-wrap { width: 100%; gap: 8px; flex-wrap: nowrap; }
    .crop-panel { width: calc(50% - 4px); height: auto; aspect-ratio: 1 / 1; }
    .side { min-width: 0; max-width: none; width: 100%; padding: 11px; }
    .code-input { font-size: 22px; padding: 12px; }
    .btn { min-height: 44px; font-size: 14px; }
    .quick-chip { padding: 9px 12px; font-size: 14px; }
  }
</style>
</head>
<body>
<header>
  <button class="tab active" data-q="areas" onclick="switchQueue('areas')">1. Pattern Areas <span id="cnt-areas"></span></button>
  <button class="tab" data-q="leaders" onclick="switchQueue('leaders')">2. Leader Arrows <span id="cnt-leaders"></span></button>
  <button class="tab" data-q="codes" onclick="switchQueue('codes')">3. Printed Codes <span id="cnt-codes"></span></button>
  <div class="pill">Saved immediately to <b>pipeline/inputs/hand-labels-training/</b></div>
</header>
<main>
  <div class="toolbar">
    <button onclick="goPrev()"><kbd>←</kbd> Prev</button>
    <button onclick="goNext()"><kbd>→</kbd> Next</button>
    <button onclick="jumpNextUnlabeled()">Next Unlabeled</button>
    <label style="display:flex;align-items:center;gap:5px;margin-left:6px;">
      <input type="checkbox" id="chk-unlabeled" checked> Unlabeled only on advance
    </label>
    <button id="btn-outline" onclick="toggleOverlay()"><kbd>O</kbd> Overlay: ON</button>
    <button id="btn-rot" style="display:none" onclick="rotateCode(90)"><kbd>Tab</kbd> Rotate 90°</button>
    <span style="margin-left:auto" id="progress-text"></span>
  </div>
  <div id="content"></div>
</main>
<div id="flash" class="flash">Saved</div>
<script>
const AREA_CLASSES = [
  { id: 0, key: "1", code: "1R", desc: "Single diagonal lines (///)", rgb: [59, 130, 246], hex: "#3b82f6" },
  { id: 1, key: "2", code: "2R", desc: "Blank white", rgb: [250, 204, 21], hex: "#facc15" },
  { id: 2, key: "3", code: "C",  desc: "Solid black", rgb: [239, 68, 68], hex: "#ef4444" },
  { id: 3, key: "4", code: "LI", desc: "Diagonal cross-hatch (XXX)", rgb: [168, 85, 247], hex: "#a855f7" },
  { id: 4, key: "5", code: "HI", desc: "Square grid (horiz + vert)", rgb: [249, 115, 22], hex: "#f97316" },
  { id: 5, key: "6", code: "U",  desc: "Checkerboard (black/white sq)", rgb: [20, 184, 166], hex: "#14b8a6" },
  { id: 255, key: "0", code: "ERASE", desc: "Unlabeled / park / water / unsure", rgb: [0, 0, 0], hex: "#334155" },
];

const STATE = {
  queue: "areas",
  cases: { areas: [], leaders: [], codes: [] },
  answers: { areas: {}, leaders: {}, codes: {} },
  idx: { areas: 0, leaders: 0, codes: 0 },
  showOverlay: true,
  rotDeg: 0,
  // Clean zero-heuristic area painter state
  areaClass: 0,
  areaTool: "rect",    // "rect" (click-drag straight rectangle), "polygon", or "brush"
  brushRadius: 20,     // in tile coords (400x400)
  opacity: 0.42,
  mask: null,          // Uint8Array(size * size)
  proposalMask: null,  // Uint8Array(size * size) from PatternNet v1 (draft only, never auto-saved)
  isDraftProposal: false,
  maskSize: 400,
  undoStack: [],
  rectStart: null,     // {x, y} when dragging a rectangle
  polyPts: [],         // [{x, y}] in tile coords
  mousePt: null,       // {x, y} in tile coords
  painting: false,
  lastBrushPt: null,
  bgImg: null,
  loadedTileId: null,
};

const QUICK_CODES = {
  early: ["R-1", "R-1-D", "R-2", "R-3", "R-3.5", "R-4", "R-5", "C-1", "C-2", "C-3", "C-3-O", "C-3-R", "C-3-G", "C-3-S", "C-M", "M-1", "M-2", "P"],
  modern: ["RH-1", "RH-1(D)", "RH-1(S)", "RH-2", "RH-3", "RM-1", "RM-2", "RM-3", "RM-4", "RC-3", "RC-4", "NC-1", "NC-2", "NC-3", "NC-S", "C-2", "C-3-O", "C-3-R", "C-3-G", "C-3-S", "C-M", "M-1", "M-2", "P", "SLR", "SLI", "RED", "SSO"],
  height: ["OS", "40-X", "50-X", "65-A", "65-B", "65-D", "65-X", "80-B", "80-D", "80-E", "80-X", "105-E", "130-E", "130-F", "150-S", "200-R", "200-S", "300-S", "350-S", "400-S", "450-S", "500-S", "550-S"],
};

function flash(msg) {
  const el = document.getElementById("flash");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(window._ft);
  window._ft = setTimeout(() => el.classList.remove("show"), 650);
}

async function init() {
  const res = await fetch("/api/init");
  const data = await res.json();
  STATE.cases = data.cases;
  STATE.answers = data.answers;
  for (const q of ["areas", "leaders", "codes"]) {
    const first = STATE.cases[q].findIndex(c => !STATE.answers[q][c.id]);
    STATE.idx[q] = first >= 0 ? first : 0;
  }
  updateHeaderCounts();
  const params = new URLSearchParams(window.location.search);
  const startTab = params.get("tab");
  if (startTab && ["areas", "leaders", "codes"].includes(startTab)) {
    switchQueue(startTab);
  } else {
    render();
  }
}

function updateHeaderCounts() {
  for (const q of ["areas", "leaders", "codes"]) {
    const done = Object.keys(STATE.answers[q]).length;
    const tot = STATE.cases[q].length;
    document.getElementById("cnt-" + q).textContent = `(${done}/${tot})`;
  }
}

function switchQueue(q) {
  STATE.queue = q;
  STATE.rotDeg = 0;
  STATE.polyPts = [];
  STATE.rectStart = null;
  STATE.loadedTileId = null;
  document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b.dataset.q === q));
  document.getElementById("btn-rot").style.display = q === "codes" ? "" : "none";
  render();
}

function toggleOverlay() {
  STATE.showOverlay = !STATE.showOverlay;
  document.getElementById("btn-outline").innerHTML = `<kbd>O</kbd> Overlay: ${STATE.showOverlay ? "ON" : "OFF"}`;
  if (STATE.queue === "areas") drawAreaCanvas();
  else render();
}

function rotateCode(delta) {
  STATE.rotDeg = (STATE.rotDeg + delta + 360) % 360;
  render();
}

function goPrev() {
  const q = STATE.queue;
  if (STATE.idx[q] > 0) { STATE.idx[q]--; STATE.rotDeg = 0; STATE.polyPts = []; STATE.rectStart = null; STATE.loadedTileId = null; render(); }
}

function goNext() {
  const q = STATE.queue;
  if (STATE.idx[q] + 1 < STATE.cases[q].length) { STATE.idx[q]++; STATE.rotDeg = 0; STATE.polyPts = []; STATE.rectStart = null; STATE.loadedTileId = null; render(); }
}

function jumpNextUnlabeled() {
  const q = STATE.queue;
  const arr = STATE.cases[q];
  const ans = STATE.answers[q];
  for (let i = STATE.idx[q] + 1; i < arr.length; i++) {
    if (!ans[arr[i].id]) { STATE.idx[q] = i; STATE.rotDeg = 0; STATE.polyPts = []; STATE.rectStart = null; STATE.loadedTileId = null; render(); return; }
  }
  for (let i = 0; i <= STATE.idx[q]; i++) {
    if (!ans[arr[i].id]) { STATE.idx[q] = i; STATE.rotDeg = 0; STATE.polyPts = []; STATE.rectStart = null; STATE.loadedTileId = null; render(); return; }
  }
  flash("All items in this queue are labeled!");
}

function advanceAfterSave() {
  if (document.getElementById("chk-unlabeled").checked) jumpNextUnlabeled();
  else goNext();
}

async function saveRow(q, row, labelMsg) {
  const res = await fetch("/api/save/" + q, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(row),
  });
  const data = await res.json();
  STATE.answers[q] = data.answers;
  updateHeaderCounts();
  flash(labelMsg || "Saved");
}

function render() {
  const q = STATE.queue;
  const arr = STATE.cases[q];
  const el = document.getElementById("content");
  if (!arr.length) { el.innerHTML = "<p>No cases in queue yet.</p>"; return; }
  const i = STATE.idx[q];
  const c = arr[i];
  const cur = STATE.answers[q][c.id] || null;
  const done = Object.keys(STATE.answers[q]).length;
  document.getElementById("progress-text").textContent = `Item ${i + 1} / ${arr.length}  ·  Completed ${done} / ${arr.length}`;

  if (q === "areas") renderAreas(el, c, cur);
  else if (q === "leaders") renderLeader(el, c, cur);
  else renderCode(el, c, cur);
}

// =========================================================================
// TAB 1: CLEAN PATTERN AREA PAINTER (Drag Rectangle + Polygon + Brush + Fill)
// =========================================================================
const DISP_PX = 600;

function uint8ToB64(arr) {
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < arr.length; i += chunk) {
    bin += String.fromCharCode.apply(null, arr.subarray(i, i + chunk));
  }
  return btoa(bin);
}

function b64ToUint8(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function pushUndo() {
  if (!STATE.mask) return;
  STATE.undoStack.push(new Uint8Array(STATE.mask));
  if (STATE.undoStack.length > 30) STATE.undoStack.shift();
}

function areaUndo() {
  if (!STATE.undoStack.length) { flash("Nothing to undo"); return; }
  STATE.mask = STATE.undoStack.pop();
  STATE.polyPts = [];
  STATE.rectStart = null;
  drawAreaCanvas();
  persistAreaMask("Undid");
}

function setAreaClass(cid) {
  STATE.areaClass = cid;
  updateAreaButtons();
  drawAreaCanvas();
}

function setAreaTool(tool) {
  STATE.areaTool = tool;
  STATE.polyPts = [];
  STATE.rectStart = null;
  updateAreaButtons();
  drawAreaCanvas();
}

function updateAreaButtons() {
  document.querySelectorAll(".area-cls-btn").forEach(b => {
    b.classList.toggle("selected", parseInt(b.dataset.cid, 10) === STATE.areaClass);
  });
  const br_btn = document.getElementById("tool-rect");
  const bp = document.getElementById("tool-poly");
  const bb = document.getElementById("tool-brush");
  if (br_btn) br_btn.classList.toggle("active-tool", STATE.areaTool === "rect");
  if (bp) bp.classList.toggle("active-tool", STATE.areaTool === "polygon");
  if (bb) bb.classList.toggle("active-tool", STATE.areaTool === "brush");
  const br = document.getElementById("brush-val");
  if (br) br.textContent = STATE.brushRadius + " px";
}

function areaStatsText() {
  if (!STATE.mask) return "loading…";
  const counts = [0, 0, 0, 0, 0, 0];
  let labeled = 0;
  for (let i = 0; i < STATE.mask.length; i++) {
    const v = STATE.mask[i];
    if (v < 6) { counts[v]++; labeled++; }
  }
  const pct = (labeled * 100 / STATE.mask.length).toFixed(1);
  const parts = [];
  for (let c = 0; c < 6; c++) {
    if (counts[c] > 0) parts.push(`${AREA_CLASSES[c].code} ${(counts[c]*100/STATE.mask.length).toFixed(0)}%`);
  }
  return labeled ? `${pct}% covered (${parts.join(", ")})` : "0% (blank)";
}

function fillWholeTile() {
  if (!STATE.mask) return;
  pushUndo();
  STATE.mask.fill(STATE.areaClass);
  STATE.polyPts = [];
  STATE.rectStart = null;
  drawAreaCanvas();
  const cls = AREA_CLASSES.find(x => x.id === STATE.areaClass);
  persistAreaMask(`Filled tile → ${cls.code}`);
}

function loadProposalMask() {
  if (!STATE.proposalMask) { flash("No PatternNet proposal for this tile"); return; }
  pushUndo();
  STATE.mask = new Uint8Array(STATE.proposalMask);
  STATE.isDraftProposal = true;
  STATE.polyPts = [];
  STATE.rectStart = null;
  const stEl = document.getElementById("area-stats");
  if (stEl) stEl.textContent = "PatternNet draft (unsaved) · " + areaStatsText();
  drawAreaCanvas();
  flash("Loaded PatternNet proposal (press S to confirm)");
}

function clearWholeTile() {
  if (!STATE.mask) return;
  pushUndo();
  STATE.mask.fill(255);
  STATE.polyPts = [];
  STATE.rectStart = null;
  drawAreaCanvas();
  persistAreaMask("Cleared tile");
}

function fillRect(p0, p1, val) {
  const N = STATE.maskSize;
  const x0 = Math.max(0, Math.min(N - 1, Math.round(Math.min(p0.x, p1.x))));
  const x1 = Math.max(0, Math.min(N - 1, Math.round(Math.max(p0.x, p1.x))));
  const y0 = Math.max(0, Math.min(N - 1, Math.round(Math.min(p0.y, p1.y))));
  const y1 = Math.max(0, Math.min(N - 1, Math.round(Math.max(p0.y, p1.y))));
  if (x1 - x0 < 2 || y1 - y0 < 2) return false;
  pushUndo();
  for (let y = y0; y <= y1; y++) {
    const off = y * N;
    for (let x = x0; x <= x1; x++) STATE.mask[off + x] = val;
  }
  return true;
}

function paintDisk(cx, cy, r, val) {
  const N = STATE.maskSize;
  const x0 = Math.max(0, Math.floor(cx - r));
  const x1 = Math.min(N - 1, Math.ceil(cx + r));
  const y0 = Math.max(0, Math.floor(cy - r));
  const y1 = Math.min(N - 1, Math.ceil(cy + r));
  const r2 = r * r;
  for (let y = y0; y <= y1; y++) {
    const dy = y - cy;
    const rowOff = y * N;
    for (let x = x0; x <= x1; x++) {
      const dx = x - cx;
      if (dx * dx + dy * dy <= r2) STATE.mask[rowOff + x] = val;
    }
  }
}

function paintSegment(p0, p1, r, val) {
  const dist = Math.hypot(p1.x - p0.x, p1.y - p0.y);
  const steps = Math.max(1, Math.ceil(dist / Math.max(2, r * 0.35)));
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    paintDisk(p0.x + (p1.x - p0.x) * t, p0.y + (p1.y - p0.y) * t, r, val);
  }
}

function closeAndFillPolygon() {
  const pts = STATE.polyPts;
  if (pts.length < 3 || !STATE.mask) { STATE.polyPts = []; drawAreaCanvas(); return; }
  pushUndo();
  const N = STATE.maskSize;
  const off = document.createElement("canvas");
  off.width = N;
  off.height = N;
  const octx = off.getContext("2d");
  octx.clearRect(0, 0, N, N);
  octx.fillStyle = "#ffffff";
  octx.beginPath();
  octx.moveTo(pts[0].x, pts[0].y);
  for (let i = 1; i < pts.length; i++) octx.lineTo(pts[i].x, pts[i].y);
  octx.closePath();
  octx.fill();
  const imgData = octx.getImageData(0, 0, N, N).data;
  const val = STATE.areaClass;
  for (let i = 0; i < N * N; i++) {
    if (imgData[i * 4 + 3] >= 128) STATE.mask[i] = val;
  }
  STATE.polyPts = [];
  drawAreaCanvas();
  const cls = AREA_CLASSES.find(x => x.id === val);
  persistAreaMask(`Painted ${cls.code} polygon`);
}

async function persistAreaMask(msg, status = "ok") {
  const c = STATE.cases.areas[STATE.idx.areas];
  if (!c || !STATE.mask) return;
  STATE.isDraftProposal = false;
  const stEl = document.getElementById("area-stats");
  if (stEl) stEl.textContent = areaStatsText();
  const res = await fetch("/api/save_area", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      id: c.id, series: c.series, sheet: c.sheet, quarter: c.quarter,
      size_px: STATE.maskSize, status,
      mask_b64: status === "skip" ? "" : uint8ToB64(STATE.mask),
    }),
  });
  const data = await res.json();
  STATE.answers.areas = data.answers;
  updateHeaderCounts();
  const done = Object.keys(STATE.answers.areas).length;
  document.getElementById("progress-text").textContent = `Item ${STATE.idx.areas + 1} / ${STATE.cases.areas.length}  ·  Completed ${done} / ${STATE.cases.areas.length}`;
  if (msg) flash(msg);
}

async function skipAreaTile() {
  await persistAreaMask("Skipped tile", "skip");
  advanceAfterSave();
}

async function doneAndNextArea() {
  if (STATE.polyPts.length >= 3) closeAndFillPolygon();
  await persistAreaMask("Saved tile");
  advanceAfterSave();
}

function canvasToTile(ev, canvas) {
  const rect = canvas.getBoundingClientRect();
  const N = STATE.maskSize;
  let x = ((ev.clientX - rect.left) / rect.width) * N;
  let y = ((ev.clientY - rect.top) / rect.height) * N;
  if (x <= 2) x = 0;
  else if (x >= N - 3) x = N - 1;
  if (y <= 2) y = 0;
  else if (y >= N - 3) y = N - 1;
  return { x, y };
}

function drawAreaCanvas() {
  const canvas = document.getElementById("area-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (STATE.bgImg && STATE.bgImg.complete) {
    ctx.drawImage(STATE.bgImg, 0, 0, W, H);
  }
  const N = STATE.maskSize;
  const scale = W / N;

  // Draw clean user mask tint only (zero heuristic outlines!)
  if (STATE.showOverlay && STATE.mask) {
    const off = document.createElement("canvas");
    off.width = N; off.height = N;
    const octx = off.getContext("2d");
    const idata = octx.createImageData(N, N);
    const d = idata.data;
    const alpha = Math.round(STATE.opacity * 255);
    const pal = AREA_CLASSES.map(c => c.rgb);
    for (let i = 0; i < N * N; i++) {
      const v = STATE.mask[i];
      if (v < 6) {
        const rgb = pal[v];
        const j = i * 4;
        d[j] = rgb[0]; d[j + 1] = rgb[1]; d[j + 2] = rgb[2]; d[j + 3] = alpha;
      }
    }
    octx.putImageData(idata, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, W, H);
    ctx.imageSmoothingEnabled = true;
  }

  // Draw live drag-rectangle preview
  if (STATE.areaTool === "rect" && STATE.rectStart && STATE.mousePt) {
    const cls = AREA_CLASSES.find(x => x.id === STATE.areaClass);
    const rx = Math.min(STATE.rectStart.x, STATE.mousePt.x) * scale;
    const ry = Math.min(STATE.rectStart.y, STATE.mousePt.y) * scale;
    const rw = Math.abs(STATE.mousePt.x - STATE.rectStart.x) * scale;
    const rh = Math.abs(STATE.mousePt.y - STATE.rectStart.y) * scale;
    ctx.save();
    ctx.fillStyle = cls.id === 255 ? "rgba(15,23,42,0.28)" : cls.hex + "44";
    ctx.strokeStyle = cls.id === 255 ? "#f8fafc" : cls.hex;
    ctx.lineWidth = 2.5;
    ctx.setLineDash([6, 4]);
    ctx.fillRect(rx, ry, rw, rh);
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.restore();
  }

  // Draw active polygon preview
  if (STATE.areaTool === "polygon" && STATE.polyPts.length > 0) {
    const cls = AREA_CLASSES.find(x => x.id === STATE.areaClass);
    ctx.save();
    ctx.strokeStyle = cls.id === 255 ? "#f8fafc" : cls.hex;
    ctx.fillStyle = cls.id === 255 ? "rgba(15,23,42,0.25)" : cls.hex + "44";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(STATE.polyPts[0].x * scale, STATE.polyPts[0].y * scale);
    for (let i = 1; i < STATE.polyPts.length; i++) {
      ctx.lineTo(STATE.polyPts[i].x * scale, STATE.polyPts[i].y * scale);
    }
    if (STATE.mousePt) ctx.lineTo(STATE.mousePt.x * scale, STATE.mousePt.y * scale);
    ctx.stroke();
    if (STATE.polyPts.length >= 2) {
      ctx.closePath();
      ctx.fill();
    }
    for (let i = 0; i < STATE.polyPts.length; i++) {
      const px = STATE.polyPts[i].x * scale, py = STATE.polyPts[i].y * scale;
      ctx.beginPath();
      ctx.arc(px, py, i === 0 ? 6 : 4, 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? "#22c55e" : "#ffffff";
      ctx.fill();
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.restore();
  }

  // Draw brush cursor preview
  if (STATE.areaTool === "brush" && STATE.mousePt) {
    const cls = AREA_CLASSES.find(x => x.id === STATE.areaClass);
    ctx.save();
    ctx.beginPath();
    ctx.arc(STATE.mousePt.x * scale, STATE.mousePt.y * scale, STATE.brushRadius * scale, 0, Math.PI * 2);
    ctx.strokeStyle = cls.id === 255 ? "#ef4444" : cls.hex;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.restore();
  }
}

async function loadTileIntoPainter(c) {
  STATE.maskSize = c.size_px || 400;
  STATE.mask = new Uint8Array(STATE.maskSize * STATE.maskSize);
  STATE.mask.fill(255);
  STATE.proposalMask = null;
  STATE.isDraftProposal = false;
  STATE.undoStack = [];
  STATE.polyPts = [];
  STATE.rectStart = null;
  STATE.loadedTileId = c.id;

  const img = new Image();
  img.onload = () => { STATE.bgImg = img; drawAreaCanvas(); };
  img.src = "/img/" + c.img;

  const res = await fetch("/api/area_mask/" + c.id);
  const data = await res.json();
  if (data.proposal_b64) {
    const parr = b64ToUint8(data.proposal_b64);
    if (parr.length === STATE.mask.length) STATE.proposalMask = parr;
  }
  if (data.mask_b64) {
    const arr = b64ToUint8(data.mask_b64);
    if (arr.length === STATE.mask.length) STATE.mask = arr;
  }
  const propBtn = document.getElementById("btn-proposal");
  if (propBtn) propBtn.style.display = STATE.proposalMask ? "" : "none";
  const stEl = document.getElementById("area-stats");
  if (stEl) {
    stEl.textContent = areaStatsText() + (!data.mask_b64 && STATE.proposalMask ? "  ·  (Press G to load PatternNet draft)" : "");
    stEl.style.color = "#4ade80";
  }
  drawAreaCanvas();
}

function renderAreas(el, c, cur) {
  el.innerHTML = `
    <div class="stage">
      <div id="area-pad" style="padding:28px;background:#1a1f27;border:1px dashed #334155;cursor:crosshair;user-select:none;">
        <div class="canvas-box" style="width:${DISP_PX}px;height:${DISP_PX}px;cursor:crosshair">
          <canvas id="area-canvas" width="${DISP_PX}" height="${DISP_PX}"></canvas>
        </div>
      </div>
      <div class="side">
        <p class="meta-line">
          <b>Era:</b> ${c.series} &nbsp;·&nbsp; <b>Sheet:</b> ${c.sheet} &nbsp;·&nbsp; <b>Quarter:</b> ${["NW","NE","SW","SE"][c.quarter]}<br>
          <b>Tile:</b> ${c.id} (1,000 × 1,000 ft)<br>
          <b>Painted:</b> <span id="area-stats" style="color:#4ade80">${cur ? (cur.status === "skip" ? "SKIPPED" : cur.labeled_pct + "% (" + cur.classes + ")") : "0% (blank)"}</span>
        </p>

        <div class="row-controls">
          <button id="tool-rect" class="btn ${STATE.areaTool === "rect" ? "active-tool" : ""}" onclick="setAreaTool('rect')"><kbd>R</kbd> Rectangle</button>
          <button id="tool-poly" class="btn ${STATE.areaTool === "polygon" ? "active-tool" : ""}" onclick="setAreaTool('polygon')"><kbd>P</kbd> Polygon</button>
          <button id="tool-brush" class="btn ${STATE.areaTool === "brush" ? "active-tool" : ""}" onclick="setAreaTool('brush')"><kbd>B</kbd> Brush</button>
          <button class="btn" onclick="fillWholeTile()"><kbd>F</kbd> Fill Tile</button>
          <button id="btn-proposal" class="btn primary" style="display:none" onclick="loadProposalMask()"><kbd>G</kbd> PatternNet Draft</button>
          <button class="btn" onclick="areaUndo()"><kbd>Z</kbd> Undo</button>
          <button class="btn danger" onclick="clearWholeTile()">Clear</button>
        </div>

        <div class="row-controls" style="font-size:12px;color:#94a3b8">
          <label>Brush <kbd>[</kbd><kbd>]</kbd>: <input type="range" min="6" max="60" value="${STATE.brushRadius}" oninput="STATE.brushRadius=parseInt(this.value,10);updateAreaButtons();drawAreaCanvas()" style="width:85px;vertical-align:middle"> <span id="brush-val">${STATE.brushRadius} px</span></label>
          <label style="margin-left:auto">Tint: <input type="range" min="10" max="75" value="${Math.round(STATE.opacity*100)}" oninput="STATE.opacity=parseInt(this.value,10)/100;drawAreaCanvas()" style="width:75px;vertical-align:middle"></label>
        </div>

        <div class="keys">
          ${AREA_CLASSES.map(cls => `
            <button class="key-btn area-cls-btn ${STATE.areaClass === cls.id ? "selected" : ""}" data-cid="${cls.id}" onclick="setAreaClass(${cls.id})">
              <kbd>${cls.key}</kbd>
              <span class="swatch" style="background:${cls.hex}"></span>
              <div><div>${cls.code}</div><div style="font-size:11px;font-weight:400;color:#94a3b8">${cls.desc}</div></div>
            </button>
          `).join("")}
        </div>

        <div class="row-controls" style="margin-top:10px">
          <button class="btn ok" style="flex:1;padding:9px" onclick="doneAndNextArea()">Save &amp; Next Tile (<kbd>S</kbd>)</button>
          <button class="btn" onclick="skipAreaTile()">Skip Tile</button>
        </div>

        <div class="status-banner">
          <b>Fastest workflow:</b> Pick the dominant zone (<kbd>1</kbd>–<kbd>6</kbd>) + <kbd>F</kbd> to fill the tile, then switch class and <b>drag Rectangles</b> (<kbd>R</kbd>) or click <b>Polygons</b> (<kbd>P</kbd>, double-click/<kbd>Enter</kbd> to close) over the other zones.<br>
          <b>Sweep right across streets</b> between blocks of the same zone — PatternNet masks streets automatically during training! Use <kbd>0</kbd> (Erase) with <kbd>R</kbd>/<kbd>P</kbd> for parks, water, or unmapped margins.
        </div>

        <div style="margin-top:9px;font-size:12px;color:#94a3b8">Official printed map legend (identical across 1921–1948 · click for all 4 eras):</div>
        <img class="legend-img" src="/img/printed_legend_card.png" onclick="window.open('/img/printed_legends_1921_1948.png','_blank')">
      </div>
    </div>
  `;

  const pad = document.getElementById("area-pad");
  const canvas = document.getElementById("area-canvas");
  pad.addEventListener("contextmenu", ev => {
    ev.preventDefault();
    if (STATE.polyPts.length || STATE.rectStart) { STATE.polyPts = []; STATE.rectStart = null; drawAreaCanvas(); }
  });
  pad.addEventListener("mousemove", ev => {
    if (STATE.rectStart || STATE.painting) return; // handled by global window mousemove
    STATE.mousePt = canvasToTile(ev, canvas);
    drawAreaCanvas();
  });
  pad.addEventListener("mouseleave", () => {
    if (STATE.rectStart || STATE.painting || STATE.polyPts.length) return;
    STATE.mousePt = null;
    drawAreaCanvas();
  });
  pad.addEventListener("mousedown", ev => {
    if (ev.button !== 0 || !STATE.mask) return;
    ev.preventDefault();
    const pt = canvasToTile(ev, canvas);
    if (STATE.areaTool === "rect") {
      STATE.rectStart = pt;
      STATE.mousePt = pt;
      drawAreaCanvas();
      return;
    }
    if (STATE.areaTool === "brush") {
      pushUndo();
      STATE.painting = true;
      STATE.lastBrushPt = pt;
      paintDisk(pt.x, pt.y, STATE.brushRadius, STATE.areaClass);
      drawAreaCanvas();
    } else {
      if (STATE.polyPts.length >= 3) {
        const d0 = Math.hypot(pt.x - STATE.polyPts[0].x, pt.y - STATE.polyPts[0].y);
        if (d0 < 10) { closeAndFillPolygon(); return; }
      }
      STATE.polyPts.push(pt);
      drawAreaCanvas();
    }
  });
  pad.addEventListener("dblclick", ev => {
    if (STATE.areaTool === "polygon") {
      ev.preventDefault();
      if (STATE.polyPts.length > 3) STATE.polyPts.pop();
      closeAndFillPolygon();
    }
  });

  if (STATE.loadedTileId !== c.id) loadTileIntoPainter(c);
  else drawAreaCanvas();
}

// Global drag handlers so dragging rectangles, brushes, or polygons past any edge snaps cleanly to the image edge
window.addEventListener("mousemove", ev => {
  if (STATE.queue !== "areas") return;
  if (!STATE.rectStart && !STATE.painting && !STATE.polyPts.length) return;
  const canvas = document.getElementById("area-canvas");
  if (!canvas) return;
  const pt = canvasToTile(ev, canvas);
  STATE.mousePt = pt;
  if (STATE.areaTool === "brush" && STATE.painting && STATE.mask) {
    paintSegment(STATE.lastBrushPt || pt, pt, STATE.brushRadius, STATE.areaClass);
    STATE.lastBrushPt = pt;
  }
  drawAreaCanvas();
});

window.addEventListener("mouseup", ev => {
  if (STATE.queue !== "areas") return;
  const canvas = document.getElementById("area-canvas");
  if (!canvas) return;
  if (STATE.areaTool === "rect" && STATE.rectStart) {
    const pt = canvasToTile(ev, canvas);
    const start = STATE.rectStart;
    STATE.rectStart = null;
    if (fillRect(start, pt, STATE.areaClass)) {
      const cls = AREA_CLASSES.find(x => x.id === STATE.areaClass);
      drawAreaCanvas();
      persistAreaMask(`Painted ${cls.code} rect`);
    } else {
      drawAreaCanvas();
    }
    return;
  }
  if (STATE.areaTool === "brush" && STATE.painting) {
    STATE.painting = false;
    STATE.lastBrushPt = null;
    persistAreaMask("Saved brush stroke");
  }
});

// =========================================================================
// TAB 2: LEADER ARROWS
// =========================================================================
function renderLeader(el, c, cur) {
  let svgInner = "";
  if (STATE.showOverlay) {
    svgInner += `<line x1="256" y1="244" x2="256" y2="268" stroke="#16a34a" stroke-width="2"/>
                 <line x1="244" y1="256" x2="268" y2="256" stroke="#16a34a" stroke-width="2"/>
                 <circle cx="256" cy="256" r="14" fill="none" stroke="#16a34a" stroke-width="1.5" stroke-dasharray="3,3"/>`;
  }
  if (cur && cur.status === "leader" && cur.dx_ft !== "") {
    const px = 256 + (parseFloat(cur.dx_ft) / 640.0) * 512.0;
    const py = 256 - (parseFloat(cur.dy_ft) / 640.0) * 512.0;
    svgInner += `<line x1="256" y1="256" x2="${px}" y2="${py}" stroke="#ef4444" stroke-width="3"/>
                 <circle cx="${px}" cy="${py}" r="6" fill="#ef4444"/>`;
  }
  const curStr = cur ? (cur.status === "leader" ? `LEADER (${cur.dx_ft}ft, ${cur.dy_ft}ft)` : cur.status.toUpperCase()) : "unlabeled";
  el.innerHTML = `
    <div class="stage">
      <div class="canvas-box" id="ldr-box" style="width:512px;height:512px;cursor:crosshair" onclick="clickLeader(event)">
        <img src="/img/${c.img}" width="512" height="512">
        <svg class="overlay" viewBox="0 0 512 512">${svgInner}</svg>
      </div>
      <div class="side">
        <p class="meta-line">
          <b>Series:</b> ${c.series} &nbsp;·&nbsp; <b>Sheet:</b> ${c.sheet}<br>
          <b>World:</b> (${c.wx}, ${c.wy}) &nbsp;·&nbsp; <b>Quarter:</b> ${["NW","NE","SW","SE"][c.quarter]}<br>
          <b>Current label:</b> <span style="color:${cur ? "#4ade80" : "#fbbf24"}">${curStr}</span>
        </p>
        <div class="keys">
          <button class="key-btn ${cur && cur.status === "none" ? "selected" : ""}" onclick="pickLeaderStatus('none')">
            <kbd>N</kbd> <div><div>No Leader</div><div style="font-size:11px;font-weight:400;color:#94a3b8">Code labels where it sits</div></div>
          </button>
          <button class="key-btn ${cur && cur.status === "not_a_code" ? "selected" : ""}" onclick="pickLeaderStatus('not_a_code')">
            <kbd>X</kbd> <div><div>Not a Code</div><div style="font-size:11px;font-weight:400;color:#94a3b8">Street / block / noise</div></div>
          </button>
          <button class="key-btn ${cur && cur.status === "skip" ? "selected" : ""}" onclick="pickLeaderStatus('skip')">
            <kbd>S</kbd> <div><div>Skip / Unsure</div><div style="font-size:11px;font-weight:400;color:#94a3b8">Ambiguous</div></div>
          </button>
        </div>
        <div class="status-banner">
          <b>Has a leader arrow/bracket?</b> Simply <b>CLICK</b> inside the box the arrow points to.<br>
          <b>No arrow?</b> Press <kbd>N</kbd>. &nbsp; <b>Not a zoning/height code?</b> Press <kbd>X</kbd>.
        </div>
      </div>
    </div>
  `;
}

async function clickLeader(ev) {
  const box = document.getElementById("ldr-box");
  const rect = box.getBoundingClientRect();
  const x = ((ev.clientX - rect.left) / rect.width) * 512.0;
  const y = ((ev.clientY - rect.top) / rect.height) * 512.0;
  const dx_ft = ((x - 256.0) / 512.0) * 640.0;
  const dy_ft = ((256.0 - y) / 512.0) * 640.0;
  const c = STATE.cases.leaders[STATE.idx.leaders];
  await saveRow("leaders", {
    id: c.id, series: c.series, sheet: c.sheet, wx: c.wx, wy: c.wy,
    page_x: c.page_x, page_y: c.page_y, quarter: c.quarter, print_idx: c.print_idx,
    status: "leader", dx_ft: dx_ft.toFixed(1), dy_ft: dy_ft.toFixed(1),
  }, `Leader → (${dx_ft.toFixed(0)}, ${dy_ft.toFixed(0)}) ft`);
  render();
  setTimeout(advanceAfterSave, 180);
}

async function pickLeaderStatus(status) {
  const c = STATE.cases.leaders[STATE.idx.leaders];
  await saveRow("leaders", {
    id: c.id, series: c.series, sheet: c.sheet, wx: c.wx, wy: c.wy,
    page_x: c.page_x, page_y: c.page_y, quarter: c.quarter, print_idx: c.print_idx,
    status, dx_ft: "", dy_ft: "",
  }, status.toUpperCase());
  advanceAfterSave();
}

// =========================================================================
// TAB 3: PRINTED CODES
// =========================================================================
function renderCode(el, c, cur) {
  const rotStyle = `transform: rotate(${STATE.rotDeg}deg); transition: transform 0.1s;`;
  const curVal = cur ? (cur.status === "ok" ? cur.code : `[${cur.status}]`) : "";
  const chips = c.is_height ? QUICK_CODES.height : (["1960","1964","1968","1972","1975"].includes(c.series) ? QUICK_CODES.early : QUICK_CODES.modern);
  const top3 = (c.suggest && c.suggest.top3) ? c.suggest.top3 : [];
  const top1 = top3[0];
  const suggestHtml = top1 ? `
    <div style="display:flex;gap:8px;margin-bottom:10px;flex-wrap:wrap">
      <button type="button" class="btn ok" style="flex:2;font-size:17px" onclick="quickPickCode('${top1.code}')">
        ✓ Confirm ${top1.code} (${Math.round(top1.prob * 100)}%)
      </button>
      ${top3.slice(1).map(t => `
        <button type="button" class="btn" style="flex:1;font-size:14px" onclick="quickPickCode('${t.code}')">
          ${t.code} (${Math.round(t.prob * 100)}%)
        </button>`).join("")}
    </div>` : "";
  el.innerHTML = `
    <div class="stage">
      <div class="dual-wrap">
        <div class="crop-panel">
          <img src="/img/${c.img_close}" style="${rotStyle}">
          <div class="crop-label">CLOSE (320 ft) · ${STATE.rotDeg}°</div>
          ${STATE.showOverlay ? '<div class="crosshair"></div>' : ''}
        </div>
        <div class="crop-panel">
          <img src="/img/${c.img_wide}" style="${rotStyle}">
          <div class="crop-label">WIDE (640 ft)</div>
          ${STATE.showOverlay ? '<div class="crosshair"></div>' : ''}
        </div>
      </div>
      <div class="side">
        <p class="meta-line">
          <b>Series:</b> ${c.series} (${c.is_height ? "HEIGHT" : "ZONING"}) &nbsp;·&nbsp; <b>Sheet:</b> ${c.sheet}<br>
          <b>Quarter:</b> ${["NW","NE","SW","SE"][c.quarter]} &nbsp;·&nbsp; <b>Current:</b>
          <span style="color:${cur ? "#4ade80" : "#fbbf24"}">${curVal || "unlabeled"}</span>
        </p>
        ${suggestHtml}
        <form onsubmit="submitCode(event)">
          <input id="code-in" class="code-input" autocomplete="off" autocorrect="off" autocapitalize="characters" enterkeyhint="next" spellcheck="false"
                 placeholder="Type printed code (e.g. 450-S, 50-X)…"
                 value="${cur && cur.status === "ok" ? cur.code : ""}">
          <div style="display:flex;gap:8px;margin-top:10px;flex-wrap:wrap">
            <button type="submit" class="btn primary" style="flex:2">Save (<kbd>Enter</kbd>)</button>
            <button type="button" class="btn" onclick="rotateCode(45)">↻ 45°</button>
            <button type="button" class="btn danger" onclick="pickCodeStatus('not_a_code')">Not Code (<kbd>=</kbd>)</button>
            <button type="button" class="btn" onclick="pickCodeStatus('skip')">Skip (<kbd>\`</kbd>)</button>
          </div>
        </form>
        <div style="margin-top:12px;font-size:12px;color:#94a3b8">Quick-click common codes for this era (no LLM guesses):</div>
        <div class="quick-grid">
          ${chips.map(ch => `<button class="quick-chip" onclick="quickPickCode('${ch}')">${ch}</button>`).join("")}
        </div>
        <div class="status-banner">
          Type the printed code + <kbd>Enter</kbd>. Press <kbd>Tab</kbd> to rotate 90° (saved automatically for CTC training), <kbd>=</kbd> for Not a Code, <kbd>\`</kbd> to Skip, <kbd>Backspace</kbd> (when empty) for Prev.
        </div>
      </div>
    </div>
  `;
  if (window.innerWidth > 720) {
    setTimeout(() => { const inp = document.getElementById("code-in"); if (inp) { inp.focus(); inp.select(); } }, 20);
  }
}

async function quickPickCode(code) {
  const c = STATE.cases.codes[STATE.idx.codes];
  await saveRow("codes", {
    id: c.id, series: c.series, sheet: c.sheet, wx: c.wx, wy: c.wy,
    page_x: c.page_x, page_y: c.page_y, quarter: c.quarter, print_idx: c.print_idx,
    is_height: c.is_height ? "1" : "0", code: code.trim().toUpperCase(), rot_deg: STATE.rotDeg, status: "ok",
  }, `Code → ${code}`);
  STATE.rotDeg = 0;
  advanceAfterSave();
}

async function submitCode(ev) {
  ev.preventDefault();
  const val = document.getElementById("code-in").value.trim().toUpperCase();
  if (!val) return;
  await quickPickCode(val);
}

async function pickCodeStatus(status) {
  const c = STATE.cases.codes[STATE.idx.codes];
  await saveRow("codes", {
    id: c.id, series: c.series, sheet: c.sheet, wx: c.wx, wy: c.wy,
    page_x: c.page_x, page_y: c.page_y, quarter: c.quarter, print_idx: c.print_idx,
    is_height: c.is_height ? "1" : "0", code: "", rot_deg: STATE.rotDeg, status,
  }, status.toUpperCase());
  STATE.rotDeg = 0;
  advanceAfterSave();
}

// =========================================================================
// KEYBOARD SHORTCUTS
// =========================================================================
document.addEventListener("keydown", ev => {
  const tag = (ev.target && ev.target.tagName) || "";
  const inInput = tag === "INPUT" || tag === "TEXTAREA";
  if (inInput) {
    if (ev.target.type === "range" || ev.target.type === "checkbox") {
      // let global keys work even if slider had focus
    } else {
      const val = ev.target.value || "";
      if (ev.key === "Escape") { ev.target.blur(); return; }
      if (ev.key === "Tab") { ev.preventDefault(); rotateCode(90); return; }
      if (ev.key === "=") { ev.preventDefault(); pickCodeStatus("not_a_code"); return; }
      if (ev.key === "`") { ev.preventDefault(); pickCodeStatus("skip"); return; }
      if (!val && ev.key === "Backspace") { ev.preventDefault(); goPrev(); return; }
      return;
    }
  }
  if (ev.key === "ArrowLeft") { ev.preventDefault(); goPrev(); return; }
  if (ev.key === "ArrowRight") { ev.preventDefault(); goNext(); return; }
  if (ev.key === "o" || ev.key === "O") { ev.preventDefault(); toggleOverlay(); return; }

  if (STATE.queue === "areas") {
    if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "z") { ev.preventDefault(); areaUndo(); return; }
    const kmap = { "1": 0, "2": 1, "3": 2, "4": 3, "5": 4, "6": 5, "0": 255 };
    if (kmap[ev.key] !== undefined) { ev.preventDefault(); setAreaClass(kmap[ev.key]); return; }
    if (ev.key === "r" || ev.key === "R") { ev.preventDefault(); setAreaTool("rect"); return; }
    if (ev.key === "p" || ev.key === "P") { ev.preventDefault(); setAreaTool("polygon"); return; }
    if (ev.key === "b" || ev.key === "B") { ev.preventDefault(); setAreaTool("brush"); return; }
    if (ev.key === "f" || ev.key === "F") { ev.preventDefault(); fillWholeTile(); return; }
    if (ev.key === "g" || ev.key === "G") { ev.preventDefault(); loadProposalMask(); return; }
    if (ev.key === "z" || ev.key === "Z") { ev.preventDefault(); areaUndo(); return; }
    if (ev.key === "s" || ev.key === "S") { ev.preventDefault(); doneAndNextArea(); return; }
    if (ev.key === "[") { ev.preventDefault(); STATE.brushRadius = Math.max(6, STATE.brushRadius - 4); updateAreaButtons(); drawAreaCanvas(); return; }
    if (ev.key === "]") { ev.preventDefault(); STATE.brushRadius = Math.min(60, STATE.brushRadius + 4); updateAreaButtons(); drawAreaCanvas(); return; }
    if (ev.key === "Enter" || ev.key === " ") {
      if (STATE.areaTool === "polygon" && STATE.polyPts.length >= 3) { ev.preventDefault(); closeAndFillPolygon(); return; }
    }
    if (ev.key === "Escape") {
      if (STATE.polyPts.length || STATE.rectStart) { ev.preventDefault(); STATE.polyPts = []; STATE.rectStart = null; drawAreaCanvas(); return; }
    }
    if (ev.key === "Backspace") {
      if (STATE.polyPts.length) { ev.preventDefault(); STATE.polyPts.pop(); drawAreaCanvas(); return; }
      ev.preventDefault(); goPrev(); return;
    }
  } else if (STATE.queue === "leaders") {
    if (ev.key === "Backspace") { ev.preventDefault(); goPrev(); return; }
    if (ev.key === "n" || ev.key === "N") { ev.preventDefault(); pickLeaderStatus("none"); }
    else if (ev.key === "x" || ev.key === "X") { ev.preventDefault(); pickLeaderStatus("not_a_code"); }
    else if (ev.key === "s" || ev.key === "S") { ev.preventDefault(); pickLeaderStatus("skip"); }
  } else if (STATE.queue === "codes") {
    if (ev.key === "Backspace") { ev.preventDefault(); goPrev(); return; }
    if (ev.key === "r" || ev.key === "R") { ev.preventDefault(); rotateCode(90); }
    else if (ev.key === "x" || ev.key === "X") { ev.preventDefault(); pickCodeStatus("not_a_code"); }
    else if (ev.key === "s" || ev.key === "S") { ev.preventDefault(); pickCodeStatus("skip"); }
  }
});

init();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _json(self, obj, status=HTTPStatus.OK):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _check_auth(self) -> tuple[bool, bool]:
        """Return `(ok, set_cookie)` when `AUTH_TOKEN` is configured."""
        if not AUTH_TOKEN:
            return True, False
        qs = parse_qs(urlparse(self.path).query)
        qtok = (qs.get("token") or [""])[0]
        if qtok and qtok == AUTH_TOKEN:
            return True, True
        hdr = self.headers.get("Cookie", "")
        if hdr:
            c = SimpleCookie()
            c.load(hdr)
            if "studio_token" in c and c["studio_token"].value == AUTH_TOKEN:
                return True, False
        self.send_error(HTTPStatus.FORBIDDEN, "Missing or invalid token")
        return False, False

    def do_GET(self):
        ok, set_cookie = self._check_auth()
        if not ok:
            return
        parsed = urlparse(self.path)
        p = parsed.path
        if p == "/" or p == "/index.html":
            raw = INDEX_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            if set_cookie:
                self.send_header("Set-Cookie", f"studio_token={AUTH_TOKEN}; Path=/; HttpOnly; SameSite=Lax")
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if p == "/api/init":
            cases = {}
            cf_areas = QUEUE_DIR / "cases_pattern_areas.json"
            cases["areas"] = json.loads(cf_areas.read_text()) if cf_areas.is_file() else []
            for q in ("leaders", "codes"):
                cf = QUEUE_DIR / f"cases_{q}.json"
                cases[q] = json.loads(cf.read_text()) if cf.is_file() else []
            answers = {q: _load_answers(q) for q in ("areas", "leaders", "codes")}
            self._json({"cases": cases, "answers": answers})
            return
        if p.startswith("/api/area_mask/"):
            tid = p[len("/api/area_mask/"):].strip("/")
            if "/" in tid or ".." in tid:
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            self._json({
                "mask_b64": _load_area_mask_b64(tid),
                "proposal_b64": _load_area_proposal_b64(tid),
            })
            return
        if p.startswith("/img/"):
            rel = p[len("/img/"):].lstrip("/")
            full = (QUEUE_DIR / rel).resolve()
            if not str(full).startswith(str(QUEUE_DIR.resolve())) or not full.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            raw = full.read_bytes()
            ctype, _ = mimetypes.guess_type(str(full))
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Cache-Control", "public, max-age=3600")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        ok, _ = self._check_auth()
        if not ok:
            return
        p = urlparse(self.path).path
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        if p == "/api/save_area":
            cur = _save_area_mask(body)
            self._json({"ok": True, "answers": cur})
            return
        if p.startswith("/api/save/"):
            q = p[len("/api/save/"):]
            if q not in SCHEMAS:
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            cur = _save_answer(q, body)
            self._json({"ok": True, "answers": cur})
            return
        self.send_error(HTTPStatus.NOT_FOUND)


def main() -> None:
    global AUTH_TOKEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default="", help="Optional secret token required via ?token=... or cookie")
    args = ap.parse_args()
    AUTH_TOKEN = args.token
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    AREAS_DIR.mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Hand-Labeling Studio running at http://{args.host}:{args.port}/", flush=True)
    print(f"Saving answers directly to {SAVE_DIR}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
