"""SPIKE (2026-11-27): each scan's district, from two hand-made files.

  inputs/page_kinds.csv   column `district`: the neighbourhoods the scan covers, by name, separated by ";"
                          (written by looking at the scan); `district_checked`: who looked and when
  inputs/districts.csv    each name's rough box in longitude and latitude (west, south, east, north)

A scan's district box is the box around its named neighbourhoods, in the map's feet (EPSG:2227).

`python districts.py set series/sheet "name; name" "who when"` writes a row's district;
`python districts.py apply FILE` does so for every line `series/sheet|name; name|who when` of FILE.
`python districts.py check` compares every annotated scan with today's placement (check only): how much of the
sheet lies inside its district box, and how large the box is against the sheet.
"""
import csv
import sys
from pathlib import Path

import numpy as np

PIPE = Path(__file__).resolve().parents[3]
KINDS = PIPE / "inputs" / "page_kinds.csv"
NAMES = PIPE / "inputs" / "districts.csv"


def names() -> dict:
    with open(NAMES, newline="") as f:
        return {r["district"]: tuple(float(r[k]) for k in ("west", "south", "east", "north"))
                for r in csv.DictReader(f)}


def annotations() -> dict:
    with open(KINDS, newline="") as f:
        return {f"{r['series']}/{r['sheet']}": [n.strip() for n in r["district"].split(";")]
                for r in csv.DictReader(f) if r.get("district")}


def box(sid: str) -> np.ndarray:
    """The district box of a scan in feet ((lo), (hi)); KeyError when the scan has no district."""
    from pyproj import Transformer
    nm = names()
    b = np.array([nm[n] for n in annotations()[sid]])
    w, s, e, n = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    tr = Transformer.from_crs("EPSG:4326", "EPSG:2227", always_xy=True)
    xs, ys = tr.transform([w, w, e, e], [s, n, s, n])
    return np.array([[min(xs), min(ys)], [max(xs), max(ys)]])


def set_district(sid: str, value: str, who: str):
    series, sheet = sid.split("/")
    nm = names()
    for n in value.split(";"):
        if n.strip() not in nm:
            raise KeyError(f"{n.strip()!r} is not in {NAMES.name}")
    with open(KINDS, newline="") as f:
        rd = csv.DictReader(f)
        fields, rows = list(rd.fieldnames), list(rd)
    for k in ("district", "district_checked"):
        if k not in fields:
            fields.append(k)
    hit = [r for r in rows if r["series"] == series and r["sheet"] == sheet]
    if len(hit) != 1:
        raise KeyError(f"{sid}: {len(hit)} rows in {KINDS.name}")
    hit[0]["district"], hit[0]["district_checked"] = "; ".join(n.strip() for n in value.split(";")), who
    with open(KINDS, "w", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\r\n", restval="")      # the file's own line ends
        w.writeheader()
        w.writerows(rows)


def check():
    sys.path.insert(0, str(Path(__file__).parent))
    import sheetdata
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    for sid in sorted(annotations()):
        w, h = Image.open(PIPE / "data" / "work" / sid / "page.png").size
        _, sheet, _ = sheetdata.truth(sid, h, w)
        d = box(sid)
        inside = np.prod(np.clip(np.minimum(d[1], sheet[1]) - np.maximum(d[0], sheet[0]), 0, None)) \
            / np.prod(sheet[1] - sheet[0])
        print(f"{sid:44s} {'; '.join(annotations()[sid])}\n{'':44s} {100 * inside:3.0f}% of the page's box is inside "
              f"the district box; the district box is {np.prod(d[1] - d[0]) / np.prod(sheet[1] - sheet[0]):.2f} x "
              f"the page's box")


if __name__ == "__main__":
    if sys.argv[1] == "set":
        set_district(*sys.argv[2:5])
    elif sys.argv[1] == "apply":                                      # a file of lines: series/sheet|names|who
        for line in Path(sys.argv[2]).read_text().splitlines():
            if line.strip():
                set_district(*[x.strip() for x in line.split("|")])
    else:
        check()
