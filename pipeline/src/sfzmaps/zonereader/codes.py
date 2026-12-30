"""Zoning and height codes: one spelling per code, era validation, and April 2000 table vocabulary."""
import re

ALIAS = {
    "NO BEACH": "NORTH BEACH", "FILLMORE": "UPPER FILLMORE", "WEST PORTAL": "WEST PORTAL AVENUE", "CR-NC": "CRNC",
    "UPR MARKET": "UPPER MARKET", "24TH-NOE": "24TH-NOE VALLEY", "24TH-MISSION": "24TH MISSION", "HAYES": "HAYES-GOUGH",
    "HAIGHT ST": "HAIGHT", "GOUGH": "HAYES-GOUGH",
}
_DASH = re.compile(r"^(NC|RH|RM|RC|M|C)([0-9]+|S)$")
# Valid San Francisco Planning Code height/bulk symbols (Article 2.5):
#   OS, HZ-1A/3/4A/5, standard `NNN-L` (e.g. 40-X, 65-A, 65-D-2, 65-A-1, 450-S),
#   range codes (`65-85-N`, `80-130-F`), and dual slash codes (`40-X/85-B`).
# Rejects impossible digits (<30 or >650) and invalid bulk letters (e.g. `25-Y`, `10-P`, `300-1`).
_HEIGHT_BULK = r"[ABCDEFGHIKJLMNRSTVXZ]"
_HEIGHT_NUM = r"(?:[2-9][05]|26|28|32|84|88|96|10[058]|11[058]|12[058]|13[056]|14[05]|15[05]|16[05]|17[05]|18[05]|200|220|225|230|240|250|275|300|320|325|330|340|350|360|370|375|400|450|500|550|600)"
_HEIGHT_PART = rf"(?:{_HEIGHT_NUM}(?:-{_HEIGHT_NUM})?-(?:{_HEIGHT_BULK}(?:-[12])?|MB))"
_HEIGHT_CODE = re.compile(rf"^(?:OS|HZ-[1-6][A-B]?|{_HEIGHT_PART}(?:/{_HEIGHT_PART})?)$")
_NON_ZONING = frozenset({"NCD", "SUD", "B.H.", "O.S.", "OS", "HEIGHT", "BULK"})
PATTERN_CLASSES = ("1R", "2R", "C", "LI", "HI", "U")


def tidy(code):
    """upper case, single spaces, a dash after the district letters: 'rh1' -> 'RH-1'"""
    code = re.sub(r"\s+", " ", str(code or "").strip().upper())
    return re.sub(r"^(RH|RM|RC|M|C)(\d)", r"\1-\2", code)


def canon(code):
    """the one spelling of a code.  A label that prints an overlay after the district ('HAIGHT ST NCD & ALCOHOL RES.')
    names the district first; dashed and undashed spellings are one code (NC2 = NC-2)."""
    code = tidy(code).split(" & ")[0].strip().removesuffix(" NCD")
    code = ALIAS.get(code, code)
    return _DASH.sub(r"\1-\2", code)


def canon_for_series(code: str, series: str) -> str:
    """Canonical code spelling for `series`: first apply `canon` (stripping overlays and ' NCD' suffixes, and
    resolving named-NCD aliases), then for zoning series normalise era spellings ('C 1' -> 'C-1', 'R1' -> 'R-1',
    'RH-1D' -> 'RH-1(D)', 'C3O(SD)' -> 'C-3-O(SD)') via `districts.rules.normalise_code` whenever the normalised form
    is a known zoning-districts code (preserving named NCDs and table quirks like 'M-2 (MB)' or 'RM-1(S)')."""
    from sfzmaps.districts.rules import is_known_code, normalise_code
    from sfzmaps.districts.series import SERIES

    c = canon(code)
    # Fix common digit-zero typo for C-3-O (`C30` / `C-30` -> `C-3-O`)
    if c in ("C30", "C-30"):
        c = "C-3-O"
    # Normalise height-shaped tokens (`40X` -> `40-X`, `65D2` -> `65-D-2`, `HZ1A` -> `HZ-1A`, `40X/65B` -> `40-X/65-B`)
    # on ANY era's map (1968-1980 zoning maps printed height codes alongside zoning codes on the same sheet).
    c_h = re.sub(r"\bHZ([1-6][A-B]?)\b", r"HZ-\1", c)
    c_h = re.sub(r"\b(\d{2,3})([A-Z])([12])\b", r"\1-\2-\3", c_h)
    c_h = re.sub(r"\b(\d{2,3})([A-Z])\b", r"\1-\2", c_h)
    info = SERIES.get(series)
    if info is None:
        return c_h
    if info.role == "height" or _HEIGHT_CODE.fullmatch(c_h):
        c_h = re.sub(r"\s*\(MB\)$", "", c_h).strip()
        return c_h
    norm = normalise_code(c, info.year)
    return norm if (norm is not None and is_known_code(norm)) else c


def is_overlay(name):
    """a Special Use District name: an overlay printed over a base district, never its code"""
    return "SUD" in name.upper().replace(".", "").replace(" ", "")


# The named Neighborhood Commercial Districts of the April 2000 table, in the one spelling: each is published as
# '<name> NCD', the spelling the research table gives them.
NAMED_NCDS = frozenset({
    "24TH MISSION", "24TH-NOE VALLEY", "BROADWAY", "CASTRO", "HAIGHT", "HAYES-GOUGH", "INNER CLEMENT", "NORTH BEACH",
    "OUTER CLEMENT", "POLK", "SACRAMENTO", "UNION", "UPPER FILLMORE", "UPPER MARKET", "VALENCIA", "WEST PORTAL AVENUE",
})


def is_valid_code(code: str, series: str) -> bool:
    """Whether canonical `code` is a valid district code for `series` (rejects overlays, street/block labels,
    and wildcard 'Named NCDs' matches on arbitrary strings like 'NORTH OF')."""
    from sfzmaps.districts.rules import rule_for
    from sfzmaps.districts.series import SERIES

    v = str(code or "").strip()
    if not v or is_overlay(v):
        return False
    info = SERIES.get(series)
    if info is not None and info.role == "height":
        return bool(_HEIGHT_CODE.fullmatch(v))
    if series in ("1921", "1929", "1935", "1948"):
        return v in PATTERN_CLASSES
    if v in NAMED_NCDS:
        return info is None or info.year >= 1987
    if v in _NON_ZONING or v.startswith("BH "):
        return False
    year = info.year if info is not None else 2000
    r = rule_for(v, year)
    return r is not None and r.get("code") != "Named NCDs"


def table_vocabulary(lots, series: str | None = None):
    """every code the April 2000 table uses for a single district (split codes like 'RH-1/RH-2' left out)"""
    norm = (lambda z: canon_for_series(z, series)) if series else canon
    return {norm(z) for z in lots["zoning"].dropna().astype(str) if z and "/" not in z}
