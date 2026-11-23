"""The placement model's settings that come from M0 (issue #69 plan, Task 3; the 11-22 plan, Task 2): read from
data/place/m0/<series>.json only when asked for, by `for_series(series)`, never at import (ruling R2).  No value is
written here."""
import json
from dataclasses import dataclass
from pathlib import Path

from sfzmaps import config


def m0_path(series: str) -> Path:
    """where M0's measurements of a series are kept"""
    return config.DATA_DIR / "place" / "m0" / f"{series}.json"


@dataclass(frozen=True)
class Settings:
    """A series' settings (sources in `sources`):

    * SIGMA_LINE_PX: the printed lines' spread about today's geometry (M0 `line_spread_px`);
    * FACE_STEP_PX: the spacing of face points along today's block sides, on the page: the line spread, so each of
      today's lines is a continuous ridge at the finest blur (ruling R20).  A sheet's spacing in ft is
      `face_step_ft(that sheet's ft/px)`: each sheet at its own scale;
    * STRETCH_SPREAD: how much today's corrections stretch and shear about their median (M0 `stretch_spread`; the
      sheet warp's `tau_j`);
    * DIRECTION_KAPPA: the concentration of the axial von Mises of the angle between a face tangent and the ink's
      direction, on the doubled angle: density exp(kappa cos 2 delta) / (pi I0(kappa)) (M0 `direction_spread`);
    * FIELD_NU, FIELD_AMP_PX, FIELD_LENGTH_PX: today's correction's Matérn spectrum about its own affine (M0
      `correction_spectrum`);
    * READ_SPREADS: per read kind ("block", "street"), `spread_ft` (the read-position spread) and `misread` (the
      misread share) (M0 `anchor_miss`, `read_spreads`; ruling P1);
    * INK_NOISE_CORR_FT: the correlation length of the printed lines' ink noise along a line (M0
      `ink_noise_corr_len_ft`): a line term over points `step` ft apart is tempered by step / INK_NOISE_CORR_FT."""
    series: str
    SIGMA_LINE_PX: float     # measured: M0 line_spread_px
    FACE_STEP_PX: float      # engineering: face points as a continuous ridge at the finest blur (spacing = line spread)
    STRETCH_SPREAD: float    # measured: M0 stretch_spread
    DIRECTION_KAPPA: float   # measured: M0 direction_spread
    FIELD_AMP_PX: float      # measured: M0 correction_spectrum
    FIELD_LENGTH_PX: float   # measured: M0 correction_spectrum
    FIELD_NU: float          # measured: M0 correction_spectrum
    READ_SPREADS: dict       # measured: M0 anchor_miss
    INK_NOISE_CORR_FT: float  # measured: M0 ink_noise_corr_len_ft
    sources: dict

    def face_step_ft(self, ft_per_px: float) -> float:
        """the face points' spacing (ft) on a sheet of `ft_per_px`"""
        return self.FACE_STEP_PX * ft_per_px


def _need(d: dict, key: str, path: Path):
    """M0's entry `key` (its value and source), or ValueError naming it when it is missing or unmeasured"""
    entry = d.get(key) or {}
    if entry.get("value") is None:
        raise ValueError(f"M0 at {path} has no {key}: run `sfzmaps place m0` again")
    return entry


def _number(v, key: str, path: Path) -> float:
    if v is None:
        raise ValueError(f"M0 at {path}: {key} was not measured")
    return float(v)


def for_series(series: str) -> Settings:
    """The settings of `series` from its M0 file; raises FileNotFoundError when M0 hasn't been run for it, and
    ValueError naming the key when M0 has not measured one of them."""
    path = m0_path(series)
    if not path.exists():
        raise FileNotFoundError(f"M0 hasn't been run for {series}: run `sfzmaps place m0 {series}` ({path} is missing)")
    d = json.loads(path.read_text())
    spread = d.get("line_spread_px", {})
    if spread.get("value") is None:
        raise ValueError(f"M0 of {series} has no line_spread_px (SIGMA_LINE_PX); see {path}")
    sigma = float(spread["value"])
    stretch = _need(d, "stretch_spread", path)
    direction = _need(d, "direction_spread", path)
    spectrum = _need(d, "correction_spectrum", path)
    anchors = _need(d, "anchor_miss", path)
    rs = anchors["value"].get("read_spreads") or {}
    reads = {}
    for kind in ("block", "street"):
        k = rs.get(kind)
        if not k:
            raise ValueError(f"M0 at {path} has no anchor_miss read_spreads for {kind} reads")
        reads[kind] = {"spread_ft": _number(k.get("spread_ft"), f"read_spreads {kind} spread_ft", path),
                       "misread": _number(k.get("misread"), f"read_spreads {kind} misread", path)}
    cs = spectrum["value"]
    corr = _need(d, "ink_noise_corr_len_ft", path)
    return Settings(series=series, SIGMA_LINE_PX=sigma, FACE_STEP_PX=sigma,
                    STRETCH_SPREAD=_number(stretch["value"], "stretch_spread", path),
                    DIRECTION_KAPPA=_number(direction["value"].get("kappa"), "direction_spread kappa", path),
                    FIELD_AMP_PX=_number(cs.get("amp_px"), "correction_spectrum amp_px", path),
                    FIELD_LENGTH_PX=_number(cs.get("length_px"), "correction_spectrum length_px", path),
                    FIELD_NU=_number(cs.get("nu"), "correction_spectrum nu", path),
                    READ_SPREADS=reads,
                    INK_NOISE_CORR_FT=_number(corr["value"], "ink_noise_corr_len_ft", path),
                    sources={"SIGMA_LINE_PX": spread["source"],
                             "FACE_STEP_PX": "= SIGMA_LINE_PX (ruling R20: face points as a continuous ridge at the "
                                             "finest blur), converted to ft per sheet at the sheet's own ft/px",
                             "STRETCH_SPREAD": stretch["source"], "DIRECTION_KAPPA": direction["source"],
                             "FIELD_AMP_PX": spectrum["source"], "FIELD_LENGTH_PX": spectrum["source"],
                             "FIELD_NU": spectrum["source"],
                             "READ_SPREADS": rs.get("source") or anchors["source"],
                             "INK_NOISE_CORR_FT": corr["source"]})
