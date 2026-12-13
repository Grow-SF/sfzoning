"""`SheetScore` record loaded from historical `data/work/<series>/<sheet>/score.json` files."""
from __future__ import annotations

from dataclasses import dataclass

from sfzmaps import config


@dataclass
class SheetScore:
    n_scored: int
    insample_frac_within: float
    insample_p50_ft: float
    insample_p95_ft: float
    insample_max_ft: float
    n_real_change: int
    n_no_equivalent: int
    passed: bool
    reason: str | None
    holdout_p50_ft: float = float("nan")
    holdout_p95_ft: float = float("nan")
    n_holdout: int = 0
    label_agreement: float = float("nan")
    inlier_frac: float = float("nan")
    label_agreement_local: float = float("nan")
    ft_per_px: float = float("nan")
    pass_scale_k: float = 1.0
    pass_median_limit_ft: float = config.PASS_MEDIAN_FT
    pass_p95_limit_ft: float = config.PASS_P95_FT

    @classmethod
    def empty(cls, reason: str) -> SheetScore:
        nan = float("nan")
        return cls(0, 0.0, nan, nan, nan, 0, 0, False, reason)


def load_score(d: dict) -> SheetScore:
    """Parse a `SheetScore` from a `score.json` dict."""
    nan = float("nan")

    def g(k: str, old: str | None = None):
        v = d.get(k, d.get(old) if old else None)
        return nan if v is None else v

    stale = not ("holdout_p50_ft" in d and d.get("score_version", 0) >= config.SCORE_VERSION)
    return SheetScore(
        d["n_scored"], g("insample_frac_within", "frac_within"),
        g("insample_p50_ft", "p50_ft"), g("insample_p95_ft", "p95_ft"),
        g("insample_max_ft", "max_ft"), d["n_real_change"], d["n_no_equivalent"],
        False if stale else d["passed"], "stale_score" if stale else d["reason"],
        g("holdout_p50_ft"), g("holdout_p95_ft"),
        d.get("n_holdout", 0), g("label_agreement"), g("inlier_frac"),
        g("label_agreement_local"), g("ft_per_px"),
        d.get("pass_scale_k") or 1.0,
        d.get("pass_median_limit_ft") or config.PASS_MEDIAN_FT,
        d.get("pass_p95_limit_ft") or config.PASS_P95_FT,
    )
