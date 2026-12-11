"""CLI: `uv run --project pipeline python -m sfzmaps.place.join <series>`."""
from __future__ import annotations

import argparse
from pathlib import Path

from .run import join_series


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m sfzmaps.place.join",
        description="Stitch a series' scanned zoning-map sheets into one citywide frame.",
    )
    parser.add_argument("series", help="Series identifier (e.g. 1921, 1960, 1980, 2000-digital-zoning).")
    parser.add_argument(
        "--evidence",
        choices=("auto", "lines", "frontier"),
        default="auto",
        help="Pairwise seam evidence: auto (default), lines (overlapping), or frontier (abutting).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output folder (default: data/place/join/<series>).")
    parser.add_argument(
        "--no-prior",
        action="store_true",
        help="Disable the automatic today.npz coarse prior (pure print-to-print matching).",
    )
    args = parser.parse_args(argv)
    join_series(args.series, out=args.out, evidence=args.evidence, use_prior=not args.no_prior)


if __name__ == "__main__":
    main()
