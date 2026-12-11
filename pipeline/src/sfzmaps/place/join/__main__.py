"""CLI entrypoint: `uv run python -m sfzmaps.place.join <series> [--evidence auto|lines|frontier] [--no-prior] [--out DIR]`."""
from __future__ import annotations

import argparse
from pathlib import Path

from .solve import join_series


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m sfzmaps.place.join",
        description="Join a year's scanned zoning-map sheets print to print from inputs/sheet_neighbours.csv.",
    )
    parser.add_argument("series", help="Series identifier (e.g. 1921, 1960, 1980).")
    parser.add_argument(
        "--evidence",
        choices=("auto", "lines", "frontier"),
        default="auto",
        help="Seam evidence mode (default: auto-detect overlapping lines vs abutting frontier).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output folder (default: data/place/join/<series>).",
    )
    parser.add_argument(
        "--no-prior",
        action="store_true",
        help="Disable the automatic today.npz coarse global prior (unit working scale through Steps 1-3).",
    )
    args = parser.parse_args(argv)
    join_series(args.series, out=args.out, evidence=args.evidence, use_prior=not args.no_prior)


if __name__ == "__main__":
    main()
