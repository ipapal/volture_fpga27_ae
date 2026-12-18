#!/usr/bin/env python3
"""Render the FP32 field-error plot from an existing simulation CSV.

Run from the project root. The CSV must already contain the chosen metric
and scale; --metric and --linear describe its values, without transforming them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from plot_fp32_field_error_up_to_k import (
    DEFAULT_CSV,
    DEFAULT_OUT,
    FIELD_LABELS,
    configure_style,
    plot,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-flips", type=int, default=4)
    parser.add_argument(
        "--annotate-max",
        action="store_true",
        help="annotate maximum values on Sign and Fraction violins (default: disabled)",
    )
    parser.add_argument("--plot-kind", choices=["violin", "box"], default="violin")
    parser.add_argument("--metric", choices=["rel_err", "abs_err"], default="rel_err")
    parser.add_argument(
        "--linear", action="store_true", help="CSV contains linear metric values rather than log10 values",
    )
    args = parser.parse_args()
    if args.max_flips <= 0:
        parser.error("--max-flips must be positive")

    print(f"Reading saved simulation data: {args.csv}...", flush=True)
    frame = pd.read_csv(args.csv)
    required = {"field", "flips", "value"}
    missing = required - set(frame.columns)
    if missing:
        parser.error(f"CSV is missing columns: {', '.join(sorted(missing))}")
    if frame.empty:
        parser.error("CSV contains no samples")
    if not frame["field"].isin(FIELD_LABELS).all():
        parser.error("CSV contains unknown FP32 fields")
    flips = pd.to_numeric(frame["flips"], errors="raise")
    if not ((flips >= 1) & (flips % 1 == 0)).all():
        parser.error("CSV flip counts must be positive integers")
    frame["flips"] = flips.astype(int).astype(str)
    frame["field_label"] = frame["field"].map(FIELD_LABELS)
    frame = frame.loc[flips <= args.max_flips].copy()
    if frame.empty:
        parser.error("no samples remain for the requested --max-flips")
    print(f"Loaded {len(frame):,} samples for plotting.", flush=True)

    configure_style()
    plot(args.out, frame, args)
    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
