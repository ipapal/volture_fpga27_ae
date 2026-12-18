#!/usr/bin/env python3
"""VEK280 pkt4 heatmaps on the full 38-column, eight-row graph-coordinate grid.

Plot saved capture-relative summaries only. Keep input distribution, compute
repeat, frequency, seed, and kernel fixed within each output PDF.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "versal_undervolting_matplotlib"))

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_benchmark_labels import benchmark_label_from_context, voltage_label_from_context
from plots_cleanup_v1.benchmark_labels import benchmark_legend_label
from plots_cleanup_v1.plot_memory_input_distribution_bitflips import input_distribution_from_context, parse_voltage


COLUMNS = 38
ROWS = 8
NSAMPLES = 4096
CONDITION = ["benchmark", "input_distribution", "compute_repeat", "frequency_mhz", "seed", "kernel_id"]
def read_rows(args):
    frames = []
    pattern = re.compile(args.benchmark_regex)
    expected_tiles = {(column, row) for column in range(COLUMNS) for row in range(ROWS)}
    for path in sorted(args.processed_dir.rglob("metadata.json")):
        if not (path.parent / "_SUCCESS").exists() or "__reference__" in path.parent.name:
            continue
        meta = json.loads(path.read_text())
        context, raw = meta["context"], meta["metadata"]
        benchmark = benchmark_label_from_context(context, meta)
        if not pattern.search(benchmark):
            continue
        cr = int(context.get("directory_compute_repeat", context["compute_repeat"]))
        distribution = input_distribution_from_context(context, meta)
        voltage = voltage_label_from_context(context, meta)
        if args.compute_repeat and cr not in args.compute_repeat:
            continue
        if args.input_distribution and distribution not in args.input_distribution:
            continue
        if args.voltage and voltage not in args.voltage:
            continue
        if meta.get("reference_source") != "capture":
            raise ValueError(f"expected a reference-capture analysis: {path}")
        geometry = tuple(int(str(raw[key]), 0) for key in ["num_columns", "aies_per_column", "nsamples"])
        if geometry != (COLUMNS, ROWS, NSAMPLES):
            raise ValueError(f"expected VEK280 pkt4 geometry (38, 8, 4096), got {geometry}: {path}")
        expected_records = int(str(raw["host_batches"]), 0) * int(str(raw["pl_iters"]), 0)
        if int(meta["observed_records"]) != expected_records:
            raise ValueError(f"incomplete captured records: {path}")
        frame = pd.read_parquet(path.parent / "aie_summary.parquet")
        coordinates = set(zip(frame["aie_column"].astype(int), frame["aie_row"].astype(int)))
        if len(frame) != COLUMNS * ROWS or coordinates != expected_tiles:
            raise ValueError(f"summary is not the complete 38x8 graph grid: {path}")
        if not (frame["observed_bits"] == expected_records * NSAMPLES * 16).all():
            raise ValueError(f"unexpected observed-bit denominator: {path}")
        if not ((frame["bit_errors"] >= 0) & (frame["bit_errors"] <= frame["observed_bits"])).all():
            raise ValueError(f"invalid bit-error counts: {path}")
        settings = {
            "benchmark": benchmark, "input_distribution": distribution, "compute_repeat": cr,
            "frequency_mhz": float(context["frequency_mhz"]),
            "seed": int(context.get("directory_seed", context["seed"])),
            "kernel_id": int(context.get("directory_kernel_id", context["kernel_id"])),
            "voltage": voltage,
        }
        for key, value in settings.items():
            frame[key] = value
        frame["experiment"] = meta["experiment"]
        frames.append(frame)
    if not frames:
        raise ValueError("no complete VEK280 VU summaries match the filters")
    result = pd.concat(frames, ignore_index=True)
    if result.duplicated(CONDITION + ["voltage", "aie_column", "aie_row"]).any():
        raise ValueError("duplicate summaries for the same operating condition and tile")
    result["capture_relative_ber"] = result["bit_errors"] / result["observed_bits"]
    return result


def plot_condition(path, group, settings, args):
    voltages = sorted(group.voltage.unique(), key=parse_voltage)
    columns = min(2, len(voltages))
    rows = (len(voltages) + columns - 1) // columns
    
    # fig, axes = plt.subplots(rows, columns, figsize=(7 * columns, 2.4 * rows + 0.6), squeeze=False)
    fig, axes = plt.subplots(rows, columns, figsize=(3.7, 2.4), squeeze=False)
    
    
    maximum = max(float(group.capture_relative_ber.max()), args.floor * 10)
    norm = LogNorm(vmin=args.floor, vmax=maximum) if args.scale == "log" else Normalize(vmin=0, vmax=maximum)
    image = None
    for ax, voltage in zip(axes.flat, voltages):
        subset = group[group.voltage == voltage]
        matrix = subset.pivot(index="aie_row", columns="aie_column", values="capture_relative_ber").reindex(index=range(ROWS), columns=range(COLUMNS))
        values = matrix.to_numpy()
        display = np.maximum(values, args.floor) if args.scale == "log" else values
        image = ax.imshow(display, origin="lower", cmap=args.cmap, norm=norm, interpolation="nearest", aspect="equal")
        ax.set_title(f"vu_mac16_0 @ {parse_voltage(voltage):g} V", fontweight="bold")
        ax.set_xlabel("AIE column", fontweight="bold")
        ax.set_ylabel("AIE row", fontweight="bold")
        ax.set_xticks([0, 5, 10, 15, 20, 25, 30, 35, 37])
        ax.set_yticks(range(ROWS))
        ax.tick_params(labelsize=8, length=2)
    for ax in list(axes.flat)[len(voltages):]:
        ax.set_visible(False)
    label = benchmark_legend_label(settings["benchmark"].removeprefix("aie_ml_"))
    distribution = settings["input_distribution"].removeprefix("inp").replace("_common_max512", "")
    # fig.suptitle(
    #     f"VEK280 — {label} | {distribution} | CR{settings['compute_repeat']} | "
    #     f"{settings['frequency_mhz']:g} MHz | seed {settings['seed']} | 304 output blocks",
    #     fontsize=11,
    # )
    fig.subplots_adjust(top=0.88, bottom=0.1, left=0.07, right=0.89, hspace=0.8, wspace=0.25)
    colorbar_axis = fig.add_axes([0.92, 0.25, 0.015, 0.45])
    
    fig.colorbar(image, cax=colorbar_axis).set_label(label="BER", weight="bold")
    
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Wrote: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--plots-dir", type=Path, required=True)
    parser.add_argument("--benchmark-regex", default="^aie_ml_long_vector_")
    parser.add_argument("--compute-repeat", type=int, action="append")
    parser.add_argument("--input-distribution", action="append")
    parser.add_argument("--voltage", action="append")
    parser.add_argument("--scale", choices=["log", "linear"], default="log")
    parser.add_argument("--cmap", default="Reds")
    parser.add_argument("--floor", type=float, default=1e-8, help="display floor only; true zero rates remain zero in CSV")
    args = parser.parse_args()
    if not np.isfinite(args.floor) or args.floor <= 0:
        parser.error("--floor must be finite and positive")
    if not args.processed_dir.is_dir():
        parser.error(f"processed directory does not exist: {args.processed_dir}")
    plt.rcParams["font.family"] = "serif"
    print("Reading and validating VEK280 pkt4 summaries...", flush=True)
    frame = read_rows(args)
    csv_dir = args.plots_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_dir / "per_tile_summary.csv", index=False)
    for key, group in frame.groupby(CONDITION, sort=True):
        settings = dict(zip(CONDITION, key))
        name = "__".join(str(value) for value in key)
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        plot_condition(args.plots_dir / f"aie_heatmap__{name}.pdf", group, settings, args)
    (args.plots_dir / "settings.json").write_text(json.dumps({
        "processed_dir": str(args.processed_dir), "columns": COLUMNS, "rows": ROWS,
        "coordinate_system": "decoded output blocks; physical tile attribution not independently validated",
        "reference": "same-campaign captured baseline; functional validation is recorded separately",
        "conditions": CONDITION, "scale": args.scale, "display_floor": args.floor,
    }, indent=2) + "\n")
    print(f"Complete: {len(frame) // (COLUMNS * ROWS)} experiments; full 304-tile grid.", flush=True)


if __name__ == "__main__":
    main()
