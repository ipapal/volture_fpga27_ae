#!/usr/bin/env python3
"""Compare int16 and FP32 BER/MRE correlation across input distributions."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from plot_benchmark_labels import benchmark_label_from_context, voltage_label_from_context
from plots_cleanup_v1.plot_memory_input_distribution_bitflips import (
    input_distribution_from_context,
)


INPUT_LABELS = {
    "inpcheckerboard_common_max512": ("Checkerboard", "Checkerboard"),
    "inpconstant_all_ones": ("Constant", "Const. ones"),
    "inpconstant_max_i16": ("Constant", "Const. max"),
    "inpconstant_zeroes": ("Constant", "Const. zero"),
    "inpnormal_common_max512": ("Normal", "Normal common"),
    "inpnormal_scalar_mul_max512": ("Normal", "Normal mul"),
    "inpskewed_common_max512": ("Skewed", "Skewed common"),
    "inpskewed_scalar_mul_max512": ("Skewed", "Skewed mul"),
    "inpuniform_common_max512": ("Uniform", "Uniform common"),
    "inpuniform_scalar_mul_max512": ("Uniform", "Uniform mul"),
    "inpcheckerboard_fp32_minmax_true": ("Checkerboard", "Checkerboard"),
    "inpconstant_fp32_highexp_highmant": ("Constant", "Const. high E/M"),
    "inpconstant_fp32_lowexp_highmant": ("Constant", "Const. low E/high M"),
    "inpconstant_fp32_lowexp_lowmant": ("Constant", "Const. low E/M"),
    "inpnormal_fp32_large_max512": ("Normal", "Normal large"),
    "inpnormal_fp32_low_max512": ("Normal", "Normal low"),
    "inpskewed_fp32_large_max512": ("Skewed", "Skewed large"),
    "inpskewed_fp32_low_max512": ("Skewed", "Skewed low"),
    "inpuniform_fp32_large_max512": ("Uniform", "Uniform large"),
    "inpuniform_fp32_low_max512": ("Uniform", "Uniform low"),
}

FAMILY_COLORS = {
    "Checkerboard": "#4C78A8",
    "Constant": "#F58518",
    "Normal": "#54A24B",
    "Skewed": "#B279A2",
    "Uniform": "#E45756",
}


def configure_matplotlib() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "versal_undervolting_matplotlib")
    )


def completed_metadata_paths(processed_root: Path) -> list[Path]:
    return sorted(
        path
        for path in processed_root.rglob("metadata.json")
        if (path.parent / "_SUCCESS").exists()
        and (path.parent / "aie_summary.parquet").exists()
        and (path.parent / "aie_simd_lane.parquet").exists()
        and "__reference__" not in path.parent.name
    )


def read_metrics(processed_root: Path, datatype: str):
    import pandas as pd
    import pyarrow.parquet as pq

    frames = []
    for metadata_path in completed_metadata_paths(processed_root):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        context = metadata["context"]
        input_distribution = input_distribution_from_context(context, metadata)
        family, input_label = INPUT_LABELS.get(
            input_distribution, ("Other", input_distribution.removeprefix("inp"))
        )
        common = {
            "datatype": datatype,
            "benchmark": benchmark_label_from_context(context, metadata),
            "voltage": voltage_label_from_context(context, metadata),
            "input_distribution": input_distribution,
            "input_family": family,
            "input_label": input_label,
        }

        ber = pq.read_table(
            metadata_path.parent / "aie_summary.parquet",
            columns=["aie_column", "aie_row", "bit_errors", "observed_bits"],
        ).to_pandas()
        mre = pq.read_table(
            metadata_path.parent / "aie_simd_lane.parquet",
            columns=["aie_column", "aie_row", "relative_error_sum", "samples"],
        ).to_pandas()
        mre = (
            mre.groupby(["aie_column", "aie_row"], as_index=False)
            .agg(relative_error_sum=("relative_error_sum", "sum"), samples=("samples", "sum"))
        )
        joined = ber.merge(mre, on=["aie_column", "aie_row"], how="inner")
        for key, value in common.items():
            joined[key] = value
        frames.append(joined)

    if not frames:
        raise FileNotFoundError(f"no completed BER/MRE summaries found below {processed_root}")
    frame = pd.concat(frames, ignore_index=True)
    keys = [
        "datatype",
        "benchmark",
        "voltage",
        "input_distribution",
        "input_family",
        "input_label",
        "aie_column",
        "aie_row",
    ]
    return (
        frame.groupby(keys, as_index=False)
        .agg(
            bit_errors=("bit_errors", "sum"),
            observed_bits=("observed_bits", "sum"),
            relative_error_sum=("relative_error_sum", "sum"),
            samples=("samples", "sum"),
        )
    )


def add_metrics(frame):
    import numpy as np

    frame = frame.copy()
    frame["ber"] = np.divide(
        frame["bit_errors"],
        frame["observed_bits"],
        out=np.zeros(len(frame), dtype=float),
        where=frame["observed_bits"].to_numpy() > 0,
    )
    frame["mre"] = np.divide(
        frame["relative_error_sum"],
        frame["samples"],
        out=np.zeros(len(frame), dtype=float),
        where=frame["samples"].to_numpy() > 0,
    )
    finite = np.isfinite(frame["ber"]) & np.isfinite(frame["mre"])
    return frame[finite & (frame["ber"] > 0) & (frame["mre"] > 0)].copy()


def correlations(frame, min_samples: int):
    import numpy as np
    import pandas as pd

    rows = []
    for keys, subset in frame.groupby(
        ["datatype", "input_distribution", "input_family", "input_label"], sort=False
    ):
        datatype, input_distribution, input_family, input_label = keys
        enough_samples = len(subset) >= min_samples
        rows.append(
            {
                "datatype": datatype,
                "input_distribution": input_distribution,
                "input_family": input_family,
                "input_label": input_label,
                "affected_aies": len(subset),
                "benchmarks": subset["benchmark"].nunique(),
                "voltages": subset["voltage"].nunique(),
                "minimum_samples_met": enough_samples,
                "spearman": (
                    subset["ber"].corr(subset["mre"], method="spearman")
                    if enough_samples
                    else float("nan")
                ),
                "pearson_log10": (
                    np.log10(subset["ber"]).corr(
                        np.log10(subset["mre"]), method="pearson"
                    )
                    if enough_samples
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame.from_records(rows)


def plot(
    path: Path,
    frame,
    correlation_frame,
    max_points_per_family: int,
    correlation_metric: str,
) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"
    datatypes = [value for value in ("int16", "fp32") if value in set(frame["datatype"])]

    fig, axes = plt.subplots(2, len(datatypes), figsize=(7.2, 5.0), squeeze=False)
    legend_handles = {}
    for column, datatype in enumerate(datatypes):
        datatype_frame = frame[frame["datatype"] == datatype]
        scatter_ax = axes[0, column]
        for family in FAMILY_COLORS:
            rows = datatype_frame[datatype_frame["input_family"] == family]
            if rows.empty:
                continue
            if len(rows) > max_points_per_family:
                rows = rows.sample(max_points_per_family, random_state=17)
            points = scatter_ax.scatter(
                rows["ber"],
                rows["mre"],
                s=5,
                # alpha=0.22,
                linewidths=0,
                rasterized=True,
                color=FAMILY_COLORS[family],
                label=family,
            )
            legend_handles.setdefault(family, points)
        if correlation_metric == "spearman":
            overall_correlation = datatype_frame["ber"].corr(
                datatype_frame["mre"], method="spearman"
            )
            correlation_symbol = r"$\rho$"
        else:
            import numpy as np

            overall_correlation = np.log10(datatype_frame["ber"]).corr(
                np.log10(datatype_frame["mre"]), method="pearson"
            )
            correlation_symbol = r"$r_{\log}$"
        scatter_ax.set_title(
            f"{datatype.upper()}  ({correlation_symbol}={overall_correlation:.2f})",
            fontweight="bold",
        )
        scatter_ax.set_xscale("log")
        scatter_ax.set_yscale("log")
        scatter_ax.set_xlabel("BER", fontweight="bold")
        scatter_ax.grid(True, which="both", linestyle="--", linewidth=0.45)
        if column == 0:
            scatter_ax.set_ylabel("MRE", fontweight="bold")

        corr_ax = axes[1, column]
        corr = correlation_frame[correlation_frame["datatype"] == datatype].copy()
        corr["family_order"] = corr["input_family"].map(
            {family: index for index, family in enumerate(FAMILY_COLORS)}
        )
        corr = corr.sort_values(["family_order", "input_label"])
        positions = range(len(corr))
        valid = corr[correlation_metric].notna()
        corr_ax.scatter(
            [position for position, keep in zip(positions, valid) if keep],
            corr.loc[valid, correlation_metric],
            s=28,
            color=[
                FAMILY_COLORS.get(value, "#777777")
                for value in corr.loc[valid, "input_family"]
            ],
            edgecolor="black",
            linewidth=0.4,
            zorder=3,
        )
        corr_ax.axhline(0, color="#777777", linewidth=0.6)
        corr_ax.set_ylim(-1.05, 1.05)
        corr_ax.set_xticks(list(positions), corr["input_label"], rotation=45, ha="right")
        corr_ax.set_xlabel("Input Distribution", fontweight="bold")
        corr_ax.grid(True, axis="y", linestyle="--", linewidth=0.45, alpha=0.65)
        if column == 0:
            corr_ax.set_ylabel(
                "Spearman $\\rho$"
                if correlation_metric == "spearman"
                else "Pearson $r$ (log-log)",
                fontweight="bold",
            )

    labels = [family for family in FAMILY_COLORS if family in legend_handles]
    fig.legend(
        [legend_handles[label] for label in labels],
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=len(labels),
        frameon=False,
        markerscale=3.2,
        handletextpad=0.35,
        columnspacing=1.2,
    )
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.24, top=0.90, hspace=0.42, wspace=0.23)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int16-processed", required=True)
    parser.add_argument("--fp32-processed", required=True)
    parser.add_argument("--plots-dir", required=True)
    parser.add_argument("--max-points-per-family", type=int, default=12000)
    parser.add_argument("--minimum-correlation-samples", type=int, default=20)
    parser.add_argument(
        "--correlation-metric",
        choices=["spearman", "pearson_log10"],
        default="spearman",
    )
    parser.add_argument(
        "--output-name", default="ber_mre_correlation_by_datatype_and_input_distribution.pdf"
    )
    parser.add_argument(
        "--csv-name", default="ber_mre_correlation_by_datatype_and_input_distribution.csv"
    )
    return parser


def main() -> int:
    import pandas as pd

    args = build_parser().parse_args()
    configure_matplotlib()
    frames = [
        read_metrics(Path(args.int16_processed).expanduser().resolve(), "int16"),
        read_metrics(Path(args.fp32_processed).expanduser().resolve(), "fp32"),
    ]
    frame = add_metrics(pd.concat(frames, ignore_index=True))
    correlation_frame = correlations(frame, args.minimum_correlation_samples)
    plots_dir = Path(args.plots_dir).expanduser().resolve()
    output_path = plots_dir / args.output_name
    csv_path = plots_dir / "csv" / args.csv_name
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    correlation_frame.to_csv(csv_path, index=False)
    plot(
        output_path,
        frame,
        correlation_frame,
        args.max_points_per_family,
        args.correlation_metric,
    )
    print(f"Wrote: {output_path}")
    print(f"Wrote: {csv_path}")
    print(
        f"Completed: {len(frame)} affected AIE samples, "
        f"{len(correlation_frame)} datatype/input correlations"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
