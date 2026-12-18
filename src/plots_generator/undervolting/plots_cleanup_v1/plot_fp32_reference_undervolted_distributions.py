#!/usr/bin/env python3
"""Compare matched reference and undervolted FP32 output-value distributions."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

from plot_datatype_ber_mre_correlation_by_input_distribution import (
    FAMILY_COLORS,
    INPUT_LABELS,
)
from benchmark_labels import benchmark_legend_label
from plots_cleanup_v1.plot_memory_input_distribution_bitflips import (
    input_distribution_from_context,
)


def configure_matplotlib() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "versal_undervolting_matplotlib"),
    )


def voltage_sort_key(value: object) -> tuple[int, float | str]:
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    return (0, float(match.group(0))) if match else (1, str(value))


def display_voltage(value: object) -> str:
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    return f"{float(match.group(0)):.2f}V" if match else str(value)


def safe_filename(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def capture_path(metadata: dict[str, object]) -> Path:
    input_dir = Path(str(metadata["input_dir"]))
    capture_name = str(
        metadata.get("metadata", {}).get("capture_output_file", "output_all_batches.bin.zst")
    )
    candidates = [
        input_dir / capture_name,
        input_dir / "output_all_batches.bin.zst",
        input_dir / "output_all_batches.bin",
    ]
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"no output capture found below {input_dir}")
    return path


def selected_experiments(processed_root: Path, args: argparse.Namespace, *, summaries_only=False):
    pattern = re.compile(args.benchmark_regex)
    rows = []
    for metadata_path in sorted(processed_root.rglob("metadata.json")):
        if "__reference__" in metadata_path.parent.name:
            continue
        if not (metadata_path.parent / "_SUCCESS").exists():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        context = metadata["context"]
        benchmark = str(context.get("workload", metadata.get("experiment", "")))
        if not pattern.search(benchmark):
            continue
        compute_repeat = int(
            context.get("directory_compute_repeat", context.get("compute_repeat", 0))
        )
        if args.compute_repeat and compute_repeat not in args.compute_repeat:
            continue
        distribution = input_distribution_from_context(context, metadata)
        family, input_label = INPUT_LABELS.get(
            distribution, ("Other", distribution.removeprefix("inp"))
        )
        if family not in FAMILY_COLORS:
            continue
        voltage = str(context.get("voltage_set", ""))
        match = re.search(r"VCCINT_[-+]?\d*\.?\d+V", voltage)
        if not match:
            continue
        voltage = match.group(0)
        reference_path = Path(str(metadata.get("reference_path", "")))
        if not summaries_only and not reference_path.is_file():
            continue
        rows.append(
            {
                "benchmark": benchmark,
                "benchmark_id": benchmark_legend_label(benchmark),
                "compute_repeat": compute_repeat,
                "distribution": distribution,
                "family": family,
                "input_label": input_label,
                "voltage": voltage,
                "metadata_path": metadata_path,
                "output_dir": metadata_path.parent,
                "reference_path": reference_path,
                "undervolted_path": None if summaries_only else capture_path(metadata),
                "record_bytes": int(metadata["metadata"]["output_bytes_per_iter"]),
                "host_batches": int(metadata["metadata"].get("host_batches", 0)),
                "pl_iters": int(metadata["metadata"].get("pl_iters", 0)),
                "observed_records": int(metadata.get("observed_records", 0)),
            }
        )
    if not rows:
        raise FileNotFoundError("no matching completed FP32 capture pairs found")
    available = sorted({str(row["voltage"]) for row in rows}, key=voltage_sort_key)
    voltages = args.voltage or available[: args.voltage_count]
    missing = [voltage for voltage in voltages if voltage not in available]
    if missing:
        raise ValueError(f"requested voltage(s) not found: {', '.join(missing)}")
    return [row for row in rows if row["voltage"] in set(voltages)], voltages


def read_capture_prefix(path: Path, byte_count: int) -> bytes:
    if path.suffix != ".zst":
        with path.open("rb") as handle:
            data = handle.read(byte_count)
    else:
        import zstandard

        with path.open("rb") as compressed:
            with zstandard.ZstdDecompressor().stream_reader(compressed) as reader:
                data = reader.read(byte_count)
    if len(data) != byte_count:
        raise ValueError(f"{path} yielded {len(data)} bytes; expected {byte_count}")
    return data


def sample_capture(
    path: Path,
    record_bytes: int,
    records: int,
    samples_per_experiment: int,
):
    import numpy as np

    raw = read_capture_prefix(path, record_bytes * records)
    values = np.frombuffer(raw, dtype="<f4")
    if len(values) > samples_per_experiment:
        indices = np.linspace(0, len(values) - 1, samples_per_experiment, dtype=np.int64)
        values = values[indices]
    valid = ~np.isnan(values)
    plotted_values = np.nan_to_num(
        values[valid].astype(np.float64, copy=False),
        posinf=np.finfo(np.float32).max,
        neginf=-np.finfo(np.float32).max,
    )
    return plotted_values, int((~np.isfinite(values)).sum()), int((plotted_values == 0).sum())


def sample_mismatching_capture_pair(
    reference_path: Path,
    undervolted_path: Path,
    record_bytes: int,
    records: int,
    samples_per_experiment: int,
):
    import numpy as np

    byte_count = record_bytes * records
    reference_raw = read_capture_prefix(reference_path, byte_count)
    undervolted_raw = read_capture_prefix(undervolted_path, byte_count)
    reference_bits = np.frombuffer(reference_raw, dtype="<u4")
    undervolted_bits = np.frombuffer(undervolted_raw, dtype="<u4")
    mismatches = reference_bits != undervolted_bits
    mismatch_count = int(mismatches.sum())
    reference = reference_bits[mismatches].view("<f4")
    undervolted = undervolted_bits[mismatches].view("<f4")
    if len(reference) > samples_per_experiment:
        indices = np.linspace(
            0, len(reference) - 1, samples_per_experiment, dtype=np.int64
        )
        reference = reference[indices]
        undervolted = undervolted[indices]
    valid_pair = ~np.isnan(reference) & ~np.isnan(undervolted)
    pair = {}
    for source, values in (
        ("reference", reference),
        ("undervolted", undervolted),
    ):
        plotted_values = np.nan_to_num(
            values[valid_pair].astype(np.float64, copy=False),
            posinf=np.finfo(np.float32).max,
            neginf=-np.finfo(np.float32).max,
        )
        pair[source] = (
            plotted_values,
            int((~np.isfinite(values)).sum()),
            int((plotted_values == 0).sum()),
        )
    return pair, mismatch_count


def collect_values(experiments, args: argparse.Namespace):
    import numpy as np

    cache = {}
    grouped = {}
    audit_rows = []
    total = len(experiments)
    for index, experiment in enumerate(experiments, start=1):
        print(
            f"[{index}/{total}] {experiment['benchmark']} | "
            f"{experiment['distribution']} | {experiment['voltage']}",
            flush=True,
        )
        pair = {}
        mismatch_count = None
        if args.mismatches_only:
            cache_key = (
                str(experiment["reference_path"]),
                str(experiment["undervolted_path"]),
                int(experiment["record_bytes"]),
                args.records_per_experiment,
                args.samples_per_experiment,
            )
            if cache_key not in cache:
                cache[cache_key] = sample_mismatching_capture_pair(
                    Path(experiment["reference_path"]),
                    Path(experiment["undervolted_path"]),
                    int(experiment["record_bytes"]),
                    args.records_per_experiment,
                    args.samples_per_experiment,
                )
            sampled, mismatch_count = cache[cache_key]
        else:
            sampled = {}
            for source, path_key in (
                ("reference", "reference_path"),
                ("undervolted", "undervolted_path"),
            ):
                path = Path(experiment[path_key])
                cache_key = (
                    str(path),
                    int(experiment["record_bytes"]),
                    args.records_per_experiment,
                    args.samples_per_experiment,
                )
                if cache_key not in cache:
                    cache[cache_key] = sample_capture(
                        path,
                        int(experiment["record_bytes"]),
                        args.records_per_experiment,
                        args.samples_per_experiment,
                    )
                sampled[source] = cache[cache_key]
        for source, path_key in (
            ("reference", "reference_path"),
            ("undervolted", "undervolted_path"),
        ):
            path = Path(experiment[path_key])
            values, nonfinite, zeros = sampled[source]
            pair[source] = values
            audit_rows.append(
                {
                    "voltage": experiment["voltage"],
                    "family": experiment["family"],
                    "input_distribution": experiment["distribution"],
                    "benchmark": experiment["benchmark"],
                    "benchmark_id": experiment["benchmark_id"],
                    "compute_repeat": experiment["compute_repeat"],
                    "source": source,
                    "plotted_samples": len(values),
                    "nonfinite_samples": nonfinite,
                    "zero_samples": zeros,
                    "mismatched_values": mismatch_count,
                    "capture_path": str(path),
                }
            )
        if not len(pair["reference"]):
            continue
        key = (str(experiment["voltage"]), str(experiment["distribution"]))
        destination = grouped.setdefault(key, {"reference": [], "undervolted": []})
        destination["reference"].append(pair["reference"])
        destination["undervolted"].append(pair["undervolted"])
    return {
        key: {source: np.concatenate(chunks) for source, chunks in values.items()}
        for key, values in grouped.items()
    }, audit_rows


def density_rows(grouped, voltages: list[str], args: argparse.Namespace):
    import numpy as np
    from scipy.ndimage import gaussian_filter1d

    rows = []
    for voltage in voltages:
        distributions = {
            distribution
            for grouped_voltage, distribution in grouped
            if grouped_voltage == voltage
        }
        for distribution, (family, input_label) in INPUT_LABELS.items():
            if distribution not in distributions:
                continue
            values = grouped.get((voltage, distribution))
            if not values:
                continue
            combined = np.concatenate([values["reference"], values["undervolted"]])
            lower, upper = np.quantile(
                combined, [args.tail_quantile, 1.0 - args.tail_quantile]
            )
            if lower == upper:
                lower -= 0.5
                upper += 0.5
            edges = np.linspace(float(lower), float(upper), args.bins + 1)
            centers = (edges[:-1] + edges[1:]) / 2.0
            for source in ("reference", "undervolted"):
                density, _ = np.histogram(values[source], bins=edges, density=True)
                if args.smoothing_sigma > 0:
                    density = gaussian_filter1d(density, args.smoothing_sigma)
                    area = np.trapezoid(density, centers)
                    if area > 0:
                        density /= area
                for x_value, y_value in zip(centers, density):
                    rows.append(
                        {
                            "voltage": voltage,
                            "family": family,
                            "input_distribution": distribution,
                            "input_label": input_label,
                            "source": source,
                            "output_value": float(x_value),
                            "density": float(y_value),
                            "range_low": float(lower),
                            "range_high": float(upper),
                        }
                    )
    return rows


def plot_voltage(path: Path, frame, voltage: str) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="white", context="paper")
    plt.rcParams["font.family"] = "Serif"
    voltage_distributions = set(
        frame.loc[frame["voltage"] == voltage, "input_distribution"]
    )
    distributions = [
        distribution
        for distribution in INPUT_LABELS
        if distribution in voltage_distributions
    ]
    colors = sns.color_palette("mako", n_colors=len(FAMILY_COLORS) + 2)[1:-1]
    family_colors = dict(zip(FAMILY_COLORS, colors))
    fig, axes = plt.subplots(
        1,
        len(distributions),
        figsize=(max(7.2, 1.55 * len(distributions)), 2.5),
        squeeze=False,
    )
    for ax, distribution in zip(axes[0], distributions):
        rows = frame[
            (frame["voltage"] == voltage)
            & (frame["input_distribution"] == distribution)
        ]
        family = str(rows["family"].iloc[0])
        input_label = str(rows["input_label"].iloc[0])
        for source, linestyle in (("reference", "-"), ("undervolted", "--")):
            source_rows = rows[rows["source"] == source]
            ax.plot(
                source_rows["output_value"],
                source_rows["density"],
                color=family_colors[family],
                linestyle=linestyle,
                linewidth=1.0 if source == "reference" else 1.5,
                alpha=0.45 if source == "reference" else 1.0,
                zorder=2 if source == "reference" else 3,
                label="Reference" if source == "reference" else "Undervolted",
            )
        ax.set_title(input_label, fontweight="bold")
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.65)
        ax.tick_params(length=2)
    axes[0, 0].set_ylabel("Density", fontweight="bold")
    fig.supxlabel("FP32 Output Value", fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=2,
        frameon=False,
    )
    fig.suptitle(display_voltage(voltage), y=0.83, fontweight="bold")
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.21, top=0.63, wspace=0.30)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed_root")
    parser.add_argument("--plots-dir", required=True)
    parser.add_argument("--benchmark-regex", default=".*")
    parser.add_argument(
        "--compute-repeat",
        type=int,
        action="append",
        help="include this compute repeat; repeat the option to select several (default: all)",
    )
    parser.add_argument("--voltage", action="append")
    parser.add_argument("--voltage-count", type=int, default=2)
    parser.add_argument("--records-per-experiment", type=int, default=1)
    parser.add_argument("--samples-per-experiment", type=int, default=20000)
    parser.add_argument(
        "--mismatches-only",
        action="store_true",
        help="compare reference and undervolted values only where their FP32 bits differ",
    )
    parser.add_argument("--bins", type=int, default=180)
    parser.add_argument("--tail-quantile", type=float, default=0.001)
    parser.add_argument("--smoothing-sigma", type=float, default=1.2)
    parser.add_argument(
        "--output-dir-name",
        default="fp32_reference_undervolted_distributions",
    )
    return parser


def main() -> int:
    import pandas as pd

    args = build_parser().parse_args()
    if args.voltage_count <= 0 or args.records_per_experiment <= 0:
        raise ValueError("voltage and record counts must be positive")
    if args.samples_per_experiment <= 0 or args.bins < 2:
        raise ValueError("sample count must be positive and bins must be at least 2")
    if not 0 <= args.tail_quantile < 0.5:
        raise ValueError("--tail-quantile must satisfy 0 <= value < 0.5")
    configure_matplotlib()
    experiments, _available_voltages = selected_experiments(
        Path(args.processed_root).expanduser().resolve(), args
    )
    plots_dir = Path(args.plots_dir).expanduser().resolve()
    output_dir = plots_dir / args.output_dir_name
    csv_dir = plots_dir / "csv" / args.output_dir_name
    csv_dir.mkdir(parents=True, exist_ok=True)
    configurations = sorted(
        {
            (
                str(experiment["benchmark"]),
                str(experiment["benchmark_id"]),
                int(experiment["compute_repeat"]),
            )
            for experiment in experiments
        },
        key=lambda item: (item[1], item[2], item[0]),
    )
    curve_rows = []
    audit_rows = []
    written = 0
    for config_index, (benchmark, benchmark_id, compute_repeat) in enumerate(
        configurations, start=1
    ):
        config_experiments = [
            experiment
            for experiment in experiments
            if experiment["benchmark"] == benchmark
            and int(experiment["compute_repeat"]) == compute_repeat
        ]
        voltages = sorted(
            {str(experiment["voltage"]) for experiment in config_experiments},
            key=voltage_sort_key,
        )
        print(
            f"Configuration [{config_index}/{len(configurations)}]: "
            f"{benchmark_id}, CR{compute_repeat}",
            flush=True,
        )
        grouped, config_audit_rows = collect_values(config_experiments, args)
        config_curve_rows = density_rows(grouped, voltages, args)
        for row in config_curve_rows:
            row["benchmark"] = benchmark
            row["benchmark_id"] = benchmark_id
            row["compute_repeat"] = compute_repeat
        curve_rows.extend(config_curve_rows)
        audit_rows.extend(config_audit_rows)
        config_frame = pd.DataFrame.from_records(config_curve_rows)
        config_dir = output_dir / safe_filename(benchmark_id) / f"cr{compute_repeat}"
        plotted_voltages = set(config_frame.get("voltage", []))
        for voltage in voltages:
            if voltage not in plotted_voltages:
                print(
                    f"Skipped: {benchmark_id}, CR{compute_repeat}, {voltage} "
                    "has no plottable non-NaN outputs"
                )
                continue
            output_path = config_dir / (
                f"fp32_reference_vs_undervolted_{safe_filename(voltage)}.pdf"
            )
            plot_voltage(output_path, config_frame, voltage)
            print(f"Wrote: {output_path}")
            written += 1
    curve_frame = pd.DataFrame.from_records(curve_rows)
    curve_frame.to_csv(csv_dir / "density_curves.csv", index=False)
    pd.DataFrame.from_records(audit_rows).to_csv(csv_dir / "sample_audit.csv", index=False)
    print(f"Wrote: {csv_dir / 'density_curves.csv'}")
    print(f"Wrote: {csv_dir / 'sample_audit.csv'}")
    print(
        f"Completed: {len(experiments)} experiment pairs, "
        f"{len(configurations)} benchmark/CR configurations, {written} plots"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
