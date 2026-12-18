#!/usr/bin/env python3
"""Plot binary iteration-by-AIE bit-flip heatmaps.

Rows are AIE tiles sorted by descending pooled BER at a reference low voltage
(0.63 V by default, falling back to 0.64 V). Cells are binary:

    1: this AIE had at least one bit flip in this iteration
    0: no bit flips observed for this AIE in this iteration
"""

from __future__ import annotations

import argparse
import csv
import gc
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
from plots_cleanup_v1.benchmark_labels import benchmark_legend_label


def configure_matplotlib() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "versal_undervolting_matplotlib")
    )


def safe_filename(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def voltage_sort_key(value: object) -> tuple[int, float | str]:
    numeric = voltage_numeric(value)
    if numeric is not None:
        return (0, numeric)
    return (1, str(value))


def voltage_numeric(value: object) -> float | None:
    match = re.search(r"[-+]?\d*\.?\d+", str(value))
    return float(match.group(0)) if match else None


def voltage_matches(value: object, target: float, tolerance: float = 5e-4) -> bool:
    numeric = voltage_numeric(value)
    return numeric is not None and abs(numeric - target) <= tolerance


def completed_metadata_paths(processed_root: Path) -> list[Path]:
    return sorted(
        path
        for path in processed_root.rglob("metadata.json")
        if (path.parent / "_SUCCESS").exists()
        and (path.parent / "iteration_aie_by_aie.parquet").exists()
        and (path.parent / "aie_summary.parquet").exists()
        and "__reference__" not in path.parent.name
    )


def metadata_context(metadata_path: Path) -> dict[str, object]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    context = metadata["context"]
    capture_metadata = metadata.get("metadata", {})
    return {
        "metadata_path": metadata_path,
        "experiment": str(metadata["experiment"]),
        "voltage": str(voltage_label_from_context(context, metadata)),
        "benchmark": str(benchmark_label_from_context(context, metadata)),
        "compute_repeat": int(context.get("directory_compute_repeat", context.get("compute_repeat", 0))),
        "seed": int(context.get("directory_seed", context.get("seed", 0))),
        "pl_iters": int(capture_metadata.get("pl_iters", 0)),
    }


def matches_filters(
    context: dict[str, object],
    args: argparse.Namespace,
    *,
    include_voltage_filter: bool = True,
) -> bool:
    if args.benchmark and str(context["benchmark"]) not in set(args.benchmark):
        return False
    if args.benchmark_regex and not re.search(args.benchmark_regex, str(context["benchmark"])):
        return False
    if include_voltage_filter and args.voltage and str(context["voltage"]) not in set(args.voltage):
        return False
    if args.compute_repeat and int(context["compute_repeat"]) not in set(args.compute_repeat):
        return False
    if args.seed and int(context["seed"]) not in set(args.seed):
        return False
    if args.experiment_regex and not re.search(args.experiment_regex, str(context["experiment"])):
        return False
    return True


def read_filtered_contexts(
    processed_root: Path,
    args: argparse.Namespace,
    *,
    include_voltage_filter: bool,
) -> list[dict[str, object]]:
    paths = completed_metadata_paths(processed_root)
    if not paths:
        raise FileNotFoundError(
            "no completed iteration_aie_by_aie.parquet and aie_summary.parquet files "
            f"found below {processed_root}"
        )
    contexts = [metadata_context(path) for path in paths]
    contexts = [
        context
        for context in contexts
        if matches_filters(context, args, include_voltage_filter=include_voltage_filter)
    ]
    if not contexts:
        raise ValueError("no experiments remain after filtering")
    return contexts


def select_plot_contexts(contexts: list[dict[str, object]], args: argparse.Namespace) -> list[dict[str, object]]:
    available_voltages = sorted({str(context["voltage"]) for context in contexts}, key=voltage_sort_key)
    if args.voltage:
        missing = [voltage for voltage in args.voltage if voltage not in available_voltages]
        if missing:
            raise ValueError(f"requested voltage(s) not found: {', '.join(missing)}")
        selected = set(args.voltage)
        contexts = [context for context in contexts if str(context["voltage"]) in selected]
    elif args.voltage_count > 0:
        selected = set(available_voltages[: args.voltage_count])
        contexts = [context for context in contexts if str(context["voltage"]) in selected]
    if not contexts:
        raise ValueError("no experiments remain after voltage selection")
    return contexts


def grouped_contexts(contexts: list[dict[str, object]]) -> list[tuple[tuple[str, str], list[dict[str, object]]]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for context in contexts:
        key = (str(context["benchmark"]), str(context["voltage"]))
        groups.setdefault(key, []).append(context)
    return sorted(groups.items(), key=lambda item: (item[0][0], voltage_sort_key(item[0][1])))


def grouped_contexts_across_workloads(
    contexts: list[dict[str, object]],
) -> list[tuple[tuple[str, str], list[dict[str, object]]]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for context in contexts:
        key = ("all_workloads", str(context["voltage"]))
        groups.setdefault(key, []).append(context)
    return sorted(groups.items(), key=lambda item: voltage_sort_key(item[0][1]))


def choose_sort_voltage(contexts: list[dict[str, object]], preferred: list[float]) -> str:
    available = sorted({str(context["voltage"]) for context in contexts}, key=voltage_sort_key)
    for target in preferred:
        matching = [voltage for voltage in available if voltage_matches(voltage, target)]
        if matching:
            return matching[0]
    raise ValueError(
        "none of the requested AIE-sort voltages were found; available voltages: "
        + ", ".join(available)
    )


def read_aie_ber_order(
    contexts: list[dict[str, object]],
    *,
    benchmark: str,
    sort_voltage: str,
    aie_count: int,
) -> tuple[list[int], dict[int, float]]:
    import numpy as np
    import pyarrow.parquet as pq

    bit_errors = np.zeros(aie_count, dtype=np.float64)
    observed_bits = np.zeros(aie_count, dtype=np.float64)
    observed_aies: set[int] = set()
    for context in contexts:
        if benchmark != "all_workloads" and str(context["benchmark"]) != benchmark:
            continue
        if str(context["voltage"]) != sort_voltage:
            continue
        table = pq.read_table(
            Path(context["metadata_path"]).parent / "aie_summary.parquet",
            columns=["aie", "bit_errors", "observed_bits"],
        )
        aie = table["aie"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        errors = table["bit_errors"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        observed = table["observed_bits"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        if len(aie) and int(aie.max()) > len(bit_errors):
            extra = int(aie.max()) - len(bit_errors)
            bit_errors = np.concatenate([bit_errors, np.zeros(extra, dtype=np.float64)])
            observed_bits = np.concatenate([observed_bits, np.zeros(extra, dtype=np.float64)])
        indices = aie - 1
        np.add.at(bit_errors, indices, errors)
        np.add.at(observed_bits, indices, observed)
        observed_aies.update(int(value) for value in np.unique(aie[observed > 0]))

    if not observed_aies:
        raise ValueError(f"no observed AIEs found at sort voltage {sort_voltage} for {benchmark}")

    ber = np.divide(
        bit_errors,
        observed_bits,
        out=np.zeros_like(bit_errors, dtype=np.float64),
        where=observed_bits > 0,
    )
    order = sorted(observed_aies, key=lambda aie_id: (-float(ber[aie_id - 1]), aie_id))
    return order, {aie_id: float(ber[aie_id - 1]) for aie_id in order}


def read_binary_matrix(
    contexts: list[dict[str, object]],
    *,
    aie_count: int,
    row_order: list[int],
    batch_size: int,
) -> dict[str, object]:
    import numpy as np
    import pyarrow.parquet as pq

    iteration_labels: list[int] = []
    iteration_index: dict[int, int] = {}
    bit_error_matrix = np.zeros((aie_count, 0), dtype=np.float64)
    observed_matrix = np.zeros((aie_count, 0), dtype=np.float64)
    aie_locations: dict[int, tuple[int, int]] = {}

    def ensure_rows(max_aie: int) -> None:
        nonlocal bit_error_matrix, observed_matrix
        if max_aie <= bit_error_matrix.shape[0]:
            return
        extra = max_aie - bit_error_matrix.shape[0]
        bit_error_matrix = np.concatenate(
            [bit_error_matrix, np.zeros((extra, bit_error_matrix.shape[1]), dtype=np.float64)],
            axis=0,
        )
        observed_matrix = np.concatenate(
            [observed_matrix, np.zeros((extra, observed_matrix.shape[1]), dtype=np.float64)],
            axis=0,
        )

    def ensure_columns(keys) -> object:
        nonlocal bit_error_matrix, observed_matrix
        indices = np.empty(len(keys), dtype=np.int64)
        new_count = 0
        for index, key in enumerate(keys):
            int_key = int(key)
            column = iteration_index.get(int_key)
            if column is None:
                column = len(iteration_labels)
                iteration_index[int_key] = column
                iteration_labels.append(int_key)
                new_count += 1
            indices[index] = column
        if new_count:
            bit_error_matrix = np.concatenate(
                [bit_error_matrix, np.zeros((bit_error_matrix.shape[0], new_count), dtype=np.float64)],
                axis=1,
            )
            observed_matrix = np.concatenate(
                [observed_matrix, np.zeros((observed_matrix.shape[0], new_count), dtype=np.float64)],
                axis=1,
            )
        return indices

    for context in contexts:
        pl_iters = int(context["pl_iters"]) if int(context["pl_iters"]) > 0 else 1_000_000
        parquet = pq.ParquetFile(Path(context["metadata_path"]).parent / "iteration_aie_by_aie.parquet")
        for batch in parquet.iter_batches(
            batch_size=batch_size,
            columns=[
                "host_run",
                "pl_iteration",
                "aie",
                "aie_column",
                "aie_row",
                "bit_errors",
                "observed_bits",
            ],
        ):
            host_run = batch.column(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            pl_iteration = batch.column(1).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            aie = batch.column(2).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            aie_column = batch.column(3).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            aie_row = batch.column(4).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            bit_errors = batch.column(5).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            observed_bits = batch.column(6).to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            if not len(aie):
                continue
            ensure_rows(int(aie.max()))
            for aie_id, column, row in zip(aie, aie_column, aie_row):
                aie_locations.setdefault(int(aie_id), (int(column), int(row)))
            keys = host_run * pl_iters + pl_iteration
            unique_keys, inverse = np.unique(keys, return_inverse=True)
            column_indices = ensure_columns(unique_keys)[inverse]
            row_indices = aie - 1
            np.add.at(bit_error_matrix, (row_indices, column_indices), bit_errors)
            np.add.at(observed_matrix, (row_indices, column_indices), observed_bits)

    if not iteration_labels:
        raise ValueError("empty benchmark/voltage group")

    column_order = np.argsort(iteration_labels)
    sorted_iterations = [iteration_labels[index] for index in column_order]
    bit_error_matrix = bit_error_matrix[:, column_order]
    observed_matrix = observed_matrix[:, column_order]
    valid_row_order = [aie_id for aie_id in row_order if 0 < aie_id <= bit_error_matrix.shape[0]]
    if not valid_row_order:
        raise ValueError("empty AIE row order")
    row_indices = np.asarray(valid_row_order, dtype=np.int64) - 1
    binary_matrix = (bit_error_matrix[row_indices, :] > 0).astype(np.uint8)
    observed_binary = (observed_matrix[row_indices, :] > 0).astype(bool)
    binary_masked = np.where(observed_binary, binary_matrix, np.nan)
    return {
        "matrix": binary_masked,
        "iteration_labels": sorted_iterations,
        "row_order": valid_row_order,
        "aie_locations": aie_locations,
        "total_bit_errors": int(bit_error_matrix[row_indices, :].sum()),
        "affected_cells": int(binary_matrix.sum()),
        "observed_cells": int(observed_binary.sum()),
    }


def plot_one(
    path: Path,
    *,
    benchmark: str,
    voltage: str,
    sort_voltage: str,
    raster: dict[str, object],
    sort_ber: dict[int, float],
    cmap_name: str,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns
    from matplotlib.colors import BoundaryNorm, ListedColormap

    matrix = raster["matrix"]
    row_order = raster["row_order"]
    iteration_labels = raster["iteration_labels"]
    assert hasattr(matrix, "shape")

    sns.set_theme(style="white")
    plt.rcParams["font.family"] = "Serif"
    if cmap_name == "paper":
        cmap = ListedColormap(["#ff0000", (0.3295071252, 0.9982548931, 0.0)])
    elif cmap_name == "binary_bitflip":
        cmap = ListedColormap(["#ffffff", "#b2182b"])
    else:
        cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("#d9d9d9")
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)

    width = max(5.0, min(14.0, matrix.shape[1] / 700 + 4.8))
    height = max(2.2, min(6.5, matrix.shape[0] / 65 + 1.3))
    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="none",
        origin="upper",
        cmap=cmap,
        norm=norm,
        rasterized=True,
        resample=False,
    )
    ax.set_xlabel("Iteration", fontweight="bold")
    # ax.set_ylabel("AIE rank", fontweight="bold")
    ax.set_ylabel("AIE Index", fontweight="bold")

    xticks = np.linspace(0, matrix.shape[1] - 1, min(8, matrix.shape[1]), dtype=int)
    ax.set_xticks(xticks, [str(int(iteration_labels[index]) + 1) for index in xticks])
    yticks = np.linspace(0, matrix.shape[0] - 1, min(8, matrix.shape[0]), dtype=int)
    ylabels = [str(int(index) + 1) for index in yticks]
    ax.set_yticks(yticks, ylabels)
    ax.tick_params(axis="x", length=3, width=1.0, direction="out")
    ax.tick_params(axis="y", width=0.45, length=2, labelsize=6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.015, ticks=[0, 1])
    colorbar.set_label("AIE had >=1 bit flip", fontweight="bold")
    colorbar.ax.set_yticklabels(["0", "1"])
    colorbar.outline.set_linewidth(0.4)
    fig.subplots_adjust(left=0.10, right=0.93, bottom=0.20, top=0.98)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "benchmark",
        "legend_label",
        "voltage",
        "sort_voltage",
        "tiles",
        "iterations",
        "observed_cells",
        "affected_cells",
        "total_bit_errors",
        "output_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_groups(
    output_root: Path,
    all_contexts: list[dict[str, object]],
    groups: list[tuple[tuple[str, str], list[dict[str, object]]]],
    args: argparse.Namespace,
    *,
    per_workload: bool,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    preferred_sort_voltages = []
    for value in args.sort_voltage:
        numeric = voltage_numeric(value)
        if numeric is None:
            raise ValueError(f"cannot parse --sort-voltage value as a voltage: {value}")
        preferred_sort_voltages.append(numeric)
    if args.max_groups > 0:
        groups = groups[: args.max_groups]
    for index, ((benchmark, voltage), contexts) in enumerate(groups, start=1):
        sort_voltage = choose_sort_voltage(
            [context for context in all_contexts if benchmark == "all_workloads" or str(context["benchmark"]) == benchmark],
            preferred_sort_voltages,
        )
        row_order, sort_ber = read_aie_ber_order(
            all_contexts,
            benchmark=benchmark,
            sort_voltage=sort_voltage,
            aie_count=args.aie_count,
        )
        output_name = (
            "across_iter_heatmap_any_bitflip_"
            f"{safe_filename(benchmark_legend_label(benchmark))}_{safe_filename(voltage)}"
            f"_sorted_by_{safe_filename(sort_voltage)}_ber.pdf"
        )
        if per_workload:
            output_path = output_root / "per_workload" / safe_filename(benchmark_legend_label(benchmark)) / output_name
        else:
            output_path = output_root / "across_workloads" / output_name
        if args.skip_existing and output_path.exists():
            print(f"[{index}/{len(groups)}] Skipping existing {benchmark} | {voltage}", flush=True)
            continue
        print(
            f"[{index}/{len(groups)}] Plotting {benchmark} | {voltage}; "
            f"row sort voltage: {sort_voltage}",
            flush=True,
        )
        raster = read_binary_matrix(
            contexts,
            aie_count=args.aie_count,
            row_order=row_order,
            batch_size=args.batch_size,
        )
        plot_one(
            output_path,
            benchmark=benchmark,
            voltage=voltage,
            sort_voltage=sort_voltage,
            raster=raster,
            sort_ber=sort_ber,
            cmap_name=args.cmap,
        )
        rows.append(
            {
                "benchmark": benchmark,
                "legend_label": benchmark_legend_label(benchmark),
                "voltage": voltage,
                "sort_voltage": sort_voltage,
                "tiles": int(raster["matrix"].shape[0]),
                "iterations": int(raster["matrix"].shape[1]),
                "observed_cells": int(raster["observed_cells"]),
                "affected_cells": int(raster["affected_cells"]),
                "total_bit_errors": int(raster["total_bit_errors"]),
                "output_path": str(output_path),
            }
        )
        del raster
        gc.collect()
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed_root")
    parser.add_argument("--plots-dir", required=True)
    parser.add_argument("--voltage-count", type=int, default=999)
    parser.add_argument("--voltage", action="append")
    parser.add_argument("--benchmark", action="append")
    parser.add_argument("--benchmark-regex")
    parser.add_argument("--compute-repeat", type=int, action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--experiment-regex")
    parser.add_argument("--aie-count", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=1_000_000)
    parser.add_argument("--sort-voltage", action="append")
    # parser.add_argument("--cmap", default="binary_bitflip")
    parser.add_argument("--cmap", default="gist_rainbow")
    parser.add_argument("--max-groups", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--plot-across-workloads",
        action="store_true",
        help="Also generate heatmaps aggregated across all workloads for each voltage.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.sort_voltage:
        args.sort_voltage = ["0.63", "0.64"]
    processed_root = Path(args.processed_root).expanduser().resolve()
    plots_dir = Path(args.plots_dir).expanduser().resolve()
    output_dir = plots_dir / "iteration_aie_any_bitflip_heatmap"
    configure_matplotlib()
    sort_contexts = read_filtered_contexts(processed_root, args, include_voltage_filter=False)
    contexts = select_plot_contexts(sort_contexts, args)
    rows: list[dict[str, object]] = []
    if args.plot_across_workloads:
        rows.extend(
            plot_groups(
                output_dir,
                sort_contexts,
                grouped_contexts_across_workloads(contexts),
                args,
                per_workload=False,
            )
        )
    rows.extend(
        plot_groups(output_dir, sort_contexts, grouped_contexts(contexts), args, per_workload=True)
    )
    csv_path = plots_dir / "csv" / "iteration_aie_any_bitflip_heatmap.csv"
    write_csv(csv_path, rows)
    print(f"Wrote {len(rows)} binary heatmaps to {output_dir}")
    print(f"Wrote: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
