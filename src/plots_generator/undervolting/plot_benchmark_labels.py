"""Helpers for human-readable benchmark labels in plots."""

from __future__ import annotations

import re
from pathlib import Path


def benchmark_label_from_context(context: dict[str, object], metadata: dict[str, object] | None = None) -> str:
    metadata = metadata or {}
    workload = context.get("workload") or metadata.get("workload")
    if workload:
        return str(workload)
    input_dir = metadata.get("input_dir")
    if input_dir:
        inferred = benchmark_label_from_experiment_dir(Path(str(input_dir)), context)
        if not inferred.startswith("K"):
            return inferred
    kernel_id = context.get("directory_kernel_id", context.get("kernel_id", "unknown"))
    return f"K{kernel_id}"


def benchmark_label_from_experiment_dir(experiment_dir: Path, context: dict[str, object]) -> str:
    if experiment_dir.parent.name == "ubench_output":
        return experiment_dir.parent.parent.name
    return benchmark_label_from_context(context)


def voltage_label_from_context(context: dict[str, object], metadata: dict[str, object] | None = None) -> str:
    metadata = metadata or {}
    raw = str(context.get("voltage_set", metadata.get("voltage", "")))
    match = re.search(r"VCCINT_[0-9.]+V", raw)
    return match.group(0) if match else raw
