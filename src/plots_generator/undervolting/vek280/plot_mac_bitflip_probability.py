#!/usr/bin/env python3
"""Compare per-block bit-flip probabilities at each board's lowest usable voltage.

One observation is one decoded output block's affected-iteration count divided
by its observed iterations. All blocks, including zero-probability blocks, are
included. This is a descriptive comparison of existing measurements.
"""

from __future__ import annotations

import json
import re

COMPUTE_REPEAT = 512
SEED = 1
FREQUENCY_LABEL_MHZ = 1250
OBSERVED_ITERATIONS = 5000
INPUT_DISTRIBUTION = "inpuniform_common_max512"
BOARD_LABELS = ["VCK190", "VEK280"]
BENCHMARKS = {
    "VCK190": "long_vector_03_i16_mac16_gemmstyle_long_2i1o",
    "VEK280": "aie_ml_long_vector_03_i16_mac16_gemmstyle_long_2i1o",
}


def load_board(processed_root, board):
    import pandas as pd

    candidates = []
    # Limit scans to the requested benchmark when present at the root.
    scan_root = processed_root / BENCHMARKS[board]
    if not scan_root.is_dir():
        scan_root = processed_root
    for path in scan_root.rglob("metadata.json"):
        if not (path.parent / "_SUCCESS").is_file() or not (path.parent / "aie_summary.parquet").is_file():
            continue
        metadata = json.loads(path.read_text())
        context = metadata["context"]
        benchmark = context.get("workload", metadata.get("workload"))
        name = metadata["experiment"]
        match = re.search(r"VCCINT_([0-9.]+)V", name)
        if benchmark != BENCHMARKS[board] or not match or INPUT_DISTRIBUTION not in name:
            continue
        if int(context.get("directory_compute_repeat", context["compute_repeat"])) != COMPUTE_REPEAT:
            continue
        if int(context.get("directory_seed", context["seed"])) != SEED:
            continue
        if float(context.get("frequency_mhz", 0)) != FREQUENCY_LABEL_MHZ:
            continue
        if metadata.get("reference_source") != "capture":
            raise ValueError(f"Expected captured nominal reference: {path}")
        if int(metadata["observed_records"]) != OBSERVED_ITERATIONS or int(metadata["expected_records"]) != OBSERVED_ITERATIONS:
            continue
        candidates.append((float(match.group(1)), path, metadata))
    if not candidates:
        raise ValueError(f"No complete matching {board} measurement under {processed_root}")
    lowest = min(row[0] for row in candidates)
    selected = [row for row in candidates if row[0] == lowest]
    if len(selected) != 1:
        raise ValueError(f"Ambiguous {board} lowest-voltage measurement: {len(selected)} candidates")
    voltage, path, metadata = selected[0]
    frame = pd.read_parquet(path.parent / "aie_summary.parquet")
    raw = metadata["metadata"]
    columns, rows = int(raw["num_columns"]), int(raw["aies_per_column"])
    expected_geometry = (50, 8) if board == "VCK190" else (38, 8)
    if (columns, rows) != expected_geometry:
        raise ValueError(f"Unexpected {board} geometry: {(columns, rows)}")
    coords = set(zip(frame.aie_column, frame.aie_row))
    if len(frame) != columns * rows or coords != {(col, row) for col in range(columns) for row in range(rows)}:
        raise ValueError(f"Incomplete decoded grid: {path}")
    if not ((frame.observed_records == OBSERVED_ITERATIONS) & (frame.error_records >= 0) & (frame.error_records <= frame.observed_records)).all():
        raise ValueError(f"Invalid affected-iteration counts: {path}")
    frame = frame[["aie_column", "aie_row", "error_records", "observed_records"]].copy()
    frame["probability"] = frame.error_records / frame.observed_records
    frame["board"] = board
    frame["voltage"] = voltage
    provenance = {
        "board": board, "selected_voltage": voltage,
        "available_complete_voltages": sorted({row[0] for row in candidates}),
        "metadata_path": str(path), "reference_source": metadata["reference_source"],
        "reference_path": metadata["reference_path"],
        "decoded_blocks": len(frame), "samples_per_block": int(raw["nsamples"]),
        "host_batches": int(raw["host_batches"]), "pl_iters": int(raw["pl_iters"]),
        "observed_iterations": OBSERVED_ITERATIONS,
        "mean_probability": float(frame.probability.mean()),
        "median_probability": float(frame.probability.median()),
        "zero_probability_blocks": int((frame.probability == 0).sum()),
    }
    return frame, provenance
