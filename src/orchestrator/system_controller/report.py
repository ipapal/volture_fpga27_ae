from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from campaign import voltage_sets
from common import format_float
from state import read_state, state_path


GROUP_FIELDS = ["kernel", "input_profile", "frequency_mhz", "kernel_id", "compute_repeat", "seed"]
PASS_STATUSES = {"completed"}
STOP_STATUSES = {"crashed", "failed", "blocked"}


def voltage_lookup(campaign: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    return {item["name"]: {rail: float(value) for rail, value in item["rails"].items()} for item in voltage_sets(campaign)}


def group_key(row: Dict[str, str]) -> Tuple[str, ...]:
    return tuple(row.get(field, "") for field in GROUP_FIELDS)


def group_sort_key(key: Tuple[str, ...]) -> Tuple[str, str, float, int, int, int]:
    kernel, input_profile, frequency_mhz, kernel_id, compute_repeat, seed = key
    return (kernel, input_profile, float(frequency_mhz), int(kernel_id), int(compute_repeat), int(seed))


def status_counts(rows: Iterable[Dict[str, str]]) -> str:
    counts: Dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return " ".join(f"{status}:{counts[status]}" for status in sorted(counts))


def rail_direction(campaign: Dict[str, Any], rail: str) -> str:
    values = [rails[rail] for rails in voltage_lookup(campaign).values() if rail in rails]
    if len(values) < 2:
        return "descending"
    return "ascending" if values[-1] > values[0] else "descending"


def boundary_values(
    completed: List[float],
    stopped: List[float],
    direction: str,
) -> Tuple[str, str, str]:
    if not completed:
        stopped_value = min(stopped) if direction == "ascending" and stopped else max(stopped) if stopped else None
        return "", format_float(stopped_value) if stopped_value is not None else "", ""

    if direction == "ascending":
        edge_completed = max(completed)
        next_stopped = [value for value in stopped if value > edge_completed]
        anomaly_stopped = [value for value in stopped if value <= edge_completed]
        stopped_value = min(next_stopped) if next_stopped else None
        anomaly_value = max(anomaly_stopped) if anomaly_stopped else None
    else:
        edge_completed = min(completed)
        next_stopped = [value for value in stopped if value < edge_completed]
        anomaly_stopped = [value for value in stopped if value >= edge_completed]
        stopped_value = max(next_stopped) if next_stopped else None
        anomaly_value = min(anomaly_stopped) if anomaly_stopped else None

    return (
        format_float(edge_completed),
        format_float(stopped_value) if stopped_value is not None else "",
        format_float(anomaly_value) if anomaly_value is not None else "",
    )


def summarize_voltage_ranges(campaign: Dict[str, Any]) -> List[Dict[str, str]]:
    rows = read_state(state_path(campaign))
    lookup = voltage_lookup(campaign)
    grouped: Dict[Tuple[str, ...], List[Dict[str, str]]] = {}
    for row in rows:
        if row.get("voltage_set") in lookup:
            grouped.setdefault(group_key(row), []).append(row)

    report_rows = []
    for key, group_rows in sorted(grouped.items(), key=lambda item: group_sort_key(item[0])):
        rails = sorted({rail for row in group_rows for rail in lookup[row["voltage_set"]]})
        for rail in rails:
            direction = rail_direction(campaign, rail)
            completed = [
                lookup[row["voltage_set"]][rail]
                for row in group_rows
                if row["status"] in PASS_STATUSES and rail in lookup[row["voltage_set"]]
            ]
            stopped = [
                lookup[row["voltage_set"]][rail]
                for row in group_rows
                if row["status"] in STOP_STATUSES and rail in lookup[row["voltage_set"]]
            ]
            all_values = [lookup[row["voltage_set"]][rail] for row in group_rows if rail in lookup[row["voltage_set"]]]
            edge_completed, next_stopped, anomaly_stopped = boundary_values(completed, stopped, direction)
            kernel, input_profile, frequency_mhz, kernel_id, compute_repeat, seed = key
            report_rows.append(
                {
                    "kernel": kernel,
                    "input_profile": input_profile,
                    "frequency_mhz": frequency_mhz,
                    "kernel_id": kernel_id,
                    "compute_repeat": compute_repeat,
                    "seed": seed,
                    "rail": rail,
                    "edge_completed_v": edge_completed,
                    "next_stopped_v": next_stopped,
                    "anomaly_stopped_v": anomaly_stopped,
                    "swept_min_v": format_float(min(all_values)) if all_values else "",
                    "swept_max_v": format_float(max(all_values)) if all_values else "",
                    "status_counts": status_counts(group_rows),
                }
            )
    return report_rows


def write_voltage_report(campaign: Dict[str, Any]) -> Path:
    path = state_path(campaign).with_suffix(".voltage_ranges.csv")
    rows = summarize_voltage_ranges(campaign)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "frequency_mhz",
        "kernel",
        "input_profile",
        "kernel_id",
        "compute_repeat",
        "seed",
        "rail",
        "edge_completed_v",
        "next_stopped_v",
        "anomaly_stopped_v",
        "swept_min_v",
        "swept_max_v",
        "status_counts",
    ]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def table_value(row: Dict[str, str], key: str) -> str:
    return row[key] or "-"


def print_table(rows: List[Dict[str, str]]) -> None:
    columns = [
        ("frequency", "frequency_mhz", ">"),
        ("kernel", "kernel", "<"),
        ("input", "input_profile", "<"),
        ("kernel_id", "kernel_id", ">"),
        ("repeat", "compute_repeat", ">"),
        ("seed", "seed", ">"),
        ("rail", "rail", "<"),
        ("edge_completed", "edge_completed_v", ">"),
        ("next_stopped", "next_stopped_v", ">"),
        ("anomaly_stopped", "anomaly_stopped_v", ">"),
        ("statuses", "status_counts", "<"),
    ]
    widths = {
        key: max(len(header), *(len(table_value(row, key)) for row in rows))
        for header, key, _align in columns
    }

    def fmt(value: str, key: str, align: str) -> str:
        return f"{value:{align}{widths[key]}}"

    header = "  ".join(fmt(header, key, "<") for header, key, _align in columns)
    rule = "  ".join("-" * widths[key] for _header, key, _align in columns)
    print(header)
    print(rule)
    for row in rows:
        print("  ".join(fmt(table_value(row, key), key, align) for _header, key, align in columns))


def print_voltage_report(campaign: Dict[str, Any]) -> None:
    path = write_voltage_report(campaign)
    rows = summarize_voltage_ranges(campaign)
    print(f"Voltage report: {path}")
    if not rows:
        print("  no completed state rows found")
        return
    print_table(rows)
