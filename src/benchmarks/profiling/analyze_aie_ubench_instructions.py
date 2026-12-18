#!/usr/bin/env python3
"""Generate paper-oriented instruction mix and VLIW utilization summaries."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_INPUT = Path(__file__).resolve().parent / "aie_lst_reports" / "instructions_with_nop.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "aie_instruction_analysis"
RESOURCE_CAPACITY_PER_BUNDLE = {
    "vector_compute": 1,
    "vector_load": 2,
    "vector_store": 1,
    "scalar_control": 1,
    "move_address": 2,
}


def classify_mnemonic(mnemonic: str, ubench: str = "") -> str:
    if mnemonic == "NOP":
        return "nop"
    if mnemonic.startswith("VLDA") or mnemonic.startswith("VLDB"):
        return "vector_load"
    if mnemonic.startswith("VST"):
        return "vector_store"
    if mnemonic.startswith("VMAC") or mnemonic.startswith("VFPMAC"):
        return "vector_mac"
    if mnemonic.startswith("VMUL") or mnemonic.startswith("VFPMUL"):
        return "vector_mul"
    if mnemonic.startswith("VADD") or mnemonic.startswith("VSUB"):
        return "vector_add_sub"
    if mnemonic.startswith("VCMP"):
        if any(name in ubench for name in ("add", "sub", "load_feedback")):
            return "vector_add_sub"
        if "abs" in ubench:
            return "vector_abs"
        if any(name in ubench for name in ("max", "min", "maxdiff")):
            return "vector_minmax"
        if "compare_select" in ubench:
            return "vector_compare_select"
        return "vector_compare"
    if mnemonic.startswith("VSEL"):
        return "vector_compare_select"
    if mnemonic.startswith("VMOV"):
        return "vector_move"
    if mnemonic in {"J", "JAL", "RET", "BDEC"} or mnemonic.startswith("B"):
        return "branch_control"
    if mnemonic.startswith("LDA") or mnemonic.startswith("LDB"):
        return "scalar_load"
    if mnemonic.startswith("ST"):
        return "scalar_store"
    if mnemonic.startswith("MOV") or mnemonic in {"PADDA", "PADDS"}:
        return "scalar_move_addr"
    if mnemonic.startswith(("ADD", "SUB", "MUL", "MAC", "DIV", "ABS", "NEG", "AND", "OR", "XOR", "LT", "GT", "EQ", "NE")):
        return "scalar_alu"
    return "other"


def resource_class(mnemonic: str) -> str | None:
    if mnemonic == "NOP":
        return None
    if mnemonic.startswith("VLDA") or mnemonic.startswith("VLDB"):
        return "vector_load"
    if mnemonic.startswith("VST"):
        return "vector_store"
    if mnemonic.startswith(("VMAC", "VFPMAC", "VMUL", "VFPMUL", "VADD", "VSUB", "VCMP", "VSEL")):
        return "vector_compute"
    if mnemonic.startswith("VMOV") or mnemonic.startswith("MOV") or mnemonic in {"PADDA", "PADDS"}:
        return "move_address"
    if (
        mnemonic in {"J", "JAL", "RET", "BDEC"}
        or mnemonic.startswith("B")
        or mnemonic.startswith(("LDA", "LDB", "ST"))
        or mnemonic.startswith(("ADD", "SUB", "MUL", "MAC", "DIV", "ABS", "NEG", "AND", "OR", "XOR", "LT", "GT", "EQ", "NE"))
    ):
        return "scalar_control"
    return "scalar_control"


def percent(part: int, whole: int) -> float:
    return round((100.0 * part / whole), 3) if whole else 0.0


def bool_field(value: str) -> bool:
    return value.lower() in {"1", "true", "yes"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def bundle_stats(rows: list[dict[str, str]]) -> dict[str, object]:
    bundles: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        bundles[(row["core"], row["line"], row["address"])].append(row)

    active_counts = [
        sum(1 for row in bundle_rows if row["mnemonic"] != "NOP")
        for bundle_rows in bundles.values()
    ]
    bundle_count = len(active_counts)
    multi_op_bundle_count = sum(1 for count in active_counts if count > 1)
    packed_active_slots = sum(count for count in active_counts if count > 1)
    active_slots = sum(active_counts)

    resource_counts: Counter[str] = Counter()
    for row in rows:
        cls = resource_class(row["mnemonic"])
        if cls:
            resource_counts[cls] += 1

    stats: dict[str, object] = {
        "multi_op_vliw_bundles": multi_op_bundle_count,
        "multi_op_vliw_bundle_pct": percent(multi_op_bundle_count, bundle_count),
        "active_slots_in_multi_op_bundles": packed_active_slots,
        "active_slot_vliw_packed_pct": percent(packed_active_slots, active_slots),
    }
    for cls, capacity in RESOURCE_CAPACITY_PER_BUNDLE.items():
        used = resource_counts[cls]
        total_capacity = bundle_count * capacity
        stats[f"{cls}_slots"] = used
        stats[f"{cls}_capacity"] = total_capacity
        stats[f"{cls}_utilization_pct"] = percent(used, total_capacity)
    return stats


def analyze(rows: list[dict[str, str]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    by_ubench: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_ubench[row["ubench"]].append(row)

    summary_rows: list[dict[str, object]] = []
    mix_rows: list[dict[str, object]] = []

    for ubench in sorted(by_ubench):
        ubench_rows = by_ubench[ubench]
        loop_rows = [row for row in ubench_rows if bool_field(row.get("in_loop", ""))]
        cores = sorted({row["core"] for row in ubench_rows})
        total_slots = len(ubench_rows)
        active_slots = sum(1 for row in ubench_rows if row["mnemonic"] != "NOP")
        nop_slots = total_slots - active_slots
        loop_total_slots = len(loop_rows)
        loop_active_slots = sum(1 for row in loop_rows if row["mnemonic"] != "NOP")
        loop_nop_slots = loop_total_slots - loop_active_slots

        bundle_keys = {
            (row["core"], row["line"], row["address"])
            for row in ubench_rows
        }
        bundle_count = len(bundle_keys)
        loop_bundle_keys = {
            (row["core"], row["line"], row["address"])
            for row in loop_rows
        }
        loop_bundle_count = len(loop_bundle_keys)

        category_counts = Counter(classify_mnemonic(row["mnemonic"], ubench) for row in ubench_rows)
        mnemonic_counts = Counter(row["mnemonic"] for row in ubench_rows if row["mnemonic"] != "NOP")
        whole_bundle_stats = bundle_stats(ubench_rows)
        loop_bundle_stats = bundle_stats(loop_rows)

        summary_rows.append(
            {
                "ubenchmark": ubench,
                "cores": len(cores),
                "vliw_bundles": bundle_count,
                "total_slots_including_nop": total_slots,
                "active_slots": active_slots,
                "nop_slots": nop_slots,
                "vliw_utilization_pct": percent(active_slots, total_slots),
                "avg_active_slots_per_bundle": round(active_slots / bundle_count, 3) if bundle_count else 0.0,
                "avg_total_slots_per_bundle": round(total_slots / bundle_count, 3) if bundle_count else 0.0,
                **whole_bundle_stats,
                "loop_vliw_bundles": loop_bundle_count,
                "loop_total_slots_including_nop": loop_total_slots,
                "loop_active_slots": loop_active_slots,
                "loop_nop_slots": loop_nop_slots,
                "loop_vliw_utilization_pct": percent(loop_active_slots, loop_total_slots),
                "loop_avg_active_slots_per_bundle": round(loop_active_slots / loop_bundle_count, 3)
                if loop_bundle_count
                else 0.0,
                "loop_avg_total_slots_per_bundle": round(loop_total_slots / loop_bundle_count, 3)
                if loop_bundle_count
                else 0.0,
                **{f"loop_{key}": value for key, value in loop_bundle_stats.items()},
                "unique_mnemonics": len(mnemonic_counts),
                "top_mnemonics": " ".join(f"{name}:{count}" for name, count in mnemonic_counts.most_common(12)),
            }
        )

        for category, count in sorted(category_counts.items()):
            mix_rows.append(
                {
                    "ubenchmark": ubench,
                    "category": category,
                    "slots": count,
                    "pct_of_all_slots": percent(count, total_slots),
                    "pct_of_active_slots": percent(count, active_slots) if category != "nop" else 0.0,
                }
            )

    return summary_rows, mix_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, summary_rows: list[dict[str, object]], mix_rows: list[dict[str, object]]) -> None:
    mix_by_ubench: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in mix_rows:
        mix_by_ubench[str(row["ubenchmark"])].append(row)

    lines = [
        "# AIE Ubenchmark Instruction Analysis",
        "",
        "## Summary",
        "",
        "| Ubenchmark | VLIW bundles | Active slots | Total slots | Utilization | Avg active slots/bundle | Top mnemonics |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary_rows:
        lines.append(
            "| {ubenchmark} | {vliw_bundles} | {active_slots} | {total_slots_including_nop} | "
            "{vliw_utilization_pct}% | {avg_active_slots_per_bundle} | `{top_mnemonics}` |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Loop Body Summary",
            "",
            "| Ubenchmark | Loop VLIW bundles | Loop active slots | Loop total slots | Loop utilization | Loop avg active slots/bundle |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary_rows:
        lines.append(
            "| {ubenchmark} | {loop_vliw_bundles} | {loop_active_slots} | {loop_total_slots_including_nop} | "
            "{loop_vliw_utilization_pct}% | {loop_avg_active_slots_per_bundle} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## VLIW Packing",
            "",
            "| Ubenchmark | Multi-op bundles | Multi-op bundle % | Active slots in multi-op bundles | Active slot packed % | Loop multi-op bundles | Loop active slot packed % |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary_rows:
        lines.append(
            "| {ubenchmark} | {multi_op_vliw_bundles} | {multi_op_vliw_bundle_pct}% | "
            "{active_slots_in_multi_op_bundles} | {active_slot_vliw_packed_pct}% | "
            "{loop_multi_op_vliw_bundles} | {loop_active_slot_vliw_packed_pct}% |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Resource Slot Utilization",
            "",
            "Assumed per-bundle capacities: vector compute=1, vector load=2, vector store=1, scalar/control=1, move/address=2.",
            "",
            "| Ubenchmark | Vec compute | Vec load | Vec store | Scalar/control | Move/address | Loop vec compute | Loop vec load | Loop vec store | Loop scalar/control | Loop move/address |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary_rows:
        lines.append(
            "| {ubenchmark} | {vector_compute_utilization_pct}% | {vector_load_utilization_pct}% | "
            "{vector_store_utilization_pct}% | {scalar_control_utilization_pct}% | "
            "{move_address_utilization_pct}% | {loop_vector_compute_utilization_pct}% | "
            "{loop_vector_load_utilization_pct}% | {loop_vector_store_utilization_pct}% | "
            "{loop_scalar_control_utilization_pct}% | {loop_move_address_utilization_pct}% |".format(**row)
        )

    lines.extend(["", "## Operation Mix", ""])
    for row in summary_rows:
        ubench = str(row["ubenchmark"])
        lines.extend(
            [
                f"### {ubench}",
                "",
                "| Category | Slots | % all slots | % active slots |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for mix in sorted(mix_by_ubench[ubench], key=lambda item: (-int(item["slots"]), str(item["category"]))):
            lines.append(
                "| {category} | {slots} | {pct_of_all_slots}% | {pct_of_active_slots}% |".format(**mix)
            )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create instruction mix and VLIW utilization summaries from parsed AIE instruction CSV."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Parsed instruction CSV with NOPs included. Defaults to {DEFAULT_INPUT}.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Defaults to {DEFAULT_OUTPUT_DIR}.",
    )
    args = parser.parse_args()

    rows = read_rows(args.csv_path)
    if not any(row["mnemonic"] == "NOP" for row in rows):
        print(
            "Warning: input CSV has no NOP rows. VLIW utilization will be 100%; "
            "regenerate with parse_aie_lst.py --include-nop for meaningful utilization."
        )

    summary_rows, mix_rows = analyze(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "ubench_summary.csv", summary_rows)
    write_csv(args.out_dir / "ubench_operation_mix.csv", mix_rows)
    write_markdown(args.out_dir / "ubench_instruction_analysis.md", summary_rows, mix_rows)
    (args.out_dir / "ubench_instruction_analysis.json").write_text(
        json.dumps({"summary": summary_rows, "operation_mix": mix_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote instruction analysis to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
