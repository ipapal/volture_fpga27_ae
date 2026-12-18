#!/usr/bin/env python3
"""Extract representative per-ubenchmark features from parsed AIE assembly CSV."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_INPUT = Path(__file__).resolve().parent / "aie_lst_reports" / "instructions_with_nop.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "aie_ubench_features"

RESOURCE_CAPACITY_PER_BUNDLE = {
    "vector_compute": 1,
    "vector_load": 2,
    "vector_store": 1,
    "scalar_control": 1,
    "move_address": 2,
}


IMPORTANT_MNEMONICS = [
    "VMAC.48",
    "VMUL.48",
    "VFPMAC",
    "VFPMUL",
    "VCMP",
    "VSEL",
    "VMOV",
    "VMOVS.48.SRSS",
    "VLDA",
    "VLDB",
    "VST",
    "VLDA.SPIL",
    "VST.SPIL",
    "VST.48",
    "VLDA.SPIL.48",
    "VST.SPIL.48",
]


def bool_field(value: str) -> bool:
    return value.lower() in {"1", "true", "yes"}


def percent(part: int, whole: int) -> float:
    return round(100.0 * part / whole, 3) if whole else 0.0


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def instruction_category(mnemonic: str, ubench: str = "") -> str:
    if mnemonic == "NOP":
        return "nop"
    if mnemonic.startswith(("VLDA", "VLDB")):
        return "vector_load"
    if mnemonic.startswith("VST"):
        return "vector_store"
    if mnemonic.startswith(("VMAC", "VFPMAC")):
        return "vector_mac"
    if mnemonic.startswith(("VMUL", "VFPMUL")):
        return "vector_mul"
    if mnemonic.startswith(("VADD", "VSUB")):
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
    if mnemonic.startswith(("LDA", "LDB")):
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
    if mnemonic.startswith(("VLDA", "VLDB")):
        return "vector_load"
    if mnemonic.startswith("VST"):
        return "vector_store"
    if mnemonic.startswith(("VMAC", "VFPMAC", "VMUL", "VFPMUL", "VADD", "VSUB", "VCMP", "VSEL")):
        return "vector_compute"
    if mnemonic.startswith("VMOV") or mnemonic.startswith("MOV") or mnemonic in {"PADDA", "PADDS"}:
        return "move_address"
    return "scalar_control"


def group_bundles(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], list[dict[str, str]]]:
    bundles: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        bundles[(row["core"], row["line"], row["address"])].append(row)
    return bundles


def resource_counts(rows: list[dict[str, str]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in rows:
        cls = resource_class(row["mnemonic"])
        if cls:
            counts[cls] += 1
    return counts


def bundle_features(rows: list[dict[str, str]], prefix: str = "") -> dict[str, object]:
    bundles = group_bundles(rows)
    bundle_count = len(bundles)
    total_slots = len(rows)
    active_slots = sum(1 for row in rows if row["mnemonic"] != "NOP")
    nop_slots = total_slots - active_slots
    active_per_bundle = [
        sum(1 for row in bundle_rows if row["mnemonic"] != "NOP")
        for bundle_rows in bundles.values()
    ]
    multi_op_bundles = sum(1 for count in active_per_bundle if count > 1)
    packed_active_slots = sum(count for count in active_per_bundle if count > 1)
    max_active = max(active_per_bundle, default=0)
    resources = resource_counts(rows)

    features: dict[str, object] = {
        f"{prefix}vliw_bundles": bundle_count,
        f"{prefix}total_slots_including_nop": total_slots,
        f"{prefix}active_slots": active_slots,
        f"{prefix}nop_slots": nop_slots,
        f"{prefix}nop_pct": percent(nop_slots, total_slots),
        f"{prefix}global_slot_utilization_pct": percent(active_slots, total_slots),
        f"{prefix}avg_active_slots_per_bundle": round(active_slots / bundle_count, 3) if bundle_count else 0.0,
        f"{prefix}max_active_slots_per_bundle": max_active,
        f"{prefix}multi_op_vliw_bundles": multi_op_bundles,
        f"{prefix}multi_op_vliw_bundle_pct": percent(multi_op_bundles, bundle_count),
        f"{prefix}active_slots_in_multi_op_bundles": packed_active_slots,
        f"{prefix}active_slot_vliw_packed_pct": percent(packed_active_slots, active_slots),
    }

    for cls, capacity in RESOURCE_CAPACITY_PER_BUNDLE.items():
        used = resources[cls]
        total_capacity = bundle_count * capacity
        features[f"{prefix}{cls}_slots"] = used
        features[f"{prefix}{cls}_utilization_pct"] = percent(used, total_capacity)

    return features


def dominant_signature(mnemonic_counts: Counter[str]) -> str:
    if not mnemonic_counts:
        return "empty"
    top = [name for name, _ in mnemonic_counts.most_common(4)]
    if any(name.startswith(("VMAC", "VFPMAC")) for name in top):
        return "mac_compute"
    if any(name.startswith(("VMUL", "VFPMUL")) for name in top):
        return "mul_compute"
    if any(name.startswith(("VLDA", "VLDB", "VST")) for name in top):
        return "memory"
    if any(name.startswith("VCMP") for name in top):
        return "vector_compare"
    return "mixed_control_move"


def requested_signature(ubench: str) -> str:
    if "mac" in ubench or "msc" in ubench or "acc_narrow" in ubench:
        return "mac_compute"
    if "mul" in ubench:
        return "mul_compute"
    if any(name in ubench for name in ("add", "sub", "load_feedback")):
        return "add_sub_alu"
    if "abs" in ubench:
        return "abs_alu"
    if any(name in ubench for name in ("max", "min", "maxdiff")):
        return "minmax_alu"
    if "compare_select" in ubench:
        return "compare_select"
    return "mixed"


def extract_features(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    by_ubench: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_ubench[row["ubench"]].append(row)

    feature_rows: list[dict[str, object]] = []
    for ubench in sorted(by_ubench):
        ubench_rows = by_ubench[ubench]
        loop_rows = [row for row in ubench_rows if bool_field(row.get("in_loop", ""))]
        cores = sorted({row["core"] for row in ubench_rows})

        mnemonic_counts = Counter(row["mnemonic"] for row in ubench_rows if row["mnemonic"] != "NOP")
        loop_mnemonic_counts = Counter(row["mnemonic"] for row in loop_rows if row["mnemonic"] != "NOP")
        category_counts = Counter(instruction_category(row["mnemonic"], ubench) for row in ubench_rows)
        loop_category_counts = Counter(instruction_category(row["mnemonic"], ubench) for row in loop_rows)
        active_slots = sum(count for cat, count in category_counts.items() if cat != "nop")

        features: dict[str, object] = {
            "ubenchmark": ubench,
            "cores": len(cores),
            "requested_signature": requested_signature(ubench),
            "dominant_signature": dominant_signature(mnemonic_counts),
            "top_mnemonics": " ".join(f"{name}:{count}" for name, count in mnemonic_counts.most_common(12)),
            "loop_top_mnemonics": " ".join(f"{name}:{count}" for name, count in loop_mnemonic_counts.most_common(12)),
        }
        features.update(bundle_features(ubench_rows))
        features.update(bundle_features(loop_rows, prefix="loop_"))

        for category in sorted(set(category_counts) | {"nop"}):
            count = category_counts[category]
            features[f"mix_{category}_slots"] = count
            features[f"mix_{category}_pct_all"] = percent(count, len(ubench_rows))
            features[f"mix_{category}_pct_active"] = percent(count, active_slots) if category != "nop" else 0.0

        requested_categories = [
            "vector_add_sub",
            "vector_abs",
            "vector_minmax",
            "vector_compare_select",
            "vector_mac",
            "vector_mul",
        ]
        requested_vector_compute_slots = sum(category_counts[category] for category in requested_categories)
        loop_requested_vector_compute_slots = sum(loop_category_counts[category] for category in requested_categories)
        features["requested_vector_compute_slots"] = requested_vector_compute_slots
        features["requested_vector_compute_pct_active"] = percent(requested_vector_compute_slots, active_slots)
        features["loop_requested_vector_compute_slots"] = loop_requested_vector_compute_slots
        features["loop_requested_vector_compute_pct_active"] = percent(
            loop_requested_vector_compute_slots,
            sum(count for cat, count in loop_category_counts.items() if cat != "nop"),
        )

        for mnemonic in IMPORTANT_MNEMONICS:
            safe = mnemonic.lower().replace(".", "_")
            features[f"mnemonic_{safe}_slots"] = mnemonic_counts[mnemonic]
            features[f"loop_mnemonic_{safe}_slots"] = loop_mnemonic_counts[mnemonic]

        compute_slots = features["vector_compute_slots"]
        load_store_slots = features["vector_load_slots"] + features["vector_store_slots"]
        features["vector_memory_to_compute_ratio"] = round(load_store_slots / compute_slots, 3) if compute_slots else 0.0

        loop_compute_slots = features["loop_vector_compute_slots"]
        loop_load_store_slots = features["loop_vector_load_slots"] + features["loop_vector_store_slots"]
        features["loop_vector_memory_to_compute_ratio"] = (
            round(loop_load_store_slots / loop_compute_slots, 3) if loop_compute_slots else 0.0
        )

        feature_rows.append(features)

    return feature_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "# AIE Ubenchmark Feature Summary",
        "",
        "| Ubenchmark | Signature | Loop vec compute % | Loop vec load % | Loop vec store % | Loop packed active % | Loop NOP % | Memory/compute | Top mnemonics |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| {ubenchmark} | {dominant_signature} | {loop_vector_compute_utilization_pct}% | "
            "{loop_vector_load_utilization_pct}% | {loop_vector_store_utilization_pct}% | "
            "{loop_active_slot_vliw_packed_pct}% | {loop_nop_pct}% | "
            "{loop_vector_memory_to_compute_ratio} | `{top_mnemonics}` |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract representative feature vectors for AIE ubenchmark assembly."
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
        print("Warning: input CSV has no NOP rows; NOP and utilization features will be incomplete.")

    features = extract_features(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "ubench_features.csv", features)
    write_markdown(args.out_dir / "ubench_features.md", features)
    (args.out_dir / "ubench_features.json").write_text(json.dumps(features, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(features)} ubenchmark feature rows to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
