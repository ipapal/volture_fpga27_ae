#!/usr/bin/env python3
"""Read the 22 INT16 single-tile profiles at each paper repeat count."""

import argparse
import csv
from collections import Counter
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
PROFILING = BENCHMARKS / "profiling"
REPEATS = (16, 128, 512)
CATEGORIES = ("alu", "mul_mac", "compare", "select", "convert", "load", "store",
              "addr_update", "move", "control", "other")
SLOTS = {
    "vload0": "VLD 1", "vload1": "VLD 2", "store": "VST", "scalar": "Scalar",
    "move0": "MOV 1", "move1": "MOV 2", "vcompute": "Vector",
}


# VCK_TARGETS from the original compare_int16_purity.py, keyed by paper label.
# Several AIE1 vector operations appear as paired compare and move commands.
TARGETS = {
    "agu_st": ("store",),
    "agu_ld_st": ("load", "store"),
    "agu_stride": ("addr_update", "load", "store"),
    "agu_addr_upd": ("addr_update",),
    "agu_traffic": ("addr_update", "load", "store"),
    "su_add": ("alu",),
    "su_sub": ("alu",),
    "su_mul": ("mul_mac",),
    "su_xor": ("alu",),
    "su_rot": ("alu",),
    "su_cmp_sel": ("compare", "select"),
    "su_shift": ("alu",),
    "vu_add32": ("compare", "move"),
    "vu_sub32": ("compare", "move"),
    "vu_mul16": ("mul_mac",),
    "vu_mac16_0": ("mul_mac",),
    "vu_msc16": ("mul_mac",),
    "vu_cmp_sel": ("compare", "select"),
    "vu_mac16_1": ("mul_mac",),
    "vu_red": ("compare", "move"),
    "vu_abs": ("compare", "move"),
    "vu_shuffle": ("move", "select"),
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def benchmarks():
    labels = {row["benchmark"]: row["plot_label"]
              for row in read_csv(PROFILING / "ubench_v6_long_plot_labels.csv")}
    rows = read_csv(BENCHMARKS / "aie/vck190/int16/manifest.csv")
    if len(rows) != 22 or len({row["experiment_id"] for row in rows}) != 22:
        raise ValueError("Expected 22 distinct INT16 experiment IDs")
    for row in rows:
        key = f"long_{row['category']}_{row['benchmark']}"
        yield row, labels[key]


def command_category(mnemonic: str) -> str:
    upper = mnemonic.upper()
    if upper == "NOP":
        return "nop"
    if upper.startswith(("VLDA", "VLDB", "LDA", "LD")):
        return "load"
    if upper.startswith(("VST", "ST")):
        return "store"
    if upper.startswith(("VMUL", "VMAC", "VMSC", "MUL", "MAC", "MSC")):
        return "mul_mac"
    if upper.startswith(("VSEL", "SEL", "ITE")):
        return "select"
    if upper.startswith(("VCMP", "CMP", "LT", "LE", "GT", "GE", "EQ", "NE")):
        return "compare"
    if upper.startswith(("SRS", "UPS")) or ".SRS" in upper or ".UPS" in upper:
        return "convert"
    if upper.startswith((
        "VADD",
        "ADD",
        "SUB",
        "VMAX",
        "VMIN",
        "ABS",
        "XOR",
        "OR",
        "AND",
        "LSHL",
        "LSHR",
        "ASHR",
    )):
        return "alu"
    if upper.startswith(("J", "B", "RET", "CALL")):
        return "control"
    if upper.startswith(("PADDA", "PADDB", "PADDS")):
        return "addr_update"
    if upper.startswith(("MOV", "VMOV")):
        return "move"
    return "other"


def slot_counts(path):
    # Reproduce the paper's inference of slot use from each executed bundle.
    occupied = Counter()
    for row in read_csv(path / "dynamic_instruction_profile.csv"):
        executions = int(row["execute_count"])
        if not executions:
            continue
        occupied["bundles"] += executions
        loads = moves = stores = vector = scalar = 0
        for category, mnemonic in zip(row["categories"].split(";"),
                                      row["mnemonics"].split(";"), strict=True):
            if category == "nop":
                continue
            if category == "load":
                loads += 1
            elif category == "store":
                stores += 1
            elif category == "move":
                moves += 1
            elif mnemonic.upper().startswith("V"):
                vector += 1
            else:
                scalar += 1
        flags = dict(scalar=bool(scalar), vload0=loads >= 1, vload1=loads >= 2,
                     vcompute=bool(vector), store=bool(stores),
                     move0=moves >= 1, move1=moves >= 2)
        for key in SLOTS:
            occupied["slot_" + key] += executions * flags[key]
    return occupied


def collect(path, row, label, repeat, figure):
    summary = read_csv(path / "dynamic_instruction_summary.csv")
    if len(summary) != 1 or summary[0]["function"].split("<")[0] != row["kernel_filter"]:
        raise ValueError(f"Expected one profile for {row['kernel_filter']} in {path}")
    total = int(summary[0]["dynamic_commands"])
    active = int(summary[0]["dynamic_non_nop_commands"])
    if not 0 < active <= total:
        raise ValueError(f"Invalid command counts in {path}")
    result = dict(experiment_id=row["experiment_id"], label=label, repeat=repeat,
                  dynamic_commands=total, dynamic_non_nop_commands=active)
    if figure == "table1":
        # Use the analyzer's VCK190 command categories for every repeat.
        counts = Counter()
        for bundle in read_csv(path / "dynamic_instruction_profile.csv"):
            for category in bundle["categories"].split(";"):
                counts[category] += int(bundle["execute_count"])
        if sum(counts.values()) != total or total - counts["nop"] != active:
            raise ValueError(f"Command categories disagree with the summary in {path}")
        result.update({"cat_" + key: counts[key] for key in CATEGORIES})
        return result
    if repeat == 512 and figure != "figure6":
        mix = Counter()
        for item in read_csv(path / "dynamic_mnemonic_counts.csv"):
            mix[command_category(item["mnemonic"])] += int(item["dynamic_count"])
        if sum(mix.values()) != total or total - mix["nop"] != active:
            raise ValueError(f"Mnemonic counts disagree with the summary in {path}")
        result.update({"op_" + k: mix[k] for k in CATEGORIES})
    if repeat == 512 and figure != "figure5":
        slots = slot_counts(path)
        if not slots["bundles"] or slots["bundles"] != int(summary[0]["executed_bundles"]):
            raise ValueError(f"Bundle counts disagree with the summary in {path}")
        result.update(slots)
    return result


def purity_rows(records):
    profiles = {(r["experiment_id"], r["repeat"]): r for r in records}
    if len(profiles) != len(records) or len(records) != len(TARGETS) * len(REPEATS):
        raise ValueError("Expected one profile per benchmark and repeat")
    for row, label in benchmarks():
        targets = TARGETS[label]
        result = dict(module=label.split("_")[0].upper(), benchmark=label,
                      target_categories=" + ".join(targets))
        for repeat in REPEATS:
            profile = profiles[row["experiment_id"], repeat]
            active = profile["dynamic_non_nop_commands"]
            if profile["label"] != label or sum(profile["cat_" + k] for k in CATEGORIES) != active:
                raise ValueError(f"Inconsistent counts for {label} at CR{repeat}")
            target = sum(profile["cat_" + key] for key in targets)
            result[f"cr{repeat}_pct"] = f"{100 * target / active:.2f}"
        yield result


def write_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for record in records for key in record))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", "--target", choices=("figure5", "figure6", "table1"))
    parser.add_argument("--reports", type=Path, default=PROFILING / "reports/int16")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table-out", type=Path, help="Write Table 1 purity percentages to this CSV")
    args = parser.parse_args()
    if args.table_out and args.figure != "table1":
        parser.error("--table-out requires --target table1")
    records = []
    for row, label in benchmarks():
        name = f"{int(row['experiment_id']):02d}_" + row["benchmark"].replace("_long", "")
        for repeat in ((512,) if args.figure == "figure5" else REPEATS):
            path = args.reports / f"cr{repeat}" / name
            try:
                records.append(collect(path, row, label, repeat, args.figure))
            except FileNotFoundError as error:
                raise SystemExit(f"Missing {error.filename}. Run INT16 profiling for CR{repeat}.") from error
    write_csv(args.out, records)
    print(f"Collected {len(records)} profiles in {args.out}")
    if args.table_out:
        write_csv(args.table_out, list(purity_rows(records)))
        print(f"Wrote {args.table_out}")


if __name__ == "__main__":
    main()
