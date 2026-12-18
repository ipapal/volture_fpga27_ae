#!/usr/bin/env python3
"""Extract dynamically executed operand forms for the v6_long CR512 figure."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


PROFILE = Path(__file__).resolve().parent
ROOT = PROFILE.parent
KERNELS = ROOT / "aie/vck190/int16"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def architectural_group(opcode):
    if ".SRS" in opcode:
        return "Fixed-point shift-round-saturate"
    if ".UPS" in opcode:
        return "Fixed-point upshift"
    if opcode.startswith(("VMUL.", "VMAC.")):
        return "Fixed-point multiply/accumulate datapath"

    groups = {
        "PADDA": "AGUA pointer update", "PADDB": "AGUB pointer update",
        "PADDS": "AGUS pointer update",
        "VLDA": "Load A / AGUA", "LDA": "Load A / AGUA",
        "VLDB": "Load B / AGUB", "LDB": "Load B / AGUB",
        "VST": "Store / AGUS", "ST": "Store / AGUS",
        "VCMP": "Fixed-point vector arithmetic/compare form",
        "VSEL": "Fixed-point vector lane select/permute",
        "VMOV": "Vector register move",
        "MUL": "Scalar integer multiply",
        "ADD": "Scalar add", "SUB": "Scalar subtract",
        "AND": "Scalar logic", "OR": "Scalar logic", "XOR": "Scalar logic",
        "LSHL": "Scalar logical shift",
        "LT": "Scalar signed compare", "LTU": "Scalar unsigned compare",
        "ITE_NEZ": "Scalar conditional select",
        "MOV": "Register move or setup", "MOVT": "Register move or setup",
        "BDEC": "Loop/branch control", "BNEZ": "Branch control",
        "J": "Branch control", "RET": "Branch control",
    }
    return groups[opcode.split(".", 1)[0]]


def extract_forms(report):
    by_form = Counter()
    by_opcode = Counter()
    locations = defaultdict(set)
    examples = {}
    for row in read_csv(report):
        count = int(row["execute_count"])
        if count <= 0:
            continue
        location = (row["core"], int(row["pc"]))
        for part in row["assembly"].split(";"):
            form = part.strip()
            if not form:
                continue
            opcode = form.split()[0]
            by_form[form] += count
            by_opcode[opcode] += count
            locations[form].add(location)
            if form not in examples or count > int(examples[form]["execute_count"]):
                examples[form] = row

    # Check every opcode count against the analyzer's saved mnemonic totals.
    expected = Counter()
    for row in read_csv(report.with_name("dynamic_mnemonic_counts.csv")):
        expected[row["mnemonic"]] += int(row["dynamic_count"])
    if by_opcode != expected:
        raise ValueError(f"Mnemonic counts disagree for {report}")

    for form, count in sorted(by_form.items(), key=lambda item: (-item[1], item[0])):
        opcode = form.split()[0]
        if opcode == "NOP":
            continue
        row = examples[form]
        yield {
            "opcode": opcode,
            "architectural_group": architectural_group(opcode),
            "assembly_form": form,
            "dynamic_count": count,
            "opcode_dynamic_count": by_opcode[opcode],
            "distinct_core_pc_pairs": len(locations[form]),
            "example_core": row["core"],
            "example_pc_hex": hex(int(row["pc"])),
            "example_vliw_bundle": row["assembly"],
            "example_bundle_encoding": row["instruction_words"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=PROFILE / "reports/int16/cr512")
    args = parser.parse_args()
    reports = args.reports.resolve()
    labels = {row["benchmark"]: row["plot_label"]
              for row in read_csv(PROFILE / "ubench_v6_long_plot_labels.csv")}
    rows = sorted(read_csv(KERNELS / "manifest.csv"),
                  key=lambda row: int(row["experiment_id"]))
    output_rows = []
    figure_labels = []
    for row in rows:
        benchmark = row["benchmark"]
        label = labels.get(f"long_{row['category']}_{benchmark}")
        if label is None:
            continue
        exp_id = int(row["experiment_id"])
        report = reports / f"{exp_id:02d}_{benchmark.replace('_long', '')}" / "dynamic_instruction_profile.csv"
        source = KERNELS / row["source_file"]
        if not source.is_file():
            raise FileNotFoundError(source)
        for form in extract_forms(report):
            output_rows.append({"experiment_id": f"{exp_id:02d}", "plot_label": label,
                                "benchmark": benchmark, **form,
                                "source": source.relative_to(ROOT), "profile": report.relative_to(reports)})
        figure_labels.append(label)

    with (reports / "instruction_forms.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Verified opcode counts for {len(figure_labels)} benchmarks, {len(output_rows)} non-NOP forms")
    print(" ".join(figure_labels))


if __name__ == "__main__":
    main()
