#!/usr/bin/env python3
"""Create per-ubenchmark mnemonic-only instruction lists from parsed AIE CSV data."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path


DEFAULT_INPUT = Path(__file__).resolve().parent / "aie_lst_reports" / "instructions.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "aie_mnemonic_lists"


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group_mnemonics(rows: list[dict[str, str]]) -> dict[str, dict[str, list[str]]]:
    grouped: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["ubench"]][row["core"]].append(row["mnemonic"])
    return grouped


def group_vliw_bundles(rows: list[dict[str, str]]) -> dict[str, dict[str, list[str]]]:
    by_bundle: dict[str, dict[str, dict[tuple[int, int], list[str]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for row in rows:
        key = (int(row["line"]), int(row["address"]))
        by_bundle[row["ubench"]][row["core"]][key].append(row["mnemonic"])

    grouped: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for ubench, core_map in by_bundle.items():
        for core, bundles in core_map.items():
            grouped[ubench][core] = ["; ".join(bundles[key]) for key in sorted(bundles)]
    return grouped


def select_reference_core(core_map: dict[str, list[str]]) -> str:
    return sorted(core_map)[0]


def validate_matching_sequences(core_map: dict[str, list[str]], reference_core: str) -> list[str]:
    reference = core_map[reference_core]
    return [core for core in sorted(core_map) if core_map[core] != reference]


def write_list(
    output_path: Path,
    ubench: str,
    reference_core: str,
    cores: list[str],
    mnemonics: list[str],
    mismatches: list[str],
    bundle_mode: bool,
) -> None:
    lines = [
        f"# {ubench}",
        f"# reference_core: {reference_core}",
        f"# cores: {', '.join(cores)}",
        f"# entries: {len(mnemonics)}",
        f"# mode: {'vliw_bundles' if bundle_mode else 'instruction_slots'}",
    ]
    if mismatches:
        lines.append(f"# warning: non-matching cores: {', '.join(mismatches)}")
    lines.append("")
    lines.extend(mnemonics)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create mnemonic-only per-ubenchmark instruction lists from a parsed instruction CSV."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Parsed instruction CSV. Defaults to {DEFAULT_INPUT}.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Defaults to {DEFAULT_OUTPUT_DIR}.",
    )
    parser.add_argument(
        "--vliw-bundles",
        action="store_true",
        help="Keep mnemonics from the same VLIW bundle on one semicolon-separated line.",
    )
    parser.add_argument(
        "--extension",
        default=".mnemonics.txt",
        help="Output file extension. Defaults to .mnemonics.txt.",
    )
    args = parser.parse_args()

    rows = read_rows(args.csv_path)
    grouped = group_vliw_bundles(rows) if args.vliw_bundles else group_mnemonics(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest_lines = ["ubenchmark,output,reference_core,cores,entries,mismatching_cores"]
    for ubench in sorted(grouped):
        core_map = grouped[ubench]
        reference_core = select_reference_core(core_map)
        mismatches = validate_matching_sequences(core_map, reference_core)
        entries = core_map[reference_core]
        output_path = args.out_dir / f"{safe_filename(ubench)}{args.extension}"
        write_list(
            output_path=output_path,
            ubench=ubench,
            reference_core=reference_core,
            cores=sorted(core_map),
            mnemonics=entries,
            mismatches=mismatches,
            bundle_mode=args.vliw_bundles,
        )
        manifest_lines.append(
            ",".join(
                [
                    ubench,
                    str(output_path),
                    reference_core,
                    "|".join(sorted(core_map)),
                    str(len(entries)),
                    "|".join(mismatches),
                ]
            )
        )

    manifest_path = args.out_dir / "manifest.csv"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(grouped)} mnemonic lists to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
