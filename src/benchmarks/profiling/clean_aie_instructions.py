#!/usr/bin/env python3
"""Create compact per-ubenchmark instruction lists from parsed AIE CSV data."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path


DEFAULT_INPUT = Path(__file__).resolve().parent / "aie_lst_reports" / "instructions.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "aie_instruction_lists"


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def normalize_command(command: str, normalize_immediates: bool) -> str:
    if not normalize_immediates:
        return command
    command = re.sub(r"#-?\d+", "#N", command)
    command = re.sub(r"\[-?\d+\]", "[N]", command)
    return command


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def group_rows(rows: list[dict[str, str]], normalize_immediates: bool) -> dict[str, dict[str, list[str]]]:
    grouped: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        ubench = row["ubench"]
        core = row["core"]
        command = normalize_command(row["text"], normalize_immediates)
        grouped[ubench][core].append(command)
    return grouped


def select_reference_core(core_map: dict[str, list[str]]) -> str:
    return sorted(core_map)[0]


def validate_matching_sequences(core_map: dict[str, list[str]], reference_core: str) -> list[str]:
    reference = core_map[reference_core]
    mismatches: list[str] = []
    for core in sorted(core_map):
        if core_map[core] != reference:
            mismatches.append(core)
    return mismatches


def write_instruction_list(
    output_path: Path,
    ubench: str,
    reference_core: str,
    cores: list[str],
    instructions: list[str],
    mismatches: list[str],
) -> None:
    lines = [
        f"# {ubench}",
        f"# reference_core: {reference_core}",
        f"# cores: {', '.join(cores)}",
        f"# instruction_slots: {len(instructions)}",
    ]
    if mismatches:
        lines.append(f"# warning: non-matching cores: {', '.join(mismatches)}")
    lines.append("")
    lines.extend(f"{idx:04d}: {inst}" for idx, inst in enumerate(instructions))
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create cleaned per-ubenchmark instruction lists from a parsed instruction CSV."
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
        "--keep-immediates",
        action="store_true",
        help="Keep numeric immediates exactly as emitted instead of replacing them with #N/[N].",
    )
    parser.add_argument(
        "--extension",
        default=".asm.txt",
        help="Output file extension. Defaults to .asm.txt.",
    )
    args = parser.parse_args()

    rows = read_rows(args.csv_path)
    grouped = group_rows(rows, normalize_immediates=not args.keep_immediates)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest_lines = ["ubenchmark,output,reference_core,cores,instruction_slots,mismatching_cores"]
    for ubench in sorted(grouped):
        core_map = grouped[ubench]
        reference_core = select_reference_core(core_map)
        mismatches = validate_matching_sequences(core_map, reference_core)
        instructions = core_map[reference_core]
        output_path = args.out_dir / f"{safe_filename(ubench)}{args.extension}"
        write_instruction_list(
            output_path=output_path,
            ubench=ubench,
            reference_core=reference_core,
            cores=sorted(core_map),
            instructions=instructions,
            mismatches=mismatches,
        )
        manifest_lines.append(
            ",".join(
                [
                    ubench,
                    str(output_path),
                    reference_core,
                    "|".join(sorted(core_map)),
                    str(len(instructions)),
                    "|".join(mismatches),
                ]
            )
        )

    manifest_path = args.out_dir / "manifest.csv"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(grouped)} ubenchmark instruction lists to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
