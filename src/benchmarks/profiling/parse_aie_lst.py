#!/usr/bin/env python3
"""Extract per-ubenchmark instructions from Vitis AIE .lst files."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path


LABEL_RE = re.compile(r"^\.label\s+(\S+)")
INSTRUCTION_LINE_RE = re.compile(r"^\s*(\d+)\s+(?:(?:0x[0-9a-fA-F]{2})\s+)+(.*)$")
UBENCH_RE = re.compile(r"((?:ubench|ub_v[56])_[a-z0-9_]+)")
DEFAULT_REPORT_DIR = Path(__file__).resolve().parent / "aie_lst_reports"
EXCLUDED_UBENCHMARKS = {"ubench_vector_ops"}


@dataclass(frozen=True)
class Instruction:
    core: str
    source: str
    ubench: str
    line: int
    address: int
    mnemonic: str
    text: str
    in_loop: bool


def find_lst_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_file() and path.suffix == ".lst":
            files.append(path)
        elif path.is_dir():
            files.extend(p for p in path.rglob("*.lst") if not p.name.endswith(".o.lst"))
    return sorted(dict.fromkeys(files))


def core_name(path: Path) -> str:
    for part in reversed(path.parts):
        if re.fullmatch(r"\d+_\d+", part):
            return part
    return path.stem


def ubench_name(symbol: str) -> str | None:
    match = UBENCH_RE.search(symbol)
    if not match:
        return None
    name = match.group(1)
    return None if name in EXCLUDED_UBENCHMARKS else name


def is_function_start(symbol: str) -> bool:
    return symbol.startswith("_Z") and "__end" not in symbol


def is_function_end(symbol: str) -> bool:
    return symbol.startswith("_Z") and symbol.endswith("__end")


def parse_instruction_slots(asm_text: str) -> list[tuple[str, str]]:
    slots: list[tuple[str, str]] = []
    for slot in asm_text.split(";"):
        text = slot.strip()
        if not text:
            continue
        mnemonic = text.split(None, 1)[0].rstrip(",")
        slots.append((mnemonic, text))
    return slots


def parse_lst(path: Path, include_nop: bool) -> list[Instruction]:
    instructions: list[Instruction] = []
    current_ubench: str | None = None
    loop_depth = 0
    core = core_name(path)

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.rstrip("\n")
            label_match = LABEL_RE.match(line)
            if label_match:
                symbol = label_match.group(1)
                name = ubench_name(symbol)

                if name and is_function_end(symbol) and current_ubench == name:
                    current_ubench = None
                    loop_depth = 0
                    continue

                if name and is_function_start(symbol):
                    current_ubench = name
                    loop_depth = 0
                    continue

                if current_ubench:
                    if symbol.startswith(f"ZLS_F_") and current_ubench in symbol:
                        loop_depth += 1
                    elif symbol.startswith(f"ZLE_F_") and current_ubench in symbol:
                        loop_depth = max(0, loop_depth - 1)
                continue

            if current_ubench is None:
                continue

            inst_match = INSTRUCTION_LINE_RE.match(line)
            if not inst_match:
                continue

            address = int(inst_match.group(1))
            asm_text = inst_match.group(2)
            for mnemonic, text in parse_instruction_slots(asm_text):
                if not include_nop and mnemonic == "NOP":
                    continue
                instructions.append(
                    Instruction(
                        core=core,
                        source=str(path),
                        ubench=current_ubench,
                        line=line_no,
                        address=address,
                        mnemonic=mnemonic,
                        text=text,
                        in_loop=loop_depth > 0,
                    )
                )

    return instructions


def summarize(instructions: list[Instruction]) -> dict[str, object]:
    by_ubench: dict[str, Counter[str]] = defaultdict(Counter)
    loop_by_ubench: dict[str, Counter[str]] = defaultdict(Counter)
    sources_by_ubench: dict[str, set[str]] = defaultdict(set)

    for inst in instructions:
        key = f"{inst.core}:{inst.ubench}"
        by_ubench[key][inst.mnemonic] += 1
        if inst.in_loop:
            loop_by_ubench[key][inst.mnemonic] += 1
        sources_by_ubench[key].add(inst.source)

    summary = {}
    for key, counts in sorted(by_ubench.items()):
        summary[key] = {
            "total_instructions": sum(counts.values()),
            "unique_mnemonics": len(counts),
            "sources": sorted(sources_by_ubench[key]),
            "mnemonics": dict(counts.most_common()),
            "loop_mnemonics": dict(loop_by_ubench[key].most_common()),
        }
    return summary


def summarize_by_ubench(instructions: list[Instruction]) -> dict[str, object]:
    by_ubench: dict[str, Counter[str]] = defaultdict(Counter)
    loop_by_ubench: dict[str, Counter[str]] = defaultdict(Counter)
    cores_by_ubench: dict[str, set[str]] = defaultdict(set)
    sources_by_ubench: dict[str, set[str]] = defaultdict(set)

    for inst in instructions:
        by_ubench[inst.ubench][inst.mnemonic] += 1
        if inst.in_loop:
            loop_by_ubench[inst.ubench][inst.mnemonic] += 1
        cores_by_ubench[inst.ubench].add(inst.core)
        sources_by_ubench[inst.ubench].add(inst.source)

    summary = {}
    for ubench, counts in sorted(by_ubench.items()):
        summary[ubench] = {
            "total_instructions": sum(counts.values()),
            "unique_mnemonics": len(counts),
            "cores": sorted(cores_by_ubench[ubench]),
            "sources": sorted(sources_by_ubench[ubench]),
            "mnemonics": dict(counts.most_common()),
            "loop_mnemonics": dict(loop_by_ubench[ubench].most_common()),
        }
    return summary


def write_csv(instructions: list[Instruction], output: Path | None) -> None:
    fieldnames = list(asdict(instructions[0]).keys()) if instructions else [
        "core",
        "source",
        "ubench",
        "line",
        "address",
        "mnemonic",
        "text",
        "in_loop",
    ]
    out = output.open("w", newline="", encoding="utf-8") if output else sys.stdout
    try:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        for inst in instructions:
            writer.writerow(asdict(inst))
    finally:
        if output:
            out.close()


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def format_counter(counter: dict[str, int], limit: int | None = None) -> str:
    items = list(counter.items())
    if limit is not None:
        items = items[:limit]
    if not items:
        return "none"
    return ", ".join(f"{name}={count}" for name, count in items)


def group_instructions(instructions: list[Instruction]) -> dict[str, dict[str, list[Instruction]]]:
    grouped: dict[str, dict[str, list[Instruction]]] = defaultdict(lambda: defaultdict(list))
    for inst in instructions:
        grouped[inst.ubench][inst.core].append(inst)
    return grouped


def write_ubenchmark_reports(instructions: list[Instruction], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_ubench = group_instructions(instructions)
    aggregate_summary = summarize_by_ubench(instructions)
    core_summary = summarize(instructions)

    manifest = {
        "ubenchmarks": sorted(by_ubench),
        "aggregate_summary": aggregate_summary,
        "core_summary": core_summary,
        "files": {},
    }

    for ubench in sorted(by_ubench):
        report_path = out_dir / f"{safe_filename(ubench)}.md"
        item = aggregate_summary.get(ubench, {})
        mnemonics = item.get("mnemonics", {}) if isinstance(item, dict) else {}
        loop_mnemonics = item.get("loop_mnemonics", {}) if isinstance(item, dict) else {}

        lines = [
            f"# {ubench}",
            "",
            "## Summary",
            "",
            f"- Total instruction slots: {item.get('total_instructions', 0) if isinstance(item, dict) else 0}",
            f"- Unique mnemonics: {item.get('unique_mnemonics', 0) if isinstance(item, dict) else 0}",
            f"- Cores: {', '.join(item.get('cores', [])) if isinstance(item, dict) else ''}",
            f"- Top mnemonics: {format_counter(mnemonics, 16) if isinstance(mnemonics, dict) else 'none'}",
            f"- Loop mnemonics: {format_counter(loop_mnemonics, 16) if isinstance(loop_mnemonics, dict) else 'none'}",
            "",
            "## Instructions",
            "",
        ]

        for core in sorted(by_ubench[ubench]):
            lines.extend(
                [
                    f"### Core {core}",
                    "",
                    "| Address | Line | Loop | Mnemonic | Command |",
                    "| ---: | ---: | :---: | --- | --- |",
                ]
            )
            for inst in by_ubench[ubench][core]:
                loop = "yes" if inst.in_loop else ""
                command = inst.text.replace("|", "\\|")
                lines.append(f"| {inst.address} | {inst.line} | {loop} | `{inst.mnemonic}` | `{command}` |")
            lines.append("")

        report_path.write_text("\n".join(lines), encoding="utf-8")
        manifest["files"][ubench] = str(report_path)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def print_text_summary(summary: dict[str, object]) -> None:
    for key, value in summary.items():
        item = value if isinstance(value, dict) else {}
        print(f"\n{key}")
        print(f"  total instructions: {item.get('total_instructions', 0)}")
        print(f"  unique mnemonics:   {item.get('unique_mnemonics', 0)}")
        mnemonics = item.get("mnemonics", {})
        if isinstance(mnemonics, dict):
            top = ", ".join(f"{name}={count}" for name, count in list(mnemonics.items())[:12])
            print(f"  top mnemonics:      {top}")
        loop_mnemonics = item.get("loop_mnemonics", {})
        if isinstance(loop_mnemonics, dict) and loop_mnemonics:
            loop_top = ", ".join(f"{name}={count}" for name, count in list(loop_mnemonics.items())[:12])
            print(f"  loop mnemonics:     {loop_top}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract instruction mnemonics from AIE .lst files, grouped by ubenchmark function."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="One or more .lst files or directories containing .lst files.",
    )
    parser.add_argument("--include-nop", action="store_true", help="Keep NOP slots in the output.")
    parser.add_argument("--csv", type=Path, help="Write one row per instruction slot as CSV.")
    parser.add_argument("--json", type=Path, help="Write summary JSON.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        nargs="?",
        const=DEFAULT_REPORT_DIR,
        help=(
            "Write one Markdown file per discovered ubenchmark plus a manifest.json. "
            f"Defaults to {DEFAULT_REPORT_DIR} when no directory is provided."
        ),
    )
    parser.add_argument(
        "--filter",
        type=str,
        help="Only include ubenchmark names matching this regular expression.",
    )
    args = parser.parse_args()

    lst_files = find_lst_files(args.paths)
    if not lst_files:
        print("No .lst files found.", file=sys.stderr)
        return 1

    name_filter = re.compile(args.filter) if args.filter else None
    instructions: list[Instruction] = []
    for path in lst_files:
        parsed = parse_lst(path, include_nop=args.include_nop)
        if name_filter:
            parsed = [inst for inst in parsed if name_filter.search(inst.ubench)]
        instructions.extend(parsed)

    if not instructions:
        print("No matching benchmark instructions found.", file=sys.stderr)
        return 1
    summary = summarize(instructions)
    if args.csv:
        write_csv(instructions, args.csv)
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.out_dir:
        write_ubenchmark_reports(instructions, args.out_dir)

    if not args.csv and not args.json and not args.out_dir:
        print_text_summary(summary)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
