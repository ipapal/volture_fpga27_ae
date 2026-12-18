#!/usr/bin/env python3
"""Run VCK190 single-tile simulations and extract per-kernel instruction profiles."""

import argparse
import csv
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def inputs_modified(dtype):
    aie = ROOT / "aie" / "vck190" / dtype
    inputs = [ROOT / "Makefile", Path(__file__), HERE / "analyze_single_kernel.py",
              aie / "manifest.csv", aie / "variants.mk", *aie.glob("*.cpp"),
              *aie.glob("*.h"), *(HERE / "inputs" / dtype).rglob("*.csv")]
    return max(path.stat().st_mtime_ns for path in inputs)


def current_reports(output, modified):
    required = (".complete", "dynamic_instruction_summary.csv",
                "dynamic_instruction_profile.csv", "dynamic_mnemonic_counts.csv")
    try:
        for name in required:
            info = (output / name).stat()
            if not info.st_size or info.st_mtime_ns < modified:
                return False
    except FileNotFoundError:
        return False
    return True


def run_one(args, row, repeat):
    exp_id = int(row["experiment_id"])
    label = row["benchmark"].replace("_long", "")
    name = f"{exp_id:02d}_{label}"
    project = args.build_root / f"cr{repeat}" / name
    reports = args.report_root / f"cr{repeat}"
    output = reports / name
    log = reports / "logs" / f"{name}.log"
    if args.resume and current_reports(output, args.modified):
        return "REUSE"
    commands = [
        ["make", "-C", str(ROOT), "simulate", f"DTYPE={args.dtype}", f"ID={exp_id}",
         f"REPEAT={repeat}", f"SIM_DIR={project}"],
        [sys.executable, str(HERE / "analyze_single_kernel.py"), str(project),
         "--kernel", row["kernel_filter"], "--out-dir", str(output), "--require-both"],
    ]
    if args.dry_run:
        for cmd in commands:
            print(shlex.join(cmd))
        return "DRY"
    log.parent.mkdir(parents=True, exist_ok=True)
    complete = output / ".complete"
    complete.unlink(missing_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        for cmd in commands:
            print("$", shlex.join(cmd), file=stream, flush=True)
            result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"exit {result.returncode}, see {log}")
    complete.write_text(f"{row['kernel_filter']} cr{repeat}\n", encoding="utf-8")
    return "OK"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dtype", choices=("int16", "fp32"))
    parser.add_argument("--experiments", nargs="+", type=int, help="IDs from the profiling manifest")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--repeats", nargs="+", type=int)
    parser.add_argument("--build-root", type=Path)
    parser.add_argument("--report-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse complete reports newer than the profiling inputs.")
    args = parser.parse_args()
    if args.resume:
        args.modified = inputs_modified(args.dtype)
    args.build_root = (args.build_root or ROOT / "build" / "profiling" / args.dtype).resolve()
    args.report_root = (args.report_root or HERE / "reports" / args.dtype).resolve()
    repeats = args.repeats or ([16, 128, 512] if args.dtype == "int16" else [128])
    if args.jobs < 1 or any(not 1 <= r <= 65535 for r in repeats):
        parser.error("Use positive jobs and repeats in 1..65535")
    with (ROOT / "aie" / "vck190" / args.dtype / "manifest.csv").open(newline="") as stream:
        rows = {int(row["experiment_id"]): row for row in csv.DictReader(stream)}
    ids = list(dict.fromkeys(args.experiments or rows))
    unknown = set(ids) - rows.keys()
    if unknown:
        parser.error(f"Unknown profiling IDs for {args.dtype}: {sorted(unknown)}")
    repeats = list(dict.fromkeys(repeats))
    if not args.dry_run:
        print(f"Profiling {len(ids)} {args.dtype} kernels at repeats {repeats}, jobs={args.jobs}", flush=True)
        print(f"Simulator projects: {args.build_root}", flush=True)
        print(f"Reports and logs: {args.report_root}/cr<repeat>/", flush=True)
    failed = False
    # Keep dry-run command pairs together and in manifest order on stdout.
    with ThreadPoolExecutor(max_workers=1 if args.dry_run else args.jobs) as pool:
        for repeat in repeats:
            if not args.dry_run:
                print(f"Starting cr{repeat}, logs in {args.report_root}/cr{repeat}/logs", flush=True)
            tasks = {pool.submit(run_one, args, rows[i], repeat): i for i in ids}
            for n, task in enumerate(as_completed(tasks), 1):
                label = f"[{n}/{len(ids)}] {args.dtype} cr{repeat} ID {tasks[task]}"
                try:
                    status = task.result()
                except (OSError, RuntimeError) as err:
                    failed = True
                    print(f"FAIL {label}: {err}", file=sys.stderr, flush=True)
                else:
                    if not args.dry_run:
                        print(f"{status} {label}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
