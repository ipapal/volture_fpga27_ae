#!/usr/bin/env python3
"""Phased parallel launcher for the batch Makefile.

This runner executes the batch flow in resource-aware phases:
  1. Build shared requirements once, usually the shared PL .xo IP.
  2. Build every AIE graph with parallelism N.
  3. Build every full design/link/package target with parallelism M.

The phases intentionally have separate job counts because AIE compilation and
link/bitstream generation have very different CPU and memory pressure.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import filecmp
import os
import re
import shutil
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

try:
    from tqdm import tqdm
except ImportError as exc:
    tqdm = None
    TQDM_IMPORT_ERROR = exc
else:
    TQDM_IMPORT_ERROR = None


ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class JobResult:
    name: str
    returncode: int
    seconds: float
    log: Path
    skipped: bool = False


@dataclass(frozen=True)
class ArtifactSpec:
    root: Path
    xclbin_name: str
    host_names: tuple[str, ...]


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return parsed


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def emit(message: str, progress=None, *, file=None) -> None:
    if progress is not None and tqdm is not None:
        progress.write(message, file=file or sys.stdout)
    else:
        print(message, file=file or sys.stdout)


def progress_mode_message(disabled: bool) -> str:
    if disabled:
        return "off (--no-tqdm)"
    if tqdm is None:
        return f"off (tqdm import failed: {TQDM_IMPORT_ERROR})"
    return "on"


def parse_variants(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"^VARIANTS\s*\?=\s*(.*?)(?:\n\S|\Z)", text, re.M | re.S)
    if not match:
        raise SystemExit(f"Could not find VARIANTS in {path}")
    block = match.group(1).replace("\\", " ")
    return [tok for tok in block.split() if tok and not tok.startswith("#")]


def parse_key_values(values: list[str] | None) -> list[str]:
    parsed = []
    for value in values or []:
        if "=" not in value or value.startswith("="):
            raise SystemExit(f"Expected KEY=VALUE, got: {value}")
        parsed.append(value)
    return parsed


def success_marker(logs: Path, phase: str, name: str) -> Path:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    return logs / ".success" / phase / f"{safe_name}.success"


def command_fingerprint(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def marker_matches(marker: Path, cmd: list[str]) -> bool:
    if not marker.exists():
        return False
    try:
        text = marker.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return f"command={command_fingerprint(cmd)}\n" in text


def write_success_marker(marker: Path, name: str, cmd: list[str], seconds: float) -> None:
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        "\n".join(
            [
                f"name={name}",
                f"completed_epoch={time.time():.3f}",
                f"seconds={seconds:.3f}",
                f"command={command_fingerprint(cmd)}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def cleanup_aie_work(work_dir: Path, dry_run: bool) -> None:
    if dry_run:
        print(f"[DRY] after verified package copy, clean ps, temp and numbered aie directories in {work_dir}")
        return
    if work_dir.is_symlink():
        raise OSError(f"refusing to clean symlink {work_dir}")
    targets = [work_dir / "ps", work_dir / "temp"]
    aie_dir = work_dir / "aie"
    if aie_dir.is_dir() and not aie_dir.is_symlink():
        targets.extend(path for path in aie_dir.iterdir() if re.fullmatch(r"[0-9]+(?:_[0-9]+)?", path.name))
    removed = 0
    for path in targets:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
            removed += 1
    if removed:
        print(f"[CLEAN] removed {removed} directories under {work_dir}")


def run_command(
    name: str,
    cmd: list[str],
    log: Path,
    env: dict[str, str],
    dry_run: bool,
    marker: Path | None,
    rerun_completed: bool,
) -> JobResult:
    start = time.monotonic()
    pretty = " ".join(shlex.quote(part) for part in cmd)
    if marker is not None and not rerun_completed and marker_matches(marker, cmd):
        return JobResult(name, 0, 0.0, log, skipped=True)

    if dry_run:
        print(f"[DRY] {name}: {pretty}")
        return JobResult(name, 0, 0.0, log)

    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8", errors="replace") as f:
        f.write(f"$ cd {ROOT}\n$ {pretty}\n\n")
        f.flush()
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    seconds = time.monotonic() - start
    if proc.returncode == 0 and marker is not None:
        write_success_marker(marker, name, cmd, seconds)
    return JobResult(name, proc.returncode, seconds, log)


def print_result(result: JobResult) -> None:
    status = "SKIP" if result.skipped else ("OK" if result.returncode == 0 else "FAIL")
    print(f"[{status}] {result.name} ({result.seconds:.1f}s) log={result.log}")


def run_one(
    name: str,
    cmd: list[str],
    log: Path,
    env: dict[str, str],
    dry_run: bool,
    marker: Path | None,
    rerun_completed: bool,
    status_interval: int = 60,
    use_tqdm: bool = True,
) -> int:
    print(f"[RUN] {name}")
    if dry_run:
        result = run_command(name, cmd, log, env, True, marker, rerun_completed)
        print_result(result)
        return result.returncode

    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run_command, name, cmd, log, env, False, marker, rerun_completed)
        if use_tqdm and tqdm is not None and status_interval > 0:
            with tqdm(
                total=1,
                desc=name,
                unit="job",
                dynamic_ncols=True,
                leave=True,
                bar_format="{desc}: {elapsed} elapsed | {postfix}",
            ) as progress:
                while True:
                    try:
                        result = future.result(timeout=status_interval)
                        break
                    except concurrent.futures.TimeoutError:
                        progress.set_postfix_str(f"log={log}")
                        progress.refresh()
                progress.update(1)
        else:
            while True:
                try:
                    result = future.result(timeout=status_interval if status_interval > 0 else None)
                    break
                except concurrent.futures.TimeoutError:
                    print(f"[STATUS] {name}: running, elapsed={format_seconds(time.monotonic() - start)}, log={log}")
    print_result(result)
    return result.returncode


def run_parallel(
    phase_name: str,
    jobs: list[tuple[str, list[str], Path, Path]],
    env: dict[str, str],
    parallelism: int,
    dry_run: bool,
    rerun_completed: bool,
    artifact_collector: Callable[[JobResult], int] | None = None,
    status_interval: int = 60,
    use_tqdm: bool = True,
) -> int:
    if dry_run:
        failed = 0
        for name, cmd, log, marker in jobs:
            result = run_command(name, cmd, log, env, dry_run=True, marker=marker, rerun_completed=rerun_completed)
            if artifact_collector is not None and result.returncode == 0:
                failed += artifact_collector(result)
        return 1 if failed else 0

    print(f"[RUN] {len(jobs)} {phase_name} build(s), jobs={parallelism}")
    failed = 0
    completed = 0
    started_at = time.monotonic()
    last_status = started_at
    progress = None
    if use_tqdm and tqdm is not None:
        progress = tqdm(
            total=len(jobs),
            desc=phase_name,
            unit="job",
            dynamic_ncols=True,
            leave=True,
        )
    with concurrent.futures.ThreadPoolExecutor(max_workers=parallelism) as pool:
        try:
            futures = {
                pool.submit(run_command, name, cmd, log, env, False, marker, rerun_completed): name
                for name, cmd, log, marker in jobs
            }
            pending = set(futures)
            while pending:
                if status_interval > 0:
                    wait_for = max(0.0, status_interval - (time.monotonic() - last_status))
                else:
                    wait_for = None
                done, pending = concurrent.futures.wait(
                    pending,
                    timeout=wait_for,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for future in done:
                    completed += 1
                    result = future.result()
                    if progress is not None:
                        progress.update(1)
                        progress.set_postfix_str(f"failed={failed}, pending={len(pending)}")
                    status = "SKIP" if result.skipped else ("OK" if result.returncode == 0 else "FAIL")
                    emit(f"[{status}] {result.name} ({result.seconds:.1f}s) log={result.log}", progress)
                    if result.returncode != 0:
                        failed += 1
                    elif artifact_collector is not None:
                        failed += artifact_collector(result)
                    if progress is not None:
                        progress.set_postfix_str(f"failed={failed}, pending={len(pending)}")
                now = time.monotonic()
                if progress is None and status_interval > 0 and pending and now - last_status >= status_interval:
                    sample = ", ".join(futures[future] for future in list(pending)[: min(3, len(pending))])
                    suffix = f"; pending: {sample}" if sample else ""
                    print(
                        f"[STATUS] {phase_name}: {completed}/{len(jobs)} done, "
                        f"{len(pending)} active/queued, failed={failed}, "
                        f"elapsed={format_seconds(now - started_at)}{suffix}"
                    )
                    last_status = now
                elif progress is not None and status_interval > 0 and pending and now - last_status >= status_interval:
                    sample = ", ".join(futures[future] for future in list(pending)[: min(3, len(pending))])
                    progress.set_postfix_str(f"done={completed}, failed={failed}, pending={len(pending)}")
                    emit(f"[STATUS] {phase_name}: elapsed={format_seconds(now - started_at)}; pending: {sample}", progress)
                    last_status = now
        finally:
            if progress is not None:
                progress.close()

    if failed:
        print(f"{failed} {phase_name} build(s) failed.", file=sys.stderr)
        return 1
    return 0


def copy_artifact(src: Path, dst: Path, dry_run: bool) -> int:
    if dry_run:
        print(f"[DRY] copy {src} -> {dst}")
        return 0
    try:
        if not src.is_file() or src.stat().st_size == 0:
            raise OSError(f"missing or empty output: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Keep a previous good artifact intact if the copy fails.
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            staged = Path(tmp) / dst.name
            shutil.copy2(src, staged)
            if not filecmp.cmp(src, staged, shallow=False):
                raise OSError(f"copy verification failed for {src}")
            staged.replace(dst)
    except OSError as exc:
        print(f"[ARTIFACTS] {exc}", file=sys.stderr)
        return 1
    print(f"[ARTIFACTS] copied {src} -> {dst}")
    return 0


def collect_common_artifacts(
    projects_root: Path,
    target_platform: str,
    spec: ArtifactSpec,
    dry_run: bool,
) -> int:
    common_src = projects_root / "common" / "build" / target_platform / "aie"
    common_dst = spec.root / "common"

    print(f"[ARTIFACTS] collecting common outputs under {common_dst}")
    failed = 0
    for host_name in spec.host_names:
        failed += copy_artifact(common_src / host_name, common_dst / host_name, dry_run)
    return 1 if failed else 0


def collect_variant_artifact(
    variant: str,
    projects_root: Path,
    target_platform: str,
    spec: ArtifactSpec,
    dry_run: bool,
) -> int:
    src = projects_root / variant / "build" / target_platform / "aie" / spec.xclbin_name
    dst = spec.root / variant / "a.xclbin"
    return copy_artifact(src, dst, dry_run)


def full_phase_artifact_collector(
    phase_name: str,
    projects_root: Path,
    target_platform: str,
    spec: ArtifactSpec,
    dry_run: bool,
    clean_aie_work: bool,
) -> Callable[[JobResult], int]:
    prefix = f"{phase_name}-"

    def collect(result: JobResult) -> int:
        if not result.name.startswith(prefix):
            print(f"[ARTIFACTS] cannot infer variant from job name: {result.name}", file=sys.stderr)
            return 1
        variant = result.name.removeprefix(prefix)
        rc = collect_variant_artifact(variant, projects_root, target_platform, spec, dry_run)
        if rc or phase_name != "package" or not clean_aie_work or result.skipped:
            return rc
        work = projects_root / variant / "build" / target_platform / "aie" / "Work"
        try:
            if work.resolve() != work or spec.root.resolve().is_relative_to(work):
                raise OSError(f"unsafe cleanup path: {work}")
            cleanup_aie_work(work, dry_run)
        except OSError as exc:
            print(f"[CLEAN] {variant}: {exc}", file=sys.stderr)
            return 1
        return 0

    return collect


def variant_jobs(
    variants: list[str],
    target: str,
    logs: Path,
    make_vars: list[str],
    extra_make_vars: list[str],
) -> list[tuple[str, list[str], Path, Path]]:
    jobs: list[tuple[str, list[str], Path, Path]] = []
    for variant in variants:
        target_name = f"{target}-{variant}"
        cmd = [
            "make",
            "-C",
            str(ROOT),
            *make_vars,
            *extra_make_vars,
            target_name,
        ]
        jobs.append((target_name, cmd, logs / target / f"{target_name}.log", success_marker(logs, target, target_name)))
    return jobs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aie-jobs", type=positive_int, default=max(1, min(4, os.cpu_count() or 1)))
    parser.add_argument("--full-jobs", type=positive_int, default=1)
    parser.add_argument("dtype", choices=("int16", "fp32"))
    parser.add_argument("--board", choices=("vck190", "vek280"), default="vck190")
    parser.add_argument("--start-col", type=int, choices=range(41), help="First column of a 10-column INT16 window.")
    parser.add_argument("--variant", action="append", help="Build only this variant; may be repeated.")
    parser.add_argument("--target-platform", choices=("hw",), default="hw", help="Make TARGET value.")
    parser.add_argument("--columns", choices=("10","20","30","38","40","50"), help="Make UBENCH_NUM_COLUMNS value.")
    parser.add_argument(
        "--projects-root",
        type=Path,
        default=None,
        help="Make PROJECTS_ROOT value.",
    )
    parser.add_argument("--shared-target", default="common-pl", help="Initial shared build target.")
    parser.add_argument("--aie-target", default="graph", help="Per-variant AIE target prefix.")
    parser.add_argument("--full-target", choices=("xsa", "package"), default="package", help="Per-variant full build target prefix.")
    parser.add_argument(
        "--artifact-dir",
        nargs="?",
        const="__default__",
        type=Path,
        help="Collect compact outputs here after the full phase. Default when used without a value: PROJECTS_ROOT/artifacts.",
    )
    parser.add_argument("--xclbin-name", default=None, help="Expected per-variant xclbin name. Default: a.xclbin for package, ubench_column.hw.xclbin for xsa.")
    parser.add_argument("--make-var", action="append", help="Extra make variable KEY=VALUE passed to every phase.")
    parser.add_argument("--shared-make-var", action="append", help="Extra make variable KEY=VALUE passed only to shared phase.")
    parser.add_argument("--aie-make-var", action="append", help="Extra make variable KEY=VALUE passed only to AIE phase.")
    parser.add_argument("--full-make-var", action="append", help="Extra make variable KEY=VALUE passed only to full phase.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    parser.add_argument("--skip-completed", action="store_true", help="Trust matching success markers instead of checking Make dependencies.")
    parser.add_argument(
        "--clean-aie-work",
        action="store_true",
        help="Remove Work/ps, Work/temp and numbered Work/aie directories after each verified package copy to --artifact-dir.",
    )
    parser.add_argument("--status-interval", type=nonnegative_int, default=60, help="Print parallel phase progress every N seconds; 0 disables heartbeat status.")
    parser.add_argument("--no-tqdm", action="store_true", help="Disable tqdm progress bars and use plain status lines.")
    parser.add_argument("--skip-shared", action="store_true", help="Skip initial shared requirements build.")
    parser.add_argument("--skip-aie", action="store_true", help="Skip per-variant AIE graph builds.")
    parser.add_argument("--skip-full", action="store_true", help="Skip per-variant full builds.")
    args = parser.parse_args()

    if args.board == "vek280":
        args.columns = args.columns or "38"
        if args.dtype != "int16" or args.columns != "38" or args.start_col is not None:
            parser.error("VEK280 supports INT16 on the full 38-column array only")
    else:
        args.columns = args.columns or "50"
        if args.columns == "38":
            parser.error("38 columns requires --board vek280")
    config = f"{args.columns}c"
    if args.start_col is not None:
        if args.dtype != "int16" or args.columns != "10":
            parser.error("--start-col requires int16 --columns 10")
        config += f"_x{args.start_col}"
    args.projects_root = (args.projects_root or ROOT / "build" / args.board / args.dtype / config).resolve()
    variants_file = ROOT / "aie" / args.board / args.dtype / "variants.mk"
    all_variants = parse_variants(variants_file)
    variants = list(dict.fromkeys(args.variant or all_variants))
    unknown = sorted(set(variants) - set(all_variants))
    if unknown:
        raise SystemExit(f"Unknown variant(s): {', '.join(unknown)}")

    env = os.environ.copy()
    logs = args.projects_root / "logs"
    common_make_vars = [
        "-f", "hardware.mk",
        f"BOARD={args.board}",
        f"TARGET={args.target_platform}",
        f"UBENCH_NUM_COLUMNS={args.columns}",
        f"PROJECTS_ROOT={args.projects_root}",
        f"DTYPE={args.dtype}",
        f"UBENCH_START_COL={args.start_col if args.start_col is not None else ''}",
        *parse_key_values(args.make_var),
    ]

    print(f"Batch root: {ROOT}")
    print(f"Projects root: {args.projects_root}")
    print(f"Suite: {args.board}/{args.dtype} ({variants_file.name})")
    print(f"Variants: {len(variants)}")
    print(f"AIE jobs: {args.aie_jobs}")
    print(f"Full jobs: {args.full_jobs}")
    print(f"Status interval: {args.status_interval}s")
    print(f"Progress bars: {progress_mode_message(args.no_tqdm)}")

    artifact_dir = args.artifact_dir
    if artifact_dir == Path("__default__"):
        artifact_dir = args.projects_root / "artifacts"
    artifact_spec = None
    if artifact_dir is not None:
        default_xclbin_name = (
            "a.xclbin"
            if args.full_target == "package"
            else f"ubench_column.{args.target_platform}.xclbin"
        )
        artifact_spec = ArtifactSpec(
            root=artifact_dir,
            xclbin_name=args.xclbin_name or default_xclbin_name,
            host_names=("host.exe", "host_inf_run.exe"),
        )
        print(f"Artifact dir: {artifact_spec.root}")

    if not args.skip_full and args.full_target == "package" and not args.dry_run:
        # Fail before launching long builds if packaging inputs are missing.
        check = ["make", "-C", str(ROOT), *common_make_vars,
                 *parse_key_values(args.full_make_var), "check-package"]
        rc = subprocess.run(check, env=env).returncode
        if rc:
            return rc

    if not args.skip_shared:
        shared_targets = [args.shared_target]
        if artifact_spec is not None and args.shared_target not in ("common", "common-host"):
            shared_targets.append("common-host")
        for target in shared_targets:
            cmd = [
                "make", "-C", str(ROOT), *common_make_vars,
                *parse_key_values(args.shared_make_var), target,
            ]
            rc = run_one(
                target,
                cmd,
                logs / f"{target}.log",
                env,
                args.dry_run,
                success_marker(logs, "shared", target),
                not args.skip_completed,
                status_interval=args.status_interval,
                use_tqdm=not args.no_tqdm,
            )
            if rc != 0:
                return rc

    if artifact_spec is not None:
        rc = collect_common_artifacts(
            args.projects_root,
            args.target_platform,
            artifact_spec,
            args.dry_run,
        )
        if rc != 0:
            return rc

    if not args.skip_aie:
        aie_jobs = variant_jobs(
            variants,
            args.aie_target,
            logs,
            common_make_vars,
            parse_key_values(args.aie_make_var),
        )
        rc = run_parallel(
            args.aie_target,
            aie_jobs,
            env,
            args.aie_jobs,
            args.dry_run,
            not args.skip_completed,
            status_interval=args.status_interval,
            use_tqdm=not args.no_tqdm,
        )
        if rc != 0:
            return rc

    if not args.skip_full:
        full_jobs = variant_jobs(
            variants,
            args.full_target,
            logs,
            common_make_vars,
            parse_key_values(args.full_make_var),
        )
        artifact_collector = None
        if artifact_spec is not None:
            artifact_collector = full_phase_artifact_collector(
                args.full_target,
                args.projects_root,
                args.target_platform,
                artifact_spec,
                args.dry_run,
                args.clean_aie_work,
            )
        rc = run_parallel(
            args.full_target,
            full_jobs,
            env,
            args.full_jobs,
            args.dry_run,
            not args.skip_completed,
            artifact_collector=artifact_collector,
            status_interval=args.status_interval,
            use_tqdm=not args.no_tqdm,
        )
        if rc != 0:
            return rc

    if args.dry_run:
        print("Dry run complete.")
    else:
        print(f"All requested phases completed. Projects and logs are under {args.projects_root}")
        if artifact_spec is not None:
            print(f"Collected outputs are under {artifact_spec.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
