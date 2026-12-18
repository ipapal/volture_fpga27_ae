#!/usr/bin/env python3
"""Run the C++ streaming summary scanner over workload trace campaigns."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from campaign import (
    WorkloadRoot, discover_experiment_dirs, discover_workload_roots,
    experiment_context, experiment_is_complete, ignore_sigint, load_layout,
    processed_experiment_dir as workload_processed_experiment_dir,
    require_pyarrow, stamp_workload_metadata, terminate_process_pool,
)


def convert_csv_to_parquet(csv_path: Path, parquet_path: Path) -> None:
    import pyarrow.csv as pacsv
    import pyarrow.parquet as pq

    table = pacsv.read_csv(csv_path)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, parquet_path, compression="zstd")
    csv_path.unlink()


def process_one(
    scanner: str,
    experiment_dir: Path,
    output_dir: Path,
    reference_file_name: str,
    reference_path: str | None,
    reference_source: str,
    simd_lanes: int,
    write_iteration_summary: bool,
    write_iteration_aie_summary: bool,
    force: bool,
) -> dict[str, object]:
    success_path = output_dir / "_SUCCESS"
    empty_path = output_dir / "_EMPTY"
    if experiment_is_complete(output_dir) and not force:
        return {"experiment": experiment_dir.name, "status": "skipped", "output_dir": str(output_dir)}

    output_dir.mkdir(parents=True, exist_ok=True)
    if force:
        success_path.unlink(missing_ok=True)
        empty_path.unlink(missing_ok=True)
        (output_dir / "processing_error.txt").unlink(missing_ok=True)

    if simd_lanes <= 0:
        simd_lanes = infer_simd_lanes(experiment_dir)

    command = [
        scanner,
        str(experiment_dir),
        str(output_dir),
        "--simd-lanes",
        str(simd_lanes),
    ]
    if reference_source in {"capture", "highest-capture"}:
        if reference_path is None:
            raise RuntimeError("capture reference source requires a matched reference capture path")
        command.extend(["--reference-capture-file", reference_path])
    else:
        command.extend([
            "--reference-file-name",
            reference_path if reference_path is not None else reference_file_name,
        ])
    if write_iteration_summary:
        command.append("--write-iteration-summary")
    if write_iteration_aie_summary:
        command.append("--write-iteration-aie-summary")
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"C++ scanner failed with exit code {result.returncode}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )

    metrics_path = output_dir / "summary_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    observed_records = int(metrics.get("observed_records", 0))
    if observed_records == 0:
        empty_path.write_text("no output capture records\n", encoding="utf-8")
        return {"experiment": experiment_dir.name, "status": "empty", "output_dir": str(output_dir)}

    convert_csv_to_parquet(output_dir / "aie_summary.csv", output_dir / "aie_summary.parquet")
    convert_csv_to_parquet(output_dir / "aie_simd_lane.csv", output_dir / "aie_simd_lane.parquet")
    convert_csv_to_parquet(output_dir / "bit_position_summary.csv", output_dir / "bit_position_summary.parquet")
    convert_csv_to_parquet(
        output_dir / "bitflip_count_summary.csv",
        output_dir / "bitflip_count_summary.parquet",
    )
    omitted_outputs = ["host_run_aie.parquet", "iteration_aie.parquet", "iteration_aie_by_aie.parquet"]
    if write_iteration_summary and (output_dir / "iteration_aie.csv").exists():
        convert_csv_to_parquet(output_dir / "iteration_aie.csv", output_dir / "iteration_aie.parquet")
        omitted_outputs.remove("iteration_aie.parquet")
    if write_iteration_aie_summary and (output_dir / "iteration_aie_by_aie.csv").exists():
        convert_csv_to_parquet(output_dir / "iteration_aie_by_aie.csv", output_dir / "iteration_aie_by_aie.parquet")
        omitted_outputs.remove("iteration_aie_by_aie.parquet")
    (output_dir / "sampled_mismatches.parquet").unlink(missing_ok=True)

    metadata, _layout = load_layout(experiment_dir)
    context = experiment_context(experiment_dir, metadata)
    host_batches = int(metadata["host_batches"], 0)
    pl_iters = int(metadata["pl_iters"], 0)
    summary = {
        "schema_version": 3,
        "summary_only": True,
        "processor": "process_output_errors_by_workload_summary_cpp.py",
        "experiment": experiment_dir.name,
        "input_dir": str(experiment_dir),
        "output_dir": str(output_dir),
        "context": context,
        "metadata": metadata,
        "reference_source": reference_source,
        "reference_file": reference_file_name,
        "reference_path": reference_path if reference_path is not None else str(experiment_dir / reference_file_name),
        "expected_records": host_batches * pl_iters,
        "observed_records": observed_records,
        "total_mismatches": int(metrics.get("total_mismatches", 0)),
        "bad_records": list(metrics.get("bad_records", [])),
        "capture_path": metrics.get("capture_path", ""),
        "omitted_outputs": omitted_outputs,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "processing_error.txt").unlink(missing_ok=True)
    success_path.write_text("complete\n", encoding="utf-8")
    return {"experiment": experiment_dir.name, "status": "processed", "output_dir": str(output_dir)}


def process_one_safely(*args: object) -> dict[str, object]:
    experiment_dir = Path(args[1])
    output_dir = Path(args[2])
    try:
        return process_one(*args)  # type: ignore[arg-type]
    except Exception as error:
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            (output_dir / "processing_error.txt").write_text(
                "".join(traceback.format_exception(error)),
                encoding="utf-8",
            )
        except OSError:
            pass
        return {
            "experiment": experiment_dir.name,
            "status": "failed",
            "output_dir": str(output_dir),
            "error": str(error),
        }


def output_matches_request(
    output_dir: Path,
    reference_source: str,
    write_iteration_summary: bool,
    write_iteration_aie_summary: bool,
) -> bool:
    if not experiment_is_complete(output_dir):
        return False
    if (output_dir / "_EMPTY").is_file():
        return True
    required = ("aie_summary", "aie_simd_lane", "bit_position_summary", "bitflip_count_summary")
    if not all((output_dir / f"{name}.parquet").is_file() for name in required):
        return False
    if write_iteration_summary and not (output_dir / "iteration_aie.parquet").is_file():
        return False
    if write_iteration_aie_summary and not (output_dir / "iteration_aie_by_aie.parquet").is_file():
        return False
    if reference_source == "generated":
        return True
    metadata_path = output_dir / "metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return metadata.get("reference_source") == reference_source


def experiment_variant_key(experiment_dir: Path) -> str:
    metadata, _layout = load_layout(experiment_dir)
    context = experiment_context(experiment_dir, metadata)
    voltage_set = str(context.get("voltage_set", experiment_dir.name))
    variant = re.sub(r"__VCCINT_[-+]?\d*\.?\d+V", "__reference", voltage_set)
    return variant


def is_reference_experiment(experiment_dir: Path) -> bool:
    metadata, _layout = load_layout(experiment_dir)
    context = experiment_context(experiment_dir, metadata)
    return "__reference" in str(context.get("voltage_set", experiment_dir.name))


def reference_key(workload: WorkloadRoot, experiment_dir: Path) -> tuple[str, str, int, int, int]:
    metadata, _layout = load_layout(experiment_dir)
    context = experiment_context(experiment_dir, metadata)
    kernel_id = int(context.get("directory_kernel_id", context["kernel_id"]))
    compute_repeat = int(context.get("directory_compute_repeat", context["compute_repeat"]))
    seed = int(context.get("directory_seed", context["seed"]))
    return (workload.label, experiment_variant_key(experiment_dir), kernel_id, compute_repeat, seed)


def voltage_value_from_experiment(experiment_dir: Path) -> float:
    metadata, _layout = load_layout(experiment_dir)
    context = experiment_context(experiment_dir, metadata)
    text = str(context.get("voltage_set", experiment_dir.name))
    matches = re.findall(r"VCCINT_([-+]?\d*\.?\d+)V", text)
    if not matches:
        matches = re.findall(r"[-+]?\d*\.?\d+", text)
    if not matches:
        raise ValueError(f"cannot parse voltage from experiment: {experiment_dir}")
    return float(matches[-1])


def infer_simd_lanes(experiment_dir: Path) -> int:
    metadata, _layout = load_layout(experiment_dir)
    xclbin = str(metadata.get("xclbin", ""))
    name = experiment_dir.name
    if "fp32" in xclbin or name.startswith("fp32_"):
        return 8
    return 32


def build_reference_index(
    reference_root: Path,
    ubench_dir_name: str,
    reference_file_name: str,
) -> dict[tuple[str, str, int, int, int], Path]:
    index: dict[tuple[str, str, int, int, int], Path] = {}
    workloads = discover_workload_roots(reference_root, ubench_dir_name)
    if not workloads:
        raise FileNotFoundError(f"no reference workload roots found below: {reference_root}")
    duplicates: list[tuple[str, str, int, int, int]] = []
    for workload in workloads:
        for experiment_dir in discover_experiment_dirs(workload.traces_root):
            reference_path = experiment_dir / reference_file_name
            if not reference_path.is_file():
                continue
            key = reference_key(workload, experiment_dir)
            if key in index:
                duplicates.append(key)
                continue
            index[key] = reference_path
    if duplicates:
        sample = ", ".join(str(key) for key in duplicates[:5])
        raise ValueError(f"duplicate reference experiments for key(s): {sample}")
    if not index:
        raise FileNotFoundError(
            f"no {reference_file_name} files found below reference campaign: {reference_root}"
        )
    return index


def find_capture_file(experiment_dir: Path) -> Path | None:
    metadata_path = experiment_dir / "metadata.txt"
    names: list[str] = []
    if metadata_path.is_file():
        for line in metadata_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("capture_output_file="):
                value = line.split("=", 1)[1].strip()
                if value:
                    names.append(value)
                break
    names.extend(["output_all_batches.bin.zst", "output_all_batches.bin"])
    for name in names:
        path = experiment_dir / name
        if path.is_file():
            return path
    return None


def build_reference_capture_index(
    reference_root: Path,
    ubench_dir_name: str,
    frequency_mhz: str | None = None,
) -> dict[tuple[str, str, int, int, int], Path]:
    index: dict[tuple[str, str, int, int, int], Path] = {}
    workloads = discover_workload_roots(reference_root, ubench_dir_name)
    if not workloads:
        raise FileNotFoundError(f"no reference workload roots found below: {reference_root}")
    duplicates: list[tuple[str, str, int, int, int]] = []
    for workload in workloads:
        for experiment_dir in discover_experiment_dirs(workload.traces_root):
            if not is_reference_experiment(experiment_dir):
                continue
            if frequency_mhz is not None and experiment_frequency_mhz(experiment_dir) != frequency_mhz:
                continue
            capture_path = find_capture_file(experiment_dir)
            if capture_path is None:
                continue
            key = reference_key(workload, experiment_dir)
            if key in index:
                duplicates.append(key)
                continue
            index[key] = capture_path
    if duplicates:
        sample = ", ".join(str(key) for key in duplicates[:5])
        raise ValueError(f"duplicate reference capture experiments for key(s): {sample}")
    if not index:
        raise FileNotFoundError(f"no reference capture files found below: {reference_root}")
    return index


def build_highest_voltage_capture_index(
    workloads: list[WorkloadRoot],
    frequency_mhz: str | None = None,
) -> dict[tuple[str, str, int, int, int], Path]:
    best: dict[tuple[str, str, int, int, int], tuple[float, Path]] = {}
    for workload in workloads:
        for experiment_dir in discover_experiment_dirs(workload.traces_root):
            if frequency_mhz is not None and experiment_frequency_mhz(experiment_dir) != frequency_mhz:
                continue
            capture_path = find_capture_file(experiment_dir)
            if capture_path is None:
                continue
            key = reference_key(workload, experiment_dir)
            voltage = voltage_value_from_experiment(experiment_dir)
            if key not in best or voltage > best[key][0]:
                best[key] = (voltage, capture_path)
    if not best:
        raise FileNotFoundError("no capture files found for highest-voltage reference indexing")
    return {key: capture_path for key, (_voltage, capture_path) in best.items()}


def experiment_frequency_mhz(experiment_dir: Path) -> str:
    metadata, _layout = load_layout(experiment_dir)
    context = experiment_context(experiment_dir, metadata)
    return str(context.get("frequency_mhz", ""))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_root")
    parser.add_argument("--processed-dir", required=True)
    parser.add_argument("--scanner", default="build/process_v5_summary_fast")
    parser.add_argument("--ubench-dir-name", default="ubench_output")
    parser.add_argument("--experiment", help="Exact experiment directory name")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workload", action="append")
    parser.add_argument("--experiment-workers", type=int, default=16)
    parser.add_argument(
        "--simd-lanes",
        type=int,
        default=0,
        help="SIMD lane grouping for aie_simd_lane summaries. 0 means auto: fp32=8, int16=32.",
    )
    parser.add_argument("--reference-file-name", default="reference_output_i16_v5.bin")
    parser.add_argument(
        "--reference-campaign-root",
        help="Optional campaign root containing normal-voltage reference outputs matched by workload/kernel/compute-repeat/seed.",
    )
    parser.add_argument(
        "--reference-source",
        choices=("generated", "capture", "highest-capture"),
        default="generated",
        help="Use generated reference_output files, capture records from a reference campaign, or highest-voltage captures from the same campaign.",
    )
    parser.add_argument("--reference-ubench-dir-name", default=None)
    parser.add_argument(
        "--frequency-mhz",
        help="Optional exact frequency filter, e.g. 416.25 or 625.",
    )
    parser.add_argument("--write-iteration-summary", action="store_true")
    parser.add_argument("--write-iteration-aie-summary", action="store_true")
    parser.add_argument("--allow-failed", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.experiment_workers <= 0:
        raise ValueError("--experiment-workers must be positive")
    if args.simd_lanes < 0:
        raise ValueError("--simd-lanes must be non-negative")
    if args.reference_source == "capture" and not args.reference_campaign_root:
        raise ValueError("--reference-source capture requires --reference-campaign-root")
    if args.reference_source == "highest-capture" and args.reference_campaign_root:
        raise ValueError("--reference-source highest-capture uses the input campaign; do not pass --reference-campaign-root")
    if not args.dry_run:
        require_pyarrow()

    scanner = str(Path(args.scanner).expanduser().resolve())
    if not args.dry_run and not Path(scanner).is_file():
        raise FileNotFoundError(f"missing C++ scanner: {scanner}")

    campaign_root = Path(args.campaign_root).expanduser().resolve()
    processed_root = Path(args.processed_dir).expanduser().resolve()
    workloads = discover_workload_roots(campaign_root, args.ubench_dir_name)
    if args.workload:
        requested = set(args.workload)
        workloads = [workload for workload in workloads if workload.label in requested]
    if not workloads:
        raise FileNotFoundError(f"no workload roots found below: {campaign_root}")

    reference_index: dict[tuple[str, str, int, int, int], Path] = {}
    if args.reference_source == "highest-capture":
        reference_index = build_highest_voltage_capture_index(workloads, args.frequency_mhz)
        print(f"Highest-voltage capture references indexed: {len(reference_index)}", flush=True)
    elif args.reference_campaign_root:
        reference_root = Path(args.reference_campaign_root).expanduser().resolve()
        if args.reference_source == "capture":
            reference_index = build_reference_capture_index(
                reference_root,
                args.reference_ubench_dir_name or args.ubench_dir_name,
                args.frequency_mhz,
            )
        else:
            reference_index = build_reference_index(
                reference_root,
                args.reference_ubench_dir_name or args.ubench_dir_name,
                args.reference_file_name,
            )
        print(f"Reference campaign root: {reference_root}", flush=True)
        print(f"Reference {args.reference_source} files indexed: {len(reference_index)}", flush=True)

    jobs = []
    completed = 0
    for workload in workloads:
        for experiment_dir in discover_experiment_dirs(workload.traces_root, processed_root):
            if args.experiment and experiment_dir.name != args.experiment:
                continue
            if is_reference_experiment(experiment_dir):
                continue
            if args.frequency_mhz is not None and experiment_frequency_mhz(experiment_dir) != args.frequency_mhz:
                continue
            output_dir = workload_processed_experiment_dir(processed_root, workload, experiment_dir)
            matches_request = output_matches_request(
                output_dir,
                args.reference_source,
                args.write_iteration_summary,
                args.write_iteration_aie_summary,
            )
            if matches_request and not args.force:
                completed += 1
            else:
                jobs.append((workload, experiment_dir, output_dir, experiment_is_complete(output_dir)))

    total = completed + len(jobs)
    print(f"Campaign root: {campaign_root}", flush=True)
    print(f"Processed output root: {processed_root}", flush=True)
    print(f"C++ scanner: {scanner}", flush=True)
    print(f"Workloads: {', '.join(workload.label for workload in workloads)}", flush=True)
    print(f"Experiment workers: {args.experiment_workers}", flush=True)
    print(f"Experiments discovered: {total}", flush=True)
    print(f"Already completed: {completed}", flush=True)
    print(f"Experiments pending: {len(jobs)}", flush=True)
    if not total:
        raise ValueError("No matching experiments")
    if args.dry_run:
        if args.reference_source == "capture":
            missing = [d.name for w, d, _, _ in jobs if reference_key(w, d) not in reference_index]
            if missing:
                raise ValueError(f"{len(missing)} missing references, including {missing[0]}")
        return 0
    if not jobs:
        return 0

    processed_count = completed
    failed = 0
    skipped = 0
    empty = 0
    last_progress_time = 0.0
    job_iter = iter(jobs)
    futures = {}

    def print_progress(*, force: bool = False) -> None:
        nonlocal last_progress_time
        if args.no_progress:
            return
        now = time.monotonic()
        if force or now - last_progress_time >= 5.0:
            percent = 100.0 * processed_count / total if total else 100.0
            print(f"Processing experiments: {processed_count}/{total} ({percent:.1f}%)", flush=True)
            last_progress_time = now

    def submit_next(executor: ProcessPoolExecutor) -> bool:
        try:
            workload, experiment_dir, output_dir, replace_existing = next(job_iter)
        except StopIteration:
            return False
        reference_path = None
        if reference_index:
            key = reference_key(workload, experiment_dir)
            if key not in reference_index:
                raise FileNotFoundError(
                    f"missing reference {args.reference_source} for "
                    f"workload={key[0]} variant={key[1]} kernel_id={key[2]} "
                    f"compute_repeat={key[3]} seed={key[4]}"
                )
            reference_path = str(reference_index[key])
        future = executor.submit(
            process_one_safely,
            scanner,
            experiment_dir,
            output_dir,
            args.reference_file_name,
            reference_path,
            args.reference_source,
            args.simd_lanes,
            args.write_iteration_summary,
            args.write_iteration_aie_summary,
            args.force or replace_existing,
        )
        futures[future] = (workload, experiment_dir)
        return True

    executor = ProcessPoolExecutor(max_workers=args.experiment_workers, initializer=ignore_sigint)
    try:
        while len(futures) < args.experiment_workers and submit_next(executor):
            pass
        print_progress(force=True)
        while futures:
            done, _pending = wait(futures, timeout=5.0, return_when=FIRST_COMPLETED)
            if not done:
                print_progress()
                continue
            for future in done:
                workload, experiment_dir = futures.pop(future)
                result = future.result()
                status = str(result["status"])
                output_dir = Path(str(result["output_dir"]))
                if status in {"processed", "skipped"}:
                    stamp_workload_metadata(output_dir, workload)
                    skipped += int(status == "skipped")
                elif status == "empty":
                    empty += 1
                else:
                    failed += 1
                    print(
                        f"[{workload.label}] {experiment_dir.name}: {status} "
                        f"({result.get('error', '')})",
                        flush=True,
                    )
                processed_count += 1
                submit_next(executor)
            print_progress(force=True)
    except KeyboardInterrupt:
        print("\nInterrupted; terminating workers...", flush=True)
        terminate_process_pool(executor)
        return 130
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    processed_now = processed_count - completed - skipped - empty - failed
    print(
        "Completed: "
        f"{processed_now} processed, {completed} previously completed, "
        f"{skipped} skipped, {empty} empty, {failed} failed"
    )
    if failed and args.allow_failed:
        print("Allowing failed experiments because --allow-failed was set")
        return 0
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
