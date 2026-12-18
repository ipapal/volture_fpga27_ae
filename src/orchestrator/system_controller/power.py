from __future__ import annotations

import csv
from contextlib import redirect_stdout
from datetime import datetime
import importlib
import io
from pathlib import Path
import re
import shlex
import time
from typing import Any, Dict, Tuple

from commands import remote_command, run_command, run_remote
from common import list_value, scalar, timing_scalar
from host import job_value


DEFAULT_COLUMNS = ["FMC_Power", "Transceiver_Power", "PL_Power", "System_Power", "FPD_Power", "LPD_Power"]


def _log_tail(campaign: Dict[str, Any], path: str) -> str:
    ok, content = run_remote(campaign, f"tail -c 4000 {shlex.quote(path)}", timeout=10)
    return content if ok else ""


def _new_kernel_lines(before: str, after: str) -> list[str]:
    """Return lines appended to a potentially wrapping kernel ring buffer."""
    before_lines = before.splitlines()
    after_lines = after.splitlines()
    if not before_lines:
        return after_lines
    if after_lines[: len(before_lines)] == before_lines:
        return after_lines[len(before_lines) :]

    max_overlap = min(len(before_lines), len(after_lines))
    for overlap in range(max_overlap, 0, -1):
        if before_lines[-overlap:] == after_lines[:overlap]:
            return after_lines[overlap:]
    # The ring may have wrapped completely. Retain the after-snapshot rather
    # than silently losing possible error events.
    return after_lines


def _filtered_kernel_lines(before: str, after: str, patterns: list[str]) -> list[str]:
    new_lines = _new_kernel_lines(before, after)
    expressions = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    return [line for line in new_lines if any(expression.search(line) for expression in expressions)]


def _load_poweradvantage(power: Dict[str, Any]):
    module = importlib.import_module(str(scalar(power, "pat_module", "pat")))
    return module.poweradvantage


def _host_command(campaign: Dict[str, Any], job: Dict[str, str], remote_toml: str) -> str:
    versal = campaign["versal"]
    power = campaign.get("power", {})
    work_dir = str(job_value(campaign, versal, "remote_work_dir", ".", job))
    executable = str(job_value(campaign, versal, "host_exe", "./host.exe", job))
    args = [executable, "--config", remote_toml]
    extra_args = [str(value) for value in list_value(power, "host_args", [])]
    return f"cd {shlex.quote(work_dir)} && exec " + " ".join(shlex.quote(value) for value in args + extra_args)


def run_power_measurement(
    campaign: Dict[str, Any],
    job: Dict[str, str],
    remote_toml: str,
    csv_path: Path,
    stdout_log: Path,
    stderr_log: Path,
    dry_run: bool,
) -> Tuple[bool, str]:
    power = campaign.get("power", {})
    duration_s = float(timing_scalar(campaign, power, "duration_s", 60))
    interval_s = float(timing_scalar(campaign, power, "sampling_interval_s", 0.1))
    warmup_s = float(timing_scalar(campaign, power, "warmup_s", 10))
    stop_timeout_s = int(timing_scalar(campaign, power, "stop_timeout_s", 15))
    remote_timeout_s = int(timing_scalar(campaign, power, "remote_timeout_s", warmup_s + duration_s + 25))
    remote_timeout_kill_after_s = int(timing_scalar(campaign, power, "remote_timeout_kill_after_s", 5))
    post_measurement_wait_s = float(timing_scalar(campaign, power, "post_measurement_wait_s", 10))
    columns = [str(value) for value in list_value(power, "columns", DEFAULT_COLUMNS)]
    capture_kernel_log = bool(scalar(power, "capture_kernel_log", True))
    kernel_log_command = str(scalar(power, "kernel_log_command", "dmesg"))
    kernel_log_patterns = [str(value) for value in list_value(power, "kernel_log_patterns", ["aie"])]
    if duration_s <= 0 or interval_s < 0 or warmup_s < 0:
        return False, "[power] duration_s must be positive; sampling_interval_s and warmup_s must be non-negative"
    if remote_timeout_s <= warmup_s + duration_s:
        return False, "[power] remote_timeout_s must exceed warmup_s + duration_s"
    if remote_timeout_kill_after_s <= 0 or post_measurement_wait_s < 0:
        return False, "[power] remote_timeout_kill_after_s must be positive and post_measurement_wait_s non-negative"

    command = _host_command(campaign, job, remote_toml)
    log_dir = Path(job_value(campaign, campaign["host_config"], "remote_log_root", "ubench_logs", job))
    remote_stdout_path = log_dir / f"{job['job_id']}.power.host.out"
    remote_stderr_path = log_dir / f"{job['job_id']}.power.host.err"
    kernel_log_path = csv_path.with_suffix(".dmesg.log")
    remote_stdout = str(scalar(power, "remote_stdout", remote_stdout_path))
    remote_stderr = str(scalar(power, "remote_stderr", remote_stderr_path))
    # This is a remote failsafe in case the controller process or SSH session
    # disappears. The normal path still sends TERM immediately after sampling.
    detached_command = " ".join(
        [
            "exec timeout",
            "-k",
            shlex.quote(f"{remote_timeout_kill_after_s}s"),
            shlex.quote(f"{remote_timeout_s}s"),
            "sh -c",
            shlex.quote(command),
        ]
    )
    launch = (
        f"mkdir -p {shlex.quote(str(Path(remote_stdout).parent))} {shlex.quote(str(Path(remote_stderr).parent))}; "
        f"nohup sh -c {shlex.quote(detached_command)} "
        f">{shlex.quote(remote_stdout)} 2>{shlex.quote(remote_stderr)} </dev/null & echo $!"
    )
    kernel_before = ""
    kernel_before_ok = not capture_kernel_log
    kernel_snapshot_warning = ""
    kernel_event_count = 0
    if capture_kernel_log and not dry_run:
        snapshot_ok, snapshot = run_remote(campaign, kernel_log_command, timeout=30)
        if snapshot_ok:
            kernel_before = snapshot
            kernel_before_ok = True
        else:
            kernel_snapshot_warning = f"kernel pre-snapshot failed: {snapshot}"

    ok, ssh_cmd = remote_command(campaign, launch, dry_run=dry_run)
    if not ok:
        return False, str(ssh_cmd)
    ok, message = run_command(ssh_cmd, timeout=30, stdout_path=stdout_log, stderr_path=stderr_log, dry_run=dry_run)
    if dry_run:
        if capture_kernel_log:
            print(f"[DRY-RUN] snapshot '{kernel_log_command}' before/after workload; write filtered events to {kernel_log_path}")
        print(
            f"[DRY-RUN] warm up {warmup_s}s; sample power for {duration_s}s every {interval_s}s; "
            f"wait {post_measurement_wait_s}s for remote timeout cleanup; write {csv_path}"
        )
        return True, "dry-run"
    if not ok:
        return False, f"remote launch failed: {message}"

    try:
        pid_text = stdout_log.read_text(encoding="utf-8").strip().splitlines()
        pid = pid_text[-1].strip() if pid_text else ""
    except OSError as exc:
        return False, f"could not read remote PID: {exc}"
    if not pid.isdigit():
        return False, f"remote launch returned invalid PID: {pid!r}"

    samples = []
    error = ""
    measurement_completed = False
    try:
        if warmup_s:
            time.sleep(warmup_s)
        alive, alive_msg = run_remote(campaign, f"kill -0 {pid}", timeout=10)
        if not alive:
            host_stdout = _log_tail(campaign, remote_stdout)
            host_stderr = _log_tail(campaign, remote_stderr)
            log_detail = ""
            if host_stdout:
                log_detail += f"\nHOST STDOUT:\n{host_stdout}"
            if host_stderr:
                log_detail += f"\nHOST STDERR:\n{host_stderr}"
            log_detail += f"\nhost_stdout={remote_stdout}\nhost_stderr={remote_stderr}"
            return False, f"workload exited during warm-up: {alive_msg}{log_detail}"

        poweradvantage = _load_poweradvantage(power)
        meter = poweradvantage(str(scalar(power, "board", "VCK190")), str(scalar(power, "module", "SC")))
        started = time.monotonic()
        while time.monotonic() - started < duration_s:
            sample_started = time.monotonic()
            with redirect_stdout(io.StringIO()):
                values = meter.printpower()
            if not isinstance(values, list) or len(values) != len(columns):
                error = f"power meter returned {len(values) if isinstance(values, list) else type(values).__name__}; expected {len(columns)} values"
                break
            samples.append([datetime.now().isoformat(timespec="milliseconds"), sample_started - started, *values])
            remaining = interval_s - (time.monotonic() - sample_started)
            if remaining > 0:
                time.sleep(remaining)
        if not error:
            alive, alive_msg = run_remote(campaign, f"kill -0 {pid}", timeout=10)
            if not alive:
                error = f"workload exited before power sampling completed: {alive_msg}"
            else:
                measurement_completed = True
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        stop = f"kill -TERM {pid} 2>/dev/null; for i in 1 2 3 4 5; do kill -0 {pid} 2>/dev/null || exit 0; sleep 1; done; kill -KILL {pid} 2>/dev/null; exit 0"
        if measurement_completed:
            # Match the established workflow: allow the remote timeout to end
            # the workload, then leave time for XRT/device cleanup.
            if post_measurement_wait_s:
                time.sleep(post_measurement_wait_s)
            alive, alive_msg = run_remote(campaign, f"kill -0 {pid}", timeout=10)
            if alive:
                run_remote(campaign, stop, timeout=stop_timeout_s)
                error = f"remote workload remained alive {post_measurement_wait_s}s after sampling; forced cleanup"
        else:
            # Early startup/sampling errors should not wait for the failsafe.
            run_remote(campaign, stop, timeout=stop_timeout_s)
        if capture_kernel_log:
            snapshot_ok, kernel_after = run_remote(campaign, kernel_log_command, timeout=30)
            if snapshot_ok and kernel_before_ok:
                try:
                    events = _filtered_kernel_lines(kernel_before, kernel_after, kernel_log_patterns)
                    kernel_log_path.parent.mkdir(parents=True, exist_ok=True)
                    kernel_log_path.write_text("\n".join(events) + ("\n" if events else ""), encoding="utf-8")
                    kernel_event_count = len(events)
                except (OSError, re.error) as exc:
                    kernel_snapshot_warning = f"kernel log processing failed: {type(exc).__name__}: {exc}"
            elif not snapshot_ok:
                kernel_snapshot_warning = f"kernel post-snapshot failed: {kernel_after}"

    if samples:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "elapsed_s", *columns])
            writer.writerows(samples)
    if error:
        return False, f"{error}; samples={len(samples)}; csv={csv_path if samples else 'not written'}"
    if not samples:
        return False, "no power samples collected"
    kernel_detail = ""
    if capture_kernel_log:
        kernel_detail = f", kernel_events={kernel_event_count}, kernel_log={kernel_log_path}"
    if kernel_snapshot_warning:
        kernel_detail += f", warning={kernel_snapshot_warning}"
    return True, (
        f"samples={len(samples)}, csv={csv_path}{kernel_detail}, "
        f"remote_timeout={remote_timeout_s}s, post_measurement_wait={post_measurement_wait_s}s"
    )
