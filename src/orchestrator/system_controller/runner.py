from __future__ import annotations

import time
from typing import Any, Dict

from common import filesystem_timestamp, scalar, timestamp, timing_scalar
# from hardware import set_frequency, set_voltages
from hardware import set_frequency, set_voltages, set_frequency_vek280
from host import prepare_host_toml, run_host, run_inter_experiment_reset
from power import run_power_measurement
from progress import tqdm
from safety import block_jobs_below_existing_crashes, block_remaining_group_jobs, is_crash_failure, recover_after_crash
from campaign import build_jobs
from state import init_state, job_artifact_dir, read_state, state_path, update_row, write_state


def requeue_interrupted_running_jobs(rows: list[Dict[str, str]]) -> int:
    requeued = 0
    for job in rows:
        if job["status"] != "running":
            continue

        job.update(
            status="pending",
            host_toml_local="",
            host_toml_remote="",
            stdout_log="",
            stderr_log="",
            timestamp_start="",
            timestamp_end="",
            details="",
        )
        requeued += 1
    return requeued


def process_jobs(campaign: Dict[str, Any], *, limit: int, retry_failed: bool, dry_run: bool, power_mode: bool = False, board_id) -> None:
    path = state_path(campaign)
    if dry_run and not path.exists():
        rows = build_jobs(campaign)
        print(f"[DRY-RUN] Would initialize {len(rows)} jobs in {path}")
    else:
        path = init_state(campaign)
        rows = read_state(path)
    if not dry_run:
        interrupted = requeue_interrupted_running_jobs(rows)
        blocked = block_jobs_below_existing_crashes(rows, campaign)
        if interrupted or blocked:
            write_state(path, rows)
        if interrupted:
            print(f"[INFO] Re-queued {interrupted} interrupted running job(s) before resuming.")
        if blocked:
            print(f"[INFO] Blocked {blocked} pending job(s) below previously observed crash boundaries.")

    wanted = {"pending"}
    if retry_failed:
        wanted.add("failed")

    candidates = [row for row in rows if row["status"] in wanted]
    if limit > 0:
        candidates = candidates[:limit]
    if not candidates:
        print("[INFO] No jobs to run.")
        return

    progress = tqdm(candidates, total=len(candidates), desc="Experiments", unit="job")
    for idx, job in enumerate(progress):
        if job["status"] not in wanted:
            continue
        tqdm.write(f"[JOB] {job['job_id']}")
        # A failed transfer must leave the job pending and the rails untouched.
        ok, local_toml, remote_toml, msg = prepare_host_toml(campaign, job, dry_run, power_mode=power_mode)
        if not ok:
            raise SystemExit(f"Could not send job configuration to MAIN: {msg}")
        started = timestamp()
        artifact_dir = job_artifact_dir(campaign, job)
        log_stamp = filesystem_timestamp()
        stdout_log = artifact_dir / f"{log_stamp}.out"
        stderr_log = artifact_dir / f"{log_stamp}.err"
        if not dry_run:
            update_row(
                rows,
                job["job_id"],
                status="running",
                timestamp_start=started,
                timestamp_end="",
                stdout_log=str(stdout_log),
                stderr_log=str(stderr_log),
                details="",
            )
            write_state(path, rows)

        if board_id == "vck190":
            steps = [
                ("voltage", lambda: set_voltages(campaign, job, dry_run)),
                ("frequency", lambda: set_frequency(campaign, job, dry_run)),
            ]
        elif board_id == "vek280":
            steps = [
                ("voltage", lambda: set_voltages(campaign, job, dry_run)),
                ("frequency", lambda: set_frequency_vek280(campaign, job, dry_run)),
            ]
        else:
            print("[ERROR] Board type not supported")
        
        failed_step = ""
        detail = ""
        for step_name, step_fn in steps:
            ok, msg = step_fn()
            if not ok:
                failed_step = step_name
                detail = msg
                break

        host_elapsed_s = None
        if not failed_step:
            host_started = time.monotonic()
            if power_mode:
                power_csv = artifact_dir / f"{log_stamp}.power.csv"
                ok, msg = run_power_measurement(
                    campaign, job, remote_toml, power_csv, stdout_log, stderr_log, dry_run
                )
            else:
                ok, msg = run_host(campaign, job, remote_toml, stdout_log, stderr_log, dry_run)
            host_elapsed_s = time.monotonic() - host_started
            if not ok:
                failed_step = "host"
                detail = msg
            elif msg not in {"exit=0", "dry-run"}:
                detail = f"host: {msg}"

        final_status = "completed"
        if failed_step:
            final_status = "crashed" if is_crash_failure(failed_step, detail) else "failed"
        final_detail = detail if not failed_step and detail else "ok" if not failed_step else f"{failed_step}: {detail}"
        elapsed_detail = f", exec_time={host_elapsed_s:.1f}s" if host_elapsed_s is not None else ""
        tqdm.write(f"  -> {final_status}{elapsed_detail}: {final_detail}")
        if host_elapsed_s is not None and hasattr(progress, "set_postfix"):
            progress.set_postfix(last_exec=f"{host_elapsed_s:.1f}s")
        crash_recovered = False

        if not dry_run:
            if final_status == "crashed":
                recovery_stamp = filesystem_timestamp()
                recovery_stdout = artifact_dir / f"{recovery_stamp}.recovery_reset.out"
                recovery_stderr = artifact_dir / f"{recovery_stamp}.recovery_reset.err"
                blocked = block_remaining_group_jobs(rows, job, campaign)
                if blocked:
                    final_detail += f"\nblocked_remaining_group_jobs={blocked}"
                recovered, recovery_detail = recover_after_crash(campaign, recovery_stdout, recovery_stderr, dry_run)
                final_detail += f"\nrecovery: {recovery_detail}"
                crash_recovered = recovered
                if recovered:
                    tqdm.write("  -> recovery passed; continuing exploration")
                else:
                    final_detail += "\nrecovery_failed=true"
            update_row(
                rows,
                job["job_id"],
                status=final_status,
                timestamp_end=timestamp(),
                host_toml_local=local_toml,
                host_toml_remote=remote_toml,
                stdout_log=str(stdout_log),
                stderr_log=str(stderr_log),
                details=final_detail,
            )
            write_state(path, rows)
            if (
                final_status == "crashed"
                and not crash_recovered
                and bool(scalar(campaign.get("safety", {}), "pause_after_crash", True))
            ):
                print("[INFO] Pausing after crash. Reboot/recover the Versal, update [versal].host if needed, then run again.")
                break

        has_next_job = idx < len(candidates) - 1
        reset = campaign.get("inter_experiment_reset", {})
        if has_next_job and not crash_recovered and bool(scalar(reset, "enabled", False)):
            reset_stamp = filesystem_timestamp()
            reset_stdout = artifact_dir / f"{reset_stamp}.reset.out"
            reset_stderr = artifact_dir / f"{reset_stamp}.reset.err"
            ok, msg = run_inter_experiment_reset(campaign, reset_stdout, reset_stderr, dry_run)
            tqdm.write(f"  -> inter-experiment reset: {msg}")
            if not ok:
                reset_detail = f"{final_detail}\ninter_experiment_reset: {msg}"
                if not dry_run:
                    update_row(rows, job["job_id"], details=reset_detail)
                    write_state(path, rows)
                if power_mode:
                    recovery_stamp = filesystem_timestamp()
                    recovery_stdout = artifact_dir / f"{recovery_stamp}.reset_recovery.out"
                    recovery_stderr = artifact_dir / f"{recovery_stamp}.reset_recovery.err"
                    recovered, recovery_detail = recover_after_crash(
                        campaign, recovery_stdout, recovery_stderr, dry_run
                    )
                    reset_detail += f"\nreset_recovery: {recovery_detail}"
                    tqdm.write(f"  -> reset recovery: {recovery_detail}")
                    if not dry_run:
                        update_row(rows, job["job_id"], details=reset_detail)
                        write_state(path, rows)
                    if recovered:
                        tqdm.write("  -> reset recovery passed; continuing to next configuration")
                    else:
                        print("[INFO] Pausing because inter-experiment reset and automatic recovery failed.")
                        break
                else:
                    print("[INFO] Pausing because inter-experiment reset failed.")
                    break

        delay_s = float(timing_scalar(campaign, reset, "delay_s", 0, "inter_experiment_reset_delay_s"))
        if has_next_job and delay_s > 0:
            tqdm.write(f"  -> inter-experiment delay: {delay_s}s")
            if not dry_run:
                time.sleep(delay_s)
