from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

from campaign import voltage_sets
from commands import run_command
from common import list_value, scalar, timestamp, timing_scalar
from hardware import set_voltage_rails
from host import run_inter_experiment_reset


def safety_config(campaign: Dict[str, Any]) -> Dict[str, Any]:
    return campaign.get("safety", {})


def safety_group(row: Dict[str, str], fields: List[str]) -> Tuple[str, ...]:
    return tuple(row.get(field, "") for field in fields)


def is_crash_failure(step_name: str, detail: str) -> bool:
    if step_name not in {"frequency", "host"}:
        return False
    crash_markers = [
        "timeout after",
        "exit=124",
        "exit=255",
        "Connection reset",
        "Connection refused",
        "Connection timed out",
        "No route to host",
        "Broken pipe",
    ]
    return any(marker in detail for marker in crash_markers)


def block_remaining_group_jobs(rows: List[Dict[str, str]], failed_job: Dict[str, str], campaign: Dict[str, Any]) -> int:
    safety = safety_config(campaign)
    if not bool(scalar(safety, "stop_after_crash", True)):
        return 0

    fields = list_value(
        safety,
        "stop_group_fields",
        ["kernel", "input_profile", "frequency_mhz", "kernel_id", "compute_repeat", "seed"],
    )
    group = safety_group(failed_job, fields)
    ordered_voltage_sets = [item["name"] for item in voltage_sets(campaign)]
    failed_voltage_index = ordered_voltage_sets.index(failed_job["voltage_set"])
    lower_voltage_sets = set(ordered_voltage_sets[failed_voltage_index + 1 :])
    blocked = 0
    for row in rows:
        if row["status"] != "pending":
            continue
        if safety_group(row, fields) != group:
            continue
        if row["voltage_set"] not in lower_voltage_sets:
            continue
        row["status"] = "blocked"
        row["timestamp_end"] = timestamp()
        row["details"] = f"blocked after crash at {failed_job['voltage_set']}"
        blocked += 1
    return blocked


def block_jobs_below_existing_crashes(rows: List[Dict[str, str]], campaign: Dict[str, Any]) -> int:
    blocked = 0
    for row in rows:
        if row["status"] == "crashed":
            blocked += block_remaining_group_jobs(rows, row, campaign)
    return blocked


def recover_after_crash(
    campaign: Dict[str, Any],
    reset_stdout_log,
    reset_stderr_log,
    dry_run: bool,
) -> Tuple[bool, str]:
    safety = safety_config(campaign)
    messages = []

    recovery_rails = safety.get("recovery_rails")
    if isinstance(recovery_rails, dict) and recovery_rails:
        ok, msg = set_voltage_rails(campaign, recovery_rails, dry_run)
        messages.append("recovery_rails:\n" + msg)
        if not ok:
            return False, "\n".join(messages)

    for idx, command in enumerate(safety.get("recovery_commands", [])):
        if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
            return False, "safety.recovery_commands entries must be arrays of strings"
        ok, msg = run_command(command, timeout=int(timing_scalar(campaign, safety, "recovery_command_timeout_s", 300)), dry_run=dry_run)
        messages.append(f"recovery_command[{idx}]: {msg}")
        if not ok:
            return False, "\n".join(messages)

    if bool(scalar(safety, "recovery_run_inter_experiment_reset", False)):
        ok, msg = run_inter_experiment_reset(campaign, reset_stdout_log, reset_stderr_log, dry_run)
        messages.append(f"recovery_dummy_reset: {msg}")
        if not ok:
            return False, "\n".join(messages)

    sleep_s = float(timing_scalar(campaign, safety, "recovery_sleep_s", 0))
    if sleep_s > 0:
        messages.append(f"recovery_sleep_s={sleep_s}")
        if not dry_run:
            time.sleep(sleep_s)

    return True, "\n".join(messages) if messages else "no recovery configured"
