from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

from campaign import build_jobs
from common import campaign_path, format_float, sanitize_token


STATE_FIELDS = [
    "job_id",
    "status",
    "datetime",
    "trace_datetime",
    "kernel",
    "input_profile",
    "voltage_set",
    "frequency_mhz",
    "kernel_id",
    "compute_repeat",
    "seed",
    "host_toml_local",
    "host_toml_remote",
    "stdout_log",
    "stderr_log",
    "timestamp_created",
    "timestamp_start",
    "timestamp_end",
    "details",
]

TERMINAL_STATUSES = {"completed", "failed", "crashed", "blocked"}


def state_path(campaign: Dict[str, Any]) -> Path:
    paths = campaign.get("paths", {})
    return campaign_path(campaign, paths.get("state_csv"), "campaign_state.csv")


def work_dir(campaign: Dict[str, Any], job: Dict[str, str] | None = None) -> Path:
    paths = campaign.get("paths", {})
    return campaign_path(campaign, paths.get("work_dir"), "campaign_runs", job)


def job_artifact_dir(campaign: Dict[str, Any], job: Dict[str, str]) -> Path:
    return (
        work_dir(campaign, job)
        / f"f{sanitize_token(format_float(job['frequency_mhz']))}"
        / f"k{sanitize_token(job['kernel_id'])}"
        / f"cr{sanitize_token(job['compute_repeat'])}"
        / f"inp{sanitize_token(job.get('input_profile', ''))}"
        / sanitize_token(job["voltage_set"])
        / f"s{sanitize_token(job['seed'])}"
    )


def read_state(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def write_state(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=STATE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def update_row(rows: List[Dict[str, str]], job_id: str, **updates: str) -> None:
    for row in rows:
        if row["job_id"] == job_id:
            row.update(updates)
            return
    raise KeyError(f"Unknown job_id {job_id}")


def init_state(campaign: Dict[str, Any], force: bool = False) -> Path:
    path = state_path(campaign)
    if path.exists() and not force:
        print(f"[INFO] State already exists: {path}")
        return path
    rows = build_jobs(campaign)
    write_state(path, rows)
    print(f"[OK] Initialized {len(rows)} jobs in {path}")
    return path


def print_status(campaign: Dict[str, Any]) -> None:
    path = state_path(campaign)
    rows = read_state(path)
    if not rows:
        print(f"[INFO] No state found at {path}. Run init first.")
        return
    counts: Dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print(f"State: {path}")
    for status in sorted(counts):
        print(f"  {status}: {counts[status]}")
    active = [row for row in rows if row["status"] not in TERMINAL_STATUSES]
    if active:
        print("Next jobs:")
        for row in active[:5]:
            print(f"  {row['job_id']} [{row['status']}]")
