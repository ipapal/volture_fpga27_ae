#!/usr/bin/env python3
"""System-controller experiment orchestrator for Versal ubenchmarks.

The orchestrator runs on the system controller.  For each job it:
  1. saves the host TOML locally and sends it to MAIN over SSH,
  2. sets SC voltage rails,
  3. sets the requested Versal frequency through SSH,
  4. launches the Versal host executable with that TOML.

Campaigns are described by TOML files. See vck190_int16.toml.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from campaign import load_campaign
from report import print_voltage_report
from runner import process_jobs
from state import init_state, print_status, state_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Versal ubenchmark experiment campaigns from the system controller.")
    parser.add_argument(
        "command",
        choices=["init", "run", "status", "retry-failed", "report", "clean",
                 "power-init", "power-run", "power-status", "power-retry-failed", "power-clean"],
    )
    parser.add_argument("campaign", help="Path to campaign TOML.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of jobs to process in this invocation.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands and update no hardware/state.")
    parser.add_argument("--force-init", action="store_true", help="Recreate the state CSV even if it already exists.")
    parser.add_argument("--board", choices=["vck190", "vek280"], help="Override the campaign's [versal].board")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    campaign = load_campaign(Path(args.campaign).resolve())
    board = args.board or campaign["versal"].get("board", "vck190")
    if board not in {"vck190", "vek280"}:
        raise SystemExit(f"Unsupported [versal].board: {board}")

    power_mode = args.command.startswith("power-")
    if power_mode:
        paths = dict(campaign.get("paths", {}))
        paths["state_csv"] = paths.get("power_state_csv", "campaign_power_state.csv")
        campaign["paths"] = paths
        power = campaign.get("power", {})
        if str(power.get("board", "VCK190")).lower() != board:
            raise SystemExit("The power configuration and campaign must target the same board.")
        campaign["_job_selection"] = {
            "input_profile_policy": power.get("input_profile_policy", "first"),
        }
        if "input_profiles" in power:
            campaign["_job_selection"]["input_profiles"] = power["input_profiles"]

    if args.command in {"init", "power-init"}:
        init_state(campaign, force=args.force_init)
    elif args.command in {"status", "power-status"}:
        print_status(campaign)
    elif args.command in {"run", "power-run", "retry-failed", "power-retry-failed"}:
        process_jobs(campaign, limit=args.limit, retry_failed=args.command.endswith("retry-failed"),
                     dry_run=args.dry_run, power_mode=power_mode, board_id=board)
    elif args.command in {"clean", "power-clean"}:
        path = state_path(campaign)
        if path.parent.resolve() != Path(campaign["_campaign_dir"]) / "state" or path.suffix != ".csv":
            raise SystemExit(f"Only campaign CSV files under state/ can be cleaned: {path}")
        if not args.dry_run:
            path.unlink(missing_ok=True)
            print(f"Cleared campaign progress: {path}")
    elif args.command == "report":
        print_voltage_report(campaign)
    else:
        raise AssertionError(args.command)
    return 0


if __name__ == "__main__":
    sys.exit(main())
