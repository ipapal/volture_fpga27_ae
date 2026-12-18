from __future__ import annotations

import shlex
import time
from typing import Any, Dict, Tuple

from campaign import voltage_sets
from commands import run_command, run_remote
from common import format_float, require_section, scalar, timing_scalar


def set_voltage_rails(campaign: Dict[str, Any], rails: Dict[str, Any], dry_run: bool) -> Tuple[bool, str]:
    sc = require_section(campaign, "system_controller")
    sc_app = str(scalar(sc, "sc_app", "sc_app"))
    timeout_s = int(timing_scalar(campaign, sc, "voltage_timeout_s", 30))
    messages = []
    for rail, value in rails.items():
        cmd = [sc_app, "-c", "setvoltage", "-t", str(rail), "-v", str(value)]
        ok, msg = run_command(cmd, timeout=timeout_s, dry_run=dry_run)
        messages.append(f"{rail}={value}: {msg}")
        if not ok:
            return False, "\n".join(messages)
    return True, "\n".join(messages)


def set_voltages(campaign: Dict[str, Any], job: Dict[str, str], dry_run: bool) -> Tuple[bool, str]:
    selected = next(v for v in voltage_sets(campaign) if v["name"] == job["voltage_set"])
    ok, msg = set_voltage_rails(campaign, selected["rails"], dry_run)
    if not ok:
        return ok, msg

    sc = require_section(campaign, "system_controller")
    settle_s = float(timing_scalar(campaign, sc, "voltage_settle_s", 0))
    if settle_s > 0 and not dry_run:
        time.sleep(settle_s)
    return True, msg


def set_frequency(campaign: Dict[str, Any], job: Dict[str, str], dry_run: bool) -> Tuple[bool, str]:
    versal = require_section(campaign, "versal")
    freq_arg = f"{format_float(job['frequency_mhz'])}M"
    command = f"xbutil advanced --aie-clock --set {shlex.quote(freq_arg)}"
    # command = f"xrt-smi advanced --aie-clock --set {shlex.quote(freq_arg)}"
    ok, msg = run_remote(campaign, command, timeout=int(timing_scalar(campaign, versal, "frequency_timeout_s", 60)), dry_run=dry_run)
    settle_s = float(timing_scalar(campaign, versal, "frequency_settle_s", 0))
    if ok and settle_s > 0 and not dry_run:
        time.sleep(settle_s)
    return ok, msg


def set_frequency_vek280(campaign: Dict[str, Any], job: Dict[str, str], dry_run: bool) -> Tuple[bool, str]:
    versal = require_section(campaign, "versal")
    freq_arg = f"{format_float(job['frequency_mhz'])}M"
    # command = f"xbutil advanced --aie-clock --set {shlex.quote(freq_arg)}"
    command = f"xrt-smi advanced --aie-clock --set {shlex.quote(freq_arg)}"
    ok, msg = run_remote(campaign, command, timeout=int(timing_scalar(campaign, versal, "frequency_timeout_s", 60)), dry_run=dry_run)
    settle_s = float(timing_scalar(campaign, versal, "frequency_settle_s", 0))
    if ok and settle_s > 0 and not dry_run:
        time.sleep(settle_s)
    return ok, msg
