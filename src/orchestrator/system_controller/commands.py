from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import shlex
import subprocess
from typing import Any, Dict, List, Tuple

from common import require_section, scalar, timing_scalar


def resolve_versal_host(campaign: Dict[str, Any], dry_run: bool = False) -> Tuple[bool, str]:
    versal = require_section(campaign, "versal")
    host = str(scalar(versal, "host", ""))
    if host == "MAIN_IP" and not dry_run:
        return False, "Set [versal].host to MAIN's IP address in the campaign TOML."
    if host and host != "auto":
        return True, host

    command = versal.get("resolve_command")
    if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
        return False, "[versal].host is 'auto', so resolve_command must be an array of strings"

    if dry_run:
        print("[DRY-RUN] resolve Versal host with", " ".join(shlex.quote(part) for part in command))
        return True, "AUTO_RESOLVED_HOST"

    ok, output = run_command(command, timeout=int(timing_scalar(campaign, versal, "resolve_timeout_s", 60)))
    if not ok:
        return False, output

    resolved = output.split()[0] if output.split() else ""
    if not resolved:
        return False, "resolve_command produced no host/IP"
    return True, resolved


def ssh_base(versal: Dict[str, Any], host: str) -> List[str]:
    cmd = ["ssh"]
    key = scalar(versal, "ssh_key")
    if key:
        cmd.extend(["-i", str(key)])
    port = scalar(versal, "ssh_port")
    if port:
        cmd.extend(["-p", str(port)])
    cmd.append(f"{versal['user']}@{host}")
    return cmd


def run_command(
    cmd: List[str],
    *,
    timeout: int,
    stdout_path: Path | None = None,
    stderr_path: Path | None = None,
    dry_run: bool = False,
    input_text: str | None = None,
) -> Tuple[bool, str]:
    if dry_run:
        print("[DRY-RUN]", " ".join(shlex.quote(part) for part in cmd))
        return True, "dry-run"

    try:
        if stdout_path or stderr_path:
            with ExitStack() as stack:
                if stdout_path:
                    stdout_path.parent.mkdir(parents=True, exist_ok=True)
                    out_fh = stack.enter_context(stdout_path.open("w"))
                else:
                    out_fh = subprocess.DEVNULL
                if stderr_path:
                    stderr_path.parent.mkdir(parents=True, exist_ok=True)
                    err_fh = stack.enter_context(stderr_path.open("w"))
                else:
                    err_fh = subprocess.DEVNULL
                result = subprocess.run(cmd, input=input_text, text=True, stdout=out_fh, stderr=err_fh, timeout=timeout)
            return result.returncode == 0, f"exit={result.returncode}"

        result = subprocess.run(cmd, input=input_text, capture_output=True, text=True, timeout=timeout)
        if result.returncode == 0:
            return True, result.stdout.strip()
        return False, f"exit={result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout}s"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def remote_command(campaign: Dict[str, Any], command: str, *, dry_run: bool = False) -> Tuple[bool, List[str] | str]:
    versal = require_section(campaign, "versal")
    ok, host_or_error = resolve_versal_host(campaign, dry_run=dry_run)
    if not ok:
        return False, host_or_error
    return True, ssh_base(versal, host_or_error) + [command]


def run_remote(
    campaign: Dict[str, Any], command: str, *, timeout: int, dry_run: bool = False, input_text: str | None = None
) -> Tuple[bool, str]:
    ok, cmd_or_error = remote_command(campaign, command, dry_run=dry_run)
    if not ok:
        return False, str(cmd_or_error)
    return run_command(cmd_or_error, timeout=timeout, dry_run=dry_run, input_text=input_text)
