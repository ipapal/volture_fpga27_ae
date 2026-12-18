from __future__ import annotations

from pathlib import Path
import shlex
from typing import Any, Dict, Tuple

from campaign import load_input_data
from commands import remote_command, run_command, run_remote
from common import campaign_path, expand_campaign_value, list_value, require_section, scalar, timing_scalar


def remote_timeout_command(command: str, timeout_s: int, kill_after_s: int) -> str:
    marker = f"/tmp/orchestrator_host_timeout_$$"
    return (
        f"( rm -f {marker}; "
        f"( {command} ) & host_pid=$!; "
        f"( sleep {timeout_s}; touch {marker}; kill -TERM \"$host_pid\" 2>/dev/null; "
        f"sleep {kill_after_s}; kill -KILL \"$host_pid\" 2>/dev/null ) "
        f"</dev/null >/dev/null 2>&1 & watchdog_pid=$!; "
        f"wait \"$host_pid\"; host_status=$?; "
        f"kill \"$watchdog_pid\" 2>/dev/null; wait \"$watchdog_pid\" 2>/dev/null; "
        f"if [ -f {marker} ]; then rm -f {marker}; exit 124; fi; "
        f"rm -f {marker}; exit \"$host_status\" )"
    )


def exit_code(message: str) -> int | None:
    if not message.startswith("exit="):
        return None
    raw_code = message.splitlines()[0].removeprefix("exit=")
    try:
        return int(raw_code)
    except ValueError:
        return None


def toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(item) for item in value) + "]"
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def emit_section(lines: list[str], name: str, values: Dict[str, Any]) -> None:
    lines.append("")
    lines.append(f"[{name}]")
    for key, value in values.items():
        lines.append(f"{key} = {toml_value(value)}")


def job_value(campaign: Dict[str, Any], section: Dict[str, Any], key: str, default: Any, job: Dict[str, str]) -> Any:
    return expand_campaign_value(campaign, scalar(section, key, default), job)


def input_values(campaign: Dict[str, Any], job: Dict[str, str]) -> Dict[str, Any] | None:
    config = load_input_data(campaign)
    if config is None:
        return None

    profile_name = str(job.get("input_profile") or scalar(campaign.get("input_data", {}), "default_profile", scalar(config, "default_profile", "default")))
    profiles = config.get("profiles", {})
    if not isinstance(profiles, dict) or profile_name not in profiles:
        raise ValueError(f"Input-data profile '{profile_name}' is not defined")
    profile = profiles[profile_name]
    if not isinstance(profile, dict):
        raise ValueError(f"Input-data profile '{profile_name}' must be a table")

    return expand_campaign_value(campaign, profile, job)


def render_host_toml(campaign: Dict[str, Any], job: Dict[str, str], *, power_mode: bool = False) -> str:
    host = require_section(campaign, "host_config")
    versal = require_section(campaign, "versal")
    output_root = str(job_value(campaign, host, "output_root", "ubench_output", job))
    job_output_dir = str(Path(output_root) / job["job_id"])
    log_root = str(job_value(campaign, host, "remote_log_root", "ubench_logs", job))
    xclbin = str(job_value(campaign, host, "xclbin", scalar(versal, "xclbin", "a.xclbin"), job))

    lines = [
        f'name = "{job["job_id"]}"',
        f'xclbin = "{xclbin}"',
    ]
    run_values = {
        "host_batches": int(scalar(host, "host_batches", 1)),
        "pl_iters": int(scalar(host, "pl_iters", 1)),
        "seed": int(job["seed"]),
    }
    if power_mode:
        power = campaign.get("power", {})
        run_values["free_run"] = bool(scalar(power, "free_run", True))
    emit_section(
        lines,
        "run",
        run_values,
    )
    emit_section(lines, "ubenchmark", {"kernel_id": int(job["kernel_id"]), "compute_repeat": int(job["compute_repeat"])})
    selected_input = input_values(campaign, job)
    if selected_input is not None:
        emit_section(lines, "input", selected_input)
    output_values = {
        "mode": scalar(campaign.get("power", {}), "output_mode", "none") if power_mode else scalar(host, "output_mode", "verify"),
        "directory": job_output_dir,
        "save_reference": False if power_mode else bool(scalar(host, "save_reference", True)),
        "save_inputs": False if power_mode else bool(scalar(host, "save_inputs", True)),
        "async_capture": False if power_mode else bool(scalar(host, "async_capture", True)),
        "compression": scalar(host, "compression", "none"),
        "compression_level": int(scalar(host, "compression_level", 1)),
    }
    if "ring_slots" in host:
        output_values["ring_slots"] = int(host["ring_slots"])
    elif "buffer_count" in host:
        output_values["ring_slots"] = int(host["buffer_count"])
    emit_section(lines, "output", output_values)
    emit_section(
        lines,
        "aie_perf",
        {
            "enabled": False if power_mode else bool(scalar(host, "aie_perf_enabled", False)),
            "output_mode": scalar(host, "aie_perf_output_mode", "detailed"),
            "csv": str(Path(log_root) / f"{job['job_id']}_aie_core_utilization.csv"),
            "interval_us": int(scalar(host, "aie_perf_interval_us", 0)),
            "freq_mhz": float(job["frequency_mhz"]),
            "tiles": list_value(host, "aie_perf_tiles", []),
        },
    )
    aie_error_values = {
        "enabled": False if power_mode else bool(scalar(host, "aie_errors_enabled", True)),
        "interval_us": int(scalar(host, "aie_errors_interval_us", 1000)),
    }
    aie_errors_root = str(scalar(host, "aie_errors_root", "log")).lower()
    aie_errors_dir = Path(job_output_dir) if aie_errors_root in {"output", "output_dir", "capture"} else Path(log_root)
    aie_error_values["csv"] = str(aie_errors_dir / f"{job['job_id']}_aie_runtime_errors.csv")
    if "aie_errors_final_csv" in host:
        final_csv = str(scalar(host, "aie_errors_final_csv"))
        if not Path(final_csv).is_absolute():
            final_csv = str(aie_errors_dir / f"{job['job_id']}_{final_csv}")
        aie_error_values["final_csv"] = final_csv

    optional_aie_error_fields = {
        "busy_poll": "aie_errors_busy_poll",
        "print_immediate": "aie_errors_print_immediate",
        "fail_on_error": "aie_errors_fail_on_error",
        "dump_final": "aie_errors_dump_final",
    }
    for output_key, host_key in optional_aie_error_fields.items():
        if host_key in host:
            aie_error_values[output_key] = host[host_key]
    emit_section(lines, "aie_errors", aie_error_values)
    return "\n".join(lines) + "\n"


def prepare_host_toml(
    campaign: Dict[str, Any], job: Dict[str, str], dry_run: bool, *, power_mode: bool = False
) -> Tuple[bool, str, str, str]:
    versal = require_section(campaign, "versal")
    local_dir = campaign_path(campaign, versal.get("generated_config_dir"), "generated_toml", job)
    work_dir = Path(job_value(campaign, versal, "remote_work_dir", ".", job))
    remote_dir = Path(job_value(campaign, versal, "remote_config_dir", "generated_toml", job))
    suffix = ".power" if power_mode else ""
    filename = f"{job['job_id']}{suffix}.toml"
    local = local_dir / filename
    remote = remote_dir / filename
    content = render_host_toml(campaign, job, power_mode=power_mode)
    if dry_run:
        print("[DRY-RUN] send host TOML from SC", local, "to MAIN", remote)
    else:
        local_dir.mkdir(parents=True, exist_ok=True)
        local.write_text(content, encoding="utf-8")

    # Check the deployment before changing the voltage. Publish only a complete TOML.
    host = require_section(campaign, "host_config")
    exe = str(job_value(campaign, versal, "host_exe", "./host.exe", job))
    xclbin = str(job_value(campaign, host, "xclbin", scalar(versal, "xclbin", "a.xclbin"), job))
    output = str(job_value(campaign, host, "remote_log_root" if power_mode else "output_root", ".", job))
    command = (
        f"set -e; cd {shlex.quote(str(work_dir))}; "
        f"test -x {shlex.quote(exe)} || {{ echo 'Missing host executable' >&2; exit 1; }}; "
        f"test -r {shlex.quote(xclbin)} || {{ echo 'Missing XCLBIN' >&2; exit 1; }}; "
        f"mkdir -p {shlex.quote(str(remote_dir))} {shlex.quote(output)}; "
        f"test -w {shlex.quote(output)} || {{ echo 'Output directory is not writable' >&2; exit 1; }}; "
        f"tmp=$(mktemp {shlex.quote(str(remote_dir / '.job.XXXXXX'))}); "
        "trap 'rm -f \"$tmp\"' EXIT; "
        f'cat > "$tmp"; mv -f "$tmp" {shlex.quote(str(remote))}'
    )
    ok, detail = run_remote(campaign, command, timeout=30, dry_run=dry_run, input_text=content)
    return ok, str(local), str(remote), detail


def run_host(
    campaign: Dict[str, Any],
    job: Dict[str, str],
    remote_toml: str,
    stdout_log: Path,
    stderr_log: Path,
    dry_run: bool,
) -> Tuple[bool, str]:
    versal = require_section(campaign, "versal")
    host = require_section(campaign, "host_config")
    remote_work_dir = str(job_value(campaign, versal, "remote_work_dir", ".", job))
    host_exe = str(job_value(campaign, versal, "host_exe", "./host.exe", job))
    timeout_s = int(timing_scalar(campaign, versal, "host_timeout_s", 12 * 60 * 60))
    kill_after_s = int(timing_scalar(campaign, versal, "host_timeout_kill_after_s", 5))
    local_timeout_s = timeout_s + kill_after_s + int(timing_scalar(campaign, versal, "host_timeout_local_margin_s", 30))
    mkdirs = " ".join(
        shlex.quote(str(path))
        for path in [
            job_value(campaign, host, "output_root", "ubench_output", job),
            job_value(campaign, host, "remote_log_root", "ubench_logs", job),
        ]
    )
    invocation = str(scalar(versal, "host_invocation", "config")).lower()
    if invocation in {"argv", "positional"}:
        host_args = [
            host_exe,
            str(job_value(campaign, host, "xclbin", scalar(versal, "xclbin", "a.xclbin"), job)),
            str(int(scalar(host, "host_batches", 1))),
            str(int(scalar(host, "pl_iters", 1))),
            str(int(job["kernel_id"])),
            str(int(job["compute_repeat"])),
            str(int(job["seed"])),
        ]
    elif invocation in {"config", "toml"}:
        host_args = [host_exe, "--config", remote_toml]
    else:
        return False, f"unsupported [versal].host_invocation: {invocation}; use 'config' or 'argv'"

    host_command = " ".join(shlex.quote(arg) for arg in host_args)
    command = (
        f"cd {shlex.quote(remote_work_dir)} && "
        f"mkdir -p {mkdirs} && "
        f"{remote_timeout_command(host_command, timeout_s, kill_after_s)}"
    )
    ok, ssh_cmd = remote_command(campaign, command, dry_run=dry_run)
    if not ok:
        return False, str(ssh_cmd)
    ok, msg = run_command(
        ssh_cmd,
        timeout=local_timeout_s,
        stdout_path=stdout_log,
        stderr_path=stderr_log,
        dry_run=dry_run,
    )
    if ok:
        return True, msg

    code = exit_code(msg)
    hard_failure_codes = {int(code) for code in list_value(versal, "host_hard_failure_exit_codes", [124, 255])}
    if code is not None and code not in hard_failure_codes and bool(scalar(versal, "host_non_timeout_exit_is_soft_error", True)):
        return True, f"soft_error: {msg}"
    return False, msg


def run_inter_experiment_reset(
    campaign: Dict[str, Any],
    stdout_log: Path,
    stderr_log: Path,
    dry_run: bool,
) -> Tuple[bool, str]:
    reset = campaign.get("inter_experiment_reset", {})
    if not bool(scalar(reset, "enabled", False)):
        return True, "disabled"

    versal = require_section(campaign, "versal")
    base_work_dir = Path(str(scalar(versal, "remote_work_dir", ".")))
    reset_work_dir = Path(str(scalar(reset, "remote_work_dir", base_work_dir / "dummy_prj")))
    executable = str(scalar(reset, "executable", "./hostexe_I_J_K_If_Jf_Kf"))
    xclbin = str(scalar(reset, "xclbin", "vck190_aie_base_graph_hw_I_J_K_If_Jf_Kf.xclbin"))
    args = [str(arg) for arg in list_value(reset, "args", [0, 0, 1])]
    timeout_s = int(timing_scalar(campaign, reset, "timeout_s", 60, "inter_experiment_reset_timeout_s"))
    kill_after_s = int(timing_scalar(campaign, reset, "timeout_kill_after_s", 5, "inter_experiment_reset_timeout_kill_after_s"))
    local_timeout_s = timeout_s + kill_after_s + int(
        timing_scalar(campaign, reset, "timeout_local_margin_s", 30, "inter_experiment_reset_timeout_local_margin_s")
    )

    reset_args = [executable, xclbin] + args
    reset_command = " ".join(shlex.quote(arg) for arg in reset_args)
    command = f"cd {shlex.quote(str(reset_work_dir))} && {remote_timeout_command(reset_command, timeout_s, kill_after_s)}"
    ok, ssh_cmd = remote_command(campaign, command, dry_run=dry_run)
    if not ok:
        return False, str(ssh_cmd)
    return run_command(
        ssh_cmd,
        timeout=local_timeout_s,
        stdout_path=stdout_log,
        stderr_path=stderr_log,
        dry_run=dry_run,
    )
