from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Dict, Iterable, List


def require_section(campaign: Dict[str, Any], name: str) -> Dict[str, Any]:
    section = campaign.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Campaign is missing [{name}] section")
    return section


def list_value(section: Dict[str, Any], key: str, default: Iterable[Any] | None = None) -> List[Any]:
    value = section.get(key, default if default is not None else [])
    if isinstance(value, list):
        return value
    return [value]


def scalar(section: Dict[str, Any], key: str, default: Any = None) -> Any:
    return section[key] if key in section else default


TIMING_ALIASES = {
    "voltage_timeout_s": ["control_timeout_s"],
    "voltage_settle_s": ["settle_s"],
    "resolve_timeout_s": ["control_timeout_s"],
    "frequency_timeout_s": ["control_timeout_s"],
    "frequency_settle_s": ["settle_s"],
    "host_timeout_kill_after_s": ["host_grace_s"],
    "host_timeout_local_margin_s": ["local_timeout_margin_s"],
    "inter_experiment_reset_timeout_s": ["reset_timeout_s"],
    "inter_experiment_reset_timeout_kill_after_s": ["reset_grace_s"],
    "inter_experiment_reset_timeout_local_margin_s": ["reset_local_margin_s", "local_timeout_margin_s"],
    "inter_experiment_reset_delay_s": ["between_measurements_delay_s"],
    "recovery_command_timeout_s": ["recovery_timeout_s"],
}


def timing_scalar(
    campaign: Dict[str, Any],
    section: Dict[str, Any],
    key: str,
    default: Any = None,
    timing_key: str | None = None,
) -> Any:
    timing = campaign.get("timing", {})
    lookup_key = timing_key or key
    if isinstance(timing, dict) and lookup_key in timing:
        return timing[lookup_key]
    if isinstance(timing, dict):
        for alias in TIMING_ALIASES.get(lookup_key, []):
            if alias in timing:
                return timing[alias]
    return scalar(section, key, default)


def expand_string_templates(text: str, variables: Dict[str, str]) -> str:
    expanded = text
    for _ in range(20):
        previous = expanded
        for key, value in variables.items():
            expanded = expanded.replace("{" + key + "}", value)
        if expanded == previous:
            break
    return expanded


def expand_templates(value: Any, variables: Dict[str, str]) -> Any:
    if isinstance(value, str):
        return expand_string_templates(value, variables)
    if isinstance(value, list):
        return [expand_templates(item, variables) for item in value]
    if isinstance(value, dict):
        return {key: expand_templates(item, variables) for key, item in value.items()}
    return value


def template_context(campaign: Dict[str, Any], job: Dict[str, str] | None = None) -> Dict[str, str]:
    variables = dict(campaign.get("_template_variables", {}))
    if job:
        variables.update({str(key): str(value) for key, value in job.items()})

    for _ in range(20):
        previous = dict(variables)
        variables = {key: expand_string_templates(value, variables) for key, value in variables.items()}
        if variables == previous:
            break
    return variables


def expand_campaign_value(campaign: Dict[str, Any], value: Any, job: Dict[str, str] | None = None) -> Any:
    return expand_templates(value, template_context(campaign, job))


def campaign_path(campaign: Dict[str, Any], raw: str | None, default: str, job: Dict[str, str] | None = None) -> Path:
    path = Path(str(expand_campaign_value(campaign, raw or default, job)))
    if not path.is_absolute():
        path = Path(campaign["_campaign_dir"]) / path
    return path


def timestamp() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def filesystem_timestamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def sanitize_token(value: Any) -> str:
    text = str(value)
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in text).strip("_") or "x"


def format_float(value: Any) -> str:
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:g}"
