from __future__ import annotations

from decimal import Decimal
import itertools
from pathlib import Path
from typing import Any, Dict, List

try:
    import tomli
except ImportError as exc:  # pragma: no cover - board image dependency guard
    raise SystemExit("Missing Python module 'tomli'. Install python3-tomli on the system controller.") from exc

from common import filesystem_timestamp, format_float, list_value, require_section, sanitize_token, scalar, timestamp
from common import expand_string_templates, expand_templates


def input_data_path(campaign: Dict[str, Any]) -> Path | None:
    section = campaign.get("input_data", {})
    if not isinstance(section, dict) or not bool(scalar(section, "enabled", False)):
        return None

    raw_path = scalar(section, "config", "inputs_vck190_int16.toml")
    path = Path(str(raw_path))
    if not path.is_absolute():
        path = Path(campaign["_campaign_dir"]) / path
    return path


def load_input_data(campaign: Dict[str, Any]) -> Dict[str, Any] | None:
    path = input_data_path(campaign)
    if path is None:
        return None

    cached_path = campaign.get("_input_data_path")
    if campaign.get("_input_data") is not None and cached_path == str(path):
        return campaign["_input_data"]

    with path.open("rb") as fh:
        config = tomli.load(fh)
    campaign["_input_data"] = config
    campaign["_input_data_path"] = str(path)
    return config


def kernel_input_profiles(campaign: Dict[str, Any], kernel: Any) -> List[str]:
    config = load_input_data(campaign)
    section = campaign.get("input_data", {})
    default_profile = str(scalar(section, "default_profile", "default"))
    if config is None:
        return [default_profile]

    default_profile = str(scalar(section, "default_profile", scalar(config, "default_profile", default_profile)))
    defined_profiles = config.get("profiles", {})

    def validate_profiles(values: List[str]) -> List[str]:
        if not isinstance(defined_profiles, dict):
            raise ValueError("Input-data config must define [profiles.*] tables")
        missing = [profile for profile in values if profile not in defined_profiles]
        if missing:
            raise ValueError(f"Input-data profile(s) not defined for {kernel}: {', '.join(missing)}")
        return values

    kernel_profiles = config.get("kernels", {})
    if isinstance(kernel_profiles, dict) and str(kernel) in kernel_profiles:
        value = kernel_profiles[str(kernel)]
        if isinstance(value, str):
            return validate_profiles([value])
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            if not value:
                raise ValueError(f"Input-data kernel entry for {kernel} must not be empty")
            return validate_profiles(value)
        if isinstance(value, dict):
            profile = scalar(value, "profile")
            profiles = value.get("profiles")
            if isinstance(profiles, list) and all(isinstance(item, str) for item in profiles):
                if not profiles:
                    raise ValueError(f"Input-data kernel entry for {kernel}.profiles must not be empty")
                return validate_profiles(profiles)
            if profile:
                return validate_profiles([str(profile)])
        raise ValueError(f"Input-data kernel entry for {kernel} must be a string, list of strings, or profile table")

    return validate_profiles([default_profile])


def deferred_template_keys(campaign: Dict[str, Any]) -> set[str]:
    sweep = campaign.get("sweep", {})
    keys = {"datetime", "trace_datetime"}
    if isinstance(sweep, dict) and "kernels" in sweep:
        keys.add("kernel")
    return keys


def expand_variables(variables: Dict[str, str], skip_keys: set[str]) -> Dict[str, str]:
    for _ in range(20):
        previous = dict(variables)
        variables = {
            key: expand_string_templates(
                value,
                {replace_key: replace_value for replace_key, replace_value in variables.items() if replace_key not in skip_keys},
            )
            for key, value in variables.items()
        }
        if variables == previous:
            break
    return variables


def template_variables(campaign: Dict[str, Any], path: Path) -> Dict[str, str]:
    trace_datetime = filesystem_timestamp()
    variables = {
        "campaign_path": str(path),
        "campaign_dir": str(path.parent.resolve()),
        "datetime": trace_datetime,
        "trace_datetime": trace_datetime,
    }
    user_vars = campaign.get("vars", {})
    if isinstance(user_vars, dict):
        variables.update(
            {
                str(key): str(value)
                for key, value in user_vars.items()
                if not isinstance(value, (dict, list))
            }
        )

    return expand_variables(variables, deferred_template_keys(campaign))


def load_campaign(path: Path) -> Dict[str, Any]:
    with path.open("rb") as fh:
        campaign = tomli.load(fh)

    power = campaign.get("power")
    if isinstance(power, dict) and power.get("config"):
        power_path = Path(str(power["config"]))
        if not power_path.is_absolute():
            power_path = path.parent / power_path
        with power_path.open("rb") as fh:
            external = tomli.load(fh)
        external_power = external.get("power", external)
        if not isinstance(external_power, dict):
            raise ValueError(f"Power config must be a TOML table: {power_path}")
        campaign["power"] = {**external_power, **power}

    campaign["_campaign_path"] = str(path)
    campaign["_campaign_dir"] = str(path.parent.resolve())
    variables = template_variables(campaign, path)
    load_variables = {
        key: value
        for key, value in variables.items()
        if key not in deferred_template_keys(campaign)
    }
    campaign = expand_templates(campaign, load_variables)
    campaign["_campaign_path"] = str(path)
    campaign["_campaign_dir"] = str(path.parent.resolve())
    campaign["_template_variables"] = variables
    return campaign


def decimal_range(start: Any, stop: Any, step: Any) -> List[float]:
    start_d = Decimal(str(start))
    stop_d = Decimal(str(stop))
    step_d = Decimal(str(step))
    if step_d == 0:
        raise ValueError("Voltage range step must be non-zero")
    if start_d < stop_d and step_d < 0:
        raise ValueError("Voltage range step must be positive when start < stop")
    if start_d > stop_d and step_d > 0:
        raise ValueError("Voltage range step must be negative when start > stop")

    values = []
    current = start_d
    if step_d > 0:
        while current <= stop_d:
            values.append(float(current))
            current += step_d
    else:
        while current >= stop_d:
            values.append(float(current))
            current += step_d
    return values


def voltage_sweep_sets(sweep: Dict[str, Any]) -> List[Dict[str, Any]]:
    rail_names = []
    rail_values = []
    for rail, spec in sweep.items():
        rail_names.append(str(rail))
        if isinstance(spec, dict):
            missing = {"start", "stop", "step"} - set(spec)
            if missing:
                raise ValueError(f"Voltage sweep rail '{rail}' is missing: {', '.join(sorted(missing))}")
            rail_values.append(decimal_range(spec["start"], spec["stop"], spec["step"]))
        else:
            rail_values.append([float(spec)])

    sets = []
    for values in itertools.product(*rail_values):
        rails = dict(zip(rail_names, values))
        name = "__".join(f"{rail}_{format_float(value)}V" for rail, value in rails.items())
        sets.append({"name": name, "rails": rails})
    return sets


def voltage_set_key(vset: Dict[str, Any]) -> tuple[tuple[str, float], ...]:
    return tuple(sorted((str(rail), float(value)) for rail, value in vset["rails"].items()))


def reference_voltage_set(sc: Dict[str, Any]) -> Dict[str, Any] | None:
    ref = sc.get("reference_voltage")
    if not isinstance(ref, dict) or not bool(scalar(ref, "enabled", False)):
        return None

    rails = ref.get("rails")
    if not isinstance(rails, dict) or not rails:
        raise ValueError("[system_controller.reference_voltage] must define rails = { ... }")

    return {
        "name": str(scalar(ref, "name", "reference")),
        "rails": rails,
    }


def add_reference_voltage_set(sc: Dict[str, Any], sets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    reference = reference_voltage_set(sc)
    if reference is None:
        return sets

    reference_key = voltage_set_key(reference)
    if any(voltage_set_key(item) == reference_key for item in sets):
        return sets

    position = str(scalar(sc.get("reference_voltage", {}), "position", "first")).lower()
    if position in {"last", "after", "append"}:
        return sets + [reference]
    return [reference] + sets


def voltage_sets(campaign: Dict[str, Any]) -> List[Dict[str, Any]]:
    sc = require_section(campaign, "system_controller")
    sweep = sc.get("voltage_sweep")
    if isinstance(sweep, dict) and sweep:
        return add_reference_voltage_set(sc, voltage_sweep_sets(sweep))

    sets = sc.get("voltage_sets")
    if not isinstance(sets, list) or not sets:
        raise ValueError("[system_controller] must define voltage_sweep or voltage_sets")

    normalized = []
    for idx, item in enumerate(sets):
        if not isinstance(item, dict):
            raise ValueError("Each voltage_sets entry must be an inline table")
        rails = item.get("rails")
        if not isinstance(rails, dict) or not rails:
            raise ValueError("Each voltage_sets entry must contain rails = { ... }")
        name = str(item.get("name", f"vset{idx}"))
        normalized.append({"name": name, "rails": rails})
    return add_reference_voltage_set(sc, normalized)


def build_jobs(campaign: Dict[str, Any]) -> List[Dict[str, str]]:
    sweep = require_section(campaign, "sweep")
    vars_section = campaign.get("vars", {})
    freqs = list_value(sweep, "frequencies_mhz")
    kernel_names = list_value(sweep, "kernels", [scalar(vars_section, "kernel", "")])
    kernel_ids = list_value(sweep, "kernel_ids")
    repeats = list_value(sweep, "compute_repeats")
    seeds = list_value(sweep, "seeds", [scalar(require_section(campaign, "host_config"), "seed", 1)])

    if not freqs or not kernel_ids or not repeats:
        raise ValueError("[sweep] must define frequencies_mhz, kernel_ids, and compute_repeats")

    jobs = []
    include_kernel_in_job_id = "kernels" in sweep or len(kernel_names) > 1
    for freq, kernel, kernel_id, compute_repeat, seed, vset in itertools.product(
        freqs, kernel_names, kernel_ids, repeats, seeds, voltage_sets(campaign)
    ):
        input_profiles = kernel_input_profiles(campaign, kernel)
        selection = campaign.get("_job_selection", {})
        if isinstance(selection, dict):
            policy = str(scalar(selection, "input_profile_policy", "all")).lower()
            if policy == "first":
                input_profiles = input_profiles[:1]
            elif policy != "all":
                raise ValueError("input_profile_policy must be 'all' or 'first'")

            selected_profiles = selection.get("input_profiles")
            if selected_profiles is not None:
                if not isinstance(selected_profiles, list) or not all(isinstance(item, str) for item in selected_profiles):
                    raise ValueError("input_profiles must be an array of strings")
                input_profiles = [profile for profile in input_profiles if profile in selected_profiles]
                if not input_profiles:
                    raise ValueError(f"No selected input profile applies to kernel '{kernel}'")

        for input_profile in input_profiles:
            kernel_prefix = f"{sanitize_token(kernel)}__" if include_kernel_in_job_id and str(kernel) else ""
            job_name = (
                f"{kernel_prefix}inp{sanitize_token(input_profile)}"
                f"__{sanitize_token(vset['name'])}"
                f"__f{sanitize_token(format_float(freq))}"
                f"__k{sanitize_token(kernel_id)}"
                f"__cr{sanitize_token(compute_repeat)}"
                f"__s{sanitize_token(seed)}"
            )
            jobs.append(
                {
                    "job_id": job_name,
                    "status": "pending",
                    "datetime": str(scalar(campaign.get("_template_variables", {}), "datetime", "")),
                    "trace_datetime": str(scalar(campaign.get("_template_variables", {}), "trace_datetime", "")),
                    "kernel": str(kernel),
                    "input_profile": str(input_profile),
                    "voltage_set": vset["name"],
                    "frequency_mhz": str(float(freq)),
                    "kernel_id": str(int(kernel_id)),
                    "compute_repeat": str(int(compute_repeat)),
                    "seed": str(int(seed)),
                    "host_toml_local": "",
                    "host_toml_remote": "",
                    "stdout_log": "",
                    "stderr_log": "",
                    "timestamp_created": timestamp(),
                    "timestamp_start": "",
                    "timestamp_end": "",
                    "details": "",
                }
            )
    return jobs
