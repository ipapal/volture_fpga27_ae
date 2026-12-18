#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

try:
    import tomli
except ImportError as exc:  # pragma: no cover - board image dependency guard
    raise SystemExit("Missing Python module 'tomli'. Install python3-tomli on the system controller.") from exc


I16_MAX = 32767
I32_MAX = 2147483647
ACC48_MAX = (1 << 47) - 1
DEFAULT_ABS_A = 32
DEFAULT_ABS_B = 8


def list_value(section: Dict[str, Any], key: str, default: Iterable[Any] = ()) -> List[Any]:
    value = section.get(key, list(default))
    if isinstance(value, list):
        return value
    return [value]


def max_abs(low: int, high: int) -> int:
    return max(abs(int(low)), abs(int(high)))


def scalar(section: Dict[str, Any], key: str, default: Any = None) -> Any:
    return section.get(key, default)


def load_toml(path: Path) -> Dict[str, Any]:
    with path.open("rb") as fh:
        return tomli.load(fh)


def campaign_input_data_path(campaign_path: Path, campaign: Dict[str, Any]) -> Path:
    section = campaign.get("input_data", {})
    raw_path = scalar(section, "config", "inputs_vck190_int16.toml")
    path = Path(str(raw_path))
    if not path.is_absolute():
        path = campaign_path.parent / path
    return path


def profile_range(profile: Dict[str, Any], input_b: bool) -> Tuple[int, int]:
    mode = str(scalar(profile, "pattern", scalar(profile, "mode", "uniform")))
    suffix = "b" if input_b else "a"

    if mode in {"constant", "ones", "all_ones"}:
        value = int(scalar(profile, f"value_{suffix}", 1))
        return value, value

    if mode in {"alternating", "checkerboard"}:
        value = abs(int(scalar(profile, f"value_{suffix}", 1)))
        return -value, value

    if mode == "cycle":
        values = [int(value) for value in list_value(profile, "values")]
        if not values:
            raise ValueError("cycle profile must define values")
        return min(values), max(values)

    low = int(scalar(profile, f"min_{suffix}", -32768))
    high = int(scalar(profile, f"max_{suffix}", 32767))
    return low, high


def classify_kernel(kernel: str) -> str:
    if "scalar_00_i32_add" in kernel:
        return "scalar_add"
    if "scalar_01_i32_sub" in kernel:
        return "scalar_sub"
    if "scalar_02_i32_mul" in kernel:
        return "scalar_mul"
    if "scalar_03_u32_xor" in kernel:
        return "bitwise"
    if "scalar_04_u32_shift" in kernel or "scalar_06_u32_shift_logical" in kernel:
        return "shift"
    if "scalar_05_i32_cmp_select" in kernel:
        return "select"
    if "vector_00_i16_add32" in kernel:
        return "vector_add"
    if "vector_01_i16_sub32" in kernel:
        return "vector_sub"
    if "vector_02_i16_mul16" in kernel:
        return "vector_mul_q15"
    if "vector_03_i16_mac16" in kernel:
        return "vector_mac_gemm"
    if "vector_04_i16_msc16" in kernel:
        return "vector_msc_gemm"
    if "vector_05_i16_cmp_select" in kernel:
        return "select"
    if "vector_06_i16_mac16_pure" in kernel:
        return "vector_mac_pure"
    if "vector_07_i16_reduce" in kernel:
        return "vector_reduce"
    if "vector_08_i16_abs" in kernel:
        return "abs"
    if "vector_09_i16_shuffle" in kernel:
        return "shuffle"
    return "other"


def vector_effective_repeat(compute_repeat: int, step: int) -> int:
    return int(math.ceil(compute_repeat / step) * step)


def fits_signed(value: int, limit: int) -> bool:
    return value <= limit


def mul_bound_ok(abs_a: int, abs_b: int, repeat: int, limit: int) -> bool:
    if repeat <= 0:
        return True
    if abs_a == 0 or abs_b == 0:
        return True
    if abs_b == 1:
        return abs_a <= limit
    return math.log(abs_a) + repeat * math.log(abs_b) <= math.log(limit)


def safe_b_for_addsub(abs_a: int, effective_repeat: int) -> int:
    if effective_repeat <= 0:
        return I16_MAX
    return max(0, (I16_MAX - abs_a) // effective_repeat)


def safe_b_for_scalar_mul(abs_a: int, repeat: int) -> int:
    if repeat <= 0 or abs_a <= 0:
        return I16_MAX
    # For |b| <= 1, repeated multiplication cannot grow beyond |a|.
    if repeat > 1:
        return 1
    return max(1, I16_MAX // abs_a)


def common_safe_ranges(kernels: List[str], max_repeat: int, abs_a: int = DEFAULT_ABS_A, desired_abs_b: int = DEFAULT_ABS_B) -> Dict[str, str]:
    safe_abs_a = abs_a
    safe_abs_b = desired_abs_b
    limiting_rules = []

    for kernel in kernels:
        kind = classify_kernel(kernel)
        if kind in {"scalar_add", "scalar_sub"}:
            bound = safe_b_for_addsub(abs_a, max_repeat)
            safe_abs_b = min(safe_abs_b, bound)
            limiting_rules.append(f"{kernel}: add/sub |b| <= {bound}")
        elif kind in {"vector_add", "vector_sub"}:
            effective = vector_effective_repeat(max_repeat, 32)
            bound = safe_b_for_addsub(abs_a, effective)
            safe_abs_b = min(safe_abs_b, bound)
            limiting_rules.append(f"{kernel}: vector add/sub |b| <= {bound}")
        elif kind == "scalar_mul":
            bound = safe_b_for_scalar_mul(abs_a, max_repeat)
            safe_abs_b = min(safe_abs_b, bound)
            limiting_rules.append(f"{kernel}: scalar mul |b| <= {bound}")
        elif kind == "vector_reduce":
            bound = I16_MAX // 32
            safe_abs_a = min(safe_abs_a, bound)
            limiting_rules.append(f"{kernel}: reduce |a| <= {bound}")

    return {
        "max_repeat": str(max_repeat),
        "abs_a": str(safe_abs_a),
        "abs_b": str(safe_abs_b),
        "profile_suffix": f"max{max_repeat}",
        "limiting_rules": "; ".join(limiting_rules),
    }


def analyze_kernel(kind: str, abs_a: int, abs_b: int, repeat: int) -> Tuple[str, str, str]:
    if kind in {"scalar_add", "scalar_sub"}:
        bound = abs_a + repeat * abs_b
        suggested_b = safe_b_for_addsub(abs_a, repeat)
        status = "ok" if fits_signed(bound, I16_MAX) else "wrap-risk"
        note = f"|a| + repeat*|b| = {bound}; suggested |b| <= {suggested_b}"
        return status, str(bound), note

    if kind in {"vector_add", "vector_sub"}:
        effective = vector_effective_repeat(repeat, 32)
        bound = abs_a + effective * abs_b
        suggested_b = safe_b_for_addsub(abs_a, effective)
        status = "ok" if fits_signed(bound, I16_MAX) else "wrap-risk"
        note = f"effective_repeat={effective}; |a| + effective*|b| = {bound}; suggested |b| <= {suggested_b}"
        return status, str(bound), note

    if kind == "scalar_mul":
        i32_ok = mul_bound_ok(abs_a, abs_b, repeat, I32_MAX)
        i16_ok = mul_bound_ok(abs_a, abs_b, repeat, I16_MAX)
        if i16_ok:
            return "ok", "<=32767", "scalar multiply stays inside int16 output range"
        if i32_ok:
            return "output-wrap-risk", "<=int32", "internal int32 ok, final int16 cast can wrap"
        return "i32-overflow-risk", ">int32", "use value_b in {-1, 0, 1} for large repeats"

    if kind == "vector_mul_q15":
        product = abs_a * abs_b
        status = "ok" if product <= I32_MAX else "mul-overflow-risk"
        note = "Q15 srs after each multiply; small int16 ranges usually decay toward zero"
        return status, str(product), note

    if kind in {"vector_mac_gemm", "vector_msc_gemm"}:
        terms_per_repeat = 16
        product = max(abs_a * abs_b, abs_a * abs_a)
        acc_bound = abs_a + repeat * terms_per_repeat * product
        shifted_bound = acc_bound >> 15
        if acc_bound > ACC48_MAX:
            return "acc48-overflow-risk", str(acc_bound), "reduce |a|/|b| or compute_repeat"
        status = "ok" if shifted_bound <= I16_MAX else "output-saturation-risk"
        return status, str(acc_bound), f"estimated srs15 output bound={shifted_bound}"

    if kind == "vector_mac_pure":
        terms_per_repeat = 2
        product = max(abs_a * abs_b, abs_a * abs_a)
        acc_bound = abs_a + repeat * terms_per_repeat * product
        shifted_bound = acc_bound >> 15
        if acc_bound > ACC48_MAX:
            return "acc48-overflow-risk", str(acc_bound), "reduce |a|/|b| or compute_repeat"
        status = "ok" if shifted_bound <= I16_MAX else "output-saturation-risk"
        return status, str(acc_bound), f"estimated srs15 output bound={shifted_bound}"

    if kind == "vector_reduce":
        one_tree = 32 * abs_a
        status = "ok" if one_tree <= I16_MAX else "wrap-risk"
        note = "range-only check; zero-mean deterministic patterns may be safer than uniform random"
        return status, str(one_tree), note

    if kind in {"bitwise", "shift"}:
        return "ok", "n/a", "unsigned bit manipulation intentionally wraps/truncates bits"

    if kind in {"select", "abs", "shuffle"}:
        status = "ok" if abs_a < 32768 and abs_b < 32768 else "range-risk"
        return status, str(max(abs_a, abs_b)), "no repeat-driven arithmetic growth"

    return "unknown", "n/a", "no rule encoded for this kernel"


def kernel_profiles(input_data: Dict[str, Any], kernel: str, default_profile: str) -> List[str]:
    value = input_data.get("kernels", {}).get(kernel, default_profile)
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, dict):
        if isinstance(value.get("profiles"), list):
            return [str(item) for item in value["profiles"]]
        if value.get("profile"):
            return [str(value["profile"])]
    raise ValueError(f"Unsupported profile mapping for {kernel}: {value!r}")


def analyze(campaign_path: Path, input_data_path: Path | None, include_other: bool) -> List[Dict[str, str]]:
    campaign = load_toml(campaign_path)
    if input_data_path is None:
        input_data_path = campaign_input_data_path(campaign_path, campaign)
    input_data = load_toml(input_data_path)
    sweep = campaign["sweep"]
    kernels = [str(kernel) for kernel in list_value(sweep, "kernels")]
    repeats = [int(value) for value in list_value(sweep, "compute_repeats")]
    profiles = input_data.get("profiles", {})
    default_profile = str(campaign.get("input_data", {}).get("default_profile", input_data.get("default_profile", "normal")))

    rows: List[Dict[str, str]] = []
    for kernel in kernels:
        kind = classify_kernel(kernel)
        if kind == "other" and not include_other:
            continue
        for profile_name in kernel_profiles(input_data, kernel, default_profile):
            profile = profiles[profile_name]
            a_low, a_high = profile_range(profile, input_b=False)
            b_low, b_high = profile_range(profile, input_b=True)
            abs_a = max_abs(a_low, a_high)
            abs_b = max_abs(b_low, b_high)
            for repeat in repeats:
                status, bound, note = analyze_kernel(kind, abs_a, abs_b, repeat)
                rows.append(
                    {
                        "kernel": kernel,
                        "kind": kind,
                        "profile": profile_name,
                        "repeat": str(repeat),
                        "a_range": f"[{a_low},{a_high}]",
                        "b_range": f"[{b_low},{b_high}]",
                        "status": status,
                        "bound": bound,
                        "note": note,
                    }
                )
    return rows


def print_table(rows: List[Dict[str, str]], only_risks: bool) -> None:
    selected = [row for row in rows if not only_risks or row["status"] != "ok"]
    columns = ["kernel", "profile", "repeat", "a_range", "b_range", "status", "note"]
    if not selected:
        print("No risks found.")
        return
    widths = {key: max(len(key), *(len(row[key]) for row in selected)) for key in columns}
    print("  ".join(f"{key:{widths[key]}}" for key in columns))
    print("  ".join("-" * widths[key] for key in columns))
    for row in selected:
        print("  ".join(f"{row[key]:{widths[key]}}" for key in columns))


def write_csv(rows: List[Dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["kernel", "kind", "profile", "repeat", "a_range", "b_range", "status", "bound", "note"]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_common_recommendations(campaign_path: Path) -> None:
    campaign = load_toml(campaign_path)
    sweep = campaign["sweep"]
    kernels = [str(kernel) for kernel in list_value(sweep, "kernels")]
    repeats = sorted({int(value) for value in list_value(sweep, "compute_repeats")})
    columns = ["max_repeat", "abs_a", "abs_b", "profile_suffix"]
    rows = [common_safe_ranges(kernels, repeat) for repeat in repeats]
    widths = {key: max(len(key), *(len(row[key]) for row in rows)) for key in columns}
    print("  ".join(f"{key:{widths[key]}}" for key in columns))
    print("  ".join("-" * widths[key] for key in columns))
    for row in rows:
        print("  ".join(f"{row[key]:{widths[key]}}" for key in columns))
    print()
    print("Use the row whose max_repeat equals the largest compute_repeat in the campaign.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit input-data profiles against conservative overflow bounds.")
    parser.add_argument("campaign", nargs="?", default="vck190_int16.toml", help="Campaign TOML path.")
    parser.add_argument("--input-data", help="Input-data TOML path. Defaults to [input_data].config from campaign.")
    parser.add_argument("--csv", help="Optional CSV output path.")
    parser.add_argument("--all", action="store_true", help="Print ok rows too. By default only risks are printed.")
    parser.add_argument("--include-other", action="store_true", help="Also report kernels without scalar/vector overflow rules.")
    parser.add_argument("--recommend-common", action="store_true", help="Print common safe ranges for each maximum compute_repeat.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    campaign_path = Path(args.campaign).resolve()
    if args.recommend_common:
        print_common_recommendations(campaign_path)
        return 0
    input_data_path = Path(args.input_data).resolve() if args.input_data else None
    rows = analyze(campaign_path, input_data_path, include_other=args.include_other)
    print_table(rows, only_risks=not args.all)
    if args.csv:
        write_csv(rows, Path(args.csv).resolve())
        print(f"CSV written: {Path(args.csv).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
