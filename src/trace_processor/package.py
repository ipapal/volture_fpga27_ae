"""Maintainer tool. Stream selected files from the original campaigns into ZIP archives."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

HERE = Path(__file__).resolve().parent
INVENTORY = dict(re.findall(r"^(\w+) := (\d.*)$", (HERE / "campaigns.mk").read_text(), re.M))
GROUPS = {
    "INT16": "vck190/int16",
    "FP32": "vck190/fp32",
    "ALLOCATIONS": "vck190/variable_aie_count",
    "PLACEMENTS": "vck190/variable_aie_placement",
    "POWER": "vck190/power",
    "VEK280": "vek280/int16",
}
MAC = "long_vector_03_i16_mac16_gemmstyle_long_2i1o"
ALLOCATION_KERNELS = (MAC, "long_vector_04_i16_msc16_gemmstyle_long_2i1o",
                      "long_vector_06_i16_mac16_pure_long_2i1o")
DAMAGED = "long_memory_01_i16_store4_long_1i1o__inpconstant_max_i16__VCCINT_0.63V__f1250__k0__cr16__s1"


def raw_files(root, group):
    for meta in sorted(root.glob("*/ubench_output/*__f1250__*/metadata.txt")):
        exp = meta.parent
        kernel = exp.parent.parent.name
        if exp.name == DAMAGED:
            continue  # Truncated zstd stream. No measurement in the paper.
        if group == "ALLOCATIONS" and (kernel not in ALLOCATION_KERNELS
                                       or "__inpuniform_common_max512__" not in exp.name):
            continue
        if group == "PLACEMENTS" and kernel != MAC:
            continue
        yield meta
        for path in sorted(exp.iterdir()):
            if path.name in {"output_all_batches.bin.zst", "input0_full_bo_u64.bin",
                             "input1_full_bo_u64.bin", "manual_settings.txt"}:
                yield path


def processed_files(root):
    for exp in sorted(root.glob("*/*/*/*__f1250__*")):
        if "__reference__" in exp.name or exp.name == DAMAGED:
            continue
        if (exp / "_EMPTY").is_file():
            yield exp / "_EMPTY"
        elif (exp / "_SUCCESS").is_file():
            yield exp / "_SUCCESS"
            yield exp / "metadata.json"
            yield from sorted(exp.glob("*.parquet"))
        else:
            raise ValueError(f"Unfinished experiment: {exp}")
        yield exp / "summary_metrics.json"


def portable_json(path, relative):
    # Preserve the measured data while removing the collector's absolute paths.
    data = json.loads(path.read_text())
    job = relative.parent
    workload = job.parts[3]
    inputs = Path("raw", *job.parts[:3], workload, "ubench_output")
    for record in [data, data.get("context", {})]:
        for key in ["capture_path", "reference_path", "workload_traces_root", "input_dir", "output_dir"]:
            if not record.get(key):
                continue
            original = Path(record[key])
            if key == "workload_traces_root":
                new = inputs
            elif key == "output_dir":
                new = "processed" / job
            elif key == "input_dir":
                new = inputs / job.name
            else:
                new = inputs / original.parent.name / original.name
            record[key] = str(new)
    return (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()


def package(args, dataset):
    for group, category in GROUPS.items():
        for campaign in INVENTORY[group].split():
            base = args.ssd / "versal_undervolting_traces"
            if group == "POWER":
                root = base / "vck190_undervolting" / campaign
                files = sorted(root.rglob("*.power.csv"))
            elif args.kind == "raw":
                root = base / "vck190_undervolting" / campaign
                if group in ("ALLOCATIONS", "PLACEMENTS"):
                    root = args.ssd / campaign
                if group == "VEK280":
                    root = args.vek / campaign
                files = raw_files(root, group)
            else:
                root = base / "processed_errors_0" / campaign
                if group == "ALLOCATIONS":
                    root = args.analysis / "int16_allocated_aies" / campaign
                if group == "VEK280":
                    root = args.analysis / "vek280/manual_mac_5000_results_20261008" / campaign / "summaries"
                files = processed_files(root)
            count = 0
            for path in files:
                rel = Path(category, campaign) / path.relative_to(root)
                # Fixed timestamps and permissions keep the release checksums reproducible.
                info = zipfile.ZipInfo((Path(args.kind) / rel).as_posix())
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                if path.suffix == ".json":
                    dataset.writestr(info, portable_json(path, rel))
                else:
                    info.file_size = path.stat().st_size
                    with path.open("rb") as src, dataset.open(info, "w") as dest:
                        shutil.copyfileobj(src, dest, length=1024**2)
                count += 1
            if count == 0:
                raise ValueError(f"No inputs under {root}")
            print(f"{category}/{campaign}: {count} files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("raw", "processed"))
    parser.add_argument("--ssd", type=Path, default=Path("/SSD_2TB") / Path.home().name)
    parser.add_argument("--analysis", type=Path, default=HERE.parents[2] / "versal_undervolting_analysis/processed_cleanup_v1")
    parser.add_argument("--vek", type=Path, default=Path("/mnt/plutus/undervolting_experiments/vek280/vek280_mac_manual_5000_20261008/captures"))
    parser.add_argument("--out", type=Path, default=HERE.parents[1] / "traces/archives")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    name = "raw_microbenchmark_traces" if args.kind == "raw" else "processed_traces"
    target = args.out / (name + ".zip")
    tmp = target.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w") as dataset:
        package(args, dataset)
    tmp.replace(target)
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    print(f"{digest.hexdigest()}  {target.name}")


if __name__ == "__main__":
    main()
