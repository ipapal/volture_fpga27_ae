"""Maintainer tool for the two VCK190 GEMM archives."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from process import FIELDS, KEY, SHAPES, aggregate, read_rows, write_rows


def verification_rows(captures, totals):
    for row in totals:
        if row["voltage"] == "voltage_0V64":
            continue
        name = "GEMM_{m}_{n}_{k}".format(**row)
        path = captures / row["voltage"] / name / "data" / "verification.csv"
        for run in read_rows(path):
            yield dict(row, iteration=run["iteration"], bit_errors=run["bit_errors_vs_baseline"],
                       bits_compared=run["bits_compared"])


def prepare(args, root):
    totals = read_rows(args.verify / "ber_by_gemm_voltage.csv")
    if len(totals) != 30 or any(row["partial"] != "False" for row in totals):
        raise ValueError("Expected 30 completed GEMM measurements")
    # Keep only the compiled compute-tile coordinates needed for Figure 19.
    nodes = json.loads(args.placement.read_text())["NodeConstraints"]
    tiles = {name: {"tile": {key: node["tile"][key] for key in ("column", "row")}}
             for name, node in nodes.items() if name.startswith("G.FG[") and "tile" in node}
    if len(tiles) != 384:
        raise ValueError(f"Expected 384 compute tiles, got {len(tiles)}")
    (root / "placement.json").write_text(json.dumps({"NodeConstraints": tiles}, sort_keys=True))
    write_rows(root / "counts_0V64.csv", FIELDS, [r for r in totals if r["voltage"] == "voltage_0V64"])
    write_rows(root / "verification.csv", KEY + ["iteration", "bit_errors", "bits_compared"],
               verification_rows(args.captures, totals))
    selected, groups = aggregate(root)
    # Validate the full source logs before releasing the 100-run Figure 17 totals.
    for row in totals:
        if row["voltage"] == "voltage_0V64":
            continue
        key = tuple(row[field] for field in KEY)
        group = groups[key]
        if set(group) != set(range(int(row["iterations_verified"]))):
            raise ValueError(f"Incomplete source log for {key}")
        errors, bits = zip(*group.values())
        if (sum(errors), sum(bits)) != (int(row["bit_errors"]), int(row["bits_compared"])):
            raise ValueError(f"Verification log differs from source totals for {key}")
    if args.kind == "processed":
        write_rows(root / "counts.csv", FIELDS, selected)
        (root / "verification.csv").unlink()
        (root / "counts_0V64.csv").unlink()
        for m, n, k in SHAPES:
            name = f"GEMM_{m}_{n}_{k}"
            source = args.verify / "bitflip_positions/voltage_0V62" / name / f"{name}_bitflip_positions.npz"
            with np.load(source, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata_json"]))
                info = {key: metadata[key] for key in ("m", "n", "k", "voltage", "iterations_analyzed",
                                                        "baseline_iteration", "affected_positions")}
                np.savez_compressed(root / source.name, affected_iterations=archive["affected_iterations"],
                                    metadata_json=json.dumps(info))


def archive_files(root, encoded):
    for path in sorted(root.iterdir()):
        yield path, path.name
    if encoded is None:
        return
    # Include only the selected sweeps, even if the staging directory has other files.
    for m, n, k in SHAPES:
        folder = encoded / f"GEMM_{m}_{n}_{k}"
        if len(read_rows(folder / "outputs.csv")) != 500:
            raise ValueError(f"Incomplete encoding in {folder}")
        files = ["input_A.f32", "input_B.f32", "metadata_0V62.json", "metadata_0V80.json",
                 "nominal_0V80.f32.zst", "outputs.csv"]
        files.extend(f"xor_{i:04d}.zst" for i in range(500))
        for name in files:
            yield folder / name, Path(folder.name, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["raw", "processed"])
    parser.add_argument("--verify", type=Path, required=True)
    parser.add_argument("--placement", type=Path, required=True)
    parser.add_argument("--encoded", type=Path)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.kind == "raw" and not args.encoded:
        parser.error("Raw packaging requires --encoded")
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"{args.kind}_gemm_traces.zip"
    tmp = target.with_suffix(".zip.part")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        prepare(args, root)
        encoded = args.encoded if args.kind == "raw" else None
        with zipfile.ZipFile(tmp, "w") as dataset:
            for path, relative in archive_files(root, encoded):
                entry = zipfile.ZipInfo(Path(args.kind, "vck190/gemm", relative).as_posix())
                entry.compress_type = zipfile.ZIP_DEFLATED
                entry.external_attr = 0o100644 << 16
                dataset.writestr(entry, path.read_bytes())
    tmp.replace(target)
    print(f"{hashlib.sha256(target.read_bytes()).hexdigest()}  {target.name}")


if __name__ == "__main__":
    main()
