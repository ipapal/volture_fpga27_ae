"""Rebuild GEMM verification totals and spatial recurrence maps from the release."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import zstandard as zstd

from encode import SHAPES

KEY = ["voltage", "m", "n", "k"]
FIELDS = KEY + ["iterations_verified", "bit_errors", "bits_compared"]


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(raw):
    # The 0.64 V results survive only as totals, with no iteration-level log.
    totals = read_rows(raw / "counts_0V64.csv")
    if len(totals) != 10 or any(row["voltage"] != "voltage_0V64" or
                               int(row["iterations_verified"]) != 100 for row in totals):
        raise ValueError("Expected ten 100-run measurements at 0.64 V")
    groups = {}
    for row in read_rows(raw / "verification.csv"):
        key = tuple(row[field] for field in KEY)
        group = groups.setdefault(key, {})
        i = int(row["iteration"])
        if i in group:
            raise ValueError(f"Duplicate iteration {i} for {key}")
        errors, bits = int(row["bit_errors"]), int(row["bits_compared"])
        if bits != 32 * int(row["m"]) * int(row["n"]) or not 0 <= errors <= bits:
            raise ValueError(f"Incorrect bit counts at iteration {i} for {key}")
        group[i] = errors, bits
    for key, group in sorted(groups.items()):
        # Match the spatial plots by selecting iteration IDs 0–99 at each voltage.
        if not all(i in group for i in range(100)):
            raise ValueError(f"Incomplete verification log for {key}")
        errors, bits = zip(*(group[i] for i in range(100)))
        totals.append(dict(zip(KEY, key), iterations_verified=100,
                           bit_errors=sum(errors), bits_compared=sum(bits)))
    return sorted(totals, key=lambda row: tuple(row[field] for field in KEY)), groups


def positions(raw, out, shape, runs, log):
    m, n, k = shape
    name = f"GEMM_{m}_{n}_{k}"
    folder = raw / name
    decoder = zstd.ZstdDecompressor()

    def read_words(path):
        data = decoder.decompress(path.read_bytes(), max_output_size=m*n*4)
        return np.frombuffer(data, dtype="<u4").reshape(m, n)

    reference = read_words(folder / "nominal_0V80.f32.zst")
    checksums = read_rows(folder / "outputs.csv")
    counts = np.zeros((m, n), dtype=np.uint32)
    for i in range(runs):
        # XOR is reversible and compares the FP32 bit patterns, including signed zero.
        delta = read_words(folder / f"xor_{i:04d}.zst")
        observed = reference ^ delta
        digest = hashlib.sha256(observed).hexdigest()
        if int(checksums[i]["iteration"]) != i or checksums[i]["decoded_sha256"] != digest:
            raise ValueError(f"Output checksum mismatch for {name} iteration {i}")
        changed = observed != reference
        errors = sum(int(word).bit_count() for word in delta[changed])
        if (errors, m*n*32) != log[i]:
            raise ValueError(f"Verification mismatch for {name} iteration {i}")
        counts += changed
    info = dict(m=m, n=n, k=k, voltage="voltage_0V62", iterations_analyzed=runs,
                baseline_iteration=0, affected_positions=int(np.count_nonzero(counts)))
    np.savez_compressed(out / f"{name}_bitflip_positions.npz",
                        affected_iterations=counts, metadata_json=json.dumps(info))
    print(f"{name}: verified {runs} iterations, {info['affected_positions']} affected positions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--iterations", type=int, choices=[100, 500], default=100)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    totals, groups = aggregate(args.raw)
    write_rows(args.out / "counts.csv", FIELDS, totals)
    shutil.copyfile(args.raw / "placement.json", args.out / "placement.json")
    for shape in SHAPES:
        key = ("voltage_0V62", *map(str, shape))
        positions(args.raw, args.out, shape, args.iterations, groups[key])


if __name__ == "__main__":
    main()
