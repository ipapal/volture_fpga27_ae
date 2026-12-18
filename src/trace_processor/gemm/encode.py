"""Losslessly encode the two spatial GEMM sweeps against nominal iteration zero."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil

import numpy as np
import zstandard as zstd

SHAPES = [(768, 1024, 128), (1536, 2048, 1024)]


def encode(root, out, m, n, k):
    name = f"GEMM_{m}_{n}_{k}"
    sweep = root / "voltage_0V62" / name / "data"
    nominal = root / "voltage_0V80" / name / "data"
    dest = out / name
    dest.mkdir(parents=True, exist_ok=True)
    for filename in ("input_A.f32", "input_B.f32"):
        if (sweep / filename).read_bytes() != (nominal / filename).read_bytes():
            raise ValueError(f"{name}: nominal inputs differ")
        shutil.copyfile(sweep / filename, dest / filename)
    for source, label in [(sweep, "0V62"), (nominal, "0V80")]:
        shutil.copyfile(source / "metadata.json", dest / f"metadata_{label}.json")
    ref = dest / "nominal_0V80.f32.zst"
    shutil.copyfile(nominal / "output_00000000.f32.zst", ref)
    baseline = zstd.ZstdDecompressor().decompress(ref.read_bytes())
    if len(baseline) != m * n * 4:
        raise ValueError(f"{name}: wrong reference size")
    words = np.frombuffer(baseline, dtype="<u4")

    def pack(i):
        source = sweep / f"output_{i:08d}.f32.zst"
        raw = zstd.ZstdDecompressor().decompress(source.read_bytes())
        if len(raw) != len(baseline):
            raise ValueError(f"{source}: wrong size")
        delta = np.frombuffer(raw, dtype="<u4") ^ words
        (dest / f"xor_{i:04d}.zst").write_bytes(zstd.ZstdCompressor(level=1).compress(delta))
        return i, hashlib.sha256(raw).hexdigest()

    with ThreadPoolExecutor(max_workers=4) as pool, (dest / "outputs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["iteration", "decoded_sha256"])
        for i, digest in pool.map(pack, range(500)):
            writer.writerow([i, digest])
            if (i + 1) % 50 == 0:
                print(f"{name}: encoded {i+1}/500", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    for shape in SHAPES:
        encode(args.captures, args.out, *shape)
