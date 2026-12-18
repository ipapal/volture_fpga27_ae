"""Install a checksummed VOLTURE dataset from a local archive or Zenodo."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import stat
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2] / "traces"
NAMES = {"processed": "processed_traces.zip", "raw": "raw_microbenchmark_traces.zip"}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise SystemExit(f"SHA-256 mismatch for {path}. Check the archive version.")


def gemm_only_tree(root):
    """Recognize a previous standalone GEMM install before adding microbenchmarks."""
    board = root / "vck190"
    gemm = board / "gemm"
    return (root.is_dir() and not root.is_symlink() and set(root.iterdir()) == {board}
            and board.is_dir() and not board.is_symlink() and set(board.iterdir()) == {gemm}
            and not gemm.is_symlink() and (gemm / ".archive-sha256").is_file())


def install(args, name, prefix, expected):
    target = args.root / prefix
    if not target.resolve().is_relative_to(args.root.resolve()):
        raise SystemExit(f"Refusing to install outside {args.root}: {target}")
    marker = target / ".archive-sha256"
    if marker.is_file() and marker.read_text().strip() == expected:
        print(f"Already installed: {target}")
        return
    if target.exists() and not (prefix == Path(args.kind) and gemm_only_tree(target)):
        raise SystemExit(f"Refusing to overwrite {target}. Choose a fresh TRACE_ROOT or move it first.")
    archive = args.root / "archives" / name
    if not archive.is_file():
        if not args.record.isdecimal():
            raise SystemExit(f"Place {name} in {archive.parent} or set ZENODO_RECORD to the numeric record ID.")
        archive.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://zenodo.org/records/{args.record}/files/{name}?download=1"
        part = archive.with_suffix(".zip.part")
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-",
                        "--output", str(part), url], check=True)
        verify(part, expected)
        part.rename(archive)
    else:
        verify(archive, expected)
    print(f"Verified {name}. Extracting into {target}", flush=True)
    with tempfile.TemporaryDirectory(dir=args.root, prefix=".unpack-") as tmp:
        with zipfile.ZipFile(archive) as dataset:
            for member in dataset.infolist():
                path = Path(member.filename)
                mode = stat.S_IFMT(member.external_attr >> 16)
                if (member.is_dir() or mode not in (0, stat.S_IFREG)
                        or not path.is_relative_to(prefix) or ".." in path.parts):
                    raise ValueError(f"Unexpected archive entry: {member.filename}")
                out = Path(tmp) / path
                out.parent.mkdir(parents=True, exist_ok=True)
                with dataset.open(member) as src, out.open("xb") as dest:
                    shutil.copyfileobj(src, dest, length=1024**2)
        staged = Path(tmp) / prefix
        (staged / marker.name).write_text(expected + "\n")
        if prefix == Path(args.kind) and gemm_only_tree(target):
            # Keep the existing GEMM directory and publish the full marker last.
            for category in (staged / "vck190").iterdir():
                category.rename(target / "vck190" / category.name)
            (staged / "vek280").rename(target / "vek280")
            (staged / marker.name).rename(marker)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=NAMES)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--gemm-only", action="store_true", help="Skip the microbenchmark archive")
    subset.add_argument("--benchmarks-only", action="store_true", help="Skip the GEMM archive")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--record", default="")
    args = parser.parse_args()
    checksums = {file: sha for sha, file in (line.split() for line in
                 (ROOT / "SHA256SUMS").read_text().splitlines() if line.strip())}
    # Keep existing microbenchmark installations and add GEMM independently.
    prefix = Path(args.kind)
    if not args.gemm_only:
        name = NAMES[args.kind]
        install(args, name, prefix, checksums[name])
    if not args.benchmarks_only:
        gemm = f"{args.kind}_gemm_traces.zip"
        install(args, gemm, prefix / "vck190/gemm", checksums[gemm])


if __name__ == "__main__":
    main()
