"""Trace discovery and metadata helpers from the original VCK190 analysis."""
from __future__ import annotations

import json
import re
import signal
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path


# From observe_output_errors.py

JOB_DIR_RE = re.compile(
    r"^(?P<voltage_set>.+)__f(?P<frequency_mhz>[^_]+)__k(?P<kernel_id>-?\d+)"
    r"__cr(?P<compute_repeat>-?\d+)__s(?P<seed>-?\d+)$"
)


def ignore_sigint() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)


@dataclass(frozen=True)
class CaptureLayout:
    num_columns: int
    aies_per_column: int
    nsamples: int
    output_qwords_per_iter: int
    aie_start_column: int = 0
    aie_start_row: int = 0

    @property
    def int16_per_plio_word(self) -> int:
        return 4

    @property
    def output_lanes_per_ddr_word(self) -> int:
        return 8

    @property
    def input_plio_words(self) -> int:
        return (self.nsamples + self.int16_per_plio_word - 1) // self.int16_per_plio_word

    @property
    def output_ddr_words_per_column(self) -> int:
        output_plio_words_per_column = self.aies_per_column * self.input_plio_words
        return (
            output_plio_words_per_column + self.output_lanes_per_ddr_word - 1
        ) // self.output_lanes_per_ddr_word

    @property
    def expected_output_bytes(self) -> int:
        return self.output_qwords_per_iter * 8


def parse_metadata(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def require_int(metadata: dict[str, str], key: str) -> int:
    if key not in metadata:
        raise ValueError(f"metadata.txt is missing required key: {key}")
    return int(metadata[key], 0)


def optional_int(metadata: dict[str, str], key: str, default: int) -> int:
    return int(metadata.get(key, str(default)), 0)


def experiment_context(generated_dir: Path, metadata: dict[str, str]) -> dict[str, object]:
    context: dict[str, object] = {
        "experiment_directory": generated_dir.name,
        "kernel_id": optional_int(metadata, "kernel_id", -1),
        "compute_repeat": optional_int(metadata, "compute_repeat", -1),
        "seed": optional_int(metadata, "seed", -1),
    }
    match = JOB_DIR_RE.match(generated_dir.name)
    if match:
        context.update(match.groupdict())
        context["directory_kernel_id"] = int(match.group("kernel_id"))
        context["directory_compute_repeat"] = int(match.group("compute_repeat"))
        context["directory_seed"] = int(match.group("seed"))
    return context


def load_layout(generated_dir: Path) -> tuple[dict[str, str], CaptureLayout]:
    metadata_path = generated_dir / "metadata.txt"
    if not metadata_path.exists():
        raise FileNotFoundError(f"missing metadata file: {metadata_path}")

    metadata = parse_metadata(metadata_path)
    layout = CaptureLayout(
        num_columns=require_int(metadata, "num_columns"),
        aies_per_column=require_int(metadata, "aies_per_column"),
        nsamples=require_int(metadata, "nsamples"),
        output_qwords_per_iter=require_int(metadata, "output_qwords_per_iter"),
        aie_start_column=optional_int(metadata, "aie_start_column", 0),
        aie_start_row=optional_int(metadata, "aie_start_row", 0),
    )
    return metadata, layout


def discover_experiment_dirs(root: Path, excluded_root: Path | None = None) -> list[Path]:
    return sorted(
        path.parent
        for path in root.rglob("metadata.txt")
        if "postprocess_reports" not in path.parts
        and (
            excluded_root is None
            or (excluded_root not in path.parents and path != excluded_root)
        )
    )


def grouped_experiment_plots_dir(plots_root: Path, experiment_dir: Path) -> Path:
    match = JOB_DIR_RE.match(experiment_dir.name)
    if not match:
        return plots_root / experiment_dir.name
    return (
        plots_root
        / f"kernel_{match.group('kernel_id')}"
        / match.group("voltage_set")
        / experiment_dir.name
    )



# From process_output_errors.py

def require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError(
            "Parquet output requires pyarrow. Install it with: pip install pyarrow"
        ) from error
    return pa, pq


def experiment_is_complete(output_dir: Path) -> bool:
    return (output_dir / "_SUCCESS").exists() or (output_dir / "_EMPTY").exists()


def terminate_process_pool(executor: ProcessPoolExecutor) -> None:
    processes = list(executor._processes.values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    executor.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        process.join(timeout=1.0)
        if process.is_alive():
            process.kill()



# From workload/process_output_errors_by_workload.py

@dataclass(frozen=True)
class WorkloadRoot:
    label: str
    traces_root: Path
    workload_kernel_id: int

    @property
    def processed_root_name(self) -> str:
        return self.label


def discover_workload_roots(campaign_root: Path, ubench_dir_name: str) -> list[WorkloadRoot]:
    roots: list[WorkloadRoot] = []
    for traces_root in sorted(campaign_root.glob(f"*/{ubench_dir_name}")):
        if not traces_root.is_dir():
            continue
        if not discover_experiment_dirs(traces_root):
            continue
        roots.append(
            WorkloadRoot(
                label=traces_root.parent.name,
                traces_root=traces_root,
                workload_kernel_id=len(roots),
            )
        )
    return roots


def processed_experiment_dir(processed_root: Path, workload: WorkloadRoot, experiment_dir: Path) -> Path:
    return grouped_experiment_plots_dir(processed_root / workload.processed_root_name, experiment_dir)


def stamp_workload_metadata(output_dir: Path, workload: WorkloadRoot) -> None:
    metadata_path = output_dir / "metadata.json"
    if not metadata_path.exists():
        return
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["workload"] = workload.label
    metadata["workload_kernel_id"] = workload.workload_kernel_id
    metadata["workload_traces_root"] = str(workload.traces_root)
    context = metadata.setdefault("context", {})
    context["workload"] = workload.label
    context["workload_kernel_id"] = workload.workload_kernel_id
    context["workload_traces_root"] = str(workload.traces_root)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

