# VOLTURE (FPGA'27) artifact evaluation

This artifact reproduces Figures 5–19 and Table 1 of the paper through three
independent workflows. Figures 5–6 and Table 1 use AIE simulation, and
Figures 7–19 use the supplied experimental traces. All reproduction
workflows can run without physical FPGA hardware. 
We additionally provide all the source code and scripts to build the hardware designs. 
We also provide prebuilt SD cards if someone wants to deploy VOLTURE on their own versal boards.

## Reproduce the paper results

### 1. Setup

Use Linux, Bash, GNU Make, Python 3.10, a C++17 compiler, `zstdcat` and
`unzip`. Choose one of the following two options to obtain the artifact.

#### Option A — Full Zenodo artifact

Download `volture_fpga27_ae-zenodo.zip` (7.29 GB) from
[Zenodo (DOI 10.5281/zenodo.25306380)](https://doi.org/10.5281/zenodo.25306380).
The bundle includes the source code, raw and processed traces, prebuilt
hardware binaries and SD card images. Allow about 28 GB for extraction,
plus workspace for the selected workflow.

From the download directory, run

```bash
unzip volture_fpga27_ae-zenodo.zip
cd volture_fpga27_ae
```

Continue to the dependency installation below. All required traces are
already included.

#### Option B — GitHub repository and Zenodo traces

GitHub contains the source code and scripts. Figures 5–6 and Table 1 can
be generated directly from a checkout. Figures 7–19 require the trace
archives from Zenodo.

Clone the repository.

```bash
git clone https://github.com/ipapal/volture_fpga27_ae.git
cd volture_fpga27_ae
```

For Figures 7–19, download `volture_fpga27_ae-zenodo.zip` from
[Zenodo](https://doi.org/10.5281/zenodo.25306380). From the repository root,
extract only the four trace ZIPs into `traces/archives/`, replacing the
example path with your download location.

```bash
mkdir -p traces/archives
unzip -j /path/to/volture_fpga27_ae-zenodo.zip \
    'volture_fpga27_ae/traces/archives/*.zip' -d traces/archives/
```

Leave the individual [trace ZIPs](traces/README.md) compressed. Make
verifies their checksums and extracts the data required by each workflow.

#### Install dependencies (both options)

Start from the `volture_fpga27_ae/` directory obtained above.
Optionally, create a Python virtual environment from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the Python dependencies and run the following reproduction commands
from `src/`.

```bash
cd src
python3 -m pip install -r plots_generator/undervolting/requirements.txt
```

### 2. Benchmark characterization (Figures 5–6 and Table 1)

Requires Vitis 2023.2, the VCK190 base DFX platform and AIE compiler and
simulator licenses. Adjust the toolchain path if needed.

```bash
source /opt/Xilinx/Vitis/2023.2/settings64.sh
make benchmark-characterization JOBS=1
```

Allow roughly 1–2 hours for the 66 simulations. Increase `JOBS` to match
available CPU cores and RAM (for example, 32 workers with more than 40 GB
of available RAM). Per-experiment logs are in
`benchmarks/profiling/reports/int16/cr<repeat>/logs/`.
Set `PROFILE_BUILD_ROOT` to use a different scratch directory.

The default platform is `xilinx_vck190_base_dfx_202320_1` under
`$XILINX_VITIS/base_platforms`. For a custom installation, set
`PLATFORM_REPO_PATHS` to the directory containing the platform folder,
or set `PLATFORM` to the full `.xpfm` path. Arm sysroots and Linux
images are required only for optional hardware builds.

### 3. Microbenchmark undervolting (Figures 7–16)

Requires `raw_microbenchmark_traces.zip` (3.31 GB). Make compiles the C++17
trace processor automatically. Allow 30–60 minutes, about 25 GB of workspace
and 16 GB of RAM with the default 14 workers. On smaller systems, use
`JOBS=2`.

```bash
make benchmark-analysis
```

### 4. GEMM undervolting (Figures 17–19)

Requires `raw_gemm_traces.zip` (30 MB). Allow about one minute.

```bash
make gemm-analysis
```

### Faster trace-based reproduction

Use the supplied `processed_traces.zip` and `processed_gemm_traces.zip`
to generate Figures 7–19 in a few minutes.

```bash
make figures-from-processed-traces
```

## Expected figures and table

The three workflows write 20 PDFs and one CSV under `src/figures/`.
Panels with separate files use the corresponding letter in the filename.

- `figures/figure5.pdf` - Instruction mix for each INT16 microbenchmark at 512 compute repeats.
- `figures/figure6.pdf` - Dynamic instruction counts, VLIW utilization and slot occupancy.
- `figures/table1.csv` - Benchmark purity at 16, 128 and 512 compute repeats.
- `figures/figure7.pdf` - Operating, critical and crash voltage regions by benchmark.
- `figures/figure8.pdf` - Measured power reduction across voltage regions for memory, scalar and vector benchmarks.
- `figures/figure9.pdf` - Bit error rate (BER) by benchmark and supply voltage.
- `figures/figure10.pdf` - BER as the number of allocated AI Engines increases.
- `figures/figure11a.pdf` - Per-tile BER across the VCK190 array at three voltages.
- `figures/figure11b.pdf` - BER maps for five placements of the same 80-tile workload.
- `figures/figure12a.pdf` - First iteration with a bit flip on each tile.
- `figures/figure12b.pdf` - Bit flips by iteration and tile for the 80-tile workload at 0.61 V.
- `figures/figure13.pdf` - BER across input distributions for memory and vector benchmarks.
- `figures/figure14a.pdf` - Number of flipped bits per erroneous INT16 and FP32 value.
- `figures/figure14b.pdf` - Correlation between BER and mean relative error for INT16 and FP32.
- `figures/figure15a.pdf` - Measured bit-flip probabilities in FP32 sign, exponent and fraction fields.
- `figures/figure15b.pdf` - Simulated relative error from flipping up to four bits within an FP32 field.
- `figures/figure16a.pdf` - VEK280 vector multiply-accumulate (MAC) BER map at 0.59 V.
- `figures/figure16b.pdf` - Fraction of iterations with bit flips on VCK190 and VEK280 at each board's lowest usable voltage.
- `figures/figure17.pdf` - BER across ten GEMM workloads and three voltages.
- `figures/figure18.pdf` - Percentage of iterations with bit flips at each GEMM output position.
- `figures/figure19.pdf` - GEMM error probabilities mapped to four-tile cascades on the AIE array.

## Cleanup

Run from `src/`.

- `make clean-figures` removes generated figures and tables.
- `make clean-traces` removes extracted traces and local summaries, keeping the ZIPs.
- `make clean` removes generated figures, profiles, hardware projects and built binaries, keeping extracted traces.

## Artifact structure

![VOLTURE benchmark generation, experiment orchestration and trace processing](images/volture_framework.png)

| Directory | Contents |
| --- | --- |
| [src/benchmarks](src/benchmarks/) | AIE kernels, PL datamovers, host programs and build scripts |
| [src/orchestrator](src/orchestrator/README.md) | Hardware experiment instructions and orchestration software |
| [src/trace_processor](src/trace_processor/) | Trace processing and GEMM analysis |
| [src/plots_generator](src/plots_generator/) | Paper figure and table generators |
| [traces](traces/README.md) | Raw and processed datasets from Zenodo |
| `prebuilt/` | Packaged XCLBINs, Arm hosts and SD card images from Zenodo |

## Optional hardware builds

The Zenodo bundle includes prebuilt accelerator binaries and Arm host
programs. Hardware builds can take hours per configuration and days for
the full suite. Allow about 65 GiB for one VCK190 precision and 400 GiB
for all VCK190 configurations with the default cleanup enabled.

Run from `src/` in a fresh shell. Adjust all paths for your installation.
`SYSROOT` must contain the Arm XRT headers and libraries.
`COMMON_IMAGE_VERSAL` must contain `Image` and `rootfs.ext4` (or set
`PKG_IMAGE` and `PKG_ROOTFS` individually).

**VCK190 (Vitis 2023.2)**

```bash
source /opt/Xilinx/Vitis/2023.2/settings64.sh
source /opt/Xilinx/Vitis_HLS/2023.2/settings64.sh
source /opt/Xilinx/Vivado/2023.2/settings64.sh
export PLATFORM_REPO_PATHS="$XILINX_VITIS/base_platforms"
export SYSROOT=/opt/petalinux/2023.2/sysroots/cortexa72-cortexa53-xilinx-linux
export COMMON_IMAGE_VERSAL=/path/to/xilinx-versal-common-v2023.2
make -C benchmarks check-package
make xclbin-int16
```

| Command | VCK190 selection |
| --- | --- |
| `make xclbin-int16` | INT16 on 400 AIEs |
| `make xclbin-fp32` | FP32 on 400 AIEs |
| `make xclbin-sizes` | INT16 on 80, 160, 240, 320 and 400 AIEs |
| `make xclbin-placements` | INT16 on 80 AIEs at five placements |
| `make xclbin-all` | All four groups, 242 distinct XCLBINs |
| `make hosts` | Arm hosts only |

**VEK280 (Vitis 2025.2)**

Supply the custom `vek280_custom_dfx` platform and the corresponding SDK
and common image. The exported platform directory must contain
`vek280_custom_dfx/vek280_custom_dfx.xpfm`.

```bash
source /tools/Xilinx/2025.2/Vitis/settings64.sh
source /tools/Xilinx/petalinux/2025.2/environment-setup-cortexa72-cortexa53-amd-linux
export PLATFORM_REPO_PATHS=/path/to/vek280_custom_dfx/export
export SYSROOT="$SDKTARGETSYSROOT"
export COMMON_IMAGE_VERSAL=/tools/Xilinx/petalinux_components
make -C benchmarks check-package BOARD=vek280
make xclbin-vek280-mac
```

Use `make xclbin-vek280-int16` to build all 27 VEK280 kernels. For either
board, add `DRY_RUN=1` to preview a hardware target. Set `HW_BUILD_ROOT`
to move projects to a larger disk and `XCLBIN_ROOT` to change the default
output directory (`src/xclbins/`). The launcher cleans large AIE
intermediates after successful packaging.

## Extending and reusing VOLTURE

The [hardware experiment guide](src/orchestrator/README.md) explains how to
flash the VCK190 SD card images, configure SSH, collect new traces on
VCK190 or VEK280, and process those traces to generate plots.

VOLTURE's modular design supports additional experiments and kernels.
The bundle includes five mixed INT16 benchmarks for VCK190 configurations
with 10, 20, 30 and 40 AIE columns. To add a kernel with the same interface,
update the corresponding kernel selector, `variants.mk` and `manifest.csv`
in [src/benchmarks/aie](src/benchmarks/aie/). From `src/benchmarks/`, use
`./build.sh int16 --variant <kernel-name>` to build an individual VCK190 kernel.
