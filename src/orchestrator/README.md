# Optional hardware experiments

Use the [root README](../../README.md#reproduce-the-paper-results) to reproduce
the paper from supplied traces. To collect new measurements, use a VCK190
or VEK280 with the matching hosts and XCLBINs from the Zenodo bundle.

## 1. Deploy

**VCK190 prebuilt SD cards.** Flash the images in `prebuilt/sd_cards/` with
balenaEtcher onto two separate SD cards (16 GB or larger). The images contain
the required code, dependencies and binaries.

| Image | Target |
| --- | --- |
| `vck190_main.img` (14 GiB) | MAIN, the FPGA board's Linux system (PetaLinux 2023.2) |
| `vck190_sc.img` (3 GiB) | SC, the system controller (PetaLinux 2024.2) |

Boot both systems using serial consoles at 115200 baud (8N1). Set a password
at the first-boot prompt and log in as `petalinux`. Use `ip -4 addr` on MAIN
to find its address.

Generate a fresh SSH key pair on the SC and copy the printed public key.

```bash
ssh-keygen -t ed25519 -N '' -C volture-sc -f ~/.ssh/id_ed25519
cat ~/.ssh/id_ed25519.pub
```

On MAIN, run `sudo /etc/volture/pair` and paste the public key when prompted.
Keep the private key on the SC. Compare the host fingerprint printed by
the helper when connecting from the SC for the first time.

```bash
ssh -i ~/.ssh/id_ed25519 root@MAIN_IP 'command -v xbutil'
```

**Manual deployment (either board).** From the extracted bundle root, merge
the matching binaries into the MAIN directory.

```bash
BOARD=vck190  # or vek280
cp -a "prebuilt/hosts/$BOARD/." "prebuilt/xclbin/$BOARD/." src/orchestrator/main_system/
```

Copy `main_system/` to `/home/petalinux/` on MAIN and `system_controller/`
to `/home/petalinux/` on the SC, preserving executable permissions. MAIN
requires compatible XRT, Zstd and AIE runtime libraries. On SC, install
the packages in `requirements.txt` with `python3 -m pip install -r requirements.txt`
and ensure `sc_app` is available. Generate an SSH key on SC and authorize
its public key in the configured user's `~/.ssh/authorized_keys` on MAIN.
Verify prompt-free SSH access and the availability of `xbutil` (VCK190)
or `xrt-smi` (VEK280).

## 2. Configure and run a campaign

On the SC, the default configuration is `vck190_int16_mac.toml`. It runs
four INT16 benchmarks at 1250 MHz with uniform inputs and 16, 128 and 512
compute repeats (96 scheduled jobs including nominal references).

| Configuration in `system_controller/` | Experiment |
| --- | --- |
| `vck190_int16_mac.toml` | Default short campaign |
| `vck190_int16.toml` | INT16 input distributions |
| `vck190_fp32.toml` | FP32 |
| `vck190_int16_frequency.toml` | Frequency sweep |
| `vck190_int16_aie_count.toml` | AIE count (layouts `10c`, `20c`, `30c`, `40c`) |
| `vck190_int16_aie_placement.toml` | Placement (layouts `10c_x0` through `10c_x40` in steps of 10) |
| `vck190_int16_power.toml` | Power measurements |
| `vek280_int16.toml` | VEK280 INT16 MAC |

Edit `[versal].host` to MAIN's IP address and check `user` and `ssh_key`.
Configure `[vars].main_system_dir` and `results_root` on MAIN as needed.
Change the selected kernels, input profiles, compute repeats and seeds
under `[sweep]` and `[input_data]`. Use a matching layout and host binary.
Review the reference voltage, voltage sweep and safety settings before
running, and check board settings after completion or interruption.

Traces default to `/home/petalinux/traces/<datetime>/<kernel>/ubench_output/`
on MAIN. Two 16 GB cards are sufficient for short runs, with about 8.6 GiB
free on MAIN initially. For full campaigns, use a large writable NFS mount
on MAIN at `/home/petalinux/traces` or change `[vars].results_root` while
retaining its `/{datetime}/{kernel}` suffix.

On the SC, select a configuration and preview before running.

```bash
cd ~/system_controller
export CAMPAIGN=vck190_int16_mac.toml
make dry_run
make init
make run LIMIT=1
make status
```

The first job collects a nominal reference. Continue with `make run`. Use `make report` for the voltage summary, `make resume` after an
interruption and `make retry_failed` for failed jobs. Progress is in
`state/` and logs are in `campaign_runs/`. To start a new sweep of the
same configuration, archive its state or run `make clean` before `make init`.

For power measurements, select `vck190_int16_power.toml`, check `power.toml`
and I²C access, and use `make power_dry_run`, `make power_init`,
`make power_run LIMIT=1` and `make power_status`.

## 3. Process new traces

After the default INT16 campaign, find the run timestamp on the SC.

```bash
awk -F, 'NR == 2 {print $4}' state/vck190_int16_sample.csv
```

Copy the entire timestamp directory from MAIN to a Linux workstation,
including the nominal references and metadata. For example, on the
workstation create `$HOME/volture-runs/raw` and run the following on MAIN,
using your timestamp and workstation SSH address.

```bash
RUN=20261217_120000
scp -r "/home/petalinux/traces/$RUN" user@WORKSTATION_IP:volture-runs/raw/
```

You can also copy the directory directly from the SD card or NFS storage.
Keep individual `.zst` captures compressed. On the workstation, install
the dependencies from the root README and run from `src/`.

```bash
RUN=20261217_120000
RAW="$HOME/volture-runs/raw/$RUN"
RESULTS="$HOME/volture-runs/results/$RUN"
make preview-traces INT16="$RUN" TRACES_DIR="$RAW" PROCESSED_ROOT="$RESULTS/processed"
make process-traces INT16="$RUN" TRACES_DIR="$RAW" PROCESSED_ROOT="$RESULTS/processed" JOBS=2
make figure7 figure9 INT16="$RUN" PROCESSED_ROOT="$RESULTS/processed" \
    OUT="$RESULTS/plots" FIGURES="$RESULTS/figures"
```

Confirm matching references in the preview before running `make process-traces`. The two
plots are saved in `$RESULTS/figures/`. Check the SC status and the
intermediate CSVs when interpreting missing captures. Results may vary
between boards.
