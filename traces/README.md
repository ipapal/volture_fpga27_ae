# VOLTURE trace datasets

The [root README](../README.md#reproduce-the-paper-results) describes how to
download and process the raw and processed ZIPs. Place them in
`traces/archives/` and leave them compressed. Make verifies the checksums in
[SHA256SUMS](SHA256SUMS) and extracts the required datasets.

| Archive | Download | Extracted files |
| --- | ---: | ---: |
| `processed_traces.zip` | 236.29 MB | 772.90 MB |
| `raw_microbenchmark_traces.zip` | 3.31 GB | 19.28 GB |
| `processed_gemm_traces.zip` | 17.63 KB | 50 KB |
| `raw_gemm_traces.zip` | 29.68 MB | 31.40 MB |

Set `TRACE_ROOT` to an absolute path containing an `archives/` directory
to store the datasets on another disk. The board and campaign layout is
specified in [campaigns.mk](../src/trace_processor/campaigns.mk).

The raw microbenchmark workflow processes 2,279 non-reference attempts
across 12 campaigns, plus the two power-log campaigns. Empty captures
represent attempted runs without records. Completed summaries are reused
on subsequent runs. Use `make figure7 PROCESSED_ROOT="$PWD/trace_processor/output"`
from `src/` to plot from locally generated summaries.
