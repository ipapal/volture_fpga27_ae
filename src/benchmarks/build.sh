#!/usr/bin/env bash
# Build the shared DMA and host, then compile, link and package each variant.
set -euo pipefail
if [[ ${CLEAN_AIE_WORK:-1} == 1 ]]; then
    set -- "$@" --clean-aie-work
fi
cd "$(dirname "${BASH_SOURCE[0]}")"
exec python3 -u run_batch_phased.py --artifact-dir --aie-jobs "${AIE_JOBS:-1}" \
    --full-jobs "${FULL_JOBS:-1}" "$@"
