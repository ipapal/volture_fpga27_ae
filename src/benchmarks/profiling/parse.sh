#!/usr/bin/env bash
# Extract the assembly and VLIW slot counts from one linked listing or Work tree.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: $0 LISTING_OR_WORK_DIR OUTPUT_DIR" >&2
    exit 2
fi
scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$2"
python3 "$scripts/parse_aie_lst.py" "$1" --csv "$2/instructions.csv" --out-dir "$2/listings"
python3 "$scripts/parse_aie_lst.py" "$1" --include-nop --csv "$2/instructions_with_nop.csv"
python3 "$scripts/clean_aie_instructions.py" "$2/instructions.csv" --out-dir "$2/assembly"
python3 "$scripts/extract_aie_mnemonics.py" "$2/instructions.csv" --out-dir "$2/mnemonics"
python3 "$scripts/analyze_aie_ubench_instructions.py" "$2/instructions_with_nop.csv" --out-dir "$2/analysis"
python3 "$scripts/extract_aie_ubench_features.py" "$2/instructions_with_nop.csv" --out-dir "$2/features"
