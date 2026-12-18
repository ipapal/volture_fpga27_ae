# Render the paper figures and purity table from simulator profiles.
PYTHON ?= python3
REPORT_ROOT ?= ../benchmarks/profiling/reports/int16
OUT ?= output
FIGURES := $(abspath ../figures)
export MPLCONFIGDIR ?= $(abspath $(OUT)/.matplotlib)

.PHONY: aie figure5 figure6 table1
aie:
	$(PYTHON) aie/collect.py --reports "$(REPORT_ROOT)" --out "$(OUT)/aie/profile_counts.csv"
	$(PYTHON) -B aie/plot.py "$(OUT)/aie/profile_counts.csv" --out "$(FIGURES)"

figure5 figure6:
	$(PYTHON) aie/collect.py --figure $@ --reports "$(REPORT_ROOT)" --out "$(OUT)/aie/$@_counts.csv"
	$(PYTHON) -B aie/plot.py --figure $@ "$(OUT)/aie/$@_counts.csv" --out "$(FIGURES)"

table1:
	$(PYTHON) aie/collect.py --target table1 --reports "$(REPORT_ROOT)" \
		--out "$(OUT)/aie/table1_counts.csv" --table-out "$(FIGURES)/table1.csv"

