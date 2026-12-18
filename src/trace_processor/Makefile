PROCESSED_ROOT ?= $(CURDIR)/output
include campaigns.mk

CAMPAIGN ?= $(INT16)
JOBS ?= 1
SCANNER := build/process_v5_summary_fast
PYTHON ?= python3
$(INT16):=vck190/int16
$(FP32):=vck190/fp32
$(VEK280):=vek280/int16
$(foreach c,$(ALLOCATIONS),$(eval $(c):=vck190/variable_aie_count))
$(foreach c,$(PLACEMENTS),$(eval $(c):=vck190/variable_aie_placement))
GROUP := $($(CAMPAIGN))
TRACES_DIR ?= $(RAW_ROOT)/$(GROUP)/$(CAMPAIGN)

.PHONY: process preview process-all process-benchmarks preview-all power
process: $(SCANNER)
process preview:
	@test -n "$(GROUP)" || { echo "Unknown CAMPAIGN $(CAMPAIGN)"; exit 1; }
	$(PYTHON) -B process_output_errors_by_workload_summary_cpp.py "$(TRACES_DIR)" \
		--processed-dir "$(PROCESSED_ROOT)/$(GROUP)/$(CAMPAIGN)" --scanner $(SCANNER) \
		--reference-source capture --reference-campaign-root "$(TRACES_DIR)" \
		--frequency-mhz 1250 --experiment-workers $(JOBS) \
		$(if $(filter-out $(ALLOCATIONS),$(CAMPAIGN)),--write-iteration-aie-summary) \
		$(if $(filter $(FP32) $(VEK280),$(CAMPAIGN)),--write-iteration-summary) \
		$(if $(EXPERIMENT),--experiment "$(EXPERIMENT)") $(if $(filter preview,$@),--dry-run) $(PROCESS_FLAGS)

$(SCANNER): process_v5_summary_fast.cpp
	mkdir -p build
	$(CXX) -std=c++17 -O3 -Wall -Wextra -pedantic $< -o $@

# Figure 8 reads the original power logs directly.
power:
	mkdir -p "$(PROCESSED_ROOT)/vck190/power"
	@set -e; for campaign in $(POWER); do \
		cp -R "$(RAW_ROOT)/vck190/power/$$campaign" "$(PROCESSED_ROOT)/vck190/power/"; \
	done

.PHONY: process-gemm
process-gemm:
	$(PYTHON) -B gemm/process.py "$(RAW_ROOT)/vck190/gemm" "$(PROCESSED_ROOT)/vck190/gemm"

process-all: process-benchmarks process-gemm
process-benchmarks: power
preview-all process-benchmarks:
	@set -e; for campaign in $(CAMPAIGNS); do \
		$(MAKE) $(if $(filter preview-all,$@),preview,process) CAMPAIGN="$$campaign"; \
	done
