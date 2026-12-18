# VOLTURE artifact. Run from src/ with the selected board’s Vitis environment.
.DEFAULT_GOAL := help
include plots_generator/undervolting/figures.mk
.PHONY: help benchmark-characterization figure5 figure6 table1 profile-512 profile-16-128

help:
	@echo "make benchmark-characterization  Generate VCK190 Figures 5 and 6 and Table 1"
	@echo "make benchmark-analysis  Process raw microbenchmark traces (JOBS=14) and generate Figures 7 through 16"
	@echo "make gemm-analysis  Process raw GEMM traces and generate Figures 17 through 19"
	@echo "make figures-from-processed-traces  Generate Figures 7 through 19 from both processed archives"
	@echo
	@echo "make figure5    Instruction breakdown (CR 512)"
	@echo "make figure6    Instructions and VLIW utilization (CR 16, 128, 512)"
	@echo "make table1     Benchmark purity (CR 16, 128, 512)"
	@echo "Set JOBS=N to run up to N simulations concurrently."
	@echo
	@echo "make undervolting-figures  Generate Figures 7 through 19 from processed data"
	@echo "make gemm-figures  Generate Figures 17 through 19 from installed summaries"
	@echo "make figure17  Plot GEMM BER using 100 runs per workload and voltage"
	@echo "make process-gemm  Rebuild only the GEMM summaries from installed raw data"
	@echo "Individual targets are $(UV_FIGURES)"
	@echo "make download-processed-traces  Install the data for Figures 7 through 19"
	@echo "make download-raw-traces  Install the optional raw measurements"
	@echo "make preview-traces  Check raw capture discovery"
	@echo "make process-traces  Process the raw dataset or select CAMPAIGN=<id>"
	@echo
	@echo "make xclbin-int16       All INT16 benchmarks on 400 AIEs"
	@echo "make xclbin-fp32        All FP32 benchmarks on 400 AIEs"
	@echo "make xclbin-sizes       INT16 on 80, 160, 240, 320 and 400 AIEs"
	@echo "make xclbin-placements  INT16 on 80 AIEs at columns 0, 10, 20, 30 and 40"
	@echo "make xclbin-all         All four VCK190 groups with matching Arm hosts"
	@echo "make hosts              Arm hosts for all VCK190 configurations"
	@echo "make xclbin-vek280-int16  All 27 INT16 kernels on 304 AIE-ML tiles (Vitis 2025.2)"
	@echo "make xclbin-vek280-mac    Only the Figure 16 MAC kernel and host (Vitis 2025.2)"
	@echo "Use DRY_RUN=1 to preview a hardware target. Final outputs: $(XCLBIN_ROOT)"
	@echo "Set CLEAN_AIE_WORK=0 to retain all AIE intermediates after packaging."
	@echo
	@echo "make clean          Remove local figures, profiles, projects, XCLBINs and hosts"
	@echo "make clean-figures  Remove plots and tables, keeping the profiles"
	@echo "make clean-traces   Remove extracted traces and local replay data, keeping archives"
	@echo "make clean-projects Remove local projects and profiles, keeping src/xclbins/"
	@echo "Use DRY_RUN=1 to preview cleanup. Custom output roots are left alone."

# Only clean known local outputs. Never pass a user-supplied scratch root to rm.
.PHONY: clean clean-figures clean-traces clean-projects check-clean-paths
override clean_rm := $(if $(filter 1,$(DRY_RUN)),echo "[DRY] Would remove",rm -rf --)
override figure_files := figure5.pdf figure6.pdf table1.csv $(addsuffix .pdf,$(UV_FIGURES))

check-clean-paths:
	@for dir in figures trace_processor plots_generator plots_generator/aie benchmarks benchmarks/profiling; do \
		if test -L "$$dir"; then echo "Refusing to clean through symlink $$dir" >&2; exit 1; fi; \
	done

clean: clean-figures clean-projects
	@$(clean_rm) xclbins

clean-figures: check-clean-paths
	@$(clean_rm) $(addprefix figures/,$(figure_files))
	@$(clean_rm) plots_generator/output plots_generator/aie/__pycache__

# Opt in separately from clean. Never remove the archives or a custom data root.
clean-traces: check-clean-paths
	@for dir in ../traces trace_processor/output; do \
		if test -L "$$dir"; then echo "Refusing to clean through symlink $$dir" >&2; exit 1; fi; \
	done
	@$(clean_rm) ../traces/raw ../traces/processed
	@$(clean_rm) trace_processor/output/vck190 trace_processor/output/vek280

clean-projects: check-clean-paths
	@$(clean_rm) trace_processor/build benchmarks/build benchmarks/profiling/reports \
		benchmarks/__pycache__ benchmarks/profiling/__pycache__

benchmark-characterization: figure5 figure6 table1

figure5: profile-512
figure6 table1: profile-512 profile-16-128

figure5 figure6 table1:
	$(MAKE) -C plots_generator $@

profile-512:
	$(MAKE) -C benchmarks profile DTYPE=int16 REPEATS=512 IDS= RESUME=1

profile-16-128:
	$(MAKE) -C benchmarks profile DTYPE=int16 REPEATS="16 128" IDS= RESUME=1

# Render multiple requested panels in one submake so Figures 7 and 8 share data.
.PHONY: gemm-figures process-gemm $(UV_FIGURES) undervolting-figures render-undervolting preview-traces process-traces
$(UV_FIGURES) undervolting-figures gemm-figures: render-undervolting
render-undervolting:
	$(MAKE) -C plots_generator/undervolting $(filter $(UV_FIGURES) undervolting-figures gemm-figures,$(MAKECMDGOALS))

TRACE_ROOT ?= $(abspath ../traces)
ZENODO_RECORD ?=

# Keep installation, replay and plotting in order even with parallel Make.
TRACE_WORKFLOWS := benchmark-analysis gemm-analysis figures-from-raw-traces figures-from-processed-traces
.PHONY: $(TRACE_WORKFLOWS)
ifeq ($(DRY_RUN),1)
$(TRACE_WORKFLOWS):
	$(MAKE) -n $@ DRY_RUN=0
else
benchmark-analysis gemm-analysis figures-from-raw-traces: PROCESSED_ROOT ?= $(CURDIR)/trace_processor/output
benchmark-analysis figures-from-raw-traces: JOBS ?= 14
benchmark-analysis:
	$(PYTHON) -B trace_processor/install.py raw --benchmarks-only --root "$(TRACE_ROOT)" --record "$(ZENODO_RECORD)"
	$(MAKE) -C trace_processor process-benchmarks JOBS="$(JOBS)" PROCESSED_ROOT="$(PROCESSED_ROOT)"
	$(MAKE) -C plots_generator/undervolting $(BENCHMARK_FIGURES) PROCESSED_ROOT="$(PROCESSED_ROOT)"

gemm-analysis:
	$(PYTHON) -B trace_processor/install.py raw --gemm-only --root "$(TRACE_ROOT)" --record "$(ZENODO_RECORD)"
	$(MAKE) process-gemm PROCESSED_ROOT="$(PROCESSED_ROOT)"
	$(MAKE) gemm-figures PROCESSED_ROOT="$(PROCESSED_ROOT)"

figures-from-raw-traces: download-raw-traces
	$(MAKE) process-traces JOBS="$(JOBS)" PROCESSED_ROOT="$(PROCESSED_ROOT)"
	$(MAKE) undervolting-figures PROCESSED_ROOT="$(PROCESSED_ROOT)"

figures-from-processed-traces: download-processed-traces
	$(MAKE) undervolting-figures PROCESSED_ROOT="$(TRACE_ROOT)/processed"
endif

.PHONY: download-processed-traces download-raw-traces
download-processed-traces download-raw-traces:
	$(PYTHON) -B trace_processor/install.py $(patsubst download-%-traces,%,$@) \
		--root "$(TRACE_ROOT)" --record "$(ZENODO_RECORD)"

# A campaign or experiment selector limits processing to a single campaign.
trace_scope := $(if $(strip $(CAMPAIGN)$(EXPERIMENT)$(TRACES_DIR)),,-all)
preview-traces:
	$(MAKE) -C trace_processor preview$(trace_scope)

process-gemm:
	$(MAKE) -C trace_processor $(if $(filter 1,$(DRY_RUN)),-n) process-gemm

process-traces:
	$(MAKE) -C trace_processor $(if $(filter 1,$(DRY_RUN)),preview,process)$(trace_scope)

# Hardware builds use separate project and deployment directories per configuration.
PYTHON ?= python3
HW_BUILD_ROOT ?= $(CURDIR)/benchmarks/build
XCLBIN_ROOT ?= $(CURDIR)/xclbins
AIE_JOBS ?= 1
FULL_JOBS ?= 1
CLEAN_AIE_WORK ?= 1
SIZE_TARGETS := $(addprefix xclbin-int16-,10c 20c 30c 40c 50c)
PLACEMENT_TARGETS := $(addprefix xclbin-placement-,0 10 20 30 40)

.PHONY: xclbin-int16 xclbin-fp32 xclbin-sizes xclbin-placements xclbin-all hosts
.PHONY: $(SIZE_TARGETS) $(PLACEMENT_TARGETS)

# The 400-AIE point shares its Make prerequisite with the full INT16 suite.
xclbin-all: xclbin-int16 xclbin-fp32 xclbin-sizes xclbin-placements
xclbin-int16: xclbin-int16-50c
xclbin-sizes: $(SIZE_TARGETS)
xclbin-placements: $(PLACEMENT_TARGETS)

# Arguments: board, precision, column count, optional starting column, optional variant.
config_path = $(1)/$(2)/$(3)c$(if $(4),_x$(4))
define hardware_batch
$(PYTHON) -u benchmarks/run_batch_phased.py $(2) --board $(1) --columns $(3) $(if $(4),--start-col $(4)) $(if $(5),--variant $(5)) \
	--projects-root "$(abspath $(HW_BUILD_ROOT))/$(call config_path,$(1),$(2),$(3),$(4))" \
	--artifact-dir "$(abspath $(XCLBIN_ROOT))/$(call config_path,$(1),$(2),$(3),$(4))" \
	--aie-jobs $(AIE_JOBS) --full-jobs $(FULL_JOBS) \
	$(if $(filter 1,$(HOST_ONLY)),--shared-target common-host --skip-aie --skip-full,--full-target package $(if $(filter 1,$(CLEAN_AIE_WORK)),--clean-aie-work)) \
	$(if $(filter 1,$(DRY_RUN)),--dry-run)
endef

$(SIZE_TARGETS): xclbin-int16-%c:
	$(call hardware_batch,vck190,int16,$*)

xclbin-fp32:
	$(call hardware_batch,vck190,fp32,50)

$(PLACEMENT_TARGETS): xclbin-placement-%:
	$(call hardware_batch,vck190,int16,10,$*)

hosts:
	$(MAKE) xclbin-all HOST_ONLY=1


# VEK280 uses a separate Vitis environment and the full 38 x 8 AIE-ML array.
.PHONY: xclbin-vek280-int16 xclbin-vek280-mac
xclbin-vek280-int16:
	$(call hardware_batch,vek280,int16,38)

xclbin-vek280-mac:
	$(call hardware_batch,vek280,int16,38,,aie_ml_long_vector_03_i16_mac16_gemmstyle_long_2i1o)
