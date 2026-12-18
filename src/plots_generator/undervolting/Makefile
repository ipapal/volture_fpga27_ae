include ../../trace_processor/campaigns.mk
.DEFAULT_GOAL := undervolting-figures
PYTHON ?= python3
OUT ?= $(abspath ../output/undervolting)
FIGURES ?= $(abspath ../../figures)
VCK := $(PROCESSED_ROOT)/vck190
I := $(VCK)/int16/$(INT16)
F := $(VCK)/fp32/$(FP32)
ALLOCATION_ROOT := $(VCK)/variable_aie_count
PLACEMENT_ROOT := $(VCK)/variable_aie_placement
V := $(PROCESSED_ROOT)/vek280/int16/$(VEK280)
MAC0 := long_vector_03_i16_mac16_gemmstyle_long_2i1o
export PYTHONPATH := $(CURDIR):$(CURDIR)/plots_cleanup_v1
export MPLCONFIGDIR := $(OUT)/.matplotlib
export MPLBACKEND := Agg
PLOT := $(PYTHON) -B plots_cleanup_v1/plot_
DIR = $(OUT)/$@
SAVE = cp -- "$(DIR)/$(1)" "$(FIGURES)/$@.pdf"

include figures.mk
.PHONY: undervolting-figures $(UV_FIGURES)
undervolting-figures: $(UV_FIGURES)
$(UV_FIGURES): | $(FIGURES)
$(FIGURES):
	mkdir -p "$@"

figure7:
	$(PLOT)benchmark_voltage_regions.py "$(I)" --processed-dir "$(I)" --plots-dir "$(DIR)"
	$(call SAVE,benchmark_voltage_regions.pdf)

figure8: figure7
	$(PLOT)power_gains_by_group_with_voltage_regions.py "$(VCK)/power/$(firstword $(POWER))" \
		--additional-campaign-dir "$(VCK)/power/$(lastword $(POWER))" --hide-theoretical --plots-dir "$(DIR)" \
		--voltage-regions-csv "$(OUT)/figure7/csv/benchmark_voltage_regions_inferred_regions.csv"
	$(call SAVE,figure8.pdf)

figure9:
	$(PLOT)benchmark_ber_by_voltage.py "$(I)" --plots-dir "$(DIR)" --voltage-count 999 --y-scale log --ber-floor 1e-14
	$(call SAVE,benchmark_ber_by_voltage.pdf)

figure10:
	$(PLOT)int16_ber_by_allocated_aies.py "$(I)" --plots-dir "$(DIR)" --voltage-count 999 \
		$(foreach c,$(ALLOCATIONS),--allocation-processed-dir "$(ALLOCATION_ROOT)/$(c)") \
		--input-distribution-regex '^inpuniform_common_max512$$' \
		--benchmark-regex '^long_vector_(03_i16_mac16_gemmstyle_long_2i1o|04_i16_msc16_gemmstyle_long_2i1o|06_i16_mac16_pure_long_2i1o)$$' \
		--output-name int16_mac_msc_ber_by_allocated_aies.pdf --csv-name int16_mac_msc_ber_by_allocated_aies.csv
	$(call SAVE,int16_mac_msc_ber_by_allocated_aies.pdf)

figure11a figure12a:
	$(PLOT)paper_tile_heatmaps.py "$(I)" --plots-dir "$(DIR)" --figure $(patsubst figure%,%,$@)
	$(call SAVE,$@.pdf)

figure11b:
	$(PLOT)variable_placement_comparison_compact.py --plots-dir "$(DIR)" --benchmark-regex "$(MAC0)" \
		$(foreach c,$(PLACEMENTS),--processed "$(lastword $(subst _, ,$(c)))=$(PLACEMENT_ROOT)/$(c)") \
		--heatmap-voltage VCCINT_0.6V
	$(call SAVE,variable_placement_ieee_single_row/variable_placement_ieee_single_row_$(MAC0)_VCCINT_0.6V.pdf)

figure12b:
	$(PLOT)iteration_aie_bitflip_binary_heatmap.py "$(PLACEMENT_ROOT)/$(lastword $(PLACEMENTS))" \
		--plots-dir "$(DIR)" --aie-count 80 --benchmark "$(MAC0)" --voltage VCCINT_0.61V --sort-voltage 0.63 --cmap paper
	$(call SAVE,iteration_aie_any_bitflip_heatmap/per_workload/vu_mac16_0/across_iter_heatmap_any_bitflip_vu_mac16_0_VCCINT_0.61V_sorted_by_VCCINT_0.63V_ber.pdf)

figure13:
	$(PLOT)memory_input_distribution_bitflips.py "$(I)" --plots-dir "$(DIR)"
	$(PLOT)memory_input_distribution_bitflips.py "$(I)" --plots-dir "$(DIR)" --benchmark-regex '^long_vector_' \
		--output-name vector_input_distribution_bitflips.pdf --ber-output-name vector_input_distribution_ber.pdf \
		--mre-output-name vector_input_distribution_mre.pdf --csv-name vector_input_distribution_bitflips.csv
	$(PYTHON) -B plots_cleanup_v1/agu_vu_input_distribution_standalone/plot_agu_vu_input_distribution_ber.py \
		--agu-csv "$(DIR)/csv/memory_input_distribution_bitflips.csv" \
		--vu-csv "$(DIR)/csv/vector_input_distribution_bitflips.csv" --output "$(DIR)/agu_vu_input_distribution_ber.pdf"
	$(call SAVE,agu_vu_input_distribution_ber.pdf)

figure14a:
	$(PLOT)int16_fp32_bitflip_count_density.py --int16-processed "$(I)" --fp32-processed "$(F)" --plots-dir "$(DIR)" --voltage-count 999
	$(call SAVE,int16_fp32_bitflip_count_density.pdf)

figure14b:
	$(PLOT)datatype_ber_mre_pearson_scatter.py --int16-processed "$(I)" --fp32-processed "$(F)" --plots-dir "$(DIR)"
	$(call SAVE,ber_mre_pearson_scatter_by_datatype.pdf)

figure15a:
	$(PLOT)fp32_field_bitflip_probability_by_input_bar.py "$(F)" --plots-dir "$(DIR)" --voltage-count 999
	$(call SAVE,fp32_field_bitflip_probability_by_input_bar.pdf)

figure15b:
	$(PYTHON) -B datatype_exploration/plot_fp32_field_error_up_to_k.py --seed 1 \
		--out "$(DIR)/fp32_field_error_up_to_k4.pdf" --csv "$(DIR)/csv/fp32_field_error_up_to_k4.csv"
	$(call SAVE,fp32_field_error_up_to_k4.pdf)

figure16a:
	$(PYTHON) -B vek280/plot_aie_heatmaps.py --processed-dir "$(V)" --plots-dir "$(DIR)" --voltage VCCINT_0.59V
	$(call SAVE,aie_heatmap__aie_ml_$(MAC0)__inpuniform_common_max512__512__1250.0__1__0.pdf)

figure16b:
	$(PYTHON) -B vek280/plot_mac_bitflip_probability_seaborn.py --vck190-processed "$(I)" \
		--vek280-processed "$(V)" --output "$(DIR)/figure16b.pdf"
	$(call SAVE,figure16b.pdf)

.PHONY: gemm-figures
gemm-figures: $(GEMM_FIGURES)
GEMM_DATA := $(VCK)/gemm
GEMM_PANELS := --gemm 768 1024 128 --gemm 1536 2048 1024 --voltage voltage_0V62

figure17:
	$(PYTHON) -B ../gemm/plot_ber.py "$(GEMM_DATA)/counts.csv" --output "$(DIR)/ber_by_gemm_voltage.pdf"
	$(call SAVE,ber_by_gemm_voltage.pdf)

figure18:
	$(PYTHON) -B ../gemm/plot_bitflip_percentage.py "$(GEMM_DATA)" $(GEMM_PANELS) \
		--output "$(DIR)/aie_gemm_bitflip_comparison_scatter_percent.pdf"
	$(call SAVE,aie_gemm_bitflip_comparison_scatter_percent.pdf)

figure19:
	$(PYTHON) -B ../gemm/plot_aie_probability_comparison.py "$(GEMM_DATA)" $(GEMM_PANELS) \
		--placement "$(GEMM_DATA)/placement.json" --output "$(DIR)/gemm_aie_probability_comparison.pdf"
	$(call SAVE,gemm_aie_probability_comparison.pdf)
