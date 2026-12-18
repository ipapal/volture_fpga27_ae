# Hardware batches sample the same columns that the INT16 graph occupies.
include Makefile

ifeq ($(BOARD)/$(DTYPE),vck190/int16)
HOST_FIRST_COL := $(if $(UBENCH_START_COL),$(UBENCH_START_COL),(50-$(UBENCH_NUM_COLUMNS)))
$(COMMON)/host/common/aie_perf.o: HOST_FLAGS += '-DAIE_UTIL_DEFAULT_COL_BASE=$(HOST_FIRST_COL)'
$(COMMON)/host/common/aie_perf.o: hardware.mk
endif
