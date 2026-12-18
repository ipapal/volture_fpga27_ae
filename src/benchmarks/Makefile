# VCK190 uses Vitis 2023.2 and VEK280 uses Vitis 2025.2. See ../../README.md.
.DEFAULT_GOAL := help
.DELETE_ON_ERROR:
BOARD ?= vck190
DTYPE ?= int16
UBENCH_START_COL ?=
TARGET := hw
ROOT := $(CURDIR)
AIE := $(ROOT)/aie/$(BOARD)/$(DTYPE)
PL := $(ROOT)/pl/$(BOARD)

ifeq ($(BOARD),vek280)
UBENCH_NUM_COLUMNS ?= 38
ifneq ($(DTYPE)/$(UBENCH_NUM_COLUMNS)/$(UBENCH_START_COL),int16/38/)
$(error VEK280 requires INT16, 38 columns and no placement override)
endif
ENABLE_AIE_UTIL ?= 0
PACKET_FLAG := -DUBENCH_PKT_SIZE=4
XILINX_VITIS ?= /tools/Xilinx/2025.2/Vitis
PLATFORM_USE ?= vek280_custom_dfx
SYSROOT ?= /tools/Xilinx/petalinux/2025.2/sysroots/cortexa72-cortexa53-amd-linux
COMMON_IMAGE_VERSAL ?= /tools/Xilinx/petalinux_components
CFG := $(PL)/system_38c_pkt4.cfg
else ifeq ($(BOARD),vck190)
UBENCH_NUM_COLUMNS ?= 50
ifeq ($(filter $(UBENCH_NUM_COLUMNS),10 20 30 40 50),)
$(error UBENCH_NUM_COLUMNS must be 10, 20, 30, 40 or 50)
endif
ENABLE_AIE_UTIL ?= 1
XILINX_VITIS ?= /opt/Xilinx/Vitis/2023.2
PLATFORM_USE ?= xilinx_vck190_base_dfx_202320_1
SYSROOT_PATH ?= /opt/petalinux/2023.2
SYSROOT ?= $(SYSROOT_PATH)/sysroots/cortexa72-cortexa53-xilinx-linux
COMMON_IMAGE_VERSAL ?= $(EDGE_COMMON_SW_PATH)/xilinx-versal-common-v2023.2
CFG := $(PL)/system_pkt4_$(UBENCH_NUM_COLUMNS)c.cfg
else
$(error BOARD must be vck190 or vek280)
endif

ifeq ($(DTYPE),int16)
GRAPH := graph_ubench_pktmerge4
SELECTOR := UBENCH_SELECTED_KERNEL_ID
ifneq ($(UBENCH_START_COL),)
ifneq ($(UBENCH_NUM_COLUMNS),10)
$(error UBENCH_START_COL requires 10 columns)
endif
GRAPH := graph_ubench_pktmerge4_window10
START_FLAG := -DUBENCH_KERNEL_START_COL=$(UBENCH_START_COL)
endif
else ifeq ($(DTYPE),fp32)
GRAPH := graph_ubench_fp32
SELECTOR := UBENCH_V6_LONG_FP32_EXPERIMENT
ifneq ($(UBENCH_START_COL),)
$(error UBENCH_START_COL applies to INT16 only)
endif
else
$(error DTYPE must be int16 or fp32)
endif
include $(AIE)/variants.mk
MAKE_INPUTS := $(MAKEFILE_LIST)

PLATFORM_REPO_PATHS ?= $(XILINX_VITIS)/base_platforms
PLATFORM ?= $(PLATFORM_REPO_PATHS)/$(PLATFORM_USE)/$(PLATFORM_USE).xpfm
PKG_ROOTFS ?= $(COMMON_IMAGE_VERSAL)/rootfs.ext4
PKG_IMAGE ?= $(COMMON_IMAGE_VERSAL)/Image
VPP ?= $(XILINX_VITIS)/bin/v++
AIECOMPILER ?= $(XILINX_VITIS)/aietools/bin/aiecompiler
AIESIMULATOR ?= $(XILINX_VITIS)/aietools/bin/aiesimulator
HOST_CXX ?= $(XILINX_VITIS)/gnu/aarch64/lin/aarch64-linux/bin/aarch64-linux-gnu-g++

CONFIG := $(BOARD)/$(DTYPE)/$(UBENCH_NUM_COLUMNS)c$(if $(UBENCH_START_COL),_x$(UBENCH_START_COL))
PROJECTS_ROOT ?= $(ROOT)/build/$(CONFIG)
OUT := $(abspath $(PROJECTS_ROOT))
COMMON := $(OUT)/common/build/$(TARGET)/aie
PROJECT := $(OUT)/%/build/$(TARGET)/aie
DMA := ubench_column_dma_loop
DMA_SRC := $(PL)/pl_dma_$(UBENCH_NUM_COLUMNS)c_pkt4_2outport.cpp
XO := $(COMMON)/$(DMA).$(TARGET).xo
XSA := ubench_column.$(TARGET).xsa
XCLBIN := ubench_column.$(TARGET).xclbin
VPP_FLAGS := --platform $(PLATFORM) --save-temps -g --jobs 1
AIE_FLAGS := --include=$(AIE) --platform=$(PLATFORM) --pl-freq=230 --workdir=Work --Xelfgen="-j10"
AIE_DEPS := $(wildcard $(AIE)/*.h $(AIE)/[0-9]*.cpp $(AIE)/kernel*.cpp) $(MAKE_INPUTS)

.PHONY: help list common common-pl common-host graph-all xsa-all package-all all
help:
	@echo "make list DTYPE=int16|fp32 (VCK190) or make list BOARD=vek280 (INT16)"
	@echo "make graph-<variant> | xsa-<variant> | package-<variant>"
	@echo "make common | graph-all | xsa-all | package-all"
	@echo "make profile DTYPE=$(DTYPE) [IDS='22 23'] [REPEATS='128'] [JOBS=1]"
	@echo "make profile-figures [JOBS=1] [PROFILE_BUILD_ROOT=/path/to/scratch]"
	@echo "Output directory: $(OUT)"
list:
	@$(foreach v,$(VARIANTS),printf '%2d  %s\n' $(KERNEL_ID_$(v)) $(v);)

common: common-pl common-host
common-pl: $(XO)
$(XO): $(DMA_SRC) Makefile
	mkdir -p $(@D)
	cd $(@D) && $(VPP) --target $(TARGET) --hls.clock 230000000:$(DMA) \
		$(VPP_FLAGS) -c -k $(DMA) $< -o $@

# Shared Arm application for a precision and column count.
HOST := $(ROOT)/host/$(BOARD)/$(DTYPE)
SHARED := $(ROOT)/host/common
HOST_SOURCES := $(wildcard $(HOST)/*.cpp $(SHARED)/*.cpp)
HOST_OBJS := $(patsubst $(ROOT)/host/%.cpp,$(COMMON)/host/%.o,$(HOST_SOURCES))
HOST_FLAGS := -O2 -std=c++17 -D__linux__ -D__PS_ENABLE_AIE__ --sysroot=$(SYSROOT) \
	$(PACKET_FLAG) -DUBENCH_TP_COMPUTE_REPEAT=8192 -DUBENCH_NUM_COLUMNS=$(UBENCH_NUM_COLUMNS) \
	-I$(SYSROOT)/usr/include/xrt -I$(SYSROOT)/usr/include -I$(SYSROOT)/usr/include/c++/11 \
	-I$(SYSROOT)/usr/include/aarch64-linux-gnu -I$(SYSROOT)/usr/include/aarch64-linux-gnu/c++/11 \
	-I$(XILINX_VITIS)/aietools/include -I$(XILINX_VITIS)/include -I$(HOST) -I$(SHARED)
HOST_LIBS := -L$(SYSROOT)/usr/lib -L$(SYSROOT)/usr/lib/xrt -L$(SYSROOT)/usr/lib/aarch64-linux-gnu \
	-L$(XILINX_VITIS)/aietools/lib/aarch64.o -ladf_api_xrt -lxrt_coreutil -lzstd -pthread
ifeq ($(DTYPE),fp32)
HOST_FLAGS += -DUBENCH_FP32_V6_LONG=1
endif
ifeq ($(ENABLE_AIE_UTIL),1)
XRT_SRC ?= $(ROOT)/host/XRT/src/runtime_src
HOST_FLAGS += -DENABLE_AIE_UTIL -DXRT_ENABLE_AIE -DAIE_UTIL_DEFAULT_TILES=\"\" \
	-DAIE_UTIL_DEFAULT_CSV=\"aie_core_utilization.csv\" -I$(XRT_SRC) -I$(XRT_SRC)/core/include \
	-I$(XRT_SRC)/core/edge/include -I$(XRT_SRC)/core/edge/user -I$(XRT_SRC)/xdp -I$(XRT_SRC)/xdp/profile
HOST_LIBS += -lxrt_core -lxaiengine
endif
common-host: $(COMMON)/host_inf_run.exe
$(COMMON)/host/%.o: $(ROOT)/host/%.cpp Makefile
	mkdir -p $(@D)
	$(HOST_CXX) $(HOST_FLAGS) -MMD -MP -c $< -o $@
-include $(HOST_OBJS:.o=.d)
$(COMMON)/host.exe: $(HOST_OBJS)
	$(HOST_CXX) --sysroot=$(SYSROOT) $^ $(HOST_LIBS) -o $@
$(COMMON)/host_inf_run.exe: $(COMMON)/host.exe
	cp $< $@

# Each hardware variant gets a private Work directory. Keep it through packaging.
GRAPHS := $(addprefix graph-,$(VARIANTS))
LINKS := $(addprefix xsa-,$(VARIANTS))
PACKAGES := $(addprefix package-,$(VARIANTS))
.PHONY: $(GRAPHS) $(LINKS) $(PACKAGES)
graph-all: $(GRAPHS)
xsa-all: $(LINKS)
package-all all: $(PACKAGES)
$(GRAPHS): graph-%: $(PROJECT)/libadf.a
$(LINKS): xsa-%: $(PROJECT)/$(XSA)
$(PACKAGES): package-%: $(PROJECT)/a.xclbin

$(patsubst %,$(PROJECT)/libadf.a,$(VARIANTS)): $(PROJECT)/libadf.a: $(AIE)/$(GRAPH).cpp $(AIE_DEPS)
	mkdir -p $(@D)
	cd $(@D) && $(AIECOMPILER) $(AIE_FLAGS) \
		--Xpreproc="$(XPREPROC_$*) -DUBENCH_NUM_COLUMNS=$(UBENCH_NUM_COLUMNS) $(START_FLAG)$(PACKET_FLAG)" $<

$(patsubst %,$(PROJECT)/$(XSA),$(VARIANTS)): $(PROJECT)/$(XSA): $(PROJECT)/libadf.a $(XO) $(CFG)
	cd $(@D) && $(VPP) -l -t $(TARGET) $(VPP_FLAGS) --config $(CFG) \
		--clock.freqHz 230000000:$(DMA)_1 --clock.defaultFreqHz 230000000 \
		--clock.defaultTolerance 0.1 $(XO) $< -o $@
	cp $(@D)/_x/link/int/$(XCLBIN) $(@D)/$(XCLBIN)

.PHONY: check-package
check-package:
	@test -f "$(PKG_ROOTFS)" -a -f "$(PKG_IMAGE)" || { echo "Set COMMON_IMAGE_VERSAL to the directory containing rootfs.ext4 and Image"; exit 1; }
	@test -f "$(PLATFORM)" || { echo "Missing $(BOARD) platform $(PLATFORM)"; exit 1; }
	@test -d "$(SYSROOT)/usr/include/xrt" || { echo "Missing XRT headers in $(SYSROOT)"; exit 1; }

$(patsubst %,$(PROJECT)/a.xclbin,$(VARIANTS)): $(PROJECT)/a.xclbin: $(PROJECT)/$(XSA) $(COMMON)/host_inf_run.exe | check-package
	cp $(COMMON)/host.exe $(COMMON)/host_inf_run.exe $(@D)/
	rm -rf "$(@D)/package"
	cd $(@D) && $(VPP) -p -t $(TARGET) -f $(PLATFORM) \
		--package.rootfs $(PKG_ROOTFS) --package.kernel_image $(PKG_IMAGE) \
		--package.boot_mode=sd --package.image_format=ext4 --package.defer_aie_run \
		--package.out_dir $(@D)/package --package.sd_file $(@D)/host.exe \
		$(@D)/libadf.a $< -o $@

# Single-tile simulation is independent of the PL and Arm builds.
ifneq ($(BOARD),vck190)
ifneq ($(filter profile simulate profile-figures,$(MAKECMDGOALS)),)
$(error Single-tile profiling is available for BOARD=vck190 only)
endif
endif
JOBS ?= 1
REPEATS ?= $(if $(filter int16,$(DTYPE)),16 128 512,128)
PROFILE_BUILD_ROOT ?= $(ROOT)/build/profiling
PYTHON ?= python3
.PHONY: profile simulate profile-figures
profile:
	$(PYTHON) -u profiling/profile.py $(DTYPE) --jobs $(JOBS) --build-root "$(PROFILE_BUILD_ROOT)/$(DTYPE)" \
		--repeats $(REPEATS) $(if $(IDS),--experiments $(IDS)) $(if $(filter 1,$(RESUME)),--resume)

# Always run the full paper selection before plotting, even after a subset run.
profile-figures:
	$(PYTHON) -u profiling/profile.py int16 --jobs $(JOBS) --build-root "$(PROFILE_BUILD_ROOT)/int16" \
		--repeats 16 128 512
	$(MAKE) -C ../plots_generator aie REPORT_ROOT="$(ROOT)/profiling/reports/int16"

ifeq ($(SIM_DIR),)
simulate:
	@echo "Use make profile for single-tile simulation"; exit 1
else
simulate: $(SIM_DIR)/libadf.a
	cd $(SIM_DIR) && $(AIESIMULATOR) --pkg-dir Work --i=$(ROOT)/profiling/inputs/$(DTYPE) --enable-memory-check --profile
$(SIM_DIR)/libadf.a: $(AIE)/graph_ubench_single_tile.cpp $(AIE_DEPS)
	@test -n "$(SIM_DIR)" -a -n "$(ID)" -a -n "$(REPEAT)" || { echo "Use make profile"; exit 1; }
	mkdir -p $(@D)
	cd $(@D) && $(AIECOMPILER) $(AIE_FLAGS) --Xpreproc="-DUBENCH_PROFILE_COMPUTE_REPEAT=$(REPEAT)" \
		--Xpreproc="-D$(SELECTOR)=$(ID)" $<
endif
