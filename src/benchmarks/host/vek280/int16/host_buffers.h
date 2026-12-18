#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "host_utils.h"

#include "xrt/xrt_bo.h"
#include "xrt/xrt_graph.h"
#include "xrt/xrt_kernel.h"

struct HostInputConfig;

struct HostBufferLayout {
    size_t qwords_per_ddr_word = UBENCH_UINT64_PER_DDR_WORD;
    size_t input_qwords_per_ddr_word = UBENCH_INPUT_UINT64_PER_DDR_WORD;
    size_t output_qwords_per_ddr_word = UBENCH_OUTPUT_UINT64_PER_DDR_WORD;
    size_t input_qwords_per_pingpong = 0;
    size_t output_qwords_per_iter = 0;
    size_t input_bytes = 0;
    size_t output_bytes = 0;
};

HostBufferLayout make_host_buffer_layout(int pl_iters);
void print_buffer_layout(const HostBufferLayout& layout);

void fill_input_buffers(uint64_t* in0,
                        uint64_t* in1,
                        std::vector<int16_t>& reference,
                        const HostInputConfig& input_cfg,
                        unsigned seed,
                        int kernel_id,
                        int compute_repeat);

void initialize_host_buffers(uint64_t* in0,
                             uint64_t* in1,
                             uint64_t* out,
                             const HostBufferLayout& layout,
                             const HostInputConfig& input_cfg,
                             unsigned seed,
                             int kernel_id,
                             int compute_repeat,
                             std::vector<int16_t>& reference);

void clear_output_buffer(uint64_t* out, const HostBufferLayout& layout);
void merge_second_output_port(uint64_t* out0,
                              const uint64_t* out1,
                              const HostBufferLayout& layout,
                              int pl_iters);

void update_ubench_rt_param_rtp(xrt::graph& graph, int compute_repeat);

void set_datamover_args(xrt::run& run,
                        xrt::bo& in0_bo,
                        xrt::bo& in1_bo,
                        xrt::bo& out_bo,
                        xrt::bo& out1_bo,
                        int total_iterations);
