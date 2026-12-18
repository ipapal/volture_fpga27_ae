#include "host_buffers.h"
#include "host_config.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {

uint32_t float_bits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float bits_float(uint32_t bits)
{
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void set_f32(uint64_t* data, int index, float value)
{
    const int u64_index = index / UBENCH_FLOAT32_PER_PLIO_WORD;
    const int lane = index % UBENCH_FLOAT32_PER_PLIO_WORD;
    const uint64_t mask = uint64_t{0xffffffff} << (lane * 32);
    data[u64_index] = (data[u64_index] & ~mask) |
                      (uint64_t{float_bits(value)} << (lane * 32));
}

struct InputRange {
    float min = 0.0f;
    float max = 0.0f;
};

InputRange make_input_range(const HostInputConfig& cfg, bool input_b)
{
    const float default_abs_max = input_b ? 0.03125f : INPUT_A_ABS_MAX;
    const bool range_set = input_b ? cfg.range_b_set : cfg.range_a_set;
    if (!range_set) {
        return {-default_abs_max, default_abs_max};
    }

    const bool min_set = input_b ? cfg.min_b_set : cfg.min_a_set;
    const bool max_set = input_b ? cfg.max_b_set : cfg.max_a_set;
    const float requested_min = static_cast<float>(input_b ? cfg.min_b : cfg.min_a);
    const float requested_max = static_cast<float>(input_b ? cfg.max_b : cfg.max_a);
    const float safe_min = -default_abs_max;
    const float safe_max = default_abs_max;

    InputRange range;
    range.min = min_set ? requested_min : safe_min;
    range.max = max_set ? requested_max : safe_max;
    if (!cfg.bypass_safe_ranges) {
        range.min = std::max(range.min, safe_min);
        range.max = std::min(range.max, safe_max);
    }
    if (range.min > range.max) {
        throw std::runtime_error("input range min must be <= max");
    }
    return range;
}

float sample_input_value(const HostInputConfig& cfg,
                         std::mt19937& rng,
                         int index,
                         const InputRange& range,
                         bool input_b)
{
    const std::string mode = cfg.pattern.empty() ? cfg.mode : cfg.pattern;
    const auto clamp = [&range](float value) {
        return std::clamp(value, range.min, range.max);
    };

    if (mode == "uniform") {
        std::uniform_real_distribution<float> dist(range.min, range.max);
        return dist(rng);
    }
    if (mode == "normal") {
        const double mean = input_b ? cfg.mean_b : cfg.mean_a;
        double stddev = input_b ? cfg.stddev_b : cfg.stddev_a;
        if (stddev <= 0.0) {
            stddev = std::max(1.0e-6, static_cast<double>(range.max - range.min) / 6.0);
        }
        std::normal_distribution<double> dist(mean, stddev);
        return clamp(static_cast<float>(dist(rng)));
    }
    if (mode == "skewed") {
        const double skew = std::max(0.001, input_b ? cfg.skew_b : cfg.skew_a);
        std::gamma_distribution<double> dist(skew, 1.0);
        const double normalized = std::min(dist(rng) / (skew * 4.0), 1.0);
        const float magnitude = static_cast<float>(normalized) *
            std::max(std::fabs(range.min), std::fabs(range.max));
        std::bernoulli_distribution sign_dist(0.5);
        return clamp(sign_dist(rng) ? magnitude : -magnitude);
    }
    if (mode == "constant" || mode == "ones" || mode == "all_ones") {
        return clamp(static_cast<float>(input_b ? cfg.value_b : cfg.value_a));
    }
    if (mode == "alternating") {
        const float value = static_cast<float>(input_b ? cfg.value_b : cfg.value_a);
        return clamp((index % 2 == 0) ? value : -value);
    }
    if (mode == "checkerboard") {
        const float value = static_cast<float>(input_b ? cfg.value_b : cfg.value_a);
        const int row = index / UBENCH_VECTOR_LENGTH;
        const int col = index % UBENCH_VECTOR_LENGTH;
        return clamp(((row + col) % 2 == 0) ? value : -value);
    }
    if (mode == "cycle") {
        if (cfg.values.empty()) {
            throw std::runtime_error("input.values must be non-empty when input.mode is 'cycle'");
        }
        return clamp(static_cast<float>(
            cfg.values[static_cast<size_t>(index) % cfg.values.size()]));
    }

    throw std::runtime_error("input.mode is unsupported: " + mode);
}

float select_reference_value(float a, float b, int kernel_id, int compute_repeat)
{
    switch (kernel_id) {
    case UBENCH_KERNEL_F32_COPY:
    case UBENCH_KERNEL_F32_STORE4:
    case UBENCH_KERNEL_F32_LOAD_STORE4:
    case UBENCH_KERNEL_F32_COPY4:
    case UBENCH_KERNEL_F32_ADDR_UPDATE8:
#ifdef UBENCH_FP32_V6_LONG
    case UBENCH_KERNEL_F32_AGU_STRIDE_WALK:
    case UBENCH_KERNEL_F32_AGU_UPDATE8_TRAFFIC:
    case UBENCH_KERNEL_F32_SHUFFLE8:
#endif
        return a;
    case UBENCH_KERNEL_F32_ADD:
    case UBENCH_KERNEL_F32_ADD8:
#ifndef UBENCH_FP32_V6_LONG
    case UBENCH_KERNEL_F32_ADD8_PURE:
#endif
        return a + static_cast<float>(compute_repeat) * b;
    case UBENCH_KERNEL_F32_SUB:
    case UBENCH_KERNEL_F32_SUB8:
#ifndef UBENCH_FP32_V6_LONG
    case UBENCH_KERNEL_F32_SUB8_PURE:
#endif
        return a - static_cast<float>(compute_repeat) * b;
    case UBENCH_KERNEL_F32_MUL:
    case UBENCH_KERNEL_F32_MUL8: {
        float r = a;
        for (int k = 0; k < compute_repeat; ++k) {
            r *= b;
        }
        return r;
    }
    case UBENCH_KERNEL_F32_CMP_SELECT:
        return a > b ? a : b;
#ifdef UBENCH_FP32_V6_LONG
    case UBENCH_KERNEL_F32_CMP_SELECT8:
        return a < b ? a : b;
    case UBENCH_KERNEL_F32_SCALE_POW2: {
        const int sh = (static_cast<int>(b) & 0x3) + 1;
        return a * std::pow(static_cast<float>(1u << sh), compute_repeat);
    }
    case UBENCH_KERNEL_F32_ABS8:
        return std::fabs(a);
#else
    case UBENCH_KERNEL_F32_ADD_SUB_CANCEL:
    case UBENCH_KERNEL_F32_MAC_MSC_CANCEL:
    case UBENCH_KERNEL_F32_MAC_MSC_GEMMSTYLE_CANCEL:
        return a;
#endif
    case UBENCH_KERNEL_F32_MAC8_GEMMSTYLE:
    case UBENCH_KERNEL_F32_MSC8_GEMMSTYLE:
    case UBENCH_KERNEL_F32_MAC8_PURE:
    case UBENCH_KERNEL_F32_XOR_PROXY:
    case UBENCH_KERNEL_F32_SHIFT_PROXY:
    default:
        return a;
    }
}

void compute_reference_vector(const std::vector<float>& a_values,
                              const std::vector<float>& b_values,
                              int kernel_id,
                              int compute_repeat,
                              std::vector<float>& reference)
{
    reference.resize(UBENCH_NSAMPLES);
#ifdef UBENCH_FP32_V6_LONG
    if (kernel_id == UBENCH_KERNEL_F32_REDUCE8) {
        for (int base = 0; base < UBENCH_NSAMPLES; base += UBENCH_VECTOR_LENGTH) {
            float reduced = 0.0f;
            for (int lane = 0; lane < UBENCH_VECTOR_LENGTH; ++lane) {
                reduced += a_values[base + lane];
            }
            for (int repeat = 1; repeat < compute_repeat; ++repeat) {
                reduced *= static_cast<float>(UBENCH_VECTOR_LENGTH);
            }
            for (int lane = 0; lane < UBENCH_VECTOR_LENGTH; ++lane) {
                reference[base + lane] = reduced;
            }
        }
        return;
    }
#endif
    for (int i = 0; i < UBENCH_NSAMPLES; ++i) {
        reference[i] = select_reference_value(
            a_values[i],
            b_values[i],
            kernel_id,
            compute_repeat
        );
    }
}

} // namespace

HostBufferLayout make_host_buffer_layout(int pl_iters)
{
    if (pl_iters <= 0) {
        throw std::runtime_error("pl_iters must be positive");
    }

    HostBufferLayout layout;
    layout.qwords_per_ddr_word = UBENCH_INPUT_UINT64_PER_DDR_WORD;
    layout.input_qwords_per_ddr_word = UBENCH_INPUT_UINT64_PER_DDR_WORD;
    layout.output_qwords_per_ddr_word = UBENCH_OUTPUT_UINT64_PER_DDR_WORD;
    layout.input_qwords_per_pingpong =
        static_cast<size_t>(UBENCH_INPUT_DDR_WORDS) * layout.input_qwords_per_ddr_word;
    layout.output_qwords_per_iter =
        static_cast<size_t>(UBENCH_OUTPUT_DDR_WORDS) * layout.output_qwords_per_ddr_word;

    layout.input_bytes =
        2ull * UBENCH_INPUT_DDR_WORDS * UBENCH_INPUT_DDR_WORD_BYTES;
    layout.output_bytes =
        static_cast<size_t>(pl_iters) *
        UBENCH_OUTPUT_DDR_WORDS *
        UBENCH_OUTPUT_DDR_WORD_BYTES;

    return layout;
}

void print_buffer_layout(const HostBufferLayout& layout)
{
    std::cout << "Input BO bytes per buffer pair: " << layout.input_bytes << "\n";
    std::cout << "Output BO bytes total: " << layout.output_bytes << "\n";
}

void fill_input_buffers(uint64_t* in0,
                        uint64_t* in1,
                        std::vector<float>& reference,
                        const HostInputConfig& input_cfg,
                        unsigned seed,
                        int kernel_id,
                        int compute_repeat)
{
    std::fill(in0, in0 + UBENCH_INPUT_DDR_WORDS * UBENCH_INPUT_UINT64_PER_DDR_WORD, 0);
    std::fill(in1, in1 + UBENCH_INPUT_DDR_WORDS * UBENCH_INPUT_UINT64_PER_DDR_WORD, 0);

    if (compute_repeat <= 0) {
        throw std::runtime_error("compute_repeat must be positive");
    }

    std::mt19937 rng(seed);
    const InputRange range_a = make_input_range(input_cfg, false);
    const InputRange range_b = make_input_range(input_cfg, true);
    std::vector<float> a_values(UBENCH_NSAMPLES);
    std::vector<float> b_values(UBENCH_NSAMPLES);

    for (int i = 0; i < UBENCH_NSAMPLES; i++) {
        const float a = sample_input_value(input_cfg, rng, i, range_a, false);
        const float b = sample_input_value(input_cfg, rng, i, range_b, true);

        set_f32(in0, i, a);
        set_f32(in1, i, b);
        a_values[i] = a;
        b_values[i] = b;
    }

    compute_reference_vector(a_values, b_values, kernel_id, compute_repeat, reference);
}

void initialize_host_buffers(uint64_t* in0,
                             uint64_t* in1,
                             uint64_t* out,
                             const HostBufferLayout& layout,
                             const HostInputConfig& input_cfg,
                             unsigned seed,
                             int kernel_id,
                             int compute_repeat,
                             std::vector<float>& reference)
{
    fill_input_buffers(in0, in1, reference, input_cfg, seed, kernel_id, compute_repeat);

    std::copy(in0, in0 + layout.input_qwords_per_pingpong,
              in0 + layout.input_qwords_per_pingpong);
    std::copy(in1, in1 + layout.input_qwords_per_pingpong,
              in1 + layout.input_qwords_per_pingpong);

    clear_output_buffer(out, layout);
}

void clear_output_buffer(uint64_t* out, const HostBufferLayout& layout)
{
    std::memset(out, 0, layout.output_bytes);
}

void merge_second_output_port(uint64_t* out0,
                              const uint64_t* out1,
                              const HostBufferLayout& layout,
                              int pl_iters)
{
    const size_t qwords_per_column =
        static_cast<size_t>(UBENCH_OUTPUT_DDR_WORDS_PER_COLUMN) *
        UBENCH_OUTPUT_UINT64_PER_DDR_WORD;
    const size_t first_out1_column = UBENCH_NUM_COLUMNS / 2;
    const size_t columns_on_out1 = UBENCH_NUM_COLUMNS - first_out1_column;

    for (int iter = 0; iter < pl_iters; ++iter) {
        const size_t iter_base =
            static_cast<size_t>(iter) * layout.output_qwords_per_iter;
        const size_t column_base = iter_base + first_out1_column * qwords_per_column;
        const size_t qwords_to_copy = columns_on_out1 * qwords_per_column;
        std::memcpy(out0 + column_base, out1 + column_base,
                    qwords_to_copy * sizeof(uint64_t));
    }
}

void update_ubench_rt_param_rtp(xrt::graph& graph, int compute_repeat)
{
    if (compute_repeat < 0 || compute_repeat > 0xFFFF) {
        throw std::runtime_error("compute_repeat must fit in the upper 16 bits of rt_param");
    }

    const int32_t rt_param = pack_ubench_rt_param(0, compute_repeat);

    for (int col = 0; col < UBENCH_NUM_COLUMNS; ++col) {
        for (int row = 0; row < UBENCH_COLUMN_HEIGHT; ++row) {
            const std::string rtp_name =
                std::string(GRAPH_NAME) +
                ".kernel_ubench_col[" + std::to_string(col) + "]" +
                "[" + std::to_string(row) + "].in[2]";

            graph.update(rtp_name, rt_param);
        }
    }
}

void set_datamover_args(xrt::run& run,
                        xrt::bo& in0_bo,
                        xrt::bo& in1_bo,
                        xrt::bo& out_bo,
                        xrt::bo& out1_bo,
                        int total_iterations)
{
    run.set_arg(DATAMOVER_ARG_IN0, in0_bo);
    run.set_arg(DATAMOVER_ARG_IN1, in1_bo);
    run.set_arg(DATAMOVER_ARG_OUT, out_bo);
    run.set_arg(DATAMOVER_ARG_OUT1, out1_bo);
    run.set_arg("input_words", UBENCH_INPUT_PLIO_WORDS);
    run.set_arg("output_words", UBENCH_OUTPUT_PLIO_WORDS_PER_COLUMN);
    run.set_arg("iterations", total_iterations);
}

float fp32_from_packed64(uint64_t packed64, int lane)
{
    return bits_float(static_cast<uint32_t>((packed64 >> (lane * 32)) & 0xffffffffu));
}
