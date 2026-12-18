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

int16_t wrap_i16(int64_t value)
{
    return static_cast<int16_t>(static_cast<uint16_t>(value));
}

int get_input_abs_max_a(int kernel_id)
{
    if (kernel_id == UBENCH_KERNEL_MAC_CHAIN ||
        kernel_id == UBENCH_KERNEL_MIXED_ALU_MAC) {
        return 31;
    }
    if (kernel_id == UBENCH_KERNEL_MAC_INDEPENDENT ||
        kernel_id == UBENCH_KERNEL_VMUL_INDEPENDENT) {
        return 7;
    }
    if (kernel_id == UBENCH_KERNEL_VMUL_CHAIN) {
        return 1;
    }
    return INPUT_A_ABS_MAX;
}

int get_input_abs_max_b(int kernel_id, int compute_repeat)
{
    if (compute_repeat <= 0) {
        throw std::runtime_error("compute_repeat must be positive");
    }

    if (kernel_id == UBENCH_KERNEL_VADD_CHAIN ||
        kernel_id == UBENCH_KERNEL_VSUB_CHAIN ||
        kernel_id == UBENCH_KERNEL_VADD_INDEPENDENT ||
        kernel_id == UBENCH_KERNEL_LOAD_FEEDBACK) {
        return (32767 - INPUT_A_ABS_MAX) / compute_repeat;
    }
    if (kernel_id == UBENCH_KERNEL_MAC_CHAIN ||
        kernel_id == UBENCH_KERNEL_MIXED_ALU_MAC) {
        return 31;
    }
    if (kernel_id == UBENCH_KERNEL_MAC_INDEPENDENT ||
        kernel_id == UBENCH_KERNEL_VMUL_INDEPENDENT) {
        return 7;
    }
    if (kernel_id == UBENCH_KERNEL_VMUL_CHAIN) {
        return 1;
    }
    return INPUT_A_ABS_MAX;
}

void set_i16(uint64_t* data, int index, int16_t value)
{
    const int u64_index = index / 4;
    const int lane = index % 4;
    const uint64_t mask = uint64_t{0xffff} << (lane * 16);
    data[u64_index] = (data[u64_index] & ~mask) |
	                      (uint64_t{static_cast<uint16_t>(value)} << (lane * 16));
}

int16_t clamp_i16_value(int value, int abs_max)
{
    return static_cast<int16_t>(std::clamp(value, -abs_max, abs_max));
}

struct InputRange {
    int min = 0;
    int max = 0;
};

InputRange make_input_range(const HostInputConfig& cfg, int abs_max, bool input_b)
{
    const int requested_min = input_b ? cfg.min_b : cfg.min_a;
    const int requested_max = input_b ? cfg.max_b : cfg.max_a;
    const bool range_set = input_b ? cfg.range_b_set : cfg.range_a_set;
    const bool min_set = input_b ? cfg.min_b_set : cfg.min_a_set;
    const bool max_set = input_b ? cfg.max_b_set : cfg.max_a_set;
    const int safe_min = cfg.bypass_safe_ranges ? -32768 : -abs_max;
    const int safe_max = cfg.bypass_safe_ranges ? 32767 : abs_max;
    InputRange range{safe_min, safe_max};

    if (range_set) {
        range.min = min_set ? std::max(requested_min, safe_min) : safe_min;
        range.max = max_set ? std::min(requested_max, safe_max) : safe_max;
        if (range.min > range.max) {
            throw std::runtime_error("input range min must be <= max");
        }
    }

    return range;
}

int clamp_to_range(int value, const InputRange& range)
{
    return std::clamp(value, range.min, range.max);
}

int round_to_int(double value)
{
    return static_cast<int>(std::lround(value));
}

int16_t sample_input_value(const HostInputConfig& cfg,
                           std::mt19937& rng,
                           int index,
                           const InputRange& range,
                           bool input_b)
{
    const std::string mode = cfg.pattern.empty() ? cfg.mode : cfg.pattern;

    if (mode == "uniform") {
        std::uniform_int_distribution<int> dist(range.min, range.max);
        return static_cast<int16_t>(dist(rng));
    }
    if (mode == "normal") {
        const double mean = input_b ? cfg.mean_b : cfg.mean_a;
        double stddev = input_b ? cfg.stddev_b : cfg.stddev_a;
        if (stddev <= 0.0) {
            stddev = std::max(1.0, static_cast<double>(range.max - range.min) / 6.0);
        }
        std::normal_distribution<double> dist(mean, stddev);
        return static_cast<int16_t>(clamp_to_range(round_to_int(dist(rng)), range));
    }
    if (mode == "skewed") {
        const double skew = std::max(0.001, input_b ? cfg.skew_b : cfg.skew_a);
        std::gamma_distribution<double> dist(skew, 1.0);
        const double normalized = std::min(dist(rng) / (skew * 4.0), 1.0);
        const int max_abs = std::max(std::abs(range.min), std::abs(range.max));
        const int magnitude = round_to_int(normalized * max_abs);
        std::bernoulli_distribution sign_dist(0.5);
        return static_cast<int16_t>(
            clamp_to_range(sign_dist(rng) ? magnitude : -magnitude, range));
    }
    if (mode == "constant" || mode == "ones" || mode == "all_ones") {
        return static_cast<int16_t>(clamp_to_range(input_b ? cfg.value_b : cfg.value_a, range));
    }
    if (mode == "alternating") {
        const int value = input_b ? cfg.value_b : cfg.value_a;
        return static_cast<int16_t>(clamp_to_range((index % 2 == 0) ? value : -value, range));
    }
    if (mode == "checkerboard") {
        const int value = input_b ? cfg.value_b : cfg.value_a;
        const int row = index / UBENCH_VECTOR_LENGTH;
        const int col = index % UBENCH_VECTOR_LENGTH;
        return static_cast<int16_t>(
            clamp_to_range(((row + col) % 2 == 0) ? value : -value, range));
    }
    if (mode == "cycle") {
        if (cfg.values.empty()) {
            throw std::runtime_error("input.values must be non-empty when input.mode is 'cycle'");
        }
        return static_cast<int16_t>(
            clamp_to_range(cfg.values[static_cast<size_t>(index) % cfg.values.size()], range));
    }

    throw std::runtime_error("input.mode is unsupported: " + mode);
}

void compute_reference_vector(const std::vector<int16_t>& a_values,
                              const std::vector<int16_t>& b_values,
                              int kernel_id,
                              int compute_repeat,
                              std::vector<int16_t>& reference)
{
    reference.resize(UBENCH_NSAMPLES);

    for (int i = 0; i < UBENCH_NSAMPLES; ++i) {
        const int16_t a = a_values[i];
        const int16_t b = b_values[i];

        if (kernel_id == UBENCH_KERNEL_VADD_CHAIN) {
            int16_t r = a;
            for (int k = 0; k < compute_repeat; ++k) {
                r = wrap_i16(static_cast<int32_t>(r) + b);
            }
            reference[i] = r;
        } else if (kernel_id == UBENCH_KERNEL_VSUB_CHAIN) {
            int16_t r = a;
            for (int k = 0; k < compute_repeat; ++k) {
                r = wrap_i16(static_cast<int32_t>(r) - b);
            }
            reference[i] = r;
        } else if (kernel_id == UBENCH_KERNEL_VMUL_CHAIN) {
            int16_t r = a;
            for (int k = 0; k < compute_repeat; ++k) {
                r = wrap_i16(static_cast<int32_t>(r) * b);
            }
            reference[i] = r;
        } else if (kernel_id == UBENCH_KERNEL_MAC_CHAIN) {
            int64_t acc = 0;
            for (int k = 0; k < compute_repeat; ++k) {
                acc += static_cast<int32_t>(a) * b;
            }
            reference[i] = wrap_i16(acc);
        } else if (kernel_id == UBENCH_KERNEL_MAC_INDEPENDENT) {
            const int16_t a1 = wrap_i16(static_cast<int32_t>(a) + b);
            const int16_t b1 = wrap_i16(static_cast<int32_t>(b) - a);
            int64_t acc0 = 0;
            int64_t acc1 = 0;
            int64_t acc2 = 0;
            int64_t acc3 = 0;

            for (int k = 0; k < compute_repeat; ++k) {
                acc0 += static_cast<int32_t>(a) * b;
                acc1 += static_cast<int32_t>(a1) * b;
                acc2 += static_cast<int32_t>(a) * b1;
                acc3 += static_cast<int32_t>(a1) * b1;
            }

            reference[i] = wrap_i16(
                static_cast<int32_t>(wrap_i16(acc0)) +
                static_cast<int32_t>(wrap_i16(acc1)) +
                static_cast<int32_t>(wrap_i16(acc2)) +
                static_cast<int32_t>(wrap_i16(acc3))
            );
        } else if (kernel_id == UBENCH_KERNEL_ACC_NARROW_CHAIN) {
            int16_t r = a;
            int64_t acc = 0;
            for (int k = 0; k < compute_repeat; ++k) {
                acc += static_cast<int32_t>(r) * b;
                r = wrap_i16(acc >> 1);
            }
            reference[i] = r;
        } else if (kernel_id == UBENCH_KERNEL_VADD_INDEPENDENT) {
            int16_t r0 = a;
            int16_t r1 = b;
            int16_t r2 = wrap_i16(static_cast<int32_t>(a) + b);
            int16_t r3 = wrap_i16(static_cast<int32_t>(a) - b);

            for (int k = 0; k < compute_repeat; ++k) {
                r0 = wrap_i16(static_cast<int32_t>(r0) + b);
                r1 = wrap_i16(static_cast<int32_t>(r1) + a);
                r2 = wrap_i16(static_cast<int32_t>(r2) + r3);
                r3 = wrap_i16(static_cast<int32_t>(r3) - r0);
            }

            reference[i] = wrap_i16(
                static_cast<int32_t>(r0) +
                static_cast<int32_t>(r1) +
                static_cast<int32_t>(r2) +
                static_cast<int32_t>(r3)
            );
        } else if (kernel_id == UBENCH_KERNEL_VMUL_INDEPENDENT) {
            int16_t r0 = a;
            int16_t r1 = b;
            int16_t r2 = wrap_i16(static_cast<int32_t>(a) + b);
            int16_t r3 = wrap_i16(static_cast<int32_t>(a) - b);

            for (int k = 0; k < compute_repeat; ++k) {
                const int16_t next0 = wrap_i16(static_cast<int32_t>(r0) * b);
                const int16_t next1 = wrap_i16(static_cast<int32_t>(r1) * a);
                const int16_t next2 = wrap_i16(static_cast<int32_t>(r2) * r3);
                const int16_t next3 = wrap_i16(static_cast<int32_t>(r3) * r0);
                r0 = next0;
                r1 = next1;
                r2 = next2;
                r3 = next3;
            }

            reference[i] = wrap_i16(
                static_cast<int32_t>(r0) +
                static_cast<int32_t>(r1) +
                static_cast<int32_t>(r2) +
                static_cast<int32_t>(r3)
            );
        } else if (kernel_id == UBENCH_KERNEL_MIXED_ALU_MAC) {
            int16_t r0 = a;
            int16_t r1 = b;
            int64_t acc0 = 0;
            int64_t acc1 = 0;

            for (int k = 0; k < compute_repeat; ++k) {
                r0 = wrap_i16(static_cast<int32_t>(r0) + b);
                r1 = wrap_i16(static_cast<int32_t>(r1) - a);
                acc0 += static_cast<int32_t>(r0) * r1;
                acc1 += static_cast<int32_t>(a) * b;
            }

            reference[i] = wrap_i16(
                static_cast<int32_t>(r0) +
                static_cast<int32_t>(r1) +
                static_cast<int32_t>(wrap_i16(acc0)) +
                static_cast<int32_t>(wrap_i16(acc1))
            );
        } else if (kernel_id == UBENCH_KERNEL_LOAD_FEEDBACK) {
            int16_t r = a;
            for (int k = 0; k < compute_repeat; ++k) {
                r = wrap_i16(static_cast<int32_t>(r) + a + b);
            }
            reference[i] = r;
        } else {
            throw std::runtime_error("kernel_id is outside the supported ubenchmark range");
        }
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
                        std::vector<int16_t>& reference,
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

    const int a_abs_max = get_input_abs_max_a(kernel_id);
    const int b_abs_max = get_input_abs_max_b(kernel_id, compute_repeat);
    if (a_abs_max < 0 || b_abs_max < 0) {
        throw std::runtime_error("invalid bounded-input configuration");
    }
    const InputRange range_a = make_input_range(input_cfg, a_abs_max, false);
    const InputRange range_b = make_input_range(input_cfg, b_abs_max, true);

    std::mt19937 rng(seed);
    std::vector<int16_t> a_values(UBENCH_NSAMPLES);
    std::vector<int16_t> b_values(UBENCH_NSAMPLES);

    for (int i = 0; i < UBENCH_NSAMPLES; i++) {
        const int16_t a = sample_input_value(input_cfg, rng, i, range_a, false);
        const int16_t b = sample_input_value(input_cfg, rng, i, range_b, true);

        set_i16(in0, i, a);
        set_i16(in1, i, b);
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
                             std::vector<int16_t>& reference)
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

    // Existing xclbins decode compute_repeat from bits [31:16]. The selected
    // kernel is fixed at compile time, so the lower kernel-id field is unused.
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
