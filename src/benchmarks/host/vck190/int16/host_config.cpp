#include "host_config.h"
#include "toml_config.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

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

int get_input_abs_max_b(int kernel_id, int compute_repeat);

std::pair<int, int> effective_input_range(const HostInputConfig& input,
                                          int abs_max,
                                          bool input_b)
{
    const bool range_set = input_b ? input.range_b_set : input.range_a_set;
    if (!range_set) {
        return {-abs_max, abs_max};
    }

    const int requested_min = input_b ? input.min_b : input.min_a;
    const int requested_max = input_b ? input.max_b : input.max_a;
    const bool min_set = input_b ? input.min_b_set : input.min_a_set;
    const bool max_set = input_b ? input.max_b_set : input.max_a_set;
    const int safe_min = input.bypass_safe_ranges ? -32768 : -abs_max;
    const int safe_max = input.bypass_safe_ranges ? 32767 : abs_max;

    const int min_value = min_set ? std::max(requested_min, safe_min) : safe_min;
    const int max_value = max_set ? std::min(requested_max, safe_max) : safe_max;
    if (min_value > max_value) {
        throw std::runtime_error("input range min must be <= max");
    }

    return {min_value, max_value};
}

void validate_config(const HostRunConfig& cfg)
{
    if (cfg.xclbin.empty()) {
        throw std::runtime_error("TOML config must provide xclbin");
    }
    if (cfg.host_batches <= 0 || cfg.pl_iters <= 0 || cfg.compute_repeat <= 0) {
        throw std::runtime_error("run.host_batches, run.pl_iters, and ubenchmark.compute_repeat must be positive");
    }
    if (cfg.kernel_id < UBENCH_KERNEL_VADD_CHAIN || cfg.kernel_id > UBENCH_KERNEL_LOAD_FEEDBACK) {
        throw std::runtime_error("ubenchmark.kernel_id is outside the supported ubenchmark range");
    }
    const std::vector<std::string> input_modes = {
        "uniform", "normal", "skewed", "constant", "alternating", "checkerboard", "cycle"
    };
    if (std::find(input_modes.begin(), input_modes.end(), cfg.input.mode) == input_modes.end()) {
        throw std::runtime_error(
            "input.mode must be one of uniform, normal, skewed, constant, alternating, checkerboard, cycle; got '" +
            cfg.input.mode + "'"
        );
    }
    if (cfg.input.mode == "cycle" && cfg.input.values.empty()) {
        throw std::runtime_error("input.values must be non-empty when input.mode is 'cycle'");
    }
    if (cfg.input.stddev_a < 0.0 || cfg.input.stddev_b < 0.0) {
        throw std::runtime_error("input.stddev_a and input.stddev_b must be non-negative");
    }
    if (cfg.input.skew_a <= 0.0 || cfg.input.skew_b <= 0.0) {
        throw std::runtime_error("input.skew_a and input.skew_b must be positive");
    }
    (void)effective_input_range(cfg.input, get_input_abs_max_a(cfg.kernel_id), false);
    (void)effective_input_range(cfg.input, get_input_abs_max_b(cfg.kernel_id, cfg.compute_repeat), true);
    if (cfg.aie_perf.output_mode != "detailed" && cfg.aie_perf.output_mode != "average") {
        throw std::runtime_error(
            "aie_perf.output_mode must be 'detailed' or 'average', got '" + cfg.aie_perf.output_mode + "'"
        );
    }
    if (cfg.aie_perf.freq_mhz <= 0.0) {
        throw std::runtime_error("aie_perf.freq_mhz must be positive");
    }
    if (cfg.output.mode != "verify" && cfg.output.mode != "capture" && cfg.output.mode != "none") {
        throw std::runtime_error("output.mode must be 'verify', 'capture', or 'none', got '" + cfg.output.mode + "'");
    }
    if (cfg.output.mode == "capture" && cfg.output.directory.empty()) {
        throw std::runtime_error("output.directory must be non-empty when output.mode is 'capture'");
    }
    if (cfg.output.mode == "capture" && cfg.output.async_capture && cfg.aie_perf.enabled) {
        throw std::runtime_error("async capture currently requires aie_perf.enabled = false");
    }
    if (cfg.output.mode == "none" && cfg.output.async_capture) {
        throw std::runtime_error("output.async_capture must be false when output.mode is 'none'");
    }
    if (cfg.free_run && cfg.output.mode != "none") {
        throw std::runtime_error("run.free_run requires output.mode = 'none'");
    }
    if (cfg.output.compression != "none" && cfg.output.compression != "zstd") {
        throw std::runtime_error(
            "output.compression must be 'none' or 'zstd', got '" + cfg.output.compression + "'"
        );
    }
    if (cfg.output.compression_level < 1 || cfg.output.compression_level > 22) {
        throw std::runtime_error("output.compression_level must be in the range [1, 22]");
    }
    if (cfg.output.ring_slots < 0) {
        throw std::runtime_error("output.ring_slots must be non-negative");
    }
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

} // namespace

bool parse_host_run_config(int argc, char** argv, HostRunConfig& cfg)
{
    std::vector<HostRunConfig> configs;
    if (!parse_host_run_configs(argc, argv, configs)) {
        return false;
    }
    if (configs.size() != 1) {
        throw std::runtime_error("Expected a single run config, but TOML expanded to a batch");
    }
    cfg = configs.front();
    return true;
}

bool parse_host_run_configs(int argc, char** argv, std::vector<HostRunConfig>& configs)
{
    if (argc < 2) {
        return false;
    }

    std::string config_path;
    if (argc == 2) {
        config_path = argv[1];
    } else if (argc == 3 && std::string(argv[1]) == "--config") {
        config_path = argv[2];
    } else {
        throw std::runtime_error("Expected a single TOML config path, or --config <path>");
    }

    configs = load_host_run_configs_from_toml(config_path);
    if (configs.empty()) {
        throw std::runtime_error("TOML config did not produce any host runs");
    }
    for (const auto& cfg : configs) {
        validate_config(cfg);
    }
    return true;
}

void print_usage(const char* program_name)
{
    std::cerr << "Usage: " << program_name << " <config.toml>\n"
              << "   or: " << program_name << " --config <config.toml>\n"
              << "\n"
              << "Required root key:\n"
              << "  xclbin = \"ubench_column.hw.xclbin\"\n"
              << "\n"
              << "Sections: [run], [ubenchmark], [output], [aie_perf], [aie_errors]\n";
    std::cerr << "Optional batch sweep: [batch] kernel_ids = [...] compute_repeats = [...]\n";
}

void print_configuration(const HostRunConfig& cfg)
{
    print_divider();
    std::cout << "Ubenchmark configuration\n";
    if (!cfg.name.empty()) {
        std::cout << "  experiment: " << cfg.name << "\n";
    }
    std::cout << "  xclbin: " << cfg.xclbin << "\n";
    std::cout << "  columns: " << UBENCH_NUM_COLUMNS << "\n";
    std::cout << "  samples per AIE: " << UBENCH_NSAMPLES << " int16 values\n";
    std::cout << "  AIEs per column: " << UBENCH_AIES_PER_COLUMN << "\n";
    std::cout << "  host compiled PKT_SIZE: " << UBENCH_PKT_SIZE << "\n";
    std::cout << "  PLIO width: " << UBENCH_PLIO_WORD_BITS << " bits\n";
    std::cout << "  input stream words: " << UBENCH_INPUT_PLIO_WORDS << " x 64-bit\n";
    std::cout << "  output stream words per column: "
              << UBENCH_OUTPUT_PLIO_WORDS_PER_COLUMN << " x 64-bit\n";
    std::cout << "  input DDR words: " << UBENCH_INPUT_DDR_WORDS
              << " x " << UBENCH_INPUT_DDR_WORD_BITS
              << "-bit per ping/pong input buffer\n";
    std::cout << "  output layout: packet-aware column-major\n";
    std::cout << "  output packet streams: " << UBENCH_OUTPUT_PKT_STREAMS
              << " (" << UBENCH_OUTPUT_STREAMS_PER_COLUMN
              << " per column)\n";
    std::cout << "  output DDR words per PL iteration: "
              << UBENCH_OUTPUT_DDR_WORDS_PER_ITER
              << " x " << UBENCH_OUTPUT_DDR_WORD_BITS << "-bit\n";
    std::cout << "  datamover scalar args: input_words/output_words/iterations set by name\n";
    const int a_abs_max = get_input_abs_max_a(cfg.kernel_id);
    const int b_abs_max = get_input_abs_max_b(cfg.kernel_id, cfg.compute_repeat);
    std::cout << "  host batches: " << cfg.host_batches << "\n";
    std::cout << "  free run: " << (cfg.free_run ? "enabled" : "disabled") << "\n";
    std::cout << "  PL iterations: " << cfg.pl_iters << "\n";
    std::cout << "  total graph iterations: "
              << (cfg.free_run
                      ? std::string("unbounded")
                      : std::to_string(static_cast<long long>(cfg.host_batches) * cfg.pl_iters))
              << "\n";
    std::cout << "  ubenchmark kernel id: " << cfg.kernel_id << "\n";
    std::cout << "  input A range: [" << -a_abs_max << ", " << a_abs_max << "]\n";
    std::cout << "  input B range: [" << -b_abs_max << ", " << b_abs_max << "]\n";
    const auto effective_a_range = effective_input_range(cfg.input, a_abs_max, false);
    const auto effective_b_range = effective_input_range(cfg.input, b_abs_max, true);
    std::cout << "  effective input A range: ["
              << effective_a_range.first << ", " << effective_a_range.second << "]\n";
    std::cout << "  effective input B range: ["
              << effective_b_range.first << ", " << effective_b_range.second << "]\n";
    std::cout << "  input safe-range clipping: "
              << (cfg.input.bypass_safe_ranges ? "disabled" : "enabled") << "\n";
    std::cout << "  input mode: " << cfg.input.mode << "\n";
    if (!cfg.input.pattern.empty()) {
        std::cout << "  input pattern: " << cfg.input.pattern << "\n";
    }
    if (cfg.input.mode == "normal") {
        std::cout << "  input normal A mean/stddev: "
                  << cfg.input.mean_a << "/" << cfg.input.stddev_a << "\n";
        std::cout << "  input normal B mean/stddev: "
                  << cfg.input.mean_b << "/" << cfg.input.stddev_b << "\n";
    } else if (cfg.input.mode == "skewed") {
        std::cout << "  input skew A/B: "
                  << cfg.input.skew_a << "/" << cfg.input.skew_b << "\n";
    } else if (cfg.input.mode == "constant" ||
               cfg.input.mode == "alternating" ||
               cfg.input.mode == "checkerboard") {
        std::cout << "  input value A/B: "
                  << cfg.input.value_a << "/" << cfg.input.value_b << "\n";
    } else if (cfg.input.mode == "cycle") {
        std::cout << "  input cycle values: " << cfg.input.values.size() << "\n";
    }
    std::cout << "  compute repeat used by host reference: " << cfg.compute_repeat << "\n";
    std::cout << "  random seed: " << cfg.seed << "\n";
    std::cout << "  output mode: " << cfg.output.mode << "\n";
    if (cfg.output.mode != "none") {
        if (cfg.output.ring_slots > 0) {
            std::cout << "  output ring slots: " << cfg.output.ring_slots << "\n";
        } else {
            std::cout << "  output ring slots: host_batches (" << cfg.host_batches << ")\n";
        }
    } else {
        std::cout << "  output ring slots: disabled (single reusable output buffer)\n";
    }
    if (cfg.output.mode == "capture") {
        std::cout << "  output directory: " << cfg.output.directory << "\n";
        std::cout << "  async capture: " << (cfg.output.async_capture ? "enabled" : "disabled") << "\n";
        std::cout << "  output compression: " << cfg.output.compression;
        if (cfg.output.compression == "zstd") {
            std::cout << " (level " << cfg.output.compression_level << ")";
        }
        std::cout << "\n";
        if (cfg.output.async_capture) {
            const int allocated_slots = cfg.output.ring_slots > 0
                ? std::min(cfg.output.ring_slots, cfg.host_batches)
                : cfg.host_batches;
            if (allocated_slots >= cfg.host_batches) {
                std::cout << "  capture storage: one accumulated DDR BO\n";
            } else {
                std::cout << "  capture storage: bounded async ring\n";
            }
            std::cout << "  capture allocated slots: " << allocated_slots << "\n";
            std::cout << "  capture regions: " << cfg.host_batches
                      << " host batches, " << allocated_slots
                      << " allocated slot(s)\n";
            std::cout << "  capture output file: output_all_batches.bin"
                      << (cfg.output.compression == "zstd" ? ".zst" : "") << "\n";
        }
    }
    std::cout << "  AIE perf: " << (cfg.aie_perf.enabled ? "enabled" : "disabled") << "\n";
    std::cout << "  AIE errors: " << (cfg.aie_errors.enabled ? "enabled" : "disabled") << "\n";
    if (cfg.aie_errors.enabled) {
        std::cout << "  AIE error poll interval: "
                  << (cfg.aie_errors.busy_poll ? "busy" : std::to_string(cfg.aie_errors.interval_us) + " us")
                  << "\n";
        std::cout << "  AIE error fail-on-error: "
                  << (cfg.aie_errors.fail_on_error ? "true" : "false") << "\n";
        std::cout << "  AIE error final dump: "
                  << (cfg.aie_errors.dump_final ? cfg.aie_errors.final_csv : "disabled") << "\n";
    }
    print_divider();
}
