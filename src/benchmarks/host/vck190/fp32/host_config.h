#pragma once

#include <string>
#include <vector>

#include "host_utils.h"

struct HostAieTileConfig {
    uint16_t col = 0;
    uint16_t row = 0;
};

struct HostAiePerfConfig {
    bool enabled = false;
    std::string output_mode = "detailed";
    std::string csv = "aie_core_utilization.csv";
    uint32_t interval_us = 0;
    double freq_mhz = 1250.0;
    std::vector<HostAieTileConfig> tiles;
};

struct HostAieErrorConfig {
    bool enabled = true;
    std::string csv = "aie_runtime_errors.csv";
    std::string final_csv = "aie_async_error_final.csv";
    uint32_t interval_us = 1000;
    bool busy_poll = false;
    bool print_immediate = true;
    bool fail_on_error = true;
    bool dump_final = true;
};

struct HostOutputConfig {
    std::string mode = "verify";
    std::string directory = "ubench_output";
    bool save_reference = true;
    bool save_inputs = true;
    bool async_capture = true;
    int ring_slots = 0;
    std::string compression = "none";
    int compression_level = 1;
};

struct HostInputConfig {
    std::string mode = "uniform";
    std::string pattern = "";
    std::vector<double> values;
    double value_a = 1.0;
    double value_b = 1.0;
    double mean_a = 0.0;
    double mean_b = 0.0;
    double stddev_a = 0.0;
    double stddev_b = 0.0;
    double skew_a = 2.0;
    double skew_b = 2.0;
    double min_a = 1.0;
    double max_a = -1.0;
    double min_b = 1.0;
    double max_b = -1.0;
    bool bypass_safe_ranges = false;
    bool range_a_set = false;
    bool range_b_set = false;
    bool min_a_set = false;
    bool max_a_set = false;
    bool min_b_set = false;
    bool max_b_set = false;
};

struct HostRunConfig {
    std::string name;
    std::string xclbin;
    int host_batches = 1;
    int pl_iters = 1;
    int compute_repeat = DEFAULT_COMPUTE_REPEAT;
    int kernel_id = UBENCH_KERNEL_VADD_CHAIN;
    unsigned seed = 1;
    HostInputConfig input;
    HostAiePerfConfig aie_perf;
    HostAieErrorConfig aie_errors;
    HostOutputConfig output;
};

bool parse_host_run_config(int argc, char** argv, HostRunConfig& cfg);
bool parse_host_run_configs(int argc, char** argv, std::vector<HostRunConfig>& configs);
void print_usage(const char* program_name);
void print_configuration(const HostRunConfig& cfg);
