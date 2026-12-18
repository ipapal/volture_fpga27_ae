#include "toml_config.h"

#include "host_config.h"
#include "toml.hpp"

#include <cstdint>
#include <cctype>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename T>
void set_optional(const toml::node_view<const toml::node>& value, T& out)
{
    if (auto parsed = value.value<T>()) {
        out = *parsed;
    }
}

void set_optional_string(const toml::node_view<const toml::node>& value, std::string& out)
{
    if (auto parsed = value.value<std::string>()) {
        out = *parsed;
    }
}

void set_optional_int(const toml::node_view<const toml::node>& value, int& out, const char* key)
{
    if (auto parsed = value.value<int64_t>()) {
        if (*parsed < std::numeric_limits<int>::min() ||
            *parsed > std::numeric_limits<int>::max()) {
            throw std::runtime_error(std::string("TOML key '") + key + "' is outside int range");
        }
        out = static_cast<int>(*parsed);
    }
}

void set_optional_double(const toml::node_view<const toml::node>& value,
                         double& out,
                         const char* key)
{
    if (auto parsed_float = value.value<double>()) {
        out = *parsed_float;
    } else if (auto parsed_int = value.value<int64_t>()) {
        out = static_cast<double>(*parsed_int);
    } else if (value) {
        throw std::runtime_error(std::string("TOML key '") + key + "' must be numeric");
    }
}

void set_optional_u32(const toml::node_view<const toml::node>& value, uint32_t& out, const char* key)
{
    if (auto parsed = value.value<int64_t>()) {
        if (*parsed < 0 ||
            *parsed > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
            throw std::runtime_error(std::string("TOML key '") + key + "' must fit uint32_t");
        }
        out = static_cast<uint32_t>(*parsed);
    }
}

std::string path_join(const std::string& dir, const std::string& file)
{
    if (dir.empty() || dir.back() == '/') {
        return dir + file;
    }
    return dir + "/" + file;
}

std::string append_name_to_path(const std::string& path, const std::string& name)
{
    const size_t slash = path.find_last_of('/');
    const size_t dot = path.find_last_of('.');
    const bool has_extension = dot != std::string::npos &&
        (slash == std::string::npos || dot > slash);

    if (!has_extension) {
        return path + "_" + name;
    }

    return path.substr(0, dot) + "_" + name + path.substr(dot);
}

std::string sanitize_name(const std::string& name)
{
    std::string sanitized;
    sanitized.reserve(name.size());
    for (unsigned char ch : name) {
        if (std::isalnum(ch) || ch == '-' || ch == '_') {
            sanitized.push_back(static_cast<char>(ch));
        } else {
            sanitized.push_back('_');
        }
    }
    return sanitized.empty() ? "experiment" : sanitized;
}

std::vector<int> read_int_array(const toml::node_view<const toml::node>& node,
                                const char* key)
{
    std::vector<int> values;
    const toml::array* array = node.as_array();
    if (array == nullptr) {
        return values;
    }

    for (const auto& item : *array) {
        const auto parsed = item.value<int64_t>();
        if (!parsed) {
            throw std::runtime_error(std::string("TOML key '") + key +
                                     "' must be an array of integers");
        }
        if (*parsed < std::numeric_limits<int>::min() ||
            *parsed > std::numeric_limits<int>::max()) {
            throw std::runtime_error(std::string("TOML key '") + key +
                                     "' contains a value outside int range");
        }
        values.push_back(static_cast<int>(*parsed));
    }

    return values;
}

void set_optional_int_array(const toml::node_view<const toml::node>& node,
                            std::vector<int>& out,
                            const char* key)
{
    if (node) {
        out = read_int_array(node, key);
    }
}

std::vector<double> read_double_array(const toml::node_view<const toml::node>& node,
                                      const char* key)
{
    std::vector<double> values;
    const toml::array* array = node.as_array();
    if (array == nullptr) {
        return values;
    }

    for (const auto& item : *array) {
        if (const auto parsed_float = item.value<double>()) {
            values.push_back(*parsed_float);
        } else if (const auto parsed_int = item.value<int64_t>()) {
            values.push_back(static_cast<double>(*parsed_int));
        } else {
            throw std::runtime_error(std::string("TOML key '") + key +
                                     "' must be an array of numbers");
        }
    }

    return values;
}

void set_optional_double_array(const toml::node_view<const toml::node>& node,
                               std::vector<double>& out,
                               const char* key)
{
    if (node) {
        out = read_double_array(node, key);
    }
}

HostAieTileConfig parse_tile_string(const std::string& spec)
{
    std::stringstream ss(spec);
    std::string col_s;
    std::string row_s;
    if (!std::getline(ss, col_s, ',') || !std::getline(ss, row_s)) {
        throw std::runtime_error("AIE tile strings must use \"col,row\" format");
    }

    const int col = std::stoi(col_s);
    const int row = std::stoi(row_s);
    if (col < 0 || col > std::numeric_limits<uint16_t>::max() ||
        row < 0 || row > std::numeric_limits<uint16_t>::max()) {
        throw std::runtime_error("AIE tile coordinates must fit uint16_t");
    }

    return {static_cast<uint16_t>(col), static_cast<uint16_t>(row)};
}

HostAieTileConfig parse_tile_table(const toml::table& table)
{
    const auto col = table["col"].value<int64_t>();
    const auto row = table["row"].value<int64_t>();
    if (!col || !row) {
        throw std::runtime_error("AIE tile table entries must contain integer col and row");
    }
    if (*col < 0 || *col > std::numeric_limits<uint16_t>::max() ||
        *row < 0 || *row > std::numeric_limits<uint16_t>::max()) {
        throw std::runtime_error("AIE tile coordinates must fit uint16_t");
    }

    return {static_cast<uint16_t>(*col), static_cast<uint16_t>(*row)};
}

std::vector<HostAieTileConfig> read_tiles(const toml::node_view<const toml::node>& tiles_node)
{
    std::vector<HostAieTileConfig> tiles;
    const toml::array* tiles_array = tiles_node.as_array();
    if (tiles_array == nullptr) {
        return tiles;
    }

    for (const auto& item : *tiles_array) {
        if (const auto value = item.value<std::string>()) {
            tiles.push_back(parse_tile_string(*value));
        } else if (const auto table = item.as_table()) {
            tiles.push_back(parse_tile_table(*table));
        } else {
            throw std::runtime_error("aie_perf.tiles entries must be strings or inline tables");
        }
    }

    return tiles;
}

void read_run_section(const toml::table& config, HostRunConfig& cfg)
{
    const auto run = config["run"];
    set_optional_int(run["host_batches"], cfg.host_batches, "run.host_batches");
    set_optional_int(run["pl_iters"], cfg.pl_iters, "run.pl_iters");
    if (auto seed = run["seed"].value<int64_t>()) {
        if (*seed < 0 || *seed > static_cast<int64_t>(std::numeric_limits<unsigned>::max())) {
            throw std::runtime_error("TOML key 'run.seed' must fit unsigned");
        }
        cfg.seed = static_cast<unsigned>(*seed);
    }
}

void read_ubenchmark_section(const toml::table& config, HostRunConfig& cfg)
{
    const auto ubenchmark = config["ubenchmark"];
    set_optional_int(ubenchmark["kernel_id"], cfg.kernel_id, "ubenchmark.kernel_id");
    set_optional_int(ubenchmark["compute_repeat"], cfg.compute_repeat, "ubenchmark.compute_repeat");
}

void read_input_section(const toml::table& config, HostRunConfig& cfg)
{
    const auto input = config["input"];
    set_optional_string(input["mode"], cfg.input.mode);
    set_optional_string(input["pattern"], cfg.input.pattern);
    set_optional_double_array(input["values"], cfg.input.values, "input.values");
    set_optional_double(input["value_a"], cfg.input.value_a, "input.value_a");
    set_optional_double(input["value_b"], cfg.input.value_b, "input.value_b");
    set_optional_double(input["mean_a"], cfg.input.mean_a, "input.mean_a");
    set_optional_double(input["mean_b"], cfg.input.mean_b, "input.mean_b");
    set_optional_double(input["stddev_a"], cfg.input.stddev_a, "input.stddev_a");
    set_optional_double(input["stddev_b"], cfg.input.stddev_b, "input.stddev_b");
    set_optional_double(input["skew_a"], cfg.input.skew_a, "input.skew_a");
    set_optional_double(input["skew_b"], cfg.input.skew_b, "input.skew_b");
    set_optional(input["bypass_safe_ranges"], cfg.input.bypass_safe_ranges);
    cfg.input.min_a_set = static_cast<bool>(input["min_a"]);
    cfg.input.max_a_set = static_cast<bool>(input["max_a"]);
    cfg.input.min_b_set = static_cast<bool>(input["min_b"]);
    cfg.input.max_b_set = static_cast<bool>(input["max_b"]);
    cfg.input.range_a_set = cfg.input.min_a_set || cfg.input.max_a_set;
    cfg.input.range_b_set = cfg.input.min_b_set || cfg.input.max_b_set;
    set_optional_double(input["min_a"], cfg.input.min_a, "input.min_a");
    set_optional_double(input["max_a"], cfg.input.max_a, "input.max_a");
    set_optional_double(input["min_b"], cfg.input.min_b, "input.min_b");
    set_optional_double(input["max_b"], cfg.input.max_b, "input.max_b");
}

void read_output_section(const toml::table& config, HostRunConfig& cfg)
{
    const auto output = config["output"];
    set_optional_string(output["mode"], cfg.output.mode);
    set_optional_string(output["directory"], cfg.output.directory);
    set_optional(output["save_reference"], cfg.output.save_reference);
    set_optional(output["save_inputs"], cfg.output.save_inputs);
    set_optional(output["async_capture"], cfg.output.async_capture);
    set_optional_int(output["ring_slots"], cfg.output.ring_slots, "output.ring_slots");
    set_optional_string(output["compression"], cfg.output.compression);
    set_optional_int(output["compression_level"], cfg.output.compression_level, "output.compression_level");
}

void read_aie_perf_section(const toml::table& config, HostRunConfig& cfg)
{
    const auto aie_perf = config["aie_perf"];
    set_optional(aie_perf["enabled"], cfg.aie_perf.enabled);
    set_optional_string(aie_perf["output_mode"], cfg.aie_perf.output_mode);
    set_optional_string(aie_perf["csv"], cfg.aie_perf.csv);
    set_optional_u32(aie_perf["interval_us"], cfg.aie_perf.interval_us, "aie_perf.interval_us");
    set_optional(aie_perf["freq_mhz"], cfg.aie_perf.freq_mhz);
    cfg.aie_perf.tiles = read_tiles(aie_perf["tiles"]);
}

void read_aie_errors_section(const toml::table& config, HostRunConfig& cfg)
{
    const auto aie_errors = config["aie_errors"];
    set_optional(aie_errors["enabled"], cfg.aie_errors.enabled);
    set_optional_string(aie_errors["csv"], cfg.aie_errors.csv);
    set_optional_string(aie_errors["final_csv"], cfg.aie_errors.final_csv);
    set_optional_u32(aie_errors["interval_us"], cfg.aie_errors.interval_us, "aie_errors.interval_us");
    set_optional(aie_errors["busy_poll"], cfg.aie_errors.busy_poll);
    set_optional(aie_errors["print_immediate"], cfg.aie_errors.print_immediate);
    set_optional(aie_errors["fail_on_error"], cfg.aie_errors.fail_on_error);
    set_optional(aie_errors["dump_final"], cfg.aie_errors.dump_final);
}

void read_common_sections(const toml::table& root, HostRunConfig& cfg)
{
    set_optional_string(root["name"], cfg.name);
    set_optional_string(root["xclbin"], cfg.xclbin);
    read_run_section(root, cfg);
    read_ubenchmark_section(root, cfg);
    read_input_section(root, cfg);
    read_output_section(root, cfg);
    read_aie_perf_section(root, cfg);
    read_aie_errors_section(root, cfg);
}

std::vector<HostRunConfig> expand_batch_configs(const toml::table& root,
                                                const HostRunConfig& base)
{
    const toml::table* batch = root["batch"].as_table();
    if (batch == nullptr) {
        return {base};
    }

    bool enabled = true;
    set_optional((*batch)["enabled"], enabled);
    if (!enabled) {
        return {base};
    }

    std::vector<int> kernel_ids = read_int_array((*batch)["kernel_ids"], "batch.kernel_ids");
    std::vector<int> compute_repeats =
        read_int_array((*batch)["compute_repeats"], "batch.compute_repeats");

    if (kernel_ids.empty()) {
        kernel_ids.push_back(base.kernel_id);
    }
    if (compute_repeats.empty()) {
        compute_repeats.push_back(base.compute_repeat);
    }

    std::string output_directory_root;
    std::string aie_perf_csv_root;
    std::string aie_errors_csv_root;
    set_optional_string((*batch)["output_directory_root"], output_directory_root);
    set_optional_string((*batch)["aie_perf_csv_root"], aie_perf_csv_root);
    set_optional_string((*batch)["aie_errors_csv_root"], aie_errors_csv_root);

    std::vector<HostRunConfig> configs;
    configs.reserve(kernel_ids.size() * compute_repeats.size());
    for (int kernel_id : kernel_ids) {
        for (int compute_repeat : compute_repeats) {
            HostRunConfig cfg = base;
            std::ostringstream name;
            name << "k" << kernel_id << "_cr" << compute_repeat;
            cfg.name = sanitize_name(name.str());
            cfg.kernel_id = kernel_id;
            cfg.compute_repeat = compute_repeat;

            if (cfg.output.mode == "capture") {
                if (!output_directory_root.empty()) {
                    cfg.output.directory = path_join(output_directory_root, cfg.name);
                } else {
                    cfg.output.directory = path_join(base.output.directory, cfg.name);
                }
            }

            if (!aie_perf_csv_root.empty()) {
                cfg.aie_perf.csv = path_join(aie_perf_csv_root, cfg.name + "_aie_core_utilization.csv");
            } else {
                cfg.aie_perf.csv = append_name_to_path(base.aie_perf.csv, cfg.name);
            }

            if (!aie_errors_csv_root.empty()) {
                cfg.aie_errors.csv = path_join(aie_errors_csv_root, cfg.name + "_aie_runtime_errors.csv");
                cfg.aie_errors.final_csv = path_join(aie_errors_csv_root, cfg.name + "_aie_async_error_final.csv");
            } else {
                cfg.aie_errors.csv = append_name_to_path(base.aie_errors.csv, cfg.name);
                cfg.aie_errors.final_csv = append_name_to_path(base.aie_errors.final_csv, cfg.name);
            }

            configs.push_back(cfg);
        }
    }

    return configs;
}

} // namespace

void load_host_run_config_from_toml(const std::string& path, HostRunConfig& cfg)
{
    const auto configs = load_host_run_configs_from_toml(path);
    if (configs.size() != 1) {
        throw std::runtime_error("TOML config contains a batch; use parse_host_run_configs");
    }
    cfg = configs.front();
}

std::vector<HostRunConfig> load_host_run_configs_from_toml(const std::string& path)
{
    toml::table config;
    try {
        config = toml::parse_file(path);
    } catch (const toml::parse_error& e) {
        std::ostringstream msg;
        msg << "Failed to parse TOML config '" << path << "': " << e.description();
        throw std::runtime_error(msg.str());
    }

    const toml::table& root = config;
    HostRunConfig base;
    read_common_sections(root, base);
    return expand_batch_configs(root, base);
}
