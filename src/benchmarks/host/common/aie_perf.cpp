#include "aie_perf.h"

#ifdef ENABLE_AIE_UTIL

#ifndef XRT_ENABLE_AIE
#error "ENABLE_AIE_UTIL requires compiling with -DXRT_ENABLE_AIE so ZYNQ::shim exposes AIE accessors"
#endif

#include "host_utils.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "core/edge/user/shim.h"

extern "C" {
#include "xaiengine.h"
#if __has_include("xaie_perfcnt.h")
#include "xaie_perfcnt.h"
#elif __has_include(<xaiengine/xaie_perfcnt.h>)
#include <xaiengine/xaie_perfcnt.h>
#else
#error "Cannot find xaie_perfcnt.h; add the AIE-RT perfcnt include path"
#endif
}

#ifndef AIE_UTIL_DEFAULT_TILES
#define AIE_UTIL_DEFAULT_TILES ""
#endif

#ifndef AIE_UTIL_DEFAULT_COL_BASE
#define AIE_UTIL_DEFAULT_COL_BASE 0
#endif

#ifndef AIE_UTIL_DEFAULT_ROW_BASE
#define AIE_UTIL_DEFAULT_ROW_BASE 1
#endif

#ifndef AIE_UTIL_DEFAULT_CSV
#define AIE_UTIL_DEFAULT_CSV "aie_core_utilization.csv"
#endif

namespace {

static constexpr std::array<XAie_Events, HM_NUM_COUNTERS> HEAT_MAP_EVENTS = {
    XAIE_EVENT_ACTIVE_CORE,
    XAIE_EVENT_GROUP_CORE_STALL_CORE,
    XAIE_EVENT_INSTR_VECTOR_CORE,
    XAIE_EVENT_GROUP_CORE_PROGRAM_FLOW_CORE
};

static constexpr std::array<const char*, HM_NUM_COUNTERS> HEAT_MAP_EVENT_NAMES = {
    "ACTIVE_CORE",
    "GROUP_CORE_STALL_CORE",
    "INSTR_VECTOR_CORE",
    "GROUP_CORE_PROGRAM_FLOW_CORE"
};

static constexpr uint32_t GROUP_CORE_PROGRAM_FLOW_MASK = 0x00001FE0;
static constexpr uint32_t GROUP_CORE_STALL_MASK = 0x0000000F;

uint64_t now_us()
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

void configure_xrt_heatmap_group_event(
    XAie_DevInst* dev,
    XAie_LocType loc,
    XAie_Events event,
    const AieTileCoord& tile)
{
    AieRC rc = XAIE_OK;
    if (event == XAIE_EVENT_GROUP_CORE_STALL_CORE) {
        rc = XAie_EventGroupControl(dev, loc, XAIE_CORE_MOD, event, GROUP_CORE_STALL_MASK);
    } else if (event == XAIE_EVENT_GROUP_CORE_PROGRAM_FLOW_CORE) {
        rc = XAie_EventGroupControl(dev, loc, XAIE_CORE_MOD, event, GROUP_CORE_PROGRAM_FLOW_MASK);
    }

    if (rc != XAIE_OK) {
        throw std::runtime_error(
            "XAie_EventGroupControl failed at tile col=" +
            std::to_string(tile.col) + " row=" + std::to_string(tile.row)
        );
    }
}

void clear_heatmap_counter_state(XAie_DevInst* dev, XAie_LocType loc, uint8_t counter_id)
{
    (void)XAie_PerfCounterControlReset(dev, loc, XAIE_CORE_MOD, counter_id);
    (void)XAie_PerfCounterResetControlReset(dev, loc, XAIE_CORE_MOD, counter_id);
    (void)XAie_PerfCounterEventValueReset(dev, loc, XAIE_CORE_MOD, counter_id);
    (void)XAie_PerfCounterReset(dev, loc, XAIE_CORE_MOD, counter_id);
}

double pct(uint64_t numerator, uint64_t denominator)
{
    if (denominator == 0) {
        return 0.0;
    }
    double value = 100.0 * static_cast<double>(numerator) /
                   static_cast<double>(denominator);
    if (value < 0.0) {
        return 0.0;
    }
    if (value > 100.0) {
        return 100.0;
    }
    return value;
}

double cycles_to_ms(uint64_t cycles, double freq_mhz)
{
    if (freq_mhz <= 0.0) {
        return 0.0;
    }
    return static_cast<double>(cycles) / (freq_mhz * 1000.0);
}

std::string trim_copy(const std::string& s)
{
    const auto first = s.find_first_not_of(" \t\n\r");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = s.find_last_not_of(" \t\n\r");
    return s.substr(first, last - first + 1);
}

std::vector<AieTileCoord> parse_aie_tiles(const std::string& spec)
{
    std::vector<AieTileCoord> tiles;
    std::stringstream ss(spec);
    std::string token;

    while (std::getline(ss, token, ';')) {
        token = trim_copy(token);
        if (token.empty()) {
            continue;
        }

        const auto comma = token.find(',');
        if (comma == std::string::npos) {
            throw std::runtime_error(
                "Invalid AIE tile entry '" + token +
                "'. Expected format is col,row;col,row"
            );
        }

        AieTileCoord tile;
        tile.col = static_cast<uint16_t>(std::stoul(trim_copy(token.substr(0, comma))));
        tile.row = static_cast<uint16_t>(std::stoul(trim_copy(token.substr(comma + 1))));
        tiles.push_back(tile);
    }

    return tiles;
}

std::vector<AieTileCoord> make_default_aie_tiles()
{
    std::vector<AieTileCoord> tiles;
    tiles.reserve(static_cast<size_t>(UBENCH_NUM_COLUMNS) * UBENCH_COLUMN_HEIGHT);

    for (int col = 0; col < UBENCH_NUM_COLUMNS; ++col) {
        for (int row = 0; row < UBENCH_COLUMN_HEIGHT; ++row) {
            AieTileCoord tile;
            tile.col = static_cast<uint16_t>(AIE_UTIL_DEFAULT_COL_BASE + col);
            tile.row = static_cast<uint16_t>(AIE_UTIL_DEFAULT_ROW_BASE + row);
            tiles.push_back(tile);
        }
    }

    return tiles;
}

uint32_t delta_u32(uint32_t after, uint32_t before)
{
    return after - before;
}

} // namespace

uint32_t get_aie_poll_interval_us()
{
    const char* env = std::getenv("AIE_UTIL_INTERVAL_US");
    if (env != nullptr && std::strlen(env) > 0) {
        return static_cast<uint32_t>(std::stoul(env));
    }
    return 0;
}

std::vector<AieTileCoord> get_aie_tiles_from_env_or_default()
{
    const char* env = std::getenv("AIE_UTIL_TILES");
    if (env != nullptr && std::strlen(env) > 0) {
        return parse_aie_tiles(env);
    }

    const std::string compile_time_spec = AIE_UTIL_DEFAULT_TILES;
    if (!trim_copy(compile_time_spec).empty()) {
        return parse_aie_tiles(compile_time_spec);
    }

    return make_default_aie_tiles();
}

std::vector<AieTileCoord> get_default_aie_tiles()
{
    return make_default_aie_tiles();
}

std::string get_aie_util_csv_path()
{
    const char* env = std::getenv("AIE_UTIL_CSV");
    return (env != nullptr && std::strlen(env) > 0) ? env : AIE_UTIL_DEFAULT_CSV;
}

struct AieCoreUtilProfiler::Impl {
    struct DeltaValues {
        uint64_t active_raw = 0;
        uint64_t active_effective = 0;
        uint64_t stall = 0;
        uint64_t active_util = 0;
        uint64_t vector = 0;
        uint64_t program = 0;
        uint64_t timer = 0;
        bool active_clamped = false;
    };

    struct DeltaAccumulator {
        uint64_t active_raw = 0;
        uint64_t active_effective = 0;
        uint64_t stall = 0;
        uint64_t active_util = 0;
        uint64_t vector = 0;
        uint64_t program = 0;
        uint64_t timer = 0;
        size_t clamped_count = 0;
        size_t samples = 0;
    };

    Impl(xclDeviceHandle xcl_handle,
         const std::vector<AieTileCoord>& tiles,
         const std::string& output_mode,
         double freq_mhz)
        : tiles_(tiles), output_mode_(output_mode), freq_mhz_(freq_mhz)
    {
        if (tiles_.empty()) {
            return;
        }

        auto drv = ZYNQ::shim::handleCheck(xcl_handle);
        if (!drv) {
            throw std::runtime_error("Could not get XRT edge shim from xclDeviceHandle");
        }

        auto aie_array = drv->getAieArray();
        if (!aie_array) {
            throw std::runtime_error("XRT returned a null AIE array");
        }

        aie_dev_inst_ = aie_array->getDevInst();
        if (!aie_dev_inst_) {
            throw std::runtime_error("XRT returned a null XAie_DevInst (getDevInst)");
        }
    }

    bool enabled() const
    {
        return !tiles_.empty();
    }

    void start()
    {
        if (!enabled() || started_) {
            return;
        }

        configure_and_reset_counters();
        started_ = true;

        std::cout << "AIE heat_map profiling enabled for " << tiles_.size() << " tile(s).\n";
        std::cout << "Tile format is absolute hardware col,row. Counters: ACTIVE, STALL, VECTOR, PROGRAM_FLOW using raw XAie_PerfCounter APIs.\n";
    }

    void reset()
    {
        if (!started_) {
            return;
        }

        configure_and_reset_counters();
    }

    void configure_and_reset_counters()
    {
        for (const auto& tile : tiles_) {
            const auto loc = XAie_TileLoc(tile.col, tile.row);

            uint64_t timer_value = 0;
            auto rc = XAie_ReadTimer(aie_dev_inst_, loc, XAIE_CORE_MOD, &timer_value);
            if (rc != XAIE_OK) {
                throw std::runtime_error("XAie_ReadTimer failed at tile col=" +
                                         std::to_string(tile.col) + " row=" +
                                         std::to_string(tile.row));
            }

            for (uint8_t c = 0; c < HM_NUM_COUNTERS; ++c) {
                clear_heatmap_counter_state(aie_dev_inst_, loc, c);
            }

            for (uint8_t c = 0; c < HM_NUM_COUNTERS; ++c) {
                const auto event = HEAT_MAP_EVENTS[c];
                configure_xrt_heatmap_group_event(aie_dev_inst_, loc, event, tile);

                rc = XAie_PerfCounterControlSet(
                    aie_dev_inst_, loc, XAIE_CORE_MOD, c, event, event
                );
                if (rc != XAIE_OK) {
                    throw std::runtime_error(std::string("XAie_PerfCounterControlSet failed for ") +
                                             HEAT_MAP_EVENT_NAMES[c] + " at tile col=" +
                                             std::to_string(tile.col) + " row=" +
                                             std::to_string(tile.row));
                }

                rc = XAie_PerfCounterReset(aie_dev_inst_, loc, XAIE_CORE_MOD, c);
                if (rc != XAIE_OK) {
                    throw std::runtime_error(std::string("XAie_PerfCounterReset failed for ") +
                                             HEAT_MAP_EVENT_NAMES[c] + " at tile col=" +
                                             std::to_string(tile.col) + " row=" +
                                             std::to_string(tile.row));
                }
            }
        }
    }

    std::vector<AieTileSample> poll() const
    {
        if (!started_) {
            return {};
        }

        std::vector<AieTileSample> samples;
        samples.reserve(tiles_.size());

        for (const auto& tile : tiles_) {
            AieTileSample sample;
            sample.tile = tile;
            const auto loc = XAie_TileLoc(tile.col, tile.row);

            for (uint8_t c = 0; c < HM_NUM_COUNTERS; ++c) {
                auto rc = XAie_PerfCounterGet(
                    aie_dev_inst_, loc, XAIE_CORE_MOD, c, &sample.counter_cycles[c]
                );
                if (rc != XAIE_OK) {
                    throw std::runtime_error(std::string("XAie_PerfCounterGet failed for ") +
                                             HEAT_MAP_EVENT_NAMES[c] + " at tile col=" +
                                             std::to_string(tile.col) + " row=" +
                                             std::to_string(tile.row));
                }
            }

            auto rc = XAie_ReadTimer(aie_dev_inst_, loc, XAIE_CORE_MOD, &sample.timer_cycles);
            if (rc != XAIE_OK) {
                throw std::runtime_error("XAie_ReadTimer failed while polling tile col=" +
                                         std::to_string(tile.col) + " row=" +
                                         std::to_string(tile.row));
            }

            samples.push_back(sample);
        }

        return samples;
    }

    AieSnapshot snapshot() const
    {
        AieSnapshot s;
        s.host_time_us = now_us();
        s.tiles = poll();
        return s;
    }

    void stop()
    {
        if (!started_) {
            return;
        }

        for (const auto& tile : tiles_) {
            const auto loc = XAie_TileLoc(tile.col, tile.row);
            for (uint8_t c = 0; c < HM_NUM_COUNTERS; ++c) {
                clear_heatmap_counter_state(aie_dev_inst_, loc, c);
            }
        }

        started_ = false;
    }

    void report_summary(const std::vector<AieTileSample>& before,
                        const std::vector<AieTileSample>& after,
                        const std::string& csv_path) const
    {
        if (before.size() != after.size()) {
            throw std::runtime_error("AIE heat_map sample size mismatch");
        }

        std::ofstream csv(csv_path);
        if (!csv) {
            throw std::runtime_error("Failed to open AIE heat_map CSV: " + csv_path);
        }

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "\nAIE heat_map estimate\n";
        std::cout << "----------------------------------------\n";

        if (output_mode_ == "detailed") {
            csv << "col,row,active_delta_raw,active_delta_effective,stall_delta,active_util_delta,"
                   "vector_delta,program_flow_delta,timer_delta,"
                   "active_ms,stall_ms,active_util_ms,vector_instr_count,program_flow_count,"
                   "active_pct_timer,stall_pct_timer,active_util_pct_timer,vector_per_timer_pct,program_per_timer_pct\n";

            for (size_t i = 0; i < before.size(); ++i) {
                print_and_write_delta(csv, before[i], after[i], freq_mhz_, true);
            }
        } else if (output_mode_ == "average") {
            csv << "metric,average_value\n";
            print_and_write_average_delta(csv, before, after, freq_mhz_);
        } else {
            throw std::runtime_error("Unknown AIE output mode: " + output_mode_);
        }

        std::cout << "AIE heat_map CSV: " << csv_path << "\n";
    }

    void report_timeseries(const std::vector<AieSnapshot>& snapshots,
                           const std::string& csv_path) const
    {
        std::ofstream csv(csv_path);
        if (!csv) {
            throw std::runtime_error("Failed to open AIE heat_map timeseries CSV: " + csv_path);
        }

        csv << "sample_idx,host_time_us,host_delta_us,col,row,"
               "active_delta_raw,active_delta_effective,stall_delta,active_util_delta,"
               "vector_delta,program_flow_delta,timer_delta,"
               "active_ms,stall_ms,active_util_ms,vector_instr_count,program_flow_count,"
               "active_pct_timer,stall_pct_timer,active_util_pct_timer,vector_per_timer_pct,program_per_timer_pct\n";

        if (snapshots.size() < 2) {
            return;
        }

        for (size_t s = 1; s < snapshots.size(); ++s) {
            const auto& prev = snapshots[s - 1];
            const auto& curr = snapshots[s];
            if (prev.tiles.size() != curr.tiles.size()) {
                throw std::runtime_error("AIE heat_map timeseries tile count mismatch");
            }

            const uint64_t host_delta_us = curr.host_time_us - prev.host_time_us;
            for (size_t i = 0; i < curr.tiles.size(); ++i) {
                write_delta_csv_only(csv, s, curr.host_time_us, host_delta_us,
                                     prev.tiles[i], curr.tiles[i], freq_mhz_);
            }
        }

        std::cout << "AIE heat_map timeseries CSV: " << csv_path << "\n";
    }

    void report_batch_average(const std::vector<std::vector<AieTileSample>>& before_batches,
                              const std::vector<std::vector<AieTileSample>>& after_batches,
                              const std::string& csv_path) const
    {
        if (before_batches.size() != after_batches.size() || before_batches.empty()) {
            throw std::runtime_error("AIE heat_map batch sample size mismatch");
        }

        const size_t batches = before_batches.size();
        const size_t num_tiles = before_batches[0].size();
        if (num_tiles == 0) {
            throw std::runtime_error("AIE heat_map batch samples are empty");
        }

        std::vector<DeltaAccumulator> per_tile(num_tiles);
        DeltaAccumulator total;

        for (size_t b = 0; b < batches; ++b) {
            if (before_batches[b].size() != num_tiles || after_batches[b].size() != num_tiles) {
                throw std::runtime_error("AIE heat_map batch tile count mismatch");
            }

            for (size_t t = 0; t < num_tiles; ++t) {
                validate_same_tile(before_batches[b][t], after_batches[b][t]);
                const auto d = compute_delta(before_batches[b][t], after_batches[b][t]);
                accumulate_delta(per_tile[t], d);
                accumulate_delta(total, d);
            }
        }

        std::ofstream csv(csv_path);
        if (!csv) {
            throw std::runtime_error("Failed to open AIE heat_map CSV: " + csv_path);
        }

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "\nAIE heat_map average across " << batches << " host batch(es)\n";
        std::cout << "----------------------------------------\n";

        if (output_mode_ == "detailed") {
            csv << "col,row,batches,avg_active_delta_raw,avg_active_delta_effective,"
                   "avg_stall_delta,avg_active_util_delta,avg_vector_delta,"
                   "avg_program_flow_delta,avg_timer_delta,avg_active_ms,avg_stall_ms,"
                   "avg_active_util_ms,avg_vector_instr_count,avg_program_flow_count,"
                   "active_pct_timer,stall_pct_timer,active_util_pct_timer,"
                   "vector_per_timer_pct,program_per_timer_pct,clamped_batches\n";

            for (size_t t = 0; t < num_tiles; ++t) {
                print_and_write_accumulator(csv, before_batches[0][t].tile, per_tile[t], true);
            }
        } else if (output_mode_ == "average") {
            csv << "metric,average_value\n";
            print_and_write_total_average(csv, total, num_tiles, batches);
        } else {
            throw std::runtime_error("Unknown AIE output mode: " + output_mode_);
        }

        std::cout << "AIE heat_map CSV: " << csv_path << "\n";
    }

    static DeltaValues compute_delta(const AieTileSample& b, const AieTileSample& a)
    {
        DeltaValues d;
        d.active_raw = delta_u32(a.counter_cycles[HM_ACTIVE], b.counter_cycles[HM_ACTIVE]);
        d.stall = delta_u32(a.counter_cycles[HM_STALL], b.counter_cycles[HM_STALL]);
        d.vector = delta_u32(a.counter_cycles[HM_VECTOR], b.counter_cycles[HM_VECTOR]);
        d.program = delta_u32(a.counter_cycles[HM_PROGRAM_FLOW], b.counter_cycles[HM_PROGRAM_FLOW]);
        d.timer = a.timer_cycles - b.timer_cycles;

        d.active_effective = d.active_raw;
        if (d.timer > 0 && d.active_effective > d.timer) {
            d.active_effective = d.timer;
            d.active_clamped = true;
        }

        const uint64_t effective_stall = std::min<uint64_t>(d.stall, d.active_effective);
        d.active_util = d.active_effective - effective_stall;
        return d;
    }

    static void validate_same_tile(const AieTileSample& b, const AieTileSample& a)
    {
        if (b.tile.col != a.tile.col || b.tile.row != a.tile.row) {
            throw std::runtime_error("AIE heat_map tile order mismatch");
        }
    }

    static void print_and_write_delta(std::ofstream& csv,
                                      const AieTileSample& b,
                                      const AieTileSample& a,
                                      double freq_mhz,
                                      bool print)
    {
        validate_same_tile(b, a);
        const auto d = compute_delta(b, a);

        const double active_pct = pct(d.active_effective, d.timer);
        const double stall_pct = pct(d.stall, d.timer);
        const double active_util_pct = pct(d.active_util, d.timer);
        const double vector_pct = pct(d.vector, d.timer);
        const double program_pct = pct(d.program, d.timer);

        if (print) {
            std::cout << "tile col=" << b.tile.col
                      << " row=" << b.tile.row
                      << " active=" << active_pct << "%"
                      << " stall=" << stall_pct << "%"
                      << " active_util=" << active_util_pct << "%"
                      << " vector/timer=" << vector_pct << "%"
                      << " program/timer=" << program_pct << "%"
                      << " raw(active,stall,vector,program,timer)=("
                      << d.active_raw << ',' << d.stall << ',' << d.vector << ','
                      << d.program << ',' << d.timer << ")";
            if (d.active_clamped) {
                std::cout << " [ACTIVE_CORE raw delta clamped for % reporting]";
            }
            std::cout << "\n";
        }

        csv << b.tile.col << ','
            << b.tile.row << ','
            << d.active_raw << ','
            << d.active_effective << ','
            << d.stall << ','
            << d.active_util << ','
            << d.vector << ','
            << d.program << ','
            << d.timer << ','
            << cycles_to_ms(d.active_effective, freq_mhz) << ','
            << cycles_to_ms(d.stall, freq_mhz) << ','
            << cycles_to_ms(d.active_util, freq_mhz) << ','
            << d.vector << ','
            << d.program << ','
            << active_pct << ','
            << stall_pct << ','
            << active_util_pct << ','
            << vector_pct << ','
            << program_pct << '\n';
    }

    static void write_delta_csv_only(std::ofstream& csv,
                                     size_t sample_idx,
                                     uint64_t host_time_us,
                                     uint64_t host_delta_us,
                                     const AieTileSample& b,
                                     const AieTileSample& a,
                                     double freq_mhz)
    {
        validate_same_tile(b, a);
        const auto d = compute_delta(b, a);

        csv << sample_idx << ','
            << host_time_us << ','
            << host_delta_us << ','
            << b.tile.col << ','
            << b.tile.row << ','
            << d.active_raw << ','
            << d.active_effective << ','
            << d.stall << ','
            << d.active_util << ','
            << d.vector << ','
            << d.program << ','
            << d.timer << ','
            << cycles_to_ms(d.active_effective, freq_mhz) << ','
            << cycles_to_ms(d.stall, freq_mhz) << ','
            << cycles_to_ms(d.active_util, freq_mhz) << ','
            << d.vector << ','
            << d.program << ','
            << pct(d.active_effective, d.timer) << ','
            << pct(d.stall, d.timer) << ','
            << pct(d.active_util, d.timer) << ','
            << pct(d.vector, d.timer) << ','
            << pct(d.program, d.timer) << '\n';
    }

    static void print_and_write_average_delta(std::ofstream& csv,
                                              const std::vector<AieTileSample>& before,
                                              const std::vector<AieTileSample>& after,
                                              double freq_mhz)
    {
        if (before.size() != after.size() || before.empty()) {
            throw std::runtime_error("Cannot compute average with mismatched or empty samples");
        }

        uint64_t sum_active_raw = 0;
        uint64_t sum_active_effective = 0;
        uint64_t sum_stall = 0;
        uint64_t sum_active_util = 0;
        uint64_t sum_vector = 0;
        uint64_t sum_program = 0;
        uint64_t sum_timer = 0;
        size_t clamped_count = 0;

        for (size_t i = 0; i < before.size(); ++i) {
            const auto d = compute_delta(before[i], after[i]);
            sum_active_raw += d.active_raw;
            sum_active_effective += d.active_effective;
            sum_stall += d.stall;
            sum_active_util += d.active_util;
            sum_vector += d.vector;
            sum_program += d.program;
            sum_timer += d.timer;
            if (d.active_clamped) {
                clamped_count++;
            }
        }

        const size_t num_tiles = before.size();
        const double avg_active_effective = static_cast<double>(sum_active_effective) / num_tiles;
        const double avg_stall = static_cast<double>(sum_stall) / num_tiles;
        const double avg_active_util = static_cast<double>(sum_active_util) / num_tiles;
        const double avg_vector = static_cast<double>(sum_vector) / num_tiles;
        const double avg_program = static_cast<double>(sum_program) / num_tiles;
        const double avg_timer = static_cast<double>(sum_timer) / num_tiles;

        const double active_pct = pct(sum_active_effective, sum_timer);
        const double stall_pct = pct(sum_stall, sum_timer);
        const double active_util_pct = pct(sum_active_util, sum_timer);
        const double vector_pct = pct(sum_vector, sum_timer);
        const double program_pct = pct(sum_program, sum_timer);

        std::cout << "Aggregated statistics across " << num_tiles << " tile(s):\n";
        std::cout << "  active=" << active_pct << "%"
                  << " stall=" << stall_pct << "%"
                  << " active_util=" << active_util_pct << "%"
                  << " vector/timer=" << vector_pct << "%"
                  << " program/timer=" << program_pct << "%\n";
        std::cout << "  raw_averages(active,stall,vector,program,timer)=("
                  << static_cast<double>(sum_active_raw) / num_tiles << ','
                  << avg_stall << ',' << avg_vector << ','
                  << avg_program << ',' << avg_timer << ")\n";
        if (clamped_count > 0) {
            std::cout << "  [ACTIVE_CORE raw delta clamped in " << clamped_count << " tile(s)]\n";
        }

        csv << "active_utilization_pct," << active_pct << "\n";
        csv << "stall_utilization_pct," << stall_pct << "\n";
        csv << "active_util_utilization_pct," << active_util_pct << "\n";
        csv << "vector_per_timer_pct," << vector_pct << "\n";
        csv << "program_per_timer_pct," << program_pct << "\n";
        csv << "avg_active_cycles," << avg_active_effective << "\n";
        csv << "avg_stall_cycles," << avg_stall << "\n";
        csv << "avg_active_util_cycles," << avg_active_util << "\n";
        csv << "avg_vector_instructions," << avg_vector << "\n";
        csv << "avg_program_flow_count," << avg_program << "\n";
        csv << "avg_timer_cycles," << avg_timer << "\n";
        csv << "avg_active_ms," << cycles_to_ms(sum_active_effective, freq_mhz) / num_tiles << "\n";
        csv << "avg_stall_ms," << cycles_to_ms(sum_stall, freq_mhz) / num_tiles << "\n";
        csv << "total_tiles," << num_tiles << "\n";
    }

    static void accumulate_delta(DeltaAccumulator& acc, const DeltaValues& d)
    {
        acc.active_raw += d.active_raw;
        acc.active_effective += d.active_effective;
        acc.stall += d.stall;
        acc.active_util += d.active_util;
        acc.vector += d.vector;
        acc.program += d.program;
        acc.timer += d.timer;
        acc.clamped_count += d.active_clamped ? 1 : 0;
        acc.samples++;
    }

    void print_and_write_accumulator(std::ofstream& csv,
                                     const AieTileCoord& tile,
                                     const DeltaAccumulator& acc,
                                     bool print) const
    {
        if (acc.samples == 0) {
            throw std::runtime_error("Cannot report empty AIE accumulator");
        }

        const double samples = static_cast<double>(acc.samples);
        const double avg_active_raw = static_cast<double>(acc.active_raw) / samples;
        const double avg_active_effective = static_cast<double>(acc.active_effective) / samples;
        const double avg_stall = static_cast<double>(acc.stall) / samples;
        const double avg_active_util = static_cast<double>(acc.active_util) / samples;
        const double avg_vector = static_cast<double>(acc.vector) / samples;
        const double avg_program = static_cast<double>(acc.program) / samples;
        const double avg_timer = static_cast<double>(acc.timer) / samples;

        const double active_pct = pct(acc.active_effective, acc.timer);
        const double stall_pct = pct(acc.stall, acc.timer);
        const double active_util_pct = pct(acc.active_util, acc.timer);
        const double vector_pct = pct(acc.vector, acc.timer);
        const double program_pct = pct(acc.program, acc.timer);

        if (print) {
            std::cout << "tile col=" << tile.col
                      << " row=" << tile.row
                      << " avg_active=" << active_pct << "%"
                      << " avg_stall=" << stall_pct << "%"
                      << " avg_active_util=" << active_util_pct << "%"
                      << " avg_vector/timer=" << vector_pct << "%"
                      << " avg_program/timer=" << program_pct << "%\n";
        }

        csv << tile.col << ','
            << tile.row << ','
            << acc.samples << ','
            << avg_active_raw << ','
            << avg_active_effective << ','
            << avg_stall << ','
            << avg_active_util << ','
            << avg_vector << ','
            << avg_program << ','
            << avg_timer << ','
            << cycles_to_ms(static_cast<uint64_t>(avg_active_effective), freq_mhz_) << ','
            << cycles_to_ms(static_cast<uint64_t>(avg_stall), freq_mhz_) << ','
            << cycles_to_ms(static_cast<uint64_t>(avg_active_util), freq_mhz_) << ','
            << avg_vector << ','
            << avg_program << ','
            << active_pct << ','
            << stall_pct << ','
            << active_util_pct << ','
            << vector_pct << ','
            << program_pct << ','
            << acc.clamped_count << '\n';
    }

    void print_and_write_total_average(std::ofstream& csv,
                                       const DeltaAccumulator& total,
                                       size_t num_tiles,
                                       size_t batches) const
    {
        if (total.samples == 0) {
            throw std::runtime_error("Cannot report empty AIE accumulator");
        }

        const double samples = static_cast<double>(total.samples);
        const double active_pct = pct(total.active_effective, total.timer);
        const double stall_pct = pct(total.stall, total.timer);
        const double active_util_pct = pct(total.active_util, total.timer);
        const double vector_pct = pct(total.vector, total.timer);
        const double program_pct = pct(total.program, total.timer);

        std::cout << "Aggregated average across " << num_tiles << " tile(s) and "
                  << batches << " host batch(es):\n";
        std::cout << "  active=" << active_pct << "%"
                  << " stall=" << stall_pct << "%"
                  << " active_util=" << active_util_pct << "%"
                  << " vector/timer=" << vector_pct << "%"
                  << " program/timer=" << program_pct << "%\n";

        csv << "active_utilization_pct," << active_pct << "\n";
        csv << "stall_utilization_pct," << stall_pct << "\n";
        csv << "active_util_utilization_pct," << active_util_pct << "\n";
        csv << "vector_per_timer_pct," << vector_pct << "\n";
        csv << "program_per_timer_pct," << program_pct << "\n";
        csv << "avg_active_cycles," << static_cast<double>(total.active_effective) / samples << "\n";
        csv << "avg_stall_cycles," << static_cast<double>(total.stall) / samples << "\n";
        csv << "avg_active_util_cycles," << static_cast<double>(total.active_util) / samples << "\n";
        csv << "avg_vector_instructions," << static_cast<double>(total.vector) / samples << "\n";
        csv << "avg_program_flow_count," << static_cast<double>(total.program) / samples << "\n";
        csv << "avg_timer_cycles," << static_cast<double>(total.timer) / samples << "\n";
        csv << "avg_active_ms," << cycles_to_ms(total.active_effective, freq_mhz_) / samples << "\n";
        csv << "avg_stall_ms," << cycles_to_ms(total.stall, freq_mhz_) / samples << "\n";
        csv << "total_tiles," << num_tiles << "\n";
        csv << "host_batches," << batches << "\n";
        csv << "tile_batch_samples," << total.samples << "\n";
        csv << "clamped_samples," << total.clamped_count << "\n";
    }

    std::vector<AieTileCoord> tiles_;
    XAie_DevInst* aie_dev_inst_ = nullptr;
    bool started_ = false;
    std::string output_mode_ = "detailed";
    double freq_mhz_ = 1250.0;
};

AieCoreUtilProfiler::AieCoreUtilProfiler(xclDeviceHandle xcl_handle,
                                         const std::vector<AieTileCoord>& tiles,
                                         const std::string& output_mode,
                                         double freq_mhz)
    : impl_(std::make_unique<Impl>(xcl_handle, tiles, output_mode, freq_mhz))
{
}

AieCoreUtilProfiler::~AieCoreUtilProfiler()
{
    try {
        stop();
    } catch (...) {
    }
}

bool AieCoreUtilProfiler::enabled() const
{
    return impl_->enabled();
}

void AieCoreUtilProfiler::start()
{
    impl_->start();
}

void AieCoreUtilProfiler::reset()
{
    impl_->reset();
}

std::vector<AieTileSample> AieCoreUtilProfiler::poll() const
{
    return impl_->poll();
}

AieSnapshot AieCoreUtilProfiler::snapshot() const
{
    return impl_->snapshot();
}

void AieCoreUtilProfiler::stop()
{
    impl_->stop();
}

void AieCoreUtilProfiler::report_summary(const std::vector<AieTileSample>& before,
                                         const std::vector<AieTileSample>& after,
                                         const std::string& csv_path) const
{
    impl_->report_summary(before, after, csv_path);
}

void AieCoreUtilProfiler::report_batch_average(
    const std::vector<std::vector<AieTileSample>>& before_batches,
    const std::vector<std::vector<AieTileSample>>& after_batches,
    const std::string& csv_path) const
{
    impl_->report_batch_average(before_batches, after_batches, csv_path);
}

void AieCoreUtilProfiler::report_timeseries(const std::vector<AieSnapshot>& snapshots,
                                            const std::string& csv_path) const
{
    impl_->report_timeseries(snapshots, csv_path);
}

#endif // ENABLE_AIE_UTIL
