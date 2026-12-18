#pragma once

#ifdef ENABLE_AIE_UTIL

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xrt.h"

struct AieTileCoord {
    uint16_t col = 0;
    uint16_t row = 0;
};

enum HeatMapCounter : size_t {
    HM_ACTIVE = 0,
    HM_STALL = 1,
    HM_VECTOR = 2,
    HM_PROGRAM_FLOW = 3,
    HM_NUM_COUNTERS = 4
};

struct AieTileSample {
    AieTileCoord tile;
    std::array<uint32_t, HM_NUM_COUNTERS> counter_cycles{};
    uint64_t timer_cycles = 0;
};

struct AieSnapshot {
    uint64_t host_time_us = 0;
    std::vector<AieTileSample> tiles;
};

uint32_t get_aie_poll_interval_us();
std::vector<AieTileCoord> get_default_aie_tiles();
std::vector<AieTileCoord> get_aie_tiles_from_env_or_default();
std::string get_aie_util_csv_path();

class AieCoreUtilProfiler {
public:
    AieCoreUtilProfiler(xclDeviceHandle xcl_handle,
                        const std::vector<AieTileCoord>& tiles,
                        const std::string& output_mode = "detailed",
                        double freq_mhz = 1250.0);
    AieCoreUtilProfiler(const AieCoreUtilProfiler&) = delete;
    AieCoreUtilProfiler& operator=(const AieCoreUtilProfiler&) = delete;
    ~AieCoreUtilProfiler();

    bool enabled() const;
    void start();
    void reset();
    std::vector<AieTileSample> poll() const;
    AieSnapshot snapshot() const;
    void stop();
    void report_summary(const std::vector<AieTileSample>& before,
                        const std::vector<AieTileSample>& after,
                        const std::string& csv_path) const;
    void report_batch_average(const std::vector<std::vector<AieTileSample>>& before_batches,
                              const std::vector<std::vector<AieTileSample>>& after_batches,
                              const std::string& csv_path) const;
    void report_timeseries(const std::vector<AieSnapshot>& snapshots,
                           const std::string& csv_path) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // ENABLE_AIE_UTIL
