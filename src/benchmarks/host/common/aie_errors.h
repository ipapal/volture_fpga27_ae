#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "xrt/xrt_device.h"

std::string get_aie_error_csv_path();

struct AieErrorMonitorConfig {
    bool enabled = true;
    uint32_t interval_us = 1000;
    bool busy_poll = false;
    bool print_immediate = true;
};

class AieRuntimeErrorMonitor {
public:
    explicit AieRuntimeErrorMonitor(xrt::device& device,
                                    const AieErrorMonitorConfig& config = {});
    ~AieRuntimeErrorMonitor();

    AieRuntimeErrorMonitor(const AieRuntimeErrorMonitor&) = delete;
    AieRuntimeErrorMonitor& operator=(const AieRuntimeErrorMonitor&) = delete;

    void refresh_baseline();
    void start(int batch);
    void set_batch(int batch);
    void stop();
    bool has_errors() const;
    size_t error_count() const;
    void write_csv(const std::string& csv_path) const;
    void write_final_snapshot_csv(const std::string& csv_path) const;
    void print_summary() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
