#include "aie_errors.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

#if __has_include(<experimental/xrt_error.h>)
#include <experimental/xrt_error.h>
#define UBENCH_HAVE_XRT_ERROR_API 1
#else
#define UBENCH_HAVE_XRT_ERROR_API 0
#endif

namespace {

uint64_t host_now_us()
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

struct AieRuntimeErrorEvent {
    uint64_t host_time_us = 0;
    uint64_t xrt_timestamp = 0;
    uint64_t error_code = 0;
    int batch = -1;
    std::string description;
};

void write_csv_description(std::ostream& os, const std::string& description)
{
    os << '"';
    for (char c : description) {
        if (c == '"') {
            os << "\"\"";
        } else if (c == '\n' || c == '\r') {
            os << ' ';
        } else {
            os << c;
        }
    }
    os << '"';
}

#if UBENCH_HAVE_XRT_ERROR_API
const char* error_class_name(xrtErrorClass error_class)
{
    switch (error_class) {
    case XRT_ERROR_CLASS_SYSTEM:
        return "system";
    case XRT_ERROR_CLASS_AIE:
        return "aie";
    case XRT_ERROR_CLASS_HARDWARE:
        return "hardware";
    default:
        return "unknown";
    }
}
#endif

} // namespace

std::string get_aie_error_csv_path()
{
    const char* env = std::getenv("AIE_ERROR_CSV");
    return (env != nullptr && std::strlen(env) > 0) ? env : "aie_runtime_errors.csv";
}

class AieRuntimeErrorMonitor::Impl {
public:
    explicit Impl(xrt::device& device, const AieErrorMonitorConfig& config)
#if UBENCH_HAVE_XRT_ERROR_API
        : device_(device),
          poll_interval_us_(config.interval_us),
          busy_poll_(config.busy_poll),
          print_immediate_(config.print_immediate),
          enabled_(config.enabled)
#endif
    {
#if UBENCH_HAVE_XRT_ERROR_API
        if (enabled_) {
            refresh_baseline();
        } else {
            std::cout << "AIE async-error monitor disabled by TOML config.\n";
        }
#else
        (void)config;
        std::cout << "AIE async-error monitor disabled: xrt/xrt_error.h was not found at compile time.\n";
#endif
    }

    void refresh_baseline()
    {
#if UBENCH_HAVE_XRT_ERROR_API
        const auto sample = read_current_error();
        baseline_timestamp_ = sample.xrt_timestamp;
        last_seen_timestamp_ = sample.xrt_timestamp;
        std::cout << "AIE async-error baseline: code=0x"
                  << std::hex << sample.error_code << std::dec
                  << " timestamp=" << sample.xrt_timestamp << "\n";
#else
        std::cout << "AIE async-error monitor disabled: xrt/xrt_error.h was not found at compile time.\n";
#endif
    }

    void start(int batch)
    {
#if UBENCH_HAVE_XRT_ERROR_API
        if (!enabled_ || running_) {
            return;
        }

        current_batch_ = batch;
        stop_.store(false, std::memory_order_relaxed);
        thread_exception_ = nullptr;
        running_ = true;

        poll_thread_ = std::thread([this]() {
            try {
                while (!stop_.load(std::memory_order_relaxed)) {
                    poll_once();
                    if (busy_poll_) {
                        continue;
                    }
                    if (poll_interval_us_ == 0) {
                        std::this_thread::yield();
                    } else {
                        std::this_thread::sleep_for(std::chrono::microseconds(poll_interval_us_));
                    }
                }
            } catch (...) {
                thread_exception_ = std::current_exception();
            }
        });
#else
        (void)batch;
#endif
    }

    void set_batch(int batch)
    {
#if UBENCH_HAVE_XRT_ERROR_API
        current_batch_.store(batch, std::memory_order_relaxed);
#else
        (void)batch;
#endif
    }

    void stop()
    {
#if UBENCH_HAVE_XRT_ERROR_API
        if (!running_) {
            return;
        }

        stop_.store(true, std::memory_order_relaxed);
        if (poll_thread_.joinable()) {
            poll_thread_.join();
        }
        running_ = false;

        poll_once();

        if (thread_exception_) {
            std::rethrow_exception(thread_exception_);
        }
#endif
    }

    bool has_errors() const
    {
#if UBENCH_HAVE_XRT_ERROR_API
        return !events_.empty();
#else
        return false;
#endif
    }

    size_t error_count() const
    {
#if UBENCH_HAVE_XRT_ERROR_API
        return events_.size();
#else
        return 0;
#endif
    }

    void write_csv(const std::string& csv_path) const
    {
#if UBENCH_HAVE_XRT_ERROR_API
        std::ofstream csv(csv_path);
        if (!csv) {
            throw std::runtime_error("Failed to open AIE error CSV: " + csv_path);
        }

        csv << "event_idx,batch,host_time_us,xrt_timestamp,error_code_hex,description\n";
        for (size_t i = 0; i < events_.size(); ++i) {
            const auto& e = events_[i];
            csv << i << ','
                << e.batch << ','
                << e.host_time_us << ','
                << e.xrt_timestamp << ",0x"
                << std::hex << e.error_code << std::dec << ',';
            write_csv_description(csv, e.description);
            csv << "\n";
        }
#else
        (void)csv_path;
#endif
    }

    void write_final_snapshot_csv(const std::string& csv_path) const
    {
#if UBENCH_HAVE_XRT_ERROR_API
        std::ofstream csv(csv_path);
        if (!csv) {
            throw std::runtime_error("Failed to open final AIE error snapshot CSV: " + csv_path);
        }

        csv << "class,host_time_us,xrt_timestamp,error_code_hex,description\n";
        const xrtErrorClass classes[] = {
            XRT_ERROR_CLASS_SYSTEM,
            XRT_ERROR_CLASS_AIE,
            XRT_ERROR_CLASS_HARDWARE
        };

        for (const auto error_class : classes) {
            try {
                xrt::error err(device_, error_class);
                const auto timestamp = static_cast<uint64_t>(err.get_timestamp());
                const auto error_code = static_cast<uint64_t>(err.get_error_code());
                if (error_code == 0 || timestamp == 0) {
                    continue;
                }

                csv << error_class_name(error_class) << ','
                    << host_now_us() << ','
                    << timestamp << ",0x"
                    << std::hex << error_code << std::dec << ',';
                write_csv_description(csv, err.to_string());
                csv << "\n";
            } catch (const std::exception& e) {
                csv << error_class_name(error_class) << ','
                    << host_now_us() << ",0,0x0,";
                write_csv_description(csv, std::string("snapshot query failed: ") + e.what());
                csv << "\n";
            }
        }
#else
        (void)csv_path;
#endif
    }

    void print_summary() const
    {
#if UBENCH_HAVE_XRT_ERROR_API
        if (events_.empty()) {
            std::cout << "AIE async-error monitor: no new AIE errors captured during datamover execution.\n";
            return;
        }

        std::cerr << "AIE async-error monitor captured " << events_.size()
                  << " new error event(s).\n";
        const auto& last = events_.back();
        std::cerr << "Last AIE error: batch=" << last.batch
                  << " code=0x" << std::hex << last.error_code << std::dec
                  << " timestamp=" << last.xrt_timestamp << "\n"
                  << last.description << "\n";
#else
        std::cout << "AIE async-error monitor unavailable in this build.\n";
#endif
    }

private:
#if UBENCH_HAVE_XRT_ERROR_API
    AieRuntimeErrorEvent read_current_error() const
    {
        xrt::error err(device_, XRT_ERROR_CLASS_AIE);

        AieRuntimeErrorEvent event;
        event.host_time_us = host_now_us();
        event.xrt_timestamp = static_cast<uint64_t>(err.get_timestamp());
        event.error_code = static_cast<uint64_t>(err.get_error_code());
        event.batch = current_batch_.load(std::memory_order_relaxed);
        if (event.error_code != 0) {
            event.description = err.to_string();
        }
        return event;
    }

    void poll_once()
    {
        const auto event = read_current_error();

        if (event.error_code == 0 || event.xrt_timestamp == 0 ||
            event.xrt_timestamp == last_seen_timestamp_ ||
            event.xrt_timestamp == baseline_timestamp_) {
            return;
        }

        last_seen_timestamp_ = event.xrt_timestamp;
        events_.push_back(event);

        if (print_immediate_) {
            std::cerr << "[AIE ASYNC ERROR] batch=" << event.batch
                      << " code=0x" << std::hex << event.error_code << std::dec
                      << " timestamp=" << event.xrt_timestamp << "\n"
                      << event.description << "\n";
        }
    }

    xrt::device& device_;
    uint32_t poll_interval_us_ = 1000;
    bool busy_poll_ = false;
    bool print_immediate_ = true;
    bool enabled_ = true;
    std::atomic<bool> stop_{false};
    bool running_ = false;
    std::atomic<int> current_batch_{-1};
    uint64_t baseline_timestamp_ = 0;
    uint64_t last_seen_timestamp_ = 0;
    std::thread poll_thread_;
    std::exception_ptr thread_exception_;
    std::vector<AieRuntimeErrorEvent> events_;
#endif
};

AieRuntimeErrorMonitor::AieRuntimeErrorMonitor(xrt::device& device,
                                               const AieErrorMonitorConfig& config)
    : impl_(std::make_unique<Impl>(device, config))
{
}

AieRuntimeErrorMonitor::~AieRuntimeErrorMonitor() = default;

void AieRuntimeErrorMonitor::refresh_baseline()
{
    impl_->refresh_baseline();
}

void AieRuntimeErrorMonitor::start(int batch)
{
    impl_->start(batch);
}

void AieRuntimeErrorMonitor::set_batch(int batch)
{
    impl_->set_batch(batch);
}

void AieRuntimeErrorMonitor::stop()
{
    impl_->stop();
}

bool AieRuntimeErrorMonitor::has_errors() const
{
    return impl_->has_errors();
}

size_t AieRuntimeErrorMonitor::error_count() const
{
    return impl_->error_count();
}

void AieRuntimeErrorMonitor::write_csv(const std::string& csv_path) const
{
    impl_->write_csv(csv_path);
}

void AieRuntimeErrorMonitor::write_final_snapshot_csv(const std::string& csv_path) const
{
    impl_->write_final_snapshot_csv(csv_path);
}

void AieRuntimeErrorMonitor::print_summary() const
{
    impl_->print_summary();
}
