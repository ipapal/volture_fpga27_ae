#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <vector>

#include "aie_errors.h"
#include "aie_perf.h"
#include "host_buffers.h"
#include "host_capture.h"
#include "host_config.h"
#include "host_free_run.h"
#include "host_utils.h"
#include "host_verification.h"

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_graph.h"
#include "xrt/xrt_kernel.h"

namespace {

volatile std::sig_atomic_t g_stop_requested = 0;

void request_stop(int)
{
        g_stop_requested = 1;
}

void install_signal_handlers()
{
        struct sigaction action;
        std::memset(&action, 0, sizeof(action));
        action.sa_handler = request_stop;
        sigemptyset(&action.sa_mask);
        action.sa_flags = 0;
        if (sigaction(SIGTERM, &action, nullptr) != 0) {
            throw std::runtime_error("Failed to install SIGTERM handler: " +
                                     std::string(std::strerror(errno)));
        }
        if (sigaction(SIGINT, &action, nullptr) != 0) {
            throw std::runtime_error("Failed to install SIGINT handler: " +
                                     std::string(std::strerror(errno)));
        }
}

bool stop_requested()
{
        return g_stop_requested != 0;
}

bool is_absolute_path(const std::string& path)
{
        return !path.empty() && path.front() == '/';
}

std::string join_path(const std::string& directory, const std::string& file)
{
        if (directory.empty() || directory.back() == '/') {
            return directory + file;
        }
        return directory + "/" + file;
}

void ensure_directory(const std::string& directory)
{
        if (directory.empty()) {
            return;
        }

        std::string current;
        size_t pos = 0;
        if (directory.front() == '/') {
            current = "/";
            pos = 1;
        }

        while (pos <= directory.size()) {
            const size_t slash = directory.find('/', pos);
            const std::string part = directory.substr(pos, slash - pos);
            if (!part.empty()) {
                if (!current.empty() && current.back() != '/') {
                    current += "/";
                }
                current += part;
                if (::mkdir(current.c_str(), 0755) != 0 && errno != EEXIST) {
                    throw std::runtime_error("Failed to create directory '" + current +
                                             "': " + std::strerror(errno));
                }
            }
            if (slash == std::string::npos) {
                break;
            }
            pos = slash + 1;
        }
}

void ensure_parent_directory(const std::string& path)
{
        const size_t slash = path.find_last_of('/');
        if (slash == std::string::npos) {
            return;
        }
        ensure_directory(path.substr(0, slash));
}

std::string resolve_capture_csv_path(const HostRunConfig& cfg,
                                     const std::string& csv_path)
{
        if (cfg.output.mode != "capture" || csv_path.empty() ||
            is_absolute_path(csv_path)) {
            return csv_path;
        }
        return join_path(cfg.output.directory, csv_path);
}

bool run_host_config(const HostRunConfig& cfg)
{
        print_configuration(cfg);

        const HostBufferLayout layout = make_host_buffer_layout(cfg.pl_iters);
        print_buffer_layout(layout);

        std::cout << "Opening device and loading xclbin...\n";
        auto device = xrt::device(0);
        auto uuid = device.load_xclbin(cfg.xclbin);

        auto graph = xrt::graph(device, uuid, GRAPH_NAME);
        auto datamover = xrt::kernel(
            device,
            uuid,
            DATAMOVER_KERNEL_NAME,
            cfg.free_run
                ? xrt::kernel::cu_access_mode::exclusive
                : xrt::kernel::cu_access_mode::shared
        );

        const AieErrorMonitorConfig aie_error_config{
            cfg.aie_errors.enabled,
            cfg.aie_errors.interval_us,
            cfg.aie_errors.busy_poll,
            cfg.aie_errors.print_immediate
        };
        AieRuntimeErrorMonitor aie_error_monitor(device, aie_error_config);

        const bool capture_outputs = (cfg.output.mode == "capture");
        const bool discard_outputs = (cfg.output.mode == "none");
        const int output_buffer_count = cfg.output.ring_slots > 0
            ? (discard_outputs ? 1 : std::min(cfg.output.ring_slots, cfg.host_batches))
            : (discard_outputs ? 1 : std::max(cfg.host_batches, 1));
        const bool accumulated_async_capture =
            capture_outputs && cfg.output.async_capture &&
            output_buffer_count >= cfg.host_batches;
        const bool bounded_async_capture =
            capture_outputs && cfg.output.async_capture &&
            output_buffer_count < cfg.host_batches;
        const std::string aie_perf_csv =
            resolve_capture_csv_path(cfg, cfg.aie_perf.csv);
        const std::string aie_error_csv =
            resolve_capture_csv_path(cfg, cfg.aie_errors.csv);
        const std::string aie_error_final_csv =
            resolve_capture_csv_path(cfg, cfg.aie_errors.final_csv);

        if (capture_outputs) {
            std::cout << "Capture buffering: host_batches=" << cfg.host_batches
                      << ", configured ring_slots=" << cfg.output.ring_slots
                      << ", allocated capture slots=" << output_buffer_count << "\n";
            const size_t total_output_bo_bytes =
                2ull * static_cast<size_t>(output_buffer_count) * layout.output_bytes;
            std::cout << "Capture BO reservation: "
                      << layout.output_bytes << " bytes per BO, "
                      << total_output_bo_bytes << " bytes total across two output ports"
                      << (accumulated_async_capture
                              ? " (two accumulated parent BOs)\n"
                              : " (independent ring-slot BOs)\n");
        }

        auto in0_bo = xrt::bo(device, layout.input_bytes, datamover.group_id(DATAMOVER_ARG_IN0));
        auto in1_bo = xrt::bo(device, layout.input_bytes, datamover.group_id(DATAMOVER_ARG_IN1));
        std::unique_ptr<xrt::bo> accumulated_out_bo;
        std::unique_ptr<xrt::bo> accumulated_out1_bo;
        std::vector<std::unique_ptr<xrt::bo>> out_bos;
        std::vector<std::unique_ptr<xrt::bo>> out1_bos;
        std::vector<uint64_t*> out_maps;
        std::vector<uint64_t*> out1_maps;
        out_bos.reserve(static_cast<size_t>(output_buffer_count));
        out1_bos.reserve(static_cast<size_t>(output_buffer_count));
        out_maps.reserve(static_cast<size_t>(output_buffer_count));
        out1_maps.reserve(static_cast<size_t>(output_buffer_count));

        auto allocate_output_bo = [&](size_t bytes,
                                      int argument_index,
                                      const char* description) {
            try {
                return std::make_unique<xrt::bo>(
                    device,
                    bytes,
                    datamover.group_id(argument_index)
                );
            } catch (const std::bad_alloc&) {
                throw std::runtime_error(
                    std::string("XRT could not allocate ") + description +
                    " (" + std::to_string(bytes) + " bytes). Reduce run.pl_iters "
                    "and increase run.host_batches by the same factor to preserve "
                    "the total graph iteration count."
                );
            }
        };

        if (accumulated_async_capture) {
            const size_t accumulated_output_bytes =
                static_cast<size_t>(output_buffer_count) * layout.output_bytes;
            accumulated_out_bo = allocate_output_bo(
                accumulated_output_bytes,
                DATAMOVER_ARG_OUT,
                "accumulated output-port-0 BO"
            );
            accumulated_out1_bo = allocate_output_bo(
                accumulated_output_bytes,
                DATAMOVER_ARG_OUT1,
                "accumulated output-port-1 BO"
            );
            auto accumulated_out_map = accumulated_out_bo->map<uint64_t*>();
            auto accumulated_out1_map = accumulated_out1_bo->map<uint64_t*>();

            for (int slot = 0; slot < output_buffer_count; ++slot) {
                const size_t offset = static_cast<size_t>(slot) * layout.output_bytes;
                out_bos.push_back(std::make_unique<xrt::bo>(
                    *accumulated_out_bo,
                    layout.output_bytes,
                    offset
                ));
                out_maps.push_back(
                    accumulated_out_map + offset / sizeof(uint64_t)
                );
                out1_bos.push_back(std::make_unique<xrt::bo>(
                    *accumulated_out1_bo,
                    layout.output_bytes,
                    offset
                ));
                out1_maps.push_back(
                    accumulated_out1_map + offset / sizeof(uint64_t)
                );
            }
        } else {
            for (int slot = 0; slot < output_buffer_count; ++slot) {
                out_bos.push_back(allocate_output_bo(
                    layout.output_bytes,
                    DATAMOVER_ARG_OUT,
                    "output-port-0 ring-slot BO"
                ));
                out1_bos.push_back(allocate_output_bo(
                    layout.output_bytes,
                    DATAMOVER_ARG_OUT1,
                    "output-port-1 ring-slot BO"
                ));
                out_maps.push_back(out_bos.back()->map<uint64_t*>());
                out1_maps.push_back(out1_bos.back()->map<uint64_t*>());
            }
        }

        auto in0_map = in0_bo.map<uint64_t*>();
        auto in1_map = in1_bo.map<uint64_t*>();

        std::vector<int16_t> reference;
        initialize_host_buffers(in0_map,
                                in1_map,
                                out_maps[0],
                                layout,
                                cfg.input,
                                cfg.seed,
                                cfg.kernel_id,
                                cfg.compute_repeat,
                                reference);
        clear_output_buffer(out1_maps[0], layout);

        for (int i = 1; i < output_buffer_count; ++i) {
            clear_output_buffer(out_maps[static_cast<size_t>(i)], layout);
            clear_output_buffer(out1_maps[static_cast<size_t>(i)], layout);
        }

        if (capture_outputs) {
            prepare_capture_output_dir(cfg.output.directory);
            write_capture_metadata(cfg.output.directory, cfg, layout);
            write_capture_reference_data(cfg.output.directory,
                                         cfg,
                                         layout,
                                         in0_map,
                                         in1_map,
                                         reference);
        }

        // Host-to-device input transfer time. This measures the BO sync calls
        // that make the initialized input buffers visible to the PL DMA.
        std::chrono::duration<double, std::milli> send_data_elapsed{0.0};
        const auto send_data_start = std::chrono::high_resolution_clock::now();
        in0_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        in1_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        if (accumulated_async_capture) {
            accumulated_out_bo->sync(XCL_BO_SYNC_BO_TO_DEVICE);
            accumulated_out1_bo->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        } else {
            for (int slot = 0; slot < output_buffer_count; ++slot) {
                out_bos[static_cast<size_t>(slot)]->sync(XCL_BO_SYNC_BO_TO_DEVICE);
                out1_bos[static_cast<size_t>(slot)]->sync(XCL_BO_SYNC_BO_TO_DEVICE);
            }
        }
        const auto send_data_end = std::chrono::high_resolution_clock::now();
        send_data_elapsed +=
            std::chrono::duration<double, std::milli>(send_data_end - send_data_start);

        std::cout << "Running graph and datamover...\n";
        graph.reset();

#ifdef ENABLE_AIE_UTIL
        std::vector<AieTileCoord> aie_tiles;
        aie_tiles.reserve(cfg.aie_perf.tiles.size());
        for (const auto& tile : cfg.aie_perf.tiles) {
            aie_tiles.push_back({tile.col, tile.row});
        }
        if (cfg.aie_perf.enabled && aie_tiles.empty()) {
            aie_tiles = get_default_aie_tiles();
        }
        const uint32_t aie_poll_interval_us = cfg.aie_perf.interval_us;
        std::unique_ptr<AieCoreUtilProfiler> aie_profiler;
        std::vector<AieTileSample> aie_before;
        std::vector<AieTileSample> aie_after;
        std::vector<std::vector<AieTileSample>> aie_before_batches;
        std::vector<std::vector<AieTileSample>> aie_after_batches;
        std::vector<AieSnapshot> aie_snapshots;

        if (cfg.aie_perf.enabled && !aie_tiles.empty()) {
            xclDeviceHandle xcl_handle = static_cast<xclDeviceHandle>(device);
            aie_profiler = std::make_unique<AieCoreUtilProfiler>(
                xcl_handle,
                aie_tiles,
                cfg.aie_perf.output_mode,
                cfg.aie_perf.freq_mhz
            );
            aie_profiler->start();
        } else if (cfg.aie_perf.enabled) {
            std::cout << "AIE heat_map profiling compiled in, but no tiles were selected.\n";
        }
#endif

        // Program RTPs before graph.run(). Updating after graph.run(-1) can let
        // early packets use the compile-time/default compute_repeat, which makes
        // multi-iteration verification look like a DMA/layout bug.
        update_ubench_rt_param_rtp(graph, cfg.compute_repeat);
        graph.run(-1);

        std::vector<std::unique_ptr<xrt::run>> runs;
        runs.reserve(static_cast<size_t>(output_buffer_count));
        for (int i = 0; i < output_buffer_count; ++i) {
            runs.push_back(std::make_unique<xrt::run>(datamover));
            set_datamover_args(*runs.back(),
                               in0_bo,
                               in1_bo,
                               *out_bos[static_cast<size_t>(i)],
                               *out1_bos[static_cast<size_t>(i)],
                               cfg.pl_iters);
        }

        std::cout << "run" << std::endl;

        std::chrono::duration<double, std::milli> datamover_elapsed{0.0};
        std::chrono::duration<double, std::milli> receive_data_elapsed{0.0};
        const auto wall_start = std::chrono::high_resolution_clock::now();
        bool verified = true;

        auto process_output_window = [&](int begin_batch, int end_batch) {
            const auto receive_data_start = std::chrono::high_resolution_clock::now();
            for (int batch = begin_batch; batch < end_batch; ++batch) {
                const size_t slot =
                    static_cast<size_t>(batch % output_buffer_count);
                out_bos[slot]->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                out1_bos[slot]->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                merge_second_output_port(out_maps[slot],
                                         out1_maps[slot],
                                         layout,
                                         cfg.pl_iters);
            }
            const auto receive_data_end = std::chrono::high_resolution_clock::now();
            receive_data_elapsed +=
                std::chrono::duration<double, std::milli>(
                    receive_data_end - receive_data_start);

            for (int batch = begin_batch; batch < end_batch; ++batch) {
                const size_t slot =
                    static_cast<size_t>(batch % output_buffer_count);
                if (capture_outputs) {
                    for (int inner = 0; inner < cfg.pl_iters; ++inner) {
                        write_capture_iteration_output(cfg.output.directory,
                                                       cfg,
                                                       layout,
                                                       out_maps[slot],
                                                       batch,
                                                       inner);
                    }
                    std::cout << "Captured host batch " << batch
                              << " output data to " << cfg.output.directory << "\n";
                } else {
                    const bool batch_ok = verify_all_output_iterations(out_maps[slot],
                                                                       reference,
                                                                       cfg.pl_iters,
                                                                       layout,
                                                                       batch);
                    verified = verified && batch_ok;
                }
            }
        };

        auto launch_datamover = [&](size_t slot, int batch) {
            const auto dma_start = std::chrono::high_resolution_clock::now();
            aie_error_monitor.set_batch(batch);
            std::cout << "Starting DMA batch " << batch
                      << " on output slot " << slot << std::endl;
            runs[slot]->start();
            std::cout << "DMA batch " << batch
                      << " submitted; waiting for CU completion" << std::endl;
            runs[slot]->wait();
            std::cout << "DMA batch " << batch << " completed" << std::endl;
            const auto dma_end = std::chrono::high_resolution_clock::now();
            datamover_elapsed +=
                std::chrono::duration<double, std::milli>(dma_end - dma_start);
        };

#ifdef ENABLE_AIE_UTIL
        std::atomic<bool> stop_aie_poll{false};
        std::exception_ptr aie_poll_exception;
        std::thread aie_poll_thread;

        if (aie_profiler) {
            aie_profiler->reset();
        }

        if (aie_profiler && aie_poll_interval_us > 0) {
            aie_snapshots.clear();
            aie_snapshots.push_back(aie_profiler->snapshot());
            aie_poll_thread = std::thread([&]() {
                try {
                    while (!stop_aie_poll.load(std::memory_order_relaxed)) {
                        std::this_thread::sleep_for(std::chrono::microseconds(aie_poll_interval_us));
                        if (stop_aie_poll.load(std::memory_order_relaxed)) {
                            break;
                        }
                        aie_snapshots.push_back(aie_profiler->snapshot());
                    }
                } catch (...) {
                    aie_poll_exception = std::current_exception();
                }
            });
        } else if (aie_profiler) {
            aie_before = aie_profiler->poll();
        }
#endif

        std::cout << "DMA loop start" << std::endl;
        aie_error_monitor.start(-1);
        try {
            if (cfg.free_run) {
                const auto dma_start = std::chrono::high_resolution_clock::now();
                bool using_hardware_autostart = false;
                try {
                    runs[0]->start(xrt::autostart{0});
                    using_hardware_autostart = true;
                } catch (const std::exception& e) {
                    if (!is_unsupported_autostart_error_message(e.what())) {
                        throw;
                    }
                    std::cout << "Free-running datamover using software relaunch "
                              << "(hardware autostart unsupported); waiting for SIGTERM/SIGINT...\n";
                }

                if (using_hardware_autostart) {
                    std::cout << "Free-running datamover using XRT hardware autostart; "
                              << "waiting for SIGTERM/SIGINT...\n";
                    while (!stop_requested()) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    }
                    runs[0]->stop();
                } else {
                    long long next_batch = 0;
                    const auto stats = run_software_relaunch_loop(
                        stop_requested,
                        [&]() {
                            launch_datamover(0, static_cast<int>(next_batch));
                            ++next_batch;
                        }
                    );
                    std::cout << "Software relaunch loop completed "
                              << stats.launches << " launch(es).\n";
                }

                const auto dma_end = std::chrono::high_resolution_clock::now();
                if (using_hardware_autostart) {
                    datamover_elapsed +=
                        std::chrono::duration<double, std::milli>(dma_end - dma_start);
                }
                std::cout << "Free-running datamover stopped.\n";
            } else if (bounded_async_capture) {
                std::mutex capture_mutex;
                std::condition_variable slot_available;
                std::condition_variable work_available;
                std::vector<bool> slot_busy(static_cast<size_t>(output_buffer_count), false);
                std::deque<int> ready_batches;
                std::exception_ptr writer_exception;

                std::thread writer_thread([&]() {
                    try {
                        for (int next_batch = 0; next_batch < cfg.host_batches; ++next_batch) {
                            std::unique_lock<std::mutex> lock(capture_mutex);
                            work_available.wait(lock, [&]() {
                                return writer_exception ||
                                       (!ready_batches.empty() && ready_batches.front() == next_batch);
                            });
                            if (writer_exception) {
                                break;
                            }
                            const int batch = ready_batches.front();
                            ready_batches.pop_front();
                            const size_t slot =
                                static_cast<size_t>(batch % output_buffer_count);
                            lock.unlock();

                            write_capture_experiment_batch_output(
                                cfg.output.directory,
                                cfg,
                                layout,
                                out_maps[slot],
                                batch
                            );

                            lock.lock();
                            slot_busy[slot] = false;
                            lock.unlock();
                            slot_available.notify_all();
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lock(capture_mutex);
                        writer_exception = std::current_exception();
                        std::fill(slot_busy.begin(), slot_busy.end(), false);
                        slot_available.notify_all();
                        work_available.notify_all();
                    }
                });

                try {
                    for (int batch = 0; batch < cfg.host_batches; ++batch) {
                        const size_t slot =
                            static_cast<size_t>(batch % output_buffer_count);
                        {
                            std::unique_lock<std::mutex> lock(capture_mutex);
                            slot_available.wait(lock, [&]() {
                                return writer_exception || !slot_busy[slot];
                            });
                            if (writer_exception) {
                                std::rethrow_exception(writer_exception);
                            }
                            slot_busy[slot] = true;
                        }

                        launch_datamover(slot, batch);

                        const auto receive_data_start = std::chrono::high_resolution_clock::now();
                        out_bos[slot]->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                        out1_bos[slot]->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
                        merge_second_output_port(out_maps[slot],
                                                 out1_maps[slot],
                                                 layout,
                                                 cfg.pl_iters);
                        const auto receive_data_end = std::chrono::high_resolution_clock::now();
                        receive_data_elapsed +=
                            std::chrono::duration<double, std::milli>(
                                receive_data_end - receive_data_start);

                        {
                            std::lock_guard<std::mutex> lock(capture_mutex);
                            ready_batches.push_back(batch);
                        }
                        work_available.notify_one();
                    }

                    if (writer_thread.joinable()) {
                        writer_thread.join();
                    }
                    if (writer_exception) {
                        std::rethrow_exception(writer_exception);
                    }
                } catch (...) {
                    {
                        std::lock_guard<std::mutex> lock(capture_mutex);
                        writer_exception = std::current_exception();
                        std::fill(slot_busy.begin(), slot_busy.end(), false);
                    }
                    slot_available.notify_all();
                    work_available.notify_all();
                    if (writer_thread.joinable()) {
                        writer_thread.join();
                    }
                    throw;
                }

                std::cout << "Captured experiment output data to "
                          << cfg.output.directory << "/output_all_batches.bin"
                          << (cfg.output.compression == "zstd" ? ".zst" : "") << "\n";
            } else {
                for (int begin_batch = 0;
                     begin_batch < cfg.host_batches;
                     begin_batch += output_buffer_count) {
                    const int end_batch =
                        std::min(begin_batch + output_buffer_count, cfg.host_batches);

                    for (int batch = begin_batch; batch < end_batch; ++batch) {
                        const size_t slot =
                            static_cast<size_t>(batch % output_buffer_count);
                        launch_datamover(slot, batch);
                    }

                    if (!accumulated_async_capture && !discard_outputs) {
                        process_output_window(begin_batch, end_batch);
                    }
                }
            }
        } catch (...) {
            aie_error_monitor.stop();
            throw;
        }
        aie_error_monitor.stop();
        std::cout << "DMA loop end" << std::endl;

#ifdef ENABLE_AIE_UTIL
        if (aie_profiler && aie_poll_interval_us > 0) {
            stop_aie_poll.store(true, std::memory_order_relaxed);
            if (aie_poll_thread.joinable()) {
                aie_poll_thread.join();
            }
            if (aie_poll_exception) {
                std::rethrow_exception(aie_poll_exception);
            }
            aie_snapshots.push_back(aie_profiler->snapshot());
            if (!aie_snapshots.empty()) {
                aie_before_batches.push_back(aie_snapshots.front().tiles);
                aie_after_batches.push_back(aie_snapshots.back().tiles);
            }
        } else if (aie_profiler) {
            aie_after = aie_profiler->poll();
            aie_before_batches.push_back(aie_before);
            aie_after_batches.push_back(aie_after);
        }
#endif

        if (cfg.free_run || stop_requested()) {
            try {
                graph.end(1);
            } catch (const std::exception& e) {
                std::cerr << "Graph end after stop request failed: "
                          << e.what() << "\n";
            }
        }

        if (accumulated_async_capture) {
            const auto receive_data_start = std::chrono::high_resolution_clock::now();
            accumulated_out_bo->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            accumulated_out1_bo->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            for (int batch = 0; batch < cfg.host_batches; ++batch) {
                const size_t slot =
                    static_cast<size_t>(batch % output_buffer_count);
                merge_second_output_port(out_maps[slot],
                                         out1_maps[slot],
                                         layout,
                                         cfg.pl_iters);
            }
            const auto receive_data_end = std::chrono::high_resolution_clock::now();
            receive_data_elapsed +=
                std::chrono::duration<double, std::milli>(
                    receive_data_end - receive_data_start);

            write_capture_experiment_output(
                cfg.output.directory,
                cfg,
                layout,
                out_maps[0]
            );
            std::cout << "Captured experiment output data to "
                      << cfg.output.directory << "/output_all_batches.bin"
                      << (cfg.output.compression == "zstd" ? ".zst" : "") << "\n";
        }

        const auto wall_end = std::chrono::high_resolution_clock::now();

#ifdef ENABLE_AIE_UTIL
        if (aie_profiler) {
            if (!aie_before_batches.empty()) {
                ensure_parent_directory(aie_perf_csv);
                aie_profiler->report_batch_average(aie_before_batches, aie_after_batches, aie_perf_csv);
            } else {
                ensure_parent_directory(aie_perf_csv);
                aie_profiler->report_summary(aie_before, aie_after, aie_perf_csv);
            }
            aie_profiler->stop();
        }
#endif

        if (cfg.aie_errors.enabled) {
            aie_error_monitor.print_summary();
            ensure_parent_directory(aie_error_csv);
            aie_error_monitor.write_csv(aie_error_csv);
            std::cout << "AIE error CSV: " << aie_error_csv << "\n";
            if (cfg.aie_errors.dump_final) {
                ensure_parent_directory(aie_error_final_csv);
                aie_error_monitor.write_final_snapshot_csv(aie_error_final_csv);
                std::cout << "AIE final async-error snapshot CSV: "
                          << aie_error_final_csv << "\n";
            }
        }

        if (cfg.aie_errors.fail_on_error && aie_error_monitor.has_errors()) {
            verified = false;
        }

        std::cout << "done" << std::endl;

        const std::chrono::duration<double, std::milli> wall_elapsed = wall_end - wall_start;
        print_divider();
        std::cout << "Datamover elapsed time: " << datamover_elapsed.count() << " ms\n";
        std::cout << "Send data elapsed time: " << send_data_elapsed.count() << " ms\n";
        std::cout << "Receive data elapsed time: " << receive_data_elapsed.count() << " ms\n";
        std::cout << "Total host loop elapsed time: " << wall_elapsed.count() << " ms\n";

        if (capture_outputs && verified) {
            std::cout << "CAPTURE COMPLETE\n";
        } else if (discard_outputs) {
            std::cout << "RUN COMPLETE (output discarded)\n";
        } else {
            std::cout << "TEST " << (verified ? "PASSED" : "FAILED") << "\n";
        }
        return verified;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        install_signal_handlers();

        std::vector<HostRunConfig> configs;
        if (!parse_host_run_configs(argc, argv, configs)) {
            print_usage(argv[0]);
            return EXIT_FAILURE;
        }

        bool all_verified = true;
        for (size_t i = 0; i < configs.size(); ++i) {
            print_divider();
            std::cout << "Starting experiment " << (i + 1) << " of "
                      << configs.size();
            if (!configs[i].name.empty()) {
                std::cout << ": " << configs[i].name;
            }
            std::cout << "\n";

            const bool verified = run_host_config(configs[i]);
            all_verified = all_verified && verified;
            if (!verified) {
                std::cerr << "Experiment failed";
                if (!configs[i].name.empty()) {
                    std::cerr << ": " << configs[i].name;
                }
                std::cerr << "\n";
            }
            if (stop_requested()) {
                break;
            }
        }

        if (configs.size() > 1) {
            print_divider();
            std::cout << "BATCH " << (all_verified ? "PASSED" : "FAILED") << "\n";
        }

        return all_verified ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& e) {
        std::cerr << "Exception: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
