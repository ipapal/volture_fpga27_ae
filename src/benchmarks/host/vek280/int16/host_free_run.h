#pragma once

#include <string>

struct HostFreeRunLoopStats {
    long long launches = 0;
};

bool is_unsupported_autostart_error_message(const std::string& message);

template <typename StopRequested, typename LaunchOnce>
HostFreeRunLoopStats run_software_relaunch_loop(StopRequested stop_requested,
                                                LaunchOnce launch_once)
{
    HostFreeRunLoopStats stats;
    while (!stop_requested()) {
        launch_once();
        ++stats.launches;
    }
    return stats;
}
