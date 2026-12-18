#pragma once

#include <string>
#include <vector>

struct HostRunConfig;

void load_host_run_config_from_toml(const std::string& path, HostRunConfig& cfg);
std::vector<HostRunConfig> load_host_run_configs_from_toml(const std::string& path);
