#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "host_buffers.h"
#include "host_config.h"

void prepare_capture_output_dir(const std::string& directory);

void write_capture_metadata(const std::string& directory,
                            const HostRunConfig& cfg,
                            const HostBufferLayout& layout);

void write_capture_reference_data(const std::string& directory,
                                  const HostRunConfig& cfg,
                                  const HostBufferLayout& layout,
                                  const uint64_t* in0,
                                  const uint64_t* in1,
                                  const std::vector<int16_t>& reference);

void write_capture_iteration_output(const std::string& directory,
                                    const HostRunConfig& cfg,
                                    const HostBufferLayout& layout,
                                    const uint64_t* out,
                                    int host_batch,
                                    int pl_iter);

void write_capture_experiment_output(const std::string& directory,
                                     const HostRunConfig& cfg,
                                     const HostBufferLayout& layout,
                                     const uint64_t* out);

void write_capture_experiment_batch_output(const std::string& directory,
                                           const HostRunConfig& cfg,
                                           const HostBufferLayout& layout,
                                           const uint64_t* out,
                                           int host_batch);
