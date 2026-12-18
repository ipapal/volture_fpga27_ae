#pragma once

#include <cstdint>
#include <vector>

#include "host_buffers.h"

bool verify_output(const uint64_t* out, const std::vector<float>& reference);

bool verify_all_output_iterations(const uint64_t* out,
                                  const std::vector<float>& reference,
                                  int pl_iters,
                                  const HostBufferLayout& layout,
                                  int host_batch);
