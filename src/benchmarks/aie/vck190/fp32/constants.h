#pragma once

#include <adf.h>

constexpr int NSAMPLES = 1024;
// constexpr int NITERATIONS = 1;

// constexpr int VLEN = 16;
constexpr int VLEN = 32;

// constexpr int COMPUTE_REPEAT = 256;
constexpr int COMPUTE_REPEAT = 32;

constexpr int UBENCH_COMPUTE_LOOP_MIN = 1;
constexpr int UBENCH_COMPUTE_LOOP_MAX = 128;

constexpr int UBENCH_KERNEL_COL = 0;
constexpr int UBENCH_KERNEL_ROW = 0;

constexpr int UBENCH_COLUMN_HEIGHT = 8;

#ifndef UBENCH_NUM_COLUMNS
#define UBENCH_NUM_COLUMNS 50
#endif

using DATA_TYPE = float;
