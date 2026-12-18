#pragma once

#include <adf.h>

constexpr int NSAMPLES = 2048;
constexpr int NITERATIONS = 1;

// constexpr int VLEN = 16;
constexpr int VLEN = 32;

// constexpr int COMPUTE_REPEAT = 256;
constexpr int COMPUTE_REPEAT = 32;

constexpr int UBENCH_KERNEL_COL = 0;
constexpr int UBENCH_KERNEL_ROW = 0;

constexpr int UBENCH_COLUMN_HEIGHT = 8;
constexpr int UBENCH_TOTAL_COLUMNS = 50;

#ifndef UBENCH_NUM_COLUMNS
#define UBENCH_NUM_COLUMNS 50
#endif

#ifndef UBENCH_KERNEL_START_COL
#define UBENCH_KERNEL_START_COL (UBENCH_TOTAL_COLUMNS - UBENCH_NUM_COLUMNS)
#endif

using DATA_TYPE = int16;
