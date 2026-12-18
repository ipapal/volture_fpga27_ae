#pragma once

#include <adf.h>

constexpr int NSAMPLES = 4096;
constexpr int NITERATIONS = 1;

// constexpr int VLEN = 16;
constexpr int VLEN = 32;

// constexpr int COMPUTE_REPEAT = 256;
constexpr int COMPUTE_REPEAT = 32;

constexpr int UBENCH_KERNEL_COL = 0;
constexpr int UBENCH_KERNEL_ROW = 0;

#ifndef UBENCH_PKT_SIZE
#define UBENCH_PKT_SIZE 4
#endif

// The full VEK280 array has eight AIE-ML compute rows.  The older pktmerge3
// transport remains a six-row compatibility build because two 3:1 mergers
// cannot directly carry all eight tile outputs.
constexpr int UBENCH_COLUMN_HEIGHT = UBENCH_PKT_SIZE == 4 ? 8 : 6;
constexpr int UBENCH_TOTAL_COLUMNS = 38;

#ifndef UBENCH_NUM_COLUMNS
#define UBENCH_NUM_COLUMNS 1
#endif

constexpr int UBENCH_KERNEL_START_COL = UBENCH_TOTAL_COLUMNS - UBENCH_NUM_COLUMNS;

using DATA_TYPE = int16;
