#pragma once

#include "graph_ubench_pktmerge4.h"

static_assert(UBENCH_NUM_COLUMNS == 10,
              "graph_ubench_pktmerge4_window10 requires UBENCH_NUM_COLUMNS=10");
static_assert(UBENCH_KERNEL_START_COL >= 0,
              "UBENCH_KERNEL_START_COL must be non-negative");
static_assert((UBENCH_KERNEL_START_COL + UBENCH_NUM_COLUMNS) <= UBENCH_TOTAL_COLUMNS,
              "10-column window exceeds the AIE column range");
