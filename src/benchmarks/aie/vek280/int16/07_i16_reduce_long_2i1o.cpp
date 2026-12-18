#pragma once

#include <stdint.h>
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include <aie_api/utils.hpp>
#include <adf/io_buffer/io_buffer.h>

#include "kernel_ubench_pkt4_common.h"

using namespace adf;

// AIE-ML native shuffle/add reduction pressure.
#define UB_V6_LONG_REDUCE_ADD32_TREE(v) \
    v = add(v, shuffle(v, v, T16_32x2_hi)); \
    v = add(v, shuffle(v, v, T16_32x2_lo)); \
    v = add(v, shuffle(v, T16_32x2_hi)); \
    v = add(v, shuffle(v, T16_32x2_lo)); \
    v = add(v, shuffle(v, v, T16_32x2_hi))

#define UB_V6_LONG_REDUCE_ADD32_STEP \
    UB_V6_LONG_REDUCE_ADD32_TREE(r0); \
    UB_V6_LONG_REDUCE_ADD32_TREE(r1)

template <typename TT_DATA, int TP_VLEN>
UBENCH_NOINLINE
void ub_v6_long_i16_reduce_2i1o(
    TT_DATA * __restrict p0,
    TT_DATA * __restrict p1,
    TT_DATA * __restrict po,
    int32 compute_repeat)
{
    static_assert(sizeof(TT_DATA) == sizeof(int16), "This ubenchmark is int16-only.");
    static_assert(TP_VLEN == 32, "This ubenchmark expects TP_VLEN = 32.");
    static_assert((NSAMPLES % TP_VLEN) == 0, "NSAMPLES must be divisible by TP_VLEN.");

    constexpr int TP_NBLOCKS = NSAMPLES / TP_VLEN;

    v32int16 ld0 = undef_v32int16();
    v32int16 ld1 = undef_v32int16();
    v32int16 r0 = undef_v32int16();
    v32int16 r1 = undef_v32int16();

    for (int i = 0; i < TP_NBLOCKS; i++)
        chess_prepare_for_pipelining
        chess_loop_count(TP_NBLOCKS)
    {
        ld0 = ub_load_v32(p0 + i * TP_VLEN);
        ld1 = ub_load_v32(p1 + i * TP_VLEN);
        r0 = ld0;
        r1 = ld1;

        for (int k = 0; k < compute_repeat; k += 4)
            chess_prepare_for_pipelining
            chess_loop_range(1, 16384)
        {
            UB_V6_LONG_REDUCE_ADD32_STEP;
            UB_V6_LONG_REDUCE_ADD32_STEP;
            UB_V6_LONG_REDUCE_ADD32_STEP;
            UB_V6_LONG_REDUCE_ADD32_STEP;
        }

        ub_store_v(po + i * TP_VLEN, r0);
        chess_keep_dead(r1);
    }
}

#undef UB_V6_LONG_REDUCE_ADD32_STEP
#undef UB_V6_LONG_REDUCE_ADD32_TREE
