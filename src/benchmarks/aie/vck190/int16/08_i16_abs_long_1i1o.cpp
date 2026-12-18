#pragma once

#include <stdint.h>
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include <aie_api/utils.hpp>
#include <adf/io_buffer/io_buffer.h>

#include "kernel_ubench_pkt4_common.h"

using namespace adf;

#define UB_V6_LONG_ABS32_STEP \
    r0 = abs32(r0, 0, 0x06040200, 0x0e0c0a08, 0x3210); \
    r1 = abs32(r1, 0, 0x06040200, 0x0e0c0a08, 0x3210)

template <typename TT_DATA, int TP_VLEN>
UBENCH_NOINLINE
void ub_v6_long_i16_abs32_1i1o(
    TT_DATA * __restrict p0,
    TT_DATA * __restrict p1,
    TT_DATA * __restrict po,
    int32 compute_repeat)
{
    static_assert(sizeof(TT_DATA) == sizeof(int16), "This ubenchmark is int16-only.");
    static_assert(TP_VLEN == 32, "This ubenchmark expects TP_VLEN = 32.");
    static_assert((NSAMPLES % TP_VLEN) == 0, "NSAMPLES must be divisible by TP_VLEN.");

    constexpr int TP_NBLOCKS = NSAMPLES / TP_VLEN;
    (void)p1;

    aie::vector<int16, 32> chess_storage(xa) ld0 = undef_v32int16();
    aie::vector<int16, 32> chess_storage(xc) r0 = undef_v32int16();
    aie::vector<int16, 32> chess_storage(xd) r1 = undef_v32int16();

    for (int i = 0; i < TP_NBLOCKS; i++)
        chess_prepare_for_pipelining
        chess_loop_count(TP_NBLOCKS)
    {
        ld0 = aie::load_v<32>(p0 + i * TP_VLEN);
        r0 = ld0;
        r1 = ld0;

        for (int k = 0; k < compute_repeat; k += 32)
            chess_prepare_for_pipelining
            chess_loop_range(1, 2048)
        {
            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;
            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;
            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;
            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;

            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;
            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;
            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;
            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;

            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;
            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;
            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;
            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;

            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;
            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;
            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;
            UB_V6_LONG_ABS32_STEP; UB_V6_LONG_ABS32_STEP;
        }

        aie::store_v(po + i * TP_VLEN, r0);
        chess_keep_dead(r1);
    }
}

#undef UB_V6_LONG_ABS32_STEP
