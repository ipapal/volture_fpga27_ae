#pragma once

#include <stdint.h>
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include <aie_api/utils.hpp>
#include <adf/io_buffer/io_buffer.h>

#include "kernel_ubench_pkt4_common.h"

using namespace adf;

#define UB_V5_LONG_ADD32(acc, addend) add(acc, addend)

#define UB_V5_LONG_ADD32_STEP \
    r0 = UB_V5_LONG_ADD32(r0, ld1)

template <typename TT_DATA, int TP_VLEN>
UBENCH_NOINLINE
void ub_v5_long_i16_add32_2i1o(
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

    for (int i = 0; i < TP_NBLOCKS; i++)
        chess_prepare_for_pipelining
        chess_loop_count(TP_NBLOCKS)
    {
        ld0 = *reinterpret_cast<const v32int16 *>(p0 + i * TP_VLEN);
        ld1 = *reinterpret_cast<const v32int16 *>(p1 + i * TP_VLEN);
        r0 = ld0;

        for (int k = 0; k < compute_repeat; k += 32)
            chess_prepare_for_pipelining
            chess_loop_range(1, 2048)
        {
            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;
            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;
            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;
            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;

            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;
            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;
            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;
            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;

            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;
            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;
            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;
            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;

            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;
            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;
            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;
            UB_V5_LONG_ADD32_STEP; UB_V5_LONG_ADD32_STEP;
        }

        *reinterpret_cast<v32int16 *>(po + i * TP_VLEN) = r0;
    }
}

#undef UB_V5_LONG_ADD32_STEP
#undef UB_V5_LONG_ADD32
