#pragma once

#include <stdint.h>
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include <aie_api/utils.hpp>
#include <adf/io_buffer/io_buffer.h>

#include "kernel_ubench_pkt4_common.h"

using namespace adf;

#define UB_V5_LONG_MUL_ADD32(acc, addend) add(acc, addend)

template <typename TT_DATA, int TP_VLEN, int TP_SHIFT = 15>
UBENCH_NOINLINE
void ub_v5_long_i16_mul16_2i1o(
    TT_DATA * __restrict p0,
    TT_DATA * __restrict p1,
    TT_DATA * __restrict po,
    int32 compute_repeat)
{
    static_assert(sizeof(TT_DATA) == sizeof(int16), "This ubenchmark is int16-only.");
    static_assert(TP_VLEN == 32, "This ubenchmark expects TP_VLEN = 32.");
    static_assert((NSAMPLES % TP_VLEN) == 0, "NSAMPLES must be divisible by TP_VLEN.");

    constexpr int TP_NBLOCKS = NSAMPLES / TP_VLEN;

    for (int i = 0; i < TP_NBLOCKS; i++)
        chess_prepare_for_pipelining
        chess_loop_count(TP_NBLOCKS)
    {
        v32int16 ld0 = ub_load_v32(p0 + i * TP_VLEN);
        v32int16 ld1 = ub_load_v32(p1 + i * TP_VLEN);
        v32int16 r0 = ld0;
        v32int16 r1 = ld1;
        const v32int16 b0 = ld1;
        const v32int16 b1 = ld0;

        for (int k = 0; k < compute_repeat; k++)
            chess_prepare_for_pipelining
            chess_loop_range(1, 65535)
        {
            v16int16 r0_lo = srs_to_v16int16(mul_elem_16_2(r0, b0), TP_SHIFT);
            v16int16 r0_hi = srs_to_v16int16(mul_elem_16_2(r0, b1), TP_SHIFT);
            v16int16 r1_lo = srs_to_v16int16(mul_elem_16_2(r1, b0), TP_SHIFT);
            v16int16 r1_hi = srs_to_v16int16(mul_elem_16_2(r1, b1), TP_SHIFT);
            r0 = concat(r0_lo, r0_hi);
            r1 = concat(r1_lo, r1_hi);
        }

        r0 = UB_V5_LONG_MUL_ADD32(r0, r1);
        ub_store_v(po + i * TP_VLEN, r0);
    }
}

#undef UB_V5_LONG_MUL_ADD32
