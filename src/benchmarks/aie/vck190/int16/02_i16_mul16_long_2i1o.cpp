#pragma once

#include <stdint.h>
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include <aie_api/utils.hpp>
#include <adf/io_buffer/io_buffer.h>

#include "kernel_ubench_pkt4_common.h"

using namespace adf;

#define UB_V5_LONG_MUL_ADD32(acc, addend) \
    add32( \
        acc,    0, 0x06040200, 0x0e0c0a08, 0x3210, \
        addend, 0, 0x06040200, 0x0e0c0a08, 0x3210 \
    )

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
        aie::vector<int16, 32> ld0 = aie::load_v<32>(p0 + i * TP_VLEN);
        aie::vector<int16, 32> ld1 = aie::load_v<32>(p1 + i * TP_VLEN);
        v16int16 r0_lo = ext_w(ld0, 0);
        v16int16 r0_hi = ext_w(ld0, 1);
        v16int16 r1_lo = ext_w(ld1, 0);
        v16int16 r1_hi = ext_w(ld1, 1);
        const v16int16 b_lo = r1_lo;
        const v16int16 b_hi = r1_hi;

        for (int k = 0; k < compute_repeat; k++)
            chess_prepare_for_pipelining
            chess_loop_range(1, 65535)
        {
            r0_lo = srs(mul(r0_lo, b_lo), TP_SHIFT);
            r0_hi = srs(mul(r0_hi, b_hi), TP_SHIFT);
            r1_lo = srs(mul(r1_lo, b_lo), TP_SHIFT);
            r1_hi = srs(mul(r1_hi, b_hi), TP_SHIFT);
        }

        aie::vector<int16, 32> out0 = undef_v32int16();
        out0 = upd_w(out0, 0, r0_lo);
        out0 = upd_w(out0, 1, r0_hi);
        aie::vector<int16, 32> out1 = undef_v32int16();
        out1 = upd_w(out1, 0, r1_lo);
        out1 = upd_w(out1, 1, r1_hi);
        out0 = UB_V5_LONG_MUL_ADD32(out0, out1);
        aie::store_v(po + i * TP_VLEN, out0);
    }
}

#undef UB_V5_LONG_MUL_ADD32
