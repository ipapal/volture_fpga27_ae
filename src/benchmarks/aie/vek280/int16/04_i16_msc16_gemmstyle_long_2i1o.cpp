#pragma once

#include <stdint.h>
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include <aie_api/utils.hpp>
#include <adf/io_buffer/io_buffer.h>

#include "kernel_ubench_pkt4_common.h"

using namespace adf;

template <typename TT_DATA, int TP_VLEN, int TP_SHIFT = 15>
UBENCH_NOINLINE
void ub_v5_long_i16_msc16_gemmstyle_2i1o(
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
        v16int16 lhs0 = ub_load_v16(p0 + i * TP_VLEN);
        v16int16 lhs1 = ub_load_v16(p0 + i * TP_VLEN + 16);
        v32int16 rhs0 = ub_load_v32(p1 + i * TP_VLEN);
        v32int16 rhs1 = ub_load_v32(p0 + i * TP_VLEN);
        v16acc64 acc0 = ups_to_v16acc64(lhs0, 15);
        v16acc64 acc1 = ups_to_v16acc64(lhs1, 15);

        for (int k = 0; k < compute_repeat; k++)
            chess_prepare_for_pipelining
            chess_loop_range(1, 65535)
        {
            acc0 = msc16(acc0, rhs0, 0, 0x73727170, 0x77767574, 0x3120, lhs0, 0, 0x0, 0x0, 1);
            acc1 = msc16(acc1, rhs0, 0, 0x73727170, 0x77767574, 0x3120, lhs0, 8, 0x0, 0x0, 1);
            acc0 = msc16(acc0, rhs1, 0, 0x73727170, 0x77767574, 0x3120, lhs0, 2, 0x0, 0x0, 1);
            acc1 = msc16(acc1, rhs1, 0, 0x73727170, 0x77767574, 0x3120, lhs0, 10, 0x0, 0x0, 1);
            acc0 = msc16(acc0, rhs0, 0, 0x73727170, 0x77767574, 0x3120, lhs0, 4, 0x0, 0x0, 1);
            acc1 = msc16(acc1, rhs0, 0, 0x73727170, 0x77767574, 0x3120, lhs0, 12, 0x0, 0x0, 1);
            acc0 = msc16(acc0, rhs1, 0, 0x73727170, 0x77767574, 0x3120, lhs0, 6, 0x0, 0x0, 1);
            acc1 = msc16(acc1, rhs1, 0, 0x73727170, 0x77767574, 0x3120, lhs0, 14, 0x0, 0x0, 1);
            acc0 = msc16(acc0, rhs0, 0, 0x73727170, 0x77767574, 0x3120, lhs1, 0, 0x0, 0x0, 1);
            acc1 = msc16(acc1, rhs0, 0, 0x73727170, 0x77767574, 0x3120, lhs1, 8, 0x0, 0x0, 1);
            acc0 = msc16(acc0, rhs1, 0, 0x73727170, 0x77767574, 0x3120, lhs1, 2, 0x0, 0x0, 1);
            acc1 = msc16(acc1, rhs1, 0, 0x73727170, 0x77767574, 0x3120, lhs1, 10, 0x0, 0x0, 1);
            acc0 = msc16(acc0, rhs0, 0, 0x73727170, 0x77767574, 0x3120, lhs1, 4, 0x0, 0x0, 1);
            acc1 = msc16(acc1, rhs0, 0, 0x73727170, 0x77767574, 0x3120, lhs1, 12, 0x0, 0x0, 1);
            acc0 = msc16(acc0, rhs1, 0, 0x73727170, 0x77767574, 0x3120, lhs1, 6, 0x0, 0x0, 1);
            acc1 = msc16(acc1, rhs1, 0, 0x73727170, 0x77767574, 0x3120, lhs1, 14, 0x0, 0x0, 1);
        }

        v32int16 out = concat(
            srs_to_v16int16(acc0, TP_SHIFT),
            srs_to_v16int16(acc1, TP_SHIFT));
        ub_store_v(po + i * TP_VLEN, out);
    }
}
