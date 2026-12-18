#pragma once

#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>

#include "kernel_ubench_pkt4_common.h"

template <typename TT_DATA, int TP_VLEN>
UBENCH_NOINLINE
void ub_v5_agu_i16_stride_walk_1i1o(
    TT_DATA * __restrict p0,
    TT_DATA * __restrict p1,
    TT_DATA * __restrict po,
    int32 compute_repeat)
{
    (void)p1;
    static_assert(sizeof(TT_DATA) == sizeof(int16), "This ubenchmark is int16-only.");
    static_assert(TP_VLEN == 32, "This ubenchmark expects TP_VLEN = 32.");

    constexpr int TP_NBLOCKS = NSAMPLES / TP_VLEN;
    using in_iter = ub_strided_circular_v32_reader;
    using out_iter = ub_strided_circular_v32_writer;

    in_iter r0(p0 + 0 * TP_VLEN, p0);
    in_iter r1(p0 + 1 * TP_VLEN, p0);
    in_iter r2(p0 + 2 * TP_VLEN, p0);
    in_iter r3(p0 + 3 * TP_VLEN, p0);
    out_iter w0(po + 0 * TP_VLEN, po);
    out_iter w1(po + 1 * TP_VLEN, po);
    out_iter w2(po + 2 * TP_VLEN, po);
    out_iter w3(po + 3 * TP_VLEN, po);

    for (int i = 0; i < TP_NBLOCKS / 4; i++)
        chess_prepare_for_pipelining
        chess_loop_count(TP_NBLOCKS / 4)
    {
        for (int k = 0; k < compute_repeat; k++)
            chess_prepare_for_pipelining
            chess_loop_range(1, 65535)
        {
            v32int16 v0 = *r0++;
            v32int16 v1 = *r1++;
            v32int16 v2 = *r2++;
            v32int16 v3 = *r3++;
            *w0++ = v0;
            *w1++ = v1;
            *w2++ = v2;
            *w3++ = v3;
        }
    }
}
