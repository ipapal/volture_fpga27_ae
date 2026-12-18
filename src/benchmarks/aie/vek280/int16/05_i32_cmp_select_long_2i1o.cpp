#pragma once

#include "kernel_ubench_pkt4_common.h"

template <typename TT_DATA, int TP_VLEN>
UBENCH_NOINLINE
void ub_v5_long_i32_cmp_select_2i1o(
    TT_DATA * __restrict p0,
    TT_DATA * __restrict p1,
    TT_DATA * __restrict po,
    int32 compute_repeat)
{
    constexpr int TP_NBLOCKS = NSAMPLES / TP_VLEN;

    for (int i = 0; i < TP_NBLOCKS; i++)
        chess_prepare_for_pipelining
        chess_loop_count(TP_NBLOCKS)
    {
        TT_DATA * __restrict p0s = p0 + i * TP_VLEN;
        TT_DATA * __restrict p1s = p1 + i * TP_VLEN;
        TT_DATA * __restrict pos = po + i * TP_VLEN;
        
        int32 r = static_cast<int32>(*p0s);
        const int32 b = static_cast<int32>(*p1s);
        const int32 c = b ^ 0x55aa;

        for (int k = 0; k < compute_repeat; k++)
            chess_prepare_for_pipelining
            chess_loop_range(1, 65535)
        {
            r = r > b ? r : c;
        }

        *pos = static_cast<TT_DATA>(r);
    }
}
