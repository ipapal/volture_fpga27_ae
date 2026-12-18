#pragma once

#include "kernel_ubench_vector_ops.h"

template <typename TT_DATA, int TP_VLEN>
UBENCH_NOINLINE
void ub_v6_long_f32_scale_pow2_2i1o(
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
        float r = static_cast<float>(*p0s);
        const int32 sh = (static_cast<int32>(*p1s) & 0x3) + 1;
        const float scale = static_cast<float>(1u << sh);

        for (int k = 0; k < compute_repeat; k++)
            chess_prepare_for_pipelining
            chess_loop_range(1, 65535)
        {
            r = r * scale;
        }

        *pos = r;
    }
}
