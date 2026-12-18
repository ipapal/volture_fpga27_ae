#pragma once

#include <stdint.h>
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include <aie_api/utils.hpp>
#include <adf/io_buffer/io_buffer.h>

#include "kernel_ubench_pkt4_common.h"

using namespace adf;

template <typename TT_DATA, int TP_VLEN>
UBENCH_NOINLINE
void ub_v5_long_i16_store4_1i1o(
    TT_DATA * __restrict p0,
    TT_DATA * __restrict p1,
    TT_DATA * __restrict po,
    int32 compute_repeat)
{
    (void)p1;

    static_assert(sizeof(TT_DATA) == sizeof(int16), "This ubenchmark is int16-only.");
    static_assert(TP_VLEN == 32, "This ubenchmark expects TP_VLEN = 32.");
    static_assert((NSAMPLES % TP_VLEN) == 0, "NSAMPLES must be divisible by TP_VLEN.");

    constexpr int TP_NBLOCKS = NSAMPLES / TP_VLEN;
    constexpr int TP_NGROUPS = TP_NBLOCKS / 4;
    static_assert((TP_NBLOCKS % 4) == 0, "TP_NBLOCKS must be divisible by 4.");
    static_assert((TP_NGROUPS & (TP_NGROUPS - 1)) == 0, "TP_NGROUPS must be power-of-two.");

    aie::vector<int16, 32> v0 = aie::load_v<32>(p0);

    for (int i = 0; i < TP_NBLOCKS; i += 4)
        chess_prepare_for_pipelining
        chess_loop_count(TP_NBLOCKS / 4)
    {
        for (int k = 0; k < compute_repeat; k++)
            chess_prepare_for_pipelining
            chess_loop_range(1, 65535)
        {
            const int group = ((i / 4) + k) & (TP_NGROUPS - 1);
            TT_DATA * __restrict px = po + group * 4 * TP_VLEN;
            aie::store_v(px + 0 * TP_VLEN, v0);
            aie::store_v(px + 1 * TP_VLEN, v0);
            aie::store_v(px + 2 * TP_VLEN, v0);
            aie::store_v(px + 3 * TP_VLEN, v0);
            chess_memory_fence();
        }
    }
}
