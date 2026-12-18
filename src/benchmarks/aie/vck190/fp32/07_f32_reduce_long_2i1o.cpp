#pragma once

#include <stdint.h>
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include <aie_api/utils.hpp>
#include <adf/io_buffer/io_buffer.h>

#include "kernel_ubench_vector_ops.h"

using namespace adf;

// Native fp32 reduction tree matching the AIE1 reduce_add lowering pattern.
#define UB_V6_LONG_REDUCE_FPADD8_TREE(v) \
    v = fpadd(v, v.template grow<16>(), 4, 0x76543210); \
    v = fpadd(v, v.template grow<16>(), 2, 0x76543210); \
    v = fpadd(v, v.template grow<16>(), 1, 0x76543210)

#define UB_V6_LONG_REDUCE_FPADD8_STEP \
    UB_V6_LONG_REDUCE_FPADD8_TREE(r0); \
    UB_V6_LONG_REDUCE_FPADD8_TREE(r1)

template <typename TT_DATA, int TP_VLEN>
UBENCH_NOINLINE
void ub_v6_long_f32_reduce8_2i1o(
    TT_DATA * __restrict p0,
    TT_DATA * __restrict p1,
    TT_DATA * __restrict po,
    int32 compute_repeat)
{
    static_assert(sizeof(TT_DATA) == sizeof(float), "This ubenchmark is float32-only.");
    static_assert(TP_VLEN == 8, "This ubenchmark expects TP_VLEN = 8.");
    static_assert((NSAMPLES % TP_VLEN) == 0, "NSAMPLES must be divisible by TP_VLEN.");

    constexpr int TP_NBLOCKS = NSAMPLES / TP_VLEN;

    aie::vector<float, 8> ld0 = undef_v8float();
    aie::vector<float, 8> ld1 = undef_v8float();
    aie::vector<float, 8> r0 = undef_v8float();
    aie::vector<float, 8> r1 = undef_v8float();

    for (int i = 0; i < TP_NBLOCKS; i++)
        chess_prepare_for_pipelining
        chess_loop_count(TP_NBLOCKS)
    {
        ld0 = aie::load_v<8>(p0 + i * TP_VLEN);
        ld1 = aie::load_v<8>(p1 + i * TP_VLEN);
        r0 = ld0;
        r1 = ld1;

        for (int k = 0; k < compute_repeat; k += 4)
            chess_prepare_for_pipelining
            chess_loop_range(1, 16384)
        {
            UB_V6_LONG_REDUCE_FPADD8_STEP;
            UB_V6_LONG_REDUCE_FPADD8_STEP;
            UB_V6_LONG_REDUCE_FPADD8_STEP;
            UB_V6_LONG_REDUCE_FPADD8_STEP;
        }

        aie::store_v(po + i * TP_VLEN, r0);
        chess_keep_dead(r1);
    }
}

#undef UB_V6_LONG_REDUCE_FPADD8_STEP
#undef UB_V6_LONG_REDUCE_FPADD8_TREE
