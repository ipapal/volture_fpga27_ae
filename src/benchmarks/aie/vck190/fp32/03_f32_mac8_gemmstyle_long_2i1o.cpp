#pragma once

#include <stdint.h>
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include <aie_api/utils.hpp>
#include <adf/io_buffer/io_buffer.h>

#include "kernel_ubench_vector_ops.h"

using namespace adf;

#define UB_V6_LONG_FPMAC_GEMMSTYLE_STEP \
    acc0 = fpmac(acc0, rhs0.template grow<16>(), 0, 0x76543210, lhs0, 0, 0x76543210); \
    acc1 = fpmac(acc1, rhs0.template grow<16>(), 0, 0x76543210, lhs1, 0, 0x76543210); \
    acc0 = fpmac(acc0, rhs0.template grow<16>(), 0, 0x76543210, lhs1, 0, 0x76543210); \
    acc1 = fpmac(acc1, rhs0.template grow<16>(), 0, 0x76543210, lhs0, 0, 0x76543210); \
    acc0 = fpmac(acc0, rhs0.template grow<16>(), 0, 0x76543210, lhs0, 0, 0x76543210); \
    acc1 = fpmac(acc1, rhs0.template grow<16>(), 0, 0x76543210, lhs1, 0, 0x76543210); \
    acc0 = fpmac(acc0, rhs0.template grow<16>(), 0, 0x76543210, lhs1, 0, 0x76543210); \
    acc1 = fpmac(acc1, rhs0.template grow<16>(), 0, 0x76543210, lhs0, 0, 0x76543210); \
    acc0 = fpmac(acc0, rhs0.template grow<16>(), 0, 0x76543210, lhs0, 0, 0x76543210); \
    acc1 = fpmac(acc1, rhs0.template grow<16>(), 0, 0x76543210, lhs1, 0, 0x76543210); \
    acc0 = fpmac(acc0, rhs0.template grow<16>(), 0, 0x76543210, lhs1, 0, 0x76543210); \
    acc1 = fpmac(acc1, rhs0.template grow<16>(), 0, 0x76543210, lhs0, 0, 0x76543210); \
    acc0 = fpmac(acc0, rhs0.template grow<16>(), 0, 0x76543210, lhs0, 0, 0x76543210); \
    acc1 = fpmac(acc1, rhs0.template grow<16>(), 0, 0x76543210, lhs1, 0, 0x76543210); \
    acc0 = fpmac(acc0, rhs0.template grow<16>(), 0, 0x76543210, lhs1, 0, 0x76543210); \
    acc1 = fpmac(acc1, rhs0.template grow<16>(), 0, 0x76543210, lhs0, 0, 0x76543210)

template <typename TT_DATA, int TP_VLEN>
UBENCH_NOINLINE
void ub_v6_long_f32_mac8_gemmstyle_2i1o(
    TT_DATA * __restrict p0,
    TT_DATA * __restrict p1,
    TT_DATA * __restrict po,
    int32 compute_repeat)
{
    static_assert(sizeof(TT_DATA) == sizeof(float), "This ubenchmark is float32-only.");
    static_assert(TP_VLEN == 8, "This ubenchmark expects TP_VLEN = 8.");
    static_assert((NSAMPLES % TP_VLEN) == 0, "NSAMPLES must be divisible by TP_VLEN.");

    constexpr int TP_NBLOCKS = NSAMPLES / TP_VLEN;

    for (int i = 0; i < TP_NBLOCKS; i++)
        chess_prepare_for_pipelining
        chess_loop_count(TP_NBLOCKS)
    {
        aie::vector<float, 8> lhs0 = aie::load_v<8>(p0 + i * TP_VLEN);
        aie::vector<float, 8> lhs1 = aie::load_v<8>(p1 + i * TP_VLEN);
        aie::vector<float, 8> rhs0 = lhs1;
        aie::vector<float, 8> acc0 = lhs0;
        aie::vector<float, 8> acc1 = lhs1;

        for (int k = 0; k < compute_repeat; k += 2)
            chess_prepare_for_pipelining
            chess_loop_range(1, 32768)
        {
            UB_V6_LONG_FPMAC_GEMMSTYLE_STEP;
            UB_V6_LONG_FPMAC_GEMMSTYLE_STEP;
        }

        aie::store_v(po + i * TP_VLEN, acc0);
        chess_keep_dead(acc1);
    }
}

#undef UB_V6_LONG_FPMAC_GEMMSTYLE_STEP
