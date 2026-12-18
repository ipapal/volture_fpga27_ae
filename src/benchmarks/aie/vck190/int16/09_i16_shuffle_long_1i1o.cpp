#pragma once

#include <stdint.h>
#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>
#include <aie_api/utils.hpp>
#include <adf/io_buffer/io_buffer.h>

#include "kernel_ubench_pkt4_common.h"

using namespace adf;

// Ping-pong between two state pairs so each round mixes both input lineages
// without explicit state-copy assignments.
#define UB_V6_LONG_SHUFFLE32_MIX_TO_TMP \
    mix0 = select32(0xaaaaaaaa, \
        r0, 0, 0x03020100, 0x07060504, 0x0100, \
        r1, 0, 0x03020100, 0x07060504, 0x1000); \
    mix1 = select32(0xaaaaaaaa, \
        r0, 16, 0x03020100, 0x07060504, 0x0100, \
        r1, 16, 0x03020100, 0x07060504, 0x1000)

#define UB_V6_LONG_SHUFFLE32_MIX_TO_STATE \
    r0 = select32(0xaaaaaaaa, \
        mix0, 0, 0x03020100, 0x07060504, 0x0100, \
        mix1, 0, 0x03020100, 0x07060504, 0x1000); \
    r1 = select32(0xaaaaaaaa, \
        mix0, 16, 0x03020100, 0x07060504, 0x0100, \
        mix1, 16, 0x03020100, 0x07060504, 0x1000)

#define UB_V6_LONG_SHUFFLE32_MIX_PAIR \
    UB_V6_LONG_SHUFFLE32_MIX_TO_TMP; \
    UB_V6_LONG_SHUFFLE32_MIX_TO_STATE

template <typename TT_DATA, int TP_VLEN>
UBENCH_NOINLINE
void ub_v6_long_i16_shuffle32_1i1o(
    TT_DATA * __restrict p0,
    TT_DATA * __restrict p1,
    TT_DATA * __restrict po,
    int32 compute_repeat)
{
    static_assert(sizeof(TT_DATA) == sizeof(int16), "This ubenchmark is int16-only.");
    static_assert(TP_VLEN == 32, "This ubenchmark expects TP_VLEN = 32.");
    static_assert((NSAMPLES % TP_VLEN) == 0, "NSAMPLES must be divisible by TP_VLEN.");

    constexpr int TP_NBLOCKS = NSAMPLES / TP_VLEN;

    aie::vector<int16, 32> chess_storage(xa) ld0 = undef_v32int16();
    aie::vector<int16, 32> chess_storage(xb) ld1 = undef_v32int16();
    aie::vector<int16, 32> r0 = undef_v32int16();
    aie::vector<int16, 32> r1 = undef_v32int16();
    aie::vector<int16, 32> mix0 = undef_v32int16();
    aie::vector<int16, 32> mix1 = undef_v32int16();

    for (int i = 0; i < TP_NBLOCKS; i++)
        chess_prepare_for_pipelining
        chess_loop_count(TP_NBLOCKS)
    {
        ld0 = aie::load_v<32>(p0 + i * TP_VLEN);
        ld1 = aie::load_v<32>(p1 + i * TP_VLEN);
        r0 = ld0;
        r1 = ld1;

        for (int k = 0; k < compute_repeat; k += 32)
            chess_prepare_for_pipelining
            chess_loop_range(1, 2048)
        {
            UB_V6_LONG_SHUFFLE32_MIX_PAIR; UB_V6_LONG_SHUFFLE32_MIX_PAIR;
            UB_V6_LONG_SHUFFLE32_MIX_PAIR; UB_V6_LONG_SHUFFLE32_MIX_PAIR;

            UB_V6_LONG_SHUFFLE32_MIX_PAIR; UB_V6_LONG_SHUFFLE32_MIX_PAIR;
            UB_V6_LONG_SHUFFLE32_MIX_PAIR; UB_V6_LONG_SHUFFLE32_MIX_PAIR;

            UB_V6_LONG_SHUFFLE32_MIX_PAIR; UB_V6_LONG_SHUFFLE32_MIX_PAIR;
            UB_V6_LONG_SHUFFLE32_MIX_PAIR; UB_V6_LONG_SHUFFLE32_MIX_PAIR;

            UB_V6_LONG_SHUFFLE32_MIX_PAIR; UB_V6_LONG_SHUFFLE32_MIX_PAIR;
            UB_V6_LONG_SHUFFLE32_MIX_PAIR; UB_V6_LONG_SHUFFLE32_MIX_PAIR;
        }

        aie::store_v(po + i * TP_VLEN, r0);
        chess_keep_dead(r1);
    }
}

#undef UB_V6_LONG_SHUFFLE32_MIX_PAIR
#undef UB_V6_LONG_SHUFFLE32_MIX_TO_STATE
#undef UB_V6_LONG_SHUFFLE32_MIX_TO_TMP
