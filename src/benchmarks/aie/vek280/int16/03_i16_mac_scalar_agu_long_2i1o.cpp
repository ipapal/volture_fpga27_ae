#pragma once

#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>

#include "kernel_ubench_pkt4_common.h"

template <typename TT_DATA, int TP_VLEN, int TP_SHIFT = 15>
UBENCH_NOINLINE
void ub_v6_long_i16_mixed_mac_scalar_agu_2i1o(
    TT_DATA * __restrict p0,
    TT_DATA * __restrict p1,
    TT_DATA * __restrict po,
    int32 compute_repeat)
{
    static_assert(sizeof(TT_DATA) == sizeof(int16), "This ubenchmark is int16-only.");
    static_assert(TP_VLEN == 32, "This ubenchmark expects TP_VLEN = 32.");

    constexpr int TP_NBLOCKS = NSAMPLES / TP_VLEN;
    const v16int16 lhs0 = ub_load_v16(p0);
    const v16int16 lhs1 = ub_load_v16(p0 + 16);
    const v32int16 rhs = ub_load_v32(p1);
    v16acc64 acc0 = ups_to_v16acc64(lhs0, 0);
    v16acc64 acc1 = ups_to_v16acc64(lhs1, 0);
    TT_DATA *q0 = po;
    TT_DATA *q1 = po + TP_VLEN;
    TT_DATA *q2 = po + 2 * TP_VLEN;
    TT_DATA *q3 = po + 3 * TP_VLEN;
    TT_DATA *q4 = po + 4 * TP_VLEN;
    TT_DATA *q5 = po + 5 * TP_VLEN;
    const mod_t m0 = mod_t(32);
    const mod_t m1 = mod_t(64);
    const mod_t m2 = mod_t(96);
    const mod_t m3 = mod_t(128);
    const mod_t m4 = mod_t(160);
    const mod_t m5 = mod_t(192);
    uint32 s0 = static_cast<uint16>(p0[0]);
    uint32 s1 = static_cast<uint16>(p1[0]);

    for (int i = 0; i < TP_NBLOCKS; i++)
        chess_prepare_for_pipelining
        chess_loop_count(TP_NBLOCKS)
    {
        for (int k = 0; k < compute_repeat; k++)
            chess_prepare_for_pipelining
            chess_loop_range(1, 65535)
        {
            acc0 = mac16(acc0, rhs, 0, 0x73727170, 0x77767574, 0x3120,
                         lhs0, 0, 0x0, 0x0, 1);
            acc1 = mac16(acc1, rhs, 0, 0x73727170, 0x77767574, 0x3120,
                         lhs1, 8, 0x0, 0x0, 1);
            q0 = q0 + m0;
            q1 = q1 + m1;
            q2 = q2 + m2;
            q3 = q3 + m3;
            q4 = q4 + m4;
            q5 = q5 + m5;
            s0 += 5u;
            s1 ^= s0;
        }

        v32int16 result = concat(
            srs_to_v16int16(acc0, TP_SHIFT),
            srs_to_v16int16(acc1, TP_SHIFT));
        ub_store_v(po + i * TP_VLEN, result);
    }

    chess_keep_dead(q0);
    chess_keep_dead(q1);
    chess_keep_dead(q2);
    chess_keep_dead(q3);
    chess_keep_dead(q4);
    chess_keep_dead(q5);
    chess_keep_dead(s0);
    chess_keep_dead(s1);
}
