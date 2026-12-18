#pragma once

#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>

#include "kernel_ubench_vector_ops.h"

template <typename TT_DATA, int TP_VLEN>
UBENCH_NOINLINE
void ub_v6_long_f32_agu_update8_traffic_1i1o(
    TT_DATA * __restrict p0,
    TT_DATA * __restrict p1,
    TT_DATA * __restrict po,
    int32 compute_repeat)
{
    (void)p1;
    static_assert(sizeof(TT_DATA) == sizeof(float), "This ubenchmark is float32-only.");
    static_assert(TP_VLEN == 8, "This ubenchmark expects TP_VLEN = 8.");

    constexpr int TP_NBLOCKS = NSAMPLES / TP_VLEN;
    using in_iter = aie::detail::const_vector_circular_iterator<TT_DATA, TP_VLEN, NSAMPLES>;
    using out_iter = aie::detail::vector_circular_iterator<TT_DATA, TP_VLEN, NSAMPLES>;

    TT_DATA *q0 = po + 0 * TP_VLEN;
    TT_DATA *q1 = po + 1 * TP_VLEN;
    TT_DATA *q2 = po + 2 * TP_VLEN;
    TT_DATA *q3 = po + 3 * TP_VLEN;
    TT_DATA *q4 = po + 4 * TP_VLEN;
    TT_DATA *q5 = po + 5 * TP_VLEN;
    TT_DATA *q6 = po + 6 * TP_VLEN;
    TT_DATA *q7 = po + 7 * TP_VLEN;

    const mod_t m0 = mod_t(8);
    const mod_t m1 = mod_t(16);
    const mod_t m2 = mod_t(24);
    const mod_t m3 = mod_t(32);
    const mod_t m4 = mod_t(40);
    const mod_t m5 = mod_t(48);
    const mod_t m6 = mod_t(56);
    const mod_t m7 = mod_t(64);

    in_iter in(p0);
    out_iter out(po);

    for (int i = 0; i < TP_NBLOCKS; i++)
        chess_prepare_for_pipelining
        chess_loop_count(TP_NBLOCKS)
    {
        for (int k = 0; k < compute_repeat; k++)
            chess_prepare_for_pipelining
            chess_loop_range(1, 65535)
        {
            q0 = q0 + m0;
            q1 = q1 + m1;
            q2 = q2 + m2;
            q3 = q3 + m3;
            q4 = q4 + m4;
            q5 = q5 + m5;
            q6 = q6 + m6;
            q7 = q7 + m7;
            *out++ = *in++;
        }
    }

    chess_keep_dead(q0);
    chess_keep_dead(q1);
    chess_keep_dead(q2);
    chess_keep_dead(q3);
    chess_keep_dead(q4);
    chess_keep_dead(q5);
    chess_keep_dead(q6);
    chess_keep_dead(q7);
}
