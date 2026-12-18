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
void ub_v5_long_i16_addr_update8_1i1o(
    TT_DATA * __restrict p0,
    TT_DATA * __restrict p1,
    TT_DATA * __restrict po,
    int32 compute_repeat)
{
    (void)p1;

    static_assert(sizeof(TT_DATA) == sizeof(int16), "This ubenchmark is int16-only.");
    static_assert(TP_VLEN == 32, "This ubenchmark expects TP_VLEN = 32.");
    static_assert((NSAMPLES % TP_VLEN) == 0, "NSAMPLES must be divisible by TP_VLEN.");

    v32int16 v = ub_load_v32(p0);
    ub_store_v(po, v);

    TT_DATA *q1 = po + 1 * TP_VLEN;
    TT_DATA *q2 = po + 2 * TP_VLEN;
    TT_DATA *q3 = po + 3 * TP_VLEN;
    TT_DATA *q4 = po + 4 * TP_VLEN;
    TT_DATA *q5 = po + 5 * TP_VLEN;
    TT_DATA *q6 = po + 6 * TP_VLEN;
    TT_DATA *q7 = po + 7 * TP_VLEN;
    // Pin the eighth live chain to the otherwise unused pointer register.
    TT_DATA * chess_storage(p6) q0 = po;

    const mod_t m0 = mod_t(32);
    const mod_t m1 = mod_t(64);
    const mod_t m2 = mod_t(96);
    const mod_t m3 = mod_t(128);
    const mod_t m4 = mod_t(160);
    const mod_t m5 = mod_t(192);
    const mod_t m6 = mod_t(224);
    const mod_t m7 = mod_t(256);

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
