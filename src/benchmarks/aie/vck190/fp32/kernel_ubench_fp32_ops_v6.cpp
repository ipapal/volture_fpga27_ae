#include "kernel_ubench_vector_ops.h"

#include "01_f32_store4_long_1i1o.cpp"
#include "02_f32_load_store4_long_2i1o.cpp"
#include "04_f32_agu_stride_walk_1i1o.cpp"
#include "06_f32_addr_update8_long_1i1o.cpp"
#include "07_f32_agu_update8_traffic_long_1i1o.cpp"
#include "00_f32_add_long_2i1o.cpp"
#include "01_f32_sub_long_2i1o.cpp"
#include "02_f32_mul_long_2i1o.cpp"
#include "03_f32_xor_long_2i1o.cpp"
#include "04_f32_shift_long_2i1o.cpp"
#include "05_f32_cmp_select_long_2i1o.cpp"
#include "06_f32_scale_pow2_long_2i1o.cpp"
#include "00_f32_add8_long_2i1o.cpp"
#include "01_f32_sub8_long_2i1o.cpp"
#include "02_f32_mul8_long_2i1o.cpp"
#include "03_f32_mac8_gemmstyle_long_2i1o.cpp"
#include "04_f32_msc8_gemmstyle_long_2i1o.cpp"
#include "05_f32_cmp_select8_long_2i1o.cpp"
#include "06_f32_mac8_pure_long_2i1o.cpp"
#include "07_f32_reduce_long_2i1o.cpp"
#include "08_f32_abs_long_1i1o.cpp"
#include "09_f32_shuffle_long_1i1o.cpp"

static_assert(NSAMPLES == 1024, "fp32 ubench kernels expect 1024 samples to fill 4 KiB float buffers.");

#ifndef UBENCH_V6_LONG_FP32_EXPERIMENT
#define UBENCH_V6_LONG_FP32_EXPERIMENT 20
#endif

template <typename TT_DATA, int TP_VLEN, int TP_COMPUTE_REPEAT>
void kernel_ubench_vector_ops(
    input_buffer<TT_DATA, extents<NSAMPLES>> & __restrict i_data_0,
    input_buffer<TT_DATA, extents<NSAMPLES>> & __restrict i_data_1,
    output_buffer<TT_DATA, extents<NSAMPLES>> & __restrict o_data_0,
    int32 rt_param)
{
    TT_DATA * __restrict p0 = i_data_0.data();
    TT_DATA * __restrict p1 = i_data_1.data();
    TT_DATA * __restrict po = o_data_0.data();

    const uint32 raw_rt_param = static_cast<uint32>(rt_param);
    const int32 compute_repeat_param = static_cast<int32>((raw_rt_param >> 16) & 0xFFFFu);
    const int32 compute_repeat = compute_repeat_param > 0 ? compute_repeat_param : TP_COMPUTE_REPEAT;

#if UBENCH_V6_LONG_FP32_EXPERIMENT == 1
    ub_v6_long_f32_store4_1i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 2
    ub_v6_long_f32_load_store4_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 4
    ub_v6_agu_f32_stride_walk_1i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 6
    ub_v6_long_f32_addr_update8_1i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 7
    ub_v6_long_f32_agu_update8_traffic_1i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 10
    ub_v6_long_f32_add_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 11
    ub_v6_long_f32_sub_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 12
    ub_v6_long_f32_mul_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 13
    ub_v6_long_f32_xor_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 14
    ub_v6_long_f32_shift_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 15
    ub_v6_long_f32_cmp_select_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 16
    ub_v6_long_f32_scale_pow2_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 20
    ub_v6_long_f32_add8_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 21
    ub_v6_long_f32_sub8_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 22
    ub_v6_long_f32_mul8_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 23
    ub_v6_long_f32_mac8_gemmstyle_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 24
    ub_v6_long_f32_msc8_gemmstyle_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 25
    ub_v6_long_f32_cmp_select8_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 26
    ub_v6_long_f32_mac8_pure_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 30
    ub_v6_long_f32_reduce8_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 31
    ub_v6_long_f32_abs8_1i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_V6_LONG_FP32_EXPERIMENT == 32
    ub_v6_long_f32_shuffle8_1i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#else
#error "Unsupported UBENCH_V6_LONG_FP32_EXPERIMENT"
#endif
}
