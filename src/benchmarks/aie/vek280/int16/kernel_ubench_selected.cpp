#include "kernel_ubench_pkt4_common.h"

#ifndef UBENCH_NOINLINE
#define UBENCH_NOINLINE __attribute__((noinline))
#endif

#ifndef UBENCH_COMPUTE_LOOP_MIN
#define UBENCH_COMPUTE_LOOP_MIN 1
#endif

#ifndef UBENCH_COMPUTE_LOOP_MAX
#define UBENCH_COMPUTE_LOOP_MAX 128
#endif

#ifndef UBENCH_SELECTED_KERNEL_ID
#define UBENCH_SELECTED_KERNEL_ID 0
#endif

#if UBENCH_SELECTED_KERNEL_ID == 1
#include "01_i16_store4_long_1i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 2
#include "02_i16_load_store4_long_1i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 4
#include "04_i16_agu_stride_walk_1i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 6
#include "06_i16_addr_update8_long_1i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 7
#include "07_i16_agu_update8_traffic_long_1i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 10
#include "00_i32_add_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 11
#include "01_i32_sub_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 12
#include "02_i32_mul_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 13
#include "03_u32_xor_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 14
#include "04_u32_shift_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 15
#include "05_i32_cmp_select_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 16
#include "06_u32_shift_logical_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 20
#include "00_i16_add32_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 21
#include "01_i16_sub32_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 22
#include "02_i16_mul16_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 23
#include "03_i16_mac16_gemmstyle_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 24
#include "04_i16_msc16_gemmstyle_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 25
#include "05_i16_cmp_select_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 26
#include "06_i16_mac16_pure_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 30
#include "07_i16_reduce_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 31
#include "08_i16_abs_long_1i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 32
#include "09_i16_shuffle_long_1i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 40
#include "00_i16_ld_mac_scalar_agu_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 42
#include "02_i16_ld_msc_scalar_agu_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 43
#include "03_i16_mac_scalar_agu_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 44
#include "04_i16_ld_mac_msc_scalar_agu_long_2i1o.cpp"
#elif UBENCH_SELECTED_KERNEL_ID == 45
#include "05_i16_fullslot_stress_long_2i1o.cpp"
#else
#error "Unsupported UBENCH_SELECTED_KERNEL_ID"
#endif

template <typename TT_DATA, int TP_VLEN, int TP_COMPUTE_REPEAT>
void kernel_ubench(
    adf::input_buffer<TT_DATA, adf::extents<NSAMPLES>> & __restrict i_data_0,
    adf::input_buffer<TT_DATA, adf::extents<NSAMPLES>> & __restrict i_data_1,
    adf::output_buffer<TT_DATA, adf::extents<NSAMPLES>> & __restrict o_data_0,
    int32 rt_param)
{
    TT_DATA * __restrict p0 = i_data_0.data();
    TT_DATA * __restrict p1 = i_data_1.data();
    TT_DATA * __restrict po = o_data_0.data();

    const uint32 raw_rt_param = static_cast<uint32>(rt_param);
    const int32 compute_repeat_param = static_cast<int32>((raw_rt_param >> 16) & 0xFFFFu);
    const int32 compute_repeat = compute_repeat_param > 0 ? compute_repeat_param : TP_COMPUTE_REPEAT;

#if UBENCH_SELECTED_KERNEL_ID == 1
    ub_v5_long_i16_store4_1i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 2
    ub_v5_long_i16_load_store4_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 4
    ub_v5_agu_i16_stride_walk_1i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 6
    ub_v5_long_i16_addr_update8_1i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 7
    ub_v6_long_i16_agu_update8_traffic_1i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 10
    ub_v5_long_i32_add_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 11
    ub_v5_long_i32_sub_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 12
    ub_v5_long_i32_mul_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 13
    ub_v5_long_u32_xor_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 14
    ub_v5_long_u32_shift_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 15
    ub_v5_long_i32_cmp_select_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 16
    ub_v6_long_u32_shift_logical_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 20
    ub_v5_long_i16_add32_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 21
    ub_v5_long_i16_sub32_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 22
    ub_v5_long_i16_mul16_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 23
    ub_v5_long_i16_mac16_gemmstyle_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 24
    ub_v5_long_i16_msc16_gemmstyle_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 25
    ub_v5_long_i16_cmp_select_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 26
    ub_v5_long_i16_mac16_pure_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 30
    ub_v6_long_i16_reduce_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 31
    ub_v6_long_i16_abs32_1i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 32
    ub_v6_long_i16_shuffle32_1i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 40
    ub_v6_long_i16_mixed_ld_mac_scalar_agu_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 42
    ub_v6_long_i16_mixed_ld_msc_scalar_agu_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 43
    ub_v6_long_i16_mixed_mac_scalar_agu_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 44
    ub_v6_long_i16_mixed_ld_mac_msc_scalar_agu_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#elif UBENCH_SELECTED_KERNEL_ID == 45
    ub_v6_long_i16_mixed_fullslot_stress_2i1o<TT_DATA, TP_VLEN>(p0, p1, po, compute_repeat);
#else
#error "Unsupported UBENCH_SELECTED_KERNEL_ID"
#endif
}
