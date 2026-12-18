#pragma once

#define UBENCH_KERNEL_VADD_CHAIN 0
#define UBENCH_KERNEL_VSUB_CHAIN 1
#define UBENCH_KERNEL_VMUL_CHAIN 2
#define UBENCH_KERNEL_MAC_CHAIN 3
#define UBENCH_KERNEL_MAC_INDEPENDENT 4
#define UBENCH_KERNEL_ACC_NARROW_CHAIN 5
#define UBENCH_KERNEL_VADD_INDEPENDENT 6
#define UBENCH_KERNEL_VMUL_INDEPENDENT 7
#define UBENCH_KERNEL_MIXED_ALU_MAC 8
#define UBENCH_KERNEL_LOAD_FEEDBACK 9

#include "constants.h"

#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>

inline constexpr int32 pack_ubench_rt_param(int32 ubench_kernel_id, int32 compute_repeat)
{
    return static_cast<int32>(
        ((static_cast<unsigned int>(compute_repeat) & 0xffffu) << 16) |
        (static_cast<unsigned int>(ubench_kernel_id) & 0xffffu)
    );
}

template <typename TT_DATA, int TP_VLEN, int TP_COMPUTE_REPEAT>
void kernel_ubench(
    adf::input_buffer<TT_DATA, adf::extents<NSAMPLES>> & __restrict i_data_0,
    adf::input_buffer<TT_DATA, adf::extents<NSAMPLES>> & __restrict i_data_1,
    adf::output_buffer<TT_DATA, adf::extents<NSAMPLES>> & __restrict o_data_0,
    int32 rt_param
    );
