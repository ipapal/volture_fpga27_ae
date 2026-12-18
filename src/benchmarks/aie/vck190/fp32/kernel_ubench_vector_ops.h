#pragma once

#define UBENCH_VECTOR_KERNEL_ADD_CHAIN 0
#define UBENCH_VECTOR_KERNEL_SUB_CHAIN 1
#define UBENCH_VECTOR_KERNEL_ABS_CHAIN 2
#define UBENCH_VECTOR_KERNEL_MAX_CHAIN 3
#define UBENCH_VECTOR_KERNEL_MIN_CHAIN 4
#define UBENCH_VECTOR_KERNEL_MAXDIFF_CHAIN 5
#define UBENCH_VECTOR_KERNEL_COMPARE_SELECT_CHAIN 6
#define UBENCH_VECTOR_KERNEL_MUL_CHAIN 7
#define UBENCH_VECTOR_KERNEL_MAC_CHAIN 8
#define UBENCH_VECTOR_KERNEL_MSC_CHAIN 9
#define UBENCH_VECTOR_KERNEL_ACC_NARROW_CHAIN 10
#define UBENCH_VECTOR_KERNEL_ADD_INDEPENDENT 11
#define UBENCH_VECTOR_KERNEL_MUL_INDEPENDENT 12
#define UBENCH_VECTOR_KERNEL_MAC_INDEPENDENT 13
#define UBENCH_VECTOR_KERNEL_LOAD_FEEDBACK 14
#define UBENCH_SCALAR_KERNEL_ADD_CHAIN 15
#define UBENCH_SCALAR_KERNEL_MUL_CHAIN 16
#define UBENCH_SCALAR_KERNEL_DIV_CHAIN 17
#define UBENCH_SCALAR_KERNEL_XOR_CHAIN 18
#define UBENCH_SCALAR_KERNEL_COMPARE_SELECT_CHAIN 19
#define UBENCH_MEMORY_KERNEL_VECTOR_LOAD_STREAM 20
#define UBENCH_MEMORY_KERNEL_VECTOR_STORE_STREAM 21
#define UBENCH_VECTOR_KERNEL_GEMM_SINGLE 22
#define UBENCH_MEMORY_KERNEL_VECTOR_LOAD_THROUGHPUT 23
#define UBENCH_MEMORY_KERNEL_VECTOR_STORE_THROUGHPUT 24
#define UBENCH_MEMORY_KERNEL_VECTOR_LOAD_STORE_THROUGHPUT 25
#define UBENCH_VECTOR_KERNEL_MAX_ID UBENCH_MEMORY_KERNEL_VECTOR_LOAD_STORE_THROUGHPUT

// -------------------------------------------------------------------------- //
#define UBENCH_NOINLINE __attribute__((noinline))
// -------------------------------------------------------------------------- //

#include "constants.h"

#include <aie_api/aie.hpp>
#include <aie_api/aie_adf.hpp>

inline constexpr int32 pack_ubench_vector_rt_param(int32 ubench_kernel_id, int32 compute_repeat)
{
    return static_cast<int32>(
        ((static_cast<unsigned int>(compute_repeat) & 0xffffu) << 16) |
        (static_cast<unsigned int>(ubench_kernel_id) & 0xffffu)
    );
}

template <typename TT_DATA, int TP_VLEN, int TP_COMPUTE_REPEAT>
void kernel_ubench_vector_ops(
    adf::input_buffer<TT_DATA, adf::extents<NSAMPLES>> & __restrict i_data_0,
    adf::input_buffer<TT_DATA, adf::extents<NSAMPLES>> & __restrict i_data_1,
    adf::output_buffer<TT_DATA, adf::extents<NSAMPLES>> & __restrict o_data_0,
    int32 rt_param
    );
