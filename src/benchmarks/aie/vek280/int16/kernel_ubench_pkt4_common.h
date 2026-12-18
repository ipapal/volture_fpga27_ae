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

#ifdef __AIENGINE__

inline v16int16 ub_load_v16(const int16 *ptr)
{
    return *reinterpret_cast<const v16int16 *>(ptr);
}

inline v32int16 ub_load_v32(const int16 *ptr)
{
    return *reinterpret_cast<const v32int16 *>(ptr);
}

inline void ub_store_v(int16 *ptr, v16int16 value)
{
    *reinterpret_cast<v16int16 *>(ptr) = value;
}

inline void ub_store_v(int16 *ptr, v32int16 value)
{
    *reinterpret_cast<v32int16 *>(ptr) = value;
}

inline v16acc64 ub_mac16(v16acc64 acc, v32int16 rhs, v16int16 lhs)
{
    return mac_elem_16_2(rhs, concat(lhs, lhs), acc);
}

inline v16acc64 ub_mac16(v16acc64 acc, v32int16 rhs, v32int16 lhs)
{
    return mac_elem_16_2(rhs, lhs, acc);
}

inline v16acc64 ub_msc16(v16acc64 acc, v32int16 rhs, v16int16 lhs)
{
    return negmac_elem_16_2(rhs, concat(lhs, lhs), acc);
}

inline v16acc64 ub_msc16(v16acc64 acc, v32int16 rhs, v32int16 lhs)
{
    return negmac_elem_16_2(rhs, lhs, acc);
}

inline v16acc64 mac16(
    v16acc64 acc,
    v32int16 rhs,
    int,
    unsigned,
    unsigned,
    unsigned,
    v16int16 lhs,
    int,
    unsigned,
    unsigned,
    int)
{
    return ub_mac16(acc, rhs, lhs);
}

inline v16acc64 mac16(
    v16acc64 acc,
    v32int16 rhs,
    int,
    unsigned,
    unsigned,
    unsigned,
    v32int16 lhs,
    int,
    unsigned,
    unsigned,
    int)
{
    return ub_mac16(acc, rhs, lhs);
}

inline v16acc64 msc16(
    v16acc64 acc,
    v32int16 rhs,
    int,
    unsigned,
    unsigned,
    unsigned,
    v16int16 lhs,
    int,
    unsigned,
    unsigned,
    int)
{
    return ub_msc16(acc, rhs, lhs);
}

inline v16acc64 msc16(
    v16acc64 acc,
    v32int16 rhs,
    int,
    unsigned,
    unsigned,
    unsigned,
    v32int16 lhs,
    int,
    unsigned,
    unsigned,
    int)
{
    return ub_msc16(acc, rhs, lhs);
}

class ub_circular_v16_reader {
    const int16 *ptr_;
    addr_t index_;

public:
    explicit ub_circular_v16_reader(const int16 *base) : ptr_(base), index_(0) {}

    v16int16 operator*() const { return ub_load_v16(ptr_); }

    ub_circular_v16_reader operator++(int)
    {
        ub_circular_v16_reader old = *this;
        ptr_ = ::add_2d_ptr(
            ptr_, -(NSAMPLES - 16), NSAMPLES / 16 - 1, index_, 16);
        return old;
    }
};

class ub_circular_v32_reader {
    const int16 *ptr_;
    addr_t index_;

public:
    explicit ub_circular_v32_reader(const int16 *base) : ptr_(base), index_(0) {}

    v32int16 operator*() const { return ub_load_v32(ptr_); }

    ub_circular_v32_reader operator++(int)
    {
        ub_circular_v32_reader old = *this;
        ptr_ = ::add_2d_ptr(
            ptr_, -(NSAMPLES - 32), NSAMPLES / 32 - 1, index_, 32);
        return old;
    }
};

class ub_circular_v32_writer {
    int16 *ptr_;
    addr_t index_;

public:
    explicit ub_circular_v32_writer(int16 *base) : ptr_(base), index_(0) {}

    v32int16 &operator*() const { return *reinterpret_cast<v32int16 *>(ptr_); }

    ub_circular_v32_writer operator++(int)
    {
        ub_circular_v32_writer old = *this;
        ptr_ = ::add_2d_ptr(
            ptr_, -(NSAMPLES - 32), NSAMPLES / 32 - 1, index_, 32);
        return old;
    }
};

class ub_strided_circular_v32_reader {
    const int16 *ptr_;
    addr_t index_;

public:
    ub_strided_circular_v32_reader(const int16 *ptr, const int16 *) : ptr_(ptr), index_(0) {}

    v32int16 operator*() const { return ub_load_v32(ptr_); }

    ub_strided_circular_v32_reader operator++(int)
    {
        ub_strided_circular_v32_reader old = *this;
        ptr_ = ::add_2d_ptr(
            ptr_, -(NSAMPLES - 4 * 32), NSAMPLES / (4 * 32) - 1, index_, 4 * 32);
        return old;
    }
};

class ub_strided_circular_v32_writer {
    int16 *ptr_;
    addr_t index_;

public:
    ub_strided_circular_v32_writer(int16 *ptr, int16 *) : ptr_(ptr), index_(0) {}

    v32int16 &operator*() const { return *reinterpret_cast<v32int16 *>(ptr_); }

    ub_strided_circular_v32_writer operator++(int)
    {
        ub_strided_circular_v32_writer old = *this;
        ptr_ = ::add_2d_ptr(
            ptr_, -(NSAMPLES - 4 * 32), NSAMPLES / (4 * 32) - 1, index_, 4 * 32);
        return old;
    }
};

#endif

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
