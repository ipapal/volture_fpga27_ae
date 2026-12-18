#pragma once

#include <adf.h>
#include "kernel_ubench_pkt4_common.h"

using namespace adf;

class ubench_single_tile_graph : public adf::graph {
    private:
        kernel kernel_ubench_tile;

    public:
        input_plio iplio_0;
        input_plio iplio_1;
        output_plio oplio_0;
        port<direction::in> ubench_rt_param_gmio;

        ubench_single_tile_graph()
        {
            iplio_0 = input_plio::create(
                "i_plio_ubench_0",
                plio_64_bits,
                "ubench_vadd/i_data_0.csv"
            );
            iplio_1 = input_plio::create(
                "i_plio_ubench_1",
                plio_64_bits,
                "ubench_vadd/i_data_1.csv"
            );
            oplio_0 = output_plio::create(
                "o_plio_ubench_0",
                plio_64_bits,
                "ubench_vadd/o_data_0.csv"
            );

            kernel_ubench_tile = kernel::create(
                kernel_ubench<DATA_TYPE, VLEN, COMPUTE_REPEAT>
            );
            source(kernel_ubench_tile) = "kernel_ubench_selected.cpp";
            runtime<ratio>(kernel_ubench_tile) = 1;

            location<kernel>(kernel_ubench_tile) = tile(UBENCH_KERNEL_COL, UBENCH_KERNEL_ROW);
            location<buffer>(kernel_ubench_tile.in[0]) = {
                address(UBENCH_KERNEL_COL, UBENCH_KERNEL_ROW, 0),
                address(UBENCH_KERNEL_COL, UBENCH_KERNEL_ROW, 8192)
            };
            location<buffer>(kernel_ubench_tile.in[1]) = {
                address(UBENCH_KERNEL_COL, UBENCH_KERNEL_ROW, 4096),
                address(UBENCH_KERNEL_COL, UBENCH_KERNEL_ROW, 8192 * 2)
            };
            location<buffer>(kernel_ubench_tile.out[0]) = {
                address(UBENCH_KERNEL_COL, UBENCH_KERNEL_ROW, 8192 + 4096),
                address(UBENCH_KERNEL_COL, UBENCH_KERNEL_ROW, 8192 * 3)
            };
            location<stack>(kernel_ubench_tile) = address(UBENCH_KERNEL_COL, UBENCH_KERNEL_ROW, 8192 * 3 + 4096);
            stack_size(kernel_ubench_tile) = 1280;

            connect<parameter>(ubench_rt_param_gmio, async(kernel_ubench_tile.in[2]));
            connect<>(iplio_0.out[0], kernel_ubench_tile.in[0]);
            connect<>(iplio_1.out[0], kernel_ubench_tile.in[1]);
            connect<>(kernel_ubench_tile.out[0], oplio_0.in[0]);
        }
};
