#pragma once

#include <adf.h>
#include <string>
#include "kernel_ubench_pkt4_common.h"

using namespace adf;

inline void place_ubench_kernel(kernel kernel_name, int col, int row, bool place_output_buffer = true)
{
    location<kernel>(kernel_name) = tile(col, row);
    location<buffer>(kernel_name.in[0]) = {
        address(col, row, 0),
        address(col, row, 8192)
    };
    location<buffer>(kernel_name.in[1]) = {
        address(col, row, 4096),
        address(col, row, 8192 * 2)
    };
    location<stack>(kernel_name) = address(col, row, 8192 * 3 + 4096);

    if (place_output_buffer) {
        location<buffer>(kernel_name.out[0]) = {
            address(col, row, 8192 + 4096),
            address(col, row, 8192 * 3)
        };
    }

    stack_size(kernel_name) = 1280;
}

class ubench_graph : public adf::graph {
    private:
        kernel kernel_ubench_col[UBENCH_NUM_COLUMNS][UBENCH_COLUMN_HEIGHT];
        pktmerge<UBENCH_COLUMN_HEIGHT / 2> output_merge_col_lo[UBENCH_NUM_COLUMNS];
        pktmerge<UBENCH_COLUMN_HEIGHT / 2> output_merge_col_hi[UBENCH_NUM_COLUMNS];

        std::string col_suffix(int col_idx)
        {
            return std::to_string(col_idx);
        }

        std::string output_file(int col_idx, int half_idx)
        {
            return "ubench_vadd/o_data_" + col_suffix(col_idx) + "_" + std::to_string(half_idx) + ".csv";
        }

        void create_single_column(int col_idx, int aie_col, int start_row)
        {
            output_merge_col_lo[col_idx] = pktmerge<UBENCH_COLUMN_HEIGHT / 2>::create();
            output_merge_col_hi[col_idx] = pktmerge<UBENCH_COLUMN_HEIGHT / 2>::create();

            for (int row = 0; row < UBENCH_COLUMN_HEIGHT; row++) {
                kernel_ubench_col[col_idx][row] = kernel::create(
                    kernel_ubench<DATA_TYPE, VLEN, COMPUTE_REPEAT>
                );

                source(kernel_ubench_col[col_idx][row]) = "kernel_ubench_selected.cpp";
                runtime<ratio>(kernel_ubench_col[col_idx][row]) = 1;
                place_ubench_kernel(kernel_ubench_col[col_idx][row], aie_col, start_row + row);

                connect<parameter>(ubench_rt_param_gmio[col_idx][row], async(kernel_ubench_col[col_idx][row].in[2]));

                connect<>(iplio_0[col_idx].out[0], kernel_ubench_col[col_idx][row].in[0]);
                connect<>(iplio_1[col_idx].out[0], kernel_ubench_col[col_idx][row].in[1]);
                if (row < (UBENCH_COLUMN_HEIGHT / 2)) {
                    connect<>(kernel_ubench_col[col_idx][row].out[0], output_merge_col_lo[col_idx].in[row]);
                } else {
                    connect<>(kernel_ubench_col[col_idx][row].out[0], output_merge_col_hi[col_idx].in[row - (UBENCH_COLUMN_HEIGHT / 2)]);
                }
            }

            connect<pktstream>(output_merge_col_lo[col_idx].out[0], oplio_0[col_idx][0].in[0]);
            connect<pktstream>(output_merge_col_hi[col_idx].out[0], oplio_0[col_idx][1].in[0]);
        }

    public:
        input_plio iplio_0[UBENCH_NUM_COLUMNS];
        input_plio iplio_1[UBENCH_NUM_COLUMNS];
        output_plio oplio_0[UBENCH_NUM_COLUMNS][2];

        port<direction::in> ubench_rt_param_gmio[UBENCH_NUM_COLUMNS][UBENCH_COLUMN_HEIGHT];

        ubench_graph()
        {
            for (int col_idx = 0; col_idx < UBENCH_NUM_COLUMNS; col_idx++) {
                iplio_0[col_idx] = input_plio::create(
                    "i_plio_ubench_0_col" + col_suffix(col_idx),
                    plio_64_bits,
                    "ubench_vadd/i_data_0.csv"
                );
                iplio_1[col_idx] = input_plio::create(
                    "i_plio_ubench_1_col" + col_suffix(col_idx),
                    plio_64_bits,
                    "ubench_vadd/i_data_1.csv"
                );
                oplio_0[col_idx][0] = output_plio::create(
                    "o_plio_ubench_col" + col_suffix(col_idx) + "_g0",
                    plio_64_bits,
                    output_file(col_idx, 0)
                );
                oplio_0[col_idx][1] = output_plio::create(
                    "o_plio_ubench_col" + col_suffix(col_idx) + "_g1",
                    plio_64_bits,
                    output_file(col_idx, 1)
                );

                create_single_column(col_idx, UBENCH_KERNEL_START_COL + col_idx, UBENCH_KERNEL_ROW);
            }
        }
};
