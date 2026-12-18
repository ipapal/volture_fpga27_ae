// VEK280 full-array datamover for two pktmerge<4> outputs per column.
#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>

constexpr int PLIO_WIDTH_BITS = 64;
constexpr int PACKET_HEADER_BITS = 32;
constexpr int PLIO_WORDS_PER_DDR_WORD = 512 / PLIO_WIDTH_BITS;
constexpr int PAYLOAD_BITS_IN_HEADER_WORD = PLIO_WIDTH_BITS - PACKET_HEADER_BITS;
constexpr int NUM_COLUMNS = 38;
constexpr int AIES_PER_COLUMN = 8;
constexpr int AIES_PER_GROUP = 4;
constexpr int GROUPS_PER_COLUMN = AIES_PER_COLUMN / AIES_PER_GROUP;
constexpr int NUM_OUTPUT_GROUPS = NUM_COLUMNS * GROUPS_PER_COLUMN;
constexpr int INPUT_PLIO_WORDS = 1024;
constexpr int INPUT_DDR_WORDS = INPUT_PLIO_WORDS / PLIO_WORDS_PER_DDR_WORD;
constexpr int GROUP_PAYLOAD_WORDS = INPUT_PLIO_WORDS;
constexpr int GROUP_DDR_WORDS_PER_CHANNEL = GROUP_PAYLOAD_WORDS / PLIO_WORDS_PER_DDR_WORD;
constexpr int GROUP_DDR_WORDS = AIES_PER_GROUP * GROUP_DDR_WORDS_PER_CHANNEL;
constexpr int GROUP_FRAME_WORDS = AIES_PER_GROUP * GROUP_PAYLOAD_WORDS;
constexpr int COLUMN_DDR_WORDS = GROUPS_PER_COLUMN * GROUP_DDR_WORDS;
constexpr int FULL_FRAME_DDR_WORDS = NUM_COLUMNS * COLUMN_DDR_WORDS;
constexpr int INPUT_BCAST_GROUPS = 5;
constexpr int NUM_URAM_OUTPUT_GROUPS = 24;
constexpr int NUM_BRAM_OUTPUT_GROUPS = NUM_OUTPUT_GROUPS - NUM_URAM_OUTPUT_GROUPS;
constexpr int NUM_BRAM_PAIRED_GROUPS =
    NUM_BRAM_OUTPUT_GROUPS - NUM_OUTPUT_GROUPS / 2;

static_assert(NUM_COLUMNS * AIES_PER_COLUMN == 304,
              "VEK280 full array must contain 304 AIE-ML tiles");
static_assert(AIES_PER_COLUMN == 2 * AIES_PER_GROUP,
              "Each column must map to two pktmerge<4> streams");
static_assert(NUM_OUTPUT_GROUPS == 76,
              "VEK280 pkt4 full array must expose 76 output groups");

#ifndef UBENCH_COSIM_INPUT_DDR_DEPTH
#define UBENCH_COSIM_INPUT_DDR_DEPTH 256
#endif

#ifndef UBENCH_COSIM_OUTPUT_DDR_DEPTH
#define UBENCH_COSIM_OUTPUT_DDR_DEPTH 155648
#endif

#ifndef UBENCH_IN_GROUP_FIFO_DEPTH
#define UBENCH_IN_GROUP_FIFO_DEPTH 64
#endif

using axis64_t = ap_axiu<PLIO_WIDTH_BITS, 0, 0, 0>;

#define UB_FOR_EACH_COLUMN(M) \
    M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9) \
    M(10) M(11) M(12) M(13) M(14) M(15) M(16) M(17) M(18) M(19) \
    M(20) M(21) M(22) M(23) M(24) M(25) M(26) M(27) M(28) M(29) \
    M(30) M(31) M(32) M(33) M(34) M(35) M(36) M(37)

#define UB_PRAGMA_IMPL(x) _Pragma(#x)
#define UB_PRAGMA(x) UB_PRAGMA_IMPL(x)

axis64_t make_axis64(ap_uint<PLIO_WIDTH_BITS> value)
{
#pragma HLS INLINE
    axis64_t pkt;
    pkt.data = value;
    pkt.keep = -1;
    pkt.strb = -1;
    pkt.last = 0;
    return pkt;
}

int get_packet_id(const axis64_t &pkt)
{
#pragma HLS INLINE
    return pkt.data(4, 0);
}

ap_uint<PLIO_WIDTH_BITS> combine_payload_word(
    ap_uint<PLIO_WIDTH_BITS> previous,
    ap_uint<PLIO_WIDTH_BITS> current)
{
#pragma HLS INLINE
    ap_uint<PLIO_WIDTH_BITS> payload_word = 0;
    payload_word(PAYLOAD_BITS_IN_HEADER_WORD - 1, 0) =
        previous(PLIO_WIDTH_BITS - 1, PACKET_HEADER_BITS);
    payload_word(PLIO_WIDTH_BITS - 1, PAYLOAD_BITS_IN_HEADER_WORD) =
        current(PACKET_HEADER_BITS - 1, 0);
    return payload_word;
}

void set_lane(ap_uint<512> &word, int lane, ap_uint<PLIO_WIDTH_BITS> value)
{
#pragma HLS INLINE
    switch (lane) {
    case 0: word(63, 0) = value; break;
    case 1: word(127, 64) = value; break;
    case 2: word(191, 128) = value; break;
    case 3: word(255, 192) = value; break;
    case 4: word(319, 256) = value; break;
    case 5: word(383, 320) = value; break;
    case 6: word(447, 384) = value; break;
    default: word(511, 448) = value; break;
    }
}

void read_unpack_broadcast_to_groups(
    const ap_uint<512> *__restrict mem,
    hls::stream<ap_uint<PLIO_WIDTH_BITS>> group_fifo[INPUT_BCAST_GROUPS],
    int iter)
{
#pragma HLS INLINE off
    const int base = (iter & 1) * INPUT_DDR_WORDS;
    ap_uint<512> ddr_word = 0;

    for (int i = 0; i < INPUT_PLIO_WORDS; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1024 max=1024
        const int lane = i & (PLIO_WORDS_PER_DDR_WORD - 1);
        if (lane == 0) {
            ddr_word = mem[base + i / PLIO_WORDS_PER_DDR_WORD];
        }
        const ap_uint<PLIO_WIDTH_BITS> value =
            ddr_word((lane + 1) * PLIO_WIDTH_BITS - 1,
                     lane * PLIO_WIDTH_BITS);
        for (int group = 0; group < INPUT_BCAST_GROUPS; ++group) {
#pragma HLS UNROLL
            group_fifo[group].write(value);
        }
    }
}

void broadcast_group8(
    hls::stream<ap_uint<PLIO_WIDTH_BITS>> &in,
    hls::stream<axis64_t> &out0, hls::stream<axis64_t> &out1,
    hls::stream<axis64_t> &out2, hls::stream<axis64_t> &out3,
    hls::stream<axis64_t> &out4, hls::stream<axis64_t> &out5,
    hls::stream<axis64_t> &out6, hls::stream<axis64_t> &out7)
{
#pragma HLS INLINE off
    for (int i = 0; i < INPUT_PLIO_WORDS; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1024 max=1024
        const axis64_t pkt = make_axis64(in.read());
        out0.write(pkt); out1.write(pkt); out2.write(pkt); out3.write(pkt);
        out4.write(pkt); out5.write(pkt); out6.write(pkt); out7.write(pkt);
    }
}

void broadcast_group6(
    hls::stream<ap_uint<PLIO_WIDTH_BITS>> &in,
    hls::stream<axis64_t> &out0, hls::stream<axis64_t> &out1,
    hls::stream<axis64_t> &out2, hls::stream<axis64_t> &out3,
    hls::stream<axis64_t> &out4, hls::stream<axis64_t> &out5)
{
#pragma HLS INLINE off
    for (int i = 0; i < INPUT_PLIO_WORDS; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1024 max=1024
        const axis64_t pkt = make_axis64(in.read());
        out0.write(pkt); out1.write(pkt); out2.write(pkt);
        out3.write(pkt); out4.write(pkt); out5.write(pkt);
    }
}

void recv_packet4_group_to_pp64(
    ap_uint<PLIO_WIDTH_BITS> buf[GROUP_FRAME_WORDS],
    hls::stream<axis64_t> &stream)
{
#pragma HLS INLINE off
    for (int packet = 0; packet < AIES_PER_GROUP; ++packet) {
#pragma HLS LOOP_TRIPCOUNT min=4 max=4
        const axis64_t header = stream.read();
        const int channel = get_packet_id(header) & 3;
        const int packet_base = channel * GROUP_PAYLOAD_WORDS;
        ap_uint<PLIO_WIDTH_BITS> previous = header.data;

        for (int word = 0; word < GROUP_PAYLOAD_WORDS; ++word) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1024 max=1024
            const axis64_t pkt = stream.read();
            const ap_uint<PLIO_WIDTH_BITS> payload =
                combine_payload_word(previous, pkt.data);
            buf[packet_base + word] = payload;
            previous = pkt.data;
        }
    }
}

void recv_packet4_group_to_pp64_uram(
    ap_uint<PLIO_WIDTH_BITS> buf[GROUP_FRAME_WORDS],
    hls::stream<axis64_t> &stream)
{
#pragma HLS INLINE off
    for (int packet = 0; packet < AIES_PER_GROUP; ++packet) {
#pragma HLS LOOP_TRIPCOUNT min=4 max=4
        const axis64_t header = stream.read();
        const int channel = get_packet_id(header) & 3;
        const int packet_base = channel * GROUP_PAYLOAD_WORDS;
        ap_uint<PLIO_WIDTH_BITS> previous = header.data;

        for (int word = 0; word < GROUP_PAYLOAD_WORDS; ++word) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1024 max=1024
            const axis64_t pkt = stream.read();
            const ap_uint<PLIO_WIDTH_BITS> payload =
                combine_payload_word(previous, pkt.data);
            buf[packet_base + word] = payload;
            previous = pkt.data;
        }
    }
}

void drain_two_groups_full_burst_pp64(
    ap_uint<512> *__restrict mem0,
    ap_uint<512> *__restrict mem1,
    ap_uint<PLIO_WIDTH_BITS> buf0[GROUP_FRAME_WORDS],
    ap_uint<PLIO_WIDTH_BITS> buf1[GROUP_FRAME_WORDS],
    int iter,
    int group0,
    int group1)
{
#pragma HLS INLINE off
    const int col0 = group0 >> 1;
    const int half0 = group0 & 1;
    const int write_base0 = iter * FULL_FRAME_DDR_WORDS +
                            col0 * COLUMN_DDR_WORDS +
                            half0 * GROUP_DDR_WORDS;

    const int col1 = group1 >> 1;
    const int half1 = group1 & 1;
    const int write_base1 = iter * FULL_FRAME_DDR_WORDS +
                            col1 * COLUMN_DDR_WORDS +
                            half1 * GROUP_DDR_WORDS;

    for (int ddr_word = 0; ddr_word < GROUP_DDR_WORDS; ++ddr_word) {
#pragma HLS LOOP_TRIPCOUNT min=512 max=512
        const int channel = ddr_word / GROUP_DDR_WORDS_PER_CHANNEL;
        const int channel_word =
            ddr_word - channel * GROUP_DDR_WORDS_PER_CHANNEL;
        const int read_base =
            channel * GROUP_PAYLOAD_WORDS +
            channel_word * PLIO_WORDS_PER_DDR_WORD;

        ap_uint<512> packed0 = 0;
        ap_uint<512> packed1 = 0;
        for (int lane = 0; lane < PLIO_WORDS_PER_DDR_WORD; ++lane) {
#pragma HLS PIPELINE II=1
            set_lane(packed0, lane, buf0[read_base + lane]);
            set_lane(packed1, lane, buf1[read_base + lane]);
        }

        mem0[write_base0 + ddr_word] = packed0;
        mem1[write_base1 + ddr_word] = packed1;
    }
}

void drain_two_groups_full_burst_pp64_bu(
    ap_uint<512> *__restrict mem0,
    ap_uint<512> *__restrict mem1,
    ap_uint<PLIO_WIDTH_BITS> buf0[GROUP_FRAME_WORDS],
    ap_uint<PLIO_WIDTH_BITS> buf1[GROUP_FRAME_WORDS],
    int iter,
    int group0,
    int group1)
{
#pragma HLS INLINE off
    const int col0 = group0 >> 1;
    const int half0 = group0 & 1;
    const int write_base0 = iter * FULL_FRAME_DDR_WORDS +
                            col0 * COLUMN_DDR_WORDS +
                            half0 * GROUP_DDR_WORDS;

    const int col1 = group1 >> 1;
    const int half1 = group1 & 1;
    const int write_base1 = iter * FULL_FRAME_DDR_WORDS +
                            col1 * COLUMN_DDR_WORDS +
                            half1 * GROUP_DDR_WORDS;

    for (int ddr_word = 0; ddr_word < GROUP_DDR_WORDS; ++ddr_word) {
#pragma HLS LOOP_TRIPCOUNT min=512 max=512
        const int channel = ddr_word / GROUP_DDR_WORDS_PER_CHANNEL;
        const int channel_word =
            ddr_word - channel * GROUP_DDR_WORDS_PER_CHANNEL;
        const int read_base =
            channel * GROUP_PAYLOAD_WORDS +
            channel_word * PLIO_WORDS_PER_DDR_WORD;

        ap_uint<512> packed0 = 0;
        ap_uint<512> packed1 = 0;
        for (int lane = 0; lane < PLIO_WORDS_PER_DDR_WORD; ++lane) {
#pragma HLS PIPELINE II=1
            set_lane(packed0, lane, buf0[read_base + lane]);
            set_lane(packed1, lane, buf1[read_base + lane]);
        }

        mem0[write_base0 + ddr_word] = packed0;
        mem1[write_base1 + ddr_word] = packed1;
    }
}

void write_groups_2port(
    ap_uint<512> *__restrict mem0,
    ap_uint<512> *__restrict mem1,
    ap_uint<PLIO_WIDTH_BITS> outbuf_bram[NUM_BRAM_OUTPUT_GROUPS][GROUP_FRAME_WORDS],
    ap_uint<PLIO_WIDTH_BITS> outbuf_uram[NUM_URAM_OUTPUT_GROUPS][GROUP_FRAME_WORDS],
    int iter)
{
#pragma HLS INLINE off
    for (int group = 0; group < NUM_BRAM_PAIRED_GROUPS; ++group) {
#pragma HLS LOOP_TRIPCOUNT min=14 max=14
        drain_two_groups_full_burst_pp64(
            mem0, mem1, outbuf_bram[group], outbuf_bram[group + NUM_OUTPUT_GROUPS / 2],
            iter, group, group + NUM_OUTPUT_GROUPS / 2);
    }
    for (int group = NUM_BRAM_PAIRED_GROUPS;
         group < NUM_OUTPUT_GROUPS / 2;
         ++group) {
#pragma HLS LOOP_TRIPCOUNT min=24 max=24
        drain_two_groups_full_burst_pp64_bu(
            mem0, mem1, outbuf_bram[group],
            outbuf_uram[group + NUM_OUTPUT_GROUPS / 2 - NUM_BRAM_OUTPUT_GROUPS],
            iter, group, group + NUM_OUTPUT_GROUPS / 2);
    }
}

#define UB_INPUT0_PARAM(col) hls::stream<axis64_t> &aie_in0_c##col,
#define UB_INPUT1_PARAM(col) hls::stream<axis64_t> &aie_in1_c##col,
#define UB_G0_OUTPUT_PARAM(col) hls::stream<axis64_t> &aie_out_g0_c##col,
#define UB_G1_OUTPUT_PARAM(col) hls::stream<axis64_t> &aie_out_g1_c##col,
#define UB_INPUT0_ARG(col) aie_in0_c##col,
#define UB_INPUT1_ARG(col) aie_in1_c##col,
#define UB_G0_OUTPUT_ARG(col) aie_out_g0_c##col,
#define UB_G1_OUTPUT_ARG(col) aie_out_g1_c##col,

#define UB_FOR_EACH_BRAM_COLUMN(M) \
    M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9) \
    M(10) M(11) M(12) M(13) M(14) M(15) M(16) M(17) M(18) M(19) \
    M(20) M(21) M(22) M(23) M(24) M(25)

#define UB_FOR_EACH_URAM_COLUMN(M) \
    M(26) M(27) M(28) M(29) M(30) M(31) M(32) M(33) M(34) M(35) M(36) M(37)

#define UB_RECV_BRAM_COLUMN(col) \
    recv_packet4_group_to_pp64(outbuf_bram[2 * (col)], aie_out_g0_c##col); \
    recv_packet4_group_to_pp64(outbuf_bram[2 * (col) + 1], aie_out_g1_c##col);

#define UB_RECV_URAM_COLUMN(col) \
    recv_packet4_group_to_pp64_uram(outbuf_uram[2 * ((col) - 26)], aie_out_g0_c##col); \
    recv_packet4_group_to_pp64_uram(outbuf_uram[2 * ((col) - 26) + 1], aie_out_g1_c##col);

void transfer_frame(
    const ap_uint<512> *__restrict in0,
    const ap_uint<512> *__restrict in1,
    ap_uint<PLIO_WIDTH_BITS> outbuf_bram[NUM_BRAM_OUTPUT_GROUPS][GROUP_FRAME_WORDS],
    ap_uint<PLIO_WIDTH_BITS> outbuf_uram[NUM_URAM_OUTPUT_GROUPS][GROUP_FRAME_WORDS],
    UB_FOR_EACH_COLUMN(UB_INPUT0_PARAM)
    UB_FOR_EACH_COLUMN(UB_INPUT1_PARAM)
    UB_FOR_EACH_COLUMN(UB_G0_OUTPUT_PARAM)
    UB_FOR_EACH_COLUMN(UB_G1_OUTPUT_PARAM)
    int iter)
{
#pragma HLS INLINE off
    hls::stream<ap_uint<PLIO_WIDTH_BITS>> in0_group_fifo[INPUT_BCAST_GROUPS];
    hls::stream<ap_uint<PLIO_WIDTH_BITS>> in1_group_fifo[INPUT_BCAST_GROUPS];
#pragma HLS STREAM variable=in0_group_fifo depth=UBENCH_IN_GROUP_FIFO_DEPTH
#pragma HLS STREAM variable=in1_group_fifo depth=UBENCH_IN_GROUP_FIFO_DEPTH
#pragma HLS ARRAY_PARTITION variable=in0_group_fifo complete dim=1
#pragma HLS ARRAY_PARTITION variable=in1_group_fifo complete dim=1
#pragma HLS BIND_STORAGE variable=in0_group_fifo type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=in1_group_fifo type=fifo impl=bram
#pragma HLS DATAFLOW
    read_unpack_broadcast_to_groups(in0, in0_group_fifo, iter);
    read_unpack_broadcast_to_groups(in1, in1_group_fifo, iter);

    broadcast_group8(in0_group_fifo[0], aie_in0_c0, aie_in0_c1,
        aie_in0_c2, aie_in0_c3, aie_in0_c4, aie_in0_c5, aie_in0_c6, aie_in0_c7);
    broadcast_group8(in0_group_fifo[1], aie_in0_c8, aie_in0_c9,
        aie_in0_c10, aie_in0_c11, aie_in0_c12, aie_in0_c13, aie_in0_c14, aie_in0_c15);
    broadcast_group8(in0_group_fifo[2], aie_in0_c16, aie_in0_c17,
        aie_in0_c18, aie_in0_c19, aie_in0_c20, aie_in0_c21, aie_in0_c22, aie_in0_c23);
    broadcast_group8(in0_group_fifo[3], aie_in0_c24, aie_in0_c25,
        aie_in0_c26, aie_in0_c27, aie_in0_c28, aie_in0_c29, aie_in0_c30, aie_in0_c31);
    broadcast_group6(in0_group_fifo[4], aie_in0_c32, aie_in0_c33,
        aie_in0_c34, aie_in0_c35, aie_in0_c36, aie_in0_c37);

    broadcast_group8(in1_group_fifo[0], aie_in1_c0, aie_in1_c1,
        aie_in1_c2, aie_in1_c3, aie_in1_c4, aie_in1_c5, aie_in1_c6, aie_in1_c7);
    broadcast_group8(in1_group_fifo[1], aie_in1_c8, aie_in1_c9,
        aie_in1_c10, aie_in1_c11, aie_in1_c12, aie_in1_c13, aie_in1_c14, aie_in1_c15);
    broadcast_group8(in1_group_fifo[2], aie_in1_c16, aie_in1_c17,
        aie_in1_c18, aie_in1_c19, aie_in1_c20, aie_in1_c21, aie_in1_c22, aie_in1_c23);
    broadcast_group8(in1_group_fifo[3], aie_in1_c24, aie_in1_c25,
        aie_in1_c26, aie_in1_c27, aie_in1_c28, aie_in1_c29, aie_in1_c30, aie_in1_c31);
    broadcast_group6(in1_group_fifo[4], aie_in1_c32, aie_in1_c33,
        aie_in1_c34, aie_in1_c35, aie_in1_c36, aie_in1_c37);

    UB_FOR_EACH_BRAM_COLUMN(UB_RECV_BRAM_COLUMN)
    UB_FOR_EACH_URAM_COLUMN(UB_RECV_URAM_COLUMN)
}

extern "C" void ubench_column_dma_loop(
    ap_uint<512> *__restrict in0,
    ap_uint<512> *__restrict in1,
    ap_uint<512> *__restrict out,
    ap_uint<512> *__restrict out1,
    UB_FOR_EACH_COLUMN(UB_INPUT0_PARAM)
    UB_FOR_EACH_COLUMN(UB_INPUT1_PARAM)
    UB_FOR_EACH_COLUMN(UB_G0_OUTPUT_PARAM)
    UB_FOR_EACH_COLUMN(UB_G1_OUTPUT_PARAM)
    int input_words,
    int output_words,
    int iterations)
{
#pragma HLS INTERFACE m_axi port=in0 offset=slave bundle=gmem0 depth=UBENCH_COSIM_INPUT_DDR_DEPTH max_read_burst_length=64 num_read_outstanding=16 latency=128
#pragma HLS INTERFACE m_axi port=in1 offset=slave bundle=gmem1 depth=UBENCH_COSIM_INPUT_DDR_DEPTH max_read_burst_length=64 num_read_outstanding=16 latency=128
#pragma HLS INTERFACE m_axi port=out offset=slave bundle=gmem2 depth=UBENCH_COSIM_OUTPUT_DDR_DEPTH max_write_burst_length=256 num_write_outstanding=32 latency=128
#pragma HLS INTERFACE m_axi port=out1 offset=slave bundle=gmem3 depth=UBENCH_COSIM_OUTPUT_DDR_DEPTH max_write_burst_length=256 num_write_outstanding=32 latency=128

#define UB_INPUT0_AXIS(col) UB_PRAGMA(HLS INTERFACE axis port=aie_in0_c##col)
#define UB_INPUT1_AXIS(col) UB_PRAGMA(HLS INTERFACE axis port=aie_in1_c##col)
#define UB_G0_OUTPUT_AXIS(col) UB_PRAGMA(HLS INTERFACE axis port=aie_out_g0_c##col)
#define UB_G1_OUTPUT_AXIS(col) UB_PRAGMA(HLS INTERFACE axis port=aie_out_g1_c##col)
    UB_FOR_EACH_COLUMN(UB_INPUT0_AXIS)
    UB_FOR_EACH_COLUMN(UB_INPUT1_AXIS)
    UB_FOR_EACH_COLUMN(UB_G0_OUTPUT_AXIS)
    UB_FOR_EACH_COLUMN(UB_G1_OUTPUT_AXIS)
#undef UB_INPUT0_AXIS
#undef UB_INPUT1_AXIS
#undef UB_G0_OUTPUT_AXIS
#undef UB_G1_OUTPUT_AXIS

#pragma HLS INTERFACE s_axilite port=in0 bundle=control
#pragma HLS INTERFACE s_axilite port=in1 bundle=control
#pragma HLS INTERFACE s_axilite port=out bundle=control
#pragma HLS INTERFACE s_axilite port=out1 bundle=control
#pragma HLS INTERFACE s_axilite port=input_words bundle=control
#pragma HLS INTERFACE s_axilite port=output_words bundle=control
#pragma HLS INTERFACE s_axilite port=iterations bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    if (input_words != INPUT_PLIO_WORDS ||
        output_words != AIES_PER_COLUMN * INPUT_PLIO_WORDS) {
        return;
    }

    ap_uint<PLIO_WIDTH_BITS> outbuf_bram[NUM_BRAM_OUTPUT_GROUPS][GROUP_FRAME_WORDS];
    ap_uint<PLIO_WIDTH_BITS> outbuf_uram[NUM_URAM_OUTPUT_GROUPS][GROUP_FRAME_WORDS];
#pragma HLS ARRAY_PARTITION variable=outbuf_bram complete dim=1
#pragma HLS ARRAY_PARTITION variable=outbuf_uram complete dim=1
#pragma HLS BIND_STORAGE variable=outbuf_bram type=ram_2p impl=bram latency=3
#pragma HLS BIND_STORAGE variable=outbuf_uram type=ram_2p impl=uram latency=3
#pragma HLS DEPENDENCE variable=outbuf_bram inter false
#pragma HLS DEPENDENCE variable=outbuf_uram inter false

    for (int iter = 0; iter < iterations; ++iter) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=1024
        transfer_frame(
            in0, in1, outbuf_bram, outbuf_uram,
            UB_FOR_EACH_COLUMN(UB_INPUT0_ARG)
            UB_FOR_EACH_COLUMN(UB_INPUT1_ARG)
            UB_FOR_EACH_COLUMN(UB_G0_OUTPUT_ARG)
            UB_FOR_EACH_COLUMN(UB_G1_OUTPUT_ARG)
            iter);
        write_groups_2port(out, out1, outbuf_bram, outbuf_uram, iter);
    }
}

#undef UB_INPUT0_PARAM
#undef UB_INPUT1_PARAM
#undef UB_G0_OUTPUT_PARAM
#undef UB_G1_OUTPUT_PARAM
#undef UB_INPUT0_ARG
#undef UB_INPUT1_ARG
#undef UB_G0_OUTPUT_ARG
#undef UB_G1_OUTPUT_ARG
#undef UB_RECV_BRAM_COLUMN
#undef UB_RECV_URAM_COLUMN
#undef UB_FOR_EACH_BRAM_COLUMN
#undef UB_FOR_EACH_URAM_COLUMN
#undef UB_PRAGMA
#undef UB_PRAGMA_IMPL
#undef UB_FOR_EACH_COLUMN
