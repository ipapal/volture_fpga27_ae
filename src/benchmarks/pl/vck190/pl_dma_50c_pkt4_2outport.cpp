// Full 400-AIE packet4 DMA, 64-bit output ping-pong dual-output-port version.
#include <ap_axi_sdata.h>
#include <ap_int.h>
#include <hls_stream.h>

constexpr int PLIO_WIDTH_BITS = 64;
constexpr int PACKET_HEADER_BITS = 32;
constexpr int PLIO_WORDS_PER_DDR_WORD = 512 / PLIO_WIDTH_BITS;
constexpr int PAYLOAD_BITS_IN_HEADER_WORD = PLIO_WIDTH_BITS - PACKET_HEADER_BITS;
constexpr int NUM_COLUMNS = 50;
constexpr int AIES_PER_COLUMN = 8;
constexpr int AIES_PER_GROUP = 4;
constexpr int GROUPS_PER_COLUMN = AIES_PER_COLUMN / AIES_PER_GROUP;
constexpr int NUM_OUTPUT_GROUPS = NUM_COLUMNS * GROUPS_PER_COLUMN;
constexpr int INPUT_PLIO_WORDS = 512;
constexpr int INPUT_DDR_WORDS = INPUT_PLIO_WORDS / PLIO_WORDS_PER_DDR_WORD;
constexpr int GROUP_PAYLOAD_WORDS = INPUT_PLIO_WORDS;
constexpr int GROUP_DDR_WORDS_PER_CHANNEL = GROUP_PAYLOAD_WORDS / PLIO_WORDS_PER_DDR_WORD;
constexpr int GROUP_DDR_WORDS = AIES_PER_GROUP * GROUP_DDR_WORDS_PER_CHANNEL;
constexpr int GROUP_FRAME_WORDS = AIES_PER_GROUP * GROUP_PAYLOAD_WORDS;
constexpr int COLUMN_DDR_WORDS = GROUPS_PER_COLUMN * GROUP_DDR_WORDS;
constexpr int FULL_FRAME_DDR_WORDS = NUM_COLUMNS * COLUMN_DDR_WORDS;
constexpr int INPUT_BCAST_GROUPS = (NUM_COLUMNS + 7) / 8;

#ifndef UBENCH_COSIM_INPUT_DDR_DEPTH
#define UBENCH_COSIM_INPUT_DDR_DEPTH 128
#endif

#ifndef UBENCH_COSIM_OUTPUT_DDR_DEPTH
#define UBENCH_COSIM_OUTPUT_DDR_DEPTH 102400
#endif

#ifndef UBENCH_IN_GROUP_FIFO_DEPTH
#define UBENCH_IN_GROUP_FIFO_DEPTH 64
#endif

using axis64_t = ap_axiu<PLIO_WIDTH_BITS, 0, 0, 0>;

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

    for (int i = 0; i < INPUT_PLIO_WORDS; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=512 max=512
        const int lane = i & (PLIO_WORDS_PER_DDR_WORD - 1);
        if (lane == 0) {
            ddr_word = mem[base + (i / PLIO_WORDS_PER_DDR_WORD)];
        }

        const ap_uint<PLIO_WIDTH_BITS> value =
            ddr_word((lane + 1) * PLIO_WIDTH_BITS - 1,
                     lane * PLIO_WIDTH_BITS);

        group_fifo[0].write(value);
        group_fifo[1].write(value);
        group_fifo[2].write(value);
        group_fifo[3].write(value);
        group_fifo[4].write(value);
        group_fifo[5].write(value);
        group_fifo[6].write(value);
    }
}

void broadcast_group8(
    hls::stream<ap_uint<PLIO_WIDTH_BITS>> &in,
    hls::stream<axis64_t> &out0,
    hls::stream<axis64_t> &out1,
    hls::stream<axis64_t> &out2,
    hls::stream<axis64_t> &out3,
    hls::stream<axis64_t> &out4,
    hls::stream<axis64_t> &out5,
    hls::stream<axis64_t> &out6,
    hls::stream<axis64_t> &out7)
{
#pragma HLS INLINE off
    for (int i = 0; i < INPUT_PLIO_WORDS; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=512 max=512
        const axis64_t pkt = make_axis64(in.read());
        out0.write(pkt);
        out1.write(pkt);
        out2.write(pkt);
        out3.write(pkt);
        out4.write(pkt);
        out5.write(pkt);
        out6.write(pkt);
        out7.write(pkt);
    }
}

void broadcast_group2(
    hls::stream<ap_uint<PLIO_WIDTH_BITS>> &in,
    hls::stream<axis64_t> &out0,
    hls::stream<axis64_t> &out1)
{
#pragma HLS INLINE off
    for (int i = 0; i < INPUT_PLIO_WORDS; i++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=512 max=512
        const axis64_t pkt = make_axis64(in.read());
        out0.write(pkt);
        out1.write(pkt);
    }
}

void recv_packet4_group_to_pp64(
    ap_uint<PLIO_WIDTH_BITS> buf[GROUP_FRAME_WORDS],
    hls::stream<axis64_t> &stream)
{
#pragma HLS INLINE off
    for (int packet = 0; packet < AIES_PER_GROUP; packet++) {
#pragma HLS LOOP_TRIPCOUNT min=4 max=4
        axis64_t header = stream.read();
        const int channel = get_packet_id(header) & 3;
        const int packet_base = channel * GROUP_PAYLOAD_WORDS;
        ap_uint<PLIO_WIDTH_BITS> previous = header.data;

        for (int word = 0; word < GROUP_PAYLOAD_WORDS; word++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=512 max=512
            axis64_t pkt = stream.read();
            const ap_uint<PLIO_WIDTH_BITS> payload_word =
                combine_payload_word(previous, pkt.data);
            buf[packet_base + word] = payload_word;
            previous = pkt.data;
        }
    }
}

void drain_one_group_packet_burst_pp64(
    ap_uint<512> *__restrict mem,
    ap_uint<PLIO_WIDTH_BITS> buf[GROUP_FRAME_WORDS],
    int iter,
    int group,
    int packet)
{
#pragma HLS INLINE off
    const int col = group >> 1;
    const int half = group & 1;
    const int group_base = iter * FULL_FRAME_DDR_WORDS +
                           col * COLUMN_DDR_WORDS +
                           half * GROUP_DDR_WORDS;
    const int read_base = packet * GROUP_PAYLOAD_WORDS;
    const int write_base = group_base + packet * GROUP_DDR_WORDS_PER_CHANNEL;

    for (int k = 0; k < GROUP_DDR_WORDS_PER_CHANNEL; k++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=64 max=64
        ap_uint<512> packed = 0;
        for (int lane = 0; lane < PLIO_WORDS_PER_DDR_WORD; lane++) {
#pragma HLS UNROLL
            set_lane(packed, lane, buf[read_base + k * PLIO_WORDS_PER_DDR_WORD + lane]);
        }
        mem[write_base + k] = packed;
    }
}

void drain_two_groups_packet_burst_pp64(
    ap_uint<512> *__restrict mem0,
    ap_uint<512> *__restrict mem1,
    ap_uint<PLIO_WIDTH_BITS> buf0[GROUP_FRAME_WORDS],
    ap_uint<PLIO_WIDTH_BITS> buf1[GROUP_FRAME_WORDS],
    int iter,
    int group0,
    int group1,
    int packet)
{
#pragma HLS INLINE off
    const int col0 = group0 >> 1;
    const int half0 = group0 & 1;
    const int group_base0 = iter * FULL_FRAME_DDR_WORDS +
                            col0 * COLUMN_DDR_WORDS +
                            half0 * GROUP_DDR_WORDS;
    const int write_base0 =
        group_base0 + packet * GROUP_DDR_WORDS_PER_CHANNEL;

    const int col1 = group1 >> 1;
    const int half1 = group1 & 1;
    const int group_base1 = iter * FULL_FRAME_DDR_WORDS +
                            col1 * COLUMN_DDR_WORDS +
                            half1 * GROUP_DDR_WORDS;
    const int write_base1 =
        group_base1 + packet * GROUP_DDR_WORDS_PER_CHANNEL;

    const int read_base = packet * GROUP_PAYLOAD_WORDS;

    for (int k = 0; k < GROUP_DDR_WORDS_PER_CHANNEL; k++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=64 max=64
        ap_uint<512> packed0 = 0;
        ap_uint<512> packed1 = 0;
        for (int lane = 0; lane < PLIO_WORDS_PER_DDR_WORD; lane++) {
#pragma HLS UNROLL
            const int read_index =
                read_base + k * PLIO_WORDS_PER_DDR_WORD + lane;
            set_lane(packed0, lane, buf0[read_index]);
            set_lane(packed1, lane, buf1[read_index]);
        }
        mem0[write_base0 + k] = packed0;
        mem1[write_base1 + k] = packed1;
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

    for (int ddr_word = 0; ddr_word < GROUP_DDR_WORDS; ddr_word++) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=256 max=256
        const int channel = ddr_word / GROUP_DDR_WORDS_PER_CHANNEL;
        const int channel_word = ddr_word - channel * GROUP_DDR_WORDS_PER_CHANNEL;
        const int read_base =
            channel * GROUP_PAYLOAD_WORDS +
            channel_word * PLIO_WORDS_PER_DDR_WORD;

        ap_uint<512> packed0 = 0;
        ap_uint<512> packed1 = 0;
        for (int lane = 0; lane < PLIO_WORDS_PER_DDR_WORD; lane++) {
#pragma HLS UNROLL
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
    ap_uint<PLIO_WIDTH_BITS> outbuf[NUM_OUTPUT_GROUPS][GROUP_FRAME_WORDS],
    int iter)
{
#pragma HLS INLINE off
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[0], outbuf[50], iter, 0, 50);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[1], outbuf[51], iter, 1, 51);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[2], outbuf[52], iter, 2, 52);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[3], outbuf[53], iter, 3, 53);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[4], outbuf[54], iter, 4, 54);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[5], outbuf[55], iter, 5, 55);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[6], outbuf[56], iter, 6, 56);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[7], outbuf[57], iter, 7, 57);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[8], outbuf[58], iter, 8, 58);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[9], outbuf[59], iter, 9, 59);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[10], outbuf[60], iter, 10, 60);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[11], outbuf[61], iter, 11, 61);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[12], outbuf[62], iter, 12, 62);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[13], outbuf[63], iter, 13, 63);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[14], outbuf[64], iter, 14, 64);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[15], outbuf[65], iter, 15, 65);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[16], outbuf[66], iter, 16, 66);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[17], outbuf[67], iter, 17, 67);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[18], outbuf[68], iter, 18, 68);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[19], outbuf[69], iter, 19, 69);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[20], outbuf[70], iter, 20, 70);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[21], outbuf[71], iter, 21, 71);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[22], outbuf[72], iter, 22, 72);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[23], outbuf[73], iter, 23, 73);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[24], outbuf[74], iter, 24, 74);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[25], outbuf[75], iter, 25, 75);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[26], outbuf[76], iter, 26, 76);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[27], outbuf[77], iter, 27, 77);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[28], outbuf[78], iter, 28, 78);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[29], outbuf[79], iter, 29, 79);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[30], outbuf[80], iter, 30, 80);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[31], outbuf[81], iter, 31, 81);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[32], outbuf[82], iter, 32, 82);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[33], outbuf[83], iter, 33, 83);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[34], outbuf[84], iter, 34, 84);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[35], outbuf[85], iter, 35, 85);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[36], outbuf[86], iter, 36, 86);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[37], outbuf[87], iter, 37, 87);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[38], outbuf[88], iter, 38, 88);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[39], outbuf[89], iter, 39, 89);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[40], outbuf[90], iter, 40, 90);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[41], outbuf[91], iter, 41, 91);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[42], outbuf[92], iter, 42, 92);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[43], outbuf[93], iter, 43, 93);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[44], outbuf[94], iter, 44, 94);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[45], outbuf[95], iter, 45, 95);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[46], outbuf[96], iter, 46, 96);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[47], outbuf[97], iter, 47, 97);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[48], outbuf[98], iter, 48, 98);
    drain_two_groups_full_burst_pp64(mem0, mem1, outbuf[49], outbuf[99], iter, 49, 99);
}

void write_groups_0_49(
    ap_uint<512> *__restrict mem0,
    ap_uint<PLIO_WIDTH_BITS> outbuf[NUM_OUTPUT_GROUPS][GROUP_FRAME_WORDS],
    int iter)
{
#pragma HLS INLINE off
    for (int packet_round = 0; packet_round < AIES_PER_GROUP; packet_round++) {
#pragma HLS LOOP_TRIPCOUNT min=4 max=4
        drain_one_group_packet_burst_pp64(mem0, outbuf[0], iter, 0, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[1], iter, 1, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[2], iter, 2, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[3], iter, 3, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[4], iter, 4, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[5], iter, 5, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[6], iter, 6, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[7], iter, 7, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[8], iter, 8, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[9], iter, 9, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[10], iter, 10, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[11], iter, 11, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[12], iter, 12, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[13], iter, 13, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[14], iter, 14, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[15], iter, 15, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[16], iter, 16, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[17], iter, 17, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[18], iter, 18, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[19], iter, 19, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[20], iter, 20, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[21], iter, 21, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[22], iter, 22, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[23], iter, 23, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[24], iter, 24, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[25], iter, 25, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[26], iter, 26, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[27], iter, 27, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[28], iter, 28, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[29], iter, 29, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[30], iter, 30, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[31], iter, 31, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[32], iter, 32, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[33], iter, 33, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[34], iter, 34, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[35], iter, 35, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[36], iter, 36, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[37], iter, 37, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[38], iter, 38, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[39], iter, 39, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[40], iter, 40, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[41], iter, 41, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[42], iter, 42, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[43], iter, 43, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[44], iter, 44, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[45], iter, 45, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[46], iter, 46, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[47], iter, 47, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[48], iter, 48, packet_round);
        drain_one_group_packet_burst_pp64(mem0, outbuf[49], iter, 49, packet_round);
    }
}

void write_groups_50_99(
    ap_uint<512> *__restrict mem1,
    ap_uint<PLIO_WIDTH_BITS> outbuf[NUM_OUTPUT_GROUPS][GROUP_FRAME_WORDS],
    int iter)
{
#pragma HLS INLINE off
    for (int packet_round = 0; packet_round < AIES_PER_GROUP; packet_round++) {
#pragma HLS LOOP_TRIPCOUNT min=4 max=4
        drain_one_group_packet_burst_pp64(mem1, outbuf[50], iter, 50, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[51], iter, 51, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[52], iter, 52, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[53], iter, 53, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[54], iter, 54, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[55], iter, 55, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[56], iter, 56, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[57], iter, 57, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[58], iter, 58, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[59], iter, 59, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[60], iter, 60, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[61], iter, 61, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[62], iter, 62, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[63], iter, 63, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[64], iter, 64, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[65], iter, 65, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[66], iter, 66, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[67], iter, 67, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[68], iter, 68, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[69], iter, 69, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[70], iter, 70, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[71], iter, 71, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[72], iter, 72, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[73], iter, 73, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[74], iter, 74, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[75], iter, 75, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[76], iter, 76, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[77], iter, 77, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[78], iter, 78, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[79], iter, 79, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[80], iter, 80, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[81], iter, 81, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[82], iter, 82, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[83], iter, 83, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[84], iter, 84, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[85], iter, 85, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[86], iter, 86, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[87], iter, 87, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[88], iter, 88, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[89], iter, 89, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[90], iter, 90, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[91], iter, 91, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[92], iter, 92, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[93], iter, 93, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[94], iter, 94, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[95], iter, 95, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[96], iter, 96, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[97], iter, 97, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[98], iter, 98, packet_round);
        drain_one_group_packet_burst_pp64(mem1, outbuf[99], iter, 99, packet_round);
    }
}

extern "C" {

void ubench_column_dma_loop(
    ap_uint<512> *__restrict in0,
    ap_uint<512> *__restrict in1,
    ap_uint<512> *__restrict out,
    ap_uint<512> *__restrict out1,
    hls::stream<axis64_t> &aie_in0_c0,
    hls::stream<axis64_t> &aie_in0_c1,
    hls::stream<axis64_t> &aie_in0_c2,
    hls::stream<axis64_t> &aie_in0_c3,
    hls::stream<axis64_t> &aie_in0_c4,
    hls::stream<axis64_t> &aie_in0_c5,
    hls::stream<axis64_t> &aie_in0_c6,
    hls::stream<axis64_t> &aie_in0_c7,
    hls::stream<axis64_t> &aie_in0_c8,
    hls::stream<axis64_t> &aie_in0_c9,
    hls::stream<axis64_t> &aie_in0_c10,
    hls::stream<axis64_t> &aie_in0_c11,
    hls::stream<axis64_t> &aie_in0_c12,
    hls::stream<axis64_t> &aie_in0_c13,
    hls::stream<axis64_t> &aie_in0_c14,
    hls::stream<axis64_t> &aie_in0_c15,
    hls::stream<axis64_t> &aie_in0_c16,
    hls::stream<axis64_t> &aie_in0_c17,
    hls::stream<axis64_t> &aie_in0_c18,
    hls::stream<axis64_t> &aie_in0_c19,
    hls::stream<axis64_t> &aie_in0_c20,
    hls::stream<axis64_t> &aie_in0_c21,
    hls::stream<axis64_t> &aie_in0_c22,
    hls::stream<axis64_t> &aie_in0_c23,
    hls::stream<axis64_t> &aie_in0_c24,
    hls::stream<axis64_t> &aie_in0_c25,
    hls::stream<axis64_t> &aie_in0_c26,
    hls::stream<axis64_t> &aie_in0_c27,
    hls::stream<axis64_t> &aie_in0_c28,
    hls::stream<axis64_t> &aie_in0_c29,
    hls::stream<axis64_t> &aie_in0_c30,
    hls::stream<axis64_t> &aie_in0_c31,
    hls::stream<axis64_t> &aie_in0_c32,
    hls::stream<axis64_t> &aie_in0_c33,
    hls::stream<axis64_t> &aie_in0_c34,
    hls::stream<axis64_t> &aie_in0_c35,
    hls::stream<axis64_t> &aie_in0_c36,
    hls::stream<axis64_t> &aie_in0_c37,
    hls::stream<axis64_t> &aie_in0_c38,
    hls::stream<axis64_t> &aie_in0_c39,
    hls::stream<axis64_t> &aie_in0_c40,
    hls::stream<axis64_t> &aie_in0_c41,
    hls::stream<axis64_t> &aie_in0_c42,
    hls::stream<axis64_t> &aie_in0_c43,
    hls::stream<axis64_t> &aie_in0_c44,
    hls::stream<axis64_t> &aie_in0_c45,
    hls::stream<axis64_t> &aie_in0_c46,
    hls::stream<axis64_t> &aie_in0_c47,
    hls::stream<axis64_t> &aie_in0_c48,
    hls::stream<axis64_t> &aie_in0_c49,
    hls::stream<axis64_t> &aie_in1_c0,
    hls::stream<axis64_t> &aie_in1_c1,
    hls::stream<axis64_t> &aie_in1_c2,
    hls::stream<axis64_t> &aie_in1_c3,
    hls::stream<axis64_t> &aie_in1_c4,
    hls::stream<axis64_t> &aie_in1_c5,
    hls::stream<axis64_t> &aie_in1_c6,
    hls::stream<axis64_t> &aie_in1_c7,
    hls::stream<axis64_t> &aie_in1_c8,
    hls::stream<axis64_t> &aie_in1_c9,
    hls::stream<axis64_t> &aie_in1_c10,
    hls::stream<axis64_t> &aie_in1_c11,
    hls::stream<axis64_t> &aie_in1_c12,
    hls::stream<axis64_t> &aie_in1_c13,
    hls::stream<axis64_t> &aie_in1_c14,
    hls::stream<axis64_t> &aie_in1_c15,
    hls::stream<axis64_t> &aie_in1_c16,
    hls::stream<axis64_t> &aie_in1_c17,
    hls::stream<axis64_t> &aie_in1_c18,
    hls::stream<axis64_t> &aie_in1_c19,
    hls::stream<axis64_t> &aie_in1_c20,
    hls::stream<axis64_t> &aie_in1_c21,
    hls::stream<axis64_t> &aie_in1_c22,
    hls::stream<axis64_t> &aie_in1_c23,
    hls::stream<axis64_t> &aie_in1_c24,
    hls::stream<axis64_t> &aie_in1_c25,
    hls::stream<axis64_t> &aie_in1_c26,
    hls::stream<axis64_t> &aie_in1_c27,
    hls::stream<axis64_t> &aie_in1_c28,
    hls::stream<axis64_t> &aie_in1_c29,
    hls::stream<axis64_t> &aie_in1_c30,
    hls::stream<axis64_t> &aie_in1_c31,
    hls::stream<axis64_t> &aie_in1_c32,
    hls::stream<axis64_t> &aie_in1_c33,
    hls::stream<axis64_t> &aie_in1_c34,
    hls::stream<axis64_t> &aie_in1_c35,
    hls::stream<axis64_t> &aie_in1_c36,
    hls::stream<axis64_t> &aie_in1_c37,
    hls::stream<axis64_t> &aie_in1_c38,
    hls::stream<axis64_t> &aie_in1_c39,
    hls::stream<axis64_t> &aie_in1_c40,
    hls::stream<axis64_t> &aie_in1_c41,
    hls::stream<axis64_t> &aie_in1_c42,
    hls::stream<axis64_t> &aie_in1_c43,
    hls::stream<axis64_t> &aie_in1_c44,
    hls::stream<axis64_t> &aie_in1_c45,
    hls::stream<axis64_t> &aie_in1_c46,
    hls::stream<axis64_t> &aie_in1_c47,
    hls::stream<axis64_t> &aie_in1_c48,
    hls::stream<axis64_t> &aie_in1_c49,
    hls::stream<axis64_t> &aie_out_c0_g0,
    hls::stream<axis64_t> &aie_out_c0_g1,
    hls::stream<axis64_t> &aie_out_c1_g0,
    hls::stream<axis64_t> &aie_out_c1_g1,
    hls::stream<axis64_t> &aie_out_c2_g0,
    hls::stream<axis64_t> &aie_out_c2_g1,
    hls::stream<axis64_t> &aie_out_c3_g0,
    hls::stream<axis64_t> &aie_out_c3_g1,
    hls::stream<axis64_t> &aie_out_c4_g0,
    hls::stream<axis64_t> &aie_out_c4_g1,
    hls::stream<axis64_t> &aie_out_c5_g0,
    hls::stream<axis64_t> &aie_out_c5_g1,
    hls::stream<axis64_t> &aie_out_c6_g0,
    hls::stream<axis64_t> &aie_out_c6_g1,
    hls::stream<axis64_t> &aie_out_c7_g0,
    hls::stream<axis64_t> &aie_out_c7_g1,
    hls::stream<axis64_t> &aie_out_c8_g0,
    hls::stream<axis64_t> &aie_out_c8_g1,
    hls::stream<axis64_t> &aie_out_c9_g0,
    hls::stream<axis64_t> &aie_out_c9_g1,
    hls::stream<axis64_t> &aie_out_c10_g0,
    hls::stream<axis64_t> &aie_out_c10_g1,
    hls::stream<axis64_t> &aie_out_c11_g0,
    hls::stream<axis64_t> &aie_out_c11_g1,
    hls::stream<axis64_t> &aie_out_c12_g0,
    hls::stream<axis64_t> &aie_out_c12_g1,
    hls::stream<axis64_t> &aie_out_c13_g0,
    hls::stream<axis64_t> &aie_out_c13_g1,
    hls::stream<axis64_t> &aie_out_c14_g0,
    hls::stream<axis64_t> &aie_out_c14_g1,
    hls::stream<axis64_t> &aie_out_c15_g0,
    hls::stream<axis64_t> &aie_out_c15_g1,
    hls::stream<axis64_t> &aie_out_c16_g0,
    hls::stream<axis64_t> &aie_out_c16_g1,
    hls::stream<axis64_t> &aie_out_c17_g0,
    hls::stream<axis64_t> &aie_out_c17_g1,
    hls::stream<axis64_t> &aie_out_c18_g0,
    hls::stream<axis64_t> &aie_out_c18_g1,
    hls::stream<axis64_t> &aie_out_c19_g0,
    hls::stream<axis64_t> &aie_out_c19_g1,
    hls::stream<axis64_t> &aie_out_c20_g0,
    hls::stream<axis64_t> &aie_out_c20_g1,
    hls::stream<axis64_t> &aie_out_c21_g0,
    hls::stream<axis64_t> &aie_out_c21_g1,
    hls::stream<axis64_t> &aie_out_c22_g0,
    hls::stream<axis64_t> &aie_out_c22_g1,
    hls::stream<axis64_t> &aie_out_c23_g0,
    hls::stream<axis64_t> &aie_out_c23_g1,
    hls::stream<axis64_t> &aie_out_c24_g0,
    hls::stream<axis64_t> &aie_out_c24_g1,
    hls::stream<axis64_t> &aie_out_c25_g0,
    hls::stream<axis64_t> &aie_out_c25_g1,
    hls::stream<axis64_t> &aie_out_c26_g0,
    hls::stream<axis64_t> &aie_out_c26_g1,
    hls::stream<axis64_t> &aie_out_c27_g0,
    hls::stream<axis64_t> &aie_out_c27_g1,
    hls::stream<axis64_t> &aie_out_c28_g0,
    hls::stream<axis64_t> &aie_out_c28_g1,
    hls::stream<axis64_t> &aie_out_c29_g0,
    hls::stream<axis64_t> &aie_out_c29_g1,
    hls::stream<axis64_t> &aie_out_c30_g0,
    hls::stream<axis64_t> &aie_out_c30_g1,
    hls::stream<axis64_t> &aie_out_c31_g0,
    hls::stream<axis64_t> &aie_out_c31_g1,
    hls::stream<axis64_t> &aie_out_c32_g0,
    hls::stream<axis64_t> &aie_out_c32_g1,
    hls::stream<axis64_t> &aie_out_c33_g0,
    hls::stream<axis64_t> &aie_out_c33_g1,
    hls::stream<axis64_t> &aie_out_c34_g0,
    hls::stream<axis64_t> &aie_out_c34_g1,
    hls::stream<axis64_t> &aie_out_c35_g0,
    hls::stream<axis64_t> &aie_out_c35_g1,
    hls::stream<axis64_t> &aie_out_c36_g0,
    hls::stream<axis64_t> &aie_out_c36_g1,
    hls::stream<axis64_t> &aie_out_c37_g0,
    hls::stream<axis64_t> &aie_out_c37_g1,
    hls::stream<axis64_t> &aie_out_c38_g0,
    hls::stream<axis64_t> &aie_out_c38_g1,
    hls::stream<axis64_t> &aie_out_c39_g0,
    hls::stream<axis64_t> &aie_out_c39_g1,
    hls::stream<axis64_t> &aie_out_c40_g0,
    hls::stream<axis64_t> &aie_out_c40_g1,
    hls::stream<axis64_t> &aie_out_c41_g0,
    hls::stream<axis64_t> &aie_out_c41_g1,
    hls::stream<axis64_t> &aie_out_c42_g0,
    hls::stream<axis64_t> &aie_out_c42_g1,
    hls::stream<axis64_t> &aie_out_c43_g0,
    hls::stream<axis64_t> &aie_out_c43_g1,
    hls::stream<axis64_t> &aie_out_c44_g0,
    hls::stream<axis64_t> &aie_out_c44_g1,
    hls::stream<axis64_t> &aie_out_c45_g0,
    hls::stream<axis64_t> &aie_out_c45_g1,
    hls::stream<axis64_t> &aie_out_c46_g0,
    hls::stream<axis64_t> &aie_out_c46_g1,
    hls::stream<axis64_t> &aie_out_c47_g0,
    hls::stream<axis64_t> &aie_out_c47_g1,
    hls::stream<axis64_t> &aie_out_c48_g0,
    hls::stream<axis64_t> &aie_out_c48_g1,
    hls::stream<axis64_t> &aie_out_c49_g0,
    hls::stream<axis64_t> &aie_out_c49_g1,
    int input_words,
    int output_words,
    int iterations)
{
#pragma HLS INTERFACE m_axi port=in0 offset=slave bundle=gmem0 depth=UBENCH_COSIM_INPUT_DDR_DEPTH max_read_burst_length=64 num_read_outstanding=16 latency=128
#pragma HLS INTERFACE m_axi port=in1 offset=slave bundle=gmem1 depth=UBENCH_COSIM_INPUT_DDR_DEPTH max_read_burst_length=64 num_read_outstanding=16 latency=128
#pragma HLS INTERFACE m_axi port=out offset=slave bundle=gmem2 depth=UBENCH_COSIM_OUTPUT_DDR_DEPTH max_write_burst_length=256 num_write_outstanding=32 latency=128
#pragma HLS INTERFACE m_axi port=out1 offset=slave bundle=gmem3 depth=UBENCH_COSIM_OUTPUT_DDR_DEPTH max_write_burst_length=256 num_write_outstanding=32 latency=128

#pragma HLS INTERFACE axis port=aie_in0_c0
#pragma HLS INTERFACE axis port=aie_in0_c1
#pragma HLS INTERFACE axis port=aie_in0_c2
#pragma HLS INTERFACE axis port=aie_in0_c3
#pragma HLS INTERFACE axis port=aie_in0_c4
#pragma HLS INTERFACE axis port=aie_in0_c5
#pragma HLS INTERFACE axis port=aie_in0_c6
#pragma HLS INTERFACE axis port=aie_in0_c7
#pragma HLS INTERFACE axis port=aie_in0_c8
#pragma HLS INTERFACE axis port=aie_in0_c9
#pragma HLS INTERFACE axis port=aie_in0_c10
#pragma HLS INTERFACE axis port=aie_in0_c11
#pragma HLS INTERFACE axis port=aie_in0_c12
#pragma HLS INTERFACE axis port=aie_in0_c13
#pragma HLS INTERFACE axis port=aie_in0_c14
#pragma HLS INTERFACE axis port=aie_in0_c15
#pragma HLS INTERFACE axis port=aie_in0_c16
#pragma HLS INTERFACE axis port=aie_in0_c17
#pragma HLS INTERFACE axis port=aie_in0_c18
#pragma HLS INTERFACE axis port=aie_in0_c19
#pragma HLS INTERFACE axis port=aie_in0_c20
#pragma HLS INTERFACE axis port=aie_in0_c21
#pragma HLS INTERFACE axis port=aie_in0_c22
#pragma HLS INTERFACE axis port=aie_in0_c23
#pragma HLS INTERFACE axis port=aie_in0_c24
#pragma HLS INTERFACE axis port=aie_in0_c25
#pragma HLS INTERFACE axis port=aie_in0_c26
#pragma HLS INTERFACE axis port=aie_in0_c27
#pragma HLS INTERFACE axis port=aie_in0_c28
#pragma HLS INTERFACE axis port=aie_in0_c29
#pragma HLS INTERFACE axis port=aie_in0_c30
#pragma HLS INTERFACE axis port=aie_in0_c31
#pragma HLS INTERFACE axis port=aie_in0_c32
#pragma HLS INTERFACE axis port=aie_in0_c33
#pragma HLS INTERFACE axis port=aie_in0_c34
#pragma HLS INTERFACE axis port=aie_in0_c35
#pragma HLS INTERFACE axis port=aie_in0_c36
#pragma HLS INTERFACE axis port=aie_in0_c37
#pragma HLS INTERFACE axis port=aie_in0_c38
#pragma HLS INTERFACE axis port=aie_in0_c39
#pragma HLS INTERFACE axis port=aie_in0_c40
#pragma HLS INTERFACE axis port=aie_in0_c41
#pragma HLS INTERFACE axis port=aie_in0_c42
#pragma HLS INTERFACE axis port=aie_in0_c43
#pragma HLS INTERFACE axis port=aie_in0_c44
#pragma HLS INTERFACE axis port=aie_in0_c45
#pragma HLS INTERFACE axis port=aie_in0_c46
#pragma HLS INTERFACE axis port=aie_in0_c47
#pragma HLS INTERFACE axis port=aie_in0_c48
#pragma HLS INTERFACE axis port=aie_in0_c49
#pragma HLS INTERFACE axis port=aie_in1_c0
#pragma HLS INTERFACE axis port=aie_in1_c1
#pragma HLS INTERFACE axis port=aie_in1_c2
#pragma HLS INTERFACE axis port=aie_in1_c3
#pragma HLS INTERFACE axis port=aie_in1_c4
#pragma HLS INTERFACE axis port=aie_in1_c5
#pragma HLS INTERFACE axis port=aie_in1_c6
#pragma HLS INTERFACE axis port=aie_in1_c7
#pragma HLS INTERFACE axis port=aie_in1_c8
#pragma HLS INTERFACE axis port=aie_in1_c9
#pragma HLS INTERFACE axis port=aie_in1_c10
#pragma HLS INTERFACE axis port=aie_in1_c11
#pragma HLS INTERFACE axis port=aie_in1_c12
#pragma HLS INTERFACE axis port=aie_in1_c13
#pragma HLS INTERFACE axis port=aie_in1_c14
#pragma HLS INTERFACE axis port=aie_in1_c15
#pragma HLS INTERFACE axis port=aie_in1_c16
#pragma HLS INTERFACE axis port=aie_in1_c17
#pragma HLS INTERFACE axis port=aie_in1_c18
#pragma HLS INTERFACE axis port=aie_in1_c19
#pragma HLS INTERFACE axis port=aie_in1_c20
#pragma HLS INTERFACE axis port=aie_in1_c21
#pragma HLS INTERFACE axis port=aie_in1_c22
#pragma HLS INTERFACE axis port=aie_in1_c23
#pragma HLS INTERFACE axis port=aie_in1_c24
#pragma HLS INTERFACE axis port=aie_in1_c25
#pragma HLS INTERFACE axis port=aie_in1_c26
#pragma HLS INTERFACE axis port=aie_in1_c27
#pragma HLS INTERFACE axis port=aie_in1_c28
#pragma HLS INTERFACE axis port=aie_in1_c29
#pragma HLS INTERFACE axis port=aie_in1_c30
#pragma HLS INTERFACE axis port=aie_in1_c31
#pragma HLS INTERFACE axis port=aie_in1_c32
#pragma HLS INTERFACE axis port=aie_in1_c33
#pragma HLS INTERFACE axis port=aie_in1_c34
#pragma HLS INTERFACE axis port=aie_in1_c35
#pragma HLS INTERFACE axis port=aie_in1_c36
#pragma HLS INTERFACE axis port=aie_in1_c37
#pragma HLS INTERFACE axis port=aie_in1_c38
#pragma HLS INTERFACE axis port=aie_in1_c39
#pragma HLS INTERFACE axis port=aie_in1_c40
#pragma HLS INTERFACE axis port=aie_in1_c41
#pragma HLS INTERFACE axis port=aie_in1_c42
#pragma HLS INTERFACE axis port=aie_in1_c43
#pragma HLS INTERFACE axis port=aie_in1_c44
#pragma HLS INTERFACE axis port=aie_in1_c45
#pragma HLS INTERFACE axis port=aie_in1_c46
#pragma HLS INTERFACE axis port=aie_in1_c47
#pragma HLS INTERFACE axis port=aie_in1_c48
#pragma HLS INTERFACE axis port=aie_in1_c49
#pragma HLS INTERFACE axis port=aie_out_c0_g0
#pragma HLS INTERFACE axis port=aie_out_c0_g1
#pragma HLS INTERFACE axis port=aie_out_c1_g0
#pragma HLS INTERFACE axis port=aie_out_c1_g1
#pragma HLS INTERFACE axis port=aie_out_c2_g0
#pragma HLS INTERFACE axis port=aie_out_c2_g1
#pragma HLS INTERFACE axis port=aie_out_c3_g0
#pragma HLS INTERFACE axis port=aie_out_c3_g1
#pragma HLS INTERFACE axis port=aie_out_c4_g0
#pragma HLS INTERFACE axis port=aie_out_c4_g1
#pragma HLS INTERFACE axis port=aie_out_c5_g0
#pragma HLS INTERFACE axis port=aie_out_c5_g1
#pragma HLS INTERFACE axis port=aie_out_c6_g0
#pragma HLS INTERFACE axis port=aie_out_c6_g1
#pragma HLS INTERFACE axis port=aie_out_c7_g0
#pragma HLS INTERFACE axis port=aie_out_c7_g1
#pragma HLS INTERFACE axis port=aie_out_c8_g0
#pragma HLS INTERFACE axis port=aie_out_c8_g1
#pragma HLS INTERFACE axis port=aie_out_c9_g0
#pragma HLS INTERFACE axis port=aie_out_c9_g1
#pragma HLS INTERFACE axis port=aie_out_c10_g0
#pragma HLS INTERFACE axis port=aie_out_c10_g1
#pragma HLS INTERFACE axis port=aie_out_c11_g0
#pragma HLS INTERFACE axis port=aie_out_c11_g1
#pragma HLS INTERFACE axis port=aie_out_c12_g0
#pragma HLS INTERFACE axis port=aie_out_c12_g1
#pragma HLS INTERFACE axis port=aie_out_c13_g0
#pragma HLS INTERFACE axis port=aie_out_c13_g1
#pragma HLS INTERFACE axis port=aie_out_c14_g0
#pragma HLS INTERFACE axis port=aie_out_c14_g1
#pragma HLS INTERFACE axis port=aie_out_c15_g0
#pragma HLS INTERFACE axis port=aie_out_c15_g1
#pragma HLS INTERFACE axis port=aie_out_c16_g0
#pragma HLS INTERFACE axis port=aie_out_c16_g1
#pragma HLS INTERFACE axis port=aie_out_c17_g0
#pragma HLS INTERFACE axis port=aie_out_c17_g1
#pragma HLS INTERFACE axis port=aie_out_c18_g0
#pragma HLS INTERFACE axis port=aie_out_c18_g1
#pragma HLS INTERFACE axis port=aie_out_c19_g0
#pragma HLS INTERFACE axis port=aie_out_c19_g1
#pragma HLS INTERFACE axis port=aie_out_c20_g0
#pragma HLS INTERFACE axis port=aie_out_c20_g1
#pragma HLS INTERFACE axis port=aie_out_c21_g0
#pragma HLS INTERFACE axis port=aie_out_c21_g1
#pragma HLS INTERFACE axis port=aie_out_c22_g0
#pragma HLS INTERFACE axis port=aie_out_c22_g1
#pragma HLS INTERFACE axis port=aie_out_c23_g0
#pragma HLS INTERFACE axis port=aie_out_c23_g1
#pragma HLS INTERFACE axis port=aie_out_c24_g0
#pragma HLS INTERFACE axis port=aie_out_c24_g1
#pragma HLS INTERFACE axis port=aie_out_c25_g0
#pragma HLS INTERFACE axis port=aie_out_c25_g1
#pragma HLS INTERFACE axis port=aie_out_c26_g0
#pragma HLS INTERFACE axis port=aie_out_c26_g1
#pragma HLS INTERFACE axis port=aie_out_c27_g0
#pragma HLS INTERFACE axis port=aie_out_c27_g1
#pragma HLS INTERFACE axis port=aie_out_c28_g0
#pragma HLS INTERFACE axis port=aie_out_c28_g1
#pragma HLS INTERFACE axis port=aie_out_c29_g0
#pragma HLS INTERFACE axis port=aie_out_c29_g1
#pragma HLS INTERFACE axis port=aie_out_c30_g0
#pragma HLS INTERFACE axis port=aie_out_c30_g1
#pragma HLS INTERFACE axis port=aie_out_c31_g0
#pragma HLS INTERFACE axis port=aie_out_c31_g1
#pragma HLS INTERFACE axis port=aie_out_c32_g0
#pragma HLS INTERFACE axis port=aie_out_c32_g1
#pragma HLS INTERFACE axis port=aie_out_c33_g0
#pragma HLS INTERFACE axis port=aie_out_c33_g1
#pragma HLS INTERFACE axis port=aie_out_c34_g0
#pragma HLS INTERFACE axis port=aie_out_c34_g1
#pragma HLS INTERFACE axis port=aie_out_c35_g0
#pragma HLS INTERFACE axis port=aie_out_c35_g1
#pragma HLS INTERFACE axis port=aie_out_c36_g0
#pragma HLS INTERFACE axis port=aie_out_c36_g1
#pragma HLS INTERFACE axis port=aie_out_c37_g0
#pragma HLS INTERFACE axis port=aie_out_c37_g1
#pragma HLS INTERFACE axis port=aie_out_c38_g0
#pragma HLS INTERFACE axis port=aie_out_c38_g1
#pragma HLS INTERFACE axis port=aie_out_c39_g0
#pragma HLS INTERFACE axis port=aie_out_c39_g1
#pragma HLS INTERFACE axis port=aie_out_c40_g0
#pragma HLS INTERFACE axis port=aie_out_c40_g1
#pragma HLS INTERFACE axis port=aie_out_c41_g0
#pragma HLS INTERFACE axis port=aie_out_c41_g1
#pragma HLS INTERFACE axis port=aie_out_c42_g0
#pragma HLS INTERFACE axis port=aie_out_c42_g1
#pragma HLS INTERFACE axis port=aie_out_c43_g0
#pragma HLS INTERFACE axis port=aie_out_c43_g1
#pragma HLS INTERFACE axis port=aie_out_c44_g0
#pragma HLS INTERFACE axis port=aie_out_c44_g1
#pragma HLS INTERFACE axis port=aie_out_c45_g0
#pragma HLS INTERFACE axis port=aie_out_c45_g1
#pragma HLS INTERFACE axis port=aie_out_c46_g0
#pragma HLS INTERFACE axis port=aie_out_c46_g1
#pragma HLS INTERFACE axis port=aie_out_c47_g0
#pragma HLS INTERFACE axis port=aie_out_c47_g1
#pragma HLS INTERFACE axis port=aie_out_c48_g0
#pragma HLS INTERFACE axis port=aie_out_c48_g1
#pragma HLS INTERFACE axis port=aie_out_c49_g0
#pragma HLS INTERFACE axis port=aie_out_c49_g1

#pragma HLS INTERFACE s_axilite port=in0 bundle=control
#pragma HLS INTERFACE s_axilite port=in1 bundle=control
#pragma HLS INTERFACE s_axilite port=out bundle=control
#pragma HLS INTERFACE s_axilite port=out1 bundle=control
#pragma HLS INTERFACE s_axilite port=input_words bundle=control
#pragma HLS INTERFACE s_axilite port=output_words bundle=control
#pragma HLS INTERFACE s_axilite port=iterations bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    if (input_words != INPUT_PLIO_WORDS ||
        output_words != (AIES_PER_COLUMN * INPUT_PLIO_WORDS)) {
        return;
    }

    hls::stream<ap_uint<PLIO_WIDTH_BITS>> in0_group_fifo[INPUT_BCAST_GROUPS];
    hls::stream<ap_uint<PLIO_WIDTH_BITS>> in1_group_fifo[INPUT_BCAST_GROUPS];
    ap_uint<PLIO_WIDTH_BITS> outbuf[2][NUM_OUTPUT_GROUPS][GROUP_FRAME_WORDS];
#pragma HLS STREAM variable=in0_group_fifo depth=UBENCH_IN_GROUP_FIFO_DEPTH
#pragma HLS STREAM variable=in1_group_fifo depth=UBENCH_IN_GROUP_FIFO_DEPTH
#pragma HLS ARRAY_PARTITION variable=in0_group_fifo complete dim=1
#pragma HLS ARRAY_PARTITION variable=in1_group_fifo complete dim=1
#pragma HLS ARRAY_PARTITION variable=outbuf complete dim=1
#pragma HLS ARRAY_PARTITION variable=outbuf complete dim=2
#pragma HLS BIND_STORAGE variable=in0_group_fifo type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=in1_group_fifo type=fifo impl=bram
#pragma HLS BIND_STORAGE variable=outbuf type=ram_2p impl=uram latency=3
#pragma HLS DEPENDENCE variable=outbuf inter false

    for (int iter = 0; iter < iterations; iter++) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=1024
#pragma HLS DATAFLOW
        const int recv_bank = iter & 1;
        const int drain_iter = iter - 1;
        const int drain_bank = drain_iter & 1;

        read_unpack_broadcast_to_groups(in0, in0_group_fifo, iter);
        read_unpack_broadcast_to_groups(in1, in1_group_fifo, iter);

        broadcast_group8(in0_group_fifo[0], aie_in0_c0, aie_in0_c1, aie_in0_c2, aie_in0_c3, aie_in0_c4, aie_in0_c5, aie_in0_c6, aie_in0_c7);
        broadcast_group8(in0_group_fifo[1], aie_in0_c8, aie_in0_c9, aie_in0_c10, aie_in0_c11, aie_in0_c12, aie_in0_c13, aie_in0_c14, aie_in0_c15);
        broadcast_group8(in0_group_fifo[2], aie_in0_c16, aie_in0_c17, aie_in0_c18, aie_in0_c19, aie_in0_c20, aie_in0_c21, aie_in0_c22, aie_in0_c23);
        broadcast_group8(in0_group_fifo[3], aie_in0_c24, aie_in0_c25, aie_in0_c26, aie_in0_c27, aie_in0_c28, aie_in0_c29, aie_in0_c30, aie_in0_c31);
        broadcast_group8(in0_group_fifo[4], aie_in0_c32, aie_in0_c33, aie_in0_c34, aie_in0_c35, aie_in0_c36, aie_in0_c37, aie_in0_c38, aie_in0_c39);
        broadcast_group8(in0_group_fifo[5], aie_in0_c40, aie_in0_c41, aie_in0_c42, aie_in0_c43, aie_in0_c44, aie_in0_c45, aie_in0_c46, aie_in0_c47);
        broadcast_group2(in0_group_fifo[6], aie_in0_c48, aie_in0_c49);
        broadcast_group8(in1_group_fifo[0], aie_in1_c0, aie_in1_c1, aie_in1_c2, aie_in1_c3, aie_in1_c4, aie_in1_c5, aie_in1_c6, aie_in1_c7);
        broadcast_group8(in1_group_fifo[1], aie_in1_c8, aie_in1_c9, aie_in1_c10, aie_in1_c11, aie_in1_c12, aie_in1_c13, aie_in1_c14, aie_in1_c15);
        broadcast_group8(in1_group_fifo[2], aie_in1_c16, aie_in1_c17, aie_in1_c18, aie_in1_c19, aie_in1_c20, aie_in1_c21, aie_in1_c22, aie_in1_c23);
        broadcast_group8(in1_group_fifo[3], aie_in1_c24, aie_in1_c25, aie_in1_c26, aie_in1_c27, aie_in1_c28, aie_in1_c29, aie_in1_c30, aie_in1_c31);
        broadcast_group8(in1_group_fifo[4], aie_in1_c32, aie_in1_c33, aie_in1_c34, aie_in1_c35, aie_in1_c36, aie_in1_c37, aie_in1_c38, aie_in1_c39);
        broadcast_group8(in1_group_fifo[5], aie_in1_c40, aie_in1_c41, aie_in1_c42, aie_in1_c43, aie_in1_c44, aie_in1_c45, aie_in1_c46, aie_in1_c47);
        broadcast_group2(in1_group_fifo[6], aie_in1_c48, aie_in1_c49);
        recv_packet4_group_to_pp64(outbuf[recv_bank][0], aie_out_c0_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][1], aie_out_c0_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][2], aie_out_c1_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][3], aie_out_c1_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][4], aie_out_c2_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][5], aie_out_c2_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][6], aie_out_c3_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][7], aie_out_c3_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][8], aie_out_c4_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][9], aie_out_c4_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][10], aie_out_c5_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][11], aie_out_c5_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][12], aie_out_c6_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][13], aie_out_c6_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][14], aie_out_c7_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][15], aie_out_c7_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][16], aie_out_c8_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][17], aie_out_c8_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][18], aie_out_c9_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][19], aie_out_c9_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][20], aie_out_c10_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][21], aie_out_c10_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][22], aie_out_c11_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][23], aie_out_c11_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][24], aie_out_c12_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][25], aie_out_c12_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][26], aie_out_c13_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][27], aie_out_c13_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][28], aie_out_c14_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][29], aie_out_c14_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][30], aie_out_c15_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][31], aie_out_c15_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][32], aie_out_c16_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][33], aie_out_c16_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][34], aie_out_c17_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][35], aie_out_c17_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][36], aie_out_c18_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][37], aie_out_c18_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][38], aie_out_c19_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][39], aie_out_c19_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][40], aie_out_c20_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][41], aie_out_c20_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][42], aie_out_c21_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][43], aie_out_c21_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][44], aie_out_c22_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][45], aie_out_c22_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][46], aie_out_c23_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][47], aie_out_c23_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][48], aie_out_c24_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][49], aie_out_c24_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][50], aie_out_c25_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][51], aie_out_c25_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][52], aie_out_c26_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][53], aie_out_c26_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][54], aie_out_c27_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][55], aie_out_c27_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][56], aie_out_c28_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][57], aie_out_c28_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][58], aie_out_c29_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][59], aie_out_c29_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][60], aie_out_c30_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][61], aie_out_c30_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][62], aie_out_c31_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][63], aie_out_c31_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][64], aie_out_c32_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][65], aie_out_c32_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][66], aie_out_c33_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][67], aie_out_c33_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][68], aie_out_c34_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][69], aie_out_c34_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][70], aie_out_c35_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][71], aie_out_c35_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][72], aie_out_c36_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][73], aie_out_c36_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][74], aie_out_c37_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][75], aie_out_c37_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][76], aie_out_c38_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][77], aie_out_c38_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][78], aie_out_c39_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][79], aie_out_c39_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][80], aie_out_c40_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][81], aie_out_c40_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][82], aie_out_c41_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][83], aie_out_c41_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][84], aie_out_c42_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][85], aie_out_c42_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][86], aie_out_c43_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][87], aie_out_c43_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][88], aie_out_c44_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][89], aie_out_c44_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][90], aie_out_c45_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][91], aie_out_c45_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][92], aie_out_c46_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][93], aie_out_c46_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][94], aie_out_c47_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][95], aie_out_c47_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][96], aie_out_c48_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][97], aie_out_c48_g1);
        recv_packet4_group_to_pp64(outbuf[recv_bank][98], aie_out_c49_g0);
        recv_packet4_group_to_pp64(outbuf[recv_bank][99], aie_out_c49_g1);
        if (iter > 0) {
            write_groups_2port(out, out1, outbuf[drain_bank], drain_iter);
        }
    }

    if (iterations > 0) {
        const int last_iter = iterations - 1;
        const int last_bank = last_iter & 1;
        write_groups_2port(out, out1, outbuf[last_bank], last_iter);
    }
}

} // extern "C"
