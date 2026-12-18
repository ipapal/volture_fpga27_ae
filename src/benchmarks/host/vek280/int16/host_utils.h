#pragma once

#include <cstdint>

constexpr const char* GRAPH_NAME = "G";
constexpr const char* DATAMOVER_KERNEL_NAME = "ubench_column_dma_loop:{ubench_column_dma_loop_1}";

#ifndef UBENCH_NUM_COLUMNS
#define UBENCH_NUM_COLUMNS 38
#endif
constexpr int UBENCH_TOTAL_COLUMNS = 38;
constexpr int UBENCH_NSAMPLES = 4096;
constexpr int UBENCH_VECTOR_LENGTH = 32;

// The broadcast/collector DMA uses 64-bit PLIO payload words.  Inputs stay on
// 512-bit DDR words; output can be built as 512-bit or 1024-bit packing.
constexpr int UBENCH_PLIO_WORD_BITS = 64;
constexpr int UBENCH_INPUT_DDR_WORD_BITS = 512;
#ifndef UBENCH_OUTPUT_DDR_WORD_BITS
#define UBENCH_OUTPUT_DDR_WORD_BITS 512
#endif
#ifndef UBENCH_PKT_SIZE
#define UBENCH_PKT_SIZE 4
#endif
constexpr int UBENCH_AIES_PER_COLUMN = UBENCH_PKT_SIZE == 4 ? 8 : 6;
constexpr int UBENCH_COLUMN_HEIGHT = UBENCH_AIES_PER_COLUMN;
constexpr int UBENCH_DDR_WORD_BITS = UBENCH_INPUT_DDR_WORD_BITS;
constexpr int UBENCH_INPUT_DDR_WORD_BYTES = UBENCH_INPUT_DDR_WORD_BITS / 8;
constexpr int UBENCH_OUTPUT_DDR_WORD_BYTES = UBENCH_OUTPUT_DDR_WORD_BITS / 8;
constexpr int UBENCH_DDR_WORD_BYTES = UBENCH_INPUT_DDR_WORD_BYTES;
constexpr int UBENCH_INPUT_UINT64_PER_DDR_WORD =
    UBENCH_INPUT_DDR_WORD_BYTES / sizeof(uint64_t);
constexpr int UBENCH_OUTPUT_UINT64_PER_DDR_WORD =
    UBENCH_OUTPUT_DDR_WORD_BYTES / sizeof(uint64_t);
constexpr int UBENCH_UINT64_PER_DDR_WORD = UBENCH_INPUT_UINT64_PER_DDR_WORD;
constexpr int UBENCH_INT16_PER_PLIO_WORD = UBENCH_PLIO_WORD_BITS / 16;
constexpr int UBENCH_INT16_PER_DDR_WORD = UBENCH_INPUT_DDR_WORD_BITS / 16;
constexpr int UBENCH_INPUT_PLIO_WORDS_PER_DDR_WORD =
    UBENCH_INPUT_DDR_WORD_BITS / UBENCH_PLIO_WORD_BITS;
constexpr int UBENCH_OUTPUT_PLIO_WORDS_PER_DDR_WORD =
    UBENCH_OUTPUT_DDR_WORD_BITS / UBENCH_PLIO_WORD_BITS;
constexpr int UBENCH_PLIO_WORDS_PER_DDR_WORD =
    UBENCH_INPUT_PLIO_WORDS_PER_DDR_WORD;

constexpr int ceil_div_constexpr(int numerator, int denominator)
{
    return (numerator + denominator - 1) / denominator;
}

// Kernel scalar argument indices for the selected column-count top signature:
//   in0, in1, out, out1,
//   38 aie_in0_c*, 38 aie_in1_c*, output pktmerge stream(s) per column,
//   input_words, output_words, iterations.
constexpr int DATAMOVER_ARG_IN0 = 0;
constexpr int DATAMOVER_ARG_IN1 = 1;
constexpr int DATAMOVER_ARG_OUT = 2;
constexpr int DATAMOVER_ARG_OUT1 = 3;
constexpr int UBENCH_OUTPUT_STREAMS_PER_COLUMN =
    UBENCH_AIES_PER_COLUMN / UBENCH_PKT_SIZE;
static_assert(UBENCH_PKT_SIZE == 3 || UBENCH_PKT_SIZE == 4 || UBENCH_PKT_SIZE == 6,
              "VEK280 supports pktmerge3, pktmerge4, or pktmerge6 output transport");
static_assert((UBENCH_AIES_PER_COLUMN % UBENCH_PKT_SIZE) == 0,
              "UBENCH_PKT_SIZE must divide UBENCH_AIES_PER_COLUMN");
constexpr int DATAMOVER_STREAM_ARGS =
    (2 * UBENCH_NUM_COLUMNS) +
    (UBENCH_OUTPUT_STREAMS_PER_COLUMN * UBENCH_NUM_COLUMNS);
constexpr int DATAMOVER_ARG_INPUT_WORDS = 4 + DATAMOVER_STREAM_ARGS;
constexpr int DATAMOVER_ARG_OUTPUT_WORDS = DATAMOVER_ARG_INPUT_WORDS + 1;
constexpr int DATAMOVER_ARG_ITERATIONS = DATAMOVER_ARG_INPUT_WORDS + 2;

// Input is shared/broadcast to all columns: only one ping/pong image is stored.
constexpr int UBENCH_INPUT_PLIO_WORDS =
    ceil_div_constexpr(UBENCH_NSAMPLES, UBENCH_INT16_PER_PLIO_WORD);
constexpr int UBENCH_INPUT_DDR_WORDS =
    ceil_div_constexpr(UBENCH_INPUT_PLIO_WORDS,
                       UBENCH_INPUT_PLIO_WORDS_PER_DDR_WORD);

// output_words passed to the DMA is per column per PL iteration. PKT_SIZE=3
// and PKT_SIZE=4 emit lower/upper row-group streams; PKT_SIZE=6 emits one
// stream for each legacy six-tile column.
constexpr int UBENCH_OUTPUT_PLIO_WORDS_PER_COLUMN =
    UBENCH_AIES_PER_COLUMN * UBENCH_INPUT_PLIO_WORDS;

// Packet-aware column-major output packing.
//
// The PL DMA uses each pktmerge packet ID to place every packet into a
// deterministic per-column slice.  A wider output build stores more consecutive
// 64-bit PLIO payload words from the same column/channel in each DDR word.
//
// Layout per PL iteration:
//   out[col][packet/channel][sample_word / output_lanes]
constexpr int UBENCH_OUTPUT_LANES_PER_DDR_WORD =
    UBENCH_OUTPUT_PLIO_WORDS_PER_DDR_WORD;
constexpr int UBENCH_OUTPUT_PKT_STREAMS =
    UBENCH_NUM_COLUMNS * UBENCH_OUTPUT_STREAMS_PER_COLUMN;
constexpr int UBENCH_OUTPUT_STREAMS_PER_WIDE_GROUP = UBENCH_OUTPUT_LANES_PER_DDR_WORD;
constexpr int UBENCH_OUTPUT_WIDE_GROUPS =
    ceil_div_constexpr(UBENCH_OUTPUT_PKT_STREAMS,
                       UBENCH_OUTPUT_STREAMS_PER_WIDE_GROUP);
constexpr int UBENCH_OUTPUT_PLIO_WORDS_PER_PKT_STREAM =
    UBENCH_OUTPUT_PLIO_WORDS_PER_COLUMN / UBENCH_OUTPUT_STREAMS_PER_COLUMN;
constexpr int UBENCH_OUTPUT_DDR_WORDS_PER_COLUMN =
    ceil_div_constexpr(UBENCH_OUTPUT_PLIO_WORDS_PER_COLUMN,
                       UBENCH_OUTPUT_LANES_PER_DDR_WORD);
constexpr int UBENCH_OUTPUT_DDR_WORDS_PER_ITER =
    UBENCH_NUM_COLUMNS * UBENCH_OUTPUT_DDR_WORDS_PER_COLUMN;

// Backward-compatible aliases used by existing host code.
constexpr int UBENCH_OUTPUT_PLIO_WORDS = UBENCH_OUTPUT_PLIO_WORDS_PER_COLUMN;
constexpr int UBENCH_OUTPUT_DDR_WORDS = UBENCH_OUTPUT_DDR_WORDS_PER_ITER;

constexpr unsigned DEFAULT_RANDOM_SEED = 0;
constexpr int16_t INPUT_A_ABS_MAX = 1024;

#ifndef UBENCH_TP_COMPUTE_REPEAT
#define UBENCH_TP_COMPUTE_REPEAT 1
#endif

constexpr int DEFAULT_COMPUTE_REPEAT = UBENCH_TP_COMPUTE_REPEAT;

void print_divider();

#ifndef UBENCH_KERNEL_VADD_CHAIN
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
#endif

inline constexpr int32_t pack_ubench_rt_param(int32_t ubench_kernel_id, int32_t compute_repeat)
{
    return static_cast<int32_t>(
        ((static_cast<unsigned int>(compute_repeat) & 0xffffu) << 16) |
        (static_cast<unsigned int>(ubench_kernel_id) & 0xffffu)
    );
}
