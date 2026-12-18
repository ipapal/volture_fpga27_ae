#include "host_verification.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {

constexpr int MAX_PRINTED_MISMATCHES = 100;
constexpr float ABS_TOL = 1.0e-3f;
constexpr float REL_TOL = 1.0e-3f;

float unpack_f32(uint64_t packed64, int lane)
{
    uint32_t bits = static_cast<uint32_t>((packed64 >> (lane * 32)) & 0xffffffffu);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

bool close_enough(float got, float expected)
{
    const float diff = std::fabs(got - expected);
    const float scale = std::max(1.0f, std::fabs(expected));
    return diff <= ABS_TOL || diff <= REL_TOL * scale;
}

} // namespace

bool verify_output(const uint64_t* out, const std::vector<float>& reference)
{
    if (reference.size() != UBENCH_NSAMPLES) {
        throw std::runtime_error("Reference size does not match UBENCH_NSAMPLES");
    }

    int mismatches = 0;

    for (int col = 0; col < UBENCH_NUM_COLUMNS; ++col) {
        const size_t col_qword_base =
            static_cast<size_t>(col) * UBENCH_OUTPUT_DDR_WORDS_PER_COLUMN *
            UBENCH_OUTPUT_LANES_PER_DDR_WORD;

        for (int channel = 0; channel < UBENCH_AIES_PER_COLUMN; ++channel) {
            for (int sample_word = 0; sample_word < UBENCH_INPUT_PLIO_WORDS; ++sample_word) {
                const int t = channel * UBENCH_INPUT_PLIO_WORDS + sample_word;
                const int ddr_word = t / UBENCH_OUTPUT_LANES_PER_DDR_WORD;
                const int lane64 = t % UBENCH_OUTPUT_LANES_PER_DDR_WORD;

                const size_t qword_index =
                    col_qword_base +
                    static_cast<size_t>(ddr_word) * UBENCH_OUTPUT_LANES_PER_DDR_WORD +
                    lane64;

                const uint64_t packed64 = out[qword_index];
                const int sample_base = sample_word * UBENCH_FLOAT32_PER_PLIO_WORD;

                for (int sample_lane = 0; sample_lane < UBENCH_FLOAT32_PER_PLIO_WORD; ++sample_lane) {
                    const int sample_idx = sample_base + sample_lane;
                    const float got = unpack_f32(packed64, sample_lane);
                    const float expected = reference[sample_idx];

                    if (!close_enough(got, expected)) {
                        if (mismatches < MAX_PRINTED_MISMATCHES) {
                            std::cout << "Mismatch " << mismatches
                                      << " col=" << col
                                      << " aie_channel_or_packet=" << channel
                                      << " sample=" << sample_idx
                                      << " output_word_t=" << t
                                      << " got=" << got
                                      << " expected=" << expected << "\n";
                        }
                        mismatches++;
                    }
                }
            }
        }
    }

    const long long total_outputs =
        static_cast<long long>(UBENCH_NUM_COLUMNS) *
        UBENCH_AIES_PER_COLUMN *
        UBENCH_NSAMPLES;

    std::cout << "Verification summary: " << mismatches << " mismatches across "
              << total_outputs << " float32 outputs\n";

    return mismatches == 0;
}

bool verify_all_output_iterations(const uint64_t* out,
                                  const std::vector<float>& reference,
                                  int pl_iters,
                                  const HostBufferLayout& layout,
                                  int host_batch)
{
    bool verified = true;

    for (int inner = 0; inner < pl_iters; ++inner) {
        const uint64_t* iter_out =
            out + static_cast<size_t>(inner) * layout.output_qwords_per_iter;

        const bool iter_ok = verify_output(iter_out, reference);
        if (!iter_ok) {
            std::cerr << "Verification failed at host batch "
                      << host_batch << ", PL iteration " << inner << "\n";
            verified = false;
        }
    }

    return verified;
}
