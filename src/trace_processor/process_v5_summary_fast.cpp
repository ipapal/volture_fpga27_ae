// Streaming C++ summary scanner for packetized ubenchmark output captures.
//
// This is intentionally summary-only. It writes compact CSV aggregates that a
// Python wrapper converts to Parquet for the existing plotting scripts.

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Layout {
    int num_columns = 0;
    int aies_per_column = 0;
    int nsamples = 0;
    int output_qwords_per_iter = 0;
    int aie_start_column = 0;
    int aie_start_row = 0;
    int sample_bits = 16;

    int samples_per_plio_word() const { return 64 / sample_bits; }
    int output_lanes_per_ddr_word() const { return 8; }
    int input_plio_words() const { return (nsamples + samples_per_plio_word() - 1) / samples_per_plio_word(); }
    int output_ddr_words_per_column() const {
        const int output_plio_words_per_column = aies_per_column * input_plio_words();
        return (output_plio_words_per_column + output_lanes_per_ddr_word() - 1) / output_lanes_per_ddr_word();
    }
    size_t expected_output_bytes() const { return static_cast<size_t>(output_qwords_per_iter) * 8ull; }
};

struct Options {
    fs::path experiment_dir;
    fs::path output_dir;
    std::string reference_file_name = "reference_output_i16_v5.bin";
    fs::path reference_capture_file;
    int simd_lanes = 32;
    bool write_iteration_summary = false;
    bool write_iteration_aie_summary = false;
};

struct AieSummary {
    uint64_t error_records = 0;
    uint64_t mismatches = 0;
    uint64_t bit_errors = 0;
};

struct LaneSummary {
    uint64_t bit_errors = 0;
    uint64_t error_samples = 0;
    long double relative_error_sum = 0.0;
};

struct BitPositionSummary {
    uint64_t bit_errors = 0;
    uint64_t zero_to_one = 0;
    uint64_t one_to_zero = 0;
};

struct IterationSummary {
    uint64_t bit_errors = 0;
};

struct IterationAieSummary {
    uint64_t error_records = 0;
    uint64_t bit_errors = 0;
};

std::string shell_quote(const fs::path& path)
{
    std::string out = "'";
    for (char ch : path.string()) {
        if (ch == '\'') {
            out += "'\\''";
        } else {
            out += ch;
        }
    }
    out += "'";
    return out;
}

std::unordered_map<std::string, std::string> parse_metadata(const fs::path& path)
{
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open metadata: " + path.string());
    }
    std::unordered_map<std::string, std::string> metadata;
    std::string line;
    while (std::getline(in, line)) {
        const auto pos = line.find('=');
        if (pos == std::string::npos) {
            continue;
        }
        auto key = line.substr(0, pos);
        auto value = line.substr(pos + 1);
        key.erase(0, key.find_first_not_of(" \t\r\n"));
        key.erase(key.find_last_not_of(" \t\r\n") + 1);
        value.erase(0, value.find_first_not_of(" \t\r\n"));
        value.erase(value.find_last_not_of(" \t\r\n") + 1);
        metadata[key] = value;
    }
    return metadata;
}

int require_int(const std::unordered_map<std::string, std::string>& metadata, const std::string& key)
{
    const auto it = metadata.find(key);
    if (it == metadata.end()) {
        throw std::runtime_error("metadata missing key: " + key);
    }
    return std::stoi(it->second, nullptr, 0);
}

int optional_int(const std::unordered_map<std::string, std::string>& metadata, const std::string& key, int fallback)
{
    const auto it = metadata.find(key);
    if (it == metadata.end()) {
        return fallback;
    }
    return std::stoi(it->second, nullptr, 0);
}

Layout load_layout(const std::unordered_map<std::string, std::string>& metadata)
{
    Layout layout;
    layout.num_columns = require_int(metadata, "num_columns");
    layout.aies_per_column = require_int(metadata, "aies_per_column");
    layout.nsamples = require_int(metadata, "nsamples");
    layout.output_qwords_per_iter = require_int(metadata, "output_qwords_per_iter");
    layout.aie_start_column = optional_int(metadata, "aie_start_column", 0);
    layout.aie_start_row = optional_int(metadata, "aie_start_row", 0);
    return layout;
}

int infer_sample_bits(const std::unordered_map<std::string, std::string>& metadata, const fs::path& experiment_dir)
{
    if (const auto it = metadata.find("sample_bits"); it != metadata.end()) {
        return std::stoi(it->second, nullptr, 0);
    }
    if (const auto it = metadata.find("data_type"); it != metadata.end()) {
        if (it->second.find("fp32") != std::string::npos || it->second.find("float") != std::string::npos) {
            return 32;
        }
    }
    if (const auto it = metadata.find("xclbin"); it != metadata.end() && it->second.find("fp32") != std::string::npos) {
        return 32;
    }
    if (experiment_dir.filename().string().rfind("fp32_", 0) == 0) {
        return 32;
    }
    return 16;
}

std::vector<int16_t> read_reference(const fs::path& path, int nsamples)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("missing reference file: " + path.string());
    }
    std::vector<int16_t> values(static_cast<size_t>(nsamples));
    in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(int16_t)));
    if (in.gcount() < static_cast<std::streamsize>(values.size() * sizeof(int16_t))) {
        throw std::runtime_error("reference file too small: " + path.string());
    }
    return values;
}

bool read_exact(FILE* stream, std::vector<uint8_t>& buffer);
void close_capture_stream(FILE* stream, const fs::path& capture_path);
void close_capture_stream_ignore_status(FILE* stream, const fs::path& capture_path);
uint64_t load_u64_le(const uint8_t* data);

FILE* open_capture_path(const fs::path& capture_path)
{
    if (capture_path.extension() == ".zst") {
        const std::string command = "zstdcat " + shell_quote(capture_path);
        FILE* pipe = popen(command.c_str(), "r");
        if (!pipe) {
            throw std::runtime_error("failed to open zstdcat pipe for: " + capture_path.string());
        }
        return pipe;
    }
    FILE* file = std::fopen(capture_path.c_str(), "rb");
    if (!file) {
        throw std::runtime_error("failed to open capture: " + capture_path.string() + ": " + std::strerror(errno));
    }
    return file;
}

std::vector<uint64_t> read_reference_capture_words(const fs::path& path, const Layout& layout)
{
    if (!fs::is_regular_file(path)) {
        throw std::runtime_error("missing reference capture file: " + path.string());
    }
    std::vector<uint8_t> record(layout.expected_output_bytes());
    FILE* stream = open_capture_path(path);
    bool closed = false;
    try {
        if (!read_exact(stream, record)) {
            throw std::runtime_error("reference capture has no records: " + path.string());
        }
        closed = true;
        close_capture_stream_ignore_status(stream, path);
    } catch (...) {
        if (!closed) {
            close_capture_stream(stream, path);
        }
        throw;
    }

    std::vector<uint64_t> words(static_cast<size_t>(layout.output_qwords_per_iter));
    for (int qword = 0; qword < layout.output_qwords_per_iter; ++qword) {
        words[static_cast<size_t>(qword)] =
            load_u64_le(record.data() + static_cast<size_t>(qword) * 8ull);
    }
    return words;
}

uint64_t pack_reference_word(const std::vector<int16_t>& reference, int sample_word)
{
    uint64_t packed = 0;
    const int sample_base = sample_word * 4;
    for (int lane = 0; lane < 4; ++lane) {
        const int sample = sample_base + lane;
        const uint16_t value = sample < static_cast<int>(reference.size())
            ? static_cast<uint16_t>(reference[static_cast<size_t>(sample)])
            : 0;
        packed |= static_cast<uint64_t>(value) << (lane * 16);
    }
    return packed;
}

uint64_t load_u64_le(const uint8_t* data)
{
    uint64_t value = 0;
    std::memcpy(&value, data, sizeof(value));
    return value;
}

int16_t low_i16(uint64_t packed, int lane)
{
    const uint16_t bits = static_cast<uint16_t>((packed >> (lane * 16)) & 0xffffu);
    int16_t value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint64_t low_sample_bits(uint64_t packed, int lane, int sample_bits)
{
    if (sample_bits == 32) {
        return (packed >> (lane * 32)) & 0xffffffffull;
    }
    return (packed >> (lane * 16)) & 0xffffull;
}

uint64_t popcount16(uint16_t value)
{
    return static_cast<uint64_t>(__builtin_popcount(static_cast<unsigned>(value)));
}

long double relative_error(int16_t got, int16_t expected)
{
    const long double denominator = std::max<int>(std::abs(static_cast<int>(expected)), 1);
    return std::abs(static_cast<int>(got) - static_cast<int>(expected)) / denominator;
}

long double relative_error_sample(uint64_t got_word, uint64_t expected_word, int lane, int sample_bits)
{
    if (sample_bits == 32) {
        const uint32_t got_bits = static_cast<uint32_t>(low_sample_bits(got_word, lane, sample_bits));
        const uint32_t expected_bits = static_cast<uint32_t>(low_sample_bits(expected_word, lane, sample_bits));
        float got;
        float expected;
        std::memcpy(&got, &got_bits, sizeof(got));
        std::memcpy(&expected, &expected_bits, sizeof(expected));
        const long double denominator = std::max<long double>(std::abs(static_cast<long double>(expected)), 1.0L);
        return std::abs(static_cast<long double>(got) - static_cast<long double>(expected)) / denominator;
    }
    return relative_error(
        static_cast<int16_t>(static_cast<uint16_t>(low_sample_bits(got_word, lane, sample_bits))),
        static_cast<int16_t>(static_cast<uint16_t>(low_sample_bits(expected_word, lane, sample_bits))));
}

FILE* open_capture_stream(const fs::path& experiment_dir, const std::unordered_map<std::string, std::string>& metadata, fs::path& capture_path)
{
    std::vector<std::string> names;
    if (const auto it = metadata.find("capture_output_file"); it != metadata.end() && !it->second.empty()) {
        names.push_back(it->second);
    }
    names.push_back("output_all_batches.bin.zst");
    names.push_back("output_all_batches.bin");

    for (const auto& name : names) {
        fs::path candidate = experiment_dir / name;
        if (fs::is_regular_file(candidate)) {
            capture_path = candidate;
            break;
        }
    }
    if (capture_path.empty()) {
        return nullptr;
    }
    if (capture_path.extension() == ".zst") {
        const std::string command = "zstdcat " + shell_quote(capture_path);
        FILE* pipe = popen(command.c_str(), "r");
        if (!pipe) {
            throw std::runtime_error("failed to open zstdcat pipe for: " + capture_path.string());
        }
        return pipe;
    }
    FILE* file = std::fopen(capture_path.c_str(), "rb");
    if (!file) {
        throw std::runtime_error("failed to open capture: " + capture_path.string() + ": " + std::strerror(errno));
    }
    return file;
}

bool read_exact(FILE* stream, std::vector<uint8_t>& buffer)
{
    size_t offset = 0;
    while (offset < buffer.size()) {
        const size_t got = std::fread(buffer.data() + offset, 1, buffer.size() - offset, stream);
        if (got == 0) {
            if (std::feof(stream)) {
                return offset == 0 ? false : throw std::runtime_error("truncated capture record");
            }
            throw std::runtime_error("error while reading capture stream");
        }
        offset += got;
    }
    return true;
}

void close_capture_stream(FILE* stream, const fs::path& capture_path)
{
    if (!stream) {
        return;
    }
    if (capture_path.extension() == ".zst") {
        const int status = pclose(stream);
        if (status != 0) {
            throw std::runtime_error("zstdcat failed for: " + capture_path.string());
        }
    } else {
        std::fclose(stream);
    }
}

void close_capture_stream_ignore_status(FILE* stream, const fs::path& capture_path)
{
    if (!stream) {
        return;
    }
    if (capture_path.extension() == ".zst") {
        pclose(stream);
    } else {
        std::fclose(stream);
    }
}

void write_aie_summary(
    const fs::path& path,
    const Layout& layout,
    const std::vector<AieSummary>& aie,
    uint64_t observed_records)
{
    std::ofstream out(path);
    out << "aie,column,channel,aie_column,aie_row,error_records,observed_records,mismatches,bit_errors,observed_bits,error_probability,ber\n";
    for (int column = 0; column < layout.num_columns; ++column) {
        for (int channel = 0; channel < layout.aies_per_column; ++channel) {
            const int index = column * layout.aies_per_column + channel;
            const auto& row = aie[static_cast<size_t>(index)];
            const uint64_t observed_bits =
                observed_records * static_cast<uint64_t>(layout.nsamples) * static_cast<uint64_t>(layout.sample_bits);
            out << (index + 1) << ','
                << column << ','
                << channel << ','
                << (layout.aie_start_column + column) << ','
                << (layout.aie_start_row + channel) << ','
                << row.error_records << ','
                << observed_records << ','
                << row.mismatches << ','
                << row.bit_errors << ','
                << observed_bits << ','
                << (observed_records ? static_cast<long double>(row.error_records) / observed_records : 0.0L) << ','
                << (observed_bits ? static_cast<long double>(row.bit_errors) / observed_bits : 0.0L)
                << '\n';
        }
    }
}

uint64_t simd_lane_sample_count(int nsamples, int simd_lanes, int lane)
{
    if (lane >= nsamples) {
        return 0;
    }
    return static_cast<uint64_t>((nsamples - 1 - lane) / simd_lanes + 1);
}

void write_lane_summary(
    const fs::path& path,
    const Layout& layout,
    int simd_lanes,
    const std::vector<LaneSummary>& lanes,
    uint64_t observed_records)
{
    std::ofstream out(path);
    out << "aie,column,channel,aie_column,aie_row,simd_lane,bit_errors,observed_bits,ber,error_samples,observed_samples,error_probability,relative_error_sum,samples,mean_relative_error\n";
    for (int column = 0; column < layout.num_columns; ++column) {
        for (int channel = 0; channel < layout.aies_per_column; ++channel) {
            const int aie_index = column * layout.aies_per_column + channel;
            for (int lane = 0; lane < simd_lanes; ++lane) {
                const auto& row = lanes[static_cast<size_t>(aie_index * simd_lanes + lane)];
                const uint64_t samples = observed_records * simd_lane_sample_count(layout.nsamples, simd_lanes, lane);
                const uint64_t observed_bits = samples * static_cast<uint64_t>(layout.sample_bits);
                out << (aie_index + 1) << ','
                    << column << ','
                    << channel << ','
                    << (layout.aie_start_column + column) << ','
                    << (layout.aie_start_row + channel) << ','
                    << lane << ','
                    << row.bit_errors << ','
                    << observed_bits << ','
                    << (observed_bits ? static_cast<long double>(row.bit_errors) / observed_bits : 0.0L) << ','
                    << row.error_samples << ','
                    << samples << ','
                    << (samples ? static_cast<long double>(row.error_samples) / samples : 0.0L) << ','
                    << static_cast<double>(row.relative_error_sum) << ','
                    << samples << ','
                    << (samples ? row.relative_error_sum / samples : 0.0L)
                    << '\n';
            }
        }
    }
}

void write_bit_position_summary(
    const fs::path& path,
    const std::vector<int16_t>& reference,
    const std::array<BitPositionSummary, 32>& bits,
    uint64_t observed_records,
    int num_aies,
    int sample_bits)
{
    std::array<uint64_t, 32> ref_ones{};
    for (int16_t value : reference) {
        const uint16_t u = static_cast<uint16_t>(value);
        for (int bit = 0; bit < sample_bits; ++bit) {
            ref_ones[static_cast<size_t>(bit)] += (u >> bit) & 1u;
        }
    }
    const uint64_t observed_samples = observed_records * static_cast<uint64_t>(num_aies) * reference.size();
    std::ofstream out(path);
    out << "bit_position,bit_errors,observed_bits,zero_to_one_errors,one_to_zero_errors,observed_zero_bits,observed_one_bits,zero_to_one_probability,one_to_zero_probability,flip_probability\n";
    for (int bit = 0; bit < sample_bits; ++bit) {
        const uint64_t observed_one = observed_records * static_cast<uint64_t>(num_aies) * ref_ones[static_cast<size_t>(bit)];
        const uint64_t observed_zero = observed_samples - observed_one;
        const auto& row = bits[static_cast<size_t>(bit)];
        out << bit << ','
            << row.bit_errors << ','
            << observed_samples << ','
            << row.zero_to_one << ','
            << row.one_to_zero << ','
            << observed_zero << ','
            << observed_one << ','
            << (observed_zero ? static_cast<long double>(row.zero_to_one) / observed_zero : 0.0L) << ','
            << (observed_one ? static_cast<long double>(row.one_to_zero) / observed_one : 0.0L) << ','
            << (observed_samples ? static_cast<long double>(row.bit_errors) / observed_samples : 0.0L)
            << '\n';
    }
}

void write_bitflip_count_summary(
    const fs::path& path,
    const std::array<uint64_t, 33>& histogram,
    int sample_bits)
{
    uint64_t erroneous_samples = 0;
    for (int bitflip_count = 1; bitflip_count <= sample_bits; ++bitflip_count) {
        erroneous_samples += histogram[static_cast<size_t>(bitflip_count)];
    }

    std::ofstream out(path);
    out << "bitflip_count,sample_count,total_erroneous_samples,probability\n";
    for (int bitflip_count = 1; bitflip_count <= sample_bits; ++bitflip_count) {
        const uint64_t count = histogram[static_cast<size_t>(bitflip_count)];
        out << bitflip_count << ','
            << count << ','
            << erroneous_samples << ','
            << (erroneous_samples
                    ? static_cast<long double>(count) / erroneous_samples
                    : 0.0L)
            << '\n';
    }
}

void write_bit_position_summary_from_reference_record(
    const fs::path& path,
    const Layout& layout,
    const std::vector<uint64_t>& reference_words,
    const std::array<BitPositionSummary, 32>& bits,
    uint64_t observed_records)
{
    std::array<uint64_t, 32> ref_ones_per_record{};
    const int qwords_per_column = layout.output_ddr_words_per_column() * layout.output_lanes_per_ddr_word();
    for (int column = 0; column < layout.num_columns; ++column) {
        const int col_qword_base = column * qwords_per_column;
        for (int channel = 0; channel < layout.aies_per_column; ++channel) {
            for (int sample_word = 0; sample_word < layout.input_plio_words(); ++sample_word) {
                const int t = channel * layout.input_plio_words() + sample_word;
                const int ddr_word = t / layout.output_lanes_per_ddr_word();
                const int lane64 = t % layout.output_lanes_per_ddr_word();
                const int qword_index = col_qword_base + ddr_word * layout.output_lanes_per_ddr_word() + lane64;
                const uint64_t expected_word = reference_words[static_cast<size_t>(qword_index)];
                for (int lane = 0; lane < layout.samples_per_plio_word(); ++lane) {
                    const int sample = sample_word * layout.samples_per_plio_word() + lane;
                    if (sample >= layout.nsamples) {
                        break;
                    }
                    const uint64_t expected_u = low_sample_bits(expected_word, lane, layout.sample_bits);
                    for (int bit = 0; bit < layout.sample_bits; ++bit) {
                        ref_ones_per_record[static_cast<size_t>(bit)] += (expected_u >> bit) & 1u;
                    }
                }
            }
        }
    }

    const uint64_t observed_samples =
        observed_records *
        static_cast<uint64_t>(layout.num_columns) *
        static_cast<uint64_t>(layout.aies_per_column) *
        static_cast<uint64_t>(layout.nsamples);
    std::ofstream out(path);
    out << "bit_position,bit_errors,observed_bits,zero_to_one_errors,one_to_zero_errors,observed_zero_bits,observed_one_bits,zero_to_one_probability,one_to_zero_probability,flip_probability\n";
    for (int bit = 0; bit < layout.sample_bits; ++bit) {
        const uint64_t observed_one =
            observed_records * ref_ones_per_record[static_cast<size_t>(bit)];
        const uint64_t observed_zero = observed_samples - observed_one;
        const auto& row = bits[static_cast<size_t>(bit)];
        out << bit << ','
            << row.bit_errors << ','
            << observed_samples << ','
            << row.zero_to_one << ','
            << row.one_to_zero << ','
            << observed_zero << ','
            << observed_one << ','
            << (observed_zero ? static_cast<long double>(row.zero_to_one) / observed_zero : 0.0L) << ','
            << (observed_one ? static_cast<long double>(row.one_to_zero) / observed_one : 0.0L) << ','
            << (observed_samples ? static_cast<long double>(row.bit_errors) / observed_samples : 0.0L)
            << '\n';
    }
}

void write_iteration_summary(
    const fs::path& path,
    const std::vector<IterationSummary>& iterations,
    uint64_t observed_records,
    int host_batches,
    int pl_iters,
    int num_aies,
    int nsamples,
    int sample_bits)
{
    const uint64_t observed_bits_per_record =
        static_cast<uint64_t>(num_aies) * static_cast<uint64_t>(nsamples) * static_cast<uint64_t>(sample_bits);
    std::ofstream out(path);
    out << "host_run,pl_iteration,bit_errors,observed_bits,ber\n";
    for (uint64_t record = 0; record < observed_records; ++record) {
        const int host_run = static_cast<int>(record / static_cast<uint64_t>(pl_iters));
        const int pl_iteration = static_cast<int>(record % static_cast<uint64_t>(pl_iters));
        if (host_run >= host_batches) {
            break;
        }
        const auto& row = iterations[static_cast<size_t>(record)];
        out << host_run << ','
            << pl_iteration << ','
            << row.bit_errors << ','
            << observed_bits_per_record << ','
            << (observed_bits_per_record ? static_cast<long double>(row.bit_errors) / observed_bits_per_record : 0.0L)
            << '\n';
    }
}

void write_iteration_aie_summary(
    const fs::path& path,
    const Layout& layout,
    const std::vector<IterationAieSummary>& iteration_aies,
    uint64_t observed_records,
    int host_batches,
    int pl_iters,
    int nsamples,
    int sample_bits)
{
    const int num_aies = layout.num_columns * layout.aies_per_column;
    const uint64_t observed_bits_per_aie_record =
        static_cast<uint64_t>(nsamples) * static_cast<uint64_t>(sample_bits);
    std::ofstream out(path);
    out << "host_run,pl_iteration,aie,column,channel,aie_column,aie_row,error_records,observed_records,bit_errors,observed_bits,error_probability,ber\n";
    for (uint64_t record = 0; record < observed_records; ++record) {
        const int host_run = static_cast<int>(record / static_cast<uint64_t>(pl_iters));
        const int pl_iteration = static_cast<int>(record % static_cast<uint64_t>(pl_iters));
        if (host_run >= host_batches) {
            break;
        }
        for (int column = 0; column < layout.num_columns; ++column) {
            for (int channel = 0; channel < layout.aies_per_column; ++channel) {
                const int aie_index = column * layout.aies_per_column + channel;
                const auto& row = iteration_aies[
                    static_cast<size_t>(record) * static_cast<size_t>(num_aies) + static_cast<size_t>(aie_index)];
                out << host_run << ','
                    << pl_iteration << ','
                    << (aie_index + 1) << ','
                    << column << ','
                    << channel << ','
                    << (layout.aie_start_column + column) << ','
                    << (layout.aie_start_row + channel) << ','
                    << row.error_records << ','
                    << 1 << ','
                    << row.bit_errors << ','
                    << observed_bits_per_aie_record << ','
                    << static_cast<long double>(row.error_records) << ','
                    << (observed_bits_per_aie_record ? static_cast<long double>(row.bit_errors) / observed_bits_per_aie_record : 0.0L)
                    << '\n';
            }
        }
    }
}

void write_summary_json(
    const fs::path& path,
    uint64_t observed_records,
    uint64_t total_mismatches,
    const fs::path& capture_path)
{
    std::ofstream out(path);
    out << "{\n"
        << "  \"observed_records\": " << observed_records << ",\n"
        << "  \"total_mismatches\": " << total_mismatches << ",\n"
        << "  \"capture_path\": \"" << capture_path.string() << "\",\n"
        << "  \"bad_records\": []\n"
        << "}\n";
}

Options parse_args(int argc, char** argv)
{
    if (argc < 3) {
        throw std::runtime_error("usage: process_v5_summary_fast EXPERIMENT_DIR OUTPUT_DIR [--reference-file-name NAME | --reference-capture-file PATH] [--simd-lanes N] [--write-iteration-summary] [--write-iteration-aie-summary]");
    }
    Options options;
    options.experiment_dir = argv[1];
    options.output_dir = argv[2];
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(name + " requires a value");
            }
            return argv[++i];
        };
        if (arg == "--reference-file-name") {
            options.reference_file_name = need_value(arg);
        } else if (arg == "--reference-capture-file") {
            options.reference_capture_file = need_value(arg);
        } else if (arg == "--simd-lanes") {
            options.simd_lanes = std::stoi(need_value(arg));
        } else if (arg == "--write-iteration-summary") {
            options.write_iteration_summary = true;
        } else if (arg == "--write-iteration-aie-summary") {
            options.write_iteration_aie_summary = true;
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    return options;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        const Options options = parse_args(argc, argv);
        fs::create_directories(options.output_dir);

        const auto metadata = parse_metadata(options.experiment_dir / "metadata.txt");
        Layout layout = load_layout(metadata);
        layout.sample_bits = infer_sample_bits(metadata, options.experiment_dir);
        if (layout.sample_bits != 16 && layout.sample_bits != 32) {
            throw std::runtime_error("unsupported sample_bits: " + std::to_string(layout.sample_bits));
        }
        const int host_batches = require_int(metadata, "host_batches");
        const int pl_iters = require_int(metadata, "pl_iters");
        const uint64_t expected_records = static_cast<uint64_t>(host_batches) * static_cast<uint64_t>(pl_iters);
        const int num_aies = layout.num_columns * layout.aies_per_column;
        const bool use_reference_capture = !options.reference_capture_file.empty();
        std::vector<int16_t> reference;
        std::vector<uint64_t> reference_capture_words;

        std::vector<uint64_t> expected_words(static_cast<size_t>(layout.input_plio_words()));
        if (use_reference_capture) {
            reference_capture_words = read_reference_capture_words(options.reference_capture_file, layout);
        } else {
            reference = read_reference(options.experiment_dir / options.reference_file_name, layout.nsamples);
            for (int sample_word = 0; sample_word < layout.input_plio_words(); ++sample_word) {
                expected_words[static_cast<size_t>(sample_word)] = pack_reference_word(reference, sample_word);
            }
        }

        std::vector<AieSummary> aie(static_cast<size_t>(num_aies));
        std::vector<LaneSummary> lanes(static_cast<size_t>(num_aies * options.simd_lanes));
        std::array<BitPositionSummary, 32> bit_positions{};
        std::array<uint64_t, 33> bitflip_count_histogram{};
        std::vector<IterationSummary> iterations(
            options.write_iteration_summary ? static_cast<size_t>(expected_records) : 0);
        std::vector<IterationAieSummary> iteration_aies(
            options.write_iteration_aie_summary
                ? static_cast<size_t>(expected_records) * static_cast<size_t>(num_aies)
                : 0);
        std::vector<uint8_t> record(layout.expected_output_bytes());
        std::vector<uint8_t> aie_has_error(static_cast<size_t>(num_aies));
        std::vector<uint64_t> record_aie_bit_errors(
            options.write_iteration_aie_summary ? static_cast<size_t>(num_aies) : 0);

        fs::path capture_path;
        FILE* stream = open_capture_stream(options.experiment_dir, metadata, capture_path);
        if (!stream) {
            std::ofstream(options.output_dir / "_EMPTY") << "no output capture records\n";
            write_summary_json(options.output_dir / "summary_metrics.json", 0, 0, capture_path);
            return 0;
        }

        uint64_t observed_records = 0;
        uint64_t total_mismatches = 0;
        const int qwords_per_column = layout.output_ddr_words_per_column() * layout.output_lanes_per_ddr_word();
        bool closed = false;
        try {
            while (observed_records < expected_records && read_exact(stream, record)) {
                std::fill(aie_has_error.begin(), aie_has_error.end(), 0);
                if (options.write_iteration_aie_summary) {
                    std::fill(record_aie_bit_errors.begin(), record_aie_bit_errors.end(), 0);
                }
                uint64_t record_bit_errors = 0;
                for (int column = 0; column < layout.num_columns; ++column) {
                    const int col_qword_base = column * qwords_per_column;
                    for (int channel = 0; channel < layout.aies_per_column; ++channel) {
                        const int aie_idx = column * layout.aies_per_column + channel;
                        auto& aie_row = aie[static_cast<size_t>(aie_idx)];
                        for (int sample_word = 0; sample_word < layout.input_plio_words(); ++sample_word) {
                            const int t = channel * layout.input_plio_words() + sample_word;
                            const int ddr_word = t / layout.output_lanes_per_ddr_word();
                            const int lane64 = t % layout.output_lanes_per_ddr_word();
                            const int qword_index = col_qword_base + ddr_word * layout.output_lanes_per_ddr_word() + lane64;
                            const uint64_t got_word = load_u64_le(record.data() + static_cast<size_t>(qword_index) * 8ull);
                            const uint64_t expected_word = use_reference_capture
                                ? reference_capture_words[static_cast<size_t>(qword_index)]
                                : expected_words[static_cast<size_t>(sample_word)];
                            const uint64_t xor_word = got_word ^ expected_word;
                            if (xor_word == 0) {
                                continue;
                            }
                            for (int lane = 0; lane < layout.samples_per_plio_word(); ++lane) {
                                const int sample = sample_word * layout.samples_per_plio_word() + lane;
                                if (sample >= layout.nsamples) {
                                    break;
                                }
                                const uint64_t xor_bits = low_sample_bits(xor_word, lane, layout.sample_bits);
                                if (xor_bits == 0) {
                                    continue;
                                }
                                const uint64_t got_u = low_sample_bits(got_word, lane, layout.sample_bits);
                                const uint64_t expected_u = use_reference_capture
                                    ? low_sample_bits(expected_word, lane, layout.sample_bits)
                                    : static_cast<uint16_t>(reference[static_cast<size_t>(sample)]);
                                const int simd_lane = sample % options.simd_lanes;
                                auto& lane_row = lanes[static_cast<size_t>(aie_idx * options.simd_lanes + simd_lane)];
                                const uint64_t sample_bit_errors = layout.sample_bits == 32
                                    ? static_cast<uint64_t>(__builtin_popcountll(xor_bits))
                                    : popcount16(static_cast<uint16_t>(xor_bits));
                                ++bitflip_count_histogram[static_cast<size_t>(sample_bit_errors)];
                                record_bit_errors += sample_bit_errors;
                                if (options.write_iteration_aie_summary) {
                                    record_aie_bit_errors[static_cast<size_t>(aie_idx)] += sample_bit_errors;
                                }
                                ++aie_row.mismatches;
                                aie_row.bit_errors += sample_bit_errors;
                                ++lane_row.error_samples;
                                lane_row.bit_errors += sample_bit_errors;
                                lane_row.relative_error_sum += relative_error_sample(
                                    got_word,
                                    expected_word,
                                    lane,
                                    layout.sample_bits);
                                aie_has_error[static_cast<size_t>(aie_idx)] = 1;
                                ++total_mismatches;
                                for (int bit = 0; bit < layout.sample_bits; ++bit) {
                                    const uint64_t mask = uint64_t{1} << bit;
                                    if ((xor_bits & mask) == 0) {
                                        continue;
                                    }
                                    auto& bit_row = bit_positions[static_cast<size_t>(bit)];
                                    ++bit_row.bit_errors;
                                    if ((expected_u & mask) == 0 && (got_u & mask) != 0) {
                                        ++bit_row.zero_to_one;
                                    } else if ((expected_u & mask) != 0 && (got_u & mask) == 0) {
                                        ++bit_row.one_to_zero;
                                    }
                                }
                            }
                        }
                    }
                }
                for (int aie_idx = 0; aie_idx < num_aies; ++aie_idx) {
                    aie[static_cast<size_t>(aie_idx)].error_records += aie_has_error[static_cast<size_t>(aie_idx)] ? 1 : 0;
                }
                if (options.write_iteration_summary) {
                    iterations[static_cast<size_t>(observed_records)].bit_errors = record_bit_errors;
                }
                if (options.write_iteration_aie_summary) {
                    const size_t offset = static_cast<size_t>(observed_records) * static_cast<size_t>(num_aies);
                    for (int aie_idx = 0; aie_idx < num_aies; ++aie_idx) {
                        auto& row = iteration_aies[offset + static_cast<size_t>(aie_idx)];
                        row.error_records = aie_has_error[static_cast<size_t>(aie_idx)] ? 1 : 0;
                        row.bit_errors = record_aie_bit_errors[static_cast<size_t>(aie_idx)];
                    }
                }
                ++observed_records;
            }
            closed = true;
            close_capture_stream(stream, capture_path);
        } catch (...) {
            if (!closed) {
                close_capture_stream(stream, capture_path);
            }
            throw;
        }

        if (observed_records == 0) {
            std::ofstream(options.output_dir / "_EMPTY") << "no output capture records\n";
        } else {
            write_aie_summary(options.output_dir / "aie_summary.csv", layout, aie, observed_records);
            write_lane_summary(options.output_dir / "aie_simd_lane.csv", layout, options.simd_lanes, lanes, observed_records);
            if (use_reference_capture) {
                write_bit_position_summary_from_reference_record(
                    options.output_dir / "bit_position_summary.csv",
                    layout,
                    reference_capture_words,
                    bit_positions,
                    observed_records);
            } else {
                write_bit_position_summary(
                    options.output_dir / "bit_position_summary.csv",
                    reference,
                    bit_positions,
                    observed_records,
                    num_aies,
                    layout.sample_bits);
            }
            write_bitflip_count_summary(
                options.output_dir / "bitflip_count_summary.csv",
                bitflip_count_histogram,
                layout.sample_bits);
            if (options.write_iteration_summary) {
                write_iteration_summary(
                    options.output_dir / "iteration_aie.csv",
                    iterations,
                    observed_records,
                    host_batches,
                    pl_iters,
                    num_aies,
                    layout.nsamples,
                    layout.sample_bits);
            }
            if (options.write_iteration_aie_summary) {
                write_iteration_aie_summary(
                    options.output_dir / "iteration_aie_by_aie.csv",
                    layout,
                    iteration_aies,
                    observed_records,
                    host_batches,
                    pl_iters,
                    layout.nsamples,
                    layout.sample_bits);
            }
        }
        write_summary_json(options.output_dir / "summary_metrics.json", observed_records, total_mismatches, capture_path);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}
