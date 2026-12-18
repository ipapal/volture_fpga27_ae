#include "host_capture.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <vector>

#include <zstd.h>

namespace {

std::string path_join(const std::string& dir, const std::string& file)
{
    if (dir.empty() || dir.back() == '/') {
        return dir + file;
    }
    return dir + "/" + file;
}

void ensure_directory(const std::string& directory)
{
    if (directory.empty()) {
        throw std::runtime_error("capture output directory is empty");
    }

    std::string current;
    size_t pos = 0;

    if (directory.front() == '/') {
        current = "/";
        pos = 1;
    }

    while (pos <= directory.size()) {
        const size_t slash = directory.find('/', pos);
        const std::string part = directory.substr(pos, slash - pos);
        if (!part.empty()) {
            if (!current.empty() && current.back() != '/') {
                current += "/";
            }
            current += part;

            if (::mkdir(current.c_str(), 0755) != 0 && errno != EEXIST) {
                throw std::runtime_error("Failed to create directory '" + current +
                                         "': " + std::strerror(errno));
            }
        }

        if (slash == std::string::npos) {
            break;
        }
        pos = slash + 1;
    }
}

template <typename T>
void write_vector_binary(const std::string& path, const std::vector<T>& data)
{
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open capture file: " + path);
    }
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(T)));
}

void write_buffer_binary(const std::string& path, const void* data, size_t bytes)
{
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open capture file: " + path);
    }
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!out) {
        throw std::runtime_error("Failed to write capture file: " + path);
    }
}

void write_buffer_binary_append(const std::string& path, const void* data, size_t bytes, bool append)
{
    std::ofstream out(path, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
    if (!out) {
        throw std::runtime_error("Failed to open capture file: " + path);
    }
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!out) {
        throw std::runtime_error("Failed to write capture file: " + path);
    }
}

void check_zstd(size_t result, const char* operation)
{
    if (ZSTD_isError(result)) {
        throw std::runtime_error(
            std::string("Zstandard ") + operation + " failed: " + ZSTD_getErrorName(result)
        );
    }
}

void write_buffer_zstd(const std::string& path,
                       const void* data,
                       size_t bytes,
                       int compression_level,
                       bool append = false)
{
    std::ofstream out(path, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
    if (!out) {
        throw std::runtime_error("Failed to open capture file: " + path);
    }

    std::unique_ptr<ZSTD_CStream, decltype(&ZSTD_freeCStream)> stream(
        ZSTD_createCStream(),
        &ZSTD_freeCStream
    );
    if (!stream) {
        throw std::runtime_error("Failed to create Zstandard compression stream");
    }
    check_zstd(ZSTD_initCStream(stream.get(), compression_level), "initialization");

    const char* input = static_cast<const char*>(data);
    const size_t input_chunk_bytes = ZSTD_CStreamInSize();
    std::vector<char> output_chunk(ZSTD_CStreamOutSize());

    for (size_t offset = 0; offset < bytes;) {
        const size_t chunk_bytes = std::min(input_chunk_bytes, bytes - offset);
        ZSTD_inBuffer in_buffer{input + offset, chunk_bytes, 0};

        while (in_buffer.pos < in_buffer.size) {
            ZSTD_outBuffer out_buffer{output_chunk.data(), output_chunk.size(), 0};
            check_zstd(
                ZSTD_compressStream2(stream.get(), &out_buffer, &in_buffer, ZSTD_e_continue),
                "compression"
            );
            out.write(output_chunk.data(), static_cast<std::streamsize>(out_buffer.pos));
            if (!out) {
                throw std::runtime_error("Failed to write compressed capture file: " + path);
            }
        }
        offset += chunk_bytes;
    }

    ZSTD_inBuffer empty_input{nullptr, 0, 0};
    size_t remaining = 0;
    do {
        ZSTD_outBuffer out_buffer{output_chunk.data(), output_chunk.size(), 0};
        remaining = ZSTD_compressStream2(
            stream.get(),
            &out_buffer,
            &empty_input,
            ZSTD_e_end
        );
        check_zstd(remaining, "finalization");
        out.write(output_chunk.data(), static_cast<std::streamsize>(out_buffer.pos));
        if (!out) {
            throw std::runtime_error("Failed to write compressed capture file: " + path);
        }
    } while (remaining != 0);
}

std::string indexed_name(const char* prefix, int host_batch, int pl_iter)
{
    std::ostringstream name;
    name << prefix
         << "_batch_" << std::setw(4) << std::setfill('0') << host_batch
         << "_iter_" << std::setw(4) << std::setfill('0') << pl_iter
         << ".bin";
    return name.str();
}

} // namespace

void prepare_capture_output_dir(const std::string& directory)
{
    ensure_directory(directory);
}

void write_capture_metadata(const std::string& directory,
                            const HostRunConfig& cfg,
                            const HostBufferLayout& layout)
{
    const std::string path = path_join(directory, "metadata.txt");
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open capture metadata file: " + path);
    }

    out << "xclbin=" << cfg.xclbin << "\n";
    out << "host_batches=" << cfg.host_batches << "\n";
    out << "pl_iters=" << cfg.pl_iters << "\n";
    out << "kernel_id=" << cfg.kernel_id << "\n";
    out << "compute_repeat=" << cfg.compute_repeat << "\n";
    out << "seed=" << cfg.seed << "\n";
    out << "input_bytes=" << layout.input_bytes << "\n";
    out << "output_bytes_per_host_batch=" << layout.output_bytes << "\n";
    out << "output_bytes_total="
        << static_cast<size_t>(cfg.host_batches) * layout.output_bytes << "\n";
    out << "output_bytes_per_iter=" << layout.output_qwords_per_iter * sizeof(uint64_t) << "\n";
    out << "capture_output_file=";
    if (cfg.output.async_capture) {
        out << "output_all_batches.bin";
        if (cfg.output.compression == "zstd") {
            out << ".zst";
        }
    } else {
        out << "output_batch_NNNN_iter_NNNN.bin";
        if (cfg.output.compression == "zstd") {
            out << ".zst";
        }
    }
    out << "\n";
    out << "capture_compression=" << cfg.output.compression << "\n";
    if (cfg.output.compression == "zstd") {
        out << "capture_compression_level=" << cfg.output.compression_level << "\n";
    }
    out << "capture_file_layout="
        << (cfg.output.async_capture
                ? "host_batch_major_then_pl_iter"
                : "one_file_per_host_batch_and_pl_iter")
        << "\n";
    out << "input_qwords_per_pingpong=" << layout.input_qwords_per_pingpong << "\n";
    out << "output_qwords_per_iter=" << layout.output_qwords_per_iter << "\n";
    out << "num_columns=" << UBENCH_NUM_COLUMNS << "\n";
    out << "aies_per_column=" << UBENCH_AIES_PER_COLUMN << "\n";
    out << "nsamples=" << UBENCH_NSAMPLES << "\n";
    out << "output_layout=packet_aware_column_major\n";
    out << "output_packet_streams=" << UBENCH_OUTPUT_PKT_STREAMS << "\n";
    out << "output_streams_per_column=" << UBENCH_OUTPUT_STREAMS_PER_COLUMN << "\n";
    out << "format=decompressed input/output binary data stores little-endian raw host buffers\n";
}

void write_capture_reference_data(const std::string& directory,
                                  const HostRunConfig& cfg,
                                  const HostBufferLayout& layout,
                                  const uint64_t* in0,
                                  const uint64_t* in1,
                                  const std::vector<int16_t>& reference)
{
    if (cfg.output.save_inputs) {
        write_buffer_binary(path_join(directory, "input0_full_bo_u64.bin"), in0, layout.input_bytes);
        write_buffer_binary(path_join(directory, "input1_full_bo_u64.bin"), in1, layout.input_bytes);
    }

    if (cfg.output.save_reference) {
        write_vector_binary(path_join(directory, "reference_output_i16.bin"), reference);
    }

    std::cout << "Capture reference data written to: " << directory << "\n";
}

void write_capture_iteration_output(const std::string& directory,
                                    const HostRunConfig& cfg,
                                    const HostBufferLayout& layout,
                                    const uint64_t* out,
                                    int host_batch,
                                    int pl_iter)
{
    const uint64_t* iter_out =
        out + static_cast<size_t>(pl_iter) * layout.output_qwords_per_iter;
    const size_t bytes = layout.output_qwords_per_iter * sizeof(uint64_t);
    const std::string name = indexed_name("output", host_batch, pl_iter);
    if (cfg.output.compression == "zstd") {
        write_buffer_zstd(path_join(directory, name + ".zst"),
                          iter_out,
                          bytes,
                          cfg.output.compression_level);
    } else {
        write_buffer_binary(path_join(directory, name),
                            iter_out,
                            bytes);
    }
}

void write_capture_experiment_output(const std::string& directory,
                                     const HostRunConfig& cfg,
                                     const HostBufferLayout& layout,
                                     const uint64_t* out)
{
    const size_t bytes = static_cast<size_t>(cfg.host_batches) * layout.output_bytes;
    if (cfg.output.compression == "zstd") {
        write_buffer_zstd(
            path_join(directory, "output_all_batches.bin.zst"),
            out,
            bytes,
            cfg.output.compression_level
        );
    } else {
        write_buffer_binary(path_join(directory, "output_all_batches.bin"), out, bytes);
    }
}

void write_capture_experiment_batch_output(const std::string& directory,
                                           const HostRunConfig& cfg,
                                           const HostBufferLayout& layout,
                                           const uint64_t* out,
                                           int host_batch)
{
    const bool append = host_batch != 0;
    if (cfg.output.compression == "zstd") {
        write_buffer_zstd(
            path_join(directory, "output_all_batches.bin.zst"),
            out,
            layout.output_bytes,
            cfg.output.compression_level,
            append
        );
    } else {
        write_buffer_binary_append(
            path_join(directory, "output_all_batches.bin"),
            out,
            layout.output_bytes,
            append
        );
    }
}
