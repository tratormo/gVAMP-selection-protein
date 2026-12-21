// bed_to_channels_streaming.cpp - Streaming version for arbitrary scale data
// Memory usage: O(snps_per_chunk * mbytes) per rank, independent of total data size
#include <mpi.h>
#include <immintrin.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <climits>
#include <omp.h>

#define CHECK_MPI(call, line, file) do { \
    int err = call; \
    if (err != MPI_SUCCESS) { \
        char error_string[MPI_MAX_ERROR_STRING]; \
        int length; \
        MPI_Error_string(err, error_string, &length); \
        fprintf(stderr, "MPI Error at %s:%d - %s\n", file, line, error_string); \
        MPI_Abort(MPI_COMM_WORLD, err); \
    } \
} while(0)

class OneHotEncoder {
private:
    int rank, nranks;
    MPI_Comm comm;

    size_t n_samples;
    size_t n_snps_total;
    size_t mbytes;

    size_t S;  // Starting SNP index for this rank
    size_t M;  // Number of SNPs for this rank

    size_t snps_per_chunk;

    std::string input_bed, output_bed;

    // Lookup tables for fast encoding
    alignas(64) unsigned char lookup_0[256];
    alignas(64) unsigned char lookup_1[256];
    alignas(64) unsigned char lookup_2[256];

    // Timing
    double read_time = 0.0;
    double encode_time = 0.0;
    double write_time = 0.0;

public:
    OneHotEncoder(const std::string& input_prefix, const std::string& output_prefix,
                  size_t snps_per_chunk_ = 2000)
        : snps_per_chunk(snps_per_chunk_)
    {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &nranks);
        comm = MPI_COMM_WORLD;

        input_bed = input_prefix + ".bed";
        output_bed = output_prefix + ".bed";

        read_metadata(input_prefix);
        distribute_work();
        init_lookup_tables();

        if (rank == 0) {
            double input_gb = (3.0 + n_snps_total * mbytes) / 1.0E9;
            double output_gb = (3.0 + n_snps_total * 3 * mbytes) / 1.0E9;
            double mem_per_rank_mb = (4.0 * snps_per_chunk * mbytes) / 1.0E6;

            printf("=====================================\n");
            printf("  Streaming One-Hot Encoder          \n");
            printf("=====================================\n");
            printf("Samples:          %zu\n", n_samples);
            printf("Total SNPs:       %zu\n", n_snps_total);
            printf("Output SNPs:      %zu (3x)\n", n_snps_total * 3);
            printf("Bytes per SNP:    %zu\n", mbytes);
            printf("MPI ranks:        %d\n", nranks);
            printf("Input size:       %.3f GB\n", input_gb);
            printf("Output size:      %.3f GB\n", output_gb);
            printf("SNPs per chunk:   %zu\n", snps_per_chunk);
            printf("Memory per rank:  ~%.0f MB (constant)\n", mem_per_rank_mb);
            printf("=====================================\n\n");
        }
    }

private:
    void read_metadata(const std::string& input_prefix) {
        if (rank == 0) {
            std::string input_fam = input_prefix + ".fam";
            std::string input_bim = input_prefix + ".bim";

            n_samples = count_lines(input_fam);
            n_snps_total = count_lines(input_bim);
            mbytes = (n_samples + 3) / 4;

            if (n_samples == 0 || n_snps_total == 0) {
                fprintf(stderr, "ERROR: Invalid dimensions - samples=%zu, SNPs=%zu\n",
                        n_samples, n_snps_total);
                MPI_Abort(comm, 1);
            }

            std::ifstream bed_file(input_bed, std::ios::binary | std::ios::ate);
            if (!bed_file.is_open()) {
                fprintf(stderr, "ERROR: Cannot open input .bed file: %s\n", input_bed.c_str());
                MPI_Abort(comm, 1);
            }
            size_t file_size = bed_file.tellg();
            size_t expected_size = 3 + n_snps_total * mbytes;
            if (file_size != expected_size) {
                fprintf(stderr, "ERROR: File size mismatch. Expected %zu, got %zu\n",
                        expected_size, file_size);
                MPI_Abort(comm, 1);
            }
            bed_file.close();
        }

        MPI_Bcast(&n_samples, 1, MPI_UNSIGNED_LONG_LONG, 0, comm);
        MPI_Bcast(&n_snps_total, 1, MPI_UNSIGNED_LONG_LONG, 0, comm);
        MPI_Bcast(&mbytes, 1, MPI_UNSIGNED_LONG_LONG, 0, comm);
    }

    size_t count_lines(const std::string& filename) {
        std::ifstream file(filename);
        if (!file.is_open())
            throw std::runtime_error("Cannot open file: " + filename);
        return std::count(std::istreambuf_iterator<char>(file),
                          std::istreambuf_iterator<char>(), '\n');
    }

    void distribute_work() {
        size_t base = n_snps_total / nranks;
        size_t extra = n_snps_total % nranks;

        if (static_cast<size_t>(rank) < extra) {
            M = base + 1;
            S = rank * M;
        } else {
            M = base;
            S = extra * (base + 1) + (rank - extra) * base;
        }

        if (rank == 0) {
            printf("Rank %3d: %zu SNPs [%zu - %zu), %.3f GB input, %.3f GB output\n",
                   rank, M, S, S + M, (M * mbytes) / 1.0E9, (M * 3 * mbytes) / 1.0E9);
        }
    }

    void init_lookup_tables() {
        for (int byte_val = 0; byte_val < 256; byte_val++) {
            unsigned char out0 = 0, out1 = 0, out2 = 0;

            for (int gi = 0; gi < 4; gi++) {
                int shift = gi * 2;
                unsigned char geno = (byte_val >> shift) & 0x03;

                unsigned char e0, e1, e2;
                switch (geno) {
                    case 0x00: e0 = 0x02; e1 = 0x00; e2 = 0x00; break; // hom A1 -> [1,0,0]
                    case 0x02: e0 = 0x00; e1 = 0x02; e2 = 0x00; break; // het    -> [0,1,0]
                    case 0x03: e0 = 0x00; e1 = 0x00; e2 = 0x02; break; // hom A2 -> [0,0,1]
                    case 0x01: e0 = 0x01; e1 = 0x01; e2 = 0x01; break; // missing-> [NA,NA,NA]
                }

                out0 |= (e0 << shift);
                out1 |= (e1 << shift);
                out2 |= (e2 << shift);
            }

            lookup_0[byte_val] = out0;
            lookup_1[byte_val] = out1;
            lookup_2[byte_val] = out2;
        }
    }

    void encode_snp(const unsigned char* input,
                    unsigned char* out0, unsigned char* out1, unsigned char* out2,
                    size_t bytes) {
        size_t simd_blocks = bytes / 32;
        size_t remainder = bytes % 32;

        for (size_t block = 0; block < simd_blocks; block++) {
            size_t off = block * 32;
            __m256i in_vec = _mm256_loadu_si256((__m256i*)(input + off));

            alignas(32) unsigned char in_buf[32];
            alignas(32) unsigned char ob0[32], ob1[32], ob2[32];

            _mm256_store_si256((__m256i*)in_buf, in_vec);

            #pragma GCC unroll 8
            for (int i = 0; i < 32; i++) {
                unsigned char v = in_buf[i];
                ob0[i] = lookup_0[v];
                ob1[i] = lookup_1[v];
                ob2[i] = lookup_2[v];
            }

            _mm256_storeu_si256((__m256i*)(out0 + off), _mm256_load_si256((__m256i*)ob0));
            _mm256_storeu_si256((__m256i*)(out1 + off), _mm256_load_si256((__m256i*)ob1));
            _mm256_storeu_si256((__m256i*)(out2 + off), _mm256_load_si256((__m256i*)ob2));
        }

        size_t rem_off = simd_blocks * 32;
        for (size_t i = 0; i < remainder; i++) {
            unsigned char v = input[rem_off + i];
            out0[rem_off + i] = lookup_0[v];
            out1[rem_off + i] = lookup_1[v];
            out2[rem_off + i] = lookup_2[v];
        }
    }

public:
    void run() {
        // Write BED header (rank 0)
        if (rank == 0) {
            std::ofstream out(output_bed, std::ios::binary);
            unsigned char header[3] = {0x6c, 0x1b, 0x01};
            out.write((char*)header, 3);
            out.close();
        }
        MPI_Barrier(comm);

        // Open both files — kept open for entire streaming pass
        MPI_File infh, outfh;
        CHECK_MPI(MPI_File_open(comm, input_bed.c_str(), MPI_MODE_RDONLY,
                                MPI_INFO_NULL, &infh), __LINE__, __FILE__);
        CHECK_MPI(MPI_File_open(comm, output_bed.c_str(),
                                MPI_MODE_WRONLY | MPI_MODE_CREATE,
                                MPI_INFO_NULL, &outfh), __LINE__, __FILE__);

        // Set I/O hints
        MPI_Info info;
        MPI_Info_create(&info);
        MPI_Info_set(info, "collective_buffering", "true");
        MPI_Info_set(info, "cb_buffer_size", "16777216");
        MPI_File_set_info(infh, info);
        MPI_File_set_info(outfh, info);
        MPI_Info_free(&info);

        // Compute chunk schedule
        size_t n_chunks = (M + snps_per_chunk - 1) / snps_per_chunk;

        // Allocate two sets of buffers for double-buffering
        size_t max_chunk_bytes = snps_per_chunk * mbytes;

        unsigned char* in_buf[2];
        unsigned char* out_buf[2][3];
        unsigned char* write_buf = nullptr;

        for (int b = 0; b < 2; b++) {
            in_buf[b] = (unsigned char*)_mm_malloc(max_chunk_bytes, 64);
            for (int c = 0; c < 3; c++)
                out_buf[b][c] = (unsigned char*)_mm_malloc(max_chunk_bytes, 64);

            if (!in_buf[b] || !out_buf[b][0] || !out_buf[b][1] || !out_buf[b][2]) {
                fprintf(stderr, "Rank %d: buffer allocation failed\n", rank);
                MPI_Abort(comm, 1);
            }
        }

        // Interleaved write buffer: up to snps_per_chunk * 3 * mbytes
        size_t max_write_bytes = snps_per_chunk * 3 * mbytes;
        write_buf = (unsigned char*)_mm_malloc(max_write_bytes, 64);
        if (!write_buf) {
            fprintf(stderr, "Rank %d: write buffer allocation failed\n", rank);
            MPI_Abort(comm, 1);
        }

        // ---- Kick off first async read ----
        int cur = 0;
        size_t chunk0_snps = std::min(snps_per_chunk, M);
        size_t chunk0_bytes = chunk0_snps * mbytes;
        MPI_Offset read_offset = 3 + static_cast<MPI_Offset>(S) * static_cast<MPI_Offset>(mbytes);

        MPI_Request read_req = MPI_REQUEST_NULL;

        // First read (blocking to prime the pipeline)
        double t_read_start = MPI_Wtime();
        CHECK_MPI(MPI_File_read_at_all(infh, read_offset, in_buf[cur],
                                       chunk0_bytes, MPI_UNSIGNED_CHAR,
                                       MPI_STATUS_IGNORE), __LINE__, __FILE__);
        read_time += MPI_Wtime() - t_read_start;

        for (size_t chunk = 0; chunk < n_chunks; chunk++) {
            size_t snp_start = chunk * snps_per_chunk;
            size_t count = std::min(snps_per_chunk, M - snp_start);
            size_t chunk_bytes = count * mbytes;
            int next = 1 - cur;

            // ---- Async read of NEXT chunk while we encode + write current ----
            bool has_next = (chunk + 1 < n_chunks);
            if (has_next) {
                size_t next_start = (chunk + 1) * snps_per_chunk;
                size_t next_count = std::min(snps_per_chunk, M - next_start);
                size_t next_bytes = next_count * mbytes;
                MPI_Offset next_offset = 3 +
                    static_cast<MPI_Offset>(S + next_start) * static_cast<MPI_Offset>(mbytes);

                t_read_start = MPI_Wtime();
                // Note: iread_at is non-collective; we issue independent async reads
                CHECK_MPI(MPI_File_iread_at(infh, next_offset, in_buf[next],
                                            next_bytes, MPI_UNSIGNED_CHAR,
                                            &read_req), __LINE__, __FILE__);
            }

            // ---- Encode current chunk ----
            double t_enc = MPI_Wtime();
            #pragma omp parallel for schedule(dynamic, 100)
            for (size_t s = 0; s < count; s++) {
                size_t off = s * mbytes;
                encode_snp(in_buf[cur] + off,
                           out_buf[cur][0] + off,
                           out_buf[cur][1] + off,
                           out_buf[cur][2] + off,
                           mbytes);
            }
            encode_time += MPI_Wtime() - t_enc;

            // ---- Interleave into write buffer ----
            #pragma omp parallel for
            for (size_t s = 0; s < count; s++) {
                for (int c = 0; c < 3; c++) {
                    memcpy(write_buf + (s * 3 + c) * mbytes,
                           out_buf[cur][c] + s * mbytes,
                           mbytes);
                }
            }

            // ---- Write current chunk ----
            MPI_Offset write_offset = 3 +
                static_cast<MPI_Offset>(S + snp_start) * 3 * static_cast<MPI_Offset>(mbytes);
            size_t write_bytes = count * 3 * mbytes;

            double t_wr = MPI_Wtime();

            // Write in sub-chunks if > 1GB (MPI count limit)
            const size_t MAX_IO = 1ULL * 1024 * 1024 * 1024;
            for (size_t written = 0; written < write_bytes; ) {
                size_t ws = std::min(MAX_IO, write_bytes - written);
                CHECK_MPI(MPI_File_write_at(outfh,
                                            write_offset + static_cast<MPI_Offset>(written),
                                            write_buf + written,
                                            ws, MPI_UNSIGNED_CHAR,
                                            MPI_STATUS_IGNORE), __LINE__, __FILE__);
                written += ws;
            }
            write_time += MPI_Wtime() - t_wr;

            // ---- Wait for next read to complete ----
            if (has_next) {
                MPI_Wait(&read_req, MPI_STATUS_IGNORE);
                read_time += MPI_Wtime() - t_read_start;
            }

            // Swap buffers
            cur = next;

            // Progress
            if (rank == 0) {
                printf("Progress: %zu / %zu chunks (%.1f%%)\r",
                       chunk + 1, n_chunks, 100.0 * (chunk + 1) / n_chunks);
                fflush(stdout);
            }
        }

        MPI_File_close(&infh);
        MPI_File_close(&outfh);

        // Free buffers
        for (int b = 0; b < 2; b++) {
            _mm_free(in_buf[b]);
            for (int c = 0; c < 3; c++)
                _mm_free(out_buf[b][c]);
        }
        _mm_free(write_buf);

        MPI_Barrier(comm);
        if (rank == 0) printf("\n");

        print_statistics();
    }

    void print_statistics() {
        double max_read, max_enc, max_wr;
        MPI_Reduce(&read_time, &max_read, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
        MPI_Reduce(&encode_time, &max_enc, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
        MPI_Reduce(&write_time, &max_wr, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

        if (rank == 0) {
            double total = max_read + max_enc + max_wr;
            double in_gb = (n_snps_total * mbytes) / 1.0E9;
            double out_gb = (n_snps_total * 3 * mbytes) / 1.0E9;

            printf("=====================================\n");
            printf("       Performance Summary           \n");
            printf("=====================================\n");
            printf("Read:     %10.3f s  (%.2f GB/s)\n", max_read, in_gb / max_read);
            printf("Encode:   %10.3f s\n", max_enc);
            printf("Write:    %10.3f s  (%.2f GB/s)\n", max_wr, out_gb / max_wr);
            printf("Total:    %10.3f s\n", total);
            printf("=====================================\n");
        }
    }
};

void create_output_bim(const std::string& input_bim, const std::string& output_bim) {
    std::ifstream in(input_bim);
    std::ofstream out(output_bim);

    if (!in.is_open() || !out.is_open())
        throw std::runtime_error("Cannot open .bim files");

    std::string line;
    while (std::getline(in, line)) {
        size_t tab1 = line.find('\t');
        size_t tab2 = line.find('\t', tab1 + 1);

        if (tab1 == std::string::npos) {
            tab1 = line.find(' ');
            tab2 = line.find(' ', tab1 + 1);
        }

        if (tab1 == std::string::npos || tab2 == std::string::npos) {
            for (int i = 0; i < 3; i++)
                out << line << "_oh" << i << "\n";
        } else {
            std::string chrom = line.substr(0, tab1);
            std::string snp = line.substr(tab1 + 1, tab2 - tab1 - 1);
            std::string rest = line.substr(tab2);
            for (int i = 0; i < 3; i++)
                out << chrom << "\t" << snp << "_oh" << i << rest << "\n";
        }
    }
}

bool file_exists(const std::string& f) {
    std::ifstream fs(f);
    return fs.good();
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (argc < 3 || argc > 4) {
        if (rank == 0) {
            fprintf(stderr, "Usage: mpirun -np N %s <input_prefix> <output_prefix> [snps_per_chunk]\n",
                    argv[0]);
            fprintf(stderr, "  snps_per_chunk: default 2000, tune for memory/performance\n");
        }
        MPI_Finalize();
        return 1;
    }

    std::string input_prefix = argv[1];
    std::string output_prefix = argv[2];
    size_t snps_per_chunk = (argc == 4) ? std::stoull(argv[3]) : 2000;

    try {
        if (rank == 0) {
            printf("Validating input files...\n");
            if (!file_exists(input_prefix + ".bed") ||
                !file_exists(input_prefix + ".bim") ||
                !file_exists(input_prefix + ".fam")) {
                fprintf(stderr, "ERROR: Input files not found: %s.{bed,bim,fam}\n",
                        input_prefix.c_str());
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            printf("Input files validated successfully\n\n");

            printf("Creating output metadata files...\n");
            create_output_bim(input_prefix + ".bim", output_prefix + ".bim");

            std::ifstream src(input_prefix + ".fam", std::ios::binary);
            std::ofstream dst(output_prefix + ".fam", std::ios::binary);
            dst << src.rdbuf();
            printf("Metadata files created successfully\n\n");
        }

        MPI_Barrier(MPI_COMM_WORLD);

        OneHotEncoder encoder(input_prefix, output_prefix, snps_per_chunk);
        encoder.run();

        if (rank == 0) {
            printf("\n✓ One-hot encoding completed successfully!\n");
            printf("Output files: %s.{bed,bim,fam}\n", output_prefix.c_str());
        }

    } catch (const std::exception& e) {
        fprintf(stderr, "Rank %d: Error - %s\n", rank, e.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Finalize();
    return 0;
}