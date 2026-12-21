// compute_block_svd.cpp
//
// Standalone MPI preprocessor that computes per-block SVDs of the LD matrix
// Σ_b = A_bᵀ A_b / N for a large standardized genotype matrix, where blocks
// are contiguous non-chromosome-crossing windows of at most block_size columns.
//
// Output: a single binary file containing a self-indexed block SVD. 
//
// Standardization (mave/msig) uses the existing `data` class, guaranteeing
// byte-identical standardization to VAMP's runtime. Phenotype NAs are
// assumed absent (preprocessor generates a no-NA temporary phen file).
#include <unistd.h>   // getpid
#include <mpi.h>
#include <Eigen/Dense>
#include <iostream>
#include <fstream>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <regex>
#include <vector>
#include <string>
#include <algorithm>
#include "data.hpp"
#include "dotp_lut.hpp"
#include "na_lut.hpp"
#include "utilities.hpp"

// ============================================================================
// File format constants
// ============================================================================
static const int32_t SVD_MAGIC   = 0x67534456;  // 'gSVD' little-endian
static const int32_t SVD_VERSION = 1;

// Per-block index entry: 28 bytes on disk (5 × int32 + 1 × int64)
struct BlockMeta {
    int32_t m_b;
    int32_t global_start;
    int32_t chr;
    int32_t start_bp;
    int32_t end_bp;
    int64_t data_offset;
};

// ============================================================================
// CLI
// ============================================================================
struct PreprocOpts {
    std::string bed_file;
    std::string bim_file;
    std::string output_file;
    int         N           = -1;
    int         Mt          = -1;
    int         block_size  = 201;
    double      ridge_eps   = 1e-6;
};

static void usage_and_exit() {
    std::cerr << "Usage: compute_block_svd \\\n"
              << "  --bed-file FILE --bim-file FILE \\\n"
              << "  --N INT --Mt INT --block-size INT \\\n"
              << "  --ridge-eps FLOAT --output FILE\n";
    MPI_Abort(MPI_COMM_WORLD, 1);
}

static void parse_opts(int argc, char** argv, PreprocOpts& o) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() {
            if (i + 1 >= argc) usage_and_exit();
            return std::string(argv[++i]);
        };
        if      (a == "--bed-file")   o.bed_file    = next();
        else if (a == "--bim-file")   o.bim_file    = next();
        else if (a == "--output")     o.output_file = next();
        else if (a == "--N")          o.N           = std::stoi(next());
        else if (a == "--Mt")         o.Mt          = std::stoi(next());
        else if (a == "--block-size") o.block_size  = std::stoi(next());
        else if (a == "--ridge-eps")  o.ridge_eps   = std::stod(next());
        else {
            std::cerr << "Unknown option: " << a << std::endl;
            usage_and_exit();
        }
    }
    if (o.bed_file.empty() || o.bim_file.empty() || o.output_file.empty() ||
        o.N < 1 || o.Mt < 1 || o.block_size < 1) {
        usage_and_exit();
    }
    if (o.block_size % 3 != 0) {
        int my_rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
        if (my_rank == 0) {
            std::cerr << "WARNING: --block-size=" << o.block_size
                      << " is not a multiple of 3. If the BED is 3-channel "
                      << "one-hot encoded, blocks will not align to SNP "
                      << "boundaries.\n";
        }
    }
}

// ============================================================================
// BIM parsing — extract chr and bp for all Mt SNPs
// ============================================================================
static void read_bim_positions(const std::string& bim_file, int Mt,
                               std::vector<int>& chr, std::vector<int>& bp) {
    std::ifstream fin(bim_file);
    if (!fin.is_open()) {
        std::cerr << "FATAL: cannot open BIM file: " << bim_file << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    chr.resize(Mt);
    bp.resize(Mt);
    std::string line;
    std::regex ws("\\s+");
    for (int i = 0; i < Mt; i++) {
        if (!std::getline(fin, line)) {
            std::cerr << "FATAL: BIM has fewer than Mt=" << Mt << " lines" << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        std::sregex_token_iterator it{line.begin(), line.end(), ws, -1}, end;
        std::vector<std::string> toks{it, end};
        if (toks.size() < 4) {
            std::cerr << "FATAL: malformed BIM line " << i << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if      (toks[0] == "X")                     chr[i] = 23;
        else if (toks[0] == "Y")                     chr[i] = 24;
        else if (toks[0] == "MT" || toks[0] == "M")  chr[i] = 25;
        else                                          chr[i] = std::atoi(toks[0].c_str());
        bp[i] = std::atoi(toks[3].c_str());
    }
}

// ============================================================================
// Block partitioning (respects chromosome boundaries)
// ============================================================================
static std::vector<BlockMeta> build_blocks(const std::vector<int>& chr,
                                           const std::vector<int>& bp,
                                           int block_size) {
    int Mt = (int)chr.size();
    std::vector<BlockMeta> blocks;
    int i = 0;
    while (i < Mt) {
        int start = i;
        int end   = std::min(i + block_size, Mt);
        while (end > start + 1 && chr[end - 1] != chr[start]) end--;
        BlockMeta b;
        b.m_b          = end - start;
        b.global_start = start;
        b.chr          = chr[start];
        b.start_bp     = bp[start];
        b.end_bp       = bp[end - 1];
        b.data_offset  = 0;  // filled after layout
        blocks.push_back(b);
        i = end;
    }
    return blocks;
}




// ============================================================================
// Generate a no-NA temporary phen file (rank 0 only; all ranks use same path)
// PID-suffixed so concurrent jobs writing to the same intermediates/ directory
// don't clobber each other's tmp files.
// ============================================================================
static std::string make_tmp_phen(int N, int rank, const std::string& out_dir) {
    // PID is shared across all ranks within one srun (they're separate
    // processes but rank 0 is the one writing — its PID is used by all).
    // Broadcast rank 0's PID so every rank computes the same path.
    int pid = (int)getpid();
    MPI_Bcast(&pid, 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::string path = out_dir + "/.preproc_phen_tmp_" +
                       std::to_string(pid) + ".phen";

    if (rank == 0) {
        std::ofstream fout(path);
        if (!fout.is_open()) {
            std::cerr << "FATAL: cannot write tmp phen file: " << path << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        for (int i = 0; i < N; i++)
            fout << "FID" << i << " IID" << i << " 0.0\n";
    }
    MPI_Barrier(MPI_COMM_WORLD);
    return path;
}

// ============================================================================
// Materialize A_b (N × m_b, column-major) from the BED data held by `data`
// Output goes directly into an Eigen matrix.
// ============================================================================
static void materialize_block(data& dataset,
                              int local_snp0, int m_b, int N,
                              Eigen::MatrixXd& A_b /* N × m_b */) {
    A_b.setZero(N, m_b);

    const unsigned char* bed_data = dataset.get_bed_data();
    const double*        mave     = dataset.get_mave();
    const double*        msig     = dataset.get_msig();
    const std::vector<unsigned char>& mask4 = dataset.get_mask4();
    const size_t mbytes = dataset.get_mbytes();
    const int    im4    = dataset.get_im4();

    for (int j = 0; j < m_b; j++) {
        int local_j = local_snp0 + j;
        size_t bedix = size_t(local_j) * mbytes;
        const unsigned char* bedm = &bed_data[bedix];
        double mu        = mave[local_j];
        double inv_sigma = msig[local_j];

        for (int i = 0; i < im4; i++) {
            int base = 4 * i;
            for (int k = 0; k < 4; k++) {
                int row = base + k;
                if (row >= N) break;
                double g_val   = dotp_lut_a[bedm[i] * 4 + k];
                double g_valid = dotp_lut_b[bedm[i] * 4 + k]
                               * na_lut    [mask4[i] * 4 + k];
                A_b(row, j) = (g_val - mu) * inv_sigma * g_valid;
            }
        }
    }
}

// ============================================================================
// Main
// ============================================================================
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, nranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    PreprocOpts opt;
    parse_opts(argc, argv, opt);

    if (rank == 0) {
        std::cout << "=== compute_block_svd ===" << std::endl;
        std::cout << "bed        : " << opt.bed_file    << std::endl;
        std::cout << "bim        : " << opt.bim_file    << std::endl;
        std::cout << "output     : " << opt.output_file << std::endl;
        std::cout << "N          : " << opt.N           << std::endl;
        std::cout << "Mt         : " << opt.Mt          << std::endl;
        std::cout << "block_size : " << opt.block_size  << std::endl;
        std::cout << "ridge_eps  : " << opt.ridge_eps   << std::endl;
        std::cout << "nranks     : " << nranks          << std::endl;
    }

    // -----------------------------------------------------------------
    // 1. Read BIM positions, build blocks (rank 0 computes, bcast)
    // -----------------------------------------------------------------
    std::vector<BlockMeta> blocks;
    int num_blocks = 0;
    {
        std::vector<int> chr, bp;
        if (rank == 0) {
            read_bim_positions(opt.bim_file, opt.Mt, chr, bp);
            blocks = build_blocks(chr, bp, opt.block_size);
            num_blocks = (int)blocks.size();
            std::cout << "num_blocks : " << num_blocks << std::endl;
        }
        MPI_Bcast(&num_blocks, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (rank != 0) blocks.resize(num_blocks);
        MPI_Bcast(blocks.data(), num_blocks * (int)sizeof(BlockMeta),
                  MPI_BYTE, 0, MPI_COMM_WORLD);
    }

    // -----------------------------------------------------------------
    // 2. Assign a contiguous block range to each rank
    // -----------------------------------------------------------------
    int blocks_per_rank = num_blocks / nranks;
    int remainder       = num_blocks % nranks;
    int my_first_block  = rank * blocks_per_rank + std::min(rank, remainder);
    int my_nblocks      = blocks_per_rank + (rank < remainder ? 1 : 0);

    int my_S = (my_nblocks > 0) ? blocks[my_first_block].global_start : 0;
    int my_M = 0;
    for (int bi = 0; bi < my_nblocks; bi++)
        my_M += blocks[my_first_block + bi].m_b;

    std::cout << "rank " << rank << " : first_block=" << my_first_block
              << " nblocks=" << my_nblocks
              << " S=" << my_S << " M=" << my_M << std::endl;

    // -----------------------------------------------------------------
    // 3. Load data slab via existing `data` class
    //    Pass a no-NA phen file -> mave/msig use genotype-NA mask only.
    // -----------------------------------------------------------------
    std::string tmp_phen_dir = opt.output_file.substr(0, opt.output_file.find_last_of('/'));
    if (tmp_phen_dir.empty()) tmp_phen_dir = ".";
    std::string tmp_phen = make_tmp_phen(opt.N, rank, tmp_phen_dir);

    data dataset(tmp_phen, opt.bed_file, /*groupfp=*/"",
                 opt.N, my_M, opt.Mt, /*K=*/1, my_S, rank,
                 "bed", /*alpha_scale=*/1.0, opt.bim_file);

    // -----------------------------------------------------------------
    // 4. For each local block: materialize A_b, compute Σ_b, ridge, eigendecomp
    // -----------------------------------------------------------------
    std::vector<Eigen::MatrixXd> block_V(my_nblocks);
    std::vector<Eigen::VectorXd> block_evals(my_nblocks);

    double t_compute_start = MPI_Wtime();
    int local_snp_cursor = 0;
    for (int bi = 0; bi < my_nblocks; bi++) {
        int gbi = my_first_block + bi;
        int m_b = blocks[gbi].m_b;

        // Materialize A_b (N × m_b)
        Eigen::MatrixXd A_b;
        materialize_block(dataset, local_snp_cursor, m_b, opt.N, A_b);
        local_snp_cursor += m_b;

        // Σ_b = A_bᵀ A_b / N  (Eigen handles this efficiently via GEMM)
        Eigen::MatrixXd Sigma_b = (A_b.transpose() * A_b) / double(opt.N);

        // Ridge regularization
        Sigma_b.diagonal().array() += opt.ridge_eps;

        // Eigendecomposition (symmetric solver, ascending eigenvalues)
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(Sigma_b);
        if (solver.info() != Eigen::Success) {
            std::cerr << "FATAL: eigendecomp failed on global block " << gbi << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        block_evals[bi] = solver.eigenvalues();   // length m_b, ascending
        block_V[bi]     = solver.eigenvectors();  // m_b × m_b, col-major

        if (rank == 0 && (bi % 100 == 0 || bi == my_nblocks - 1)) {
            std::cout << "rank 0 block " << bi << "/" << my_nblocks
                      << " done (global " << gbi
                      << ", m_b=" << m_b
                      << ", eval range=[" << block_evals[bi].minCoeff()
                      << ", " << block_evals[bi].maxCoeff() << "])" << std::endl;
        }
    }
    double t_compute = MPI_Wtime() - t_compute_start;
    if (rank == 0)
        std::cout << "compute phase took " << t_compute << "s" << std::endl;

    // -----------------------------------------------------------------
    // 5. Compute data_offset for each block (rank 0), broadcast
    // -----------------------------------------------------------------
    const int64_t header_bytes = 32;
    const int64_t index_bytes  = int64_t(num_blocks) * 28;
    if (rank == 0) {
        int64_t cur = header_bytes + index_bytes;
        for (auto& b : blocks) {
            b.data_offset = cur;
            cur += int64_t(b.m_b) * 8                          // evals
                 + int64_t(b.m_b) * int64_t(b.m_b) * 8;        // V
        }
        std::cout << "total file size: " << cur << " bytes" << std::endl;
    }
    MPI_Bcast(blocks.data(), num_blocks * (int)sizeof(BlockMeta),
              MPI_BYTE, 0, MPI_COMM_WORLD);

    // -----------------------------------------------------------------
    // 6. Write file: rank 0 writes header+index, all ranks write data
    // -----------------------------------------------------------------
    MPI_File fh;
    int mpi_open_rc = MPI_File_open(MPI_COMM_WORLD, opt.output_file.c_str(),
                                    MPI_MODE_CREATE | MPI_MODE_WRONLY,
                                    MPI_INFO_NULL, &fh);
    if (mpi_open_rc != MPI_SUCCESS) {
        std::cerr << "FATAL: cannot open output file: " << opt.output_file << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_File_set_size(fh, 0);
    MPI_Barrier(MPI_COMM_WORLD);

    if (rank == 0) {
        // Pack the whole 32-byte header into one buffer, write it as one call.
        char header_buf[32];
        int32_t hdr_i32[4] = {SVD_MAGIC, SVD_VERSION, num_blocks, opt.block_size};
        int64_t total_Mt = opt.Mt;
        int32_t bed_n = opt.N, reserved = 0;
        std::memcpy(header_buf +  0, hdr_i32,    16);
        std::memcpy(header_buf + 16, &total_Mt,   8);
        std::memcpy(header_buf + 24, &bed_n,      4);
        std::memcpy(header_buf + 28, &reserved,   4);
        MPI_File_write_at(fh, 0, header_buf, 32, MPI_BYTE, MPI_STATUS_IGNORE);

        // Index entries — pack each entry similarly (28 bytes each).
        std::vector<char> idx_buf(num_blocks * 28);
        for (int b = 0; b < num_blocks; b++) {
            int32_t ints5[5] = {
                blocks[b].m_b, blocks[b].global_start,
                blocks[b].chr, blocks[b].start_bp, blocks[b].end_bp
            };
            std::memcpy(&idx_buf[b * 28],      ints5,                 20);
            std::memcpy(&idx_buf[b * 28 + 20], &blocks[b].data_offset, 8);
        }
        MPI_File_write_at(fh, header_bytes, idx_buf.data(),
                        num_blocks * 28, MPI_BYTE, MPI_STATUS_IGNORE);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    // Each rank writes its block data.
    // Eigen matrices/vectors are stored column-major contiguously, so .data()
    // gives us a raw pointer we can hand to MPI_File_write_at directly.
    for (int bi = 0; bi < my_nblocks; bi++) {
        int gbi = my_first_block + bi;
        int m_b = blocks[gbi].m_b;
        int64_t off = blocks[gbi].data_offset;

        MPI_File_write_at(fh, off,
                          block_evals[bi].data(), m_b,
                          MPI_DOUBLE, MPI_STATUS_IGNORE);
        MPI_File_write_at(fh, off + int64_t(m_b) * 8,
                          block_V[bi].data(), m_b * m_b,
                          MPI_DOUBLE, MPI_STATUS_IGNORE);
    }

    MPI_File_close(&fh);

    // Clean up tmp phen
    if (rank == 0) std::remove(tmp_phen.c_str());

    if (rank == 0)
        std::cout << "=== compute_block_svd complete ===" << std::endl;

    MPI_Finalize();
    return 0;
}