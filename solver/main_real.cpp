#include <mpi.h>
#include <iostream>
#include <cmath>
#include <bits/stdc++.h>
#include <immintrin.h>
#include <numeric>
#include <fstream>
#include <cstdint>
#include "utilities.hpp"
#include "data.hpp"
#include "vamp.hpp"
#include "options.hpp"


int main(int argc, char** argv)
{

    // starting parallel processes
    int required_MPI_level = MPI_THREAD_MULTIPLE;
    int provided_MPI_level;
    MPI_Init_thread(NULL, NULL, required_MPI_level, &provided_MPI_level);

    const Options opt(argc, argv);

    // retrieving MPI specific information
    int rank = 0;
    int nranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);


    //%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    // reading genotype data / phenotype file
    //%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    if (opt.get_run_mode() == "train_test")
{
    //%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    // TRAINING PHASE
    //%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    if (rank == 0)
        std::cout << "=== Starting Training Phase ===" << std::endl;

    //%%%%%%%%%%%%%%%%%%%%%%%%%%%
    // setting blocks of markers
    //%%%%%%%%%%%%%%%%%%%%%%%%%%%

    size_t Mt = opt.get_Mt();
    size_t N = opt.get_N();
    int K = opt.get_K();

    // ---------------------------------------------------------------
    // [BLOCK SVD] If --svd-file is provided, read the SVD's block index
    // and distribute WHOLE BLOCKS (not individual SNPs) to ranks.
    // Otherwise fall back to the original divide_work(Mt) distribution.
    // ---------------------------------------------------------------
    std::string svd_file = opt.get_svd_file();
    bool use_svd = !svd_file.empty();

    int M, S, Mm;

    if (use_svd) {
        static const int32_t SVD_MAGIC_CHECK   = 0x67534456;
        static const int32_t SVD_VERSION_CHECK = 1;

        int32_t num_blocks = 0;
        int32_t block_size_read = 0;
        std::vector<int32_t> m_b_arr;
        std::vector<int32_t> global_start_arr;

        if (rank == 0) {
            std::ifstream fin(svd_file, std::ios::binary);
            if (!fin.is_open()) {
                std::cout << "FATAL: cannot open SVD file " << svd_file << std::endl;
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            int32_t magic, version;
            int64_t total_Mt;
            int32_t bed_n_check, reserved;
            fin.read(reinterpret_cast<char*>(&magic),           4);
            fin.read(reinterpret_cast<char*>(&version),         4);
            fin.read(reinterpret_cast<char*>(&num_blocks),      4);
            fin.read(reinterpret_cast<char*>(&block_size_read), 4);
            fin.read(reinterpret_cast<char*>(&total_Mt),        8);
            fin.read(reinterpret_cast<char*>(&bed_n_check),     4);
            fin.read(reinterpret_cast<char*>(&reserved),        4);
            if (magic != SVD_MAGIC_CHECK || version != SVD_VERSION_CHECK) {
                std::cout << "FATAL: SVD file header invalid" << std::endl;
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            if ((int)total_Mt != (int)Mt) {
                std::cout << "FATAL: SVD total_Mt=" << total_Mt
                          << " does not match --Mt=" << Mt << std::endl;
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            m_b_arr.resize(num_blocks);
            global_start_arr.resize(num_blocks);
            for (int b = 0; b < num_blocks; b++) {
                int32_t m_b, gs, chr, sbp, ebp;
                int64_t doff;
                fin.read(reinterpret_cast<char*>(&m_b),  4);
                fin.read(reinterpret_cast<char*>(&gs),   4);
                fin.read(reinterpret_cast<char*>(&chr),  4);
                fin.read(reinterpret_cast<char*>(&sbp),  4);
                fin.read(reinterpret_cast<char*>(&ebp),  4);
                fin.read(reinterpret_cast<char*>(&doff), 8);
                m_b_arr[b]          = m_b;
                global_start_arr[b] = gs;
            }
            fin.close();
            std::cout << "SVD header read from " << svd_file
                      << ": num_blocks=" << num_blocks
                      << " block_size=" << block_size_read
                      << " total_Mt=" << total_Mt << std::endl;
        }

        // Broadcast block metadata
        MPI_Bcast(&num_blocks, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (rank != 0) {
            m_b_arr.resize(num_blocks);
            global_start_arr.resize(num_blocks);
        }
        MPI_Bcast(m_b_arr.data(),          num_blocks, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(global_start_arr.data(), num_blocks, MPI_INT, 0, MPI_COMM_WORLD);

        // Contiguous block range per rank; last rank absorbs remainder
        int blocks_per_rank = num_blocks / nranks;
        int remainder       = num_blocks % nranks;

        int my_first_block, my_nblocks;
        if (rank < nranks - 1) {
            my_first_block = rank * blocks_per_rank;
            my_nblocks     = blocks_per_rank;
        } else {
            my_first_block = rank * blocks_per_rank;
            my_nblocks     = blocks_per_rank + remainder;
        }

        S = global_start_arr[my_first_block];
        M = 0;
        for (int b = 0; b < my_nblocks; b++)
            M += m_b_arr[my_first_block + b];

        int my_M = M;
        MPI_Allreduce(&my_M, &Mm, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

        std::cout << "rank " << rank << " (SVD mode): first_block=" << my_first_block
                  << " nblocks=" << my_nblocks
                  << " S=" << S << " M=" << M << " Mm=" << Mm << std::endl;
    } else {
        // Original arithmetic distribution
        std::vector<double> MS = divide_work(Mt);
        M  = MS[0];
        S  = MS[1];
        Mm = MS[2];
    }

    std::string phenfp = (opt.get_phen_files())[0];
    std::string type_data = "bed";
    double alpha_scale = opt.get_alpha_scale();
    std::string bimfp = opt.get_bim_file();
    data dataset(phenfp, opt.get_bed_file(), opt.get_group_file(), opt.get_N(), M, opt.get_Mt(), K, S, rank, type_data, alpha_scale, bimfp);

    // [BLOCK SVD] Load rotations into the training dataset.
    if (use_svd) {
        dataset.load_block_rotations(svd_file);
    }
    if (use_svd) {
        dataset.load_block_rotations(svd_file);

        // === Start-up self-check: rotating to the original coordinates and back must return the vector ===
        std::vector<double> x_test(M);
        for (int i = 0; i < M; i++) x_test[i] = std::sin(double(i + S));

        auto x_back = dataset.rotate_to_original(dataset.rotate_to_rotated(x_test));
        double err = 0.0, norm = 0.0;
        for (int i = 0; i < M; i++) {
            double d = x_back[i] - x_test[i];
            err  += d * d;
            norm += x_test[i] * x_test[i];
        }
        std::cout << "RANK " << rank << " ROTATION ROUND-TRIP rel_err = "
                  << std::sqrt(err / norm) << std::endl;

        // Also test the reverse direction
        auto x_rot_back = dataset.rotate_to_rotated(dataset.rotate_to_original(x_test));
        double err2 = 0.0;
        for (int i = 0; i < M; i++) {
            double d = x_rot_back[i] - x_test[i];
            err2 += d * d;
        }
        std::cout << "RANK " << rank << " REVERSE ROUND-TRIP rel_err = "
                  << std::sqrt(err2 / norm) << std::endl;
        // === end of the self-check ===
    }

    // === Start-up diagnostic: one product of the genotype matrix with a sparse test vector (printed only) ===
        // Build a simple sparse test signal
        std::vector<double> beta_rot(M, 0.0);
        for (int i = 0; i < M; i += std::max(1, M/20)) beta_rot[i] = 1.0;

        // Rotate to original coords manually
        auto beta_orig = dataset.rotate_to_original(beta_rot);

        // Train Ax(beta_rot) — will internally rotate to original, then matvec
        auto y_pred_train = dataset.Ax(beta_rot.data());

        // (beta_orig is not used further)
       

        double yy = 0;
        for (double v : y_pred_train) yy += v*v;
        std::cout << "RANK " << rank << " y_pred_train ||.||^2 = " << yy << std::endl;
        // === end of the diagnostic ===
    // ========== Load covariates for training ==========
    if (opt.get_cov_file() != "" && opt.get_C() > 0) {
        dataset.read_covariates(opt.get_cov_file(), opt.get_C());
        if (rank == 0)
            std::cout << "Loaded " << opt.get_C() << " covariates for training from: " << opt.get_cov_file() << std::endl;
    }

        // reading test set
    const std::string bedfp_test = opt.get_bed_file_test();
    const std::string pheno_test = (opt.get_phen_files_test())[0];
    const std::string groupfp_test = opt.get_group_file();
    int K_test = opt.get_K();
    int N_test = opt.get_N_test();
    int Mt_test = opt.get_Mt_test();


    int M_test, S_test;
    if (use_svd) {
        if ((int)Mt_test != (int)Mt) {
            if (rank == 0)
                std::cout << "FATAL: In SVD mode, Mt_test (" << Mt_test
                          << ") must equal Mt (" << Mt << ")." << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        M_test = M;
        S_test = S;
    } else {
        std::vector<double> MS_test = divide_work(Mt_test);
        M_test = MS_test[0];
        S_test = MS_test[1];
    }

    data dataset_test(pheno_test, bedfp_test, groupfp_test, N_test, M_test, Mt_test, K_test, S_test, rank, type_data, alpha_scale, bimfp);

    // reading validation set
    const std::string bedfp_val = opt.get_bed_file_val();
    const std::string pheno_val = (opt.get_phen_files_val())[0];
    int N_val = opt.get_N_val();

    data dataset_val(pheno_val, bedfp_val, groupfp_test, N_val, M_test, Mt_test, K_test, S_test, rank, type_data, alpha_scale, bimfp);

    // covariates
    int C_test = opt.get_C();
    bool has_test_covariates = false;
    if (opt.get_cov_file_test() != "" && C_test > 0) {
        dataset_test.read_covariates(opt.get_cov_file_test(), C_test);
        has_test_covariates = true;
        if (rank == 0)
            std::cout << "Loaded " << C_test << " covariates for testing from: " << opt.get_cov_file_test() << std::endl;
    }

    bool has_val_covariates = false;
    if (opt.get_cov_file_val() != "" && opt.get_C() > 0) {
        dataset_val.read_covariates(opt.get_cov_file_val(), opt.get_C());
        has_val_covariates = true;
        if (rank == 0)
            std::cout << "Loaded " << opt.get_C() << " covariates for validation from: " << opt.get_cov_file_val() << std::endl;
    }

    //%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    // running EM-VAMP algorithm on the data
    //%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    double gam1 = 1e-6;
    double gamw;
    if (opt.get_h2() == -1)
        gamw = 2;
    else
        gamw = 1.0 / (1.0 - opt.get_h2());

    std::vector<double> beta_true;
    if (!opt.get_true_signal_files().empty()) {
        std::string true_signal_file = opt.get_true_signal_files()[0];
        if (rank == 0)
            std::cout << "Reading true signal from: " << true_signal_file << std::endl;
        beta_true = read_vec_from_file(true_signal_file, M, S);
    } else {
        beta_true = std::vector<double>(M, 0.0);
    }

    vamp emvamp(M, gam1, gamw, beta_true, rank, opt);

    // [BLOCK SVD] Pass training dataset pointer so print_test_val_R2 and
    // c1_val/c2_val blocks can rotate iterates before calling test/val Ax.
    emvamp.set_test_val_datasets(&dataset_test, &dataset_val,
                                  has_test_covariates, has_val_covariates,
                                  &dataset);

    std::vector<double> x_est = emvamp.infere(&dataset);

    double intercept = dataset.get_intercept();
    double scale = dataset.get_scale();
    if (rank == 0){
        std::cout << "intercept = " << intercept << std::endl;
        std::cout << "scale = " << scale << std::endl;
    }

    // Wait for all ranks to finish training
    MPI_Barrier(MPI_COMM_WORLD);

    //%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    // TESTING PHASE
    //%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    if (rank == 0)
        std::cout << "\n=== Starting Testing Phase ===" << std::endl;



    std::vector<int> group_assignments = dataset_test.get_group_assignments();
    std::vector<double> y_test = dataset_test.get_phen();
    std::vector<double> y_val = dataset_val.get_phen();

    std::string est_file_name = opt.get_out_dir() + opt.get_out_name() + "_it_1.bin";
    int pos_dot = est_file_name.rfind(".");   // the extension: the last dot, so that a dot in a folder name does no harm
    std::string end_est_file_name = est_file_name.substr(pos_dot + 1);

    int pos_it = est_file_name.rfind("it");
    std::string cov_eff_prefix = est_file_name.substr(0, pos_it);
    std::vector<int> iter_range = opt.get_test_iter_range();
    int min_it = iter_range[0];
    int max_it = iter_range[1];
    if (rank == 0)
        std::cout << "iter range = [" << min_it << ", " << max_it << "]" << std::endl;

    // --- Test parameters (--test-parameters; not passed by the pipeline): read here, not applied further down ---
    std::vector<std::vector<double>> test_params = opt.get_test_parameters();
    bool use_thresholding = !test_params.empty();
    std::vector<double> taus(K_test, 0.0);

    if (use_thresholding) {
        if (test_params.size() < K_test) {
            if (rank == 0) {
                std::cout << "WARNING: Not enough group parameters provided. Expected " << K_test
                          << " groups but got " << test_params.size() << ". Thresholding will be disabled." << std::endl;
            }
            use_thresholding = false;
        } else {
            for (int k = 0; k < K_test; ++k) {
                if (!test_params[k].empty()) {
                    taus[k] = test_params[k][0];
                } else {
                    if (rank == 0) {
                        std::cout << "WARNING: Missing parameter for group " << k << ". Using tau=0 for this group." << std::endl;
                    }
                }
            }

            if (rank == 0) {
                std::cout << "INFO: Using group-specific taus: [";
                for(int k=0; k<K_test; ++k) std::cout << taus[k] << (k == K_test - 1 ? "" : ", ");
                std::cout << "]" << std::endl;
            }
        }
    } else if (rank == 0) {
        std::cout << "INFO: No test parameters provided. Thresholding will be skipped." << std::endl;
    }

    // Precompute y stdev for validation and test
    double stdev_test = calc_stdev(y_test);
    double stdev_val = calc_stdev(y_val);
    double var_y_test = stdev_test * stdev_test * y_test.size();
    double var_y_val = stdev_val * stdev_val * y_val.size();

    // Best validation R2 tracking
    double best_val_R2 = -1e9;
    int best_val_it = -1;
    std::string best_val_estimator = "";
    double best_test_R2 = -1e9;
    double best_test_R2_corr = -1e9;

    if (rank == 0) {
        std::cout << "\n" << std::setw(4) << "it"
                  << " | " << std::setw(12) << "val_x1" << " " << std::setw(12) << "val_x2"
                  << " | " << std::setw(12) << "test_x1" << " " << std::setw(12) << "test_x2"
                  << " | " << std::setw(12) << "test_x1_corr" << " " << std::setw(12) << "test_x2_corr"
                  << std::endl;
        std::cout << std::string(110, '-') << std::endl;
    }

    for (int it = min_it; it <= max_it; it++){
        std::vector<double> x_est;
        std::vector<double> x2_est;
        std::string est_file_name_it = est_file_name.substr(0, pos_it) + "it_" + std::to_string(it) + "." + end_est_file_name;
        std::string est_file_name_x2_hat_it = est_file_name.substr(0, pos_it) + "x2_hat_it_" + std::to_string(it) + "." + end_est_file_name;

        if (end_est_file_name == "bin"){
            x_est = mpi_read_vec_from_file(est_file_name_it, M_test, S_test);
            x2_est = mpi_read_vec_from_file(est_file_name_x2_hat_it, M_test, S_test);
        }
        else {
            x_est = read_vec_from_file(est_file_name_it, M_test, S_test);
            x2_est = read_vec_from_file(est_file_name_x2_hat_it, M_test, S_test);
        }

        // NOTE: On-disk iterates are in original coords (rotation-aware saves
        // in vamp.cpp always rotate back before mpi_store_vec_to_file), so
        // the test phase below does NOT need any rotation — it just reads
        // and uses them directly.

        for (int i0 = 0; i0 < x_est.size(); i0++) {
            x_est[i0] *= sqrt( (double) N_test );
            x2_est[i0] *= sqrt( (double) N_test );
        }

        // --- Load per-iteration covariate effects ---
        std::vector<double> cov_eff;
        bool cov_valid = false;
        if (has_test_covariates || has_val_covariates) {
            std::string cov_eff_file_it = cov_eff_prefix + "cov_eff_it_" + std::to_string(it) + ".txt";
            cov_eff = read_vec_from_file(cov_eff_file_it, C_test, 0);

            cov_valid = !cov_eff.empty();
            for (int j = 0; j < (int)cov_eff.size() && cov_valid; j++) {
                if (std::isnan(cov_eff[j]))
                    cov_valid = false;
            }
            if (rank == 0 && !cov_valid)
                std::cout << "WARNING: Invalid cov_eff at iteration " << it << ", skipping covariate contribution" << std::endl;
        }

        // --- Compute predictions on TEST set ---
        std::vector<double> z_test = dataset_test.Ax(x_est.data());
        std::vector<double> z2_test = dataset_test.Ax(x2_est.data());

        if (has_test_covariates && cov_valid) {
            std::vector<double> z_cov_test = dataset_test.Zx(cov_eff);
            for (int i0 = 0; i0 < N_test; i0++) {
                z_test[i0] += z_cov_test[i0];
                z2_test[i0] += z_cov_test[i0];
            }
        }

        // --- Compute predictions on VALIDATION set ---
        double scale_val = sqrt((double)N_val) / sqrt((double)N_test);
        std::vector<double> x_est_val(x_est.size());
        std::vector<double> x2_est_val(x2_est.size());
        for (int i0 = 0; i0 < x_est.size(); i0++) {
            x_est_val[i0] = x_est[i0] * scale_val;
            x2_est_val[i0] = x2_est[i0] * scale_val;
        }

        std::vector<double> z_val = dataset_val.Ax(x_est_val.data());
        std::vector<double> z2_val = dataset_val.Ax(x2_est_val.data());

        if (has_test_covariates && cov_valid) {
            std::vector<double> z_cov_val = dataset_val.Zx(cov_eff);
            for (int i0 = 0; i0 < N_val; i0++) {
                z_val[i0] += z_cov_val[i0];
                z2_val[i0] += z_cov_val[i0];
            }
        }

        // --- Compute R2 on TEST set ---
        double sse_test_x1 = 0, sse_test_x2 = 0;
        double syz_test_x1 = 0, syz_test_x2 = 0;
        double szz_test_x1 = 0, szz_test_x2 = 0;
        double syy_test = 0;
        for (int i0 = 0; i0 < N_test; i0++){
            sse_test_x1 += (y_test[i0] - z_test[i0]) * (y_test[i0] - z_test[i0]);
            sse_test_x2 += (y_test[i0] - z2_test[i0]) * (y_test[i0] - z2_test[i0]);
            syz_test_x1 += y_test[i0] * z_test[i0];
            syz_test_x2 += y_test[i0] * z2_test[i0];
            szz_test_x1 += z_test[i0] * z_test[i0];
            szz_test_x2 += z2_test[i0] * z2_test[i0];
            syy_test += y_test[i0] * y_test[i0];
        }
        double R2_test_x1 = 1.0 - sse_test_x1 / var_y_test;
        double R2_test_x2 = 1.0 - sse_test_x2 / var_y_test;
        double R2_corr_test_x1 = syz_test_x1 * syz_test_x1 / (syy_test * szz_test_x1);
        double R2_corr_test_x2 = syz_test_x2 * syz_test_x2 / (syy_test * szz_test_x2);

        // --- Compute R2 on VALIDATION set ---
        double sse_val_x1 = 0, sse_val_x2 = 0;
        for (int i0 = 0; i0 < N_val; i0++){
            sse_val_x1 += (y_val[i0] - z_val[i0]) * (y_val[i0] - z_val[i0]);
            sse_val_x2 += (y_val[i0] - z2_val[i0]) * (y_val[i0] - z2_val[i0]);
        }
        double R2_val_x1 = 1.0 - sse_val_x1 / var_y_val;
        double R2_val_x2 = 1.0 - sse_val_x2 / var_y_val;

        bool x1_valid = !std::isnan(R2_val_x1);
        bool x2_valid = !std::isnan(R2_val_x2);

        if (rank == 0){
            std::cout << std::setw(4) << it
                      << " | " << std::setw(12) << R2_val_x1 << " " << std::setw(12) << R2_val_x2
                      << " | " << std::setw(12) << R2_test_x1 << " " << std::setw(12) << R2_test_x2
                      << " | " << std::setw(12) << R2_corr_test_x1 << " " << std::setw(12) << R2_corr_test_x2
                      << ((!x1_valid && !x2_valid) ? "  [SKIPPED - NaN]" : "")
                      << std::endl;
        }

        if (x1_valid && R2_val_x1 > best_val_R2) {
            best_val_R2 = R2_val_x1;
            best_val_it = it;
            best_val_estimator = "x1_hat";
            best_test_R2 = R2_test_x1;
            best_test_R2_corr = R2_corr_test_x1;
        }
        if (x2_valid && R2_val_x2 > best_val_R2) {
            best_val_R2 = R2_val_x2;
            best_val_it = it;
            best_val_estimator = "x2_hat";
            best_test_R2 = R2_test_x2;
            best_test_R2_corr = R2_corr_test_x2;
        }
    }

    if (rank == 0){
        std::cout << "\n=== Model Selection Results ===" << std::endl;
        std::cout << "Best validation R2 = " << best_val_R2
                  << " at iteration " << best_val_it
                  << " using " << best_val_estimator << std::endl;
        std::cout << "Corresponding test R2 = " << best_test_R2 << std::endl;
        std::cout << "Corresponding test R2_corr = " << best_test_R2_corr << std::endl;

        if (has_test_covariates && best_val_it >= 0) {
            std::string best_cov_file = cov_eff_prefix + "cov_eff_it_" + std::to_string(best_val_it) + ".txt";
            std::vector<double> best_cov_eff = read_vec_from_file(best_cov_file, C_test, 0);
            std::cout << "Covariate effects at best iteration: ";
            for (int j = 0; j < (int)best_cov_eff.size(); j++)
                std::cout << best_cov_eff[j] << (j < (int)best_cov_eff.size() - 1 ? ", " : "");
            std::cout << std::endl;
        }
    }

    }
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}