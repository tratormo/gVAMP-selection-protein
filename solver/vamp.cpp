#include <vector>
#include <algorithm>
#include <iostream>
#include <mpi.h>
#include <cmath>
#include <numeric> // contains std::accumulate
#include <random>
#include <omp.h>
#include <fstream>
#include <cfloat>
#include "na_lut.hpp"
#include "dotp_lut.hpp"
#include "vamp.hpp"
#include "data.hpp"
// (the probit and Huber models of the gVAMP code base are not part of this release)
//
#include "utilities.hpp"
#include <boost/math/distributions/students_t.hpp> // contains Student's t distribution needed for pvals calculation
#include <stdexcept>


// ============================================================
// File-scope EM stats tracking (for aggregated K-group prints)
// ------------------------------------------------------------
// updatePrior() writes a summary into g_em_stats[group] instead
// of printing per-group lines. The caller resizes g_em_stats to
// K before each K-loop and prints one aggregate line afterwards.
// ============================================================
namespace {
struct EMStats {
    int    iters = 0;
    double dist_probs = 0.0;
    double dist_vars = 0.0;
    double lambda = 0.0;
    double lambda_data = 0.0;
    bool   has_lambda_data = false;
};
std::vector<EMStats> g_em_stats;
} // namespace


//******************
//  CONSTRUCTORS 
//******************



// -> DESCRIPTION:
//
//      constructor in which all parameters are passed from an Options class
//
vamp::vamp(int M, double gam1, double gamw, std::vector<double> true_signal, int rank, Options opt):
    M(M),
    K(opt.get_K()),
    C(opt.get_C()),
    T(opt.get_T()),
    gam1(gam1),
    gamw(gamw),
    gam2(0),
    eta1(0),
    eta2(0),
    rho(opt.get_rho()),
    rho_EM(opt.get_rho_EM()),
    probs(opt.get_probs()),
    EM_parameters(opt.get_EM_parameters()),
    prior_distribution(opt.get_prior_distribution()),
    out_dir(opt.get_out_dir()),
    out_name(opt.get_out_name()),
    learn_vars(opt.get_learn_vars()),
    seed(opt.get_seed()),
    sigma_init(opt.get_sigma_init()),
    merge_factor(opt.get_merge_factor()),
    true_signal(true_signal),
    model(opt.get_model()),
    redglob(opt.get_redglob()),
    init_est(opt.get_init_est()),
    use_freeze(opt.get_use_freeze()),
    freeze_index_file(opt.get_freeze_index_file()),
    estimate_file(opt.get_estimate_file()),
    store_pvals(opt.get_store_pvals()),
    gamma1_damp(opt.get_gamma1_damp()),
    gamma2_damp(opt.get_gamma2_damp()),
    rescale_iterate(opt.get_rescale_iterate()),
    rank(rank),
    use_lmmse_damp(opt.get_use_lmmse_damp()){
    N = opt.get_N();
    Mt = opt.get_Mt();
    max_iter = opt.get_iterations();
    x1_hat = std::vector<double> (M, 0.0);
    x2_hat = std::vector<double> (M, 0.0);
    p1 = std::vector<double> (N, 0.0);
    r1 = std::vector<double> (M, 0.0);
    r2 = std::vector<double> (M, 0.0);
    EM_max_iter = opt.get_EM_max_iter();
    EM_err_thr = opt.get_EM_err_thr();
    CG_max_iter = opt.get_CG_max_iter();
    stop_criteria_thr = opt.get_stop_criteria_thr();
    vars = opt.get_vars();
    probit_var = opt.get_probit_var();

    gam1_init = opt.get_gam1_init();
    gamw_init = opt.get_gamw_init();
    r1_init_file = opt.get_estimate_file(); 

    initialize_prior(this->probs, this->vars, N, Mt, rank);

    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    // Initialize validation-based noise precision to match training init
    gamw_val = gamw;
}


//*********************************
// VAMP - MAIN INFERENCE PROCEDURE
//*********************************
std::vector<double> vamp::infere( data* dataset ){

    y = (*dataset).get_phen();
    group_assignments = (*dataset).get_group_assignments();

    for (int i=0; i<vars.size(); i++){
        for (int j=0; j<vars[i].size(); j++) {
            vars[i][j] *= N;
        }
    }

    if (use_cross_val == 1){
        SB_cross = (int) (0.98 * (*dataset).get_mbytes());
        if (rank == 0){
            std::cout << "N_cross = " << N - 4*SB_cross << std::endl;
            std::cout << "N - N_cross = " << 4*SB_cross << std::endl;
        }
        for (int i=0; i<vars.size(); i++) {
            for (int j=0; j<vars[i].size(); j++) {
                vars[i][j] *= (double) (4*SB_cross) / (double) N;
            }
        }
    }


    
    if (!strcmp(model.c_str(), "linear"))
        return infere_linear(dataset);
    else
        throw "invalid model specification!";

    return std::vector<double> (M, 0.0);
}



//**************
// VAMP LINEAR 
//**************
std::vector<double> vamp::infere_linear(data* dataset){

    int Nold;
    double prev_R2_cross = -1;
    double rho_cross;
    if (use_cross_val == 1){
        SBglob = 0;
        LBglob = SB_cross;
        redglob = 1;
        Nold = N;
        N = 4*SB_cross;
    }

    std::vector<double> freeze_ind;
    if (use_freeze == 1)
        freeze_ind = read_vec_from_file(freeze_index_file, M, (*dataset).get_S());

    std::vector<double> x1_hat_d(M, 0.0);
    std::vector<double> x1_hat_d_prev(M, 0.0);
    double gam1_old = gam1;
    double gam2_old = gam2;
    double gamw_old = gamw;
    std::vector<double> x1_hat_stored(M, 0.0);
    std::vector<double> x2_hat_stored(M, 0.0);
    std::vector<double> x1_hat_prev(M, 0.0);
    std::vector<double> x2_hat_prev(M, 0.0);
    alpha1 = 0;

    y = (*dataset).filter_pheno();   // class member, set once, never touched again
    y_res = y; y_res.resize(4 * (*dataset).get_mbytes(), 0.0);   // zero padding: the products with the genotype matrix read whole bytes of a .bed row (four people)

    if (sigma_init == 0.0) {
        r1 = std::vector<double>(M, 0.0);
    } else {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<double> dist(0.0, std::sqrt(sigma_init));
        r1 = std::vector<double>(M);
        for (int i = 0; i < M; ++i)
            r1[i] = dist(gen);
    }

if (gam1_init != -1){
        gam1 = gam1_init;
        gamw = gamw_init;
        std::vector<double> r1_init = mpi_read_vec_from_file(r1_init_file, M, (*dataset).get_S());
        for (int i=0; i<M; i++)
            r1_init[i] /= sqrt(N);
        // [BLOCK SVD] On-disk iterates are in original coords; rotate to rotated.
        if (dataset->using_block_rotation())
            r1_init = dataset->rotate_to_rotated(r1_init);
        r1 = r1_init;
    }

    if (init_est == 1){
        std::vector<double> x_est;
        int pos_dot = estimate_file.find(".");
        std::string end_est_file_name = estimate_file.substr(pos_dot + 1);
        if (end_est_file_name == "bin")
            x_est = mpi_read_vec_from_file(estimate_file, M, (*dataset).get_S());
        else
            x_est = read_vec_from_file(estimate_file, M, (*dataset).get_S());

        for (int i0 = 0; i0 < x_est.size(); i0++)
            x_est[i0] *= sqrt( (double) N );

        // [BLOCK SVD] On-disk iterates are in original coords; rotate to rotated.
        if (dataset->using_block_rotation())
            x_est = dataset->rotate_to_rotated(x_est);

        x1_hat = x_est;
        r1 = x_est;
    }

    // ========== Initialize covariate handling ==========
    double start_cov_init = MPI_Wtime();
    std::vector<double> y_residualized = y;
    
    if (C > 0) {
        compute_ZTZ_inverse(dataset);
        if (!ZTZ_inv.empty()) {
            std::vector<double> ZTy = dataset->ZTx(y);
            cov_eff = mat_vec_mult(ZTZ_inv, ZTy);
            if (rank == 0) {
                std::cout << "Initial covariate effects (OLS on y): ";
                for (int j = 0; j < std::min(C, 5); j++)
                    std::cout << cov_eff[j] << " ";
                if (C > 5) std::cout << "...";
                std::cout << std::endl;
            }
            std::vector<double> Zg = dataset->Zx(cov_eff);
            double ss_total = 0.0, ss_res_cov = 0.0;
            for (int i = 0; i < N; i++) {
                ss_total += y[i] * y[i];
                ss_res_cov += (y[i] - Zg[i]) * (y[i] - Zg[i]);
            }
            if (rank == 0)
                std::cout << "Initial R2 (covariates only) = " << 1.0 - ss_res_cov / ss_total << std::endl;
        }
        double end_cov_init = MPI_Wtime();
        if (rank == 0)
            std::cout << "cov_init took " << end_cov_init - start_cov_init << " seconds." << std::endl;
    }

    // EM aggregate summary helper (used by K-loops over updatePrior).
    // Reads file-scope g_em_stats which updatePrior populates per group.
    auto print_em_summary = [this](const std::string& tag) {
        if (rank != 0) return;
        if (g_em_stats.empty()) return;
        const int kMaxGroupsToPrint = 20;
        int n_groups = (int)g_em_stats.size();
        int n_show = std::min(n_groups, kMaxGroupsToPrint);
        // Aggregate stats across ALL groups (cheap, K integers/doubles).
        double max_dp = g_em_stats[0].dist_probs;
        double max_dv = g_em_stats[0].dist_vars;
        int max_iters = g_em_stats[0].iters;
        int min_iters = g_em_stats[0].iters;
        for (int g = 1; g < n_groups; g++){
            max_dp = std::max(max_dp, g_em_stats[g].dist_probs);
            max_dv = std::max(max_dv, g_em_stats[g].dist_vars);
            max_iters = std::max(max_iters, g_em_stats[g].iters);
            min_iters = std::min(min_iters, g_em_stats[g].iters);
        }
        std::cout << "[EM " << tag << "] K=" << n_groups
                  << " iters=[" << min_iters << "," << max_iters << "]"
                  << " max_dist_probs=" << max_dp
                  << " max_dist_vars=" << max_dv;
        if (n_groups > kMaxGroupsToPrint)
            std::cout << " (showing first " << kMaxGroupsToPrint << " of " << n_groups << ")";
        std::cout << " iters/group=[";
        for (int g = 0; g < n_show; g++){
            if (g) std::cout << ",";
            std::cout << g_em_stats[g].iters;
        }
        if (n_groups > kMaxGroupsToPrint) std::cout << ",...";
        std::cout << "] lambda=[";
        for (int g = 0; g < n_show; g++){
            if (g) std::cout << ",";
            std::cout << g_em_stats[g].lambda;
        }
        if (n_groups > kMaxGroupsToPrint) std::cout << ",...";
        std::cout << "]";
        if (g_em_stats[0].has_lambda_data) {
            std::cout << " data_lambda=[";
            for (int g = 0; g < n_show; g++){
                if (g) std::cout << ",";
                std::cout << g_em_stats[g].lambda_data;
            }
            if (n_groups > kMaxGroupsToPrint) std::cout << ",...";
            std::cout << "]";
        }
        std::cout << std::endl;
    };

    // ================================================================
    //                    MAIN VAMP ITERATION LOOP
    // ================================================================
    double v2_prev = 0.0;
    double v1_prev = 0.0;
    std::vector<double> r2_prev_damped(M, 0.0);
    std::vector<double> r1_prev_damped(M, 0.0);
    for (int it = 1; it <= max_iter; it++)
    {    

        // %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        // %%%%%%%%%%% Denoising step %%%%%%%%%%%%%%
        // %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

        double start_denoising = MPI_Wtime();

        if (rank == 0)
            std::cout << std::endl << "********************" << std::endl << "iteration = "<< it << std::endl << "********************" << std::endl << "->DENOISING" << std::endl;

        x1_hat_prev = x1_hat;

        probs_before = probs;
        vars_before = vars;
        
        if (rank == 0) {
            // Cap the per-group dump at 20 groups to keep the log manageable
            // when K is large (otherwise these two lines alone can be hundreds
            // of MB per iteration).
            const int kMaxGroupsToPrint = 20;
            int n_vars_show  = std::min((int)vars.size(),  kMaxGroupsToPrint);
            int n_probs_show = std::min((int)probs.size(), kMaxGroupsToPrint);
            std::cout << "initial variances = ";
            for (int i = 0; i < n_vars_show; i++){
                for (int j = 0; j < vars[i].size(); j++) {
                    std::cout << vars[i][j];
                    if (j < vars[i].size() - 1) std::cout << ',';
                }
                if (i < n_vars_show - 1) std::cout << '@';
            }
            if ((int)vars.size() > kMaxGroupsToPrint)
                std::cout << " ... [+" << ((int)vars.size() - kMaxGroupsToPrint) << " more groups]";
            std::cout << std::endl << "initial probabilities= ";
            for (int i = 0; i < n_probs_show; i++){
                for (int j = 0; j < probs[i].size(); j++) {
                    std::cout << probs[i][j];
                    if (j < probs[i].size() - 1) std::cout << ',';
                }
                if (i < n_probs_show - 1) std::cout << '@';
            }
            if ((int)probs.size() > kMaxGroupsToPrint)
                std::cout << " ... [+" << ((int)probs.size() - kMaxGroupsToPrint) << " more groups]";
            std::cout << std::endl;
        }

        double alpha1_prev = alpha1;

        // ========== Always run denoiser once ==========

        for (int i = 0; i < M; i++)
            x1_hat[i] = g1(r1[i], gam1, group_assignments[i]);

        if (it==1 && init_est==1)
            x1_hat = r1;

        double sum_d = 0;
        for (int i=0; i<M; i++){
            x1_hat_d[i] = g1d(r1[i], gam1, group_assignments[i]);
            if (!use_freeze || (use_freeze && freeze_ind[i]==0))
                sum_d += x1_hat_d[i];
        }
        MPI_Barrier(MPI_COMM_WORLD);

        alpha1 = 0;
        MPI_Allreduce(&sum_d, &alpha1, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        alpha1 /= Mt;
        double alpha_min = 1e-6;
        if (alpha1 < alpha_min) {
            if (rank == 0)
                std::cout << "WARNING: alpha1 = " << alpha1 << " clamped to " << alpha_min
                        << " (T=" << T << ")" << std::endl;
            alpha1 = alpha_min;
        }
        eta1 = gam1 / alpha1;
        double eta_max_den = 1e10;
        if (eta1 > eta_max_den) {
            if (rank == 0)
                std::cout << "WARNING: eta1 = " << eta1 << " clamped to " << eta_max_den << std::endl;
            eta1 = eta_max_den;
        }
        if (rank == 0)
            std::cout << "alpha1 = " << alpha1 << std::endl;

        // ========== Optional: variance re-estimation loop (off: auto_var_max_iter = 0) ==========
        int it_revar = 0;
        double gam1_reEst_prev;
        for (; it_revar < auto_var_max_iter && it > 1; it_revar++){

            gam1_reEst_prev = gam1;

            std::vector<double> x1_hat_m_r1 = x1_hat;
            for (int i0 = 0; i0 < x1_hat_m_r1.size(); i0++)
                x1_hat_m_r1[i0] -= r1[i0];

            gam1 = std::min(std::max(1.0 / (1.0/eta1 + l2_norm2(x1_hat_m_r1, 1)/Mt), gamma_min), gamma_max);

            g_em_stats.assign(K, EMStats{});
            for (int group = 0; group < K; group++)
                updatePrior(group, 1);
            print_em_summary("revar=" + std::to_string(it_revar));

            // Recompute denoiser with updated gam1
            if (prior_distribution == "gaussian_mixture_cutoff")
                compute_group_cutoffs(r1, gam1, group_assignments);

            for (int i = 0; i < M; i++)
                x1_hat[i] = g1(r1[i], gam1, group_assignments[i]);

            sum_d = 0;
            for (int i=0; i<M; i++){
                x1_hat_d[i] = g1d(r1[i], gam1, group_assignments[i]);
                if (!use_freeze || (use_freeze && freeze_ind[i]==0))
                    sum_d += x1_hat_d[i];
            }
            MPI_Barrier(MPI_COMM_WORLD);
            alpha1 = 0;
            MPI_Allreduce(&sum_d, &alpha1, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            alpha1 /= Mt;
            if (alpha1 < alpha_min) alpha1 = alpha_min;
            eta1 = gam1 / alpha1;
            if (eta1 > eta_max_den) eta1 = eta_max_den;

            if (rank == 0)
                std::cout << "[revar] it_revar = " << it_revar << ": gam1 = " << gam1 << std::endl;

            if (abs(gam1 - gam1_reEst_prev) < 1e-3)
                break;
        }

        gam1s.push_back(gam1);

        if (rank == 0)
            std::cout << "A total of " << std::max(it_revar, 1) << " variance and prior tuning iterations were performed" << std::endl;
        // ========== EM dampening of prior parameters (rho_EM = 1, the value of the pipeline: no change) ==========
        if (it > 1) {
            if (rank == 0)
                std::cout << "dampen EM, rho_EM = " << rho_EM << std::endl;
            for (size_t i = 0; i < probs.size(); ++i) {
                for (size_t j = 0; j < probs[i].size(); ++j)
                    probs[i][j] = rho_EM * probs[i][j] + (1-rho_EM) * probs_before[i][j];
                for (size_t j = 0; j < vars[i].size(); ++j)
                    vars[i][j]  = rho_EM * vars[i][j]  + (1-rho_EM) * vars_before[i][j];
            }
        }

        // ========== Compute z1 for evaluation ==========
        double start_z1= MPI_Wtime();
        if (use_cross_val == 1)
            z1 = (*dataset).Ax(x1_hat.data(), SBglob, LBglob);
        else
            z1 = (*dataset).Ax(x1_hat.data());
        double end_z1= MPI_Wtime();
        if (rank == 0)
            std::cout << "time needed to calculate z1 = " << end_z1 - start_z1 << " seconds" << std::endl;

        // ========== RESCALING x1_hat ==========
        // The scale c1 is taken from the validation set when there is one (unbiased)
        double c1 = 1.0;
        double c1_train = compute_optimal_scale(z1, y_res);
        if (rank == 0) std::cout << "rescale_iterate = " << rescale_iterate << " c1_train = " << c1_train << std::endl;
        if (rescale_iterate == 1) {
            if (dataset_val_) {
                // Compute c1 from validation set (unbiased — x1_hat independent of val data)
                double sf_val = sqrt((double)N_val_) / sqrt((double)N);
                std::vector<double> x1s_val(M);
                for (int i = 0; i < M; i++) x1s_val[i] = x1_hat[i] * sf_val;
                // [BLOCK SVD] x1_hat is in rotated coords; dataset_val_ has no rotations,
                // so rotate to original before feeding into its Ax.
                if (dataset->using_block_rotation())
                    x1s_val = dataset->rotate_to_original(x1s_val);
                std::vector<double> z1_val = dataset_val_->Ax(x1s_val.data());
                double z_dot_y = 0.0, z_norm2 = 0.0;
                if (C > 0 && !cov_eff.empty() && has_val_cov_) {
                    std::vector<double> zc_val = dataset_val_->Zx(cov_eff);
                    for (int i = 0; i < N_val_; i++) {
                        double y_res_val_i = y_val_[i] - zc_val[i];
                        z_dot_y += z1_val[i] * y_res_val_i;
                        z_norm2 += z1_val[i] * z1_val[i];
                    }
                } else {
                    for (int i = 0; i < N_val_; i++) {
                        z_dot_y += z1_val[i] * y_val_[i];
                        z_norm2 += z1_val[i] * z1_val[i];
                    }
                }
                c1 = (z_norm2 > 1e-15) ? z_dot_y / z_norm2 : 1.0;
                if (rank == 0) std::cout << "[rescale x1] c1_val = " << c1 << std::endl;
            } else {
                c1 = c1_train;
            }
            double c1_min = -1e5, c1_max = 1e5;
            if (std::isnan(c1) || std::isinf(c1)) {
                if (rank == 0) std::cout << "[rescale x1] c1 is nan/inf, skipping" << std::endl;
                c1 = 1.0;
            } else if (c1 < c1_min || c1 > c1_max) {
                if (rank == 0) std::cout << "[rescale x1] c1 = " << c1 << " clamped" << std::endl;
                c1 = std::max(c1_min, std::min(c1_max, c1));
            }
            if (c1 < 0 && rank == 0)
                std::cout << "WARNING: c1 = " << c1 << " is negative" << std::endl;
            if (rank == 0) std::cout << "[rescale x1] c1 = " << c1 << std::endl;
            for (int i = 0; i < M; i++) x1_hat[i] *= c1;
            for (int i = 0; i < N; i++) z1[i] *= c1;
        }

        std::string filepath_out_z1 = out_dir + out_name + "_z1_it_" + std::to_string(it) + ".csv";
        store_vec_to_file(filepath_out_z1, z1);
        if (rank == 0) std::cout << "filepath_out_z1 = " << filepath_out_z1 << std::endl;
        if (rank == 0) std::cout << "rho = " << rho << std::endl;

        // ========== Saving x1_hat and r1 ==========
        double scale = sqrt(N);
        double start_saving = MPI_Wtime();
        std::string filepath_out = out_dir + out_name + "_it_" + std::to_string(it) + ".bin";
        int S = (*dataset).get_S();
        for (int i0=0; i0<x1_hat_stored.size(); i0++)
            x1_hat_stored[i0] = x1_hat[i0] / scale;
        // [BLOCK SVD] Disk format is original coords; rotate back before writing.
        if (dataset->using_block_rotation())
            x1_hat_stored = dataset->rotate_to_original(x1_hat_stored);
        mpi_store_vec_to_file(filepath_out, x1_hat_stored, S, M);
        if (rank == 0) std::cout << "x1_hat filepath_out is " << filepath_out << std::endl;

        std::string filepath_out_r1 = out_dir + out_name + "_r1_it_" + std::to_string(it) + ".bin";
        std::vector<double> r1_stored = r1;
        for (int i0=0; i0<r1_stored.size(); i0++)
            r1_stored[i0] = r1[i0] / scale;
        if (dataset->using_block_rotation())
            r1_stored = dataset->rotate_to_original(r1_stored);
        mpi_store_vec_to_file(filepath_out_r1, r1_stored, S, M);
        if (rank == 0) std::cout << "r1 filepath_out is " << filepath_out_r1 << std::endl;
        double end_saving = MPI_Wtime();
        if (rank == 0)
            std::cout << "time needed to save beta1 to an external file = " << end_saving - start_saving << " seconds" << std::endl;

        // ========================================================
        //  MESSAGE DAMPENING: Denoiser -> LMMSE
        // ========================================================
        // Onsager value first, capped by an empirical value that is stabilised with the validation set
        //
        // Training residual (biased low by overfitting in M >> N regime)
        double local_resid_sq = 0.0;
        for (int i = 0; i < N; i++) {
            double resid = y_res[i] - z1[i];
            local_resid_sq += resid * resid;
        }
        double residual_var = local_resid_sq / N;

        // Primary: raw Onsager (alpha1 NOT adjusted by c1)
        double eta1_onsager = gam1 / alpha1;
        double eta1_empirical = -1.0;

        if (dataset_val_) {
            // Validation-stabilized empirical cap:
            //   noise_var_val = 1/gamw_val = σ² + MSE₂ (biased high, from prev iteration)
            //   residual_var  = training residual        (biased low by overfitting)
            //   Both biases push gap downward → conservative (safe direction)
            double noise_var_val = 1.0 / gamw_val;
            double gap = residual_var - noise_var_val;

            if (gap > 1e-10) {
                double mse_est = gap * (double)N / (double)Mt;
                eta1_empirical = 1.0 / mse_est;
                eta1 = std::min(eta1_onsager, eta1_empirical);
            } else {
                // gap <= 0: training residual < validation noise estimate
                // → overfitting dominates or converged → pure Onsager
                eta1 = eta1_onsager;
            }

            if (rank == 0) {
                std::cout << "eta1_onsager = " << eta1_onsager
                          << ", eta1_empirical = " << eta1_empirical
                          << ", eta1_used = " << eta1 << std::endl;
                std::cout << "residual_var = " << residual_var
                          << ", noise_var_val = " << noise_var_val
                          << ", gap = " << gap
                          << ", gamw_val = " << gamw_val
                          << ", gamw = " << gamw << std::endl;
            }
        } else {
            // No validation set available: pure Onsager
            eta1 = eta1_onsager;
            if (rank == 0) {
                std::cout << "eta1_onsager = " << eta1_onsager
                          << ", eta1_used = " << eta1
                          << " [no val set, pure Onsager]" << std::endl;
                std::cout << "residual_var = " << residual_var
                          << ", gamw = " << gamw << std::endl;
            }
        }

        double gam2_new = std::min(std::max(eta1 - gam1, gamma_min), gamma_max);
        eta1  = gam2_new + gam1;  // consistency after clamping
        double v2_new = 1.0 / gam2_new;
        std::vector<double> r2_new(M);
        for (int i = 0; i < M; i++)
            r2_new[i] = (eta1 * x1_hat[i] - gam1 * r1[i]) / gam2_new;

        if (it > 1) {
            double v2_damped = rho * v2_new + (1.0 - rho) * v2_prev;
            gam2 = 1.0 / v2_damped;
            for (int i = 0; i < M; i++)
                r2[i] = rho * r2_new[i] + (1.0 - rho) * r2_prev_damped[i];
        } else {
            gam2 = gam2_new;
            r2 = r2_new;
        }
        v2_prev = 1.0/gam2;
        r2_prev_damped = r2;

            if (rank == 0) {
                std::cout << "eta1 = " << eta1 << std::endl;
                std::cout << "gam2_new (undamped) = " << gam2_new << std::endl;
                std::cout << "gam2 (damped) = " << gam2 << std::endl;
            }
            double xi = std::min(2 * std::min(alpha1, alpha2), 1.0);

            // // true gam2 diagnostic (commented out: no access to true_signal in production)
            // double se_dev = 0;
            // for (int i0=0; i0<M; i0++)
            //     se_dev += (r2[i0] - scale*true_signal[i0])*(r2[i0] - scale*true_signal[i0]);
            // double se_dev_total = 0;
            // MPI_Allreduce(&se_dev, &se_dev_total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            // if (rank == 0)
            //     std::cout << "true gam2 = " << Mt / se_dev_total << std::endl;

            double start_prior_up = MPI_Wtime();
            if (auto_var_max_iter == 0 || it <=1) {
                g_em_stats.assign(K, EMStats{});
                for (int group = 0; group < K; group++)
                    updatePrior(group, 1);
                print_em_summary("post_dampen");
            }
            double end_prior_up = MPI_Wtime();
            if (rank == 0)
                std::cout << "time needed to calculate conditional expectation = " << end_prior_up - start_prior_up << " seconds" << std::endl;
            err_measures(dataset, 1);
            double end_denoising = MPI_Wtime();
            if (rank == 0)
                std::cout << "denoising step took " << end_denoising - start_denoising << " seconds." << std::endl;


        // %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        // %%%%%%%%%% LMMSE step %%%%%%%%%%%%%%
        // %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

        if (C > 0 && !cov_eff.empty()) {
            std::vector<double> Zg = dataset->Zx(cov_eff);
            for (int i = 0; i < N; i++)
                y_res[i] = y[i] - Zg[i];
            if (rank == 0 && it == 1)
                std::cout << "Using residualized phenotype (y - Z @ gamma) for LMMSE" << std::endl;
        }

        // saving r2
        std::string filepath_out_r2 = out_dir + out_name + "_r2_it_" + std::to_string(it) + ".bin";
        std::vector<double> r2_stored = r2;
        for (int i0=0; i0<r2_stored.size(); i0++)
            r2_stored[i0] = r2[i0] / scale;
        if (dataset->using_block_rotation())
            r2_stored = dataset->rotate_to_original(r2_stored);
        mpi_store_vec_to_file(filepath_out_r2, r2_stored, S, M);
        if (rank == 0) std::cout << "r2 filepath_out is " << filepath_out_r2 << std::endl;

        double start_lmmse_step = MPI_Wtime();
        x2_hat_prev = x2_hat;  
        if (rank == 0)
            std::cout << "______________________" << std::endl << "->LMMSE" << std::endl;

        // ========== CG solve ==========
        double start_CG = MPI_Wtime();

        std::vector<double> v;
        if (use_cross_val == 1)
            v = (*dataset).ATx(y_res.data(), SBglob, LBglob);
        else
            v = (*dataset).ATx(y_res.data());

        for (int i = 0; i < M; i++)
            v[i] = gamw * v[i] + gam2 * r2[i];

        if (it == 1)
            x2_hat = precondCG_solver(v, std::vector<double>(M, 0.0), gamw, 1, dataset, redglob);
        else
            x2_hat = precondCG_solver(v, mu_CG_last, gamw, 1, dataset, redglob);
    

        // ========== RESCALING x2_hat ==========
        double c2 = 1.0;
        std::vector<double> z2 = (*dataset).Ax(x2_hat.data());
        double c2_train = compute_optimal_scale(z2, y_res);
        if (rank == 0) std::cout << "rescale_iterate = " << rescale_iterate << " c2_train = " << c2_train << std::endl;
        if (rescale_iterate == 1) {
            if (dataset_val_) {
                double sf_val = sqrt((double)N_val_) / sqrt((double)N);
                std::vector<double> x2s_val(M);
                for (int i = 0; i < M; i++) x2s_val[i] = x2_hat[i] * sf_val;
                // [BLOCK SVD] x2_hat is in rotated coords; rotate to original before val Ax.
                if (dataset->using_block_rotation())
                    x2s_val = dataset->rotate_to_original(x2s_val);
                std::vector<double> z2_val = dataset_val_->Ax(x2s_val.data());
                double z_dot_y = 0.0, z_norm2 = 0.0;
                if (C > 0 && !cov_eff.empty() && has_val_cov_) {
                    std::vector<double> zc_val = dataset_val_->Zx(cov_eff);
                    for (int i = 0; i < N_val_; i++) {
                        double y_res_val_i = y_val_[i] - zc_val[i];
                        z_dot_y += z2_val[i] * y_res_val_i;
                        z_norm2 += z2_val[i] * z2_val[i];
                    }
                } else {
                    for (int i = 0; i < N_val_; i++) {
                        z_dot_y += z2_val[i] * y_val_[i];
                        z_norm2 += z2_val[i] * z2_val[i];
                    }
                }
                c2 = (z_norm2 > 1e-15) ? z_dot_y / z_norm2 : 1.0;
                if (rank == 0) std::cout << "[rescale x2] c2_val = " << c2 << std::endl;
            } else {
                c2 = c2_train;
            }
            double c2_min = -1e5, c2_max = 1e5;
            if (std::isnan(c2) || std::isinf(c2)) {
                if (rank == 0) std::cout << "[rescale x2] c2 is nan/inf, skipping" << std::endl;
                c2 = 1.0;
            } else if (c2 < c2_min || c2 > c2_max) {
                if (rank == 0) std::cout << "[rescale x2] c2 = " << c2 << " clamped" << std::endl;
                c2 = std::max(c2_min, std::min(c2_max, c2));
            }
            if (c2 < 0 && rank == 0)
                std::cout << "WARNING: c2 = " << c2 << " is negative" << std::endl;
            if (rank == 0) std::cout << "[rescale x2] c2 = " << c2 << std::endl;
            for (int i = 0; i < M; i++) x2_hat[i] *= c2;
        }



        std::string filepath_out_x2 = out_dir + out_name + "_x2_hat_it_" + std::to_string(it) + ".bin";
        for (int i0=0; i0<x2_hat_stored.size(); i0++)
            x2_hat_stored[i0] = x2_hat[i0] / scale;
        if (dataset->using_block_rotation())
            x2_hat_stored = dataset->rotate_to_original(x2_hat_stored);
        mpi_store_vec_to_file(filepath_out_x2, x2_hat_stored, S, M);
        if (rank == 0) std::cout << "x2_hat filepath_out is " << filepath_out_x2 << std::endl;

        // ========== Update covariate effects ==========
        if (C > 0 && !ZTZ_inv.empty()) {
            update_covariate_effects(dataset, y);
            if (rank == 0) {
                std::string filepath_out_cov = out_dir + out_name + "_cov_eff_it_" + std::to_string(it) + ".txt";
                store_vec_to_file(filepath_out_cov, cov_eff);
                std::cout << "cov_eff filepath_out is " << filepath_out_cov << std::endl;
            }
        }

        double end_CG = MPI_Wtime();
        if (rank == 0) std::cout << "CG took " << end_CG - start_CG << " seconds." << std::endl;

        // ========== LMMSE Onsager (alpha2) ==========
        double start_onsager = MPI_Wtime();
        alpha2 = g2d_onsager(gam2, gamw, dataset);
        {
            double alpha_min = 1e-6;
            if (alpha2 < alpha_min) {
                if (rank == 0) std::cout << "WARNING: alpha2 = " << alpha2 << " clamped to " << alpha_min << std::endl;
                alpha2 = alpha_min;
            }
        }
        double end_onsager = MPI_Wtime();
        if (rank == 0) std::cout << "onsager took " << end_onsager - start_onsager << " seconds." << std::endl;

        if (rank == 0) std::cout << "alpha2 = " << alpha2 << std::endl;

        // ========== Onsager approximation diagnostic (printed only, not used by the algorithm) ==========
        if (it > 1){
            std::vector<double> r2_m_r2prev = r2;
            for (int i=0; i<M; i++) r2_m_r2prev[i] -= r2_prev[i];
            double onsager_approx = inner_prod(x2_hat, r2_m_r2prev, 1) / inner_prod(r2, r2_m_r2prev, 1);
            if (rank == 0) std::cout << "onsager approx = " << onsager_approx << std::endl;

            std::vector<double> Xr2 = (*dataset).Ax(r2.data());
            std::vector<double> r2_m_x2hat = r2;
            for (int i=0; i<M; i++) r2_m_x2hat[i] -= x2_hat[i];
            std::vector<double> Xx2hat_m_y = (*dataset).Ax(x2_hat.data());
            for (int i=0; i<N; i++) Xx2hat_m_y[i] -= y[i];
            double u1 = (l2_norm2(r2_m_x2hat,1) - 1.0/gam2 - l2_norm2(Xx2hat_m_y,0) + (double)N/(double)Mt/gamw) / Mt;
            double u2 = (inner_prod(r2,r2,1) - inner_prod(x2_hat,r2,1) - inner_prod(y, Xr2, 0) + inner_prod((*dataset).Ax(x2_hat.data()), Xr2,0))/Mt*2;
            double u3 = l2_norm2(r2,1)/Mt - l2_norm2(Xr2,0)/Mt;
            if (rank == 0){
                std::cout << "u1 = " << u1 << ", u2 = " << u2 << ", u3 = " << u3 << std::endl;
                double polyest1 = (-u2 + sqrt(u2*u2 - 4*u1*u3))/2/u3;
                double polyest2 = (-u2 - sqrt(u2*u2 - 4*u1*u3))/2/u3;
                std::cout << "polyest1 = " << polyest1 << ", polyest2 = " << polyest2 << std::endl;
                double polyest;
                if (u3<0) polyest = std::max(polyest1,polyest2);
                else polyest = std::min(polyest1,polyest2);
                std::cout << "extremum = " << -u2/2/u3 << std::endl;
                std::cout << "polyest = " << polyest << std::endl;
            }
        }

        r2_prev = r2;

        // ========================================================
        //  MESSAGE DAMPENING: LMMSE -> Denoiser
        // ========================================================
        eta2 = gam2 / alpha2;
        {
            double eta_max = 1e10;
            if (eta2 > eta_max) {
                if (rank == 0)
                    std::cout << "WARNING: eta2 = " << eta2 << " clamped to " << eta_max << std::endl;
                eta2 = eta_max;
            }
        }
        if (rank == 0)
            std::cout << "eta2= " << eta2 << std::endl;

        double gam1_new = std::min(std::max(eta2 - gam2, gamma_min), gamma_max);
        eta2 = gam1_new + gam2;  // consistency after clamping

        double v1_new = 1.0 / gam1_new;
        std::vector<double> r1_new(M);
        for (int i = 0; i < M; i++)
            r1_new[i] = (eta2 * x2_hat[i] - gam2 * r2[i]) / gam1_new;

        if (it > 1) {
            double v1_damped = rho * v1_new + (1.0 - rho) * v1_prev;
            gam1 = 1.0 / v1_damped;
            for (int i = 0; i < M; i++)
                r1[i] = rho * r1_new[i] + (1.0 - rho) * r1_prev_damped[i];
        } else {
            gam1 = gam1_new;
            r1 = r1_new;
        }
        v1_prev = 1.0/gam1;
        r1_prev_damped = r1;

        gam2s.push_back(gam2);

        if (rank == 0) {
            std::cout << "gam1_new (undamped) = " << gam1_new << std::endl;
            std::cout << "gam1 (damped) = " << gam1 << std::endl;
        }
        // // true gam1 diagnostic (commented out: no access to true_signal in production)
        // double se_dev1 = 0;
        // for (int i0=0; i0<M; i0++)
        //     se_dev1 += (r1[i0] - scale*true_signal[i0])*(r1[i0] - scale*true_signal[i0]);
        // double se_dev_total1 = 0;
        // MPI_Allreduce(&se_dev1, &se_dev_total1, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        // if (rank == 0) std::cout << "true gam1 = " << Mt / se_dev_total1 << std::endl;

        updateNoisePrec(dataset);
        err_measures(dataset, 2);
        
        double end_lmmse_step = MPI_Wtime();
        if (rank == 0) std::cout << "lmmse step took " << end_lmmse_step - start_lmmse_step << " seconds." << std::endl;

        if (rank == 0)
            std::cout << "total iteration time = " << end_denoising - start_denoising + end_lmmse_step - start_lmmse_step << std::endl;
        total_comp_time += end_denoising - start_denoising + end_lmmse_step - start_lmmse_step;
        if (rank == 0)
            std::cout << "total computation time so far = " << total_comp_time << std::endl;
        print_test_val_R2(it);
        if (rank == 0) std::cout << std::endl << std::endl;
    }

    if (store_pvals == 1){
        std::string filepath_out_pvals = out_dir + out_name + "_pvals.bin";
        std::vector<std::vector<double>> pvals = (*dataset).pvals_calc(std::vector<std::vector<double>>{z1}, y, std::vector<std::vector<double>>{x1_hat}, std::vector<std::string>{filepath_out_pvals});
        if (rank == 0) std::cout << "filepath_out_pvals = " << filepath_out_pvals << std::endl;
        if ((*dataset).get_bimfp() != ""){
            std::string filepath_out_pvals_LOCO = out_dir + out_name;
            std::vector<std::vector<double>> pvals_LOCO = (*dataset).pvals_calc_LOCO(std::vector<std::vector<double>>{z1}, y, std::vector<std::vector<double>>{x1_hat}, std::vector<std::string>{filepath_out_pvals_LOCO});
            if (rank == 0) std::cout << "filepath_out_pvals_LOCO = " << filepath_out_pvals_LOCO << std::endl;
        }
    }
    
    std::string filepath_out_gam1s = out_dir + out_name + "_gam1s.csv";
    store_vec_to_file(filepath_out_gam1s, gam1s);
    if (rank == 0) std::cout << "gam1s filepath_out is " << filepath_out_gam1s << std::endl;

    std::string filepath_out_gam2s = out_dir + out_name + "_gam2s.csv";
    store_vec_to_file(filepath_out_gam2s, gam2s);
    if (rank == 0) std::cout << "gam2s filepath_out is " << filepath_out_gam2s << std::endl;

    std::string filepath_out_R2trains = out_dir + out_name + "_R2trains.csv";
    store_vec_to_file(filepath_out_R2trains, R2trains);
    if (rank == 0) std::cout << "R2trains filepath_out is " << filepath_out_R2trains << std::endl;

    int maxR2trainsIndex = std::max_element(R2trains.begin(),R2trains.end()) - R2trains.begin();
    if (rank == 0) std::cout << "index of max train R2 iteration = " << maxR2trainsIndex << std::endl;

    MPI_Barrier(MPI_COMM_WORLD);
    return x1_hat_stored;          
}


void vamp::compute_group_cutoffs(const std::vector<double>& r1, double gam1,
                                  const std::vector<int>& group_assignments) {
    int num_groups = 0;
    for (int i = 0; i < M; i++)
        if (group_assignments[i] + 1 > num_groups)
            num_groups = group_assignments[i] + 1;
    int global_num_groups = 0;
    MPI_Allreduce(&num_groups, &global_num_groups, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    num_groups = global_num_groups;
    group_cutoffs.resize(num_groups, 0.0);
    int nprocs;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    for (int g = 0; g < num_groups; g++) {
        std::vector<double> local_abs_r1;
        for (int i = 0; i < M; i++)
            if (group_assignments[i] == g)
                local_abs_r1.push_back(std::abs(r1[i]));
        int local_count = (int)local_abs_r1.size();
        std::vector<int> all_counts(nprocs);
        MPI_Allgather(&local_count, 1, MPI_INT, all_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        int total_count = 0;
        std::vector<int> displs(nprocs, 0);
        for (int p = 0; p < nprocs; p++) { displs[p] = total_count; total_count += all_counts[p]; }
        std::vector<double> global_abs_r1;
        if (rank == 0) global_abs_r1.resize(total_count);
        MPI_Gatherv(local_abs_r1.data(), local_count, MPI_DOUBLE, global_abs_r1.data(), all_counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double cutoff = 0.0;
        if (rank == 0) {
            double spike_prob = probs[g][0];
            int n_zero = (int)std::floor(spike_prob * total_count);
            if (n_zero <= 0) cutoff = 0.0;
            else if (n_zero >= total_count) cutoff = *std::max_element(global_abs_r1.begin(), global_abs_r1.end());
            else { std::nth_element(global_abs_r1.begin(), global_abs_r1.begin() + n_zero - 1, global_abs_r1.end()); cutoff = global_abs_r1[n_zero - 1]; }
        }
        MPI_Bcast(&cutoff, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        group_cutoffs[g] = cutoff;
        if (rank == 0) {
            double spike_prob = probs[g][0];
            int n_zero = (int)std::floor(spike_prob * total_count);
            std::cout << "Group " << g << ": cutoff=" << cutoff << ", zeroing " << n_zero << "/" << total_count << " (" << 100.0*spike_prob << "%)" << std::endl;
        }
    }
}


double vamp::g1(double y, double gam1, int group) {
    if (prior_distribution == "gaussian_mixture" || prior_distribution == "gaussian_mixture_fixed_sparsity") {
        double sigma = 1.0 / gam1;
        const std::vector<double>& group_vars = vars[group];
        const std::vector<double>& group_probs = probs[group];
        double eta_max = *std::max_element(group_vars.begin(), group_vars.end());
        if (sigma < 1e-10 && sigma > -1e-10) return y;
        int L = group_probs.size();
        std::vector<double> log_z(L);
        double max_log_z = -DBL_MAX;
        for (int i = 0; i < L; i++) {
            double tau_j = group_vars[i] + sigma;
            double tau_max = eta_max + sigma;
            double log_prob = (group_probs[i] > 1e-300) ? log(group_probs[i]) : -690.0;
            log_z[i] = log_prob / T - 0.5 * log(tau_j) / T - 0.5 * y * y * (eta_max - group_vars[i]) / (tau_j * tau_max * T);
            if (log_z[i] > max_log_z) max_log_z = log_z[i];
        }
        double pk = 0.0, pkd = 0.0;
        for (int i = 0; i < L; i++) {
            double tau_j = group_vars[i] + sigma;
            double z = exp(log_z[i] - max_log_z);
            pk += z;
            pkd -= z / tau_j * y;
        }
        return y + sigma * pkd / pk;
    }
    else if (prior_distribution == "gaussian_mixture_cutoff") {
        double cutoff = group_cutoffs[group];
        if (std::abs(y) <= cutoff) return 0.0;
        double sigma = 1.0 / gam1;
        const std::vector<double>& group_vars = vars[group];
        const std::vector<double>& group_probs = probs[group];
        double eta_max = *std::max_element(group_vars.begin(), group_vars.end());
        if (sigma < 1e-10 && sigma > -1e-10) return y;
        int L = group_probs.size();
        std::vector<double> log_z(L);
        double max_log_z = -DBL_MAX;
        for (int i = 1; i < L; i++) {
            double tau_j = group_vars[i] + sigma;
            double tau_max = eta_max + sigma;
            double log_prob = (group_probs[i] > 1e-300) ? log(group_probs[i]) : -690.0;
            log_z[i] = log_prob / T - 0.5 * log(tau_j) / T - 0.5 * y * y * (eta_max - group_vars[i]) / (tau_j * tau_max * T);
            if (log_z[i] > max_log_z) max_log_z = log_z[i];
        }
        double pk = 0.0, pkd = 0.0;
        for (int i = 1; i < L; i++) {
            double tau_j = group_vars[i] + sigma;
            double z = exp(log_z[i] - max_log_z);
            pk += z; pkd -= z / tau_j * y;
        }
        return y + sigma * pkd / pk;
    }
    else { std::cout << "FATAL: prior " << prior_distribution << " not implemented"; exit(EXIT_FAILURE); }
}

double vamp::g1d(double y, double gam1, int group) {
    if (prior_distribution == "gaussian_mixture" || prior_distribution == "gaussian_mixture_fixed_sparsity") {
        double sigma = 1.0 / gam1;
        const std::vector<double>& group_vars = vars[group];
        const std::vector<double>& group_probs = probs[group];
        double eta_max = *std::max_element(group_vars.begin(), group_vars.end());
        if (sigma < 1e-10 && sigma > -1e-10) return 1.0;
        int L = group_probs.size();
        std::vector<double> log_z(L);
        double max_log_z = -DBL_MAX;
        for (int i = 0; i < L; i++) {
            double tau_j = group_vars[i] + sigma;
            double tau_max = eta_max + sigma;
            double log_prob = (group_probs[i] > 1e-300) ? log(group_probs[i]) : -690.0;
            log_z[i] = log_prob / T - 0.5 * log(tau_j) / T - 0.5 * y * y * (eta_max - group_vars[i]) / (tau_j * tau_max * T);
            if (log_z[i] > max_log_z) max_log_z = log_z[i];
        }
        double pk = 0.0, pkd = 0.0, pkdd = 0.0;
        for (int i = 0; i < L; i++) {
            double tau_j = group_vars[i] + sigma;
            double z = exp(log_z[i] - max_log_z);
            pk += z;
            double z_y_over_tau = z / tau_j * y;
            pkd -= z_y_over_tau;
            pkdd += z_y_over_tau / tau_j * y / T - z / tau_j;
        }
        double result = 1.0 + sigma * (pkdd / pk - pow(pkd / pk, 2) / T);
        return std::max(1e-10, std::min(1.0, result));
    }
    else if (prior_distribution == "gaussian_mixture_cutoff") {
        double cutoff = group_cutoffs[group];
        if (std::abs(y) <= cutoff) return 0.0;
        double sigma = 1.0 / gam1;
        const std::vector<double>& group_vars = vars[group];
        const std::vector<double>& group_probs = probs[group];
        double eta_max = *std::max_element(group_vars.begin(), group_vars.end());
        if (sigma < 1e-10 && sigma > -1e-10) return 1.0;
        int L = group_probs.size();
        std::vector<double> log_z(L);
        double max_log_z = -DBL_MAX;
        for (int i = 1; i < L; i++) {
            double tau_j = group_vars[i] + sigma;
            double tau_max = eta_max + sigma;
            double log_prob = (group_probs[i] > 1e-300) ? log(group_probs[i]) : -690.0;
            log_z[i] = log_prob / T - 0.5 * log(tau_j) / T - 0.5 * y * y * (eta_max - group_vars[i]) / (tau_j * tau_max * T);
            if (log_z[i] > max_log_z) max_log_z = log_z[i];
        }
        double pk = 0.0, pkd = 0.0, pkdd = 0.0;
        for (int i = 1; i < L; i++) {
            double tau_j = group_vars[i] + sigma;
            double z = exp(log_z[i] - max_log_z);
            pk += z;
            double z_y_over_tau = z / tau_j * y;
            pkd -= z_y_over_tau;
            pkdd += z_y_over_tau / tau_j * y / T - z / tau_j;
        }
        double result = 1.0 + sigma * (pkdd / pk - pow(pkd / pk, 2) / T);
        return std::max(1e-10, std::min(1.0, result));
    }
    else { std::cout << "FATAL: prior " << prior_distribution << " not implemented"; exit(EXIT_FAILURE); }
}

double vamp::g2d_onsager(double gam2, double tau, data* dataset) {
    std::mt19937 rd{seed + (long unsigned int) (*dataset).get_S()};
    std::bernoulli_distribution bern(0.5);
    bern_vec = std::vector<double> (M, 0.0);
    for (int i = 0; i < M; i++)
        bern_vec[i] = (2*bern(rd) - 1) / sqrt(Mt);
    invQ_bern_vec = precondCG_solver(bern_vec, tau, 0, dataset, redglob);
    double onsager = gam2 * inner_prod(bern_vec, invQ_bern_vec, 1);
    return onsager;    
}

void vamp::updateNoisePrec(data* dataset){
    std::vector<double> temp = (*dataset).Ax(x2_hat.data());
    for (int i = 0; i < N; i++) temp[i] -= y[i];
    double temp_norm2 = l2_norm2(temp, 0); 
    std::vector<double> trace_corr_vec_N, trace_corr_vec_M;
    if (redglob == 1){
        trace_corr_vec_N = (*dataset).Ax(invQ_bern_vec.data(), SBglob, LBglob);
        trace_corr_vec_M = (*dataset).ATx(trace_corr_vec_N.data(), SBglob, LBglob);
    } else {
        trace_corr_vec_N = (*dataset).Ax(invQ_bern_vec.data());
        trace_corr_vec_M = (*dataset).ATx(trace_corr_vec_N.data());
    }
    double trace_corr = inner_prod(bern_vec, trace_corr_vec_M, 1) * Mt;
    if (rank == 0){
        std::cout << "l2_norm2(temp) / N = " << temp_norm2 / N << std::endl;
        std::cout << "trace_correction / N = " << trace_corr / N << std::endl;
    }
    double gamw_new = (double)N / (temp_norm2 + trace_corr);
    gamw = std::max(gamma_min, std::min(gamma_max, gamw_new));
}


void vamp::updatePrior(int group, int verbose = 1) {
    // NOTE: per-group prints are gated behind verbose >= 2 so the K-loop
    // doesn't produce K duplicate blocks. Per-group summary stats are
    // written to g_em_stats[group] for the caller to aggregate.
    bool detailed = (verbose >= 2);

    if (prior_distribution == "gaussian_mixture") {
        std::vector<double> group_vars = vars[group];
        std::vector<double> group_probs = probs[group];
        double noise_var = 1 / gam1;
        double lambda = 1 - group_probs[0];
        std::vector<double> omegas = group_probs;
        for (int j = 1; j < omegas.size(); j++) omegas[j] /= lambda;
        int it;
        double last_dist_probs = 0.0, last_dist_vars = 0.0;
        for (it = 0; it < EM_max_iter; it++){
            double max_sigma = *std::max_element(group_vars.begin(), group_vars.end());
            std::vector<double> group_probs_prev = group_probs;
            std::vector<double> group_vars_prev = group_vars;
            std::vector<std::vector<double>> gammas, beta;
            std::vector<double> pin, v;
            for (int i = 0; i < M; i++){
                if (group_assignments[i] != group) continue;
                std::vector<double> temp, temp_gammas;
                for (int j = 1; j < group_probs.size(); j++){
                    double num = lambda * omegas[j] * exp(-pow(r1[i], 2) / 2 * (max_sigma - group_vars[j]) / (group_vars[j] + noise_var) / (max_sigma + noise_var)) / sqrt(group_vars[j] + noise_var) / sqrt(2 * M_PI);
                    double num_gammas = gam1 * r1[i] / (1 / group_vars[j] + gam1);   
                    temp.push_back(num); temp_gammas.push_back(num_gammas);
                }
                double sum_of_elems = std::accumulate(temp.begin(), temp.end(), decltype(temp)::value_type(0));
                for (int j = 0; j < temp.size(); j++) temp[j] /= sum_of_elems;
                beta.push_back(temp); gammas.push_back(temp_gammas);
                double temp_pin = 1 / (1 + (1-lambda) / sqrt(2 * M_PI * noise_var) * exp(-pow(r1[i], 2) / 2 * max_sigma / noise_var / (noise_var + max_sigma)) / sum_of_elems);
                pin.push_back(temp_pin);
            } 
            for (int j = 1; j < group_probs.size(); j++) v.push_back(1.0 / (1.0 / group_vars[j] + gam1));
            double lambda_total = accumulate(pin.begin(), pin.end(), 0.0);
            double Mt_group = 0, M_group = static_cast<double>(beta.size());
            MPI_Allreduce(&M_group, &Mt_group, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            double lambda_total_global = 0;
            MPI_Allreduce(&lambda_total, &lambda_total_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            lambda = lambda_total_global / Mt_group;
            if (rank == 0 && detailed) std::cout << "lambda = " << lambda << std::endl;
            for (int i = 0; i < beta.size(); i++)
                for (int j = 0; j < beta[i].size(); j++)
                    gammas[i][j] = beta[i][j] * (gammas[i][j] * gammas[i][j] + v[j]);
            double sum_of_pin = lambda_total_global;
            for (int j = 0; j < group_probs.size()-1; j++){
                double res = 0, res_gammas = 0;
                for (int i = 0; i < beta.size(); i++){ res += beta[i][j] * pin[i]; res_gammas += gammas[i][j] * pin[i]; }
                double res_gammas_total = 0, res_total = 0;
                MPI_Allreduce(&res_gammas, &res_gammas_total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(&res, &res_total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                if (learn_vars == 1) group_vars[j+1] = res_gammas_total / res_total;
                omegas[j+1] = res_total / sum_of_pin;
                group_probs[j+1] = lambda * omegas[j+1];
            }
            group_probs[0] = 1 - lambda;
            double distance_probs = 0, norm_probs = 0, distance_vars = 0, norm_vars = 0;
            for (int j = 0; j < group_probs.size(); j++){
                distance_probs += (group_probs[j] - group_probs_prev[j]) * (group_probs[j] - group_probs_prev[j]);
                norm_probs += group_probs[j] * group_probs[j];
                distance_vars += (group_vars[j] - group_vars_prev[j]) * (group_vars[j] - group_vars_prev[j]);
                norm_vars += group_vars[j] * group_vars[j];
            }
            double dist_probs = sqrt(distance_probs / norm_probs), dist_vars = sqrt(distance_vars / norm_vars);
            last_dist_probs = dist_probs;
            last_dist_vars = dist_vars;
            if (detailed && rank == 0) std::cout << "it = " << it << ": dist_probs = " << dist_probs << " & dist_vars = " << dist_vars << std::endl;
            if (dist_probs < EM_err_thr && dist_vars < EM_err_thr) break;   
        }
        if (detailed && rank == 0) std::cout << "Final number of prior EM iterations = " << std::min(it + 1, EM_max_iter) << " / " << EM_max_iter << std::endl;
        // Record per-group stats for aggregated print
        if (group >= 0 && group < (int)g_em_stats.size()) {
            g_em_stats[group].iters = std::min(it + 1, EM_max_iter);
            g_em_stats[group].dist_probs = last_dist_probs;
            g_em_stats[group].dist_vars = last_dist_vars;
            g_em_stats[group].lambda = lambda;
            g_em_stats[group].has_lambda_data = false;
        }
        for (int j = 0; j < group_vars.size(); j++){
            for (int k = j+1; k < group_vars.size(); k++){
                double denom = (group_vars[j] != 0) ? std::min(group_vars[j], group_vars[k]) : 1e-7;
                if (abs(group_vars[j] - group_vars[k]) / denom < merge_factor){
                    double sum2probs = group_probs[j] + group_probs[k];
                    group_vars.erase(group_vars.begin() + k); group_probs.erase(group_probs.begin() + k);
                    group_probs[j] = sum2probs; k--;
                }
            }
        }
        vars[group] = group_vars; probs[group] = group_probs;
    }
    else if (prior_distribution == "gaussian_mixture_fixed_sparsity") {
        std::vector<double> group_vars = vars[group];
        std::vector<double> group_probs = probs[group];
        double noise_var = 1 / gam1;
        double lambda = 1 - group_probs[0];
        std::vector<double> omegas = group_probs;
        for (int j = 1; j < omegas.size(); j++) omegas[j] /= lambda;
        int it;
        double last_dist_probs = 0.0, last_dist_vars = 0.0;
        double last_lambda_data = 0.0;
        for (it = 0; it < EM_max_iter; it++){
            double max_sigma = *std::max_element(group_vars.begin(), group_vars.end());
            std::vector<double> group_probs_prev = group_probs, group_vars_prev = group_vars;
            std::vector<std::vector<double>> gammas, beta;
            std::vector<double> pin, v;
            for (int i = 0; i < M; i++){
                if (group_assignments[i] != group) continue;
                std::vector<double> temp, temp_gammas;
                for (int j = 1; j < group_probs.size(); j++){
                    double num = lambda * omegas[j] * exp(-pow(r1[i], 2) / 2 * (max_sigma - group_vars[j]) / (group_vars[j] + noise_var) / (max_sigma + noise_var)) / sqrt(group_vars[j] + noise_var) / sqrt(2 * M_PI);
                    double num_gammas = gam1 * r1[i] / (1 / group_vars[j] + gam1);   
                    temp.push_back(num); temp_gammas.push_back(num_gammas);
                }
                double sum_of_elems = std::accumulate(temp.begin(), temp.end(), decltype(temp)::value_type(0));
                for (int j = 0; j < temp.size(); j++) temp[j] /= sum_of_elems;
                beta.push_back(temp); gammas.push_back(temp_gammas);
                double temp_pin = 1 / (1 + (1-lambda) / sqrt(2 * M_PI * noise_var) * exp(-pow(r1[i], 2) / 2 * max_sigma / noise_var / (noise_var + max_sigma)) / sum_of_elems);
                pin.push_back(temp_pin);
            } 
            for (int j = 1; j < group_probs.size(); j++) v.push_back(1.0 / (1.0 / group_vars[j] + gam1));
            double lambda_total = accumulate(pin.begin(), pin.end(), 0.0);
            double Mt_group = 0, M_group = static_cast<double>(beta.size());
            MPI_Allreduce(&M_group, &Mt_group, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            double lambda_total_global = 0;
            MPI_Allreduce(&lambda_total, &lambda_total_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            last_lambda_data = lambda_total_global / Mt_group;
            if (rank == 0 && detailed) std::cout << "lambda (fixed) = " << lambda << ", data suggests = " << last_lambda_data << std::endl;
            for (int i = 0; i < beta.size(); i++)
                for (int j = 0; j < beta[i].size(); j++)
                    gammas[i][j] = beta[i][j] * (gammas[i][j] * gammas[i][j] + v[j]);
            double sum_of_pin = lambda_total_global;
            for (int j = 0; j < group_probs.size()-1; j++){
                double res = 0, res_gammas = 0;
                for (int i = 0; i < beta.size(); i++){ res += beta[i][j] * pin[i]; res_gammas += gammas[i][j] * pin[i]; }
                double res_gammas_total = 0, res_total = 0;
                MPI_Allreduce(&res_gammas, &res_gammas_total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(&res, &res_total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                if (learn_vars == 1) group_vars[j+1] = res_gammas_total / res_total;
                omegas[j+1] = res_total / sum_of_pin;
                group_probs[j+1] = lambda * omegas[j+1];
            }
            group_probs[0] = 1 - lambda;
            double distance_probs = 0, norm_probs = 0, distance_vars = 0, norm_vars = 0;
            for (int j = 0; j < group_probs.size(); j++){
                distance_probs += (group_probs[j] - group_probs_prev[j]) * (group_probs[j] - group_probs_prev[j]);
                norm_probs += group_probs[j] * group_probs[j];
                distance_vars += (group_vars[j] - group_vars_prev[j]) * (group_vars[j] - group_vars_prev[j]);
                norm_vars += group_vars[j] * group_vars[j];
            }
            double dist_probs = sqrt(distance_probs / norm_probs), dist_vars = sqrt(distance_vars / norm_vars);
            last_dist_probs = dist_probs;
            last_dist_vars = dist_vars;
            if (detailed && rank == 0) std::cout << "it = " << it << ": dist_probs = " << dist_probs << " & dist_vars = " << dist_vars << std::endl;
            if (dist_probs < EM_err_thr && dist_vars < EM_err_thr) break;   
        }
        if (detailed && rank == 0) std::cout << "Final number of prior EM iterations = " << std::min(it + 1, EM_max_iter) << " / " << EM_max_iter << std::endl;
        if (group >= 0 && group < (int)g_em_stats.size()) {
            g_em_stats[group].iters = std::min(it + 1, EM_max_iter);
            g_em_stats[group].dist_probs = last_dist_probs;
            g_em_stats[group].dist_vars = last_dist_vars;
            g_em_stats[group].lambda = lambda;
            g_em_stats[group].lambda_data = last_lambda_data;
            g_em_stats[group].has_lambda_data = true;
        }
        for (int j = 0; j < group_vars.size(); j++){
            for (int k = j+1; k < group_vars.size(); k++){
                double denom = (group_vars[j] != 0) ? std::min(group_vars[j], group_vars[k]) : 1e-7;
                if (abs(group_vars[j] - group_vars[k]) / denom < merge_factor){
                    double sum2probs = group_probs[j] + group_probs[k];
                    group_vars.erase(group_vars.begin() + k); group_probs.erase(group_probs.begin() + k);
                    group_probs[j] = sum2probs; k--;
                }
            }
        }
        vars[group] = group_vars; probs[group] = group_probs;
    }
    else if (prior_distribution == "gaussian_mixture_cutoff") {
        std::vector<double> group_vars = vars[group];
        std::vector<double> group_probs = probs[group];
        double noise_var = 1 / gam1;
        double lambda = std::min(400.0/Mt, 1.0); 
        std::vector<double> omegas = group_probs;
        for (int j = 1; j < omegas.size(); j++) omegas[j] /= (1 - group_probs[0]);
        int it;
        double last_dist_probs = 0.0, last_dist_vars = 0.0;
        double last_lambda_data = 0.0;
        for (it = 0; it < EM_max_iter; it++){
            double max_sigma = *std::max_element(group_vars.begin(), group_vars.end());
            std::vector<double> group_probs_prev = group_probs, group_vars_prev = group_vars;
            std::vector<std::vector<double>> gammas, beta;
            std::vector<double> pin, v;
            for (int i = 0; i < M; i++){
                if (group_assignments[i] != group) continue;
                std::vector<double> temp, temp_gammas;
                for (int j = 1; j < group_probs.size(); j++){
                    double num = lambda * omegas[j] * exp(-pow(r1[i], 2) / 2 * (max_sigma - group_vars[j]) / (group_vars[j] + noise_var) / (max_sigma + noise_var)) / sqrt(group_vars[j] + noise_var) / sqrt(2 * M_PI);
                    double num_gammas = gam1 * r1[i] / (1 / group_vars[j] + gam1);   
                    temp.push_back(num); temp_gammas.push_back(num_gammas);
                }
                double sum_of_elems = std::accumulate(temp.begin(), temp.end(), decltype(temp)::value_type(0));
                for (int j = 0; j < temp.size(); j++) temp[j] /= sum_of_elems;
                beta.push_back(temp); gammas.push_back(temp_gammas);
                double temp_pin = 1 / (1 + (1-lambda) / sqrt(2 * M_PI * noise_var) * exp(-pow(r1[i], 2) / 2 * max_sigma / noise_var / (noise_var + max_sigma)) / sum_of_elems);
                pin.push_back(temp_pin);
            } 
            for (int j = 1; j < group_probs.size(); j++) v.push_back(1.0 / (1.0 / group_vars[j] + gam1));
            double lambda_total = accumulate(pin.begin(), pin.end(), 0.0);
            double Mt_group = 0, M_group = static_cast<double>(beta.size());
            MPI_Allreduce(&M_group, &Mt_group, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            double lambda_total_global = 0;
            MPI_Allreduce(&lambda_total, &lambda_total_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            last_lambda_data = lambda_total_global / Mt_group;
            if (rank == 0 && detailed) std::cout << "lambda (fixed) = " << lambda << ", data suggests = " << last_lambda_data << std::endl;
            for (int i = 0; i < beta.size(); i++)
                for (int j = 0; j < beta[i].size(); j++)
                    gammas[i][j] = beta[i][j] * (gammas[i][j] * gammas[i][j] + v[j]);
            double sum_of_pin = lambda_total_global;
            for (int j = 0; j < group_probs.size()-1; j++){
                double res = 0, res_gammas = 0;
                for (int i = 0; i < beta.size(); i++){ res += beta[i][j] * pin[i]; res_gammas += gammas[i][j] * pin[i]; }
                double res_gammas_total = 0, res_total = 0;
                MPI_Allreduce(&res_gammas, &res_gammas_total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(&res, &res_total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                if (learn_vars == 1) group_vars[j+1] = res_gammas_total / res_total;
                omegas[j+1] = res_total / sum_of_pin;
                group_probs[j+1] = lambda * omegas[j+1];
            }
            group_probs[0] = 1 - lambda;
            double distance_probs = 0, norm_probs = 0, distance_vars = 0, norm_vars = 0;
            for (int j = 0; j < group_probs.size(); j++){
                distance_probs += (group_probs[j] - group_probs_prev[j]) * (group_probs[j] - group_probs_prev[j]);
                norm_probs += group_probs[j] * group_probs[j];
                distance_vars += (group_vars[j] - group_vars_prev[j]) * (group_vars[j] - group_vars_prev[j]);
                norm_vars += group_vars[j] * group_vars[j];
            }
            double dist_probs = sqrt(distance_probs / norm_probs), dist_vars = sqrt(distance_vars / norm_vars);
            last_dist_probs = dist_probs;
            last_dist_vars = dist_vars;
            if (detailed && rank == 0) std::cout << "it = " << it << ": dist_probs = " << dist_probs << " & dist_vars = " << dist_vars << std::endl;
            if (dist_probs < EM_err_thr && dist_vars < EM_err_thr) break;   
        }
        if (detailed && rank == 0) std::cout << "Final number of prior EM iterations = " << std::min(it + 1, EM_max_iter) << " / " << EM_max_iter << std::endl;
        if (group >= 0 && group < (int)g_em_stats.size()) {
            g_em_stats[group].iters = std::min(it + 1, EM_max_iter);
            g_em_stats[group].dist_probs = last_dist_probs;
            g_em_stats[group].dist_vars = last_dist_vars;
            g_em_stats[group].lambda = lambda;
            g_em_stats[group].lambda_data = last_lambda_data;
            g_em_stats[group].has_lambda_data = true;
        }
        for (int j = 0; j < group_vars.size(); j++){
            for (int k = j+1; k < group_vars.size(); k++){
                double denom = (group_vars[j] != 0) ? std::min(group_vars[j], group_vars[k]) : 1e-7;
                if (abs(group_vars[j] - group_vars[k]) / denom < merge_factor){
                    double sum2probs = group_probs[j] + group_probs[k];
                    group_vars.erase(group_vars.begin() + k); group_probs.erase(group_probs.begin() + k);
                    group_probs[j] = sum2probs; k--;
                }
            }
        }
        vars[group] = group_vars; probs[group] = group_probs;
    }
}

std::vector<double> vamp::lmmse_mult(std::vector<double> v, double tau, data* dataset, int red){
    if (v == std::vector<double>(M, 0.0)) return std::vector<double>(M, 0.0);
    std::vector<double> res(M, 0.0);
    if (red == 0){
        size_t phen_size = 4 * (*dataset).get_mbytes();
        std::vector<double> res_temp(phen_size, 0.0);
        res_temp = (*dataset).Ax(v.data());
        res = (*dataset).ATx(res_temp.data());
    } else {
        size_t phen_size = 4 * LBglob;
        std::vector<double> res_temp(phen_size, 0.0);
        res_temp = (*dataset).Ax(v.data(), SBglob, LBglob);
        res = (*dataset).ATx(res_temp.data(), SBglob, LBglob);
    }
    for (int i = 0; i < M; i++){ res[i] *= tau; res[i] += gam2 * v[i]; }
    return res;
}

std::vector<double> vamp::precondCG_solver(std::vector<double> v, double tau, int denoiser, data* dataset, int red){
    std::vector<double> mu(M, 0.0);
    return precondCG_solver(v, mu, tau, denoiser, dataset, red);
}

std::vector<double> vamp::precondCG_solver(std::vector<double> v, std::vector<double> mu_start, double tau, int denoiser, data* dataset, int red){
    std::vector<double> diag(M, 1.0);
    // The preconditioner is one constant for all coordinates, tau * (N - 1) / N + gam2, so the
    // iterations are those of plain conjugate gradients.
    // The commented lines below are an alternative that is not used: a Jacobi preconditioner from
    // the block eigenvalues (in rotated coordinates the diagonal of the LMMSE matrix is about
    // tau * lambda_i + gam2).
    // if (dataset->using_block_rotation()) {
    //     std::vector<double> evals = dataset->get_block_evals_flat();
    //     for (int i = 0; i < M; i++) {
    //         diag[i] = tau * evals[i] + gam2;
    //     }
    // } else {
    //     double precond_scalar = tau * (N - 1.0) / N + gam2;
    //     for (int i = 0; i < M; i++) {
    //         diag[i] = precond_scalar;
    //     }
    // }
    
    double precond_scalar = tau * (N - 1.0) / N + gam2;
        for (int i = 0; i < M; i++) {
            diag[i] = precond_scalar;
        }

    std::vector<double> mu = mu_start;
    std::vector<double> d;
    std::vector<double> r = lmmse_mult(mu, tau, dataset, red);
    for (int i0=0; i0<M; i0++) r[i0] = v[i0] - r[i0];
    std::vector<double> z(M, 0.0);
    std::transform(r.begin(), r.end(), diag.begin(), z.begin(), std::divides<double>());
    std::vector<double> p = z;
    std::vector<double> Apalpha(M, 0.0), palpha(M, 0.0);
    double alpha, beta;
    double prev_onsager = 0;
    // CG print throttling: print iter 0, every 10th, on convergence, and last iter.
    for (int i = 0; i < CG_max_iter; i++){
        d = lmmse_mult(p, tau, dataset, red);
        alpha = inner_prod(r, z, 1) / inner_prod(d, p, 1);
        for (int j = 0; j < M; j++) palpha[j] = alpha * p[j];
        std::transform(mu.begin(), mu.end(), palpha.begin(), mu.begin(), std::plus<double>());
        if (denoiser == 0){
            double onsager = gam2 * inner_prod(v, mu, 1);
            double rel_err = (onsager != 0) ? abs((onsager - prev_onsager) / onsager) : 1;
            bool converged = (rel_err < 1e-8);
            bool should_print = (i == 0) || (i % 10 == 0) || converged || (i == CG_max_iter - 1);
            if (should_print && rank == 0)
                std::cout << "[CG onsager] it = " << i << ": relative error for onsager is " << std::setprecision(10) << rel_err << std::endl;
            if (converged) break;
            prev_onsager = onsager;
        }
        for (int j = 0; j < p.size(); j++) Apalpha[j] = d[j] * alpha;
        beta = pow(inner_prod(r, z, 1), -1);
        std::transform(r.begin(), r.end(), Apalpha.begin(), r.begin(), std::minus<double>());
        std::transform(r.begin(), r.end(), diag.begin(), z.begin(), std::divides<double>());
        beta *= inner_prod(r, z, 1);
        for (int j = 0; j < p.size(); j++) p[j] = z[j] + beta * p[j];
        double norm_v = sqrt(l2_norm2(v, 1));
        double norm_z = sqrt(l2_norm2(z, 1));
        double rel_err = sqrt(l2_norm2(r, 1)) / norm_v;
        double norm_mu = sqrt(l2_norm2(mu, 1));
        double err_tol = 1e-5;
        bool converged = (rel_err < err_tol);
        bool should_print = (i == 0) || (i % 10 == 0) || converged || (i == CG_max_iter - 1);
        if (should_print && rank == 0)
            std::cout << "[CG] it = " << i << ": ||r_it|| / ||RHS|| = " << std::setprecision(10) << rel_err << ", ||x_it|| = " << norm_mu << ", ||z|| / ||RHS|| = " << norm_z / norm_v << std::endl;
        if (converged) break;
    }
    if (denoiser == 1) mu_CG_last = mu;
    return mu;
}

void vamp::err_measures(data *dataset, int ind){
    double scale = 1.0 / (double) N;   // true_signal is all zeros unless --true-signal-files is given: the correlation and the signal error printed below are then nan
    if (ind == 1){
        double corr = inner_prod(x1_hat, true_signal, 1) / sqrt(l2_norm2(x1_hat, 1) * l2_norm2(true_signal, 1));
        if (rank == 0) std::cout << "correlation x1_hat = " << corr << std::endl;  
    } else if (ind == 2){
        double corr_2 = inner_prod(x2_hat, true_signal, 1) / sqrt(l2_norm2(x2_hat, 1) * l2_norm2(true_signal, 1));
        if (rank == 0) std::cout << "correlation x2_hat = " << corr_2 << std::endl;
    }
    std::vector<double> temp(M, 0.0);
    double l2_norm2_xhat;
    if (ind == 1){ for (int i=0; i<M; i++) temp[i] = sqrt(scale)*x1_hat[i] - true_signal[i]; l2_norm2_xhat = l2_norm2(x1_hat, 1)*scale; }
    else if (ind == 2){ for (int i=0; i<M; i++) temp[i] = sqrt(scale)*x2_hat[i] - true_signal[i]; l2_norm2_xhat = l2_norm2(x2_hat, 1)*scale; }
    double l2_signal_err = sqrt(l2_norm2(temp, 1) / l2_norm2(true_signal, 1));
    if (rank == 0) std::cout << "l2 signal error = " << l2_signal_err << std::endl;
    size_t phen_size = 4 * (*dataset).get_mbytes();
    std::vector<double> tempNest(phen_size, 0.0);
    if (redglob == 0){
        std::vector<double> Axest;
        if (ind == 1) { if (z1.size() > 0) Axest = z1; else Axest = (*dataset).Ax(x1_hat.data()); }
        else if (ind == 2) Axest = (*dataset).Ax(x2_hat.data());
        std::vector<double> full_pred = Axest;
        std::vector<double> cov_pred(N, 0.0);
        if (C > 0 && !cov_eff.empty()) { cov_pred = (*dataset).Zx(cov_eff); for (int i=0; i<N; i++) full_pred[i] += cov_pred[i]; }
        double ss_total=0, ss_res_full=0, ss_res_snp=0, ss_res_cov=0;
        for (int i=0; i<N; i++){
            ss_total += y[i]*y[i]; ss_res_full += (y[i]-full_pred[i])*(y[i]-full_pred[i]);
            ss_res_snp += (y[i]-Axest[i])*(y[i]-Axest[i]); ss_res_cov += (y[i]-cov_pred[i])*(y[i]-cov_pred[i]);
        }
        double R2_total = 1.0 - ss_res_full/ss_total;
        R2trains.push_back(R2_total);
        if (rank == 0) {
            std::cout << "R2 = " << R2_total << std::endl;
            if (C > 0 && !cov_eff.empty()) {
                std::cout << "R2_snp_only = " << 1.0 - ss_res_snp/ss_total << std::endl;
                std::cout << "R2_cov_only = " << 1.0 - ss_res_cov/ss_total << std::endl;
                std::cout << "R2_genetic (conditional on cov) = " << ((ss_res_cov > 0) ? (1.0 - ss_res_full/ss_res_cov) : (1.0 - ss_res_snp/ss_total)) << std::endl;
            }
        }
        // R2trains gets one value per call of this function: after the denoising step and after the
        //  LMMSE step of every iteration.
        for (int i=0; i<N; i++) tempNest[i] = -Axest[i] + y[i];
        double l2_pred_err = sqrt(l2_norm2(tempNest, 0) / l2_norm2(y, 0));
        if (rank == 0) std::cout << "l2 prediction error = " << l2_pred_err << ", tempNest_l2" << l2_norm2(tempNest, 0) << ", l2_y_filt" << l2_norm2(y, 0) << std::endl;
    } else {
        y = (*dataset).filter_pheno();
        std::vector<double> y_filt(phen_size, 0.0);
        std::vector<double> Axest;
        if (ind == 1) { if (z1.size() > 0) Axest = z1; else Axest = (*dataset).Ax(x1_hat.data(), SBglob, LBglob); }
        else if (ind == 2) Axest = (*dataset).Ax(x2_hat.data(), SBglob, LBglob);
        for (int i = SBglob; i < SBglob + LBglob; i++)
            for (int k=0; k<4; k++){ tempNest[4*i+k] = -Axest[4*i+k] + y[4*i+k]; y_filt[4*i+k] = y[4*i+k]; }
        double l2_pred_err = sqrt(l2_norm2(tempNest, 0) / l2_norm2(y_filt, 0));
        if (rank == 0) std::cout << "l2 prediction error = " << l2_pred_err << ", tempNest_l2 = " << l2_norm2(tempNest, 0) << ", l2_y_filt" << l2_norm2(y_filt, 0) << std::endl;
        if (rank == 0) std::cout << "R2 = " << 1 - l2_pred_err * l2_pred_err << std::endl;
    }
    // The prior is not printed here: it is printed once per iteration at the top of the denoising
    //  block ("initial variances" / "initial probabilities").
    //
    if (rank == 0) {
        std::cout << "gamw = " << gamw << std::endl;
    }
    double x1hat_var = 0;
    for (int i0=0; i0<M; i0++) x1hat_var += x1_hat[i0]*x1_hat[i0]/Mt;
    double x1hat_var_total = 0;
    MPI_Allreduce(&x1hat_var, &x1hat_var_total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) std::cout << "x1hat_var = " << x1hat_var_total << std::endl;
    double x2hat_var = 0;
    for (int i0=0; i0<M; i0++) x2hat_var += x2_hat[i0]*x2_hat[i0]/Mt;
    double x2hat_var_total = 0;
    MPI_Allreduce(&x2hat_var, &x2hat_var_total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) std::cout << "x2hat_var = " << x2hat_var_total << std::endl;
}

std::tuple<double, double, double> vamp::state_evo(int ind, double gam_prev, double gam_before, std::vector<double> probs_before, std::vector<double> vars_before, data* dataset){
    return {0.5, 0.5, 0.5};
}


//**************************************
// COVARIATE HANDLING HELPER FUNCTIONS
//**************************************

void vamp::compute_ZTZ_inverse(data* dataset) {
    if (C == 0) return;
    std::vector<std::vector<double>> covs = dataset->get_covs();
    int N_local = covs.size();
    if (N_local == 0) { if (rank == 0) std::cout << "WARNING: No covariates loaded" << std::endl; return; }
    std::vector<std::vector<double>> ZTZ(C, std::vector<double>(C, 0.0));
    for (int i=0; i<N_local; i++) for (int j=0; j<C; j++) for (int k=0; k<C; k++) ZTZ[j][k] += covs[i][j]*covs[i][k];
    ZTZ_inv = std::vector<std::vector<double>>(C, std::vector<double>(C, 0.0));
    std::vector<std::vector<double>> aug(C, std::vector<double>(2*C, 0.0));
    for (int i=0; i<C; i++){ for (int j=0; j<C; j++) aug[i][j] = ZTZ[i][j]; aug[i][C+i] = 1.0; }
    for (int col=0; col<C; col++){
        int pivot_row = col; double pivot_val = std::abs(aug[col][col]);
        for (int row=col+1; row<C; row++) if (std::abs(aug[row][col]) > pivot_val){ pivot_val = std::abs(aug[row][col]); pivot_row = row; }
        if (pivot_row != col) std::swap(aug[col], aug[pivot_row]);
        if (std::abs(aug[col][col]) < 1e-12){ if (rank==0) std::cout << "WARNING: Z^T Z nearly singular" << std::endl; aug[col][col] += 1e-6; }
        double s = aug[col][col]; for (int j=0; j<2*C; j++) aug[col][j] /= s;
        for (int row=0; row<C; row++) if (row!=col){ double f = aug[row][col]; for (int j=0; j<2*C; j++) aug[row][j] -= f*aug[col][j]; }
    }
    for (int i=0; i<C; i++) for (int j=0; j<C; j++) ZTZ_inv[i][j] = aug[i][C+j];
    if (rank == 0) std::cout << "Computed (Z^T Z)^{-1} for " << C << " covariates" << std::endl;
}

std::vector<double> vamp::mat_vec_mult(const std::vector<std::vector<double>>& A, const std::vector<double>& x) {
    int n = A.size(); std::vector<double> result(n, 0.0);
    for (int i=0; i<n; i++) for (int j=0; j<n; j++) result[i] += A[i][j]*x[j];
    return result;
}

void vamp::update_covariate_effects(data* dataset, const std::vector<double>& y) {
    if (C == 0 || ZTZ_inv.empty()) return;
    std::vector<double> Xb = dataset->Ax(x2_hat.data());
    std::vector<double> resid(N, 0.0);
    for (int i=0; i<N; i++) resid[i] = y[i] - Xb[i];
    std::vector<double> ZTr = dataset->ZTx(resid);
    cov_eff = mat_vec_mult(ZTZ_inv, ZTr);
    // The covariate effects are not printed: every iteration saves them to
    //  <name>_cov_eff_it_<k>.txt, which the evaluation at the end of the run
    //  reads.
    if (rank == 0) {
        std::cout << "Updated covariate effects (" << C << " values saved to file)" << std::endl;
    }
}

double vamp::compute_optimal_scale(std::vector<double>& z, const std::vector<double>& target) {
    double z_dot_y = 0.0, z_norm2 = 0.0;
    for (int i=0; i<N; i++){ z_dot_y += z[i]*target[i]; z_norm2 += z[i]*z[i]; }
    if (z_norm2 < 1e-15) return 1.0;
    return z_dot_y / z_norm2;
}

void vamp::set_test_val_datasets(data* ds_test, data* ds_val,
                                  bool test_cov, bool val_cov,
                                  data* ds_train) {
    dataset_test_ = ds_test;
    dataset_val_ = ds_val;
    has_test_cov_ = test_cov;
    has_val_cov_ = val_cov;
    dataset_train_ = ds_train;
    if (ds_test) {
        y_test_ = ds_test->get_phen();
        N_test_ = y_test_.size();
        double sd = calc_stdev(y_test_);
        var_y_test_ = sd * sd * N_test_;
    }
    if (ds_val) {
        y_val_ = ds_val->get_phen();
        N_val_ = y_val_.size();
        double sd = calc_stdev(y_val_);
        var_y_val_ = sd * sd * N_val_;
    }
    if (rank == 0) {
        if (ds_test) std::cout << "Inline eval: test set N=" << N_test_ << std::endl;
        if (ds_val)  std::cout << "Inline eval: val set N=" << N_val_ << std::endl;
        if (ds_train && ds_train->using_block_rotation())
            std::cout << "Inline eval: training dataset has block rotations (will rotate iterates before test/val Ax)" << std::endl;
    }
}

void vamp::print_test_val_R2(int it) {
    if (!dataset_test_ && !dataset_val_) return;

    double scale_train = sqrt((double)N);

    auto eval_R2 = [&](data* ds, const std::vector<double>& y_target,
                        int N_target, double var_y, bool has_cov)
        -> std::pair<double, double>
    {
        double sf = sqrt((double)N_target) / scale_train;
        std::vector<double> x1s(M), x2s(M);
        for (int i = 0; i < M; i++) {
            x1s[i] = x1_hat[i] * sf;
            x2s[i] = x2_hat[i] * sf;
        }
        // [BLOCK SVD] x1_hat / x2_hat are in rotated coords; ds (test or val)
        // has no rotations loaded, so rotate to original before feeding into Ax.
        if (dataset_train_ && dataset_train_->using_block_rotation()) {
            x1s = dataset_train_->rotate_to_original(x1s);
            x2s = dataset_train_->rotate_to_original(x2s);
        }
        std::vector<double> z1p = ds->Ax(x1s.data());
        std::vector<double> z2p = ds->Ax(x2s.data());

        if (C > 0 && !cov_eff.empty() && has_cov) {
            std::vector<double> zc = ds->Zx(cov_eff);
            for (int i = 0; i < N_target; i++) {
                z1p[i] += zc[i];
                z2p[i] += zc[i];
            }
        }

        double sse1 = 0, sse2 = 0;
        for (int i = 0; i < N_target; i++) {
            double d1 = y_target[i] - z1p[i];
            double d2 = y_target[i] - z2p[i];
            sse1 += d1 * d1;
            sse2 += d2 * d2;
        }
        return {1.0 - sse1 / var_y, 1.0 - sse2 / var_y};
    };

    double val_x1 = NAN, val_x2 = NAN, test_x1 = NAN, test_x2 = NAN;
    if (dataset_val_)
        std::tie(val_x1, val_x2) = eval_R2(dataset_val_, y_val_, N_val_, var_y_val_, has_val_cov_);
    if (dataset_test_)
        std::tie(test_x1, test_x2) = eval_R2(dataset_test_, y_test_, N_test_, var_y_test_, has_test_cov_);

    // Update gamw_val from the validation residual of x2_hat
    // gamw_val = 1/(σ² + MSE₂_Σ) ≤ 1/σ² = gamw_true (conservative)
    // Used in next iteration's η₁ computation
    if (dataset_val_ && !std::isnan(val_x2)) {
        // Recover sse2_val from R²: R2 = 1 - sse/var_y → sse = (1-R2)*var_y
        double sse2_val = (1.0 - val_x2) * var_y_val_;
        if (sse2_val > 1e-15)
            gamw_val = (double)N_val_ / sse2_val;
    }

    if (rank == 0) {
        std::cout << "[eval] it=" << it
                  << "  val_R2(x1=" << val_x1 << ", x2=" << val_x2 << ")"
                  << "  test_R2(x1=" << test_x1 << ", x2=" << test_x2 << ")"
                  << std::endl;
        if (dataset_val_)
            std::cout << "gamw_val = " << gamw_val << std::endl;
    }
}

