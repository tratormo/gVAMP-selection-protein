#pragma once
#include <vector>
#include <tuple>
#include "data.hpp"
#include "options.hpp"

class vamp{   // Only the linear model is part of this release: the members declared below for the probit, robust (Huber) and binary models and their numerical helpers have no definition.

private:
    int N, M, Mt, K, C, max_iter, rank, nranks;
    double gam1, gam2, gam_before, eta1, eta2;
    std::vector<double> gam1s, gam2s, R2trains;
    double tau1, tau2;
    double alpha1, alpha2;
    double rho;
    double rho_EM;
    double gamw;
    double gamw_val;

    std::vector<double> x1_hat, x2_hat, true_signal;
    std::vector<double> z1_hat, z2_hat;
    std::vector<double> y;
    std::vector<double> y_res;
    std::vector<double> z1;
    std::vector<double> r1, r2, r2_prev;
    std::vector<double> p1, p2;
    std::vector<double> cov_eff;
    std::vector<std::vector<double>> ZTZ_inv;
    std::vector<double> mu_CG_last;
    std::vector<int> group_assignments;

    std::vector<std::vector<double>> probs, probs_before;
    std::vector<std::vector<double>> vars, vars_before;
    std::vector<std::vector<double>> EM_parameters;
    std::string prior_distribution;

    double gamma_min = 1e-8;
    double gamma_max = 1e8;
    double probit_var;
    int EM_max_iter;
    double EM_err_thr;
    int CG_max_iter;
    int auto_var_max_iter = 0;
    int calc_state_evo = 0;
    int learn_vars;
    int init_est;
    int use_experimental_param_est;
    int rescale_iterate;
    long unsigned int seed;
    double damp_max = 1;
    double damp_min = 0.05;
    double stop_criteria_thr;
    double gamma1_damp = 1;
    double gamma2_damp = 1;
    double sigma_init;
    double merge_factor;
    double T;
    std::vector<double> group_cutoffs;


    std::string model;
    std::string out_dir;
    std::string out_name;
    std::vector<double> bern_vec;
    std::vector<double> invQ_bern_vec;

    int store_pvals = 1;
    double total_comp_time=0;
    int use_lmmse_damp = 0;
    int use_freeze=0;

    int SBglob, LBglob, redglob;
    int use_cross_val = 0, SB_cross;

    double deltaH;

    double gam1_init;
    double gamw_init;
    std::string r1_init_file;


    std::string estimate_file;
    std::string freeze_index_file;

    // inline test/val evaluation + training dataset pointer for rotation access
    data* dataset_train_ = nullptr;   // needed so that print_test_val_R2 and the c1_val/c2_val
                                      //       blocks can rotate x1_hat/x2_hat back to original
                                      //       coords before calling test/val Ax
    data* dataset_test_ = nullptr;
    data* dataset_val_ = nullptr;
    std::vector<double> y_test_, y_val_;
    int N_test_ = 0, N_val_ = 0;
    double var_y_test_ = 0, var_y_val_ = 0;
    bool has_test_cov_ = false, has_val_cov_ = false;

public:

    //******************
    //  CONSTRUCTORS
    //******************
    vamp(int M, double gam1, double gamw, std::vector<double> true_signal, int rank, Options opt);


    //**********************
    // INFERENCE PROCEDURES
    //**********************
    std::vector<double> infere(data* dataset);
    std::vector<double> infere_linear(data* dataset);
    std::vector<double> infere_bin_class(data* dataset);

    std::vector<double> infere_robust(data* dataset);


    //********************************************
    // Numerical approximation helper functions
    //********************************************

    void gaussLaguerreNodesWeights(int n, std::vector<double>& nodes, std::vector<double>& weights);
    double digamma(double x);
    double trigamma(double x);
    double logGamma(double x);

    //********************************************
    // DENOISING PROCEDURES & ONSAGER CALCULATION
    //********************************************
    void compute_group_cutoffs(const std::vector<double>& r1, double gam1,
                            const std::vector<int>& group_assignments);

    double g1(double x, double gam1, int idx);
    double g1_bin_class(double p, double tau1, double y, double m_cov);
    double g1d(double x, double gam1, int idx);
    double g1d_bin_class(double p, double tau1, double y, double m_cov);
    double g2d_onsager(double gam2, double tau, data* dataset);

    double compute_optimal_scale(std::vector<double>& z, const std::vector<double>& target);

    double g1_Huber(double p1, double tau1, double deltaH, double y);
    double g1d_Huber(double p1, double tau1, double deltaH, double y);
    double g1d_Huber_der(double p1, double tau1, double deltaH, double y);

    double studt_integral(double gam1, double nu, double sigma2);


    //************************
    // HYPERPARAMETERS UPDATE
    //************************
    void updatePrior(int group, int verbose);
    void updateNoisePrec(data* dataset);



    double Huber_loss(double z, double deltaH, double y);
    double E_MC_eval_ind(double p1, double tau1, double deltaH, double y, int num_MC_steps);
    double E_MC_eval(std::vector<double> p1, double tau1, double deltaH, std::vector<double> y, int num_MC_steps);
    double M_deltaH_update(std::vector<double> p1, double tau1, double deltaH, std::vector<double> y, int num_MC_steps, std::vector<double> grid);
    double EM_deltaH(std::vector<double> p1, double tau1, double deltaH, std::vector<double> y, int num_MC_steps, std::vector<double> grid, int num_EM_steps);

    std::vector<double> lmmse_mult(std::vector<double> v, double tau, data* dataset, int red = 0);

    std::vector<double> precondCG_solver(std::vector<double> v, double tau, int denoiser, data* dataset, int red = 0);
    std::vector<double> precondCG_solver(std::vector<double> v, std::vector<double> mu_start, double tau, int denoiser, data* dataset, int red = 0);

    void err_measures(data * dataset, int ind);
    void probit_err_measures(data *dataset, int sync, std::vector<double> true_signal, std::vector<double> est, std::string var_name);
    void robust_err_measures(data *dataset, int sync, std::vector<double> true_signal, std::vector<double> est, std::string var_name);

    std::tuple<double, double, double> state_evo(int ind, double gam_prev, double gam_before, std::vector<double> probs_before, std::vector<double> vars_before, data* dataset);

    double probit_var_EM_deriv(double v, std::vector<double> z, std::vector<double> y);
    double expe_probit_var_EM_deriv(double v, double eta, std::vector<double> z, std::vector<double> y);
    double update_probit_var(double v, double eta, std::vector<double> z_hat, std::vector<double> y);
    std::vector<double> grad_cov(std::vector<double> y, std::vector<double> gg, double probit_var, std::vector< std::vector<double> > Z, std::vector<double> eta);
    double mlogL_probit(std::vector<double> y, std::vector<double> gg, double probit_var, std::vector< std::vector<double> > Z, std::vector<double> eta);
    std::vector<double> grad_desc_step_cov(std::vector<double> y, std::vector<double> gg, double probit_var, std::vector< std::vector<double> > Z, std::vector<double> eta, double* grad_norm);
    std::vector<double> grad_desc_cov(std::vector<double> y, std::vector<double> gg, double probit_var, std::vector< std::vector<double> > Z, std::vector<double> eta);
    std::vector<double> Newton_method_cov(std::vector<double> y, std::vector<double> gg, std::vector< std::vector<double> > Z, std::vector<double> eta);


    void set_SBglob(int SB) { SBglob = SB; }
    void set_LBglob(int LB) { LBglob = LB; }
    void set_gam2 (double gam) { gam2 = gam; }

    // Takes the training dataset pointer as well, so that iterates can be rotated
    // before passing them to test/val Ax (test/val datasets don't have rotations).
    void set_test_val_datasets(data* ds_test, data* ds_val,
                                bool test_cov, bool val_cov,
                                data* ds_train = nullptr);

    void print_test_val_R2(int it);
    std::vector<double> get_cov_eff() const {return cov_eff;}
    void compute_ZTZ_inverse(data* dataset);
    std::vector<double> mat_vec_mult(const std::vector<std::vector<double>>& A, const std::vector<double>& x);
    void update_covariate_effects(data* dataset, const std::vector<double>& y);

};