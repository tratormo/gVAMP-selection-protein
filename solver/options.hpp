#pragma once
#include <string>
#include <vector>

class Options {

public:
    Options() = default;
    Options(int argc, char** argv) {
        read_command_line_options(argc, argv);
        check_options();
    }

    void read_command_line_options(int argc, char** argv);

    std::string get_bed_file() const { return bed_file; }
    std::string get_bed_file_test() const { return bed_file_test; }
    std::string get_bed_file_val() const { return bed_file_val; }
    std::string get_group_file() const { return group_file; }
    std::string get_bim_file() const { return bim_file; }
    std::string get_estimate_file() const { return estimate_file; }
    std::string get_cov_estimate_file() const { return cov_estimate_file; }
    std::string get_cov_file() const { return cov_file; }
    std::string get_cov_file_test() const { return cov_file_test; }
    std::string get_cov_file_val() const { return cov_file_val; }
    std::string get_freeze_index_file() const { return freeze_index_file; }
    std::string get_svd_file() const { return svd_file; }

    std::string get_prior_distribution() const { return prior_distribution;}

    std::string get_out_dir() const { return out_dir; }
    std::string get_out_name() const { return out_name; }
    std::string get_model() const { return model; }
    std::string get_run_mode() const { return run_mode; }

    double get_stop_criteria_thr() const { return stop_criteria_thr; }
    double get_EM_err_thr() const { return EM_err_thr; }
    double get_rho() const { return rho; }
    double get_rho_EM() const { return rho_EM; }
    double get_probit_var() const { return probit_var; }

    unsigned int get_EM_max_iter() const { return EM_max_iter; }
    unsigned int get_CG_max_iter() const { return CG_max_iter; }
    unsigned int get_Mt()  const { return Mt; }
    unsigned int get_Mt_test()  const { return Mt_test; }
    unsigned int get_N() const { return N; }
    unsigned int get_N_test() const { return N_test; }
    unsigned int get_N_val() const { return N_val; }
    unsigned int get_K() const { return K; }
    unsigned int get_num_mix_comp() const { return num_mix_comp; }
    unsigned int get_use_lmmse_damp() const { return use_lmmse_damp; }
    unsigned int get_use_XXT_denoiser() const { return use_XXT_denoiser; }
    unsigned int get_use_experimental_param_est() const { return use_experimental_param_est; }
    unsigned int get_store_pvals() const { return store_pvals; }
    unsigned int get_CV() const { return CV; }
    unsigned int get_C() const { return C; }
    unsigned int get_seed() const {return seed;}
    unsigned int get_redglob() const { return redglob; }
    unsigned int get_learn_vars() const { return learn_vars; }
    unsigned int get_init_est() const { return init_est; }
    unsigned int get_use_freeze() const { return use_freeze; }
    unsigned int get_rescale_iterate() const {return rescale_iterate; }
    double get_h2() const { return h2; }
    double get_alpha_scale() const { return alpha_scale; }
    double get_gamw_init() const { return gamw_init; }
    double get_gam1_init() const { return gam1_init; }
    double get_gamma1_damp() const { return gamma1_damp; }
    double get_gamma2_damp() const { return gamma2_damp; }
    double get_sigma_init() const { return sigma_init; }
    double get_merge_factor() const { return merge_factor; }
    double get_T() const { return T; }

    std::vector<std::vector<double>> get_vars() const { return vars; }
    std::vector<std::vector<double>> get_probs() const { return probs; }
    std::vector<std::vector<double>> get_EM_parameters() const { return EM_parameters; }
    std::vector<std::vector<double>> get_test_parameters() const {return test_parameters; }

    std::vector<int> get_test_iter_range() const { return test_iter_range; }

    const std::vector<std::string>& get_phen_files() const { return phen_files; }
    const std::vector<std::string>& get_phen_files_test() const { return phen_files_test; }
    const std::vector<std::string> get_phen_files_val() const { return phen_files_val; }

    const std::vector<std::string>& get_true_signal_files() const { return true_signal_files; }


    void list_phen_files() const;
    int  count_phen_files() const { return phen_files.size(); }
    int  count_phen_files_test() const { return phen_files_test.size(); }

    unsigned int get_iterations() const { return iterations; }

    void set_probit_var(double v) { probit_var = v; }


private:
    std::string bed_file = "";
    std::string bed_file_test = "";
    std::string bed_file_val = "";
    std::string group_file = "";
    std::string estimate_file = "";
    std::string freeze_index_file = "";
    std::string cov_estimate_file = "";
    std::string cov_file = "";
    std::string cov_file_test = "";
    std::string cov_file_val = "";
    std::string svd_file = "";          // path to block_svd_*.bin; empty = no rotation

    std::string run_mode = "";
    std::string bim_file = "";
    std::string out_dir = "";
    std::string out_name = "";
    std::string model = "linear";
    std::string prior_distribution = "gaussian_mixture";


    double stop_criteria_thr = 1e-4;
    double EM_err_thr = 1e-2;
    unsigned int EM_max_iter = 2;
    unsigned int CG_max_iter = 60;
    unsigned int Mt;
    unsigned int N;
    unsigned int K = 1;
    unsigned int N_test;
    unsigned int N_val;
    unsigned int Mt_test;
    unsigned int num_mix_comp;
    unsigned int store_pvals = 0;
    unsigned int use_lmmse_damp = 0;
    unsigned int use_XXT_denoiser = 0;
    unsigned int use_experimental_param_est = 0;
    unsigned int use_freeze = 0;
    unsigned int learn_vars = 1;
    unsigned int seed = 1;
    unsigned int rescale_iterate = 0;
    double alpha_scale = 1.0;
    unsigned int CV;
    unsigned int redglob = 0;
    unsigned int C = 0;
    unsigned int init_est = 0;
    double probit_var = 1;
    double gamw_init;
    double gam1_init = -1;
    double gamma1_damp = 1;
    double gamma2_damp = 1;
    double sigma_init = 0.0;
    double merge_factor = 0.5;
    double T = 1.0;

    std::vector<std::vector<double>> vars;
    std::vector<std::vector<double>> probs;
    std::vector<std::vector<double>> EM_parameters;
    std::vector<std::vector<double>> test_parameters;
    std::vector<int> test_iter_range = std::vector<int>(2, -1);

    double rho = 0.15;
    double rho_EM = 1.0;
    double h2 = -1;
    unsigned int iterations = 1;

    void fail_if_last(char** argv, const int i);
    std::vector<std::string> phen_files;
    std::vector<std::string> phen_files_test;
    std::vector<std::string> phen_files_val;
    std::vector<std::string> true_signal_files;

    void check_options();
};