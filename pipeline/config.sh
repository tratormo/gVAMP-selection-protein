#!/bin/bash
# =============================================================================
# Usage:  bash wrapper.sh config.sh
# =============================================================================

# =============================================================================
# Paths
# =============================================================================
# All paths come from the paths file (config/paths.env, or the file named by
# $GVAMP_PATHS). This file keeps only run identity and hyperparameters: they
# are the settings of the manuscript runs.
# paths.sh defines GVAMP_REPO_ROOT itself, from its own location.
# shellcheck source=../config/paths.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config/paths.sh"

# =============================================================================
# Run identity
# =============================================================================
# The protein list is the file $PROTEINS_FILE, one name per line.
# Read with a while-loop rather than mapfile so
# the file stays sourceable under bash 3.2.
all_proteins=()
while IFS= read -r _protein; do
    [[ -n "$_protein" ]] && all_proteins+=("$_protein")
done < "$PROTEINS_FILE"
unset _protein


# 2923 proteins, run in 37 groups of 79: group_id selects the group (0..36).
group_size=79
group_id=36
proteins=( "${all_proteins[@]:$(( group_id * group_size )):group_size}" )

# =================================
seed=1

reservation=""        # SLURM reservation to submit to (optional)
exclude_nodes=""      # SLURM nodes to leave out (optional)

n_test=2000
n_val=2000

# =============================================================================
# Hyperparameter grids
#
# bandwidths: kb added on both sides of a gene. thresholds: the budget of a
# selection is 1 - threshold, as a share of the variants of the reduced panel
# (0.999 and 0.9999: budgets of 0.1% and 0.01%).
# =============================================================================
bandwidths=(1)
thresholds=(0.999 0.9999)


iterations_init=10
iterations_large=30
# iterations_large=1

# =============================================================================
# Block-SVD grid
# Convention: block_size_online = block_size (no separate grid).
# block_sizes counts columns: 27 variants in Stage 1, 9 variants with their three
# genotype-class columns in Stage 2.
# k_groups_init is fixed (scalar). Keep both k_groups settings at 1: one prior for all
# columns, which is what the block rotation of the solver works with.
# =============================================================================
use_block_svd=1
block_sizes=(27)
k_groups_init=1
k_groups_large_list=(1)

# 880k: the reduced panel (887,060 variants); 8mil: the dense panel (8,430,446 variants);
# "channeled": the same panel in genotype-class coding (three columns per variant).
bed_880k="$BED_REDUCED"
bed_880k_channeled="$BED_REDUCED_CHANNELED"
bed_8mil="$BED_DENSE"
bed_8mil_channeled="$BED_DENSE_CHANNELED"

online_svd=1
channels_per_snp_init=1
channels_per_snp_large=3

bed_source_prefix_init=$bed_880k
# bed_source_prefix_init=$bed_880k_channeled

# bed_source_prefix_large=$bed_880k
# bed_source_prefix_large=$bed_880k_channeled
# bed_source_prefix_large=$bed_8mil
bed_source_prefix_large=$bed_8mil_channeled

bed_source_prefix_init_orig=$bed_880k
# bed_source_prefix_large_orig=$bed_880k
bed_source_prefix_large_orig=$bed_8mil

# Run name: bake the grid endpoints into the run name so different grids
# don't collide on disk. Individual grid points are disambiguated below
# via est_name_init / est_name_large tags.
bs_tag=$(IFS=_; echo "${block_sizes[*]}")
kl_tag=$(IFS=_; echo "${k_groups_large_list[*]}")
run_name=svd_final_v1_protein2923_group_id${group_id}_seed${seed}_bs-${bs_tag}_kl-${kl_tag}_online${online_svd}_init-$(basename "$bed_source_prefix_init")_large-$(basename "$bed_source_prefix_large")

# =============================================================================
# Init run parameters (Step 1 = Stage 1: the reduced panel)
#
# probs / vars: the first entry is the spike at zero. The solver keeps its
# probability and rescales the other probabilities so that all sum to one:
# "0.9999;0.01" with one slab means spike 0.9999, slab 0.0001.
# rho: damping of the messages (0.2: new value with weight 0.2, previous one with
# weight 0.8, from the second iteration on). rho_EM = 1.0: the
# prior update is not damped. rescale_iterate = 1: every estimate is scaled on the
# validation people. learn_vars = 1: the slab variances are updated by EM.
# use_lmmse_damp is not read by the solver of this release; it is part of the
# output names only.
# =============================================================================
prior_distribution_init="gaussian_mixture"
probs_init="0.9999;0.01"
vars_init="0;0.00008192"
rho_init=0.2
rho_EM_init=1.0
use_lmmse_damp_init=0
rescale_iterate_init=1
learn_vars_init=1

ntasks_init=20
mem_per_cpu_init=8gb
time_init=12:00:00

# =============================================================================
# Large run parameters (Step 4 = Stage 2: the selected dense-panel variants)
#
# The nine slab probabilities are given up to a common factor (each is half of the
# one before, so they are inversely proportional to the variances); the solver
# rescales them to sum to 1 - 0.99.
# =============================================================================
prior_distribution_large="gaussian_mixture"
probs_list=("0.99;0.0001;5e-05;2.5e-05;1.25e-05;6.25e-06;3.125e-06;1.5625e-06;7.8125e-07;3.90625e-07")
vars_large="0;0.00002048;0.00004096;0.00008192;0.00016384;0.00032768;0.00065536;0.00131072;0.00262144;0.00524288"
use_lmmse_damps=(0)
rhos=(0.2)
rhos_EM=1.0
rescale_iterate=1
learn_vars=1

ntasks_large=1
mem_per_cpu_large=8gb
time_large=24:00:00

# =============================================================================
# Paths
# =============================================================================
storage_path="$STORAGE_DIR"
script_dir="$GVAMP_PIPELINE_DIR"
binfile_init="$SOLVER_BIN"
binfile_large="$SOLVER_BIN"

phen_source_dir="$PHEN_FULL_DIR"

# Covariates
use_covariates=1
C=151
cov_base_file="$COV_BASE_RAW_FILE"

gtf_file="$GTF_FILE"

# =============================================================================
# Block SVD preprocessing
# =============================================================================
bed_name_base_init=$(basename $bed_source_prefix_init)
bed_name_base_large=$(basename $bed_source_prefix_large)

ridge_eps=1e-6

svd_ntasks=40
svd_mem_per_cpu=16gb
svd_time_init=12:00:00
svd_time_large=24:00:00

filter_svd_mem_per_cpu=8gb
filter_svd_time=12:00:00

binfile_svd="$BLOCK_SVD_BIN"

pipeline_svd_dir="$GVAMP_PIPELINE_DIR"
compute_block_svd_script=${pipeline_svd_dir}/compute_block_svd.sh
filter_block_svd_script=${pipeline_svd_dir}/filter_block_svd.sh
filter_block_svd_py=${pipeline_svd_dir}/filter_block_svd.py

svd_cache_dir=${storage_path}/block_svd

bed_full_init=${bed_source_prefix_init}
bed_full_large=${bed_source_prefix_large}

# ---- XGBoost on the selected variants (run.sh --stages xgboost): one job per trait
xgb_cpus=8                               # cores of the job; the grid search uses all of them
xgb_mem=64G
xgb_time=24:00:00

# ---- memory and time of the jobs that run as one process
split_mem=32gb;       split_time=12:00:00        # split of the reduced panel, phenotypes and covariates
chunks_mem=32gb;      chunks_time=12:00:00       # regions from the gene annotation
maf_groups_mem=320gb; maf_groups_time=12:00:00   # group files; the memory is what the dense panel in
                                                 # genotype-class coding was given in the manuscript runs
maf_groups_cpus=40                               # cores of a group-file job (PLINK computes allele frequencies)
selection_mem=16gb;   selection_time=12:00:00    # selection of the regions
grpmap_mem=64gb;      grpmap_time=12:00:00       # extraction of the selected dense variants
