#!/bin/bash
# =============================================================================
# Settings of the demo on the standard data set (4,000 people):
#
#   bash run.sh demo/standard/config.sh [--stages gvamp,xgboost,kumo]
#
# (demo/run_demo.sh standard prepares the inputs, calls this and checks the results.)
#
# Same layout as pipeline/config.sh, the settings of the manuscript runs. What differs is marked "demo:".
# =============================================================================

# ---- paths: the demo's own paths file instead of config/paths.env
export GVAMP_PATHS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/paths.env"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/config/paths.sh"

# ---- run identity
all_proteins=()
while IFS= read -r _protein; do
    [[ -n "$_protein" ]] && all_proteins+=("$_protein")
done < "$PROTEINS_FILE"
unset _protein
proteins=( "${all_proteins[@]}" )        # demo: all three traits in one run (manuscript: groups of 79)

seed=1                                   # seed of the train/validation/test split

reservation=""
exclude_nodes=""

n_test=500                               # demo: 4,000 people -> 3,000 / 500 / 500   (manuscript: 2000)
n_val=500

# ---- selection
bandwidths=(1)                           # kb added on both sides of a gene (as in the manuscript)
thresholds=(0.95 0.975)                  # demo: budget = 1 - threshold: 5% and 2.5% of the reduced panel;
                                         #       two budgets, as in the manuscript
                                         #       (manuscript: 0.999 and 0.9999, i.e. 0.1% and 0.01%)

iterations_init=10                       # Stage 1 iterations (as in the manuscript)
iterations_large=30                      # Stage 2 iterations (as in the manuscript)

# ---- blocks
use_block_svd=1
block_sizes=(27)                         # columns per block (as in the manuscript): 27 variants in Stage 1,
                                         # 9 variants with their three genotype-class columns in Stage 2
k_groups_init=1
k_groups_large_list=(1)

bed_reduced="$BED_REDUCED"
bed_dense="$BED_DENSE"
bed_dense_channeled="$BED_DENSE_CHANNELED"

online_svd=1
channels_per_snp_init=1                  # Stage 1: allele counts
channels_per_snp_large=3                 # Stage 2: genotype classes, three columns per variant

bed_source_prefix_init=$bed_reduced
bed_source_prefix_large=$bed_dense_channeled
bed_source_prefix_init_orig=$bed_reduced
bed_source_prefix_large_orig=$bed_dense

bs_tag=$(IFS=_; echo "${block_sizes[*]}")
kl_tag=$(IFS=_; echo "${k_groups_large_list[*]}")
run_name=demo_standard_seed${seed}_bs-${bs_tag}_kl-${kl_tag}

# ---- Stage 1 (reduced panel): one spike and one slab
prior_distribution_init="gaussian_mixture"
probs_init="0.99;0.01"                   # demo: 2,793 variants   (manuscript, 887,060 variants: "0.9999;0.01";
                                         # the solver rescales the slab entry to 1 - spike, there 0.0001)
vars_init="0;0.01"                       # demo                   (manuscript: "0;0.00008192")
rho_init=0.2
rho_EM_init=1.0
use_lmmse_damp_init=0
rescale_iterate_init=1
learn_vars_init=1

ntasks_init=1                            # demo: one MPI process with two threads   (manuscript: 20 processes)
mem_per_cpu_init=2gb
time_init=2:00:00

# ---- Stage 2 (selected dense variants, genotype classes): spike and nine slabs
prior_distribution_large="gaussian_mixture"
probs_list=("0.99;0.0001;5e-05;2.5e-05;1.25e-05;6.25e-06;3.125e-06;1.5625e-06;7.8125e-07;3.90625e-07")
vars_large="0;0.00002048;0.00004096;0.00008192;0.00016384;0.00032768;0.00065536;0.00131072;0.00262144;0.00524288"
use_lmmse_damps=(0)
rhos=(0.2)
rhos_EM=1.0
rescale_iterate=1
learn_vars=1

ntasks_large=1
mem_per_cpu_large=2gb
time_large=2:00:00

# ---- locations (from the paths file)
storage_path="$STORAGE_DIR"
script_dir="$GVAMP_PIPELINE_DIR"
binfile_init="$SOLVER_BIN"
binfile_large="$SOLVER_BIN"
phen_source_dir="$PHEN_FULL_DIR"

use_covariates=1
C=12                                     # demo: covariate columns (manuscript: 151)
cov_base_file="$COV_BASE_RAW_FILE"

gtf_file="$GTF_FILE"

# ---- block decomposition
bed_name_base_init=$(basename $bed_source_prefix_init)
bed_name_base_large=$(basename $bed_source_prefix_large)

ridge_eps=1e-6

svd_ntasks=1                             # demo: one MPI process with two threads   (manuscript: 40 processes)
svd_mem_per_cpu=2gb
svd_time_init=2:00:00
svd_time_large=2:00:00

filter_svd_mem_per_cpu=2gb
filter_svd_time=2:00:00

binfile_svd="$BLOCK_SVD_BIN"

pipeline_svd_dir="$GVAMP_PIPELINE_DIR"
compute_block_svd_script=${pipeline_svd_dir}/compute_block_svd.sh
filter_block_svd_script=${pipeline_svd_dir}/filter_block_svd.sh
filter_block_svd_py=${pipeline_svd_dir}/filter_block_svd.py

svd_cache_dir=${storage_path}/block_svd

bed_full_init=${bed_source_prefix_init}
bed_full_large=${bed_source_prefix_large}

# ---- XGBoost step (run.sh): resources of one job per trait
xgb_cpus=2                               # demo   (run.sh default: 8)
xgb_mem=4G                               # demo   (manuscript config: 64G)
xgb_time=2:00:00                         # demo   (manuscript config: 24:00:00)

# ---- memory and time of the jobs that run as one process   (demo: 2gb and 2 hours; manuscript config: up to 320gb)
split_mem=2gb;      split_time=2:00:00
chunks_mem=2gb;     chunks_time=2:00:00
maf_groups_mem=2gb; maf_groups_time=2:00:00; maf_groups_cpus=1
selection_mem=2gb;  selection_time=2:00:00
grpmap_mem=2gb;     grpmap_time=2:00:00
