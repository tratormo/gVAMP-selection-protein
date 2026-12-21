#!/bin/bash

#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
# NOTE: --job-name, --ntasks, --mem-per-cpu, --time, --output are set by
#       the wrapper at submission time via sbatch flags.
unset SLURM_EXPORT_ENV

source "${GVAMP_SITE_ENV:?ERROR: GVAMP_SITE_ENV not set (config/paths.sh sets it)}"   # tools: see config/site_env.sh

export UCX_NET_DEVICES=all
export OMP_NUM_THREADS=2
export OMPI_MCA_io=romio321

# =============================================================================
# Parameters from environment
# =============================================================================
meta_file=${meta_file:?"ERROR: meta_file not set"}
source "$meta_file"

bed_name=${bed_name:?"ERROR: bed_name not set"}
bed_file_loc=${bed_file_loc:?"ERROR: bed_file_loc not set"}
phen_file_loc=${phen_file_loc:?"ERROR: phen_file_loc not set"}
phen_name_train=${phen_name_train:?"ERROR: phen_name_train not set"}
phen_name_test=${phen_name_test:?"ERROR: phen_name_test not set"}
phen_name_val=${phen_name_val:?"ERROR: phen_name_val not set"}
out_dir=${out_dir:?"ERROR: out_dir not set"}
log_dir=${log_dir:?"ERROR: log_dir not set"}
out_dir="${out_dir%/}/"
log_dir="${log_dir%/}/"
iterations=${iterations:?"ERROR: iterations not set"}
est_name=${est_name:?"ERROR: est_name not set"}
prior_distribution=${prior_distribution:?"ERROR: prior_distribution not set"}
grp_file=${grp_file:?"ERROR: grp_file not set"}
k_groups=${k_groups:?"ERROR: k_groups not set"}

# gVAMP algorithm parameters
rho=${rho:?"ERROR: rho not set"}
rho_EM=${rho_EM:?"ERROR: rho_EM not set"}
use_lmmse_damp=${use_lmmse_damp:?"ERROR: use_lmmse_damp not set"}

# Priors: semicolon-delimited from wrapper -> comma-delimited for gVAMP
probs=${probs:?"ERROR: probs not set"}
vars=${vars:?"ERROR: vars not set"}

learn_vars=${learn_vars}
rescale_iterate=${rescale_iterate}

# Covariates (optional)
use_covariates=${use_covariates:-0}
if [[ "$use_covariates" == "1" ]]; then
    cov_file_loc=${cov_file_loc:?"ERROR: cov_file_loc not set (required when use_covariates=1)"}
    cov_name_train=${cov_name_train:?"ERROR: cov_name_train not set (required when use_covariates=1)"}
    cov_name_test=${cov_name_test:?"ERROR: cov_name_test not set (required when use_covariates=1)"}
    cov_name_val=${cov_name_val:?"ERROR: cov_name_val not set (required when use_covariates=1)"}
    C=${C:?"ERROR: C not set (required when use_covariates=1)"}
fi

# Block SVD file (optional)
svd_file=${svd_file:-""}

# =============================================================================
# Block-based grouping: read .K sidecar to override k_groups, then replicate
# the prior across groups if needed.
# =============================================================================
# The whole user-supplied probs is ONE group's prior (semicolons separate
# mixture components within a group). With K = 1, the setting of the
# manuscript, the block below changes nothing; runs with several groups were
# not part of the manuscript and are not supported by this release.
if [[ -f "${grp_file}.K" ]]; then
    k_groups_from_sidecar=$(cat "${grp_file}.K" | tr -d '[:space:]')
    if [[ -n "$k_groups_from_sidecar" && "$k_groups_from_sidecar" != "$k_groups" ]]; then
        echo "Overriding k_groups: env says $k_groups, ${grp_file}.K says $k_groups_from_sidecar"
        k_groups=$k_groups_from_sidecar
    fi

    # Replicate the user-provided per-group prior across all groups.
    if [[ "$k_groups" -gt 1 ]]; then
        single_group_probs=$probs
        single_group_vars=$vars
        replicated_probs=$single_group_probs
        replicated_vars=$single_group_vars
        for ((g=1; g<k_groups; g++)); do
            replicated_probs="${replicated_probs};${single_group_probs}"
            replicated_vars="${replicated_vars};${single_group_vars}"
        done
        probs=$replicated_probs
        vars=$replicated_vars
        echo "Replicated prior across $k_groups groups."
    fi
fi

# Convert ';' -> ',' for gVAMP CLI
probs_comma=$(echo "$probs" | tr ';' ',')
vars_comma=$(echo "$vars"  | tr ';' ',')

# =============================================================================
binfile=${binfile:?"ERROR: binfile not set"}

# Calculate Mt from bim file
Mt=$(wc -l < "${bed_file_loc}/${bed_name}_train.bim")
Mt_test=$Mt

est_file_loc=${out_dir}/${est_name}_it_1.bin

gvamp_log="${log_dir}/${est_name}_gvamp_output.log"

echo "========================================================"
echo "Job starting at $(date)"
echo "========================================================"
echo "bed_name           = $bed_name"
echo "bed_file_loc       = $bed_file_loc"
echo "Mt                 = $Mt (from bim file)"
echo "N_train            = $N_train"
echo "N_test             = $N_test"
echo "N_val              = $N_val"
echo "ntasks             = $SLURM_NTASKS"
echo "iterations         = $iterations"
echo "est_name           = $est_name"
echo "prior_distribution = $prior_distribution"
echo "probs              = $probs_comma"
echo "vars               = $vars_comma"
echo "rho                = $rho"
echo "rho_EM             = $rho_EM"
echo "use_lmmse_damp     = $use_lmmse_damp"
echo "use_covariates     = $use_covariates"
if [[ "$use_covariates" == "1" ]]; then
    echo "cov_file_loc       = $cov_file_loc"
    echo "cov_name_train     = $cov_name_train"
    echo "cov_name_test      = $cov_name_test"
    echo "cov_name_val       = $cov_name_val"
    echo "C                  = $C"
fi
echo "gvamp_log          = $gvamp_log"
echo "grp_file           = $grp_file"
echo "k_groups           = $k_groups"
echo "out_dir            = $out_dir"
echo "log_dir            = $log_dir"
echo "svd_file           = $svd_file"
echo "--------------------------------------------------------"

# Block SVD arg
svd_arg=""
if [[ -n "$svd_file" ]]; then
    svd_arg="--svd-file $svd_file"
fi

# Covariate args
cov_arg=""
if [[ "$use_covariates" == "1" ]]; then
    cov_arg="--cov-file ${cov_file_loc}/${cov_name_train}.cov \
             --cov-file-val ${cov_file_loc}/${cov_name_val}.cov \
             --cov-file-test ${cov_file_loc}/${cov_name_test}.cov \
             --C ${C}"
fi

srun -n ${SLURM_NTASKS} $binfile \
    --bed-file $bed_file_loc/${bed_name}_train.bed \
    --phen-files $phen_file_loc/${phen_name_train}.phen \
    --N $N_train \
    --Mt $Mt \
    --out-dir $out_dir \
    --out-name $est_name \
    --iterations $iterations \
    --CG-max-iter 100 \
    --EM-max-iter 5 \
    --sigma-init 0 \
    --merge-factor 0.5 \
    --prior-distribution "$prior_distribution" \
    --group-file $grp_file \
    --K $k_groups \
    --probs "$probs_comma" \
    --vars "$vars_comma" \
    --model linear \
    --run-mode train_test \
    --store-pvals 0 \
    --learn-vars $learn_vars \
    --rescale-iterate $rescale_iterate \
    --use-lmmse-damp $use_lmmse_damp \
    --rho $rho \
    --rho_EM $rho_EM \
    --N-test $N_test \
    --bed-file-test $bed_file_loc/${bed_name}_test.bed \
    --phen-files-test $phen_file_loc/${phen_name_test}.phen \
    --N-val $N_val \
    --bed-file-val $bed_file_loc/${bed_name}_val.bed \
    --phen-files-val $phen_file_loc/${phen_name_val}.phen \
    --Mt-test $Mt_test \
    --test-iter-range 1,$iterations \
    --estimate-file $est_file_loc \
    $cov_arg \
    $svd_arg \
    2>&1 | tee "$gvamp_log"

srun_rc=${PIPESTATUS[0]}
if [[ $srun_rc -ne 0 ]]; then
    echo "ERROR: gVAMP srun exited with code $srun_rc"
    exit $srun_rc
fi

# =============================================================================
# Find the iteration with the best validation R2 of the LMMSE estimate (column
# val_x2 of the table at the end of the solver log) and write it to a file; the
# selection of Stage 1 reads it. (The best estimate over both columns is in the
# line "Best validation R2 = ..." of the same log.)
# =============================================================================
best_iter_file="${out_dir}/${est_name}_best_iter.txt"

best_iter=$(python3 - "$gvamp_log" <<'PYEOF'
import re, sys, math

log_text = open(sys.argv[1]).read()

pattern = re.compile(
    r'^\s+(\d+)\s+\|\s+\S+\s+(\S+)\s+\|',
    re.MULTILINE
)

best_it, best_val = None, float('-inf')
for m in pattern.finditer(log_text):
    it = int(m.group(1))
    try:
        val_x2 = float(m.group(2))
    except ValueError:
        continue
    if not math.isfinite(val_x2):
        continue
    if val_x2 > best_val:
        best_val, best_it = val_x2, it

if best_it is None:
    raise RuntimeError("No valid finite val_x2 rows found in: " + sys.argv[1])

print(best_it)
PYEOF
)

if [[ -z "$best_iter" ]]; then
    echo "WARNING: Could not determine best iteration from gvamp log; falling back to last iteration ($iterations)"
    best_iter=$iterations
fi

echo "Best iteration (val_x2): $best_iter  ->  writing to $best_iter_file"
echo "$best_iter" > "$best_iter_file"

echo "--------------------------------------------------------"
echo "Job finished at $(date)"
echo "========================================================"