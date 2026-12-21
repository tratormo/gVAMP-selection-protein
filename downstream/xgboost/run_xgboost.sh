#!/bin/bash
# =============================================================================
# XGBoost on the variants selected by a finished pipeline run.
#
#   bash downstream/xgboost/run_xgboost.sh <pipeline config.sh> <covariate table> <output folder> [trait ...]
#
#   <pipeline config.sh>   the config the pipeline was run with (pipeline/config.sh, demo/small/config.sh, ...)
#   <covariate table>      covariates with a header line, first columns FID and IID (see docs/inputs.md)
#   <output folder>        results: <trait>_thr<threshold>_test_metrics.csv, ..._xgboost.log
#   [trait ...]            default: all traits of the config
#
# For every trait and every threshold of the config, the model reads what Step 3 of the pipeline wrote: the selected
# dense variants in genotype-class coding, split into train / validation / test, and the phenotype of the same
# people. The covariates are added as further columns. The hyperparameter grid is searched on the validation people
# and the best setting is refit on train + validation (see xgboost_infere.py).
#
# Settings from the environment: BLOCK_SIZE (default: first block size of the config), BANDWIDTH (default: first
# bandwidth), XGB_HYPERPARAMS (default: xgboost_hyperparameters_7.json in this folder), OUT_PRED=1 to also write
# the predictions.
#
# Runs in the shell that calls it. On a cluster, call it from a job script, one trait per job.
# =============================================================================
set -euo pipefail

if [[ $# -lt 3 ]]; then
    sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config=$1; cov_table=$2; out_dir=$3; shift 3
[[ -f "$config" ]]    || { echo "ERROR: config not found: $config" >&2; exit 1; }
[[ -f "$cov_table" ]] || { echo "ERROR: covariate table not found: $cov_table" >&2; exit 1; }

# threads of XGBoost: the cores of the SLURM job, else XGB_THREADS, else what the shell has set, else all cores.
# (Some clusters set OMP_NUM_THREADS=1 in every job; the result does not depend on the number of threads.)
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
elif [[ -n "${XGB_THREADS:-}" ]]; then export OMP_NUM_THREADS=$XGB_THREADS
fi

set +u
# shellcheck source=/dev/null
source "$config"
set -u
traits=("$@")
[[ ${#traits[@]} -gt 0 ]] || traits=("${proteins[@]}")

block_size=${BLOCK_SIZE:-${block_sizes[0]}}
bw=${BANDWIDTH:-${bandwidths[0]}}
hyper=${XGB_HYPERPARAMS:-$HERE/xgboost_hyperparameters_7.json}
run_data_dir=${storage_path}/runs/${run_name}_data
bed_base_init=$(basename "$bed_source_prefix_init")
prep="$HERE/../../preprocess/prepare_covariates.py"
mkdir -p "$out_dir/cov"

failed=0
for trait in "${traits[@]}"; do
    for thr in "${thresholds[@]}"; do
        thr_str=${thr//./p}
        bed=${run_data_dir}/${trait}/intermediates/x1_hat_${bed_base_init}_mb${block_size}_bw${bw}_thr${thr_str}_mask_mapped
        phen=${run_data_dir}/phen/${trait}_${run_name}
        name=${trait}_thr${thr_str}
        if [[ ! -f ${bed}_train.bed ]]; then
            echo "ERROR: ${bed}_train.bed not found: has the pipeline finished Step 3 for ${trait}?" >&2
            failed=1; continue
        fi
        # covariates of each split: with header, in the order of the people of the split
        for split in train val test; do
            python "$prep" --cov "$cov_table" --fam "${bed}_${split}.fam" --header \
                --out "$out_dir/cov/${name}_${split}.cov" > /dev/null
        done
        pred_arg=()
        [[ "${OUT_PRED:-0}" == "1" ]] && pred_arg=(--out-pred "$out_dir/${name}")
        echo "XGBoost: ${trait}, threshold ${thr}: $(wc -l < "${bed}_train.bim") columns, log ${out_dir}/${name}_xgboost.log"
        if ! PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" python -W ignore::SyntaxWarning "$HERE/xgboost_infere.py" \
                --bed-train "${bed}_train.bed" --bed-val "${bed}_val.bed" --bed-test "${bed}_test.bed" \
                --cov-train "$out_dir/cov/${name}_train.cov" --cov-val "$out_dir/cov/${name}_val.cov" \
                --cov-test "$out_dir/cov/${name}_test.cov" \
                --phen-train "${phen}_train.phen" --phen-val "${phen}_val.phen" --phen-test "${phen}_test.phen" \
                --hyperparams "$hyper" ${pred_arg[@]+"${pred_arg[@]}"} \
                --out "$out_dir/${name}" > "$out_dir/${name}_xgboost.log" 2>&1; then
            echo "ERROR: XGBoost failed for ${trait}; see ${out_dir}/${name}_xgboost.log" >&2
            failed=1; continue
        fi
        grep -E "^Test metrics" "$out_dir/${name}_xgboost.log" | sed 's/^/  /'
    done
done
exit $failed
