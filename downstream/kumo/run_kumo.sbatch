#!/bin/bash
# GPU job for ONE protein x cap x seed. Submit it with `bash submit.sh` (resources and paths come from config.sh).
# Task $SLURM_ARRAY_TASK_ID runs the i-th (protein, cap, seed), protein-major. Extra arguments go to run_kumo.py.
set -euo pipefail
PIPELINE_DIR="${SLURM_SUBMIT_DIR:?submit this with: bash submit.sh}"
source "$PIPELINE_DIR/_common.sh"
load_config
build_tasks
if [[ -n "${FINAL_TASKS_FILE:-}" ]]; then build_final_tasks "$FINAL_TASKS_FILE"; fi   # submit.sh --final

idx=${SLURM_ARRAY_TASK_ID:-0}
((idx < ${#TASK_PROTEIN[@]})) || die "array index $idx but only ${#TASK_PROTEIN[@]} task(s) in config"
protein=${TASK_PROTEIN[$idx]}
seed=${TASK_SEED[$idx]}
cap=${TASK_CAP[$idx]}
name=$(dataset_name "$protein" "$seed" "$cap")
status=$(dataset_status "$protein" "$seed" "$cap")
[[ "$status" == current ]] || die "data/$name is $status relative to $CONFIG_FILE (changed after submitting?)"
echo "config: $CONFIG_FILE"

activate_env
export HF_HUB_OFFLINE=1     # weights were downloaded by setup_env.sh
# Kumo's own GPU kernels (Triton) are compiled on first use and cached, by default in ~/.triton/cache, shared by all
# jobs. Jobs starting together on a GPU type with no cached kernels yet raced on it ("'CompiledKernel' object has no
# attribute 'module'"), so every job compiles into its own cache on the node's local disk (a few seconds).
export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/kumo_triton_${SLURM_JOB_ID:-$$}"
mkdir -p "$TRITON_CACHE_DIR"
trap 'rm -rf "$TRITON_CACHE_DIR"' EXIT
echo "job ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${idx} | $(task_label "$protein" "$seed" "$cap") | data/$name | host $(hostname) | $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv 2>/dev/null || echo "(no nvidia-smi)"

python -u "$PIPELINE_DIR/run_kumo.py" \
    --data "$DATA_DIR/$name" \
    --results-dir "$RESULTS_DIR" \
    --size "$MODEL_SIZE" \
    --num-estimators "$NUM_ESTIMATORS" \
    --context "$CONTEXT" \
    --query-batch "$QUERY_BATCH" \
    --cov-mode "$COV_MODE" \
    --max-columns "$MAX_COLUMNS" \
    ${KEEP_COVARIATES:+--keep-covariates $KEEP_COVARIATES} \
    $( ((KEEP_TOP_SNPS)) && echo --keep-top-snps "$KEEP_TOP_SNPS" ) \
    ${FINAL_OF_JOB:+--selected-from "$FINAL_OF_JOB"} \
    ${FINAL_RULE:+--final-rule "$FINAL_RULE"} \
    ${RERUN_OF_JOB:+--rerun-of "$RERUN_OF_JOB"} \
    ${JOB_GROUP:+--job-group "$JOB_GROUP"} \
    $( ((RIDGE_BASELINE)) || echo --no-baseline ) \
    "$@"
