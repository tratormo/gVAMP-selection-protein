#!/bin/bash
# =============================================================================
# The Kumo step on one machine, without SLURM:   KUMO_CONFIG=<config> bash downstream/kumo/run_local.sh [options]
#
# Builds the data sets of the config (prepare.sh) and runs the model on each, one after the other, on the CPU.
# Meant for the demo and for small data; on a cluster use submit.sh, which submits one GPU job per data set.
# The model is MODEL_SIZE of the config, or MODEL_SIZE_LOCAL if the config sets it.
# Options are passed on to run_kumo.py (for example --device cuda on a machine with a GPU).
# =============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
load_config
check_filled
bash "$PIPELINE_DIR/prepare.sh"
activate_env
size=${MODEL_SIZE_LOCAL:-$MODEL_SIZE}
if [[ "$size" != small && " $* " != *" --device "* ]]; then
    echo "WARNING: the $size model on a CPU is slow. For a quick look set MODEL_SIZE_LOCAL=small in the Kumo config; for"
    echo "         real data run without --local, on a GPU through SLURM (docs/troubleshooting.md)."
fi
export HF_HUB_OFFLINE=1     # weights were downloaded by setup_env.sh
rc=0
for protein in "${PROTEINS[@]}"; do for seed in "${SEEDS[@]}"; do for cap in "${CAPS[@]}"; do
    name=$(dataset_name "$protein" "$seed" "$cap")
    echo "== Kumo: $name"
    python -u "$PIPELINE_DIR/run_kumo.py" \
        --data "$DATA_DIR/$name" --results-dir "$RESULTS_DIR" --size "$size" --num-estimators "$NUM_ESTIMATORS" \
        --context "$CONTEXT" --query-batch "$QUERY_BATCH" --cov-mode "$COV_MODE" --max-columns "$MAX_COLUMNS" \
        ${KEEP_COVARIATES:+--keep-covariates $KEEP_COVARIATES} \
        $( ((KEEP_TOP_SNPS)) && echo --keep-top-snps "$KEEP_TOP_SNPS" ) \
        $( ((RIDGE_BASELINE)) || echo --no-baseline ) \
        --device cpu --amp off "$@" || { echo "ERROR: Kumo failed for $name" >&2; rc=1; }
done; done; done
exit $rc
