#!/bin/bash
# Checks that torch in the venv can use a GPU on a compute node (SLURM settings from config.sh) and,
# if not, says why. Extra arguments go to srun and override config.sh, e.g.
#   bash check_gpu.sh
#   bash check_gpu.sh --exclude=<node>            # avoid one node
#   bash check_gpu.sh --gres=gpu:a100:1           # ask for a GPU type (names: sinfo -p gpu -o "%20N %40G")
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
load_config
slurm_args
SLURM_ARGS=("${SLURM_ARGS[@]/--time=*/--time=00:05:00}")

echo "srun ${SLURM_ARGS[*]} $* ..."
srun "${SLURM_ARGS[@]}" "$@" --job-name=kumo_gpucheck --export=ALL,KUMO_CONFIG="$CONFIG_FILE" bash -c '
    set -uo pipefail
    source "'"$PIPELINE_DIR"'/_common.sh"
    load_config
    activate_env
    echo "node         : $(hostname) | CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>} | ulimit -v: $(ulimit -v)"
    echo "devices      : $(ls /dev/nvidia* 2>/dev/null | tr "\n" " ")"
    echo "nvidia_uvm   : $(grep -q "^nvidia_uvm " /proc/modules 2>/dev/null && echo loaded || echo NOT loaded)"
    echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-<unset>}"
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader 2>/dev/null \
        | sed "s/^/nvidia-smi   : /" || echo "nvidia-smi   : not available"
    python "'"$PIPELINE_DIR"'/gpu_diag.py" 2>&1 | grep -v "UserWarning\|_cuda_getDeviceCount"
'
