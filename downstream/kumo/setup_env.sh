#!/bin/bash
# One-time setup, on a LOGIN node (needs internet):  bash setup_env.sh
#   1. creates the virtualenv  ($KUMO_VENV from config.sh)
#   2. installs torch + NVIDIA structured-data-models (pinned to the version this pipeline was tested with)
#   3. downloads the Kumo Tabular weights into $HF_HOME (compute nodes then need no internet)
# Options:
#   --small   download only the small model (enough for the demo); without it: the small and the large model
#   --cpu     install the CPU-only build of PyTorch (much smaller; for machines without a GPU)
# Safe to rerun, also with other options (e.g. without --small to add the large model).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
load_config

sizes="small large $MODEL_SIZE"
for arg in "$@"; do
    case "$arg" in
        --small) sizes="small" ;;
        --cpu)   TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu" ;;
        *)       die "unknown option $arg (options: --small, --cpu)" ;;
    esac
done

SDM_URL="git+https://github.com/NVIDIA/structured-data-models.git@6bc86cf660fdc2e94f2ebadf4a2feecbb6e237aa"

activate_env --no-venv
command -v python3 >/dev/null || die "python3 not found (is PYTHON_MODULE=$PYTHON_MODULE right?)"
echo "python: $(command -v python3) ($(python3 --version))"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
    || die "structured-data-models needs Python >= 3.11; set PYTHON_MODULE in config.sh"

if [[ ! -f "$KUMO_VENV/bin/activate" ]]; then
    echo "creating venv at $KUMO_VENV"
    python3 -m venv "$KUMO_VENV"
fi
activate_env

echo "installing PyTorch and NVIDIA structured-data-models into $KUMO_VENV (a download of up to several GB; this takes a few minutes)"
python -m pip install --quiet --upgrade pip
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
    python -m pip install --quiet --upgrade --force-reinstall torch --index-url "$TORCH_INDEX_URL"
else
    python -m pip install --quiet torch
fi
python -m pip install --quiet numpy matplotlib "structured-data-models @ $SDM_URL"

mkdir -p "$HF_HOME" "$PIPELINE_DIR/logs"
for size in $(printf '%s\n' $sizes | awk '!seen[$0]++'); do
echo "downloading model weights ($size) into $HF_HOME"
if ! python "$PIPELINE_DIR/run_kumo.py" --prefetch-only --size "$size" >"$PIPELINE_DIR/logs/weights_download.log" 2>&1; then
    tail -3 "$PIPELINE_DIR/logs/weights_download.log" >&2
    die "could not download the weights from huggingface.co (full log: logs/weights_download.log). Run this on a node with internet access (login node); the packages are installed, rerunning setup_env.sh is safe."
fi
done
echo "weights cached in $HF_HOME"
# for the record: which revision of the weights was downloaded
for ref in "$HF_HOME"/hub/models--*/refs/*; do
    [[ -f "$ref" ]] || continue
    echo "weights revision: $(basename "$(dirname "$(dirname "$ref")")" | sed 's/^models--//; s#--#/#') $(basename "$ref") = $(cat "$ref")"
done | tee "$PIPELINE_DIR/logs/weights_revision.txt"

python - <<'EOF'
import torch, numpy, sdm
from importlib.metadata import version
print(f"OK: torch {torch.__version__} (CUDA build {torch.version.cuda}), numpy {numpy.__version__}, "
      f"structured-data-models {version('structured-data-models')}")
EOF
echo
echo "Setup done. The demo now includes Kumo:  bash demo/run_demo.sh small"
echo "(On a cluster, bash downstream/kumo/check_gpu.sh checks that PyTorch sees a GPU on a compute node.)"
