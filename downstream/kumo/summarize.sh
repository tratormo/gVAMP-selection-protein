#!/bin/bash
# Aggregate results over proteins and seeds (loads the python module + venv, then runs summarize.py):
#   bash summarize.sh                 most recent submit
#   bash summarize.sh --job <job id>  a specific submit
#   bash summarize.sh --all           everything (most recent run per dataset + settings)
# Writes results/summary_<job>.tsv (per run), results/summary_<job>_proteins.tsv (per protein over seeds + ALL)
# and results/summary_<job>.png (R2 with error bars, average over proteins on top).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
load_config
activate_env
if ! python -c "import matplotlib" 2>/dev/null; then
    echo "installing matplotlib into $KUMO_VENV (needed for the plot; once)"
    python -m pip install --quiet matplotlib || echo "WARNING: pip install matplotlib failed; tables are written, the plot is skipped" >&2
fi
python "$PIPELINE_DIR/summarize.py" --results-dir "$RESULTS_DIR" "$@"
