#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Launcher job of the Kumo step (submitted by run.sh after the gVAMP jobs): checks that the Stage 2 fits are there,
# then starts the Kumo pipeline, which submits its own jobs (data sets on CPUs, the model on GPUs).
# Variables: kumo_repo, kumo_config (settings of the Kumo step), gvamp_config (pipeline config), kumo_name, kumo_args.
# The job starts with the same tools as the other jobs (config/job_env.sh); the Kumo scripts then load their own
# environment on top (PYTHON_MODULE and KUMO_VENV of the Kumo config). The jobs of the Kumo pipeline inherit both.
if [[ -f "${GVAMP_SITE_ENV:-}" ]]; then source "$GVAMP_SITE_ENV"; fi
if ! bash "${kumo_repo}/tools/check_gvamp.sh" "$gvamp_config" stage2; then
    echo "NOTE: the traits and thresholds listed above have no finished Stage 2 fit; the Kumo step reports them as missing." >&2
fi
export KUMO_CONFIG="$kumo_config"
export RUN_ALL_KUMO_ARGS="${kumo_args:-}"      # KUMO_RUN_ARGS of the Kumo config: options for run_kumo.py
bash "${kumo_repo}/downstream/kumo/tools/run_all.sh" --name "$kumo_name" "$kumo_config"
