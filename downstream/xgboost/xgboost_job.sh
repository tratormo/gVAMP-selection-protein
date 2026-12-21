#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Job script of the XGBoost step (submitted by run.sh): one trait, all thresholds of the config.
# Variables: xgb_repo, xgb_config, xgb_cov, xgb_out, xgb_trait; GVAMP_SITE_ENV (tools, see config/site_env.sh).
source "${GVAMP_SITE_ENV:?ERROR: GVAMP_SITE_ENV not set}"
echo "XGBoost job for ${xgb_trait} started at $(date) on $(hostname), cores: ${SLURM_CPUS_PER_TASK:-not set}"
# the inputs come from the gVAMP run: say what is missing instead of failing somewhere inside
if ! bash "${xgb_repo}/tools/check_gvamp.sh" "$xgb_config" mapped "$xgb_trait"; then
    echo "ERROR: the gVAMP run does not hold the inputs of XGBoost for ${xgb_trait} (lines above). Run the gvamp stage first." >&2
    exit 1
fi
bash "${xgb_repo}/downstream/xgboost/run_xgboost.sh" "$xgb_config" "$xgb_cov" "$xgb_out" "$xgb_trait"
rc=$?
echo "XGBoost job for ${xgb_trait} finished at $(date) with exit code $rc"
exit $rc
