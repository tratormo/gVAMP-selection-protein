# =============================================================================
# Settings of the Kumo step for the demo on the standard data set:
#
#   bash run.sh demo/standard/config.sh --stages kumo --kumo-config demo/standard/kumo_config.sh
#
# Same entries as downstream/kumo/config.sh (the settings of the manuscript). What differs is marked "demo:".
# =============================================================================
DEMO="$PIPELINE_DIR/../../demo/standard"      # not taken from this file's own location: the GPU jobs read a copy of it

# ---- the gVAMP run whose output is used
GVAMP_CONFIG=$DEMO/config.sh
THRESHOLD=0.95           # demo: the 5% budget, the larger of the two (manuscript: 0.999)
eval "$(bash "$DEMO/../../tools/gvamp_names.sh" "$GVAMP_CONFIG" "$THRESHOLD")"

PROTEINS=("${GV_TRAITS[@]}")
SEEDS=()
TAG="stage2_top64"
RUN=$GV_RUN_DATA
RUN_LOGS=$GV_RUN_LOGS
BED_REDUCED=$GV_BED_REDUCED
BED_DENSE=$GV_BED_DENSE

# ---- the variants with the largest absolute coefficient in the Stage 2 fit of that budget
SELECTION_MODE=effects
X1_FILE=$RUN/{protein}/iterates/{est}_it_{iter}.bin
X1_LOG="$RUN_LOGS/{protein}/x1_hat_${GV_STEM}_*_gvamp_output.log"
X1_BED="$RUN/{protein}/intermediates/${GV_STEM}_train"
X1_RULE=gvamp-best
SELECTION_FILE=""
SELECT_BED=$BED_REDUCED
REGION_PAD_BP=1000
SELECT_MAX_SNPS=64       # demo (manuscript: 1024)

# ---- data
BED_PREFIXES=($BED_DENSE)
MAX_COLUMNS=4200
PHEN_FILE=$GV_PHEN_DIR/{protein}.phen
COV_FILES=($GV_COV_TABLE)
SPLIT_IDS_PREFIX=$GV_SPLIT_PREFIX
SPLIT_SUFFIX=.ids

# ---- model
CONTEXT=train+val
COV_MODE=columns
KEEP_COVARIATES="age sex"
KEEP_TOP_SNPS=128
RIDGE_BASELINE=1         # demo: also a ridge regression on the same columns, for comparison (manuscript: 0)
MODEL_SIZE=small         # demo: the small model, on a CPU and on a GPU (manuscript: large)
KUMO_RUN_ARGS="--device auto"   # demo: a GPU job uses its GPU if the installed PyTorch supports GPUs, else the CPU
NUM_ESTIMATORS=2         # demo (manuscript: auto, which gives 20 members for 1,024 variants)
QUERY_BATCH=2048

# ---- environment
source "$PIPELINE_DIR/../../config/kumo_site.env"     # your cluster: GPU partition, Python module
PYTHON_MODULE=$KUMO_PYTHON_MODULE
KUMO_VENV="${KUMO_VENV:-$PIPELINE_DIR/venv}"        # created by downstream/kumo/setup_env.sh
HF_HOME="${HF_HOME:-$PIPELINE_DIR/hf_cache}"
TORCH_INDEX_URL=""
DATA_DIR="$DEMO/output/kumo/data"
RESULTS_DIR="$DEMO/output/kumo/results"

# ---- SLURM
SLURM_PARTITION=$KUMO_SLURM_PARTITION
[[ "$SLURM_PARTITION" == default ]] && SLURM_PARTITION=""
SLURM_GRES=$KUMO_SLURM_GRES
SLURM_TIME=02:00:00
SLURM_MEM=8G
SLURM_CPUS=2
SLURM_MAX_PARALLEL=""
SLURM_EXTRA=$KUMO_SLURM_EXTRA
