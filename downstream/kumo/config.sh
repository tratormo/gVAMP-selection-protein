# =============================================================================
#  config.sh -- the ONLY file you need to edit.
#
#  In paths, '{protein}' is replaced by each name in PROTEINS and '{seed}' by each seed in SEEDS.
#  `bash prepare.sh --check` tells you if anything is missing (and which seeds are complete).
#  Replace every FILL_ME; the scripts stop while one is left.
# =============================================================================

# ---- the gVAMP run whose output is used -----------------------------------------
GVAMP_CONFIG=FILL_ME     # the pipeline config of that run (the file you gave to run.sh)
THRESHOLD=0.999          # which of its budgets: the variants are ranked by the Stage 2 fit of this threshold
                         # (manuscript: 0.999, the 0.1% budget)
eval "$(bash "$PIPELINE_DIR/../../tools/gvamp_names.sh" "$GVAMP_CONFIG" "$THRESHOLD")"   # sets the GV_ names below

# ---- what to run -------------------------------------------------------------
PROTEINS=("${GV_TRAITS[@]}")   # trait names; default: the traits of the gVAMP config. Or a list: PROTEINS=(a b c)
SEEDS=()                 # empty: the one split of the gVAMP run above. For several gVAMP runs that differ in the seed,
                         # list the seeds, e.g. SEEDS=(1 2 3), and write {seed} into every path below that differs
                         # between them (prepare.sh --check lists what is missing)
TAG="stage2_top1024"     # dataset name = <protein>_<TAG>  (data/..., results/...)

RUN=$GV_RUN_DATA         # data folder of the gVAMP run
RUN_LOGS=$GV_RUN_LOGS    # its log folder

# ---- BEDs: PLINK prefixes (path without .bed/.bim/.fam), same people, same build --
BED_REDUCED=$GV_BED_REDUCED    # reduced panel (Stage 1)
BED_DENSE=$GV_BED_DENSE        # dense panel (Stage 2), as dosages

# ---- how the SNPs are chosen ---------------------------------------------------
SELECTION_MODE=effects   # effects: the SELECT_MAX_SNPS rows with the largest |x1| of a gVAMP iterate (below)
                         # regions: gVAMP's ranked region table (further below)

# -- effects: X1_FILE is gVAMP's float64 iterate, one value per .bim row of X1_BED (or of BED_PREFIXES when X1_BED is
#    empty). {iter} is replaced by the iteration gVAMP selected (best validation R2), read from X1_LOG.
#    x1_hat = <est_name>_it_{iter}.bin, x2_hat = <est_name>_x2_hat_it_{iter}.bin.
#    {est} in X1_FILE = the estimate name from the log file name (<est_name>_gvamp_output.log). With {est}, X1_LOG may
#    match several runs (e.g. a grid): the one with the best validation R2 is used.
#    X1_BED: the BED the x1 vector belongs to, if the columns should come from ANOTHER BED. Rows rsX_oh0/1/2 of a
#    genotype-class (one-hot) BED are one SNP, scored by the size of their x1 values together; the top SNPs are looked
#    up in BED_PREFIXES by variant ID (else chr:pos + alleles). Use the run's _train BED: its .fam is checked against
#    the test split.
X1_FILE=$RUN/{protein}/iterates/{est}_it_{iter}.bin
X1_LOG="$RUN_LOGS/{protein}/x1_hat_${GV_STEM}_*_gvamp_output.log"     # the Stage 2 fit(s) of THRESHOLD
X1_BED="$RUN/{protein}/intermediates/${GV_STEM}_train"                # the Stage 2 training BED (genotype classes)
X1_RULE=gvamp-best       # which estimate ranks the SNPs: gvamp-best (gVAMP's best of x1_hat / x2_hat by validation R2,
                         # as in the manuscript) | gvamp-iteration (x1_hat at the iteration gVAMP selected) | x1-best
                         # (x1_hat at its own best iteration)
#X1_UNFINISHED=1         # a Stage 2 fit that hit its time limit: use the best iteration it finished

# -- regions: regions are added in rank order until the number of SNPs they contain IN SELECT_BED would exceed
#    SELECT_MAX_SNPS; then every SNP of those regions in BED_PREFIXES becomes a column.
SELECTION_FILE=""        # e.g. $RUN/{protein}/intermediates/MASK_NAME.selection_full_bp.tsv
SELECT_BED=$BED_REDUCED  # the BED the table was made on
REGION_PAD_BP=1000       # gVAMP gene window = gene +- bw kb (bw1 -> 1000)

SELECT_MAX_SNPS=1024     # effects: number of SNPs taken; regions: SNP cap counted on SELECT_BED
                         # a list, e.g. (128 256 512 1024), runs a sweep: one dataset per protein x cap x seed

# ---- data: BED_PREFIXES rows become model columns ------------------------------
# More than MAX_COLUMNS columns -> prepare.sh stops with an error. Above 500 columns Kumo itself gives each ensemble
# member a different 500-column subset (then consider a larger NUM_ESTIMATORS).
BED_PREFIXES=($BED_DENSE)   # several prefixes = individuals pooled (e.g. a run's _train/_val/_test BEDs); the split
                            # files decide train/val/test. May contain {protein} / {seed} (per-protein BEDs of a gVAMP run)
MAX_COLUMNS=4200

# ---- phenotype: 'FID IID value', one whole file per protein ------------------
PHEN_FILE=$GV_PHEN_DIR/{protein}.phen

# ---- covariates (optional): 'FID IID v1 v2 ...' per line, header optional; files pooled by IID ----
# Empty list = no covariates. People without covariates are dropped. One-hot blocks (centre, batch, ...) are found
# automatically and become one categorical column each (lossless).
COV_FILES=($GV_COV_TABLE)      # COV_TABLE_FILE of config/paths.env

# ---- split: <SPLIT_IDS_PREFIX>_train<SPLIT_SUFFIX>, _val..., _test... ---------
# gVAMP's split of the reduced panel. Only the IID column (2nd) is read.
SPLIT_IDS_PREFIX=$GV_SPLIT_PREFIX
SPLIT_SUFFIX=.ids

# ---- model settings (defaults are fine) --------------------------------------
CONTEXT=train+val        # labelled context; test is predicted. CONTEXT=train: val is predicted too, and a sweep over
                         # SELECT_MAX_SNPS then picks the cap per protein x seed on validation (summarize.sh)
COV_MODE=columns         # columns: covariates are extra model columns (count towards MAX_COLUMNS)
                         # residualize: linear covariate fit first, Kumo predicts the rest from the SNPs
                         # none: ignore the covariates (changing COV_MODE only needs bash submit.sh)
KEEP_COVARIATES="age sex" # above 500 model columns every ensemble member still gets these covariates. Names as in the
                         # header of your covariate table (also listed in data/<dataset>/covariates.tsv); numerical
                         # ones; COV_MODE=columns. Manuscript: age and sex. "" = none. (The categorical
                         # covariates, i.e. the one-hot blocks, go to every member in any case.)
KEEP_TOP_SNPS=128        # SELECTION_MODE=effects: above 500 model columns every ensemble member also gets the N SNPs
                         # with the largest |x1|; the other SNPs are shared out over the members. 0 = off
RIDGE_BASELINE=0         # 1 = also fit a ridge regression on the same columns (the covariates-only fit is always made)
MODEL_SIZE=large         # small | medium | large
#MODEL_SIZE_LOCAL=small  # the model for runs on a CPU with --local, if it is to differ (the large one is slow there)
NUM_ESTIMATORS=auto      # ensemble members; auto = 8, and above 500 model columns enough members that each column
                         # is seen by ~8 of them (every member gets its own 500-column subset): 20 for 1024 SNPs
QUERY_BATCH=2048         # test people per forward pass

# ---- environment (defaults: everything inside this folder, where setup_env.sh installs it) ---
source "$PIPELINE_DIR/../../config/kumo_site.env"     # your cluster: GPU partition, Python module
PYTHON_MODULE=$KUMO_PYTHON_MODULE         # `module load` before creating/using the venv (empty = no modules)
KUMO_VENV="$PIPELINE_DIR/venv"            # created by setup_env.sh
HF_HOME="$PIPELINE_DIR/hf_cache"          # model weights cache (~1 GB)
TORCH_INDEX_URL=""                        # empty = default PyPI torch
DATA_DIR="$PIPELINE_DIR/data"
RESULTS_DIR="$PIPELINE_DIR/results"

# ---- SLURM ---------------------------------------------------------------------
SLURM_PARTITION=$KUMO_SLURM_PARTITION    # from config/kumo_site.env
[[ "$SLURM_PARTITION" == default ]] && SLURM_PARTITION=""
SLURM_GRES=$KUMO_SLURM_GRES              # a GPU with 48 GB or more for 1,024 SNPs and 20 members (manuscript: one H100);
                         # type names: sinfo -p gpu -o "%20N %40G"
SLURM_TIME=04:00:00      # per trait; generous: a trait took about two minutes on an H100
SLURM_MEM=32G
SLURM_CPUS=4
SLURM_MAX_PARALLEL=""    # e.g. 10 = at most 10 tasks of the array at once (empty = no limit)
SLURM_EXTRA=$KUMO_SLURM_EXTRA           # anything else for sbatch, from config/kumo_site.env
