# Shared helpers, sourced by setup_env.sh, check_gpu.sh, prepare.sh, submit.sh, summarize.sh and run_kumo.sbatch.
# Nothing to edit here.

PIPELINE_DIR="${PIPELINE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
CONFIG_FILE="${KUMO_CONFIG:-$PIPELINE_DIR/config.sh}"

die() { echo "ERROR: $*" >&2; exit 1; }

load_config() {
    [[ -f "$CONFIG_FILE" ]] || die "config file not found: $CONFIG_FILE"
    # shellcheck disable=SC1090
    source "$CONFIG_FILE"
    SELECTION_MODE=${SELECTION_MODE:-regions}
    SELECTION_FILE=${SELECTION_FILE:-}
    X1_FILE=${X1_FILE:-}
    X1_LOG=${X1_LOG:-}
    X1_BED=${X1_BED:-}
    X1_RULE=${X1_RULE:-gvamp-iteration}
    X1_UNFINISHED=${X1_UNFINISHED:-0}
    KEEP_COVARIATES=${KEEP_COVARIATES:-}
    KEEP_TOP_SNPS=${KEEP_TOP_SNPS:-0}
    RIDGE_BASELINE=${RIDGE_BASELINE:-1}
    REGION_PAD_BP=${REGION_PAD_BP:-0}
    SELECT_BED=${SELECT_BED:-}
    SPLIT_SUFFIX=${SPLIT_SUFFIX-.ids}
    if ! declare -p COV_FILES >/dev/null 2>&1; then COV_FILES=(); fi
    if ! declare -p SEEDS >/dev/null 2>&1; then SEEDS=(); fi
    COV_MODE=${COV_MODE:-columns}
    SLURM_MAX_PARALLEL=${SLURM_MAX_PARALLEL:-}
    export HF_HOME
    local v
    for v in PROTEINS TAG BED_PREFIXES PHEN_FILE SPLIT_IDS_PREFIX MAX_COLUMNS CONTEXT \
             MODEL_SIZE NUM_ESTIMATORS QUERY_BATCH KUMO_VENV HF_HOME DATA_DIR RESULTS_DIR; do
        [[ -n "${!v:-}" ]] || die "$v is empty in $CONFIG_FILE"
    done
    [[ "$NUM_ESTIMATORS" == auto || "$NUM_ESTIMATORS" =~ ^[1-9][0-9]*$ ]] \
        || die "NUM_ESTIMATORS must be a number or auto (is '$NUM_ESTIMATORS')"
    [[ "$RIDGE_BASELINE" == 0 || "$RIDGE_BASELINE" == 1 ]] || die "RIDGE_BASELINE must be 0 or 1"
    [[ "$X1_RULE" =~ ^(gvamp-iteration|x1-best|gvamp-best)$ ]] \
        || die "X1_RULE must be gvamp-iteration, x1-best or gvamp-best (is '$X1_RULE')"
    [[ "$X1_UNFINISHED" =~ ^[01]$ ]] || die "X1_UNFINISHED must be 0 or 1 (is '$X1_UNFINISHED')"
    [[ "$KEEP_TOP_SNPS" =~ ^[0-9]+$ ]] || die "KEEP_TOP_SNPS must be a number >= 0 (is '$KEEP_TOP_SNPS')"
    if ((KEEP_TOP_SNPS > 0)) && [[ "$SELECTION_MODE" != effects ]]; then
        die "KEEP_TOP_SNPS needs SELECTION_MODE=effects (SNPs ranked by |x1|)"
    fi
    # SELECT_MAX_SNPS: one number, or a list (a sweep: one dataset per protein x cap x seed)
    if [[ -z "${SELECT_MAX_SNPS[*]:-}" ]]; then SELECT_MAX_SNPS=("$MAX_COLUMNS"); fi
    CAPS=("${SELECT_MAX_SNPS[@]}")
    local n
    for n in "${CAPS[@]}"; do [[ "$n" =~ ^[1-9][0-9]*$ ]] || die "SELECT_MAX_SNPS: '$n' is not a positive number"; done
    case "$SELECTION_MODE" in
        regions) [[ -n "$SELECTION_FILE" ]] || die "SELECTION_MODE=regions needs SELECTION_FILE in $CONFIG_FILE" ;;
        effects)
            [[ -n "$X1_FILE" ]] || die "SELECTION_MODE=effects needs X1_FILE in $CONFIG_FILE"
            if [[ -n "$X1_LOG" && "$X1_FILE" != *"{iter}"* ]]; then
                die "X1_FILE must contain {iter} (the iteration is read from X1_LOG), e.g. ..._it_{iter}.bin; or set X1_LOG=\"\" to use one fixed file"
            fi
            if [[ -z "$X1_LOG" && ( "$X1_FILE" == *"{iter}"* || "$X1_FILE" == *"{est}"* ) ]]; then
                die "X1_FILE contains {iter} or {est} but X1_LOG is empty: both are read from the gVAMP log"
            fi ;;
        *) die "SELECTION_MODE must be regions or effects (is '$SELECTION_MODE')" ;;
    esac
    # seeds: every path that differs between gVAMP seeds must contain {seed}
    if ((${#SEEDS[@]} == 0)); then
        SEEDS=("")   # no seed dimension (one dataset per protein, named <protein>_<TAG>)
        local all="$SPLIT_IDS_PREFIX $SELECTION_FILE $X1_FILE $X1_LOG $X1_BED $PHEN_FILE $SELECT_BED ${BED_PREFIXES[*]} ${COV_FILES[*]+${COV_FILES[*]}}"
        [[ "$all" != *"{seed}"* ]] || die "a path in $CONFIG_FILE contains {seed} but SEEDS is not set"
    else
        local s
        for s in "${SEEDS[@]}"; do [[ "$s" =~ ^[0-9A-Za-z]+$ ]] || die "SEEDS: '$s' is not a seed name (e.g. SEEDS=(1 2 3 4 5))"; done
        [[ "$SPLIT_IDS_PREFIX" == *"{seed}"* ]] \
            || die "SEEDS is set but SPLIT_IDS_PREFIX has no {seed}: every seed would use the same split"
        local selvar=SELECTION_FILE
        [[ "$SELECTION_MODE" == effects ]] && selvar=X1_FILE
        [[ "${!selvar}" == *"{seed}"* ]] || die "SEEDS is set but $selvar has no {seed}: the SNPs must be chosen by the \
gVAMP run of the SAME seed (the run of another seed was trained on part of this seed's test set)"
        if [[ "$SELECTION_MODE" == effects && -n "$X1_BED" && "$X1_BED" != *"{seed}"* ]]; then
            die "SEEDS is set but X1_BED has no {seed}: it must be the BED of the same seed's gVAMP run"
        fi
    fi
}

# fill <template> <protein> [seed] -> template with {protein} and {seed} replaced
fill() { local t="${1//\{protein\}/$2}"; echo "${t//\{seed\}/${3:-}}"; }
for_protein() { fill "$1" "$2" ""; }
templated() { [[ "$1" == *"{protein}"* || "$1" == *"{seed}"* ]]; }

# dataset_name <protein> <seed> <cap>: <protein>_<TAG>[_n<cap> if several caps][_seed<seed>]
dataset_name() {
    local name="${1}_${TAG}"
    if ((${#CAPS[@]} > 1)); then name+="_n${3:?dataset_name needs the cap}"; fi
    if [[ -n "${2:-}" ]]; then name+="_seed${2}"; fi
    echo "$name"
}

split_file() { echo "$(fill "$SPLIT_IDS_PREFIX" "$1" "$2")_$3${SPLIT_SUFFIX}"; }   # <protein> <seed> <split>

# BED prefixes of one (protein, seed) -> BEDS
bed_prefixes() {
    BEDS=()
    local b
    for b in "${BED_PREFIXES[@]}"; do BEDS+=("$(fill "$b" "$1" "$2")"); done
}

# one SLURM array task / one dataset per (protein, cap, seed) -> TASK_PROTEIN[i], TASK_CAP[i], TASK_SEED[i]
build_tasks() {
    TASK_PROTEIN=()
    TASK_CAP=()
    TASK_SEED=()
    local p n s
    for p in "${PROTEINS[@]}"; do
        for n in "${CAPS[@]}"; do
            for s in "${SEEDS[@]}"; do TASK_PROTEIN+=("$p"); TASK_CAP+=("$n"); TASK_SEED+=("$s"); done
        done
    done
}
# submit.sh --final: one task per line of the chosen-caps file (protein, seed, cap; written by summarize.py)
build_final_tasks() {
    TASK_PROTEIN=()
    TASK_CAP=()
    TASK_SEED=()
    local p s n rest
    while IFS=$'\t' read -r p s n rest; do
        [[ -z "$p" || "$p" == protein ]] && continue
        [[ "$s" == - ]] && s=""
        TASK_PROTEIN+=("$p"); TASK_SEED+=("$s"); TASK_CAP+=("$n")
    done <"$1"
}
task_label() {   # <protein> <seed> <cap>
    local l="$1"
    if ((${#CAPS[@]} > 1)); then l+=" n=$3"; fi
    if [[ -n "${2:-}" ]]; then l+=" seed $2"; fi
    echo "$l"
}

# covariate files for one seed -> COV_ARGS
cov_files() {
    COV_ARGS=()
    local f
    for f in ${COV_FILES[@]+"${COV_FILES[@]}"}; do COV_ARGS+=("$(fill "$f" "$1" "$2")"); done
}

# prepare_data.py arguments that define the dataset of one (protein, seed, cap) -> PREP_ARGS (fingerprinted in settings.txt)
prepare_args() {
    local p=$1 s=${2:-} n=${3:-${CAPS[0]}}
    bed_prefixes "$p" "$s"
    PREP_ARGS=(--name "$(dataset_name "$p" "$s" "$n")" --bed "${BEDS[@]}" --phen "$(fill "$PHEN_FILE" "$p" "$s")")
    if [[ "$SELECTION_MODE" == effects ]]; then
        PREP_ARGS+=(--x1 "$(fill "$X1_FILE" "$p" "$s")")
        if [[ -n "$X1_LOG" ]]; then PREP_ARGS+=(--x1-log "$(fill "$X1_LOG" "$p" "$s")"); fi
        if [[ -n "$X1_BED" ]]; then PREP_ARGS+=(--x1-bed "$(fill "$X1_BED" "$p" "$s")"); fi
        # the default adds nothing, so datasets built before X1_RULE existed stay current
        if [[ "$X1_RULE" != gvamp-iteration ]]; then PREP_ARGS+=(--x1-rule "$X1_RULE"); fi
        if ((X1_UNFINISHED)); then PREP_ARGS+=(--x1-allow-unfinished); fi
    else
        PREP_ARGS+=(--selection "$(fill "$SELECTION_FILE" "$p" "$s")")
    fi
    PREP_ARGS+=(--train-ids "$(split_file "$p" "$s" train)")
    if [[ -s "$(split_file "$p" "$s" val)" ]]; then PREP_ARGS+=(--val-ids "$(split_file "$p" "$s" val)"); fi
    PREP_ARGS+=(--test-ids "$(split_file "$p" "$s" test)")
    if [[ "$SELECTION_MODE" == regions && -n "$SELECT_BED" ]]; then PREP_ARGS+=(--select-bed "$(fill "$SELECT_BED" "$p" "$s")"); fi
    PREP_ARGS+=(--select-max-snps "$n" --max-columns "$MAX_COLUMNS")
    if [[ "$SELECTION_MODE" == regions ]]; then PREP_ARGS+=(--region-pad "$REGION_PAD_BP"); fi
    cov_files "$p" "$s"
    if ((${#COV_ARGS[@]} > 0)); then PREP_ARGS+=(--cov "${COV_ARGS[@]}"); fi
}

# dataset_status <protein> <seed> <cap> -> missing | current | stale   (data/<name>/ vs. the current config)
dataset_status() {
    local d
    d="$DATA_DIR/$(dataset_name "$1" "${2:-}" "${3:-${CAPS[0]}}")"
    if [[ ! -f "$d/dataset.npz" ]]; then echo missing; return; fi
    prepare_args "$1" "${2:-}" "${3:-}"
    if [[ -f "$d/settings.txt" && "$(printf '%s\n' "${PREP_ARGS[@]}")" == "$(cat "$d/settings.txt")" ]]; then
        echo current
    else
        echo stale
    fi
}

# what differs between a dataset's recorded settings and the current config
settings_diff() {
    local d
    d="$DATA_DIR/$(dataset_name "$1" "${2:-}" "${3:-${CAPS[0]}}")"
    if [[ ! -f "$d/settings.txt" ]]; then echo "    (no settings record: built by an older version of the pipeline)"; return; fi
    prepare_args "$1" "${2:-}" "${3:-}"
    diff <(paste -sd' ' "$d/settings.txt" | sed 's/ --/\n--/g') <(printf '%s\n' "${PREP_ARGS[@]}" | paste -sd' ' | sed 's/ --/\n--/g') \
        | grep '^[<>]' | sed -e 's/^</    dataset:/' -e 's/^>/    config: /' || true
}

check_filled() {
    local bad=() v p
    for v in TAG PHEN_FILE SELECTION_FILE X1_FILE X1_LOG X1_BED SPLIT_IDS_PREFIX KUMO_VENV HF_HOME DATA_DIR RESULTS_DIR; do
        if [[ "${!v:-}" == *FILL_ME* ]]; then bad+=("$v"); fi
    done
    for p in "${BED_PREFIXES[@]}"; do
        if [[ "$p" == *FILL_ME* ]]; then bad+=("BED_PREFIXES"); fi
    done
    if ((${#bad[@]} > 0)); then die "replace FILL_ME in $CONFIG_FILE for: ${bad[*]} (set GVAMP_CONFIG at the top of that file: the locations of the gVAMP run are taken from it)"; fi
}

# Load the python module (if the cluster has `module`) and activate the venv.
activate_env() {
    set +u
    if ! type module >/dev/null 2>&1; then
        for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
            [[ -f "$f" ]] && source "$f" && break
        done
    fi
    if [[ -n "${PYTHON_MODULE:-}" ]] && type module >/dev/null 2>&1; then
        module load "$PYTHON_MODULE" || { set -u; die "module load $PYTHON_MODULE failed"; }
    fi
    if [[ "${1:-}" != "--no-venv" ]]; then
        [[ -f "$KUMO_VENV/bin/activate" ]] || { set -u; die "no venv at $KUMO_VENV -- run: bash setup_env.sh"; }
        source "$KUMO_VENV/bin/activate"
    fi
    set -u
}

# sbatch arguments from config.sh
slurm_args() {
    SLURM_ARGS=(--gres="$SLURM_GRES" --time="$SLURM_TIME" --mem="$SLURM_MEM" --cpus-per-task="$SLURM_CPUS")
    [[ -n "${SLURM_PARTITION:-}" ]] && SLURM_ARGS+=(--partition="$SLURM_PARTITION")
    if [[ -n "${SLURM_EXTRA:-}" ]]; then
        local extra
        read -r -a extra <<<"$SLURM_EXTRA"
        SLURM_ARGS+=("${extra[@]}")
    fi
}
