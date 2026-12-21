#!/bin/bash
# Build the model-ready dataset for every protein x cap x seed in config.sh. Runs locally (numpy only).
#   bash prepare.sh --check       only check inputs and which datasets need (re)building
#   bash prepare.sh               build missing datasets; datasets that match config.sh are skipped
#   bash prepare.sh --overwrite   also rebuild datasets that were built with other settings
#   bash prepare.sh --part I/N    only datasets I, I+N, I+2N, ... of the list (I = 0..N-1), so N jobs can build
#                                 them in parallel (a CPU job array, see below)
# The split is never redrawn: it is read from gVAMP's .ids files (SPLIT_IDS_PREFIX).
# Many datasets (a sweep): run it as a CPU job instead of on the login node, e.g.
#   sbatch -c 2 --mem=32G -t 04:00:00 -o logs/prepare_%j.log --wrap "bash prepare.sh"
# or as N parallel parts (part I owns datasets I, I+N, I+2N, ... of the list; the single quotes matter):
#   sbatch --array=0-9 -c 2 --mem=32G -t 04:00:00 -o logs/prepare_%A_%a.log --wrap 'bash prepare.sh --part $SLURM_ARRAY_TASK_ID/10'
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
load_config
check_filled

CHECK_ONLY=0
OVERWRITE=0
PART=""
SKIP_MISSING=0
args=("$@")
for ((k = 0; k < ${#args[@]}; k++)); do
    case "${args[$k]}" in
        --check) CHECK_ONLY=1 ;;
        --overwrite) OVERWRITE=1 ;;
        --part) k=$((k + 1)); PART=${args[$k]:-} ;;
        --skip-missing) SKIP_MISSING=1 ;;
        --part=*) PART=${args[$k]#--part=} ;;
        *) die "unknown option ${args[$k]} (use --check, --overwrite, --part I/N or --skip-missing)" ;;
    esac
done
if [[ -n "$PART" ]]; then
    [[ "$PART" =~ ^([0-9]+)/([1-9][0-9]*)$ ]] || die "--part must look like I/N, e.g. 0/10 (is '$PART')"
    PART_I=${BASH_REMATCH[1]} PART_N=${BASH_REMATCH[2]}
    ((PART_I < PART_N)) || die "--part $PART: I must be 0..$((PART_N - 1))"
fi
build_tasks

# ---- check inputs: shared files, then every (protein, seed)
missing=()
need() { [[ -s "$1" ]] || missing+=("$1"); }
need_glob() { compgen -G "$1" >/dev/null || missing+=("$1   (no file matches)"); }
need_bed() { local ext; for ext in bed bim fam; do need "$1.$ext"; done; }
for prefix in "${BED_PREFIXES[@]}"; do templated "$prefix" || need_bed "$prefix"; done
if [[ "$SELECTION_MODE" == regions && -n "$SELECT_BED" ]] && ! templated "$SELECT_BED"; then need "$SELECT_BED.bim"; fi
n_shared=${#missing[@]}
declare -A seed_missing=() ps_missing=()
for p in "${PROTEINS[@]}"; do
    for s in "${SEEDS[@]}"; do
        before=${#missing[@]}
        for prefix in "${BED_PREFIXES[@]}"; do templated "$prefix" && need_bed "$(fill "$prefix" "$p" "$s")"; done
        need "$(fill "$PHEN_FILE" "$p" "$s")"
        if [[ "$SELECTION_MODE" == effects ]]; then
            x1=$(fill "$X1_FILE" "$p" "$s")
            x1=${x1//\{iter\}/*}
            need_glob "${x1//\{est\}/*}"
            if [[ -n "$X1_LOG" ]]; then need_glob "$(fill "$X1_LOG" "$p" "$s")"; fi
            if [[ -n "$X1_BED" ]]; then need "$(fill "$X1_BED" "$p" "$s").bim"; need "$(fill "$X1_BED" "$p" "$s").fam"; fi
        else
            need "$(fill "$SELECTION_FILE" "$p" "$s")"
            if [[ -n "$SELECT_BED" ]] && templated "$SELECT_BED"; then need "$(fill "$SELECT_BED" "$p" "$s").bim"; fi
        fi
        need "$(split_file "$p" "$s" train)"
        need "$(split_file "$p" "$s" test)"
        if [[ "$CONTEXT" == "train+val" ]]; then need "$(split_file "$p" "$s" val)"; fi
        cov_files "$p" "$s"
        for f in ${COV_ARGS[@]+"${COV_ARGS[@]}"}; do need "$f"; done
        for ((k = before; k < ${#missing[@]}; k++)); do seed_missing["${s:--}|${missing[$k]}"]=1; done
        if ((${#missing[@]} > before)); then ps_missing["$p|${s:--}"]=1; fi
    done
done
if ((${#missing[@]} > 0 && SKIP_MISSING && n_shared == 0)); then
    printf '%s\n' "${missing[@]}" | sort -u | sed -n '1,20p' | sed 's/^/missing or empty: /' >&2
    if (($(printf '%s\n' "${missing[@]}" | sort -u | wc -l) > 20)); then echo "  ..." >&2; fi
    echo "--skip-missing: ${#ps_missing[@]} protein x seed(s) with missing input files are left out:" \
        "$(printf '%s\n' "${!ps_missing[@]}" | sort | sed -n '1,10p' | sed 's/|-$//; s/|/ seed /' | paste -sd, | sed 's/,/, /g')$( ((${#ps_missing[@]} > 10)) && echo ', ...')" >&2
    missing=()
fi
if ((${#missing[@]} > 0)); then
    printf '%s\n' "${missing[@]}" | sort -u | sed 's/^/missing or empty: /' >&2
    if [[ -n "${SEEDS[0]}" ]]; then
        ok=() bad=()
        for s in "${SEEDS[@]}"; do
            nmiss=0
            for key in "${!seed_missing[@]}"; do [[ "$key" == "$s|"* ]] && nmiss=$((nmiss + 1)); done
            if ((nmiss > 0)); then bad+=("$s ($nmiss file(s))"); else ok+=("$s"); fi
        done
        echo "seeds with all inputs: ${ok[*]:-none} | seeds with missing inputs: ${bad[*]:-none}" >&2
        if ((n_shared == 0 && ${#ok[@]} > 0)); then
            echo "(to run only the complete seeds: SEEDS=(${ok[*]}) in config.sh)" >&2
        fi
    fi
    die "$(printf '%s\n' "${missing[@]}" | sort -u | wc -l) input file(s) not found -- fix the paths in $CONFIG_FILE$( ((n_shared == 0)) && echo ", or leave those proteins out: bash prepare.sh --skip-missing ...")"
fi
caps="${CAPS[*]}"
if [[ "$SELECTION_MODE" == effects ]]; then
    how="SNPs = the ${caps// /|} largest |x1| (gVAMP iterate${X1_LOG:+ at the best-validation iteration from the log})"
else
    how="selection on ${SELECT_BED:-the data BED} (<= ${caps// /|} SNPs)"
fi
echo "$( ((${#ps_missing[@]})) && echo "other input files found" || echo "all input files found"): ${#BED_PREFIXES[@]} data BED prefix(es), $how, ${#COV_FILES[@]} covariate file(s), \
${#PROTEINS[@]} protein(s) x ${#CAPS[@]} cap(s) x ${#SEEDS[@]} seed(s)$([[ -n "${SEEDS[0]}" ]] && echo " (${SEEDS[*]})")"

# ---- which datasets need building
todo=()
stale=()
no_input=()
n_mine=0
for i in "${!TASK_PROTEIN[@]}"; do
    # --part I/N: this job owns the datasets at positions I, I+N, I+2N, ... of the full list (fixed, so parts that
    # start at different times never overlap, and never look at datasets another part is still writing)
    if [[ -n "$PART" ]] && ((i % PART_N != PART_I)); then continue; fi
    n_mine=$((n_mine + 1))
    p=${TASK_PROTEIN[$i]} s=${TASK_SEED[$i]} n=${TASK_CAP[$i]}
    if [[ -n "${ps_missing["$p|${s:--}"]:-}" ]]; then
        no_input+=("$(task_label "$p" "$s" "$n") (input files missing)")
        printf '  %-26s data/%-40s %s\n' "$(task_label "$p" "$s" "$n")" "$(dataset_name "$p" "$s" "$n")/" "input files missing"
        continue
    fi
    status=$(dataset_status "$p" "$s" "$n")
    printf '  %-26s data/%-40s %s\n' "$(task_label "$p" "$s" "$n")" "$(dataset_name "$p" "$s" "$n")/" "$status"
    case "$status" in
        missing) todo+=("$i") ;;
        stale) stale+=("$i"); todo+=("$i") ;;
    esac
done
if ((${#stale[@]} > 0 && ! OVERWRITE)); then
    for i in "${stale[@]}"; do
        echo "data/$(dataset_name "${TASK_PROTEIN[$i]}" "${TASK_SEED[$i]}" "${TASK_CAP[$i]}") was built with other settings:" >&2
        settings_diff "${TASK_PROTEIN[$i]}" "${TASK_SEED[$i]}" "${TASK_CAP[$i]}" >&2
    done
    die "use a new TAG in config.sh (keeps the old data and results apart), or rebuild: bash prepare.sh --overwrite"
fi
if ((CHECK_ONLY)); then
    if ((${#no_input[@]})); then echo "${#no_input[@]} dataset(s) cannot be built (input files missing; left out with --skip-missing)"; fi
    exit 0
fi
if [[ -n "$PART" ]]; then echo "part $PART: ${#todo[@]} of its $n_mine datasets to build (${#TASK_PROTEIN[@]} in the config)"; fi
if ((${#todo[@]} == 0 && ${#no_input[@]} == 0)); then echo "all datasets are up to date with config.sh. Next: bash submit.sh"; exit 0; fi

# ---- prepare (a dataset that cannot be built is reported at the end; the others are still built)
activate_env
failed=()
for i in "${todo[@]}"; do
    p=${TASK_PROTEIN[$i]} s=${TASK_SEED[$i]} n=${TASK_CAP[$i]}
    echo
    echo "=== $(task_label "$p" "$s" "$n") ==="
    prepare_args "$p" "$s" "$n"
    extra=(--protein "$p")
    if [[ -n "$s" ]]; then extra+=(--split-seed "$s"); fi
    if ((OVERWRITE)); then extra+=(--overwrite); fi
    if ! python "$PIPELINE_DIR/prepare_data.py" "${PREP_ARGS[@]}" --out-dir "$DATA_DIR" "${extra[@]}"; then
        failed+=("$(task_label "$p" "$s" "$n") (data/$(dataset_name "$p" "$s" "$n"))")
        echo "FAILED: $(task_label "$p" "$s" "$n") -- see the ERROR line above; continuing with the next dataset"
        continue
    fi
    printf '%s\n' "${PREP_ARGS[@]}" >"$DATA_DIR/$(dataset_name "$p" "$s" "$n")/settings.txt"
done
failed+=(${no_input[@]+"${no_input[@]}"})
if ((${#failed[@]})); then
    mkdir -p "$PIPELINE_DIR/logs"
    flist="$PIPELINE_DIR/logs/prepare_failed_$(date +%Y%m%d-%H%M%S)_$$.txt"
    printf '%s\n' "${failed[@]}" >"$flist"
    echo
    echo "$((${#todo[@]} + ${#no_input[@]} - ${#failed[@]})) dataset(s) built, ${#failed[@]} NOT BUILT (listed in logs/$(basename "$flist");"
    echo "the reason is the ERROR line printed for each). To run the others: bash submit.sh --skip-missing"
    exit 1
fi
echo
if [[ -n "$PART" ]]; then
    echo "part $PART done. When all parts are done: bash prepare.sh --check (all current), then bash submit.sh"
else
    echo "datasets ready in $DATA_DIR. Next: bash submit.sh"
fi
