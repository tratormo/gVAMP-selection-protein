#!/bin/bash
# Submit one GPU job per protein x cap x seed (a SLURM array); all settings come from config.sh.
#   bash submit.sh                        run every protein in PROTEINS for every cap in SELECT_MAX_SNPS and seed in SEEDS
#   bash submit.sh --num-estimators 16    extra options are passed to run_kumo.py (python run_kumo.py --help)
#   bash submit.sh --final <JOB>          after a sweep with CONTEXT=train (job JOB): one run per protein x seed at the
#                                         cap with the best VALIDATION R2 in JOB, now with context train+val
#   bash submit.sh --final <JOB> --cap N  the same, but every protein x seed at the fixed cap N (one of SELECT_MAX_SNPS;
#                                         the existing datasets are used); JOB's runs at N (context train) are the
#                                         comparison column of the summary
#   bash submit.sh --rerun <JOB>          rerun the tasks of job JOB that left no results (failed / cancelled), with
#                                         JOB's own settings (its config copy) but the SLURM settings of the current
#                                         config (e.g. a new --exclude); the reruns count as part of JOB
#   bash submit.sh --skip-missing ...     (first option) leave out the tasks whose dataset could not be built
# More tasks than the cluster's MaxArraySize allows in one array are submitted as several array jobs; the later ones
# count as part of the first, so `summarize.sh --job <first>` covers all of them.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
load_config
check_filled
build_tasks
SKIP_MISSING=0
if [[ "${1:-}" == --skip-missing ]]; then SKIP_MISSING=1; shift; fi
RERUN_OF=""
RERUN_IDX=()
if [[ "${1:-}" == --rerun ]]; then
    RERUN_OF=${2:-}
    [[ "$RERUN_OF" =~ ^[0-9]+$ ]] || die "usage: bash submit.sh --rerun <job id>"
    shift 2
    if command -v squeue >/dev/null 2>&1 && [[ -n "$(squeue -h -j "$RERUN_OF" 2>/dev/null)" ]]; then
        die "job $RERUN_OF still has tasks waiting or running; rerun once it is finished"
    fi
    if [[ -f "$PIPELINE_DIR/logs/jobgroup_$RERUN_OF.txt" && -z "${KUMO_PART_RERUN:-}" ]]; then
        # job RERUN_OF was submitted as several array jobs: rerun the failed tasks of each of them
        rc=0
        for j in $(cat "$PIPELINE_DIR/logs/jobgroup_$RERUN_OF.txt"); do
            echo "== array job $j (part of job $RERUN_OF)"
            KUMO_PART_RERUN=1 bash "$PIPELINE_DIR/submit.sh" --rerun "$j" "$@" || rc=1
        done
        exit $rc
    fi
    orig=$(sed -n 's/^config: //p' "$PIPELINE_DIR"/logs/kumo_"$RERUN_OF"_*.out 2>/dev/null | head -1)
    if [[ -z "$orig" || ! -f "$orig" ]]; then
        first=$(cat "$PIPELINE_DIR"/logs/kumo_"$RERUN_OF"_*.err 2>/dev/null | grep -m1 . || true)
        die "the tasks of job $RERUN_OF stopped before the model started${first:+. First line of their error logs: $first} (logs/kumo_${RERUN_OF}_*.err)"
    fi
    # SLURM resources from the current config; tasks and every run setting from job RERUN_OF's own config copy
    slurm_args
    SAVED_SLURM_ARGS=("${SLURM_ARGS[@]}")
    SAVED_MAX_PARALLEL=${SLURM_MAX_PARALLEL:-}
    CONFIG_FILE=$orig
    load_config
    build_tasks
    if [[ -n "${FINAL_TASKS_FILE:-}" ]]; then build_final_tasks "$FINAL_TASKS_FILE"; fi
    for i in "${!TASK_PROTEIN[@]}"; do
        name=$(dataset_name "${TASK_PROTEIN[$i]}" "${TASK_SEED[$i]}" "${TASK_CAP[$i]}")
        log="$PIPELINE_DIR/logs/kumo_${RERUN_OF}_$i.out"
        if [[ -f "$log" ]] && ! grep -q "| data/$name |" "$log"; then
            die "task $i of job $RERUN_OF was not data/$name ($log): its config copy $orig was changed?"
        fi
        compgen -G "$RESULTS_DIR/$name/*_j${RERUN_OF}/metrics.json" >/dev/null && continue
        grep -qs "\"rerun_of_job\": \"$RERUN_OF\"" "$RESULTS_DIR/$name"/*/metrics.json && continue
        RERUN_IDX+=("$i")
    done
    if ((${#RERUN_IDX[@]} == 0)); then echo "every task of job $RERUN_OF has results: nothing to rerun"; exit 0; fi
fi
FINAL_OF=""
if [[ -z "$RERUN_OF" && "${1:-}" == --final ]]; then
    FINAL_OF=${2:-}
    [[ "$FINAL_OF" =~ ^[0-9]+$ ]] || die "usage: bash submit.sh --final <job id of the sweep (CONTEXT=train)> [--cap N]"
    shift 2
    FINAL_CAP=""
    if [[ "${1:-}" == --cap ]]; then FINAL_CAP=${2:-}; shift 2; fi
    mkdir -p "$PIPELINE_DIR/logs"
    if [[ -n "$FINAL_CAP" ]]; then
        printf '%s\n' "${CAPS[@]}" | grep -qx -- "$FINAL_CAP" \
            || die "--cap $FINAL_CAP is not one of SELECT_MAX_SNPS (${CAPS[*]}) in $CONFIG_FILE: no datasets for it"
        chosen="$PIPELINE_DIR/logs/fixed_cap${FINAL_CAP}_job${FINAL_OF}_$(date +%Y%m%d-%H%M%S).tsv"
        printf 'protein\tseed\tcap\n' >"$chosen"
        for p in "${PROTEINS[@]}"; do for s in "${SEEDS[@]:-}"; do
            printf '%s\t%s\t%s\n' "$p" "${s:--}" "$FINAL_CAP"; done; done >>"$chosen"
        FINAL_RULE="fixed $FINAL_CAP"
    else
        ((${#CAPS[@]} > 1)) || die "--final needs the sweep's config (several SELECT_MAX_SNPS), or --cap N"
        [[ -f "$KUMO_VENV/bin/activate" ]] || die "no venv at $KUMO_VENV -- run: bash setup_env.sh"
        activate_env
        chosen="$PIPELINE_DIR/logs/chosen_caps_job${FINAL_OF}_$(date +%Y%m%d-%H%M%S).tsv"
        python "$PIPELINE_DIR/summarize.py" --results-dir "$RESULTS_DIR" --job "$FINAL_OF" --no-plot --write-chosen "$chosen" \
            || die "could not read the sweep job $FINAL_OF"
        FINAL_RULE="chosen on validation"
    fi
    declare -A want=()
    for p in "${PROTEINS[@]}"; do for s in "${SEEDS[@]:-}"; do want["$p|$s"]=1; done; done
    build_final_tasks "$chosen"
    fp=() fs=() fc=()
    declare -A have=()
    for i in "${!TASK_PROTEIN[@]}"; do
        k="${TASK_PROTEIN[$i]}|${TASK_SEED[$i]}"
        [[ -n "${want[$k]:-}" ]] || continue
        fp+=("${TASK_PROTEIN[$i]}"); fs+=("${TASK_SEED[$i]}"); fc+=("${TASK_CAP[$i]}"); have["$k"]=1
    done
    miss=()
    for k in "${!want[@]}"; do [[ -n "${have[$k]:-}" ]] || miss+=("${k/|/ seed }"); done
    if ((${#miss[@]})); then
        die "sweep job $FINAL_OF has not finished every cap for: $(printf '%s\n' "${miss[@]}" | sort | tr '\n' ',' | sed 's/,$//; s/,/, /g') (wait, rerun those tasks, or drop them from PROTEINS)"
    fi
    TASK_PROTEIN=("${fp[@]}") TASK_SEED=("${fs[@]}") TASK_CAP=("${fc[@]}")
    printf 'protein\tseed\tcap\n' >"$chosen.tasks"
    for i in "${!TASK_PROTEIN[@]}"; do printf '%s\t%s\t%s\n' "${TASK_PROTEIN[$i]}" "${TASK_SEED[$i]:--}" "${TASK_CAP[$i]}"; done >>"$chosen.tasks"
fi

skipped=()
keep_idx=()
for i in "${!TASK_PROTEIN[@]}"; do
    p=${TASK_PROTEIN[$i]} s=${TASK_SEED[$i]} n=${TASK_CAP[$i]}
    case "$(dataset_status "$p" "$s" "$n")" in
        missing)
            if ((SKIP_MISSING)) && [[ -z "$RERUN_OF" ]]; then skipped+=("$(task_label "$p" "$s" "$n")"); continue; fi
            if [[ -n "$RERUN_OF" ]] && ! printf '%s\n' "${RERUN_IDX[@]}" | grep -qx "$i"; then continue; fi
            die "no dataset for $(task_label "$p" "$s" "$n") (data/$(dataset_name "$p" "$s" "$n")) -- run: bash prepare.sh, or leave such tasks out: bash submit.sh --skip-missing" ;;
        stale)
            echo "data/$(dataset_name "$p" "$s" "$n") does not match config.sh:" >&2
            settings_diff "$p" "$s" "$n" >&2
            die "run: bash prepare.sh   (it tells you whether to use a new TAG or --overwrite)" ;;
    esac
    keep_idx+=("$i")
done
if ((${#skipped[@]})); then
    ((${#keep_idx[@]})) || die "no task has a dataset"
    fp=() fs=() fc=()
    for i in "${keep_idx[@]}"; do fp+=("${TASK_PROTEIN[$i]}"); fs+=("${TASK_SEED[$i]}"); fc+=("${TASK_CAP[$i]}"); done
    TASK_PROTEIN=("${fp[@]}") TASK_SEED=("${fs[@]}") TASK_CAP=("${fc[@]}")
    echo "--skip-missing: ${#skipped[@]} task(s) without a dataset left out: $(printf '%s\n' "${skipped[@]}" | sed -n '1,8p' | paste -sd',' | sed 's/,/, /g')$( ((${#skipped[@]} > 8)) && echo ", ...")"
fi
[[ -f "$KUMO_VENV/bin/activate" ]] || die "no venv at $KUMO_VENV -- run: bash setup_env.sh"
if [[ ! -d "$HF_HOME/hub/models--nvidia--Kumo-Tabular" ]]; then
    echo "WARNING: model weights not found in $HF_HOME (run setup_env.sh on a login node); compute nodes may have no internet" >&2
fi

slurm_args
if [[ -n "$RERUN_OF" ]]; then SLURM_ARGS=("${SAVED_SLURM_ARGS[@]}"); SLURM_MAX_PARALLEL=$SAVED_MAX_PARALLEL; fi
mkdir -p "$PIPELINE_DIR/logs"
cd "$PIPELINE_DIR"
# the jobs read a frozen copy of config.sh, so editing config.sh while they wait in the queue does not affect them
snapshot="$PIPELINE_DIR/logs/config_$(date +%Y%m%d-%H%M%S)_$$.sh"
cp "$CONFIG_FILE" "$snapshot"
if [[ -n "$FINAL_OF" ]]; then
    printf '\n# ---- added by submit.sh --final %s: cap %s, predicted with context train+val\n' "$FINAL_OF" "$FINAL_RULE" >>"$snapshot"
    printf 'CONTEXT=train+val\nFINAL_OF_JOB=%s\nFINAL_TASKS_FILE=%s\nFINAL_RULE="%s"\n' "$FINAL_OF" "$chosen.tasks" "$FINAL_RULE" >>"$snapshot"
fi
if [[ -n "$RERUN_OF" ]]; then
    printf '\n# ---- added by submit.sh --rerun %s (this file is a copy of that job'"'"'s config)\nRERUN_OF_JOB=%s\n' \
        "$RERUN_OF" "$RERUN_OF" >>"$snapshot"
fi
n=${#TASK_PROTEIN[@]}
max_array=""
if command -v scontrol >/dev/null 2>&1; then
    max_array=$(scontrol show config 2>/dev/null | sed -n 's/^MaxArraySize *= *\([0-9][0-9]*\).*/\1/p' | head -1 || true)
fi
chunk=$(( ${max_array:-1001} - 1 ))
((chunk >= 1)) || chunk=1000
submit_array() {   # $1 = array spec, $2 = config copy, $3 = job to wait for (optional) -> job id
    local jid
    jid=$(sbatch --parsable --job-name=kumo --array="$1${SLURM_MAX_PARALLEL:+%$SLURM_MAX_PARALLEL}" \
        --output="$PIPELINE_DIR/logs/kumo_%A_%a.out" --error="$PIPELINE_DIR/logs/kumo_%A_%a.err" \
        --export=ALL,KUMO_CONFIG="$2" ${3:+--dependency=afterany:$3} \
        "${SLURM_ARGS[@]}" "$PIPELINE_DIR/run_kumo.sbatch" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"})
    echo "${jid%%;*}"
}
RUN_ARGS=("$@")
if [[ -z "$RERUN_OF" ]] && { ((n > chunk)) || ((${#skipped[@]})); }; then
    # the jobs read their tasks from a file: one array job per <= chunk tasks (MaxArraySize ${max_array:-?})
    group_jobs=()
    for ((c0 = 0; c0 < n; c0 += chunk)); do
        c1=$((c0 + chunk < n ? c0 + chunk : n))
        part="${snapshot%.sh}_tasks$c0"
        printf 'protein\tseed\tcap\n' >"$part.tsv"
        for ((i = c0; i < c1; i++)); do
            printf '%s\t%s\t%s\n' "${TASK_PROTEIN[$i]}" "${TASK_SEED[$i]:--}" "${TASK_CAP[$i]}"; done >>"$part.tsv"
        cp "$snapshot" "$part.sh"
        printf '\n# ---- added by submit.sh: tasks %d-%d of %d\nFINAL_TASKS_FILE=%s\n' "$c0" "$((c1 - 1))" "$n" "$part.tsv" >>"$part.sh"
        after=""
        if ((${#group_jobs[@]})); then
            printf 'JOB_GROUP=%s\n' "${group_jobs[0]}" >>"$part.sh"
            # with SLURM_MAX_PARALLEL the parts run one after the other, so the limit holds for the whole run
            if [[ -n "${SLURM_MAX_PARALLEL:-}" ]]; then after=${group_jobs[-1]}; fi
        fi
        group_jobs+=("$(submit_array "0-$((c1 - c0 - 1))" "$part.sh" "$after")")
        if ((n > chunk)); then printf '%s\n' "${group_jobs[@]}" >"$PIPELINE_DIR/logs/jobgroup_${group_jobs[0]}.txt"; fi
        echo "submitted array job ${group_jobs[-1]}: tasks $c0-$((c1 - 1)) of $n (as its tasks 0-$((c1 - c0 - 1)))$([[ -n "$after" ]] && echo ", starts when $after is done"), config logs/$(basename "$part.sh")"
    done
    rm -f "$snapshot"
    jobid=${group_jobs[0]}
    echo "$n task(s) in ${#group_jobs[@]} array job(s): ${group_jobs[*]}$( ((${#group_jobs[@]} > 1)) && echo ". They count as job $jobid")"
    echo "  watch: squeue -u \$USER -n kumo    |   when done: bash summarize.sh --job $jobid"
    echo "  tasks that failed: bash submit.sh --rerun $jobid"
    exit 0
fi
array="0-$((n - 1))"
if [[ -n "$RERUN_OF" ]]; then array=$(IFS=,; echo "${RERUN_IDX[*]}"); fi
if [[ -z "$RERUN_OF" ]] && ((n > chunk)); then die "internal: $n tasks > $chunk"; fi
jobid=$(submit_array "$array" "$snapshot")
echo "config used by these jobs: logs/$(basename "$snapshot")"
if [[ -n "$RERUN_OF" ]]; then
    echo "submitted array job $jobid: ${#RERUN_IDX[@]} task(s) of job $RERUN_OF without results, same task numbers; they count as job ${JOB_GROUP:-$RERUN_OF}:"
    for i in "${RERUN_IDX[@]}"; do
        echo "  task $i: $(task_label "${TASK_PROTEIN[$i]}" "${TASK_SEED[$i]}" "${TASK_CAP[$i]}")  -> logs/kumo_${jobid}_${i}.out"
    done
    echo "when done: bash summarize.sh --job ${JOB_GROUP:-$RERUN_OF}"
    exit 0
elif [[ -n "$FINAL_OF" ]]; then
    if [[ -n "$FINAL_CAP" ]]; then
        echo "submitted array job $jobid ($n task(s) = protein x seed, all at $FINAL_CAP SNPs; context train+val; compared with job $FINAL_OF):"
    else
        echo "submitted array job $jobid ($n task(s) = protein x seed, each at the cap chosen on validation in job $FINAL_OF; context train+val):"
    fi
else
    echo "submitted array job $jobid ($n task(s) = ${#PROTEINS[@]} protein(s) x ${#CAPS[@]} cap(s) x ${#SEEDS[@]} seed(s)):"
fi
for i in "${!TASK_PROTEIN[@]}"; do
    if ((n > 12 && i == 6)); then echo "  ... (tasks 6-$((n - 4)))"; fi
    if ((n > 12 && i >= 6 && i < n - 3)); then continue; fi
    p=${TASK_PROTEIN[$i]} s=${TASK_SEED[$i]} c=${TASK_CAP[$i]}
    echo "  task $i: $(task_label "$p" "$s" "$c")  -> logs/kumo_${jobid}_${i}.out, results/$(dataset_name "$p" "$s" "$c")/"
done
echo "watch: squeue -j $jobid    |   tail -f logs/kumo_${jobid}_0.out    |   when done: bash summarize.sh"
