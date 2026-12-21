#!/bin/bash
# The whole run in one command, chained through SLURM so you can log out right after it:
#   1. prepare: one CPU array per config (--part, --skip-missing)
#   2. after all prepare jobs: submit Kumo for each config (--skip-missing)
#   3. after all Kumo jobs: rerun the tasks that failed, once
#   4. after the reruns: summarize each config's job and merge the tables into one
#
#   bash tools/run_all.sh [--name NAME] [--parts N] config1.sh [config2.sh ...]
#
# Every stage appends a line to logs/run_all_<NAME>/status.txt (cat it to see where the run is); the merged table is
# <RESULTS_DIR>/summary_<NAME>.tsv. Each stage is a small CPU job that submits the next one (sbatch from a compute
# node). RUN_ALL_KUMO_ARGS: extra run_kumo.py options for every Kumo task (e.g. for tests).
set -euo pipefail
PIPELINE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PIPELINE_DIR"
die() { echo "ERROR: $*" >&2; exit 1; }

STAGE=start PARTS=60 NAME=""
while (($#)); do
    case "$1" in
        --stage) STAGE=$2; shift 2 ;;
        --parts) PARTS=$2; shift 2 ;;
        --name) NAME=$2; shift 2 ;;
        --*) die "unknown option $1" ;;
        *) break ;;
    esac
done
(($#)) || die "usage: bash tools/run_all.sh [--name NAME] [--parts N] config.sh [config.sh ...]"
CONFIGS=()
for c in "$@"; do
    [[ -f "$c" ]] || die "no config file $c"
    CONFIGS+=("$(cd "$(dirname "$c")" && pwd)/$(basename "$c")")
done
[[ "$PARTS" =~ ^[1-9][0-9]*$ ]] || die "--parts must be a positive number"
[[ -n "$NAME" ]] || NAME=$(date +%Y%m%d-%H%M%S)
[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || die "--name: letters, digits, . _ - only"
RUN="$PIPELINE_DIR/logs/run_all_$NAME"
if [[ "$STAGE" == start ]] && grep -q "job [0-9]" "$RUN/status.txt" 2>/dev/null; then
    die "logs/run_all_$NAME holds a run already: use another --name (or delete that folder)"
fi
mkdir -p "$RUN"

status() { echo "$(date '+%F %T')  $*" | tee -a "$RUN/status.txt"; }
said=0
stop() { said=1; status "STOPPED: $*"; exit 1; }
# any other failure of a stage also ends up in status.txt (the chain stops there)
trap 'rc=$?; if ((rc && !said)); then status "STOPPED: stage $STAGE failed (exit $rc)$([[ $STAGE == start ]] || echo ", see $RUN/stage_${STAGE}_*.log")"; fi' EXIT
if [[ "$STAGE" != start ]]; then   # each stage runs once, even if SLURM started its job twice
    mkdir "$RUN/.stage_$STAGE" 2>/dev/null || { echo "stage $STAGE ran already"; trap - EXIT; exit 0; }
fi
jid() {   # sbatch --parsable -> job id; inside the chain retried for a while (a busy controller times out)
    local o i n=1
    [[ "$STAGE" == start ]] || n=6
    for ((i = 1; i <= n; i++)); do
        if o=$(sbatch --parsable "$@" 2>"$RUN/.sbatch_err"); then o=${o##*$'\n'}; echo "${o%%;*}"; return 0; fi
        echo "sbatch failed (try $i of $n): $(cat "$RUN/.sbatch_err")" >&2
        ((i == n)) || sleep $((i * 30))
    done
    cat "$RUN/.sbatch_err" >&2
    return 1
}
cfg_value() {   # $1 = config, $2 = variable after load_config (e.g. RESULTS_DIR) / "ntasks"
    KUMO_CONFIG=$1 bash -c 'source "$0/_common.sh"; load_config >/dev/null 2>&1
        if [[ "$1" == ntasks ]]; then build_tasks; echo ${#TASK_PROTEIN[@]}; else echo "${!1}"; fi' "$PIPELINE_DIR" "$2"
}
next_stage() {  # $1 = stage, $2 = job ids to wait for (comma-separated, may be empty) -> job id
    local dep=()
    if [[ -n "${2:-}" ]]; then dep=(--dependency="afterany:${2//,/:}"); fi
    jid --job-name="run_all_$1" --time=02:00:00 --mem=8G --cpus-per-task=1 --no-requeue --output="$RUN/stage_$1_%j.log" \
        "${dep[@]}" --wrap="bash $(printf '%q' "$PIPELINE_DIR/tools/run_all.sh") --stage $1 --name $NAME --parts $PARTS $(printf '%q ' "${CONFIGS[@]}")"
}
ids_in() { { grep -o "submitted array job [0-9]*" || true; } | awk '{print $4}' | paste -sd, -; }

case "$STAGE" in
start)
    command -v sbatch >/dev/null || die "sbatch not found"
    : >"$RUN/status.txt"
    status "run_all $NAME: $(printf '%s ' "${CONFIGS[@]##*/}")"
    deps=()
    for c in "${CONFIGS[@]}"; do
        b=$(basename "$c" .sh)
        n=$(cfg_value "$c" ntasks)
        ((n >= 1)) || die "$b: no tasks (protein list missing?)"
        p=$((n < PARTS ? n : PARTS))
        export KUMO_CONFIG=$c
        id=$(jid --job-name="prep_$NAME" --array="0-$((p - 1))" --cpus-per-task=2 --mem=32G --time=06:00:00 \
            --output="$RUN/prepare_${b}_%A_%a.log" \
            --wrap="bash $(printf '%q' "$PIPELINE_DIR/prepare.sh") --part \$SLURM_ARRAY_TASK_ID/$p --skip-missing")
        deps+=("$id")
        status "prepare $b: $n dataset(s) in $p part(s), job $id"
    done
    id=$(next_stage submit "$(IFS=,; echo "${deps[*]}")")
    status "next: submit Kumo when the prepare jobs are done (job $id). Progress: cat $RUN/status.txt"
    ;;
submit)
    ids=()
    : >"$RUN/jobs.tsv"
    for c in "${CONFIGS[@]}"; do
        b=$(basename "$c" .sh)
        export KUMO_CONFIG=$c
        bash prepare.sh --check --skip-missing >"$RUN/check_$b.txt" 2>&1 || true
        failed=$(cat "$RUN"/prepare_"$b"_*.log 2>/dev/null | grep -c "^FAILED" || true)
        status "prepare $b done: $(grep -c " current$" "$RUN/check_$b.txt" || true) dataset(s) ready, $failed failed" \
               "$( ((failed)) && echo "(grep ^ERROR $RUN/prepare_${b}_*.log)")"
        # shellcheck disable=SC2086
        if out=$(bash submit.sh --skip-missing ${RUN_ALL_KUMO_ARGS:-} 2>&1); then
            echo "$out" >"$RUN/submit_$b.txt"
            all=$(echo "$out" | ids_in)
            if [[ -z "$all" ]]; then status "Kumo $b: no job id in the submit output (see $RUN/submit_$b.txt)"; continue; fi
            printf '%s\t%s\t%s\n' "$c" "${all%%,*}" "$all" >>"$RUN/jobs.tsv"
            IFS=, read -r -a a <<<"$all"
            ids+=("${a[@]}")
            status "Kumo $b: job ${all%%,*}$([[ "$all" == *,* ]] && echo " (array jobs $all)")"
        else
            echo "$out" >"$RUN/submit_$b.txt"
            status "Kumo $b: NOT submitted: $(echo "$out" | grep -m1 "ERROR" || echo "see $RUN/submit_$b.txt")"
        fi
    done
    ((${#ids[@]})) || stop "no Kumo job was submitted"
    id=$(next_stage rerun "$(IFS=,; echo "${ids[*]}")")
    status "next: rerun failed tasks once, when the Kumo jobs are done (job $id)"
    ;;
rerun)
    ids=()
    while IFS=$'\t' read -r c first all; do
        b=$(basename "$c" .sh)
        export KUMO_CONFIG=$c
        # shellcheck disable=SC2086
        out=$(bash submit.sh --rerun "$first" ${RUN_ALL_KUMO_ARGS:-} 2>&1) || true
        echo "$out" >"$RUN/rerun_$b.txt"
        r=$(echo "$out" | ids_in)
        if [[ -n "$r" ]]; then
            IFS=, read -r -a a <<<"$r"
            ids+=("${a[@]}")
            status "rerun $b: failed tasks resubmitted as job(s) $r"
        else
            status "rerun $b: $(echo "$out" | grep -i -m1 "nothing\|ERROR" || echo "see $RUN/rerun_$b.txt")"
        fi
    done <"$RUN/jobs.tsv"
    id=$(next_stage summary "$(IFS=,; echo "${ids[*]:-}")")
    status "next: summaries$( ((${#ids[@]})) && echo " when the reruns are done") (job $id)"
    ;;
summary)
    tabs=()
    rd=""
    while IFS=$'\t' read -r c first all; do
        b=$(basename "$c" .sh)
        export KUMO_CONFIG=$c
        bash summarize.sh --job "$first" --no-plot >"$RUN/summary_$b.txt" 2>&1 || true
        rd=$(cfg_value "$c" RESULTS_DIR)
        f="$rd/summary_job$first.tsv"
        status "summary $b: $(grep -m1 "^job $first:" "$RUN/summary_$b.txt" | cut -c1-80 || echo "no summary")," \
               "$(grep -c "NOT FINISHED" "$RUN/summary_$b.txt" || true) task(s) not finished"
        if [[ -f "$f" ]]; then tabs+=("$f"); fi
    done <"$RUN/jobs.tsv"
    ((${#tabs[@]})) || stop "no summary table"
    merged="$rd/summary_$NAME.tsv"
    awk 'FNR == 1 { if (NR == 1) { h = $0; print } else if ($0 != h) { print "columns differ: " FILENAME > "/dev/stderr"; exit 1 } next }
         { print }' "${tabs[@]}" >"$merged"
    dup=$(awk -F'\t' 'NR == 1 {for (i = 1; i <= NF; i++) if ($i == "protein") c = i; next} {print $c}' "$merged" | sort | uniq -d | wc -l)
    status "DONE: $(($(wc -l <"$merged") - 1)) row(s), $dup duplicate protein(s) -> $merged"
    ;;
*) die "unknown stage $STAGE" ;;
esac
