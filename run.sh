#!/bin/bash
# =============================================================================
# One entry point for the whole analysis, or for any part of it:
#
#   bash run.sh <config.sh> [--stages gvamp,xgboost,kumo] [--kumo-config <file>] [--local] [--force]
#   bash run.sh <config.sh> --check        # what of the run is there, what is missing; starts nothing
#   bash run.sh <config.sh> --results      # table of the results so far
#
#   gvamp     the two-stage pipeline (pipeline/wrapper.sh): Stage 1, selection, mapping, Stage 2
#   xgboost   XGBoost on the selected variants, one job per trait            (needs the covariate table)
#   kumo      the Kumo tabular foundation model on the highest-ranked variants (needs --kumo-config)
#
# Default: --stages gvamp,xgboost. Examples:
#
#   bash run.sh pipeline/config.sh --stages gvamp                 # only gVAMP
#   bash run.sh pipeline/config.sh --stages xgboost               # gVAMP is there already: only XGBoost
#   bash run.sh pipeline/config.sh --stages gvamp,xgboost,kumo --kumo-config my_kumo_config.sh    # all in one go
#
# How the stages fit together:
#   - xgboost and kumo read the output of gvamp. Each checks first that its inputs are there (tools/check_gvamp.sh)
#     and lists what is missing, whether it runs on its own or together with gvamp.
#   - Started together with gvamp, the later stages are submitted with a dependency on the gVAMP jobs of their
#     trait and start when those have ended.
#   - gvamp leaves out the traits whose Stage 2 fits are all finished, and xgboost the traits whose results are
#     there; --force fits them again.
#
# With SLURM the stages are submitted as jobs and this command returns. With --local, or on a machine without
# SLURM, the jobs run here, one after the other (tools/local_slurm), and the command returns when all are done.
# Submitted jobs get the tools of the shell this command is called from, or load them through config/site_env.sh
# if that file has been filled in (config/README.md).
#
# Settings read from the config, with defaults: xgb_cpus (8), xgb_mem (64G), xgb_time (24:00:00).
# The covariate table (header line, first columns FID IID) is COV_TABLE_FILE of the paths file, or --cov-table.
# =============================================================================
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
usage() { sed -n '3,33p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
[[ $# -ge 1 && "$1" != -h && "$1" != --help ]] || { usage; exit 1; }
config=$(readlink -f "$1"); shift
stages="gvamp,xgboost"; kumo_config=""; cov_table=""; force=0; force_local=0; mode=run
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stages)       stages=${2:?--stages needs a value}; shift 2 ;;
        --stages=*)     stages=${1#*=}; shift ;;
        --kumo-config)  kumo_config=$(readlink -f "${2:?--kumo-config needs a file}"); shift 2 ;;
        --cov-table)    cov_table=$(readlink -f "${2:?--cov-table needs a file}"); shift 2 ;;
        --force)        force=1; shift ;;
        --local)        force_local=1; shift ;;
        --check)        mode=check; shift ;;
        --results)      mode=results; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              echo "ERROR: unknown option $1" >&2; exit 1 ;;
    esac
done
[[ -f "$config" ]] || { echo "ERROR: config not found: $config" >&2; exit 1; }
do_gvamp=0; do_xgb=0; do_kumo=0
for s in ${stages//,/ }; do
    case "$s" in gvamp) do_gvamp=1 ;; xgboost) do_xgb=1 ;; kumo) do_kumo=1 ;;
        *) echo "ERROR: unknown stage '$s' (gvamp, xgboost, kumo)" >&2; exit 1 ;; esac
done

# ---- scheduler: SLURM, or the stand-ins that run jobs here
user_state=${GVAMP_LOCAL_STATE:-}
if [[ $force_local == 1 ]] || ! command -v sbatch > /dev/null 2>&1; then
    # shellcheck source=/dev/null
    source "$REPO/tools/local_slurm/activate.sh"
fi
local_run=0
[[ "$(command -v sbatch)" == "$REPO/tools/local_slurm/sbatch" ]] && local_run=1

set +u
# shellcheck source=/dev/null
source "$config" || exit 1
problems=()
[[ -n "${storage_path:-}" && "${storage_path:-}" != /path/to/* ]] || problems+=("the working folder STORAGE_DIR is not set")
[[ -n "${bed_source_prefix_init:-}" && -n "${bed_source_prefix_large:-}" ]] || problems+=("the genotype panels are not set")
[[ -n "${run_name:-}" ]] || problems+=("the config sets no run_name")
if ! declare -p proteins > /dev/null 2>&1 || [[ ${#proteins[@]} -eq 0 ]]; then
    problems+=("the config lists no traits (proteins; the list of all traits is PROTEINS_FILE=${PROTEINS_FILE:-not set})")
fi
if [[ ${#problems[@]} -gt 0 ]]; then
    echo "ERROR: $config cannot be used yet:" >&2
    printf '  %s\n' "${problems[@]}" >&2
    echo "Paths are read from ${GVAMP_PATHS:-config/paths.env}; README.md, 'Instructions for use', lists what to fill in." >&2
    exit 1
fi
set -u
cov_table=${cov_table:-${COV_TABLE_FILE:-}}
log_dir=${storage_path}/run_logs/${run_name}
xgb_out=${storage_path}/xgboost/${run_name}
kumo_results=""; kumo_venv=""; kumo_partition=""; kumo_args=""
if [[ -n "$kumo_config" && -f "$kumo_config" ]]; then
    IFS='|' read -r kumo_results kumo_venv kumo_partition kumo_args < <(PIPELINE_DIR="$REPO/downstream/kumo" bash -c \
        'source "$1" > /dev/null 2>&1; echo "${RESULTS_DIR:-}|${KUMO_VENV:-}|${SLURM_PARTITION:-}${KUMO_SLURM_PARTITION:-}|${KUMO_RUN_ARGS:-}"' _ "$kumo_config")
fi
# shellcheck source=/dev/null
source "$REPO/config/job_env.sh"

# ---------------------------------------------------------------------------------------------- --results, --check
if [[ $mode == results ]]; then
    exec "$(command -v python || command -v python3)" "$REPO/tools/results_table.py" --storage "$storage_path" --run-name "$run_name" --xgboost "$xgb_out" \
        --traits "$(IFS=,; echo "${proteins[*]}")" ${kumo_results:+--kumo "$kumo_results"} --out "$log_dir/results.tsv"
fi
if [[ $mode == check ]]; then
    echo "run ${run_name} in ${storage_path}"
    echo "traits: ${proteins[*]}"
    echo "== gVAMP (selected variants, split phenotypes, finished Stage 2 fits)"
    if bash "$REPO/tools/check_gvamp.sh" "$config" stage2; then echo "  complete"; gv=0; else gv=1; fi
    echo "== XGBoost results in ${xgb_out}"
    n_have=0; n_all=0
    for trait in "${proteins[@]}"; do for thr in "${thresholds[@]}"; do
        n_all=$((n_all + 1))
        if [[ -s "$xgb_out/${trait}_thr${thr//./p}_test_metrics.csv" ]]; then n_have=$((n_have + 1))
        else echo "  MISSING  $trait, threshold $thr"; fi
    done; done
    echo "  $n_have of $n_all there"
    if [[ $local_run == 0 ]] && command -v squeue > /dev/null 2>&1; then
        pat="^(xgb_)?($(IFS='|'; echo "${proteins[*]}"))(_|\$)|^kumo_launch\$"
        queued=$(squeue -u "$(id -un)" -h -o "%i %j %r" 2> /dev/null | awk -v p="$pat" '$2 ~ p' || true)
        stuck=$(echo "$queued" | awk '$3 ~ /DependencyNeverSatisfied/ {print $1}' | tr '\n' ' ')
        echo "== queue"
        echo "  $(echo "$queued" | grep -c . || true) job(s) of these traits are waiting or running"
        if [[ -n "${stuck// /}" ]]; then
            echo "  $(echo "$stuck" | wc -w) of them will never start: a job they wait for has failed (DependencyNeverSatisfied)."
            echo "  Cancel them, then run the stage again:   scancel $stuck"
        fi
    fi
    echo "(Kumo keeps its own record: KUMO_CONFIG=<kumo config> bash downstream/kumo/prepare.sh --check)"
    exit $gv
fi

mkdir -p "$log_dir"
stamp=$(date +%Y%m%d_%H%M%S)
if [[ $local_run == 1 ]]; then
    echo "The jobs run on this machine, one after the other."
    [[ -n "$user_state" ]] || export GVAMP_LOCAL_STATE="$log_dir/local_jobs"
    mkdir -p "$GVAMP_LOCAL_STATE"
    if gvamp_site_env_filled; then GVAMP_JOB_ENV_MODE=site; else GVAMP_JOB_ENV_MODE=shell; fi
else
    gvamp_clean_slurm_env          # only inside a job: that job's own settings are not handed on (config/job_env.sh)
    gvamp_job_env "$log_dir"
    case "$GVAMP_JOB_ENV_MODE" in
        shell) echo "The jobs get the tools of this shell (config/site_env.sh is not filled in)." ;;
        *)     echo "The jobs load their tools through $GVAMP_SITE_ENV" ;;
    esac
fi

tool_check() {   # <commands> <python modules> [program ...]: stop if the jobs would not find their tools
    [[ "${GVAMP_SKIP_TOOL_CHECK:-0}" == 1 ]] && return 0
    local missing
    missing=$(gvamp_missing_tools "$@")
    [[ -z "$missing" ]] && return 0
    if [[ "$GVAMP_JOB_ENV_MODE" == shell ]]; then
        echo "ERROR: the jobs would not find:" >&2
        echo "$missing" | sed 's/^/  /' >&2
        echo "Make the tools available in this shell (README.md, the tools steps of your recipe; docs/troubleshooting.md), or write the commands" >&2
        echo "that load them into config/site_env.sh." >&2
        exit 1
    fi
    echo "WARNING: with $GVAMP_SITE_ENV a job may not find:"
    echo "$missing" | sed 's/^/  /'
    echo "  (checked on this node; ignore this if the tools exist only on the compute nodes)"
}

if [[ $do_xgb == 1 ]]; then
    [[ -n "$cov_table" && -f "$cov_table" ]] || { echo "ERROR: xgboost needs the covariate table: set COV_TABLE_FILE in the paths file or give --cov-table" >&2; exit 1; }
fi
if [[ $do_kumo == 1 ]]; then
    [[ -n "$kumo_config" && -f "$kumo_config" ]] || { echo "ERROR: kumo needs --kumo-config <file> (template: downstream/kumo/config.sh)" >&2; exit 1; }
fi

declare -A trait_jobs          # trait -> job numbers of its gVAMP jobs (colon-separated)
shared_jobs=""; all_jobs=""; later_jobs=""; left_out=0; n_submitted=0; xgb_checked=0

# ---------------------------------------------------------------------------------------------- gvamp
if [[ $do_gvamp == 1 ]]; then
    echo; echo "=== gvamp"
    todo=()
    for trait in "${proteins[@]}"; do
        if [[ $force == 0 ]] && bash "$REPO/tools/check_gvamp.sh" "$config" stage2 "$trait" > /dev/null; then
            echo "  $trait: all Stage 2 fits are finished, left out (--force fits it again)"
        else
            todo+=("$trait")
        fi
    done
    if [[ ${#todo[@]} -gt 0 ]]; then
        # the files the pipeline reads: a missing one must stop the run here, not somewhere inside a job
        miss=()
        for p in "$bed_source_prefix_init" "$bed_source_prefix_large"; do
            for e in bed bim fam; do [[ -s "$p.$e" ]] || miss+=("genotype file $p.$e"); done
        done
        [[ -s "${gtf_file:-}" ]] || miss+=("gene annotation ${gtf_file:-(GTF_FILE not set)}")
        for trait in "${todo[@]}"; do
            [[ -s "$phen_source_dir/$trait.phen" ]] || miss+=("phenotype file $phen_source_dir/$trait.phen")
        done
        if [[ "${use_covariates:-0}" == 1 ]]; then
            if [[ ! -s "${cov_base_file:-}" ]]; then
                miss+=("covariate file ${cov_base_file:-(COV_BASE_RAW_FILE not set)}")
            else
                n_col=$(awk 'NR == 1 {print NF - 2}' "$cov_base_file")
                [[ "$n_col" == "$C" ]] || miss+=("covariate file $cov_base_file has $n_col covariate columns after FID and IID, but the config says C=$C")
            fi
        fi
        for b in "$binfile_init" "$binfile_large" "${BLOCK_SVD_BIN:-}"; do
            [[ -x "$b" ]] || miss+=("program $b (run: make)")
        done
        if [[ ${#miss[@]} -gt 0 ]]; then
            echo "ERROR: inputs of the gVAMP stage are missing or do not fit the config:" >&2
            printf '  %s\n' "${miss[@]}" | sort -u >&2
            exit 1
        fi
        tool_check "python plink plink2$([[ $local_run == 1 ]] && echo ' mpirun')" "numpy pandas matplotlib" \
            "$binfile_init" "${BLOCK_SVD_BIN:-}"
        run_config=$config
        if [[ ${#todo[@]} -lt ${#proteins[@]} ]]; then          # the same config, restricted to the traits still to do
            run_config=$log_dir/config_${stamp}.sh
            printf 'source %q\nproteins=(%s)\n' "$config" "${todo[*]}" > "$run_config"
        fi
        wlog=$log_dir/wrapper_${stamp}.log
        echo "  traits: ${todo[*]}"
        echo "  what the wrapper prints: $wlog"
        if [[ $local_run == 1 ]]; then          # one line when a job starts and one when it ends
            bash "$REPO/pipeline/wrapper.sh" "$run_config" 2>&1 | tee "$wlog" | grep --line-buffered "^\[local\]" | sed -u 's/^/  /'
            rc=${PIPESTATUS[0]}
        else
            bash "$REPO/pipeline/wrapper.sh" "$run_config" > "$wlog" 2>&1
            rc=$?
        fi
        if [[ $rc -ne 0 ]] || grep -q "^ERROR" "$wlog"; then
            echo "ERROR: the wrapper stopped (exit code $rc); see $wlog" >&2
            grep "ERROR" "$wlog" | head -5 >&2
            exit 1
        fi
        # job numbers: before the first "Processing protein" they belong to the shared preparation
        while read -r trait id; do
            all_jobs="${all_jobs:+$all_jobs:}$id"
            if [[ "$trait" == "-" ]]; then shared_jobs="${shared_jobs:+$shared_jobs:}$id"
            else trait_jobs[$trait]="${trait_jobs[$trait]:+${trait_jobs[$trait]}:}$id"; fi
        done < <(awk '/^Processing protein:/ {t=$3} /Job ID: [0-9]+/ {match($0, /Job ID: [0-9]+/); print (t=="" ? "-" : t), substr($0, RSTART+8, RLENGTH-8)}' "$wlog")
        n_jobs=$(echo "$all_jobs" | tr ':' '\n' | grep -c .)
        n_submitted=$((n_submitted + n_jobs))
        echo "  $n_jobs gVAMP job(s) $([[ $local_run == 1 ]] && echo run || echo submitted)"
        if [[ $local_run == 1 ]]; then
            for id in ${all_jobs//:/ }; do
                if [[ "$(cat "${GVAMP_LOCAL_STATE:-/nonexistent}/$id.rc" 2> /dev/null)" != 0 ]]; then
                    echo "  WARNING: a gVAMP job failed (lines 'FAILED' above); the later stages will say what is missing."
                    break
                fi
            done
        fi
    else
        echo "  nothing to do"
    fi
fi

dep_of() {       # dependency option for a later stage: after the gVAMP jobs of the trait (or of all traits)
    local ids=$1
    [[ -n "$ids" ]] && echo "--dependency=afterany:$ids"
}

# ---------------------------------------------------------------------------------------------- xgboost
if [[ $do_xgb == 1 ]]; then
    echo; echo "=== xgboost"
    mkdir -p "$xgb_out"
    for trait in "${proteins[@]}"; do
        ids="${shared_jobs}${shared_jobs:+${trait_jobs[$trait]:+:}}${trait_jobs[$trait]:-}"
        n_done=0
        for thr in "${thresholds[@]}"; do [[ -s "$xgb_out/${trait}_thr${thr//./p}_test_metrics.csv" ]] && n_done=$((n_done + 1)); done
        if [[ $force == 0 && -z "${trait_jobs[$trait]:-}" && $n_done -eq ${#thresholds[@]} ]]; then
            echo "  $trait: results are there, left out (--force fits it again)"
            continue
        fi
        if [[ -z "$ids" ]] && ! bash "$REPO/tools/check_gvamp.sh" "$config" mapped "$trait"; then
            echo "  $trait: not started, the inputs listed above are missing (run the gvamp stage first)"
            left_out=$((left_out + 1))
            continue
        fi
        if [[ $xgb_checked == 0 ]]; then tool_check "python" "numpy pandas sklearn xgboost bed_reader"; xgb_checked=1; fi
        # shellcheck disable=SC2046
        id=$(sbatch --parsable --job-name="xgb_${trait}" --ntasks=1 --cpus-per-task="${xgb_cpus:-8}" \
                --mem="${xgb_mem:-64G}" --time="${xgb_time:-24:00:00}" $(dep_of "$ids") \
                --output="$log_dir/xgboost_${trait}_%j.log" \
                --export=NONE,GVAMP_SITE_ENV="$GVAMP_SITE_ENV",GVAMP_PATHS="$GVAMP_PATHS",xgb_repo="$REPO",xgb_config="$config",xgb_cov="$cov_table",xgb_out="$xgb_out",xgb_trait="$trait" \
                "$REPO/downstream/xgboost/xgboost_job.sh") || { echo "ERROR: could not submit XGBoost for $trait" >&2; exit 1; }
        later_jobs="${later_jobs:+$later_jobs:}$id"; n_submitted=$((n_submitted + 1))
        [[ $local_run == 1 ]] || echo "  $trait: job $id, log $log_dir/xgboost_${trait}_${id}.log"
    done
    echo "  results: $xgb_out"
fi

# ---------------------------------------------------------------------------------------------- kumo
if [[ $do_kumo == 1 ]]; then
    echo; echo "=== kumo"
    [[ -f "$kumo_venv/bin/activate" ]] || {
        echo "ERROR: the Kumo environment is not installed ($kumo_venv). Install it once with:" >&2
        echo "         bash downstream/kumo/setup_env.sh          (README.md, 'Optional: add Kumo')" >&2; exit 1; }
    if [[ $local_run == 0 && -z "$kumo_partition" ]]; then
        echo "ERROR: no GPU partition is set for the Kumo jobs. Write the name of your cluster's partition with GPUs into" >&2
        echo "       config/kumo_site.env (KUMO_SLURM_PARTITION; 'default' if the default partition has them)." >&2
        echo "       To run on this machine's CPU instead, add --local." >&2
        exit 1
    fi
    if [[ $local_run == 1 ]]; then
        bash "$REPO/tools/check_gvamp.sh" "$config" stage2 || echo "  NOTE: the fits listed above are not finished; Kumo reports those traits as missing"
        KUMO_CONFIG="$kumo_config" bash "$REPO/downstream/kumo/run_local.sh" ${KUMO_LOCAL_ARGS:-} 2>&1 | tee "$log_dir/kumo_${stamp}.log" | grep -E "^== Kumo|^ERROR|ERROR:" | sed 's/^/  /' || true
        echo "  log: $log_dir/kumo_${stamp}.log"
    else
        # shellcheck disable=SC2046
        id=$(sbatch --parsable --job-name="kumo_launch" --ntasks=1 --cpus-per-task=1 --mem=4G --time=01:00:00 $(dep_of "$all_jobs") \
                --output="$log_dir/kumo_launch_%j.log" \
                --export=NONE,GVAMP_SITE_ENV="$GVAMP_SITE_ENV",GVAMP_PATHS="$GVAMP_PATHS",kumo_repo="$REPO",kumo_config="$kumo_config",gvamp_config="$config",kumo_name="run_${stamp}""${kumo_args:+,kumo_args=$kumo_args}"${KUMO_VENV:+,KUMO_VENV=$KUMO_VENV}${HF_HOME:+,HF_HOME=$HF_HOME} \
                "$REPO/downstream/kumo/kumo_job.sh") || { echo "ERROR: could not submit the Kumo launcher" >&2; exit 1; }
        n_submitted=$((n_submitted + 1))
        echo "  launcher job $id (it submits the Kumo jobs once the gVAMP jobs have ended), log $log_dir/kumo_launch_${id}.log"
        echo "  progress of the Kumo chain: cat $REPO/downstream/kumo/logs/run_all_run_${stamp}/status.txt"
    fi
fi
echo
if [[ $local_run == 1 ]]; then
    failed=0
    for id in ${all_jobs//:/ } ${later_jobs//:/ }; do
        [[ "$(cat "$GVAMP_LOCAL_STATE/$id.rc" 2> /dev/null)" == 0 ]] || failed=$((failed + 1))
    done
    if [[ $failed -gt 0 ]]; then
        echo "ERROR: $failed job(s) failed (lines 'FAILED' above; the log named there says why)." >&2
        exit 1
    fi
    [[ $left_out -eq 0 ]] || { echo "ERROR: $left_out trait(s) were not started because inputs are missing (see above)." >&2; exit 1; }
    echo "Done. Results:  bash run.sh $config --results"
else
    [[ $left_out -eq 0 ]] || echo "NOTE: $left_out trait(s) were not submitted because inputs are missing (see above)."
    if [[ $n_submitted -eq 0 ]]; then
        echo "Nothing to submit: everything these stages produce is there already (--force runs them again)."
        echo "Results:  bash run.sh $config --results"
    else
        echo "$n_submitted job(s) submitted. Follow them with:  squeue -u \$USER"
        echo "Afterwards:  bash run.sh $config --check     and     bash run.sh $config --results"
    fi
fi
