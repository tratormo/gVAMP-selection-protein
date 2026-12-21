#!/bin/bash
# =============================================================================
# config/job_env.sh - how the jobs get their tools. Sourced by run.sh and by the other scripts that submit jobs.
#
# A job submitted to SLURM by this repository starts with an empty environment (--export=NONE) and sources one
# file first, $GVAMP_SITE_ENV. That file is
#   - config/site_env.sh, if you have written commands into it (module load ..., conda activate ...), or
#   - otherwise a file written at submission that gives the job the search paths of the shell you submit from
#     (PATH, LD_LIBRARY_PATH, the active conda or virtual environment). Tools that work in your shell then work in
#     the jobs, provided the compute nodes see the same software folders as the node you submit from.
# =============================================================================

_gvamp_config_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Does config/site_env.sh hold anything but comments?
gvamp_site_env_filled() {
    grep -qvE '^[[:space:]]*(#|$)' "$_gvamp_config_dir/site_env.sh" 2> /dev/null
}

# gvamp_job_env <folder>: sets GVAMP_SITE_ENV (exported) and GVAMP_JOB_ENV_MODE (site | shell | given).
# In mode "shell" the file <folder>/job_env.sh is written.
gvamp_job_env() {
    local folder=$1 v
    if [[ -n "${GVAMP_SITE_ENV:-}" && "$GVAMP_SITE_ENV" != "$_gvamp_config_dir/site_env.sh" ]]; then
        GVAMP_JOB_ENV_MODE=given                       # the caller named a file of their own
    elif gvamp_site_env_filled; then
        GVAMP_SITE_ENV="$_gvamp_config_dir/site_env.sh"
        GVAMP_JOB_ENV_MODE=site
    else
        mkdir -p "$folder"
        {
            echo "# Written by config/job_env.sh at submission: the tool environment of the submitting shell."
            for v in PATH LD_LIBRARY_PATH PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX CONDA_DEFAULT_ENV OPAL_PREFIX; do
                if [[ -n "${!v+x}" ]]; then printf 'export %s=%q\n' "$v" "${!v}"; fi
            done
        } > "$folder/job_env.sh.tmp"
        mv "$folder/job_env.sh.tmp" "$folder/job_env.sh" || { echo "ERROR: cannot write $folder/job_env.sh" >&2; return 1; }
        GVAMP_SITE_ENV="$folder/job_env.sh"
        GVAMP_JOB_ENV_MODE=shell
    fi
    export GVAMP_SITE_ENV
}

# sbatch hands the SLURM_* variables of the submitting shell on to the jobs, even with --export=NONE.
#   - In a login shell these are settings of the cluster, for example SLURM_MPI_TYPE (how srun starts MPI programs,
#     often set by the MPI module). The jobs need them: nothing is touched.
#   - Inside a job or an allocation (a shell opened with srun or salloc) most of them describe that job: its memory,
#     its cores, its nodes. Handed on, they would clash with the settings of the jobs submitted from there, so they
#     are removed. SLURM_CONF, SLURM_CLUSTERS, SLURM_CLUSTER_NAME and SLURM_MPI_TYPE stay; to keep others, name them
#     in GVAMP_KEEP_SLURM_VARS (separated by spaces).
gvamp_clean_slurm_env() {
    [[ -n "${SLURM_JOB_ID:-}${SLURM_JOBID:-}" ]] || return 0
    local v job="${SLURM_JOB_ID:-${SLURM_JOBID:-}}"
    for v in "${!SLURM_@}"; do
        case " SLURM_CONF SLURM_CLUSTERS SLURM_CLUSTER_NAME SLURM_MPI_TYPE ${GVAMP_KEEP_SLURM_VARS:-} " in
            *" $v "*) ;;
            *) unset "$v" ;;
        esac
    done
    echo "Note: submitting from inside SLURM job $job; the settings of that job are not handed on to the new jobs." >&2
}

# gvamp_missing_tools "<commands>" "<python modules>" [program ...]
# Prints what a job would not find, one item per line: commands, Python modules, shared libraries of the programs.
# In mode "shell" this is checked in the current shell; otherwise in a fresh login shell that sources the file.
gvamp_missing_tools() {
    local cmds=$1 mods=$2; shift 2
    local test='
        for c in $GV_CMDS; do command -v "$c" > /dev/null 2>&1 || echo "GVMISS command $c"; done
        if command -v python > /dev/null 2>&1; then
            for m in $GV_MODS; do python -c "import $m" > /dev/null 2>&1 || echo "GVMISS Python module $m"; done
        fi
        for p in "$@"; do
            [[ -x "$p" ]] || continue
            ldd "$p" 2> /dev/null | grep -q "not found" && echo "GVMISS shared libraries of $p ($(ldd "$p" | grep "not found" | awk "{print \$1}" | tr "\n" " "))"
        done
        true'
    if [[ "${GVAMP_JOB_ENV_MODE:-shell}" == shell ]]; then
        GV_CMDS="$cmds" GV_MODS="$mods" bash -c "$test" _ "$@" 2> /dev/null | sed -n 's/^GVMISS //p'
    else
        GV_CMDS="$cmds" GV_MODS="$mods" GV_ENV="$GVAMP_SITE_ENV" \
            bash -lc 'source "$GV_ENV" > /dev/null 2>&1; '"$test" _ "$@" 2> /dev/null < /dev/null | sed -n 's/^GVMISS //p'
    fi
}
