#!/bin/bash
# =============================================================================
# Genotype-class coding of a PLINK set: three columns per variant, one indicator each for two, one and zero copies
# of the first allele. Stage 2 is fitted on a dense panel in this coding.
#
#   bash preprocess/make_channels.sh <input prefix> <output prefix> [options]
#
#   --ntasks N         MPI processes (default 1; the manuscript's dense panel: 8 or more)
#   --mem-per-cpu M    memory per process of the SLURM job (default 8G)
#   --time T           time limit of the SLURM job (default 24:00:00)
#   --wait             SLURM: return only when the job has ended
#   --local            run here, not as a SLURM job (also what happens on a machine without SLURM)
#
# Prefixes are paths without .bed/.bim/.fam. The program reads the input in pieces, so its memory use does not
# grow with the number of variants. On a cluster the command submits one job and prints its number.
# =============================================================================
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
usage() { sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
[[ $# -ge 2 && "$1" != -h && "$1" != --help ]] || { usage; exit 1; }
in=$1; out=$2; shift 2
ntasks=1; mem=8G; tlimit=24:00:00; wait=0; local_run=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --ntasks)      ntasks=${2:?}; shift 2 ;;
        --mem-per-cpu) mem=${2:?}; shift 2 ;;
        --time)        tlimit=${2:?}; shift 2 ;;
        --wait)        wait=1; shift ;;
        --local)       local_run=1; shift ;;
        *)             echo "ERROR: unknown option $1" >&2; usage; exit 1 ;;
    esac
done
exe="$REPO/bin/bed_to_channels_streaming.exe"
[[ -x "$exe" ]] || { echo "ERROR: $exe not found (run: make)" >&2; exit 1; }
for e in bed bim fam; do [[ -s "$in.$e" ]] || { echo "ERROR: input file not found: $in.$e" >&2; exit 1; }; done
in=$(readlink -f "$in.bed"); in=${in%.bed}
mkdir -p "$(dirname "$out")"
out="$(cd "$(dirname "$out")" && pwd)/$(basename "$out")"
log="$out.make_channels.log"

if [[ $local_run == 1 ]] || ! command -v sbatch > /dev/null 2>&1; then
    rc=0
    if [[ $ntasks -gt 1 ]]; then mpirun -n "$ntasks" "$exe" "$in" "$out" > "$log" 2>&1 || rc=$?
    else "$exe" "$in" "$out" > "$log" 2>&1 || rc=$?; fi
    if [[ $rc -eq 132 ]]; then
        echo "ERROR: illegal instruction: $exe was built for another processor type than this machine's." >&2
        echo "       Run this on the kind of node the programs were built on (for example inside 'srun ... bash')," >&2
        echo "       or leave out --local so that the coding runs as a job. To rebuild: README.md, 'Starting over'." >&2
        exit 1
    fi
    [[ $rc -eq 0 ]] || { echo "ERROR: the genotype-class coding failed (exit code $rc); see $log" >&2; exit 1; }
    echo "written: $out.{bed,bim,fam}  ($(wc -l < "$out.bim") columns for $(wc -l < "$in.bim") variants)"
    exit 0
fi

# shellcheck source=/dev/null
source "$REPO/config/job_env.sh"
gvamp_clean_slurm_env
gvamp_job_env "$(dirname "$out")"
args=(--job-name=bed_channels --ntasks="$ntasks" --mem-per-cpu="$mem" --time="$tlimit" --output="$log"
      --export="NONE,GVAMP_SITE_ENV=$GVAMP_SITE_ENV,ch_exe=$exe,ch_in=$in,ch_out=$out")
if [[ $wait == 1 ]]; then
    echo "submitting the genotype-class coding and waiting for it (log: $log)"
    sbatch --wait "${args[@]}" "$REPO/preprocess/bed_channels/channels_job.sh" \
        || { echo "ERROR: the genotype-class coding job failed; see $log" >&2; tail -3 "$log" >&2 || true; exit 1; }
    # the job wrote the files on a compute node; on a network file system this node may see them a little later (up to a minute)
    for ((i = 0; i < 12; i++)); do
        ls "$(dirname "$out")" > /dev/null 2>&1
        [[ -s "$out.bed" && -s "$out.bim" && -s "$out.fam" ]] && break
        sleep 5
    done
    for e in bed bim fam; do
        [[ -s "$out.$e" ]] || { echo "ERROR: the genotype-class coding job wrote no $out.$e; see $log" >&2; tail -3 "$log" >&2 || true; exit 1; }
    done
    echo "written: $out.{bed,bim,fam}  ($(wc -l < "$out.bim") columns for $(wc -l < "$in.bim") variants)"
else
    id=$(sbatch --parsable "${args[@]}" "$REPO/preprocess/bed_channels/channels_job.sh")
    echo "job $id submitted (log: $log); output: $out.{bed,bim,fam}"
fi
