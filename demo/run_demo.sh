#!/bin/bash
# =============================================================================
# The demo, start to finish:
#
#   bash demo/run_demo.sh small                 # small data set: a quick test of the installation
#   bash demo/run_demo.sh standard              # standard data set: two budgets, larger samples
#
#   --stages gvamp,xgboost     which stages to run. Default: gvamp and xgboost, and kumo too if the Kumo model is
#                              installed (bash downstream/kumo/setup_env.sh --small)
#   --slurm                    submit the jobs to SLURM instead of running them here; when they are done:
#   --results                  only print the results table and compare it with the reference run
#   --clean                    remove the data set's data and output first, so that everything runs again
#                              (a finished run is otherwise left as it is)
#
# Without --slurm everything runs on this machine, one job after the other, and the command ends with the results
# table and the comparison with the reference run. Before: the tools are available (conda environment, or modules
# and a virtual environment) and "make" has built the programs in bin/. demo/WALKTHROUGH.md explains every step.
# =============================================================================
set -euo pipefail
DEMO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$DEMO/.." && pwd)"
cd "$REPO"

name=""; clean=0; slurm=0; only_results=0; stages=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        small|standard) name=$1; shift ;;
        --stages)       stages=${2:?--stages needs a value}; shift 2 ;;
        --stages=*)     stages=${1#*=}; shift ;;
        --slurm)        slurm=1; shift ;;
        --results)      only_results=1; shift ;;
        --clean)        clean=1; shift ;;
        -h|--help)      sed -n '3,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)              echo "unknown argument: $1 (bash demo/run_demo.sh --help)" >&2; exit 1 ;;
    esac
done
[[ -n "$name" ]] || { sed -n '3,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1; }
D=demo/$name
step() { echo; echo "=== $(date +%H:%M:%S)  $*"; }
results() {
    "$(command -v python || command -v python3)" tools/results_table.py --storage "$D/output/storage" --kumo "$D/output/kumo/results" \
        --traits "$(paste -sd, demo/traits.txt)" --truth "$D/data/truth/causal_variants.tsv" \
        --signal "$D/data/truth/true_signal.tsv" --phen "$D/data/phen" \
        --expected "$D/expected/results.tsv" --out "$D/output/results.tsv"
}
if [[ $only_results == 1 ]]; then results; exit $?; fi
t_start=$SECONDS

# ---- which stages: Kumo is included when it is installed
kumo_note=""
if [[ -z "$stages" ]]; then
    stages=gvamp,xgboost
    if [[ -f "${KUMO_VENV:-downstream/kumo/venv}/bin/activate" ]]; then
        # shellcheck source=/dev/null
        if [[ $slurm == 1 && -z "$(source config/kumo_site.env; echo "${KUMO_SLURM_PARTITION:-}")" ]]; then
            kumo_note="Kumo was not submitted: write the partition of your cluster that has GPUs into config/kumo_site.env
  (KUMO_SLURM_PARTITION), then run:  bash demo/run_demo.sh $name --stages kumo --slurm"
        else
            stages=gvamp,xgboost,kumo
        fi
    else
        kumo_note="Kumo is not installed, so the demo runs gVAMP and XGBoost only. To include it (README.md, 'Optional: add Kumo'):
  bash downstream/kumo/setup_env.sh --small"
    fi
fi

# ---- 0. tools
step "0. Checking the tools"
missing=0
tools="python"; [[ $slurm == 1 ]] || tools="python plink plink2 mpirun"     # with --slurm the jobs load their own tools
for tool in $tools; do
    command -v "$tool" > /dev/null || { echo "  missing: $tool"; missing=1; }
done
for exe in gvamp.exe compute_block_svd.exe bed_to_channels_streaming.exe; do
    [[ -x "bin/$exe" ]] || { echo "  missing: bin/$exe  (run: make)"; missing=1; }
done
modules="numpy pandas matplotlib"
[[ ",$stages," == *",xgboost,"* ]] && modules="$modules sklearn xgboost bed_reader"
for mod in $modules; do
    python -c "import $mod" 2> /dev/null || { echo "  missing: python module $mod"; missing=1; }
done
if [[ $missing == 1 ]]; then
    echo "Make the tools available and build the programs first (the recipes in README.md; docs/troubleshooting.md)."
    have=0; for tool in plink plink2; do if command -v "$tool" > /dev/null; then have=$((have + 1)); fi; done
    if [[ $slurm == 0 && $have == 1 ]]; then
        echo "Only one of plink and plink2 is found. If they are two versions of one module, loading the second"
        echo "removes the first. These lines keep both ('module avail plink' lists the versions):"
        echo '    module load plink/<version of PLINK 2>'
        echo '    plink2_dir="$(dirname "$(command -v plink2)")"'
        echo '    module load plink/<version of PLINK 1.9>'
        echo '    export PATH="$PATH:$plink2_dir"'
    fi
    exit 1
fi
if [[ $slurm == 1 ]]; then echo "  $(python --version); what the jobs need is checked when they are submitted"
else echo "  $(plink --version | head -1) | $(plink2 --version | head -1) | $(python --version)"; fi

echo "  stages: $stages"
[[ -z "$kumo_note" ]] || echo "  $kumo_note"

if [[ $clean == 1 ]]; then rm -rf "$D/data" "$D/output"; fi
mkdir -p "$D/output/inputs"

# ---- 1. data
step "1. Simulated data ($D/data)"
[[ -f "$D/data/MD5SUMS" ]] || python demo/make_demo_data.py --preset "$name" --out "$D/data" > "$D/output/make_demo_data.log"
python demo/check_demo_data.py --data "$D/data" --reference "$D/expected/MD5SUMS" | tail -2

# ---- 2. inputs derived from the data
step "2. Preparing the inputs ($D/output/inputs)"
python preprocess/prepare_covariates.py --cov "$D/data/cov/covariates.cov" --fam "$D/data/geno/reduced.fam" \
    --out "$D/output/inputs/covariates_noheader.cov" | sed 's/^/  /'
if [[ ! -s "$D/output/inputs/dense_channels.bed" ]]; then
    if [[ $slurm == 1 ]]; then      # as a job, like everything else: this shell may not be able to run the programs
        bash preprocess/make_channels.sh "$D/data/geno/dense" "$D/output/inputs/dense_channels" \
            --mem-per-cpu 2G --time 2:00:00 --wait | sed 's/^/  /'
    else
        bash preprocess/make_channels.sh "$D/data/geno/dense" "$D/output/inputs/dense_channels" --local > /dev/null
    fi
fi
echo "  genotype classes: $D/output/inputs/dense_channels.bed, $(wc -l < "$D/output/inputs/dense_channels.bim") columns" \
     "for $(wc -l < "$D/data/geno/dense.bim") variants"

# ---- 3. the stages
args=(--stages "$stages")
[[ ",$stages," == *",kumo,"* ]] && args+=(--kumo-config "$D/kumo_config.sh")
[[ $slurm == 1 ]] || args+=(--local)
step "3. bash run.sh $D/config.sh ${args[*]}"
bash run.sh "$D/config.sh" "${args[@]}" | tee "$D/output/run.log"
[[ ${PIPESTATUS[0]} -eq 0 ]] || exit 1

# ---- 4. results
if [[ $slurm == 1 ]]; then
    echo
    if grep -q "^Nothing to submit" "$D/output/run.log"; then
        echo "This run was complete already. To run it again from the start:  bash demo/run_demo.sh $name --clean --slurm"
        echo "Its results:  bash demo/run_demo.sh $name --results"
    else
        echo "When the queue is empty (squeue -u \$USER):  bash demo/run_demo.sh $name --results"
    fi
    [[ -z "$kumo_note" ]] || echo "$kumo_note"
    exit 0
fi
step "4. Results"
results
echo
[[ -z "$kumo_note" ]] || echo "$kumo_note"
echo "Demo finished in $(( (SECONDS - t_start) / 60 )) min $(( (SECONDS - t_start) % 60 )) s."
