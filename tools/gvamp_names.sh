#!/bin/bash
# =============================================================================
# Where a gVAMP run keeps its files, for a step that reads them (the Kumo config uses this):
#
#   eval "$(bash tools/gvamp_names.sh <pipeline config.sh> <threshold>)"
#
# sets
#   GV_TRAITS        (array) the traits of the config
#   GV_RUN_DATA      folder of the run's data          GV_RUN_LOGS   folder of the run's logs
#   GV_STEM          name stem of the selected variants of this threshold; the files are
#                    <GV_RUN_DATA>/<trait>/intermediates/<GV_STEM>_{train,val,test}.{bed,bim,fam}, and the logs of the
#                    Stage 2 fits <GV_RUN_LOGS>/<trait>/x1_hat_<GV_STEM>_*_gvamp_output.log
#   GV_SPLIT_PREFIX  the split: <GV_SPLIT_PREFIX>_{train,val,test}.ids
#   GV_BED_REDUCED, GV_BED_DENSE, GV_PHEN_DIR, GV_COV_TABLE    the inputs of the run (config/paths.env)
# =============================================================================
set -uo pipefail
vars=(GV_RUN_DATA GV_RUN_LOGS GV_STEM GV_SPLIT_PREFIX GV_BED_REDUCED GV_BED_DENSE GV_PHEN_DIR GV_COV_TABLE)
if [[ "${1:-}" == *FILL_ME* ]]; then        # an unedited template: let the caller's own check report it
    for v in "${vars[@]}"; do echo "$v=FILL_ME"; done
    echo "GV_TRAITS=(FILL_ME)"
    exit 0
fi
fail() { echo "ERROR (gvamp_names.sh): $*" >&2; echo "return 1 2> /dev/null || exit 1"; exit 1; }
[[ $# -eq 2 ]] || fail "usage: gvamp_names.sh <pipeline config.sh> <threshold>"
config=$1; thr=$2
[[ -f "$config" ]] || fail "config not found: $config"
set +u
# shellcheck source=/dev/null
source "$config" > /dev/null || fail "could not read $config"
set -u
[[ ${#block_sizes[@]} -eq 1 && ${#bandwidths[@]} -eq 1 ]] \
    || fail "$config lists several block sizes or bandwidths; name the files by hand (see pipeline/README.md)"
found=0
for t in "${thresholds[@]}"; do [[ "$t" == "$thr" ]] && found=1; done
[[ $found == 1 ]] || fail "threshold $thr is not among the thresholds of $config (${thresholds[*]})"
base=$(basename "$bed_source_prefix_init")
printf 'GV_RUN_DATA=%q\n'     "${storage_path}/runs/${run_name}_data"
printf 'GV_RUN_LOGS=%q\n'     "${storage_path}/runs/${run_name}_logs"
printf 'GV_STEM=%q\n'         "x1_hat_${base}_mb${block_sizes[0]}_bw${bandwidths[0]}_thr${thr//./p}_mask_mapped"
printf 'GV_SPLIT_PREFIX=%q\n' "${storage_path}/global_data/${seed}/${base}/seed${seed}"
printf 'GV_BED_REDUCED=%q\n'  "$BED_REDUCED"
printf 'GV_BED_DENSE=%q\n'    "$BED_DENSE"
printf 'GV_PHEN_DIR=%q\n'     "$phen_source_dir"
printf 'GV_COV_TABLE=%q\n'    "${COV_TABLE_FILE:-}"
printf 'GV_TRAITS=('; printf '%q ' "${proteins[@]}"; printf ')\n'
