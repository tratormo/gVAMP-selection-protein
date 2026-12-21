#!/bin/bash
# =============================================================================
# Does a gVAMP run hold what a later step needs?
#
#   bash tools/check_gvamp.sh <pipeline config.sh> <mapped|stage2> [trait ...]
#
#   mapped   the selected dense variants of every trait and threshold, extracted for the training, validation and
#            test people (pipeline Step 3), and the split phenotypes. This is what XGBoost reads.
#   stage2   the above, and a finished Stage 2 fit (pipeline Step 4). This is what the Kumo step ranks variants by.
#
# Prints one line per trait and threshold that is not complete, with what is missing, and exits with 1 if there is
# any; prints nothing and exits with 0 if everything is there. "There" means finished, not only present: a job that
# was stopped at its time limit leaves files behind. A genotype set counts when its .bed file has exactly the size
# that its .bim and .fam files imply, and a fit when its log holds the line "Best validation R2".
# =============================================================================
set -uo pipefail
[[ $# -ge 2 ]] || { sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
config=$1; need=$2; shift 2
[[ "$need" == mapped || "$need" == stage2 ]] || { echo "ERROR: second argument must be mapped or stage2" >&2; exit 2; }
[[ -f "$config" ]] || { echo "ERROR: config not found: $config" >&2; exit 2; }
set +u
# shellcheck source=/dev/null
source "$config" || exit 2
set -u
traits=("$@"); [[ ${#traits[@]} -gt 0 ]] || traits=("${proteins[@]}")
data=${storage_path}/runs/${run_name}_data
logs=${storage_path}/runs/${run_name}_logs
base=$(basename "$bed_source_prefix_init")
missing=0
bed_complete() {      # <prefix>: .bed, .bim and .fam exist and the .bed file is complete
    local p=$1 n m
    [[ -s $p.bed && -s $p.bim && -s $p.fam ]] || return 1
    n=$(wc -l < "$p.fam"); m=$(wc -l < "$p.bim")
    [[ $(stat -c %s "$p.bed") -eq $(( 3 + m * ((n + 3) / 4) )) ]]
}
for trait in "${traits[@]}"; do
    for block_size in "${block_sizes[@]}"; do for bw in "${bandwidths[@]}"; do for thr in "${thresholds[@]}"; do
        thr_str=$(echo "$thr" | tr '.' 'p')
        stem=x1_hat_${base}_mb${block_size}_bw${bw}_thr${thr_str}_mask_mapped
        lack=()
        for split in train val test; do
            bed_complete "${data}/${trait}/intermediates/${stem}_${split}" || lack+=("selected variants (${split})")
            [[ -s ${data}/phen/${trait}_${run_name}_${split}.phen ]] || lack+=("phenotypes (${split})")
        done
        if [[ $need == stage2 ]]; then
            grep -qs "Best validation R2" "${logs}/${trait}"/x1_hat_${stem}_*_gvamp_output.log || lack+=("finished Stage 2 fit")
        fi
        if [[ ${#lack[@]} -gt 0 ]]; then
            missing=1
            printf 'MISSING  %s, threshold %s: %s\n' "$trait" "$thr" "$(IFS=';'; echo "${lack[*]}" | sed 's/;/; /g')"
        fi
    done; done; done
done
exit $missing
