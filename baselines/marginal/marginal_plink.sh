#!/usr/bin/env bash
# marginal_plink.sh - marginal baseline for the Kumo comparison, with PLINK 2.
#
#   bash marginal_plink.sh prep             input files for PLINK (training people of the split only)
#   bash marginal_plink.sh glm <chr>        PLINK 2 --glm of every variant of one chromosome, all proteins, with covariates
#   bash marginal_plink.sh select <index>   protein number <index> (0-based) of PROTEINS: PLINK 2 --clump, then the two
#                                           variant lists (top N by p-value; first N clump leads) as Kumo score files
#
# BED, TRAIN_IDS, COV, PHEN and PROTEINS must be set in the environment (VAR=value bash marginal_plink.sh ...);
# the other settings below have defaults that can be overridden the same way.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

PLINK2=${PLINK2:-plink2}
PYTHON=${PYTHON:-python3}
SEED=${SEED:-1}
BED=${BED:?set BED to the PLINK prefix of the genotypes}
TRAIN_IDS=${TRAIN_IDS:?set TRAIN_IDS to the 'FID IID' file of the training people}
COV=${COV:?set COV to the covariate file}
PHEN=${PHEN:?set PHEN to the pattern of the phenotype files (see the README in this folder)}
OUT=${OUT:-$HERE/out_seed$SEED}
PROTEINS=${PROTEINS:?set PROTEINS to the trait names, separated by blanks}
N_TOP=${N_TOP:-1024}        # variants per list
PFILTER=${PFILTER:-0.002}   # only variants with p <= PFILTER are kept from --glm and can enter a clump
CLUMP_R2=${CLUMP_R2:-0.2}
CLUMP_KB=${CLUMP_KB:-1000}
THREADS=${THREADS:-${SLURM_CPUS_PER_TASK:-4}}
MEMORY_MB=${MEMORY_MB:-12000}

read -r -a PROT <<<"$PROTEINS"
cmd=${1:-}
case "$cmd" in
prep)
    mkdir -p "$OUT"
    "$PYTHON" "$HERE/marg_tools.py" prep --bed "$BED" --out "$OUT" --train-ids "$TRAIN_IDS" --cov "$COV" --phen "$PHEN" --proteins "${PROT[@]}"
    ;;
glm)
    chr=${2:?usage: marginal_plink.sh glm <chr>}
    mkdir -p "$OUT/glm"
    "$PLINK2" --bfile "$BED" --keep "$OUT/train.keep" --chr "$chr" \
        --pheno "$OUT/pheno.txt" --covar "$OUT/cov.txt" --covar-variance-standardize --vif 1000 \
        --glm hide-covar qt-residualize log10 --pfilter "$PFILTER" \
        --threads "$THREADS" --memory "$MEMORY_MB" --out "$OUT/glm/chr$chr"
    ;;
select)
    idx=${2:?usage: marginal_plink.sh select <protein index>}
    p=${PROT[$idx]:?no protein number $idx}
    mkdir -p "$OUT/clump"
    files=$(ls "$OUT"/glm/chr*."$p".glm.linear | sort -V)
    [[ -n "$files" ]] || { echo "ERROR: no --glm output for $p in $OUT/glm" >&2; exit 1; }
    # one table for all chromosomes (header once)
    awk 'FNR == 1 && NR != 1 { next } { print }' $files >"$OUT/glm/$p.glm.linear"
    l10=$(awk -v p="$PFILTER" 'BEGIN { printf "%.6f", -log(p) / log(10) }')
    "$PLINK2" --bfile "$BED" --keep "$OUT/train.keep" \
        --clump cols=chrom,pos,total "$OUT/glm/$p.glm.linear" --clump-log10 --clump-unphased \
        --clump-log10-p1 "$l10" --clump-log10-p2 "$l10" --clump-r2 "$CLUMP_R2" --clump-kb "$CLUMP_KB" \
        --threads "$THREADS" --memory "$MEMORY_MB" --out "$OUT/clump/$p"
    "$PYTHON" "$HERE/marg_tools.py" scores --bed "$BED" --out "$OUT" --protein "$p" --seed "$SEED" --n-top "$N_TOP"
    ;;
*)
    sed -n 2,9p "${BASH_SOURCE[0]}"; exit 1 ;;
esac
