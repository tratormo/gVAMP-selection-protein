#!/bin/bash

#SBATCH --job-name=maf_groups
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=320gb
#SBATCH --time=6:00:00
# NOTE: --output, --error are set by the wrapper at submission time.

unset SLURM_EXPORT_ENV

source "${GVAMP_SITE_ENV:?ERROR: GVAMP_SITE_ENV not set (config/paths.sh sets it)}"   # tools: see config/site_env.sh

# =============================================================================
# Parameters from environment (passed via --export from wrapper.sh)
# =============================================================================

# Space-separated list of channels BED prefixes (without extension)
beds=${beds:?"ERROR: beds not set"}

# Space-separated list of original (non-encoded) BED prefixes, paired with beds
original_beds=${original_beds:?"ERROR: original_beds not set"}

# Two-column (FID IID) file of training individuals — reused from Step 0 split
ids_train=${ids_train:?"ERROR: ids_train not set"}

# Python script path
script_path=${script_path:?"ERROR: script_path not set"}

# Output directory for .grp files
out_dir=${out_dir:?"ERROR: out_dir not set"}

# Number of quantile groups (0-indexed: 0 .. k-1)
k=${k:?"ERROR: k not set"}

# Number of one-hot channels per SNP in the encoded BED
channels_per_snp=${channels_per_snp:?"ERROR: channels_per_snp not set"}

# =============================================================================

mkdir -p "$out_dir"

# Resolve plink binary
if command -v plink  &>/dev/null; then plink_bin=$(which plink)
elif command -v plink2 &>/dev/null; then plink_bin=$(which plink2)
else
    echo "ERROR: neither 'plink' nor 'plink2' found on PATH after module load"
    exit 1
fi
echo "plink binary:   $plink_bin  ($(${plink_bin} --version 2>&1 | head -1))"

echo "========================================================"
echo "maf_groups starting at $(date)"
echo "========================================================"
echo "beds            = $beds"
echo "original_beds   = $original_beds"
echo "ids_train       = $ids_train"
echo "k               = $k"
echo "channels_per_snp= $channels_per_snp"
echo "out_dir         = $out_dir"
echo "script_path     = $script_path"
echo "--------------------------------------------------------"

# Convert space-separated strings to arrays for python --beds / --original-beds
read -ra beds_arr         <<< "$beds"
read -ra original_beds_arr <<< "$original_beds"

python "$script_path" \
    --beds           "${beds_arr[@]}" \
    --original-beds  "${original_beds_arr[@]}" \
    --ids-train      "$ids_train" \
    --k              "$k" \
    --channels-per-snp "$channels_per_snp" \
    --out-dir        "$out_dir" \
    --plink          "$plink_bin"

rc=$?
if [[ $rc -ne 0 ]]; then
    echo "ERROR: maf_groups.py exited with code $rc"
    exit $rc
fi

echo "========================================================"
echo "maf_groups finished at $(date)"
echo "========================================================"