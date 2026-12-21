#!/bin/bash

#SBATCH --job-name=grp_mapping
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=02:00:00
unset SLURM_EXPORT_ENV

source "${GVAMP_SITE_ENV:?ERROR: GVAMP_SITE_ENV not set (config/paths.sh sets it)}"   # tools: see config/site_env.sh

# =============================================================================
# Parameters from environment (all required)
# =============================================================================
map_script=${map_script:?"ERROR: map_script not set"}
extract_script=${extract_script:?"ERROR: extract_script not set"}
# Block SVD integration (optional — if svd_file is empty, block rounding is skipped)
svd_file=${svd_file:-""}
selected_blocks_out=${selected_blocks_out:-""}

input_grp_file=${input_grp_file:?"ERROR: input_grp_file not set"}
sparse_bim=${sparse_bim:?"ERROR: sparse_bim not set"}
dense_bim=${dense_bim:?"ERROR: dense_bim not set"}
out_dir=${out_dir:?"ERROR: out_dir not set"}
log_dir=${log_dir:?"ERROR: log_dir not set"}

# Full unsplit bed + individual ID files
dense_bed_prefix=${dense_bed_prefix:?"ERROR: dense_bed_prefix not set"}
ids_train=${ids_train:?"ERROR: ids_train not set"}
ids_test=${ids_test:?"ERROR: ids_test not set"}
ids_val=${ids_val:?"ERROR: ids_val not set"}

# MAF group file for the full 8mil channels BED
grp_file_dense=${grp_file_dense:?"ERROR: grp_file_dense not set"}
k_groups=${k_groups:?"ERROR: k_groups not set"}
svd_file=${svd_file:-""}
selected_blocks_out=${selected_blocks_out:-""}
# =============================================================================

# Rename log file — wrapper submits as grp_map_bw{bw}_thr{thr}_%j.log
mv "${log_dir}/grp_map_"*"_${SLURM_JOB_ID}.log" "${log_dir}/${SLURM_JOB_ID}_grp_mapping.log" 2>/dev/null || true

# =============================================================================
# Per-job scratch dir for ALL intermediate files that are shared (by name)
# across sibling grpmap jobs differing only in k_groups_large.
#
# Without isolation, sibling jobs concurrently write/truncate these files
# while siblings are still reading or writing them, producing torn-write
# races: a reader sees the file mid-truncation (length 0 -> growing again
# under the writer's pen). Putting them in a per-job scratch dir eliminates
# the race entirely.
# =============================================================================
scratch_dir=$(mktemp -d -t "grpmap_${SLURM_JOB_ID}_XXXXXX" --tmpdir="$out_dir")
trap 'rm -rf "$scratch_dir"' EXIT
echo "Scratch dir:      $scratch_dir"

# Derived paths
input_basename=$(basename "$input_grp_file" .txt)
output_bed_name="${input_basename}_mapped"

# Per-job scratch files (kl-independent content but written by all kl siblings).
mapped_grp_file="${scratch_dir}/${output_bed_name}.txt"
snp_ids_file="${scratch_dir}/${output_bed_name}_snp_ids.txt"
group_assignments_file="${scratch_dir}/${output_bed_name}_groups.txt"

# Per-job kl-DEPENDENT scratch file. The MAF-based ".grp" produced in Step 4
# differs across siblings (because grp_file_dense is kl-keyed), so this MUST
# stay isolated to avoid torn writes between siblings overwriting each other.
# In the current pipeline this file is consumed only by this script's own
# Step-4 validation check; downstream (Step 4 of the wrapper) reads
# pp_block_grp_file when use_block_svd=1 + k_groups_large>0, which is a
# separate kl-keyed file in intermediates/.
grp_file_mapped="${scratch_dir}/${output_bed_name}_train.grp"

echo "========================================================"
echo "Job starting at $(date)"
echo "========================================================"
echo "Input grp:        $input_grp_file"
echo "Sparse BIM:       $sparse_bim"
echo "Dense BIM:        $dense_bim"
echo "Dense bed prefix: $dense_bed_prefix"
echo "Mapped grp:       $mapped_grp_file"
echo "Output bed:       $output_bed_name"
echo "IDs train:        $ids_train"
echo "IDs test:         $ids_test"
echo "IDs val:          $ids_val"
echo "grp_file_dense:   $grp_file_dense"
echo "k_groups:         $k_groups"
echo "--------------------------------------------------------"

# =============================================================================
# Step 1: Map group file from 880k to 8mil
# =============================================================================
echo ""
echo "Step 1: Mapping group file to dense SNP set..."
echo "--------------------------------------------------------"

map_args=(
    "$input_grp_file"
    "$sparse_bim"
    "$dense_bim"
    --output "$mapped_grp_file"
)

if [[ -n "$svd_file" ]]; then
    if [[ -z "$selected_blocks_out" ]]; then
        echo "ERROR: svd_file is set but selected_blocks_out is not"
        exit 1
    fi
    if [[ ! -f "$svd_file" ]]; then
        echo "ERROR: svd_file not found: $svd_file"
        exit 1
    fi
    echo "Block SVD rounding enabled:"
    echo "  svd_file            : $svd_file"
    echo "  selected_blocks_out : $selected_blocks_out"
    map_args+=(--svd-file "$svd_file")
    map_args+=(--output-blocks "$selected_blocks_out")
else
    echo "Block SVD rounding disabled (svd_file not set)."
fi

python "$map_script" "${map_args[@]}"

if [ $? -ne 0 ]; then
    echo "ERROR: Group file mapping failed"
    exit 1
fi

# =============================================================================
# Step 2: Extract SNP IDs based on mapped group (group 1 = selected)
# =============================================================================
echo ""
echo "Step 2: Extracting SNP IDs from mapped group file..."
echo "--------------------------------------------------------"

python "$extract_script" \
    --bed-prefix "${dense_bed_prefix}" \
    --group-file "$mapped_grp_file" \
    --groups 1 \
    --output-dir "$scratch_dir" \
    --output-filename "$(basename $snp_ids_file)" \
    --group-output-dir "$scratch_dir" \
    --group-output-filename "$(basename $group_assignments_file)"

if [ $? -ne 0 ]; then
    echo "ERROR: SNP extraction failed"
    exit 1
fi

n_selected=$(wc -l < "$snp_ids_file")
echo "Selected $n_selected SNPs from dense set"

# =============================================================================
# Step 3: Extract selected SNPs from full (unsplit) 8mil, then split by IDs
# =============================================================================
echo ""
echo "Step 3: Extracting selected SNPs and splitting into train/test/val..."
echo "--------------------------------------------------------"

# Per-job scratch prefix — isolated from sibling jobs that share output_bed_name.
tmp_prefix="${scratch_dir}/${output_bed_name}_tmp_allindiv"

echo "Extracting $n_selected SNPs from full 8mil file..."
plink --bfile "$dense_bed_prefix" \
      --extract "$snp_ids_file" \
      --make-bed \
      --out "$tmp_prefix"

if [ $? -ne 0 ]; then
    echo "ERROR: plink SNP extraction failed"
    exit 1
fi

echo "Extracted $(wc -l < ${tmp_prefix}.bim) SNPs, $(wc -l < ${tmp_prefix}.fam) individuals"

for split in train test val; do
    ids_var="ids_${split}"
    ids_file="${!ids_var}"

    if [ -z "$ids_file" ] || [ ! -f "$ids_file" ]; then
        echo "ERROR: ID file for $split not found: '$ids_file'"
        exit 1
    fi

    echo "Creating ${split} split: $(wc -l < "$ids_file") individuals..."
    plink --bfile "$tmp_prefix" \
          --keep "$ids_file" \
          --keep-allele-order \
          --make-bed \
          --out "${out_dir}/${output_bed_name}_${split}"

    if [ $? -ne 0 ]; then
        echo "ERROR: plink split (${split}) failed"
        exit 1
    fi

    echo "  -> $(wc -l < ${out_dir}/${output_bed_name}_${split}.fam) individuals, $(wc -l < ${out_dir}/${output_bed_name}_${split}.bim) SNPs"
done

# Scratch dir cleanup is handled by the EXIT trap registered above.
echo "Scratch dir will be removed on exit: $scratch_dir"

# =============================================================================
# Step 4: Subset 8mil MAF group file to mapped SNPs
#
# dense_bim is the 8mil channels BIM (one row per channel, 3 per SNP).
# snp_ids_file contains the IDs of the selected rows of dense_bim (one per channel).
# We find the row indices of these IDs in dense_bim and extract those
# rows from grp_file_dense, giving a .grp aligned to the mapped train BED.
#
# NOTE: grp_file_mapped is written to scratch_dir (kl-isolated) because
# sibling jobs differing in k_groups_large produce DIFFERENT content for
# this file (since grp_file_dense is kl-keyed). Writing all siblings to
# the same path in out_dir caused torn-write races between np.savetxt's
# O_TRUNC + write and the validation read.
# =============================================================================
echo ""
echo "Step 4: Subsetting 8mil MAF group file to mapped SNPs..."
echo "--------------------------------------------------------"

python3 - <<PYEOF
import pandas as pd
import numpy as np
import sys

dense_bim_path  = "${dense_bim}"
snp_ids_path    = "${snp_ids_file}"
grp_dense_path  = "${grp_file_dense}"
grp_mapped_path = "${grp_file_mapped}"

bim   = pd.read_csv(dense_bim_path, sep=r'\s+', header=None, usecols=[1], names=['snp'])
snps  = pd.read_csv(snp_ids_path, header=None, names=['snp'])
grp   = np.loadtxt(grp_dense_path, dtype=int)

idx = bim[bim['snp'].isin(set(snps['snp']))].index.values

if len(idx) != len(snps):
    print(f"ERROR: found {len(idx)} matching rows in BIM but expected {len(snps)} SNP IDs", file=sys.stderr)
    sys.exit(1)

np.savetxt(grp_mapped_path, grp[idx], fmt='%d')
print(f"grp_file_mapped: {grp_mapped_path} ({len(idx)} rows)")
PYEOF

if [ $? -ne 0 ]; then
    echo "ERROR: grp file subsetting for mapped BED failed"
    exit 1
fi

n_grp=$(wc -l < "$grp_file_mapped")
n_bim=$(wc -l < "${out_dir}/${output_bed_name}_train.bim")
echo "grp_file_mapped rows: $n_grp"
echo "train BIM rows:       $n_bim"

if [ "$n_grp" -ne "$n_bim" ]; then
    echo "ERROR: grp_file_mapped rows ($n_grp) != mapped train BIM rows ($n_bim)"
    exit 1
fi

echo ""
echo "========================================================"
echo "Job finished at $(date)"
echo "========================================================"
echo "Outputs:"
echo "  Mapped grp:      $mapped_grp_file (in scratch, will be removed)"
echo "  SNP IDs:         $snp_ids_file (in scratch, will be removed)"
echo "  Train bed:       ${out_dir}/${output_bed_name}_train.bed"
echo "  Test bed:        ${out_dir}/${output_bed_name}_test.bed"
echo "  Val bed:         ${out_dir}/${output_bed_name}_val.bed"
echo "  grp_file_mapped: $grp_file_mapped (in scratch, will be removed)"
echo "========================================================"