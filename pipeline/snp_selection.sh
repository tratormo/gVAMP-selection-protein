#!/bin/bash

#SBATCH --job-name=snp_selection
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16gb
#SBATCH --time=01:00:00
unset SLURM_EXPORT_ENV

source "${GVAMP_SITE_ENV:?ERROR: GVAMP_SITE_ENV not set (config/paths.sh sets it)}"   # tools: see config/site_env.sh

# =============================================================================
# Parameters from environment (all required)
# =============================================================================
select_script=${select_script:?"ERROR: select_script not set"}
bandwidth=${bandwidth:?"ERROR: bandwidth not set"}
threshold=${threshold:?"ERROR: threshold not set"}
out_dir=${out_dir:?"ERROR: out_dir not set"}
log_dir=${log_dir:?"ERROR: log_dir not set"}
gtf_chunks_file=${gtf_chunks_file:?"ERROR: gtf_chunks_file not set"}

# Sanitize threshold for filenames
threshold_str=$(echo "$threshold" | tr '.' 'p')

# =============================================================================
# Resolve input file via best-iter sentinel
# =============================================================================
init_est_dir=${init_est_dir:?"ERROR: init_est_dir not set"}
est_name_init=${est_name_init:?"ERROR: est_name_init not set"}

best_iter_file="${init_est_dir}/${est_name_init}_best_iter.txt"
if [[ ! -f "$best_iter_file" ]]; then
    echo "ERROR: Best-iter sentinel not found: $best_iter_file"
    echo "       Did the Stage 1 fit of this trait (Step 1, train_test.sh) finish?"
    exit 1
fi
best_iter=$(cat "$best_iter_file")
echo "Using best init iteration: $best_iter (read from $best_iter_file)"

input_file="${init_est_dir}/${est_name_init}_x2_hat_it_${best_iter}.bin"
if [[ ! -f "$input_file" ]]; then
    echo "ERROR: Init estimate not found: $input_file"
    exit 1
fi
# =============================================================================

# Rename log file to include parameters
mv "${log_dir}/selection_bw${bandwidth}_thr${threshold_str}_${SLURM_JOB_ID}.log" \
   "${log_dir}/${SLURM_JOB_ID}_bw${bandwidth}_thr${threshold_str}_selection.log" 2>/dev/null || true

# Mask file: stable name with no iteration suffix so grp_mapping can know it at
# submission time.
mask_file="${out_dir}/${est_name_init}_bw${bandwidth}_thr${threshold_str}_mask.txt"

echo "========================================================"
echo "Job starting at $(date)"
echo "========================================================"
echo "Input:           $input_file"
echo "Mask file:       $mask_file"
echo "Bandwidth:       $bandwidth (kb buffer)"
echo "Threshold:       $threshold (target SNP fraction = 1 - threshold)"
echo "gtf_chunks_file: $gtf_chunks_file"
echo "--------------------------------------------------------"

# =============================================================================
# Run GTF gene-chunk SNP selection
#
# bw       = buffer around each gene in kb  (chunk building parameter)
# threshold = percentile-style threshold, so target_fraction = 1 - threshold
#             e.g. threshold=0.999 -> target_fraction=0.001 (keep 0.1%)
# =============================================================================
echo ""
echo "Running SNP selection..."
echo "--------------------------------------------------------"

if [[ ! -f "$gtf_chunks_file" ]]; then
    echo "ERROR: gtf_chunks_file not found: $gtf_chunks_file"
    echo "       Did build_gene_chunks.py (Step 0.6) complete successfully?"
    exit 1
fi

# target_fraction = 1 - threshold  (threshold=0.999 -> keep top 0.1%)
target_fraction=$(python3 -c "print(1.0 - float('${threshold}'))")
echo "  target_fraction = 1 - ${threshold} = ${target_fraction}"

python "$select_script" \
    "$input_file" \
    "$mask_file" \
    --chunks "$gtf_chunks_file" \
    --target-fraction "$target_fraction"

if [ $? -ne 0 ]; then
    echo "ERROR: SNP selection failed"
    exit 1
fi

echo ""
echo "========================================================"
echo "Job finished at $(date)"
echo "========================================================"
echo "Outputs:"
echo "  Mask: $mask_file"
echo "========================================================"