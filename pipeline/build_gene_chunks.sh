#!/bin/bash

#SBATCH --job-name=build_gene_chunks
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=01:00:00
unset SLURM_EXPORT_ENV

source "${GVAMP_SITE_ENV:?ERROR: GVAMP_SITE_ENV not set (config/paths.sh sets it)}"   # tools: see config/site_env.sh

# =============================================================================
# Parameters from environment (all required, no defaults)
# =============================================================================
gtf_file=${gtf_file:?"ERROR: gtf_file not set"}
bim_file=${bim_file:?"ERROR: bim_file not set"}
delta_kb=${delta_kb:?"ERROR: delta_kb not set"}
output=${output:?"ERROR: output not set"}
script_path=${script_path:?"ERROR: script_path not set"}

echo "========================================================"
echo "Job starting at $(date)"
echo "========================================================"
echo "GTF:       $gtf_file"
echo "BIM:       $bim_file"
echo "delta_kb:  $delta_kb"
echo "output:    $output"
echo "--------------------------------------------------------"

python "$script_path" \
    --gtf      "$gtf_file" \
    --bim      "$bim_file" \
    --delta-kb "$delta_kb" \
    --output   "$output"

if [ $? -ne 0 ]; then
    echo "ERROR: build_gene_chunks.py failed"
    exit 1
fi

echo ""
echo "========================================================"
echo "Job finished at $(date)"
echo "========================================================"