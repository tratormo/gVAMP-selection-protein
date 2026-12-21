#!/bin/bash

#SBATCH --job-name=split_plink
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32gb
#SBATCH --time=02:00:00
# NOTE: --output, --export are set by the wrapper at submission time.
# Expected exported variables:
#   run_name, bed_prefixes (space-separated), bed_out_dir, phen_dir,
#   phen_out_dir, proteins (space-separated), n_test, n_val, seed,
#   script_path
# Optional: proteins_file, cov_file, cov_out_dir, skip_bed_split

source "${GVAMP_SITE_ENV:?ERROR: GVAMP_SITE_ENV not set (config/paths.sh sets it)}"   # tools: see config/site_env.sh

echo "========================================================"
echo "split_plink.sh — $(date)"
echo "========================================================"
echo "  run_name:       $run_name"
echo "  bed_prefixes:   $bed_prefixes"
echo "  n_test:         $n_test"
echo "  n_val:          $n_val"
echo "  seed:           $seed"
echo "  cov_file:       ${cov_file:-none}"
echo "  skip_bed_split: ${skip_bed_split:-0}"
echo "========================================================"

# Derive the small bed basename from the first prefix (always the small file).
bed_name_base_small=$(basename $(echo $bed_prefixes | awk '{print $1}'))
echo "  bed_name_base_small: $bed_name_base_small"

# Build command
cmd="python $script_path \
    --run-name $run_name \
    --bed-prefixes $bed_prefixes \
    --bed-out-dir $bed_out_dir \
    --phen-dir $phen_dir \
    --phen-out-dir $phen_out_dir \
    --n-test $n_test \
    --n-val $n_val \
    --seed $seed"

# Proteins: either from file or from list
if [ -n "$proteins_file" ]; then
    cmd="$cmd --proteins-file $proteins_file"
else
    cmd="$cmd --proteins $proteins"
fi

# Covariates (optional)
if [ -n "$cov_file" ]; then
    cmd="$cmd --cov-file $cov_file"
    if [ -n "$cov_out_dir" ]; then
        cmd="$cmd --cov-out-dir $cov_out_dir"
    fi
fi

# Skip BED split if cached data exists
if [ "${skip_bed_split:-0}" == "1" ]; then
    cmd="$cmd --skip-bed-split"
    echo "  Skipping BED split (using cached BED files)."
fi

echo "Running: $cmd"
eval $cmd
exit_code=$?

# Write individual ID files only if the python script succeeded.
# These are consumed by maf_groups.sh and downstream jobs.
# The .fam files are in bed_out_dir (possibly from a previous run).
if [ $exit_code -eq 0 ]; then
    # Rename meta file to seed-based name (split_plink.py writes it with run_name)
    mv "${bed_out_dir}/${run_name}_split_meta.sh" "${bed_out_dir}/seed${seed}_split_meta.sh" 2>/dev/null || true

    echo "Writing individual ID files..."
    awk '{print $1, $2}' "${bed_out_dir}/${bed_name_base_small}_train.fam" > "${bed_out_dir}/seed${seed}_train.ids"
    awk '{print $1, $2}' "${bed_out_dir}/${bed_name_base_small}_test.fam"  > "${bed_out_dir}/seed${seed}_test.ids"
    awk '{print $1, $2}' "${bed_out_dir}/${bed_name_base_small}_val.fam"   > "${bed_out_dir}/seed${seed}_val.ids"
    echo "  train: $(wc -l < ${bed_out_dir}/seed${seed}_train.ids) individuals"
    echo "  test:  $(wc -l < ${bed_out_dir}/seed${seed}_test.ids) individuals"
    echo "  val:   $(wc -l < ${bed_out_dir}/seed${seed}_val.ids) individuals"
fi

echo "========================================================"
echo "split_plink.sh finished at $(date) with exit code $exit_code"
echo "========================================================"

exit $exit_code