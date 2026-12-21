#!/bin/bash

#SBATCH --job-name=filter_block_svd
#SBATCH --nodes=1
#SBATCH --ntasks=30
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=8gb
#SBATCH --time=00:30:00
# NOTE: --output is set by the wrapper at submission time via sbatch flags.
unset SLURM_EXPORT_ENV

source "${GVAMP_SITE_ENV:?ERROR: GVAMP_SITE_ENV not set (config/paths.sh sets it)}"   # tools: see config/site_env.sh

# =============================================================================
# Parameters from environment (all required)
# =============================================================================
filter_script=${filter_script:?"ERROR: filter_script not set"}
full_svd=${full_svd:?"ERROR: full_svd not set"}
selected_blocks_file=${selected_blocks_file:?"ERROR: selected_blocks_file not set"}
full_bim=${full_bim:?"ERROR: full_bim not set"}
filtered_bim=${filtered_bim:?"ERROR: filtered_bim not set"}
output_file=${output_file:?"ERROR: output_file not set"}

echo "========================================================"
echo "Job starting at $(date)"
echo "========================================================"
echo "filter_script        : $filter_script"
echo "full_svd             : $full_svd"
echo "selected_blocks_file : $selected_blocks_file"
echo "full_bim             : $full_bim"
echo "filtered_bim         : $filtered_bim"
echo "output_file          : $output_file"
echo "--------------------------------------------------------"

# =============================================================================
# Sanity checks before launching
# =============================================================================
for f in "$filter_script" "$full_svd" "$selected_blocks_file" "$full_bim" "$filtered_bim"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: required input not found: $f"
        exit 1
    fi
done


# Filter outputs are inherently per-run (selected blocks change). Always
# regenerate any pre-existing file. Override with regenerate=0 for safety
# checks in unusual cases.
regenerate=${regenerate:-1}

if [[ -f "$output_file" ]]; then
    if [[ "$regenerate" == "1" ]]; then
        echo "Removing existing output file (regenerate=1): $output_file"
        rm -f "$output_file"
    else
        echo "ERROR: output file already exists and regenerate=0: $output_file"
        exit 1
    fi
fi

# =============================================================================
# Run the filter
# =============================================================================
python "$filter_script" \
    --full-svd         "$full_svd" \
    --selected-blocks  "$selected_blocks_file" \
    --full-bim         "$full_bim" \
    --filtered-bim     "$filtered_bim" \
    --output           "$output_file"

filter_rc=$?
if [[ $filter_rc -ne 0 ]]; then
    echo "ERROR: filter_block_svd.py exited with code $filter_rc"
    exit $filter_rc
fi

# =============================================================================
# Verify the output header
# =============================================================================
if [[ ! -f "$output_file" ]]; then
    echo "ERROR: output file not produced: $output_file"
    exit 1
fi

python3 <<PYEOF
import struct, sys
with open("$output_file", 'rb') as f:
    hdr = f.read(32)
magic, version, nb, bs = struct.unpack('<iiii', hdr[0:16])
total_mt, = struct.unpack('<q', hdr[16:24])
bed_n, reserved = struct.unpack('<ii', hdr[24:32])

expected_magic = 0x67534456
if magic != expected_magic:
    print(f"ERROR: bad magic in filtered SVD: 0x{magic:08x}, expected 0x{expected_magic:08x}")
    sys.exit(1)
if version != 1:
    print(f"ERROR: unexpected version {version} in filtered SVD")
    sys.exit(1)

print(f"Output file verified:")
print(f"  version    : {version}")
print(f"  num_blocks : {nb}")
print(f"  block_size : {bs}")
print(f"  total_Mt   : {total_mt}")
print(f"  bed_n      : {bed_n}")
PYEOF

verify_rc=$?
if [[ $verify_rc -ne 0 ]]; then
    echo "ERROR: header verification failed"
    exit 1
fi

file_size=$(stat -c%s "$output_file")
echo "  size       : $file_size bytes"
echo "  path       : $output_file"

echo "========================================================"
echo "Job finished at $(date)"
echo "========================================================"

# =============================================================================
# Optional: synthesize block-based group file for VAMP
# Triggered only when k_groups > 0 AND grp_output_file is set.
# Both env vars are passed via sbatch --export by the wrapper.
# =============================================================================
k_groups=${k_groups:-0}
grp_output_file=${grp_output_file:-""}

if [[ "$k_groups" -gt 0 && -n "$grp_output_file" ]]; then
    echo ""
    echo "Generating block-based group file..."
    echo "  k_groups         : $k_groups"
    echo "  grp_output_file  : $grp_output_file"

    pipeline_svd_dir=${pipeline_svd_dir:-$(dirname "$0")}
    make_groups_py="${pipeline_svd_dir}/make_block_groups.py"

    if [[ ! -f "$make_groups_py" ]]; then
        echo "ERROR: make_block_groups.py not found at $make_groups_py"
        exit 1
    fi

    python3 "$make_groups_py" \
        --svd-file "$output_file" \
        --k-groups "$k_groups" \
        --output   "$grp_output_file"

    if [[ $? -ne 0 ]]; then
        echo "ERROR: make_block_groups.py failed"
        exit 1
    fi
    echo "Block-based group file written."
fi

echo "========================================================"
echo "Job finished at $(date)"
echo "========================================================"
