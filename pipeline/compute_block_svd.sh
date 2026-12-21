#!/bin/bash

#SBATCH --job-name=compute_block_svd
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1
# NOTE: --ntasks, --mem-per-cpu, --time, --output are set by the wrapper
#       at submission time via sbatch flags.
unset SLURM_EXPORT_ENV

source "${GVAMP_SITE_ENV:?ERROR: GVAMP_SITE_ENV not set (config/paths.sh sets it)}"   # tools: see config/site_env.sh

export UCX_NET_DEVICES=all
export OMP_NUM_THREADS=2
# Prevent OpenBLAS from spawning its own threads on top of OMP/MPI — we control
# parallelism via MPI ranks × OMP_NUM_THREADS explicitly.
export OPENBLAS_NUM_THREADS=${OMP_NUM_THREADS}

# =============================================================================
# Parameters from environment (all required)
# =============================================================================
binfile=${binfile:?"ERROR: binfile not set"}
bed_file=${bed_file:?"ERROR: bed_file not set"}
bim_file=${bim_file:?"ERROR: bim_file not set"}
N=${N:?"ERROR: N not set"}
Mt=${Mt:?"ERROR: Mt not set"}
block_size=${block_size:?"ERROR: block_size not set"}
output_file=${output_file:?"ERROR: output_file not set"}
ridge_eps=${ridge_eps:-1e-6}



# Auto-detect N and Mt from .fam/.bim if not provided (or set to 0).
fam_file="${bed_file%.bed}.fam"
N_from_fam=$(wc -l < "$fam_file" 2>/dev/null || echo 0)
Mt_from_bim=$(wc -l < "$bim_file" 2>/dev/null || echo 0)

if [[ -z "$N" || "$N" == "0" ]]; then
    N=$N_from_fam
    echo "Auto-detected N=$N from $fam_file"
elif [[ "$N" != "$N_from_fam" ]]; then
    echo "WARNING: passed N=$N but $fam_file has $N_from_fam rows; using passed value."
fi

if [[ -z "$Mt" || "$Mt" == "0" ]]; then
    Mt=$Mt_from_bim
    echo "Auto-detected Mt=$Mt from $bim_file"
elif [[ "$Mt" != "$Mt_from_bim" ]]; then
    echo "WARNING: passed Mt=$Mt but $bim_file has $Mt_from_bim rows; using passed value."
fi

if [[ "$N" -lt 1 || "$Mt" -lt 1 ]]; then
    echo "FATAL: cannot determine N or Mt (N=$N, Mt=$Mt)"
    exit 1
fi

# Dedicated log file (separate from SLURM job log).
svd_log="${output_file}.build.log"

echo "========================================================"
echo "Job starting at $(date)"
echo "========================================================"
echo "binfile     = $binfile"
echo "bed_file    = $bed_file"
echo "bim_file    = $bim_file"
echo "N           = $N"
echo "Mt          = $Mt"
echo "block_size  = $block_size"
echo "ridge_eps   = $ridge_eps"
echo "output_file = $output_file"
echo "svd_log     = $svd_log"
echo "ntasks      = $SLURM_NTASKS"
echo "--------------------------------------------------------"

# =============================================================================
# Sanity checks before launching
# =============================================================================
if [[ ! -f "$binfile" ]]; then
    echo "ERROR: binary not found: $binfile"
    exit 1
fi
if [[ ! -f "$bed_file" ]]; then
    echo "ERROR: bed file not found: $bed_file"
    exit 1
fi
if [[ ! -f "$bim_file" ]]; then
    echo "ERROR: bim file not found: $bim_file"
    exit 1
fi

# Cross-check Mt against the bim file
bim_lines=$(wc -l < "$bim_file")
if [[ "$bim_lines" -ne "$Mt" ]]; then
    echo "ERROR: Mt=$Mt does not match BIM line count ($bim_lines)"
    exit 1
fi

# Make sure the output directory exists
out_dir=$(dirname "$output_file")
mkdir -p "$out_dir"

# Output handling depends on regenerate flag:
#  - regenerate=1 (per-protein online SVD): delete any stale output and recompute
#  - regenerate=0 or unset (cached init SVD): error out, since the wrapper's
#    cache check should have prevented submission in the first place
regenerate=${regenerate:-0}

if [[ -f "$output_file" ]]; then
    if [[ "$regenerate" == "1" ]]; then
        echo "Removing existing output file (regenerate=1): $output_file"
        rm -f "$output_file"
    else
        echo "ERROR: output file already exists: $output_file"
        echo "       This script is in cache mode (regenerate=0). The wrapper's"
        echo "       skip-if-cached logic should have prevented this submission."
        echo "       Delete the file manually or set regenerate=1 to overwrite."
        exit 1
    fi
fi

# =============================================================================
# Run the preprocessor
# =============================================================================
export OMPI_MCA_io=romio321
srun -n ${SLURM_NTASKS} "$binfile" \
    --bed-file   "$bed_file" \
    --bim-file   "$bim_file" \
    --N          "$N" \
    --Mt         "$Mt" \
    --block-size "$block_size" \
    --ridge-eps  "$ridge_eps" \
    --output     "$output_file" \
    2>&1 | tee "$svd_log"

srun_rc=${PIPESTATUS[0]}
if [[ $srun_rc -ne 0 ]]; then
    echo "ERROR: compute_block_svd srun exited with code $srun_rc"
    exit $srun_rc
fi

# =============================================================================
# Verify the output file looks well-formed
# =============================================================================
if [[ ! -f "$output_file" ]]; then
    echo "ERROR: output file not produced: $output_file"
    exit 1
fi

file_size=$(stat -c%s "$output_file")
if [[ "$file_size" -lt 32 ]]; then
    echo "ERROR: output file too small ($file_size bytes) — corrupt?"
    exit 1
fi

# Parse and verify header via a standalone Python call
python3 <<PYEOF
import struct, sys
with open("$output_file", 'rb') as f:
    hdr = f.read(32)
magic, version, nb, bs = struct.unpack('<iiii', hdr[0:16])
total_mt, = struct.unpack('<q', hdr[16:24])
bed_n, reserved = struct.unpack('<ii', hdr[24:32])

expected_magic = 0x67534456
errors = []
if magic != expected_magic:
    errors.append(f"bad magic: got 0x{magic:08x}, expected 0x{expected_magic:08x}")
if total_mt != $Mt:
    errors.append(f"total_Mt mismatch: got {total_mt}, expected $Mt")
if bed_n != $N:
    errors.append(f"bed_n mismatch: got {bed_n}, expected $N")
if bs != $block_size:
    errors.append(f"block_size mismatch: got {bs}, expected $block_size")

if errors:
    for e in errors:
        print("ERROR:", e)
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
    echo "ERROR: output file header verification failed"
    exit 1
fi

file_size=$(stat -c%s "$output_file")
echo "  size       : $file_size bytes"
echo "  path       : $output_file"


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
