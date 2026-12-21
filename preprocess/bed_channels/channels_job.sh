#!/bin/bash
#SBATCH --job-name=bed_channels
# =============================================================================
# Job script of preprocess/make_channels.sh: genotype-class coding of a PLINK set.
# Variables (passed with --export): ch_exe, ch_in, ch_out.
# =============================================================================
source "${GVAMP_SITE_ENV:?ERROR: GVAMP_SITE_ENV not set (preprocess/make_channels.sh sets it)}"
unset SLURM_EXPORT_ENV      # the job was submitted with --export=NONE; srun must pass the tools loaded above to the program
set -uo pipefail
echo "Job starting at $(date) on $(hostname)"
echo "input  = ${ch_in:?}"
echo "output = ${ch_out:?}"
echo "ntasks = ${SLURM_NTASKS:-1}"
srun -n "${SLURM_NTASKS:-1}" "${ch_exe:?}" "$ch_in" "$ch_out"
rc=$?
if [[ $rc -eq 132 ]]; then
    echo "ERROR: illegal instruction: the program was built for another processor type than this node's."
    echo "       Build the programs on the kind of node the jobs run on (README.md, 'Starting over')."
fi
if [[ $rc -ne 0 && $rc -ne 132 && -z "${SLURM_MPI_TYPE:-}" ]]; then
    echo "NOTE: if the lines above are an error of MPI or SLURM at start-up, srun may have to be told how MPI programs"
    echo "      are started on this cluster (SLURM_MPI_TYPE; docs/troubleshooting.md)."
fi
echo "Job finished at $(date) with exit code $rc"
exit $rc
