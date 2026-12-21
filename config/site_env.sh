# =============================================================================
# config/site_env.sh - optional: commands that load the tools inside a job.
#
# Leave this file as it is, and the jobs get the tools of the shell you submit from (config/README.md).
#
# Write commands below, and every job runs them first instead; the shell you submit from then does not matter.
# The tools a job needs are the ones of environment.yml: an MPI launcher, python (3.10 or newer) with the packages
# of requirements.txt, plink (1.9) and plink2. Examples:
#
#   source /path/to/miniforge3/etc/profile.d/conda.sh && conda activate gvamp-selection
#
#   module purge
#   module load gcc openmpi/4.1.6 boost eigen python plink plink2
#   source /path/to/venv/bin/activate                     # Python packages not in the modules (requirements.txt)
#
# If PLINK 1.9 and PLINK 2 are two versions of one module, loading the second removes the first. Keep both:
#
#   module load plink/<version of PLINK 2>
#   _plink2_dir="$(dirname "$(command -v plink2)")"
#   module load plink/<version of PLINK 1.9>
#   export PATH="$PATH:$_plink2_dir"
#
# If MPI programs need a launch setting that only your login shell has (config/README.md):
#
#   export SLURM_MPI_TYPE=pmi2
# =============================================================================
