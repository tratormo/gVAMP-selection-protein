# Source this file to run the pipeline on a machine without SLURM:
#
#   source tools/local_slurm/activate.sh
#   bash pipeline/wrapper.sh <config.sh>
#
# It puts the sbatch and srun stand-ins of this folder first on PATH (see README.md here).
_gvamp_local_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case ":$PATH:" in
    *":${_gvamp_local_dir}:"*) ;;
    *) export PATH="${_gvamp_local_dir}:$PATH" ;;
esac
export GVAMP_LOCAL_STATE="${GVAMP_LOCAL_STATE:-${TMPDIR:-/tmp}/gvamp_local_slurm_$(id -u)}"
mkdir -p "$GVAMP_LOCAL_STATE"
unset _gvamp_local_dir
