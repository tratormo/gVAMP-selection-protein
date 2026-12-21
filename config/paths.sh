#!/bin/bash
# =============================================================================
# config/paths.sh - bash entry point for the path configuration.
#
#   source config/paths.sh                              # reads config/paths.env
#   GVAMP_PATHS=/my/paths.env source config/paths.sh    # reads another file
#
# The paths file holds the locations of your data and of the working folder (see config/paths.env).
# internal.env then adds the locations inside this repository (scripts, binaries). Everything is exported, so
# `sbatch --export=ALL` and child processes see it. Python scripts read the same two files through load_paths.py.
# =============================================================================

GVAMP_CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GVAMP_CONFIG_DIR
GVAMP_REPO_ROOT="$(cd "${GVAMP_CONFIG_DIR}/.." && pwd)"
export GVAMP_REPO_ROOT
GVAMP_PATHS="${GVAMP_PATHS:-${GVAMP_CONFIG_DIR}/paths.env}"
export GVAMP_PATHS
GVAMP_SITE_ENV="${GVAMP_SITE_ENV:-${GVAMP_CONFIG_DIR}/site_env.sh}"      # sourced by every job (see that file)
export GVAMP_SITE_ENV

if [[ ! -f "$GVAMP_PATHS" ]]; then
    echo "ERROR: paths file not found: ${GVAMP_PATHS}" >&2
    return 1 2>/dev/null || exit 1
fi

set -a
# shellcheck source=/dev/null
source "$GVAMP_PATHS"
# shellcheck source=/dev/null
source "${GVAMP_CONFIG_DIR}/internal.env"
set +a

for _v in BED_REDUCED BED_DENSE PHEN_FULL_DIR GTF_FILE STORAGE_DIR PROTEINS_FILE; do
    if [[ -z "${!_v:-}" || "${!_v}" == /path/to/* ]]; then
        echo "ERROR: ${_v} is not set in ${GVAMP_PATHS}" >&2
        unset _v
        return 1 2>/dev/null || exit 1
    fi
done
unset _v
