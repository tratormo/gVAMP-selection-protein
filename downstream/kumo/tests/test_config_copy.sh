#!/bin/bash
# =============================================================================
# The GPU jobs of the Kumo stage read a copy of the config, stored in logs/. A config must therefore give the same
# settings wherever the file lies. This reads each config from its place and from a copy in a temporary folder and
# compares the two.
#
#   bash downstream/kumo/tests/test_config_copy.sh <kumo config.sh> [<kumo config.sh> ...]
# =============================================================================
set -uo pipefail
PIPELINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ $# -ge 1 ]] || { sed -n '3,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1; }
dump() {
    PIPELINE_DIR="$PIPELINE_DIR" bash -c '
        set +u
        source "$1" > /dev/null 2>&1
        for v in TAG RUN RUN_LOGS X1_FILE X1_LOG X1_BED PHEN_FILE SPLIT_IDS_PREFIX DATA_DIR RESULTS_DIR KUMO_VENV HF_HOME \
                 PYTHON_MODULE SLURM_PARTITION SLURM_GRES MODEL_SIZE; do echo "$v=${!v}"; done
        echo "PROTEINS=${PROTEINS[*]}"; echo "BED_PREFIXES=${BED_PREFIXES[*]}"; echo "COV_FILES=${COV_FILES[*]}"' _ "$1"
}
rc=0
for cfg in "$@"; do
    tmp=$(mktemp -d)
    cp "$cfg" "$tmp/config_copy.sh"
    if diff <(dump "$cfg") <(dump "$tmp/config_copy.sh") > "$tmp/diff.txt"; then
        echo "ok: $cfg gives the same settings from a copy"
    else
        echo "DIFFERENT: $cfg read from a copy (left: the file, right: the copy)"; sed 's/^/  /' "$tmp/diff.txt"; rc=1
    fi
    rm -rf "$tmp"
done
exit $rc
