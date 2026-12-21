#!/bin/bash
# End-to-end test on fake data with RANDOM model weights (CPU, no GPU, no download, no SLURM needed).
# It runs the real prepare.sh / submit.sh / run_kumo.sbatch / summarize.py; `sbatch` is replaced by a
# local stand-in that runs each array task in sequence.
#   bash tests/test_pipeline.sh <scratch_dir> [venv]      (venv default: $KUMO_VENV from config.sh)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
T="$(mkdir -p "${1:?usage: bash tests/test_pipeline.sh <scratch_dir> [venv]}" && cd "$1" && pwd)"
VENV="${2:-}"
if [[ -z "$VENV" ]]; then PIPELINE_DIR="$HERE" source "$HERE/config.sh"; VENV="$KUMO_VENV"; fi
PY="$VENV/bin/python"
[[ -x "$PY" ]] || { echo "no python in venv $VENV"; exit 1; }
step() { echo; echo "##### $*"; }

step "0. shipped config.sh is a template: prepare.sh --check must stop and name the entries to fill in"
if out=$(bash "$HERE/prepare.sh" --check 2>&1); then echo "$out"; echo "FAIL: expected an error"; exit 1; fi
echo "$out" | tail -1
echo "$out" | grep -q "replace FILL_ME" || { echo "FAIL"; exit 1; }; echo "OK"

step "1. fake data"
rm -rf "$T/fake" "$T/run"
"$PY" "$HERE/tests/make_fake_data.py" --out "$T/fake"

write_config() {  # $1 = config path, $2 = TAG, $3 = split prefix, $4 = split suffix, $5.. = BED prefixes
    local cfg=$1 tag=$2 split=$3 suffix=$4; shift 4
    cat >"$cfg" <<EOF
PROTEINS=(psca lilra3 zp3)
TAG=$tag
BED_PREFIXES=($*)
PHEN_FILE=$T/fake/phen/{protein}.phen
SELECTION_FILE=$T/fake/selection/{protein}.txt
SPLIT_IDS_PREFIX=$split
SPLIT_SUFFIX=$suffix
MAX_COLUMNS=100
REGION_PAD_BP=0
CONTEXT=train+val
MODEL_SIZE=small
NUM_ESTIMATORS=2
QUERY_BATCH=150
PYTHON_MODULE=""
KUMO_VENV=$VENV
HF_HOME=$T/run/hf_cache
TORCH_INDEX_URL=""
DATA_DIR=$T/run/data
RESULTS_DIR=$T/run/results
SLURM_PARTITION=gpu
SLURM_GRES=gpu:1
SLURM_TIME=02:00:00
SLURM_MEM=64G
SLURM_CPUS=8
SLURM_EXTRA="--account=testacct"
EOF
}
mkdir -p "$T/run"
write_config "$T/run/config_onehot.sh" onehot "$T/fake/split/seed1" .ids "$T/fake/onehot_a" "$T/fake/onehot_b"
write_config "$T/run/config_plain.sh" plain "$T/fake/split/{protein}_run" .phen "$T/fake/plain"
echo "COV_FILES=($T/fake/cov/cov_all_seed1_train.cov $T/fake/cov/cov_all_seed1_val.cov $T/fake/cov/cov_all_seed1_test.cov)" \
    >>"$T/run/config_plain.sh"

step "2. prepare.sh --check and prepare.sh (one-hot BED split over two files)"
KUMO_CONFIG="$T/run/config_onehot.sh" bash "$HERE/prepare.sh" --check
KUMO_CONFIG="$T/run/config_onehot.sh" bash "$HERE/prepare.sh" 2>&1 | grep -E "===|selection|columns:|split |cap|not found|done in|ERROR"

step "3. verify against ground truth"
"$PY" "$HERE/tests/verify_dataset.py" "$T/fake" "$T/run/data/psca_onehot" onehot psca
"$PY" "$HERE/tests/verify_dataset.py" "$T/fake" "$T/run/data/lilra3_onehot" onehot lilra3
"$PY" "$HERE/tests/verify_dataset.py" "$T/fake" "$T/run/data/zp3_onehot" onehot zp3

step "4. plain (non one-hot) BED; split from per-protein .phen files; region table"
KUMO_CONFIG="$T/run/config_plain.sh" bash "$HERE/prepare.sh" 2>&1 | grep -E "===|columns:|ERROR"
"$PY" "$HERE/tests/verify_dataset.py" "$T/fake" "$T/run/data/psca_plain" plain psca
"$PY" "$HERE/tests/verify_dataset.py" "$T/fake" "$T/run/data/zp3_plain" plain zp3
echo "--- region log of zp3_plain:"
grep -A9 "selection (regions)" "$T/run/data/zp3_plain/prepare.log" | cut -c33-
grep -q "equals the file's n_snps: 5 / 5" "$T/run/data/zp3_plain/prepare.log" || { echo "FAIL: counts"; exit 1; }
echo "OK: counts match the table's n_snps for all 5 used regions"
echo "--- --region-pad 1000 widens gene rows only (GENEA j105-110 -> j104-111 = 8; intergenic unchanged):"
"$PY" "$HERE/prepare_data.py" --name zp3_pad --bed "$T/fake/plain" --phen "$T/fake/phen/zp3.phen" \
    --selection "$T/fake/selection/zp3.txt" --train-ids "$T/fake/split/seed1_train.ids" --test-ids "$T/fake/split/seed1_test.ids" \
    --region-pad 1000 --out-dir "$T/run/data" >/dev/null
head -4 "$T/run/data/zp3_pad/selection.tsv"
awk -F'\t' 'NR==2 && $5==8 {ok++} NR==3 && $5==19 {ok++} END {exit !(ok==2)}' "$T/run/data/zp3_pad/selection.tsv" || { echo "FAIL: pad"; exit 1; }
echo "OK"

step "4b. select on the sparse ('880k') BED with cap 40, read columns from the dense ('8M') BED"
# sparse counts per region: 2, 6, 1 new, 17, 6 -> 32; rank 6 (+34) would exceed 40 -> same 5 regions as before,
# but the dense BED gives 95 columns (~3x)
sed -e 's/^PROTEINS=.*/PROTEINS=(zp3)/' -e 's/^TAG=.*/TAG=sel/' "$T/run/config_plain.sh" >"$T/run/config_sel.sh"
printf 'SELECT_BED=%s\nSELECT_MAX_SNPS=40\nMAX_COLUMNS=100\n' "$T/fake/sparse" >>"$T/run/config_sel.sh"
KUMO_CONFIG="$T/run/config_sel.sh" bash "$HERE/prepare.sh" 2>&1 | grep -E "all input|selection BED|data BED|columns:|ERROR" | cut -c1-200
"$PY" "$HERE/tests/verify_dataset.py" "$T/fake" "$T/run/data/zp3_sel" plain zp3
grep -A9 "selection (regions)" "$T/run/data/zp3_sel/prepare.log" | cut -c33-
grep -q "as many rows as the selection BED" "$T/run/data/zp3_sel/prepare.log" || { echo "FAIL: ratio line"; exit 1; }
echo "--- MAX_COLUMNS=90 < 95 columns must stop with an error"
sed -i 's/^MAX_COLUMNS=100$/MAX_COLUMNS=90/' "$T/run/config_sel.sh"
if out=$(KUMO_CONFIG="$T/run/config_sel.sh" bash "$HERE/prepare.sh" --overwrite 2>&1); then echo "FAIL: no error"; exit 1; fi
echo "$out" | grep -o "ERROR: 95 columns .*" | sed -n '1,1p' | cut -c1-160
echo "$out" | grep -q "exceed MAX_COLUMNS=90" || { echo "FAIL: message"; exit 1; }
echo "OK"

step "4c. covariates: per-split standardized one-hot blocks found and folded into categorical columns"
grep -E "covariates:|numerical covariates|standardized separately|COV_MODE=columns" "$T/run/data/zp3_plain/prepare.log" | cut -c33-220
"$PY" - "$T/fake" "$T/run/data/zp3_plain" "$HERE" <<'EOF2'
import json, sys, numpy as np
fake, ds, here = sys.argv[1:4]
sys.path.insert(0, here)
from run_kumo import block_codes
t = np.load(f"{fake}/truth.npz"); m = json.load(open(f"{ds}/meta.json"))["covariates"]
assert m["numerical"] == [0, 1, 13, 14, 15, 16], m["numerical"]
assert m["blocks"] == [[2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12]], m["blocks"]
d = np.load(f"{ds}/dataset.npz")
row = {i: k for k, i in enumerate(t["iids"])}
for s in ("train", "val", "test"):
    iids = [l.split()[1] for l in list(open(f"{ds}/ids_{s}.tsv"))[1:]]
    r = [row[i] for i in iids]
    codes = block_codes(d[f"C_{s}"], m["blocks"])
    assert (codes[:, 0] == t["centre"][r] + 1).all() and (codes[:, 1] == t["batch"][r]).all(), s
    assert np.allclose(np.corrcoef(d[f"C_{s}"][:, 0], t["Craw"][r, 0])[0, 1], 1), "age column"
print("OK: numerical = age, sex, 4 PCs; centre (6 columns -> 7 levels) and batch (5 columns, reference dropped -> 6 levels)"
      " recovered exactly in every split")
EOF2

step "4d. COV_MODE columns / residualize / none on zp3_plain (95 SNPs; CPU, random weights)"
run() { "$PY" "$HERE/run_kumo.py" --data "$T/run/data/zp3_plain" --results-dir "$T/run/results" --device cpu --no-pretrained \
    --size small --num-estimators 1 --bootstrap 0 --overwrite "$@"; }
if out=$(run --run-name cols100 --cov-mode columns --max-columns 100 2>&1); then echo "FAIL: no column error"; exit 1; fi
echo "$out" | grep -o "ERROR: the model would see.*" | cut -c1-120
for mode in columns residualize none; do
    run --run-name "cov_$mode" --cov-mode "$mode" --max-columns 200 2>&1 \
        | grep -E "model columns|covariates-only ridge|ridge baseline|residualize:|test .* (ridge|ridge_cov_only|kumo_mean) " | cut -c33-175
    [[ -s "$T/run/results/zp3_plain/cov_$mode/pred_test.tsv" ]] || { echo "FAIL: $mode"; exit 1; }
done
head -1 "$T/run/results/zp3_plain/cov_residualize/pred_test.tsv"
head -1 "$T/run/results/zp3_plain/cov_residualize/pred_test.tsv" | grep -q pred_cov_only || { echo "FAIL: pred_cov_only"; exit 1; }
echo "OK"

step "5. reruns: unchanged config -> skipped; changed setting with the same TAG -> prepare.sh and submit.sh refuse"
out=$(KUMO_CONFIG="$T/run/config_onehot.sh" bash "$HERE/prepare.sh" 2>&1) || { echo "$out"; echo "FAIL: rerun"; exit 1; }
echo "$out" | tail -4
echo "$out" | grep -q "all datasets are up to date" || { echo "FAIL: not skipped"; exit 1; }
sed 's/^MAX_COLUMNS=100$/MAX_COLUMNS=99/' "$T/run/config_onehot.sh" >"$T/run/config_changed.sh"
if out=$(KUMO_CONFIG="$T/run/config_changed.sh" bash "$HERE/prepare.sh" 2>&1); then echo "FAIL: prepare accepted stale"; exit 1; fi
echo "$out" | grep -E "was built with other settings|dataset:|config: |ERROR" | sed -n '1,5p'
if out=$(KUMO_CONFIG="$T/run/config_changed.sh" bash "$HERE/submit.sh" 2>&1); then echo "FAIL: submit accepted stale"; exit 1; fi
echo "$out" | grep -E "does not match|ERROR" | sed -n '1,2p'
echo "$out" | grep -q "does not match config.sh" || { echo "FAIL: submit message"; exit 1; }
echo "OK"

step "6. submit.sh through a local sbatch stand-in (CPU, random weights)"
mkdir -p "$T/run/bin"
cat >"$T/run/bin/sbatch" <<'EOF'
#!/bin/bash
# local stand-in for sbatch: logs the arguments, then runs each array task in sequence
echo "$*" >"$FAKE_SBATCH_LOG"
array="" out="" err="" script="" args=() wrap=""
while (($#)); do
    case "$1" in
        --array=*) array=${1#--array=} ;;
        --wrap=*) wrap=${1#--wrap=} ;;
        --output=*) out=${1#--output=} ;;
        --error=*) err=${1#--error=} ;;
        --export=*) eval "export ${1#--export=ALL,}" ;;
        --*) ;;
        *) script=$1; shift; args=("$@"); break ;;
    esac
    shift
done
cnt="$FAKE_SBATCH_LOG.calls.${FAKE_JOB:-4242}"   # several calls with one FAKE_JOB (a split array): consecutive ids
k=$(cat "$cnt" 2>/dev/null || echo 0)
echo $((k + 1)) >"$cnt"
job=$(( ${FAKE_JOB:-4242} + k ))
array=${array%%\%*}
if [[ -n "$wrap" ]]; then   # sbatch --wrap: a CPU job (run_all.sh stages, prepare parts); its failure is only logged
    script=$(mktemp "${FAKE_SBATCH_LOG}.wrap.XXXXXX"); printf '#!/bin/bash\n%s\n' "$wrap" >"$script"; args=()
fi
[[ -n "$err" ]] || err=$out
idx=()
if [[ -z "$array" ]]; then idx=(-1); fi
IFS=, read -r -a parts <<<"$array"
for part in "${parts[@]}"; do
    for ((i=${part%-*}; i<=${part#*-}; i++)); do idx+=("$i"); done
done
for i in "${idx[@]}"; do
    o=${out//%A/$job}; o=${o//%a/$i}; o=${o//%j/$job}; e=${err//%A/$job}; e=${e//%a/$i}; e=${e//%j/$job}
    if ((i < 0)); then
        (unset SLURM_ARRAY_TASK_ID SLURM_ARRAY_JOB_ID; SLURM_SUBMIT_DIR="$PWD" SLURM_JOB_ID=$job bash "$script" "${args[@]}") \
            >"$o" 2>>"$e" || echo "job $job failed, see $e" >&2
    elif [[ -n "$wrap" ]]; then
        SLURM_SUBMIT_DIR="$PWD" SLURM_ARRAY_JOB_ID=$job SLURM_JOB_ID=$((job + i)) SLURM_ARRAY_TASK_ID=$i \
            bash "$script" >"$o" 2>>"$e" || echo "task $i failed, see $e" >&2
    else
        SLURM_SUBMIT_DIR="$PWD" SLURM_ARRAY_JOB_ID=$job SLURM_JOB_ID=$((job + i)) SLURM_ARRAY_TASK_ID=$i \
            bash "$script" "${args[@]}" >"$o" 2>"$e" || { echo "task $i failed, see $e" >&2; exit 1; }
    fi
done
echo "$job;fakecluster"
EOF
chmod +x "$T/run/bin/sbatch"
export FAKE_SBATCH_LOG="$T/run/sbatch_args.txt"
sub_out=$(PATH="$T/run/bin:$PATH" KUMO_CONFIG="$T/run/config_onehot.sh" \
    bash "$HERE/submit.sh" --device cpu --no-pretrained --bootstrap 200)
echo "$sub_out"
snapshot=$(echo "$sub_out" | sed -n 's/^config used by these jobs: //p')
echo "sbatch was called with: $(cat "$FAKE_SBATCH_LOG")"
for i in 0 1 2; do grep -E "context =|fit \(|predict test|kumo_mean|ridge  |done in" "$HERE/logs/kumo_4242_$i.out" | cut -c23-160; done

step "7. outputs"
find "$T/run/results" -type f | sort | sed "s|$T/run/||"
f=$(ls "$T"/run/results/psca_onehot/*/pred_test.tsv)
head -3 "$f" | cut -c1-150
echo "rows: $(($(wc -l <"$f") - 1)) (expected = test people with genotype + phenotype)"
"$PY" "$HERE/summarize.py" --results-dir "$T/run/results" --job 4242

step "8. batch invariance of predictions"
"$PY" "$HERE/tests/check_batch_invariance.py" "$T/run/data/psca_onehot"

step "9. more than 500 columns: own 500 columns per member (age/sex-like covariates in all), members run in groups (CPU, random weights)"
"$PY" - "$T/run/data/wide600" <<'EOF'
import json, sys, pathlib, numpy as np
d = pathlib.Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0); p = 600
G = rng.binomial(2, 0.3, size=(950, p)).astype(np.float32)
y = (G[:, :20].sum(1) - G[:, :20].sum(1).mean() + rng.normal(0, 2, 950)).astype(np.float32)
parts = dict(train=slice(0, 700), val=slice(700, 800), test=slice(800, 950))
C = np.column_stack([rng.normal(58, 8, 950), rng.integers(0, 2, 950)]).astype(np.float32)   # "age", "sex"
y = (y + 0.05 * (C[:, 0] - 58)).astype(np.float32)
np.savez(d / "dataset.npz", **{f"{k}_{s}": v[sl] for s, sl in parts.items() for k, v in (("X", G), ("y", y), ("C", C))})
for s, sl in parts.items():
    (d / f"ids_{s}.tsv").write_text("FID\tIID\n" + "".join(f"{i}\t{i}\n" for i in range(sl.start, sl.stop)))
cols = [dict(id=f"rs{j}", chr="1", pos=1000 + j, entry=f"x1 rank {(j * 7) % p + 1} (score 1)") for j in range(p)]
(d / "columns.tsv").write_text("col\tvariant\n" + "".join(f"{j}\trs{j}\n" for j in range(p)))
(d / "meta.json").write_text(json.dumps(dict(name="wide600", columns=cols, covariates=dict(
    files=[], names=["c_age", "c_sex"], numerical=[0, 1], blocks=[], n_model_columns=2))))
EOF
"$PY" "$HERE/run_kumo.py" --data "$T/run/data/wide600" --results-dir "$T/run/results" --device cpu --no-pretrained \
    --size small --num-estimators 6 --members-per-fit 4 --bootstrap 0 --run-name wide --cov-mode columns \
    --keep-covariates c_age c_sex --keep-top-snps 10 --no-baseline 2>&1 \
    | grep -E "columns > 500|keep-top|group|members [0-9]|done in|Error|ERROR" | cut -c23-230
grep -q "always including cov_c_age, cov_c_sex and the top 10 SNPs" "$T/run/results/wide600/wide/run.log" \
    && grep -q "members 5-6 of 6" "$T/run/results/wide600/wide/run.log" \
    && [[ -s "$T/run/results/wide600/wide/pred_test.tsv" ]] || { echo "FAIL: wide run"; exit 1; }
if out=$("$PY" "$HERE/run_kumo.py" --data "$T/run/data/wide600" --results-dir "$T/run/results" --device cpu --no-pretrained \
    --size small --num-estimators 1 --bootstrap 0 --run-name wide_bad --cov-mode columns --keep-covariates age 2>&1); then
    echo "FAIL: unknown covariate accepted"; exit 1; fi
echo "$out" | grep -o "ERROR: --keep-covariates.*" | cut -c1-120
if out=$("$PY" "$HERE/run_kumo.py" --data "$T/run/data/psca_onehot" --results-dir "$T/run/results" --device cpu --no-pretrained \
    --size small --num-estimators 1 --bootstrap 0 --run-name top_bad --keep-top-snps 5 2>&1); then
    echo "FAIL: --keep-top-snps accepted on a region-selected dataset"; exit 1; fi
echo "$out" | grep -o "ERROR: --keep-top-snps.*" | cut -c1-120
"$PY" - "$HERE" <<'PYEOF'
import sys, torch, numpy as np
sys.path.insert(0, sys.argv[1])
import sdm
from sdm import Stype
from sdm.processing.execution import RecipeExecution
from run_kumo import kumo_recipe, member_subsets, trimmed_mean, auto_estimators
# (a) wide table: 4094 SNP-like + 2 kept numerical covariates + 1 categorical covariate, 67 members
names = [f"{j:04d}_rs{j}" for j in range(4094)] + ["cov_age", "cov_sex1"]
keep = ["cov_age", "cov_sex1"]
g = torch.Generator().manual_seed(0)
x = sdm.TableTensor(columns={Stype.numerical: names, Stype.categorical: ["covcat1"]},
                    numerical=torch.randn(64, len(names), generator=g),
                    categorical=sdm.CategoricalTensor(code=torch.randint(0, 3, (64, 1), generator=g, dtype=torch.int32),
                                                      categories=(torch.arange(3),)))
y = sdm.TableTensor(columns={Stype.numerical: ["y"]}, numerical=torch.randn(64, 1, generator=g))
free = [c for c in names if c not in keep]
subsets = member_subsets(free, keep, 67, 500 - 2 - 1, seed=0)
assert all(len(m) == len(set(m)) == 499 for m in subsets), "a member got a column twice"
cover = np.bincount([free.index(c) for m in subsets for c in m[2:]], minlength=len(free))
print(f"67 members x 497 free slots over {len(free)} columns: each column in {cover.min()}-{cover.max()} members "
      f"(mean {cover.mean():.2f})")
assert cover.max() - cover.min() <= 2 and cover.min() >= 7
ctx = RecipeExecution(kumo_recipe(subsets[:16], keep)).fit_transform(x=x, y=y, related_tables=None, num_members=16,
                                                                     generator=torch.Generator().manual_seed(1))
cols = [c.x.columns[Stype.numerical] for c in ctx]
assert all(len(c) == 500 and {"cov_age", "cov_sex1", "covcat1"} <= set(c) for c in cols)
assert all(set(c) - {"covcat1"} == set(m) for c, m in zip(cols, subsets[:16])), "member columns differ from the plan"
print("16 members through Kumo's recipe: 500 columns each = the planned subset + the categorical; age, sex in all")
# (b) one group: our trimmed mean of the members == Kumo's own output (AverageEstimators(trim_fraction=0.2))
model = sdm.models.KumoTabular(task="regression", size="small", pretrained=False, device="cpu").eval()
xs = sdm.TableTensor(columns={Stype.numerical: names[:30]}, numerical=x.numerical[:, :30])
xq = sdm.TableTensor(columns={Stype.numerical: names[:30]}, numerical=torch.randn(20, 30, generator=g))
model.fit(x=xs, y=y, num_estimators=8, generator=torch.Generator().manual_seed(3))
ref = model.predict(xq).numerical.float().numpy()
model.fit(x=xs, y=y, num_estimators=8, recipe=kumo_recipe(), generator=torch.Generator().manual_seed(3))
per_member = model.predict(xq).numerical.float().numpy()
assert per_member.shape == (8, 20, 999), per_member.shape
diff = float(np.abs(trimmed_mean(per_member) - ref).max())
print(f"8 members: trimmed mean of the member outputs vs Kumo's default output: max |diff| {diff:.2e}")
assert diff < 1e-5
assert auto_estimators(300, 2) == 8 and auto_estimators(1050, 2) == 17 and auto_estimators(4122, 2) == 67
print("OK: balanced own 500 columns per member, kept + categorical in all; same ensemble average as Kumo; auto estimators 8 / 17 / 67")
PYEOF
echo "OK"

fake_submit() {  # $1 = config, $2 = job id
    local out
    out=$(PATH="$T/run/bin:$PATH" FAKE_JOB=$2 KUMO_CONFIG="$1" bash "$HERE/submit.sh" --device cpu --no-pretrained --bootstrap 100)
    echo "$out" | grep -E "submitted|task "
    snapshots+=("$(echo "$out" | sed -n 's/^config used by these jobs: //p')")
}
snapshots=("$snapshot")

step "10. several seeds: SEEDS=(1 2); split, gVAMP run (region table) and covariates per seed"
write_config "$T/run/config_seeds.sh" multi "$T/fake/global/{seed}/fake/seed{seed}" .ids "$T/fake/plain"
cat >>"$T/run/config_seeds.sh" <<EOF
PROTEINS=(zp3 psca)
SEEDS=(1 2)
RUN=$T/fake/runs/run_seed{seed}_data
SELECTION_FILE=\$RUN/{protein}/intermediates/sel.tsv
COV_FILES=($T/fake/cov/cov_all_seed{seed}_train.cov $T/fake/cov/cov_all_seed{seed}_val.cov $T/fake/cov/cov_all_seed{seed}_test.cov)
SELECT_MAX_SNPS=100
MAX_COLUMNS=200
EOF
KUMO_CONFIG="$T/run/config_seeds.sh" bash "$HERE/prepare.sh" --check | sed "s|$T|T|g"
KUMO_CONFIG="$T/run/config_seeds.sh" bash "$HERE/prepare.sh" 2>&1 | grep -E "===|protein |columns:|ERROR" | cut -c1-140
check_seed_datasets() {  # verify split membership per seed, recorded protein/seed, and X = genotypes of the listed rows
"$PY" - "$T/fake" "$T/run/data" "$@" <<'EOF2'
import json, sys, numpy as np
fake, data, tag, mode = sys.argv[1:5]
t = np.load(f"{fake}/truth.npz"); row = {i: k for k, i in enumerate(t["iids"])}
for name in sys.argv[5:]:
    prot, seed = name.rsplit("_seed", 1)[0].split("_")[0], name.rsplit("_seed", 1)[1]
    ds = f"{data}/{name}"; m = json.load(open(f"{ds}/meta.json")); d = np.load(f"{ds}/dataset.npz")
    assert (m["protein"], m["split_seed"]) == (prot, seed), (m["protein"], m["split_seed"])
    phen = {l.split()[1] for l in list(open(f"{fake}/phen/{prot}.phen"))[1:] if l.split()[2] != "NA"}
    bim_rows = [int(l.split("\t")[7]) for l in list(open(f"{ds}/columns.tsv"))[1:]]
    for s in ("train", "val", "test"):
        want = [l.split()[1] for l in open(f"{fake}/global/{seed}/fake/seed{seed}_{s}.ids")]
        got = [l.split()[1] for l in list(open(f"{ds}/ids_{s}.tsv"))[1:]]
        assert got == [i for i in want if i in phen], f"{name} {s}: people differ from seed {seed}'s split"
        assert np.array_equal(d[f"X_{s}"], t["Gp"][[row[i] for i in got]][:, bim_rows], equal_nan=True), f"{name} {s}: X"
    extra = ""
    if mode == "effects":
        x = t[f"x1_{prot}_s{seed}"]
        nz = np.flatnonzero(x != 0); top = nz[np.argsort(-np.abs(x[nz]), kind="stable")][:m["selection"]["n_taken"]]
        assert bim_rows == sorted(top.tolist()), f"{name}: not the top |x1| of the best iteration"
        it = m["selection"]["gvamp"]["iteration"]
        assert it == {"1": 3, "2": 2}[seed], it
        extra = f", top {len(top)} |x1| of iteration {it}"
    print(f"OK {name}: seed {seed} split ({sum(len(d[f'y_{s}']) for s in ('train','val','test'))} people), {len(bim_rows)} SNP columns{extra}")
EOF2
}
check_seed_datasets multi regions zp3_multi_seed1 zp3_multi_seed2 psca_multi_seed1 psca_multi_seed2
fake_submit "$T/run/config_seeds.sh" 5151
"$PY" "$HERE/summarize.py" --results-dir "$T/run/results" --job 5151 | cut -c1-150
head -1 "$T/run/results/summary_job5151.tsv" | cut -c1-120
cut -f1-9 "$T/run/results/summary_job5151_proteins.tsv"
[[ $(wc -l <"$T/run/results/summary_job5151.tsv") -eq 5 ]] || { echo "FAIL: per-run rows"; exit 1; }
awk -F'\t' 'NR>1 {n++; if ($4 != 2) bad++} END {exit !(n == 3 && !bad)}' "$T/run/results/summary_job5151_proteins.tsv" \
    || { echo "FAIL: per-protein rows (2 proteins + ALL, 2 seeds each)"; exit 1; }
[[ -s "$T/run/results/summary_job5151.png" ]] || { echo "FAIL: no plot"; exit 1; }
"$PY" - "$T/run/results" <<'EOF2'
import csv, statistics as st, sys
r = sys.argv[1]
runs = list(csv.DictReader(open(f"{r}/summary_job5151.tsv"), delimiter="\t"))
prot = {x["protein"]: x for x in csv.DictReader(open(f"{r}/summary_job5151_proteins.tsv"), delimiter="\t")}
for p in ("zp3", "psca"):
    v = [float(x["r2_kumo"]) for x in runs if x["protein"] == p]
    assert abs(st.mean(v) - float(prot[p]["r2_kumo_mean"])) < 1e-5 and abs(st.stdev(v) - float(prot[p]["r2_kumo_sd"])) < 1e-5
per_seed = [st.mean(float(x["r2_kumo"]) for x in runs if x["seed"] == s) for s in ("1", "2")]
assert abs(st.mean(per_seed) - float(prot["ALL"]["r2_kumo_mean"])) < 1e-5 and abs(st.stdev(per_seed) - float(prot["ALL"]["r2_kumo_sd"])) < 1e-5
print("OK: per-protein mean/sd over seeds and the ALL row (mean over proteins, sd over seeds of the per-seed average) recomputed")
EOF2

step "10b. a listed seed without data -> error that names the complete and incomplete seeds"
sed 's/^SEEDS=(1 2)$/SEEDS=(1 2 3)/' "$T/run/config_seeds.sh" >"$T/run/config_seed3.sh"
if out=$(KUMO_CONFIG="$T/run/config_seed3.sh" bash "$HERE/prepare.sh" --check 2>&1); then echo "FAIL: no error"; exit 1; fi
echo "$out" | tail -3 | sed "s|$T|T|g"
echo "$out" | grep -q "seeds with all inputs: 1 2 | seeds with missing inputs: 3" || { echo "FAIL: message"; exit 1; }
echo "--- SEEDS set but the split path has no {seed}; or the region table has no {seed} (leakage)"
sed "s|^SPLIT_IDS_PREFIX=.*|SPLIT_IDS_PREFIX=$T/fake/split/seed1|" "$T/run/config_seeds.sh" >"$T/run/config_bad.sh"
if out=$(KUMO_CONFIG="$T/run/config_bad.sh" bash "$HERE/prepare.sh" --check 2>&1); then echo "FAIL"; exit 1; fi
echo "$out" | tail -1
sed "s|^SELECTION_FILE=.*|SELECTION_FILE=$T/fake/runs/run_seed1_data/{protein}/intermediates/sel.tsv|" "$T/run/config_seeds.sh" >"$T/run/config_bad.sh"
if out=$(KUMO_CONFIG="$T/run/config_bad.sh" bash "$HERE/prepare.sh" --check 2>&1); then echo "FAIL"; exit 1; fi
echo "$out" | tail -1 | cut -c1-150
echo "$out" | grep -q "SAME seed" || { echo "FAIL: leakage message"; exit 1; }
echo "OK"

step "11. SELECTION_MODE=effects: largest |x1| of the gVAMP iterate at the best-validation iteration of each seed's log"
write_config "$T/run/config_eff.sh" eff "$T/fake/global/{seed}/fake/seed{seed}" .ids "$T/fake/plain"
cat >>"$T/run/config_eff.sh" <<EOF
PROTEINS=(zp3 lilra3)
SEEDS=(1 2)
RUN=$T/fake/runs/run_seed{seed}_data
SELECTION_MODE=effects
X1_FILE=\$RUN/{protein}/init_est/x1_hat_fake_it_{iter}.bin
X1_LOG=\${RUN%_data}_logs/{protein}/x1_hat_fake_gvamp_output.log
SELECT_MAX_SNPS=25
EOF
KUMO_CONFIG="$T/run/config_eff.sh" bash "$HERE/prepare.sh" 2>&1 | grep -E "all input|===|gVAMP log|the [0-9]+ taken|chromosomes|ERROR" \
    | sed "s|$T|T|g" | cut -c1-175
check_seed_datasets eff effects zp3_eff_seed1 zp3_eff_seed2 lilra3_eff_seed1 lilra3_eff_seed2
head -4 "$T/run/data/zp3_eff_seed2/selection.tsv"
fake_submit "$T/run/config_eff.sh" 6161
"$PY" "$HERE/summarize.py" --results-dir "$T/run/results" --job 6161 --no-plot | grep -A4 "^protein"
grep -q "effects" "$T/run/results/summary_job6161.tsv" || { echo "FAIL: selection column"; exit 1; }
echo "--- effects with a BED of another size (one-hot, 900 rows) -> error"
sed "s|^BED_PREFIXES=.*|BED_PREFIXES=($T/fake/onehot_a $T/fake/onehot_b)|; s/^TAG=.*/TAG=effoh/" "$T/run/config_eff.sh" >"$T/run/config_bad.sh"
if out=$(KUMO_CONFIG="$T/run/config_bad.sh" bash "$HERE/prepare.sh" 2>&1); then echo "FAIL"; exit 1; fi
echo "$out" | grep -o "ERROR: .*" | sed -n '1,1p' | sed "s|$T|T|g" | cut -c1-200
echo "$out" | grep -q "belongs to another BED" || { echo "FAIL: message"; exit 1; }
echo "--- X1_LOG set but X1_FILE without {iter} -> error"
sed 's|_it_{iter}.bin|_it_1.bin|' "$T/run/config_eff.sh" >"$T/run/config_bad.sh"
if out=$(KUMO_CONFIG="$T/run/config_bad.sh" bash "$HERE/prepare.sh" --check 2>&1); then echo "FAIL"; exit 1; fi
echo "$out" | tail -1
echo "OK"

step "12. sweep over SNP caps with the |x1| of a large run on split one-hot BEDs (BED path per protein+seed, {est} from the best log)"
write_config "$T/run/config_sweep.sh" sweep "$T/fake/global/{seed}/fake/seed{seed}" .ids "$T/fake/plain"
cat >>"$T/run/config_sweep.sh" <<EOF
PROTEINS=(zp3 lilra3)
SEEDS=(1 2)
RUN8=$T/fake/runs/run8_seed{seed}_data
SELECTION_MODE=effects
X1_FILE=\$RUN8/{protein}/iterates/{est}_it_{iter}.bin
X1_LOG=\${RUN8%_data}_logs/{protein}/*mapped*_gvamp_output.log
BED_PREFIXES=(\$RUN8/{protein}/intermediates/fake_mapped_train \$RUN8/{protein}/intermediates/fake_mapped_val \$RUN8/{protein}/intermediates/fake_mapped_test)
SELECT_MAX_SNPS=(10 30)
MAX_COLUMNS=100
COV_MODE=residualize
COV_FILES=($T/fake/cov/cov_all_seed{seed}_train.cov $T/fake/cov/cov_all_seed{seed}_val.cov $T/fake/cov/cov_all_seed{seed}_test.cov)
NUM_ESTIMATORS=1
EOF
KUMO_CONFIG="$T/run/config_sweep.sh" bash "$HERE/prepare.sh" --check | sed "s|$T|T|g" | sed -n '1,4p'
KUMO_CONFIG="$T/run/config_sweep.sh" bash "$HERE/prepare.sh" 2>&1 | grep -E "^===|gVAMP runs match|val R2 .* iteration|x1: /|ERROR" \
    | sed "s|$T|T|g" | cut -c1-150 | sed -n '1,12p'
"$PY" - "$T/fake" "$T/run/data" <<'EOF2'
import json, sys, numpy as np
fake, data = sys.argv[1:3]
t = np.load(f"{fake}/truth.npz"); row = {i: k for k, i in enumerate(t["iids"])}
G = t["G"]
onehot = np.stack([(G == k).astype(np.float32) for k in range(3)], axis=2).reshape(len(G), -1)
for prot in ("zp3", "lilra3"):
    for n in (10, 30):
        for seed in ("1", "2"):
            ds = f"{data}/{prot}_sweep_n{n}_seed{seed}"
            m = json.load(open(f"{ds}/meta.json")); d = np.load(f"{ds}/dataset.npz")
            g = m["selection"]["gvamp"]
            assert g["est"] == "x1_hat_fake_mapped_prB" and g["iteration"] == 3, g
            assert len(g["candidates"]) == 2, "the init log must not match X1_LOG"
            x = t[f"x1L_{prot}_s{seed}"]
            score = np.sqrt((x.reshape(-1, 3) ** 2).sum(1))           # one SNP = its 3 one-hot rows
            nz = np.flatnonzero(score > 0); top = nz[np.argsort(-score[nz], kind="stable")][:n]
            top = sorted(3 * int(sn) + k for sn in top for k in range(3))
            rows = [int(l.split("\t")[7]) for l in list(open(f"{ds}/columns.tsv"))[1:]]
            assert rows == top, f"{ds}: not the 3 rows of each of the top-{n} SNPs of prB iteration 3"
            for s in ("train", "val", "test"):
                iids = [l.split()[1] for l in list(open(f"{ds}/ids_{s}.tsv"))[1:]]
                want = [l.split()[1] for l in open(f"{fake}/global/{seed}/fake/seed{seed}_{s}.ids")]
                assert set(iids) <= set(want) and len(iids) >= len(want) - 15, f"{ds} {s}: people"
                assert np.array_equal(d[f"X_{s}"].astype(np.float32), onehot[[row[i] for i in iids]][:, [300 + r for r in rows]]), f"{ds} {s}: X"
            assert d["X_train"].dtype == np.float16
print("OK: 8 datasets (2 proteins x caps 10, 30 x 2 seeds): best log prB picked over prA, its iteration 3, the one-hot "
      "rows of the top-n SNPs of the pooled split BEDs, values exact (float16)")
EOF2
fake_submit "$T/run/config_sweep.sh" 7171
"$PY" "$HERE/summarize.py" --results-dir "$T/run/results" --job 7171 | sed "s|$T|T|g" | cut -c1-120
[[ $(wc -l <"$T/run/results/summary_job7171_sweep.tsv") -eq 7 ]] || { echo "FAIL: sweep rows (2 proteins x 2 caps + 2 ALL)"; exit 1; }
[[ -s "$T/run/results/summary_job7171_sweep.png" ]] || { echo "FAIL: sweep plot"; exit 1; }
echo "OK"

step "13. the 8M setup: |x1| of a one-hot large run read as dosages; prepare in 2 parts; kept covariates + top SNPs, auto estimators, no ridge; cap chosen on val"
write_config "$T/run/config_dose.sh" dose "$T/fake/global/{seed}/fake/seed{seed}" .ids "$T/fake/plain"
cat >>"$T/run/config_dose.sh" <<CFGEOF
PROTEINS=(zp3)
SEEDS=(1 2)
RUN8=$T/fake/runs/run8_seed{seed}_data
SELECTION_MODE=effects
X1_FILE=\$RUN8/{protein}/iterates/x1_hat_fake_mapped_prB_it_{iter}.bin
X1_LOG=\${RUN8%_data}_logs/{protein}/x1_hat_fake_mapped_prB_gvamp_output.log
X1_BED=\$RUN8/{protein}/intermediates/fake_mapped_train
BED_PREFIXES=($T/fake/plain)
SELECT_MAX_SNPS=(5 20)
MAX_COLUMNS=100
COV_MODE=columns
COV_FILES=($T/fake/cov/cov_all_seed{seed}_train.cov $T/fake/cov/cov_all_seed{seed}_val.cov $T/fake/cov/cov_all_seed{seed}_test.cov)
KEEP_COVARIATES="cov001 cov002"
KEEP_TOP_SNPS=3
NUM_ESTIMATORS=auto
RIDGE_BASELINE=0
CONTEXT=train
CFGEOF
for part in 0/2 1/2; do
    KUMO_CONFIG="$T/run/config_dose.sh" bash "$HERE/prepare.sh" --part $part 2>&1 \
        | grep -E "^part|^===|x1 BED|looked up|SNPs taken|columns:|ERROR" | sed "s|$T|T|g" | cut -c1-170
done
n_cur=$(KUMO_CONFIG="$T/run/config_dose.sh" bash "$HERE/prepare.sh" --check 2>/dev/null | grep -c " current$" || true)
[[ "$n_cur" == 4 ]] || { echo "FAIL: the two parts built $n_cur of 4 datasets"; exit 1; }
echo "OK: --part 0/2 + 1/2 built all 4 datasets"
"$PY" - "$T/fake" "$T/run/data" <<'PYEOF'
import json, sys, numpy as np
fake, data = sys.argv[1:3]
t = np.load(f"{fake}/truth.npz"); row = {i: k for k, i in enumerate(t["iids"])}
for n in (5, 20):
    for seed in ("1", "2"):
        ds = f"{data}/zp3_dose_n{n}_seed{seed}"
        m = json.load(open(f"{ds}/meta.json")); d = np.load(f"{ds}/dataset.npz")
        assert m["selection"]["gvamp"]["iteration"] == 3 and m["selection"]["lookup"]["by_id"] == n, m["selection"]["lookup"]
        x = t[f"x1L_zp3_s{seed}"]
        score = np.sqrt((x.reshape(-1, 3) ** 2).sum(1)); nz = np.flatnonzero(score > 0)
        top = sorted(100 + int(sn) for sn in nz[np.argsort(-score[nz], kind="stable")][:n])   # run8 SNP s = plain row 100+s
        cols = [l.split("\t") for l in list(open(f"{ds}/columns.tsv"))[1:]]
        assert [int(c[7]) for c in cols] == top and all(c[1] == f"rs{r}" for c, r in zip(cols, top)), f"{ds}: columns"
        for s in ("train", "val", "test"):
            iids = [l.split()[1] for l in list(open(f"{ds}/ids_{s}.tsv"))[1:]]
            assert np.array_equal(d[f"X_{s}"].astype(np.float32), t["Gp"][[row[i] for i in iids]][:, top], equal_nan=True), s
print("OK: 4 datasets: the top-n SNPs of the one-hot run (3 rows each, scored together) read as 0/1/2 dosages "
      "from the plain BED by rsID, values exact; the run's .fam = our train split")
PYEOF
fake_submit "$T/run/config_dose.sh" 8181
grep -h "fit (context encoded)" "$T"/run/results/zp3_dose_n*_seed1/*/run.log | cut -c33-170
grep -q -- "--no-baseline" "$T"/run/results/zp3_dose_n5_seed1/*/run.log || { echo "FAIL: --no-baseline not passed"; exit 1; }
grep -q -- "--keep-top-snps 3" "$T"/run/results/zp3_dose_n5_seed1/*/run.log || { echo "FAIL: --keep-top-snps not passed"; exit 1; }
out=$("$PY" "$HERE/summarize.py" --results-dir "$T/run/results" --job 8181 --no-plot | sed "s|$T|T|g" | cut -c1-170)
echo "$out" | sed -n '/^job/,$p' | grep -v "^ *$" | sed -n '1,40p'
echo "$out" | grep -q "cap chosen on VALIDATION" && [[ -s "$T/run/results/summary_job8181_valchosen.tsv" ]] \
    || { echo "FAIL: no cap chosen on validation"; exit 1; }
"$PY" - "$T/run/results" <<'PYEOF'
import csv, json, glob, sys
root = sys.argv[1]
rows = list(csv.DictReader(open(f"{root}/summary_job8181_valchosen.tsv"), delimiter="\t"))
assert len(rows) == 2, rows   # zp3 x seeds 1, 2
for r in rows:
    runs = {}
    for f in glob.glob(f"{root}/zp3_dose_n*_seed{r['seed']}/*_j8181/metrics.json"):
        m = json.load(open(f))
        runs[m["select_max_snps"]] = (m["metrics"]["val"]["kumo_mean"]["r2"], m["metrics"]["test"]["kumo_mean"]["r2"])
    best = max(sorted(runs), key=lambda c: runs[c][0])
    assert int(r["cap"]) == best and abs(float(r["r2_test"]) - runs[best][1]) < 1e-6, (r, runs)
print("OK: per seed the cap with the best val R2 is chosen and its test R2 reported")
PYEOF
echo "OK"

step "14. a failed task -> submit.sh --rerun 8181; then submit.sh --final 8181 (cap chosen on val, context train+val); final summary"
rm "$T"/run/results/zp3_dose_n20_seed2/*_j8181/metrics.json      # as if task 3 of job 8181 had failed
out=$(PATH="$T/run/bin:$PATH" FAKE_JOB=8282 KUMO_CONFIG="$T/run/config_dose.sh" \
    bash "$HERE/submit.sh" --rerun 8181 --device cpu --no-pretrained --bootstrap 100)
echo "$out" | grep -E "submitted|task |when done" | sed "s|$T|T|g"
snapshots+=("$(echo "$out" | sed -n 's/^config used by these jobs: //p')")
grep -q -- "--array=3" "$T/run/sbatch_args.txt" || { echo "FAIL: --rerun did not submit exactly task 3: $(cat "$T/run/sbatch_args.txt")"; exit 1; }
grep -qs '"rerun_of_job": "8181"' "$T"/run/results/zp3_dose_n20_seed2/*_j8282/metrics.json || { echo "FAIL: rerun not tagged"; exit 1; }
sum8181=$("$PY" "$HERE/summarize.py" --results-dir "$T/run/results" --job 8181 --no-plot)
echo "$sum8181" | grep -E "^job 8181|NOT FINISHED"
echo "$sum8181" | grep -q "^job 8181: 4 finished" && ! echo "$sum8181" | grep -q "NOT FINISHED" \
    || { echo "FAIL: the rerun does not count as job 8181"; exit 1; }
out=$(PATH="$T/run/bin:$PATH" FAKE_JOB=8383 KUMO_CONFIG="$T/run/config_dose.sh" bash "$HERE/submit.sh" --rerun 8181)
echo "$out" | grep "nothing to rerun" || { echo "FAIL: second --rerun should find nothing"; exit 1; }
echo "OK: the failed task was rerun with the same task number and counts as job 8181"
out=$(PATH="$T/run/bin:$PATH" FAKE_JOB=9191 KUMO_CONFIG="$T/run/config_dose.sh" \
    bash "$HERE/submit.sh" --final 8181 --device cpu --no-pretrained --bootstrap 100)
echo "$out" | grep -E "cap chosen|submitted|task " | sed "s|$T|T|g; s|$HERE|HERE|g"
snapshots+=("$(echo "$out" | sed -n 's/^config used by these jobs: //p')")
"$PY" - "$T/run/results" "$HERE/logs" <<'PYEOF2'
import csv, glob, json, sys
root, logs = sys.argv[1:3]
chosen = sorted(glob.glob(f"{logs}/chosen_caps_job8181_*.tsv"))[-1]
want = {(r["protein"], r["seed"]): int(r["cap"]) for r in csv.DictReader(open(chosen), delimiter="\t")}
runs = [json.load(open(f)) for f in glob.glob(f"{root}/zp3_dose_n*_seed*/*_j9191/metrics.json")]
assert len(runs) == 2, len(runs)
for m in runs:
    assert m["context"] == ["train", "val"] and m["final_of_job"] == "8181", (m["context"], m.get("final_of_job"))
    assert m["select_max_snps"] == want[(m["protein"], str(m["split_seed"]))], (m["select_max_snps"], want)
print("OK: 2 runs (zp3 x seeds 1, 2), each at the cap chosen on val in job 8181, context train+val")
PYEOF2
out=$("$PY" "$HERE/summarize.py" --results-dir "$T/run/results" --job 9191 --no-plot | sed "s|$T|T|g" | cut -c1-200)
echo "$out" | grep -v "^ *$" | sed -n '1,14p'
echo "$out" | grep -q "^FINAL" && [[ -s "$T/run/results/summary_job9191_final.tsv" ]] || { echo "FAIL: final summary"; exit 1; }
out=$(PATH="$T/run/bin:$PATH" FAKE_JOB=9292 KUMO_CONFIG="$T/run/config_dose.sh" \
    bash "$HERE/submit.sh" --final 8181 --cap 20 --device cpu --no-pretrained --bootstrap 100)
echo "$out" | grep -E "submitted" | sed "s|$T|T|g"
snapshots+=("$(echo "$out" | sed -n 's/^config used by these jobs: //p')")
"$PY" - "$T/run/results" <<'PYEOF3'
import glob, json, sys
runs = [json.load(open(f)) for f in glob.glob(f"{sys.argv[1]}/zp3_dose_n*_seed*/*_j9292/metrics.json")]
assert len(runs) == 2 and all(m["select_max_snps"] == 20 and m["context"] == ["train", "val"] and
                              m["final_rule"] == "fixed 20" and m["final_of_job"] == "8181" for m in runs), runs
print("OK: --final 8181 --cap 20: both seeds at 20 SNPs, context train+val")
PYEOF3
fin=$("$PY" "$HERE/summarize.py" --results-dir "$T/run/results" --job 9292 --no-plot | grep -E "^FINAL" | sed "s|$T|T|g")
echo "$fin"
echo "$fin" | grep -q "cap fixed 20" || { echo "FAIL: final summary of the fixed cap"; exit 1; }
if out=$(KUMO_CONFIG="$T/run/config_dose.sh" bash "$HERE/submit.sh" --final 8181 --cap 999 2>&1); then
    echo "FAIL: --cap outside SELECT_MAX_SNPS accepted"; exit 1; fi
echo "$out" | grep -o "ERROR: --cap.*" | cut -c1-120
if out=$(KUMO_CONFIG="$T/run/config_dose.sh" bash "$HERE/submit.sh" --final 4242 2>&1); then echo "FAIL: --final on a non-sweep job"; exit 1; fi
echo "$out" | grep -E "ERROR" | cut -c1-140
echo "OK"

step "15. many proteins: one dataset fails -> prepare keeps going; submit --skip-missing; array split by MaxArraySize"
cp -r "$T/fake/runs/run8_seed1_data/zp3" "$T/fake/runs/run8_seed1_data/zp3bad"
cp -r "$T/fake/runs/run8_seed1_logs/zp3" "$T/fake/runs/run8_seed1_logs/zp3bad"
for f in "$T"/fake/runs/run8_seed1_logs/zp3bad/*.log; do grep -v "Best validation\|Corresponding test" "$f" >"$f.tmp" && mv "$f.tmp" "$f"; done
cp "$T/fake/phen/zp3.phen" "$T/fake/phen/zp3bad.phen"
cp "$T/fake/phen/zp3.phen" "$T/fake/phen/zp3b.phen"
cp -r "$T/fake/runs/run8_seed1_data/zp3" "$T/fake/runs/run8_seed1_data/zp3b"
cp -r "$T/fake/runs/run8_seed1_logs/zp3" "$T/fake/runs/run8_seed1_logs/zp3b"
cp -r "$T/fake/runs/run8_seed1_data/zp3" "$T/fake/runs/run8_seed1_data/zp3nophen"
cp -r "$T/fake/runs/run8_seed1_logs/zp3" "$T/fake/runs/run8_seed1_logs/zp3nophen"
cp "$T/run/config_dose.sh" "$T/run/config_many.sh"
cat >>"$T/run/config_many.sh" <<'CFGEOF'
PROTEINS=(zp3 zp3bad zp3nophen zp3b)
SEEDS=(1)
SELECT_MAX_SNPS=(5)
TAG=many
CONTEXT=train+val
CFGEOF
if out=$(KUMO_CONFIG="$T/run/config_many.sh" bash "$HERE/prepare.sh" 2>&1); then echo "FAIL: prepare without --skip-missing"; exit 1; fi
echo "$out" | grep -E "^missing|^ERROR" | sed "s|$T|T|g" | cut -c1-150
if out=$(KUMO_CONFIG="$T/run/config_many.sh" bash "$HERE/prepare.sh" --skip-missing 2>&1); then echo "FAIL: prepare should report the failure"; exit 1; fi
echo "$out" | grep -E "^FAILED|built|ERROR: no 'Best|^--skip-missing" | sed "s|$T|T|g" | cut -c1-150
echo "$out" | grep -q "2 dataset(s) built, 2 NOT BUILT" || { echo "FAIL: prepare report"; exit 1; }
[[ -s "$T/run/data/zp3_many_seed1/dataset.npz" && -s "$T/run/data/zp3b_many_seed1/dataset.npz" ]] \
    || { echo "FAIL: prepare stopped at the failing dataset"; exit 1; }
if KUMO_CONFIG="$T/run/config_many.sh" bash "$HERE/submit.sh" >/dev/null 2>&1; then echo "FAIL: submit without --skip-missing"; exit 1; fi
printf '#!/bin/bash\necho "MaxArraySize            = 2"\n' >"$T/run/bin/scontrol"   # 1 task per array job
chmod +x "$T/run/bin/scontrol"
out=$(PATH="$T/run/bin:$PATH" FAKE_JOB=9393 KUMO_CONFIG="$T/run/config_many.sh" \
    bash "$HERE/submit.sh" --skip-missing --device cpu --no-pretrained --bootstrap 50)
rm -f "$T/run/bin/scontrol"
echo "$out" | sed "s|$T|T|g; s|$HERE|HERE|g"
echo "$out" | grep -q "2 task(s) in 2 array job(s): 9393 9394" || { echo "FAIL: split into 2 array jobs"; exit 1; }
for c in $(echo "$out" | sed -n 's/.*, config \(logs\/[^ ]*\)$/\1/p'); do snapshots+=("$c" "${c%.sh}.tsv"); done
sum=$("$PY" "$HERE/summarize.py" --results-dir "$T/run/results" --job 9393 --no-plot)
echo "$sum" | grep -E "^job 9393|NOT FINISHED"
echo "$sum" | grep -q "^job 9393: 2 finished" && ! echo "$sum" | grep -q "NOT FINISHED" \
    || { echo "FAIL: the second array job does not count as job 9393"; exit 1; }
rm "$T"/run/results/zp3b_many_seed1/*_j9394/metrics.json      # as if the task of the second array job had failed
sum=$("$PY" "$HERE/summarize.py" --results-dir "$T/run/results" --job 9393 --no-plot)
echo "$sum" | grep -E "^job 9393|NOT FINISHED" | sed "s|$T|T|g" | cut -c1-120
echo "$sum" | grep -q "NOT FINISHED: task 0 of job 9394" || { echo "FAIL: unfinished task of the second array job"; exit 1; }
out=$(PATH="$T/run/bin:$PATH" FAKE_JOB=9595 KUMO_CONFIG="$T/run/config_many.sh" bash "$HERE/submit.sh" --rerun 9393 \
    --device cpu --no-pretrained --bootstrap 50)
echo "$out" | grep -E "^==|nothing|submitted|when done" | sed "s|$T|T|g"
for c in $(echo "$out" | sed -n 's/^config used by these jobs: //p'); do snapshots+=("$c"); done
sum=$("$PY" "$HERE/summarize.py" --results-dir "$T/run/results" --job 9393 --no-plot)
echo "$sum" | grep -q "^job 9393: 2 finished" && ! echo "$sum" | grep -q "NOT FINISHED" \
    || { echo "FAIL: after --rerun 9393"; echo "$sum" | head -5; exit 1; }
echo "OK: --rerun 9393 reran the failed task of its second array job 9394; it counts as job 9393"
"$PY" -c "import numpy as np, zipfile, sys; z = zipfile.ZipFile(sys.argv[1]); assert all(i.compress_type == zipfile.ZIP_DEFLATED for i in z.infolist()); print('OK: dataset.npz is compressed')" "$T/run/data/zp3_many_seed1/dataset.npz"
echo "OK"

step "16. x1 of gVAMP's best iteration all 0 -> the SNPs are ranked by |x2_hat| of that iteration"
it=$T/fake/runs/run8_seed1_data/zp3zero/iterates
cp -r "$T/fake/runs/run8_seed1_data/zp3" "$T/fake/runs/run8_seed1_data/zp3zero"
cp -r "$T/fake/runs/run8_seed1_logs/zp3" "$T/fake/runs/run8_seed1_logs/zp3zero"
cp "$T/fake/phen/zp3.phen" "$T/fake/phen/zp3zero.phen"
mv "$it/x1_hat_fake_mapped_prB_it_3.bin" "$it/x1_hat_fake_mapped_prB_x2_hat_it_3.bin"   # x2 = zp3's x1
"$PY" -c "import numpy as np, sys; np.zeros(np.fromfile(sys.argv[1]).size).tofile(sys.argv[2])" \
    "$it/x1_hat_fake_mapped_prB_x2_hat_it_3.bin" "$it/x1_hat_fake_mapped_prB_it_3.bin"
cp "$T/run/config_many.sh" "$T/run/config_zero.sh"
printf 'PROTEINS=(zp3zero)\n' >>"$T/run/config_zero.sh"
KUMO_CONFIG="$T/run/config_zero.sh" bash "$HERE/prepare.sh" 2>&1 | grep -E "WARNING.*x2_hat|ERROR" | sed "s|$T|T|g" | cut -c1-170
"$PY" - "$T/run/data" <<'PYEOF2'
import json, sys
d = sys.argv[1]
m = json.load(open(f"{d}/zp3zero_many_seed1/meta.json"))
fb = m["selection"]["gvamp"].get("fallback")
assert fb and fb["used"].endswith("x1_hat_fake_mapped_prB_x2_hat_it_3.bin"), fb
cols = lambda n: [l.split("\t")[1] for l in list(open(f"{d}/{n}/columns.tsv"))[1:]]
assert cols("zp3zero_many_seed1") == cols("zp3_many_seed1"), "x2 = zp3's x1, so the same SNPs"
print("OK: x1 all 0 -> ranked by |x2_hat| of the same iteration (recorded in meta.json), same SNPs as zp3")
PYEOF2
for z in covariates x2; do
    "$PY" "$HERE/run_kumo.py" --data "$T/run/data/zp3zero_many_seed1" --results-dir "$T/run/results_zero_$z" --size small \
        --num-estimators auto --keep-covariates cov001 cov002 --keep-top-snps 3 --zero-x1 $z --device cpu --no-pretrained \
        --bootstrap 20 --no-baseline 2>&1 | grep -E "no SNPs|model columns" | cut -c33-150
done
"$PY" -c "
import glob, json, sys
m = json.load(open(glob.glob(sys.argv[1] + '/zp3zero_many_seed1/*/metrics.json')[0]))
assert m['no_snps'] and m['x1_zero'] and m['n_snp_columns'] == 0 and m['n_columns'] > 0, (m['no_snps'], m['n_snp_columns'])
m = json.load(open(glob.glob(sys.argv[2] + '/zp3zero_many_seed1/*/metrics.json')[0]))
assert not m['no_snps'] and m['x1_zero'] and m['n_snp_columns'] == 5, (m['no_snps'], m['n_snp_columns'])
print('OK: x1 all zero -> covariates only by default; --zero-x1 x2 uses the |x2_hat| SNPs')" \
    "$T/run/results_zero_covariates" "$T/run/results_zero_x2"
m=$(ls "$T"/run/results/zp3_many_seed1/*/metrics.json | head -1)
"$PY" -c "import json, sys; m = json.load(open(sys.argv[1])); assert not m['no_snps'] and not m['x1_zero'] and m['n_snp_columns'] == 5; print('OK: a normal dataset keeps its SNPs')" "$m"
# x2 of that iteration diverged (non-finite): no usable estimate -> placeholder SNPs, always covariates only
"$PY" -c "import numpy as np, sys; x = np.fromfile(sys.argv[1]); x[:7] = np.nan; x.tofile(sys.argv[1])" \
    "$it/x1_hat_fake_mapped_prB_x2_hat_it_3.bin"
rm -r "$T/run/data/zp3zero_many_seed1"
KUMO_CONFIG="$T/run/config_zero.sh" bash "$HERE/prepare.sh" 2>&1 | grep -E "WARNING.*usable|ERROR" | sed "s|$T|T|g" | cut -c1-170
"$PY" "$HERE/run_kumo.py" --data "$T/run/data/zp3zero_many_seed1" --results-dir "$T/run/results_zero_nan" --size small \
    --num-estimators auto --keep-covariates cov001 cov002 --zero-x1 x2 --device cpu --no-pretrained \
    --bootstrap 20 --no-baseline 2>&1 | grep -E "no SNPs" | cut -c33-170
"$PY" -c "
import glob, json, sys
d = json.load(open(sys.argv[1] + '/zp3zero_many_seed1/meta.json'))['selection']['gvamp']['fallback']
assert d['placeholder'] and 'non-finite' in d['x2_problem'], d
m = json.load(open(glob.glob(sys.argv[2] + '/zp3zero_many_seed1/*/metrics.json')[0]))
assert m['no_snps'] and m['n_snp_columns'] == 0, (m['no_snps'], m['n_snp_columns'])
print('OK: x1 all zero and x2 diverged -> dataset with placeholder SNPs, covariates only even with --zero-x1 x2')" \
    "$T/run/data" "$T/run/results_zero_nan"
echo "OK"

step "17. X1_RULE: x1 at gVAMP's best iteration (default) / at x1's own best iteration / gVAMP's best estimate (x2)"
r8=$T/fake/runs/run8_seed1
cp -r "${r8}_data/zp3" "${r8}_data/zp3rule"
cp -r "${r8}_logs/zp3" "${r8}_logs/zp3rule"
cp "$T/fake/phen/zp3.phen" "$T/fake/phen/zp3rule.phen"
lg="${r8}_logs/zp3rule/x1_hat_fake_mapped_prB_gvamp_output.log"
# gVAMP's best: x2_hat at iteration 3 (val 0.60); x1_hat's own best: iteration 2 (val 0.55)
awk '/^Best validation/ {print "it |  val_x1  val_x2 | test_x1 test_x2 | c1 c2"; print "   1 | 0.10 0.50 | 0.1 0.5 | 0.1 0.5";
     print "   2 | 0.55 0.52 | 0.5 0.5 | 0.5 0.5"; print "   3 | 0.40 0.60 | 0.4 0.6 | 0.4 0.6"} {print}' "$lg" >"$lg.tmp" && mv "$lg.tmp" "$lg"
"$PY" -c "import numpy as np, sys; n = np.fromfile(sys.argv[1]).size; np.random.default_rng(5).normal(size=n).tofile(sys.argv[2])" \
    "${r8}_data/zp3rule/iterates/x1_hat_fake_mapped_prB_it_3.bin" "${r8}_data/zp3rule/iterates/x1_hat_fake_mapped_prB_x2_hat_it_3.bin"
for rule in gvamp-iteration x1-best gvamp-best; do
    cp "$T/run/config_many.sh" "$T/run/config_rule_$rule.sh"
    printf 'PROTEINS=(zp3rule)\nTAG=r_%s\nX1_RULE=%s\n' "${rule//-/_}" "$rule" >>"$T/run/config_rule_$rule.sh"
    KUMO_CONFIG="$T/run/config_rule_$rule.sh" bash "$HERE/prepare.sh" 2>&1 | grep -E "SNPs ranked by|ERROR" | sed "s|$T|T|g" | cut -c33-150
done
grep -q -- "--x1-rule" "$T/run/data/zp3rule_r_gvamp_iteration_seed1/settings.txt" && { echo "FAIL: default rule in the fingerprint"; exit 1; }
"$PY" - "$T/run/data" "${r8}_data/zp3rule/iterates" <<'PYEOF2'
import json, sys, numpy as np
data, it = sys.argv[1:3]
want = {"gvamp_iteration": (3, "x1_hat", "x1_hat_fake_mapped_prB_it_3.bin"),
        "x1_best": (2, "x1_hat", "x1_hat_fake_mapped_prB_it_2.bin"),
        "gvamp_best": (3, "x2_hat", "x1_hat_fake_mapped_prB_x2_hat_it_3.bin")}
for r, (i, kind, f) in want.items():
    ds = f"{data}/zp3rule_r_{r}_seed1"
    g = json.load(open(f"{ds}/meta.json"))["selection"]["gvamp"]
    assert (g["used_iteration"], g["used_estimate"]) == (i, kind), (r, g["used_iteration"], g["used_estimate"])
    x = np.fromfile(f"{it}/{f}")
    score = np.sqrt((x.reshape(-1, 3) ** 2).sum(1)); nz = np.flatnonzero(score > 0)
    top = sorted(100 + int(sn) for sn in nz[np.argsort(-score[nz], kind="stable")][:5])
    cols = [int(l.split("\t")[7]) for l in list(open(f"{ds}/columns.tsv"))[1:]]
    assert cols == top, (r, cols, top)
print("OK: gvamp-iteration -> x1 of iteration 3; x1-best -> x1 of iteration 2; gvamp-best -> x2 of iteration 3; "
      "columns = the top SNPs of that vector; the default rule is not in the dataset fingerprint")
PYEOF2
echo "OK"

step "18. X1_UNFINISHED: a gVAMP run killed before its summary -> the best of its evaluated iterations"
cp -r "${r8}_data/zp3" "${r8}_data/zp3unf"
cp -r "${r8}_logs/zp3" "${r8}_logs/zp3unf"
cp "$T/fake/phen/zp3.phen" "$T/fake/phen/zp3unf.phen"
lg="${r8}_logs/zp3unf/x1_hat_fake_mapped_prB_gvamp_output.log"
# killed during iteration 3: no summary; evaluated: it 1 (x1 0.10, x2 0.30), it 2 (x1 0.50, x2 0.62) -> best x2 of it 2
grep -v "^Best validation\|^Corresponding test" "$lg" >"$lg.tmp"
printf '[eval] it=1  val_R2(x1=0.10, x2=0.30)  test_R2(x1=0.09, x2=0.29)\n[eval] it=2  val_R2(x1=0.50, x2=0.62)  test_R2(x1=0.48, x2=0.60)\n' >>"$lg.tmp"
mv "$lg.tmp" "$lg"
"$PY" -c "import numpy as np, sys; n = np.fromfile(sys.argv[1]).size; np.random.default_rng(7).normal(size=n).tofile(sys.argv[2])" \
    "${r8}_data/zp3unf/iterates/x1_hat_fake_mapped_prB_it_2.bin" "${r8}_data/zp3unf/iterates/x1_hat_fake_mapped_prB_x2_hat_it_2.bin"
for u in 0 1; do
    cp "$T/run/config_many.sh" "$T/run/config_unf$u.sh"
    printf 'PROTEINS=(zp3unf)\nTAG=unf%s\nX1_RULE=gvamp-best\nX1_UNFINISHED=%s\n' "$u" "$u" >>"$T/run/config_unf$u.sh"
done
if out=$(KUMO_CONFIG="$T/run/config_unf0.sh" bash "$HERE/prepare.sh" 2>&1); then echo "FAIL: unfinished log accepted without X1_UNFINISHED"; exit 1; fi
echo "$out" | grep -o "did not finish.*" | head -1 | cut -c1-150
KUMO_CONFIG="$T/run/config_unf1.sh" bash "$HERE/prepare.sh" 2>&1 | grep -E "did not finish|SNPs ranked by|ERROR" | sed "s|$T|T|g" | cut -c33-170
"$PY" - "$T/run/data/zp3unf_unf1_seed1" "${r8}_data/zp3unf/iterates" <<'PYEOF2'
import json, sys, numpy as np
ds, it = sys.argv[1:3]
g = json.load(open(f"{ds}/meta.json"))["selection"]["gvamp"]
assert g["unfinished"] and (g["used_iteration"], g["used_estimate"]) == (2, "x2_hat") and abs(g["val_r2"] - 0.62) < 1e-9, g
x = np.fromfile(f"{it}/x1_hat_fake_mapped_prB_x2_hat_it_2.bin")
score = np.sqrt((x.reshape(-1, 3) ** 2).sum(1)); nz = np.flatnonzero(score > 0)
top = sorted(100 + int(sn) for sn in nz[np.argsort(-score[nz], kind="stable")][:5])
assert [int(l.split("\t")[7]) for l in list(open(f"{ds}/columns.tsv"))[1:]] == top
print("OK: killed run -> x2 of iteration 2 (best evaluated, val 0.62); without X1_UNFINISHED the dataset is not built")
PYEOF2
grep -q -- "--x1-allow-unfinished" "$T/run/data/zp3unf_unf1_seed1/settings.txt" || { echo "FAIL: fingerprint"; exit 1; }
echo "OK"

step "19. tools/run_all.sh: prepare -> submit -> rerun -> summaries, chained through (fake) sbatch, two configs"
cp "$T/run/config_many.sh" "$T/run/config_ra.sh"
printf 'PROTEINS=(zp3 zp3b zp3bad)\nTAG=ra\n' >>"$T/run/config_ra.sh"
cp "$T/run/config_many.sh" "$T/run/config_rb.sh"
printf 'PROTEINS=(zp3rule)\nTAG=rb\nX1_RULE=gvamp-best\n' >>"$T/run/config_rb.sh"
rm -rf "$HERE/logs/run_all_t19"
out=$(PATH="$T/run/bin:$PATH" FAKE_JOB=9700 RUN_ALL_KUMO_ARGS="--device cpu --no-pretrained --bootstrap 50" \
    bash "$HERE/tools/run_all.sh" --name t19 --parts 2 "$T/run/config_ra.sh" "$T/run/config_rb.sh" 2>&1)
st="$HERE/logs/run_all_t19/status.txt"
sed "s|$T|T|g; s|$HERE|HERE|g" "$st" | cut -c22-200
grep -q "DONE: 3 row(s), 0 duplicate" "$st" || { echo "FAIL: run_all"; echo "$out" | tail -20; exit 1; }
"$PY" -c "
import csv, sys
d = list(csv.DictReader(open(sys.argv[1]), delimiter='\t'))
assert sorted(r['protein'] for r in d) == ['zp3', 'zp3b', 'zp3rule'], [r['protein'] for r in d]
print('OK: merged table', sys.argv[1].split('/')[-1], 'with', len(d), 'proteins from 2 configs (zp3bad: dataset failed, left out)')
" "$T/run/results/summary_t19.tsv"
n=$(wc -l <"$st")
if PATH="$T/run/bin:$PATH" bash "$HERE/tools/run_all.sh" --name t19 "$T/run/config_ra.sh" >/dev/null 2>&1; then
    echo "FAIL: run_all.sh started a second run under the same --name"; exit 1; fi
out=$(PATH="$T/run/bin:$PATH" bash "$HERE/tools/run_all.sh" --stage summary --name t19 --parts 2 "$T/run/config_ra.sh" "$T/run/config_rb.sh")
[[ "$out" == *"ran already"* && $(wc -l <"$st") == "$n" ]] || { echo "FAIL: a stage ran twice"; exit 1; }
echo "OK: same --name refused, a stage started twice runs once"
for f in "$HERE"/logs/run_all_t19/submit_*.txt "$HERE"/logs/run_all_t19/rerun_*.txt; do
    for c in $(sed -n 's/^config used by these jobs: //p; s/.*, config \(logs\/[^ ]*\)$/\1/p' "$f"); do snapshots+=("$c" "${c%.sh}.tsv"); done
done
rm -rf "$HERE/logs/run_all_t19"
echo "OK"

for s in "${snapshots[@]}"; do rm -f "$HERE/$s"; done
rm -f "$HERE"/logs/kumo_4242_* "$HERE"/logs/kumo_5151_* "$HERE"/logs/kumo_6161_* "$HERE"/logs/kumo_7171_* "$HERE"/logs/kumo_8181_* "$HERE"/logs/kumo_8282_* "$HERE"/logs/kumo_9191_* "$HERE"/logs/kumo_9292_* "$HERE"/logs/kumo_9393_* "$HERE"/logs/kumo_9394_* "$HERE"/logs/kumo_9595_* "$HERE"/logs/kumo_97[0-9][0-9]_* "$HERE"/logs/jobgroup_* "$HERE"/logs/prepare_failed_* "$HERE"/logs/fixed_cap* "$HERE"/logs/chosen_caps_job*
echo
echo "ALL TESTS PASSED"
