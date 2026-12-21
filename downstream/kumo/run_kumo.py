#!/usr/bin/env python3
"""
run_kumo.py - zero-shot NVIDIA Kumo Tabular regression on a dataset made by prepare_data.py.

Normally started by run_kumo.sbatch (via submit.sh), which fills in the arguments from config.sh.
No preprocessing happens here; it reads <data>/dataset.npz, ids_*.tsv, columns.tsv, meta.json.

How the prediction works
  1. fit():     the context individuals (default: train + val, ~37k) and their protein values are encoded
                once and cached (for each of --num-estimators ensemble members).
  2. predict(): the test individuals are fed in batches of --query-batch rows (default 2048). Each test row
                attends only to the cached context, never to other test rows, so the batch size changes
                speed and memory, not the predictions.
  The model outputs 999 quantiles per person; the point prediction is their mean (pred_mean).
  Ensemble: every member predicts all 999 quantiles; they are combined as in Kumo's own recipe (each quantile:
  20%-trimmed mean over the members).
  More than 500 model columns: each member gets its own 500 (the kept covariates, the categorical covariates and a
  share of the rest, balanced so that every column is in about the same number of members) BEFORE Kumo's
  preprocessing, and the members are run in groups of --members-per-fit, so GPU memory does not grow with the
  number of columns or members (Kumo's recipe would preprocess all columns of all members at once in float64).

Output: <results-dir>/<dataset>/<run-name>/
    run.log          full text log: settings, environment, GPU memory, timings, metric table, error summary
    metrics.json     the same numbers, machine-readable
    config.json      arguments + environment
    pred_<split>.tsv one row per person: FID IID y_true pred_mean pred_median q05 q25 q75 q95 err_mean
                     err_median pred_ridge err_ridge      (err = prediction - truth)
    columns.tsv      copy of the dataset's column table

    python run_kumo.py --prefetch-only --size large   # download the weights once (login node, has internet)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import re
import shutil
import sys
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

import sdm
import sdm.processing as sp
from sdm import EnsembleTable, Stype

log = logging.getLogger("kumo")
KUMO_MAX_COLUMNS = 500    # the default recipe keeps this many columns per ensemble member
AUTO_COVERAGE = 8         # --num-estimators auto: each column is seen by about this many members
WIDE_MEMBERS_PER_FIT = 16 # above 500 columns: members preprocessed + fitted together (a multiple of the 4 transforms)
TRIM_FRACTION = 0.2       # Kumo's default recipe: AverageEstimators(trim_fraction=0.2) over the members
CATEGORY_COUNT_ABOVE = 50 # Kumo's AddCategoryCounts(min_cardinality=50) adds a count column above this many levels
IDX = dict(q05=49, q25=249, q50=499, q75=749, q95=949)  # column index of quantile q (q001 is column 0)
LEVELS = np.arange(1, 1000) / 1000.0


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="dataset directory made by prepare_data.py")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--run-name", default=None, help="default: <size>_E<n>_<timestamp>[_j<slurm job>]")
    ap.add_argument("--size", choices=["small", "medium", "large"], default="large")
    ap.add_argument("--num-estimators", default="8",
                    help="ensemble members (column/target shuffles), or 'auto': 8, and above 500 model columns enough "
                         "members that every column is seen by ~8 of them")
    ap.add_argument("--context", choices=["train", "train+val"], default="train+val",
                    help="which splits are the labelled context; every other split is predicted")
    ap.add_argument("--query-batch", default="2048", help="test rows per predict call, or 'auto'")
    ap.add_argument("--estimator-batch", default="auto", help="ensemble members per forward pass, or an int")
    ap.add_argument("--members-per-fit", default="auto",
                    help="ensemble members preprocessed and fitted together (one fit + predict per group), or 'auto': "
                         "all of them up to 500 model columns, groups of 16 above")
    ap.add_argument("--max-context-rows", type=int, default=60000, help="random subsample above this (pretraining limit)")
    ap.add_argument("--cov-mode", choices=["none", "columns", "residualize"], default="columns",
                    help="covariates (if the dataset has them): 'columns' = extra model columns (one-hot blocks as "
                         "categorical), 'residualize' = linear covariate fit first, Kumo predicts the rest from the SNPs")
    ap.add_argument("--max-columns", type=int, default=None, help="stop if the model would see more columns than this")
    ap.add_argument("--amp", choices=["fp16", "bf16", "off"], default="fp16")
    ap.add_argument("--device", default="cuda", help="cuda (default; fails if no GPU) | cuda:1 | cpu | auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples for R2 CIs (0 = off)")
    ap.add_argument("--no-baseline", action="store_true", help="skip the ridge baseline")
    ap.add_argument("--keep-covariates", nargs="*", default=[], metavar="NAME",
                    help="numerical covariates (names as in covariates.tsv, e.g. age sex1) that every ensemble member "
                         "keeps when there are more than 500 model columns (cov-mode columns)")
    ap.add_argument("--no-snps", action="store_true",
                    help="drop every SNP column: Kumo on the covariates only (a control, or for proteins without "
                         "selected SNPs, e.g. gVAMP's x1 all zero)")
    ap.add_argument("--zero-x1", choices=["covariates", "x2"], default="covariates",
                    help="dataset whose gVAMP x1 was all zero (prepare ranked its SNPs by |x2_hat| instead): "
                         "covariates = run on the covariates only (default, like --no-snps); x2 = use those SNPs")
    ap.add_argument("--keep-top-snps", type=int, default=0, metavar="N",
                    help="the N SNPs with the largest gVAMP effect (datasets made with SELECTION_MODE=effects) are in "
                         "every ensemble member's columns when there are more than 500 model columns (default 0: off)")
    ap.add_argument("--selected-from", metavar="JOB", default=None,
                    help="(set by submit.sh --final) the sweep job whose validation R2 chose this run's cap")
    ap.add_argument("--final-rule", default=None,
                    help="(set by submit.sh --final) how this run's cap was set: 'chosen on validation' or 'fixed N'")
    ap.add_argument("--job-group", metavar="JOB", default=None,
                    help="(set by submit.sh for large arrays) this array job is a later part of job JOB")
    ap.add_argument("--rerun-of", metavar="JOB", default=None,
                    help="(set by submit.sh --rerun) this run replaces a failed task of job JOB and counts as part of it")
    ap.add_argument("--save-quantiles", action="store_true", help="also save all 999 quantiles (quantiles_<split>.npy)")
    ap.add_argument("--no-pretrained", action="store_true", help="TESTING ONLY: random weights")
    ap.add_argument("--prefetch-only", action="store_true", help="download the weights into the HF cache and exit")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if not a.prefetch_only and not a.data:
        ap.error("--data is required (unless --prefetch-only)")
    if a.num_estimators != "auto" and not a.num_estimators.isdigit():
        ap.error("--num-estimators must be a number or auto")
    if a.members_per_fit != "auto" and not (a.members_per_fit.isdigit() and int(a.members_per_fit) > 0):
        ap.error("--members-per-fit must be a positive number or auto")
    if a.keep_top_snps < 0:
        ap.error("--keep-top-snps must be >= 0")
    return a


# ----------------------------------------------------------------------------- small helpers
def setup_logging(path: Path | None) -> None:
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in [logging.StreamHandler(sys.stdout)] + ([logging.FileHandler(path, mode="w")] if path else []):
        h.setFormatter(fmt)
        log.addHandler(h)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            f"ERROR: --device {name} but torch sees no GPU (torch {torch.__version__}, built for CUDA {torch.version.cuda}, "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}, host {platform.node()}). "
            "Run `bash check_gpu.sh` (optionally with --exclude=<this node>) for the reason. Use --device cpu only for tests."
        )
    return dev


def environment(device: torch.device) -> dict:
    env = dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__, host=platform.node(),
               device=str(device),
               slurm={k: v for k, v in os.environ.items() if k in (
                   "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NODELIST",
                   "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK")})
    try:
        env["sdm"] = metadata.version("structured-data-models")
    except metadata.PackageNotFoundError:
        env["sdm"] = "unknown"
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        free, total = torch.cuda.mem_get_info(device)
        env.update(gpu=p.name, gpu_total_gb=round(total / 2**30, 1), gpu_free_gb_at_start=round(free / 2**30, 1),
                   cuda=torch.version.cuda)
    return env


def gpu_gb(device, peak=False):
    if device.type != "cuda":
        return None
    return (torch.cuda.max_memory_allocated(device) if peak else torch.cuda.memory_allocated(device)) / 2**30


def gb(device, peak=False) -> str:
    v = gpu_gb(device, peak)
    return "n/a (cpu)" if v is None else f"{v:.2f} GB"


def clean(o):
    """NaN/inf -> None so metrics.json is strict JSON."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def table(X: np.ndarray, names: list[str], device: torch.device, codes: np.ndarray | None = None,
          cat_names: list[str] | None = None, n_levels: list[int] | None = None):
    """Numerical block (SNPs [+ numerical covariates]) and optional categorical block (integer codes)."""
    columns = {sdm.Stype.numerical: names}
    kw = dict(numerical=torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(device))
    if codes is not None and codes.shape[1] > 0:
        columns[sdm.Stype.categorical] = cat_names
        kw["categorical"] = sdm.CategoricalTensor(
            code=torch.from_numpy(np.ascontiguousarray(codes, dtype=np.int32)).to(device),
            categories=tuple(torch.arange(k, device=device) for k in n_levels))
    return sdm.TableTensor(columns=columns, **kw)


def block_codes(C: np.ndarray, blocks: list[list[int]]) -> np.ndarray:
    """One-hot blocks -> integer codes: k = k-th column of the block is on (> 0), 0 = none."""
    out = np.zeros((len(C), len(blocks)), dtype=np.int32)
    for b, cols in enumerate(blocks):
        on = np.nan_to_num(C[:, cols], nan=-1.0) > 0
        out[:, b] = np.where(on.any(1), on.argmax(1) + 1, 0)
    return out


class KeepColumnsFirst(sp.EnsembleProcessor):
    """Move the named numerical columns to the front of every ensemble member's (shuffled) table, so that the recipe's
    SelectColumns(500, 'first') keeps them in every member; the other columns are subsampled as usual."""

    handles_stypes = frozenset({Stype.numerical})
    requires_fit = False

    def __init__(self, names):
        super().__init__()
        self.names = frozenset(names)

    def _transform_ensemble(self, ensemble_table):
        tables = []
        for m in range(len(ensemble_table)):
            t = ensemble_table[m]
            cols = t.columns[Stype.numerical]
            order = [i for i, c in enumerate(cols) if c in self.names] + [i for i, c in enumerate(cols) if c not in self.names]
            idx = torch.tensor(order, device=t.numerical.device, dtype=torch.long)
            moved = t.__class__(columns={Stype.numerical: tuple(cols[i] for i in order)},
                                numerical=t.numerical.index_select(-1, idx))
            tables.append(torch.cat((t.drop_stypes(Stype.numerical), moved), dim=-1))
        return EnsembleTable.from_tables(tables=tables, member_table_ids=range(len(tables)))


class MemberColumns(sp.EnsembleProcessor):
    """Give ensemble member m only the numerical columns subsets[m] (by name), before any per-member processing, so
    the recipe never holds all columns of all members. Categorical columns are left to every member."""

    handles_stypes = frozenset({Stype.numerical})
    requires_fit = False

    def __init__(self, subsets):
        super().__init__()
        self.subsets = [tuple(m) for m in subsets]

    def _transform_ensemble(self, ensemble_table):
        if len(ensemble_table) != len(self.subsets):
            raise RuntimeError(f"MemberColumns has {len(self.subsets)} column subsets but got {len(ensemble_table)} members")
        tables = []
        for m, want in enumerate(self.subsets):
            t = ensemble_table[m]
            pos = {c: i for i, c in enumerate(t.columns[Stype.numerical])}
            idx = torch.tensor([pos[c] for c in want], device=t.numerical.device, dtype=torch.long)
            sub = t.__class__(columns={Stype.numerical: want}, numerical=t.numerical.index_select(-1, idx))
            tables.append(torch.cat((t.drop_stypes(Stype.numerical), sub), dim=-1))
        return EnsembleTable.from_tables(tables=tables, member_table_ids=range(len(tables)))


def member_subsets(free, keep, n_members, n_slots, seed):
    """Columns of each member: the kept ones + n_slots of the free ones. The free columns are dealt out from a stream of
    fresh random permutations (no repeats within a member), so each is in floor or ceil of n_members*n_slots/len(free)
    members (+-1), and which columns meet in a member changes from round to round."""
    if n_slots >= len(free):
        return [list(keep) + list(free) for _ in range(n_members)]
    rng = np.random.default_rng(seed)
    stream, out = [], []
    for _ in range(n_members):
        chosen, seen, deferred = [], set(), []
        while len(chosen) < n_slots:
            if not stream:
                stream = [free[i] for i in rng.permutation(len(free))][::-1]   # pop() takes from the end
            c = stream.pop()
            if c in seen:
                deferred.append(c)
            else:
                chosen.append(c)
                seen.add(c)
        stream.extend(reversed(deferred))   # first in line for the next member
        out.append(list(keep) + chosen)
    return out


def kumo_recipe(subsets=None, keep=()):
    """Kumo's default recipe, returning every member's quantiles (we combine them, see trimmed_mean). With subsets:
    MemberColumns(subsets) first, and the kept columns moved to the front before the 500-column selection (a no-op
    then, kept as a guard)."""
    from sdm.models.kumo.tabular.recipe import default_recipe
    r = default_recipe()
    if subsets is not None:
        steps = list(r.features.children())
        i = next((k for k, st in enumerate(steps) if type(st).__name__ == "SelectColumns"), None)
        if i is None:
            raise SystemExit("ERROR: this structured-data-models version has no SelectColumns step; the column "
                             "handling above 500 columns needs it")
        r.features = sp.Sequential(MemberColumns(subsets), *steps[:i], KeepColumnsFirst(keep), *steps[i:])
    r.output = sp.TaskDispatch(classification=[sp.AverageEstimators(), sp.Softmax()], regression=[sp.SortQuantiles()])
    return r


def trimmed_mean(Qm, trim=TRIM_FRACTION, rows=2048):
    """[members, rows, quantiles] -> [rows, quantiles]: per value, drop the lowest and highest int(trim*members)
    members and average the rest (= Kumo's AverageEstimators(trim_fraction=0.2))."""
    E = Qm.shape[0]
    cut = int(trim * E) if E > 1 else 0
    out = np.empty(Qm.shape[1:], dtype=np.float32)
    for i in range(0, Qm.shape[1], rows):
        b = torch.from_numpy(np.ascontiguousarray(Qm[:, i:i + rows]))
        if cut > 0:
            b = b.sort(dim=0).values[cut:E - cut]
        out[i:i + rows] = b.mean(dim=0).numpy()
    return out


def top_snp_columns(meta, n):
    """Column indices of the n highest-ranked SNPs by |x1| (all columns of a SNP if it has several, e.g. one-hot)."""
    ranks = []
    for c in meta["columns"]:
        m = re.match(r"x1 rank (\d+)", str(c.get("entry", "")))
        if m is None:
            raise SystemExit("ERROR: --keep-top-snps / KEEP_TOP_SNPS needs a dataset made with SELECTION_MODE=effects "
                             f"(SNPs ranked by |x1|); {meta['name']} was selected by regions")
        ranks.append(int(m.group(1)))
    top = set(sorted(set(ranks))[:n])
    return [j for j, r in enumerate(ranks) if r in top]


def model_columns(meta, cov_mode, has_cov):
    """Number of model columns the dataset gives (SNPs + covariate columns in cov-mode columns)."""
    n = len(meta["columns"])
    c = meta.get("covariates")
    if cov_mode == "columns" and c and has_cov:
        n += len(c["numerical"]) + len(c["blocks"])
    return n


def auto_estimators(n_cols, n_keep):
    """8 members; above 500 columns enough that every non-kept column is in ~8 member subsets."""
    if n_cols <= KUMO_MAX_COLUMNS or n_keep >= KUMO_MAX_COLUMNS:   # (too many kept: run() stops with an error)
        return AUTO_COVERAGE
    return max(AUTO_COVERAGE, int(np.ceil(AUTO_COVERAGE * (n_cols - n_keep) / (KUMO_MAX_COLUMNS - n_keep))))


# ----------------------------------------------------------------------------- baseline + metrics
def ridge_baseline(Xc, yc, Xq: dict, seed: int):
    """Ridge on standardised columns, lambda by 5-fold CV on the context. A linear reference on the same columns."""
    mu, sd = np.nanmean(Xc, 0), np.nanstd(Xc, 0)
    mu, sd = np.nan_to_num(mu), np.where((sd > 0) & np.isfinite(sd), sd, 1.0)
    prep = lambda X: np.nan_to_num((X - mu) / sd, nan=0.0).astype(np.float64)  # noqa: E731
    Z, ym = prep(Xc), float(yc.mean())
    yy = yc - ym
    A, b, eye = Z.T @ Z, Z.T @ yy, np.eye(Z.shape[1])
    folds = np.array_split(np.random.default_rng(seed).permutation(len(Z)), 5)
    cv = {}
    for lam in (1.0, 10.0, 100.0, 1e3, 1e4, 1e5):
        sse = 0.0
        for f in folds:
            w = np.linalg.solve(A - Z[f].T @ Z[f] + lam * eye, b - Z[f].T @ yy[f])
            sse += float(((yy[f] - Z[f] @ w) ** 2).sum())
        cv[lam] = sse / len(Z)
    lam = min(cv, key=cv.get)
    w = np.linalg.solve(A + lam * eye, b)
    return {s: prep(X) @ w + ym for s, X in Xq.items()}, lam, cv


def point_metrics(y, p):
    sst = float(((y - y.mean()) ** 2).sum())
    return dict(r2=1.0 - float(((y - p) ** 2).sum()) / sst,
                pearson_r=float(np.corrcoef(y, p)[0, 1]) if p.std() > 0 else float("nan"),
                rmse=float(np.sqrt(((y - p) ** 2).mean())), mae=float(np.abs(y - p).mean()))


def quantile_metrics(y, Q):
    d = y[:, None] - Q
    return dict(coverage50=float(((y >= Q[:, IDX["q25"]]) & (y <= Q[:, IDX["q75"]])).mean()),
                coverage90=float(((y >= Q[:, IDX["q05"]]) & (y <= Q[:, IDX["q95"]])).mean()),
                crps=float(2 * np.maximum(LEVELS * d, (LEVELS - 1) * d).mean()))


def bootstrap_r2(y, preds: dict, B: int, seed: int, ref: str):
    """Paired bootstrap over people -> 95% CI of each R2 and of R2 - R2[ref]."""
    rng = np.random.default_rng(seed)
    r2s = {k: [] for k in preds}
    for start in range(0, B, 100):
        idx = rng.integers(0, len(y), size=(min(100, B - start), len(y)))
        yb = y[idx]
        sst = ((yb - yb.mean(1, keepdims=True)) ** 2).sum(1)
        for k, p in preds.items():
            r2s[k].append(1 - ((yb - p[idx]) ** 2).sum(1) / sst)
    r2s = {k: np.concatenate(v) for k, v in r2s.items()}
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    return {k: ci(v) for k, v in r2s.items()}, {k: ci(r2s[k] - r2s[ref]) for k in r2s if k != ref}


# ----------------------------------------------------------------------------- main
def main():
    a = parse_args()
    if a.prefetch_only:
        setup_logging(None)
        log.info("downloading Kumo-Tabular '%s' (regression) into %s ...", a.size, os.environ.get("HF_HOME", "~/.cache/huggingface"))
        sdm.models.KumoTabular(task="regression", size=a.size, device="cpu")
        log.info("done; compute nodes will load the weights from this cache")
        return

    data_dir = Path(a.data)
    meta = json.load(open(data_dir / "meta.json"))
    a.num_estimators_setting = a.num_estimators
    a.no_snps_reason = "--no-snps" if a.no_snps else None
    fallback = ((meta.get("selection") or {}).get("gvamp") or {}).get("fallback")
    if fallback and fallback.get("placeholder") and not a.no_snps:
        a.no_snps, a.no_snps_reason = True, f"no usable gVAMP estimate: x1 all zero, {fallback.get('x2_problem')}"
    elif fallback and a.zero_x1 == "covariates" and not a.no_snps:
        a.no_snps, a.no_snps_reason = True, "gVAMP x1 all zero (--zero-x1 covariates)"
    if a.no_snps:
        a.keep_top_snps = 0
    if a.num_estimators == "auto":
        has_cov = "C_train" in np.load(data_dir / "dataset.npz").files
        n_keep = len(a.keep_covariates) if a.cov_mode == "columns" and has_cov else 0
        if a.keep_top_snps:
            n_keep += len(top_snp_columns(meta, a.keep_top_snps))
        n_model = model_columns(meta, a.cov_mode, has_cov) - (len(meta["columns"]) if a.no_snps else 0)
        a.num_estimators = auto_estimators(n_model, n_keep)
    else:
        a.num_estimators = int(a.num_estimators)
    job = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    run_name = a.run_name or f"{a.size}_E{a.num_estimators}_{datetime.now():%Y%m%d-%H%M%S}" + (f"_j{job}" if job else "")
    run_dir = Path(a.results_dir) / meta["name"] / run_name
    if run_dir.exists() and any(run_dir.iterdir()) and not a.overwrite:
        raise SystemExit(f"ERROR: {run_dir} exists (use --overwrite or another --run-name)")
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir / "run.log")
    try:
        run(a, data_dir, meta, run_name, run_dir)
    except SystemExit as e:  # our own checks: plain message, no traceback
        log.error(str(e))
        raise
    except BaseException:
        log.exception("run failed")
        raise


def run(a, data_dir, meta, run_name, run_dir):
    t_start = time.time()
    device = pick_device(a.device)
    torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    env = environment(device)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "off": torch.float32}[a.amp]
    use_amp = device.type == "cuda" and a.amp != "off"
    log.info("run %s/%s", meta["name"], run_name)
    log.info("command: %s", " ".join(sys.argv))
    log.info("environment: %s", json.dumps(env))
    log.info("args: %s", json.dumps(vars(a)))
    json.dump(dict(run_name=run_name, args=vars(a), env=env, dataset=str(data_dir.resolve())),
              open(run_dir / "config.json", "w"), indent=2)
    shutil.copy(data_dir / "columns.tsv", run_dir / "columns.tsv")

    # ---- data
    d = np.load(data_dir / "dataset.npz")
    splits = [s for s in ("train", "val", "test") if f"X_{s}" in d.files]
    X = {s: d[f"X_{s}"].astype(np.float32) for s in splits}   # stored as float16 (0/1/2/NaN exact) or float32
    y = {s: d[f"y_{s}"].astype(np.float64) for s in splits}
    ids = {s: [l.rstrip("\n").split("\t") for l in open(data_dir / f"ids_{s}.tsv")][1:] for s in splits}
    for s in splits:
        if not (len(ids[s]) == len(y[s]) == len(X[s])):
            raise SystemExit(f"ERROR: row count mismatch in split {s}; rerun prepare.sh")
    snp_names = [f"{j:03d}_{c['id']}" for j, c in enumerate(meta["columns"])]
    if a.no_snps:
        log.info("no SNPs (%s): the %d SNP columns of the dataset are dropped; Kumo sees the covariates only",
                 a.no_snps_reason, X["train"].shape[1])
        X = {s: X[s][:, :0] for s in splits}
        snp_names = []
    n_snp = X["train"].shape[1]

    # ---- covariates
    cmeta = meta.get("covariates")
    cov_mode = a.cov_mode
    if cmeta is None or "C_train" not in d.files:
        if cov_mode != "none":
            log.info("dataset has no covariates -> --cov-mode none")
        cov_mode, C = "none", None
    else:
        C = {s: d[f"C_{s}"] for s in splits}
    num_idx, blocks = (cmeta["numerical"], cmeta["blocks"]) if cmeta else ([], [])
    if cov_mode == "columns":
        names = snp_names + [f"cov_{cmeta['names'][j]}" for j in num_idx]
        cat_names = [f"covcat{b + 1}_{cmeta['names'][bl[0]]}..{cmeta['names'][bl[-1]]}" for b, bl in enumerate(blocks)]
        n_levels = [len(bl) + 1 for bl in blocks]
        Xm = {s: np.concatenate([X[s], C[s][:, num_idx]], 1) for s in splits}
        Km = {s: block_codes(C[s], blocks) for s in splits}
    else:
        names, cat_names, n_levels = snp_names, [], []
        Xm = X
        Km = {s: np.zeros((len(X[s]), 0), dtype=np.int32) for s in splits}
    n_cols = len(names) + len(cat_names)
    if n_cols == 0:
        raise SystemExit("ERROR: no model columns: --no-snps needs the covariates as columns (COV_MODE=columns)")
    log.info("dataset %s: %d SNP columns | rows %s | NaN fraction (train SNPs) %.4f", meta["name"], n_snp,
             {s: len(y[s]) for s in splits}, float(np.isnan(X["train"]).mean()) if n_snp else 0.0)
    sel = meta.get("selection") or {}
    if meta.get("protein") or meta.get("split_seed"):
        log.info("protein %s | gVAMP split seed %s | SNPs chosen by %s", meta.get("protein") or "-", meta.get("split_seed") or "-",
                 "largest |x1| of " + os.path.basename(str(sel.get("file"))) if sel.get("mode") == "effects"
                 else "region table " + os.path.basename(str(sel.get("file"))))
    if cmeta:
        log.info("covariates: %d in the files (%d numerical + %d one-hot blocks) | cov-mode %s", len(cmeta["names"]),
                 len(num_idx), len(blocks), cov_mode)
    log.info("model columns: %d (%d SNP%s)", n_cols, n_snp,
             f" + {len(num_idx)} numerical + {len(blocks)} categorical covariates" if cov_mode == "columns" else "")
    if a.max_columns is not None and n_cols > a.max_columns:
        raise SystemExit(f"ERROR: the model would see {n_cols} columns > MAX_COLUMNS={a.max_columns}. Raise MAX_COLUMNS, "
                         "lower SELECT_MAX_SNPS, or use COV_MODE=residualize (covariates then add no columns).")
    keep = []
    if a.keep_covariates:
        if cov_mode != "columns":
            log.info("--keep-covariates ignored: cov-mode %s (covariates are not model columns)", cov_mode)
        else:
            num_names = [cmeta["names"][j] for j in num_idx]
            bad = [k for k in a.keep_covariates if k not in num_names]
            if bad:
                raise SystemExit(f"ERROR: --keep-covariates {bad} are not numerical covariates of this dataset; "
                                 f"available: {num_names}")
            keep = [f"cov_{k}" for k in a.keep_covariates]
    keep_cov = list(keep)
    if a.keep_top_snps:
        top = top_snp_columns(meta, a.keep_top_snps)
        keep += [snp_names[j] for j in top]
        log.info("--keep-top-snps %d: %d column(s) of the top SNPs by |x1| (%s ... %s)", a.keep_top_snps, len(top),
                 snp_names[top[0]], snp_names[top[-1]])
    n_cat_out = len(cat_names) + sum(k > CATEGORY_COUNT_ABOVE for k in n_levels)  # columns after Kumo's ToNumerical
    wide = len(names) + n_cat_out > KUMO_MAX_COLUMNS
    subsets = None
    if wide:
        keep_set = set(keep)
        free = [c for c in names if c not in keep_set]
        n_slots = KUMO_MAX_COLUMNS - len(keep) - n_cat_out
        if n_slots <= 0:
            raise SystemExit(f"ERROR: {len(keep)} kept + {n_cat_out} categorical columns leave no room in Kumo's "
                             f"{KUMO_MAX_COLUMNS} columns per member")
        subsets = member_subsets(free, keep, a.num_estimators, n_slots, a.seed)
        col_of = {c: i for i, c in enumerate(free)}
        cover = np.bincount([col_of[c] for m in subsets for c in m[len(keep):]], minlength=len(free))
        log.warning("%d columns > %d: each ensemble member gets its own %d%s%s + %d of the other %d columns; with %d "
                    "estimators each of those is used by %d-%d of them (mean %.1f)%s", n_cols, KUMO_MAX_COLUMNS,
                    KUMO_MAX_COLUMNS,
                    (f", always including {', '.join(keep_cov)}" if keep_cov else "")
                    + (f"{' and' if keep_cov else ', always including'} the top {a.keep_top_snps} SNPs"
                       if a.keep_top_snps else ""),
                    f" and the {len(cat_names)} categorical covariate(s)" if cat_names else "", n_slots, len(free),
                    a.num_estimators, cover.min(), cover.max(), cover.mean(),
                    " (--num-estimators auto)" if a.num_estimators_setting == "auto" else "")
    elif keep:
        log.info("%d model columns <= %d: every member sees all of them (kept columns not needed)", n_cols,
                 KUMO_MAX_COLUMNS)
    if n_cols <= KUMO_MAX_COLUMNS and n_cols > 100:
        log.info("note: %d columns is wider than the model's pretraining tables (<= 100 columns)", n_cols)

    ctx_splits = ["train", "val"] if a.context == "train+val" else ["train"]
    if "val" in ctx_splits and "val" not in splits:
        log.warning("--context train+val but the dataset has no val split -> context = train")
        ctx_splits = ["train"]
    query_splits = [s for s in splits if s not in ctx_splits]
    if not query_splits:
        raise SystemExit("ERROR: nothing left to predict (all splits are context)")
    cat = lambda dd: np.concatenate([dd[s] for s in ctx_splits])  # noqa: E731
    Xc, Kc, yc, Snpc = cat(Xm), cat(Km), cat(y), cat(X)
    Cc = cat(C) if C is not None else None
    if len(yc) > a.max_context_rows:
        sub = np.random.default_rng(a.seed).choice(len(yc), a.max_context_rows, replace=False)
        log.warning("context has %d rows -> random subsample of %d", len(yc), a.max_context_rows)
        Xc, Kc, yc, Snpc = Xc[sub], Kc[sub], yc[sub], Snpc[sub]
        Cc = Cc[sub] if Cc is not None else None
    log.info("context = %s: %d rows | predicting: %s", "+".join(ctx_splits), len(yc), {s: len(y[s]) for s in query_splits})

    # ---- baselines (ridge sees the same information as Kumo: SNPs, plus the raw covariates unless cov-mode none)
    preds = {s: {"context_mean": np.full(len(y[s]), yc.mean())} for s in query_splits}
    ridge_info, cov_fit = {}, None
    use_cov = cov_mode != "none"
    if use_cov:
        t = time.time()
        rp, lam, _ = ridge_baseline(Cc, yc, {**{s: C[s] for s in query_splits}, "_context": Cc}, a.seed)
        cov_fit = rp.pop("_context")
        for s in query_splits:
            preds[s]["ridge_cov_only"] = rp[s]
        ridge_info["cov_only_lambda"] = lam
        log.info("covariates-only ridge: lambda=%g, context R2 %.4f (%.1fs)", lam,
                 1 - float(((yc - cov_fit) ** 2).sum() / ((yc - yc.mean()) ** 2).sum()), time.time() - t)
    if not a.no_baseline:
        t = time.time()
        Rc = np.concatenate([Snpc, Cc], 1) if use_cov else Snpc
        Rq = {s: (np.concatenate([X[s], C[s]], 1) if use_cov else X[s]) for s in query_splits}
        rp, lam, cv = ridge_baseline(Rc, yc, Rq, a.seed)
        for s in query_splits:
            preds[s]["ridge"] = rp[s]
        ridge_info.update(lam=lam, cv_mse={str(k): v for k, v in cv.items()})
        log.info("ridge baseline (SNPs%s): lambda=%g chosen by 5-fold CV on the context (%.1fs)",
                 " + covariates" if use_cov else "", lam, time.time() - t)
    target = yc - cov_fit if cov_mode == "residualize" else yc
    if cov_mode == "residualize":
        log.info("residualize: Kumo predicts y - covariate fit (sd %.4f vs y sd %.4f); prediction = covariate fit + Kumo",
                 float(target.std()), float(yc.std()))

    # ---- model: fit = encode the context once
    t = time.time()
    model = sdm.models.KumoTabular(task="regression", size=a.size, pretrained=not a.no_pretrained, device=device)
    if a.no_pretrained:
        log.warning("--no-pretrained: RANDOM weights, predictions are meaningless (pipeline test only)")
    log.info("model KumoTabular-%s: %.1fM parameters, loaded in %.1fs | GPU mem %s",
             a.size, sum(p.numel() for p in model.parameters()) / 1e6, time.time() - t, gb(device))
    xc = table(Xc, names, device, Kc, cat_names, n_levels)
    ycol = table(target[:, None], ["y"], device)
    E = a.num_estimators
    mpf = (E if not wide else WIDE_MEMBERS_PER_FIT) if a.members_per_fit == "auto" else int(a.members_per_fit)
    mpf = max(1, min(mpf, E))
    # one member's table, for the memory estimates (above 500 columns every member is that wide)
    if wide:
        pos = {c: i for i, c in enumerate(names)}
        cols0 = [pos[c] for c in subsets[0]]
        x_est = table(Xc[:, cols0], subsets[0], device, Kc, cat_names, n_levels)
    else:
        x_est = xc

    def autocast():
        return torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp)

    if a.estimator_batch != "auto":
        ebs = int(a.estimator_batch)
    elif device.type == "cuda":
        try:
            from sdm.models.kumo.tabular.batching import estimate_fit_batch_size
            ebs = estimate_fit_batch_size(model, x_est, ycol, memory_budget=int(0.8 * torch.cuda.mem_get_info(device)[0]),
                                          num_estimators=mpf, dtype=amp_dtype)
        except Exception as e:  # noqa: BLE001
            log.warning("could not estimate the estimator batch (%s); using 1", e)
            ebs = 1
    else:
        ebs = 1
    ebs = max(1, min(ebs, mpf))
    if a.query_batch != "auto":
        qb = int(a.query_batch)
    elif device.type == "cuda":
        from sdm.models.kumo.tabular.batching import estimate_predict_batch_size
        qb = min(8192, estimate_predict_batch_size(model, x_est, ycol, memory_budget=int(0.8 * torch.cuda.mem_get_info(device)[0]),
                                                   num_estimators=mpf, estimator_batch_size=ebs, dtype=amp_dtype))
    else:
        qb = 256
    qb = max(1, qb)
    del x_est

    # every member's 999 quantiles for every query row (CPU), combined at the end
    Qm = {s: np.empty((E, len(X[s]), 999), dtype=np.float32) for s in query_splits}
    log.info("%d estimators in %d group(s) of <= %d (each: preprocess + fit, then predict %s) | member outputs held "
             "on the CPU: %.1f GB", E, -(-E // mpf), mpf, "+".join(query_splits),
             sum(q.nbytes for q in Qm.values()) / 2**30)
    timings = dict(fit_s=0.0, **{f"predict_{s}_s": 0.0 for s in query_splits})
    pending = [(i, min(i + mpf, E)) for i in range(0, E, mpf)]
    n_groups = 0
    while pending:
        m0, m1 = pending.pop(0)
        recipe = kumo_recipe(subsets[m0:m1], keep) if wide else kumo_recipe()
        t = time.time()
        try:
            with autocast():
                model.fit(x=xc, y=ycol, num_estimators=m1 - m0, estimator_batch_size=min(ebs, m1 - m0), recipe=recipe,
                          generator=torch.Generator(device=device).manual_seed(a.seed + m0))
        except Exception as e:  # noqa: BLE001
            if not is_oom(e):
                raise
            model.clear()
            torch.cuda.empty_cache()
            if ebs > 1:
                ebs = max(1, ebs // 2)
                log.warning("GPU out of memory in fit (members %d-%d) -> retrying with %d estimators per forward pass",
                            m0 + 1, m1, ebs)
                pending.insert(0, (m0, m1))
            elif m1 - m0 > 1:
                h = m0 + (m1 - m0) // 2
                log.warning("GPU out of memory in fit (members %d-%d) -> splitting the group in two", m0 + 1, m1)
                pending[0:0] = [(m0, h), (h, m1)]
            else:
                raise
            continue
        t_fit = time.time() - t
        timings["fit_s"] += t_fit
        t_pred = {}
        for s in query_splits:
            t, i, nb = time.time(), 0, 0
            while i < len(X[s]):
                j = min(i + qb, len(X[s]))
                try:
                    with autocast():
                        q = model.predict(table(Xm[s][i:j], names, device, Km[s][i:j], cat_names, n_levels)).numerical.float().cpu().numpy()
                except Exception as e:  # noqa: BLE001
                    if not is_oom(e) or qb == 1:
                        raise
                    torch.cuda.empty_cache()
                    qb = max(1, qb // 2)
                    log.warning("GPU out of memory in predict -> query batch %d", qb)
                    continue
                if q.shape != (m1 - m0, j - i, 999):
                    raise RuntimeError(f"unexpected model output shape {q.shape}, expected {(m1 - m0, j - i, 999)}")
                Qm[s][m0:m1, i:j] = q
                i, nb = j, nb + 1
            t_pred[s] = time.time() - t
            timings[f"predict_{s}_s"] += t_pred[s]
        n_groups += 1
        model.clear()
        log.info("members %d-%d of %d: fit %.1fs, predict %s | GPU peak %s", m0 + 1, m1, E, t_fit,
                 ", ".join(f"{s} {v:.1f}s" for s, v in t_pred.items()), gb(device, peak=True))
        if device.type == "cuda":
            torch.cuda.empty_cache()
    log.info("fit (context encoded): %.1fs | %d estimators in %d group(s), %d per forward pass | GPU peak %s",
             timings["fit_s"], E, n_groups, ebs, gb(device, peak=True))

    Q = {}
    for s in query_splits:
        Q[s] = trimmed_mean(Qm[s])
        del Qm[s]
        if cov_mode == "residualize":  # back to the protein scale: add the linear covariate fit
            Q[s] = Q[s] + preds[s]["ridge_cov_only"][:, None].astype(np.float32)
        log.info("predict %s: %d rows, batches of <= %d, %.1fs in total", s, len(Q[s]), qb, timings[f"predict_{s}_s"])
        if not np.isfinite(Q[s]).all():
            log.warning("%s: %d non-finite quantile values", s, int((~np.isfinite(Q[s])).sum()))
        preds[s]["kumo_mean"] = Q[s].mean(1).astype(np.float64)
        preds[s]["kumo_median"] = Q[s][:, IDX["q50"]].astype(np.float64)
        if a.save_quantiles:
            np.save(run_dir / f"quantiles_{s}.npy", Q[s].astype(np.float32))

    # ---- metrics, per-person files
    ref = "ridge" if not a.no_baseline else "context_mean"
    metrics = {}
    log.info("=" * 110)
    log.info("%-5s %-6s %-15s %8s  %-18s %9s %8s %8s %7s %7s %8s", "split", "n", "predictor", "R2", "R2 95% CI",
             "pearson_r", "RMSE", "MAE", "cov50", "cov90", "CRPS")
    for s in query_splits:
        ys = y[s]
        ci, dci = bootstrap_r2(ys, preds[s], a.bootstrap, a.seed, ref) if a.bootstrap > 0 else ({}, {})
        metrics[s] = {"n": len(ys)}
        for k, p in preds[s].items():
            m = point_metrics(ys, p)
            if k.startswith("kumo"):
                m.update(quantile_metrics(ys, Q[s]))
            if k in ci:
                m["r2_ci95"] = ci[k]
            if k in dci:
                m[f"delta_r2_vs_{ref}_ci95"] = dci[k]
            metrics[s][k] = m
            log.info("%-5s %-6d %-15s %8.4f  %-18s %9.4f %8.4f %8.4f %7s %7s %8s", s, len(ys), k, m["r2"],
                     "[%.3f, %.3f]" % tuple(m["r2_ci95"]) if "r2_ci95" in m else "-", m["pearson_r"], m["rmse"], m["mae"],
                     "%.3f" % m["coverage50"] if "coverage50" in m else "-",
                     "%.3f" % m["coverage90"] if "coverage90" in m else "-", "%.4f" % m["crps"] if "crps" in m else "-")
        for k in ("kumo_mean", "kumo_median"):
            if k in dci:
                log.info("%-5s paired bootstrap: R2(%s) - R2(%s) 95%% CI [%+.4f, %+.4f]", s, k, ref, *dci[k])
        err = preds[s]["kumo_mean"] - ys
        pct = [1, 5, 25, 50, 75, 95, 99]
        qs = np.percentile(err, pct)
        metrics[s]["error_kumo_mean"] = dict(mean=float(err.mean()), sd=float(err.std()),
                                             percentiles={str(p): float(v) for p, v in zip(pct, qs)})
        log.info("%-5s error (pred_mean - truth): mean %+.4f sd %.4f | percentiles 1/5/25/50/75/95/99: %s",
                 s, err.mean(), err.std(), " ".join("%+.3f" % v for v in qs))
        cols = ["FID", "IID", "y_true", "pred_mean", "pred_median", "q05", "q25", "q75", "q95", "err_mean", "err_median"]
        has_ridge = "ridge" in preds[s]
        has_cov = "ridge_cov_only" in preds[s]
        if has_cov:
            cols += ["pred_cov_only"]
        if has_ridge:
            cols += ["pred_ridge", "err_ridge"]
        with open(run_dir / f"pred_{s}.tsv", "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for r in range(len(ys)):
                vals = [ys[r], preds[s]["kumo_mean"][r], preds[s]["kumo_median"][r], Q[s][r, IDX["q05"]], Q[s][r, IDX["q25"]],
                        Q[s][r, IDX["q75"]], Q[s][r, IDX["q95"]], err[r], preds[s]["kumo_median"][r] - ys[r]]
                if has_cov:
                    vals += [preds[s]["ridge_cov_only"][r]]
                if has_ridge:
                    vals += [preds[s]["ridge"][r], preds[s]["ridge"][r] - ys[r]]
                fh.write("\t".join(ids[s][r][:2] + [f"{v:.6g}" for v in vals]) + "\n")
        log.info("wrote %s", run_dir / f"pred_{s}.tsv")

    timings["total_s"] = time.time() - t_start
    json.dump(clean(dict(run_name=run_name, dataset=meta["name"], protein=meta.get("protein"), split_seed=meta.get("split_seed"),
                         selection_mode=(meta.get("selection") or {}).get("mode", "regions"),
                         select_max_snps=(meta.get("selection") or {}).get("select_max_snps"), n_columns=n_cols, n_snp_columns=n_snp, cov_mode=cov_mode, size=a.size,
                         num_estimators=a.num_estimators, num_estimators_setting=a.num_estimators_setting,
                         keep_columns=keep_cov, keep_top_snps=a.keep_top_snps, no_snps=a.no_snps, no_snps_reason=a.no_snps_reason,
                         x1_zero=bool(((meta.get("selection") or {}).get("gvamp") or {}).get("fallback")), final_of_job=a.selected_from, final_rule=a.final_rule, rerun_of_job=a.rerun_of, job_group=a.job_group,
                         estimator_batch=ebs, members_per_fit=mpf, member_groups=n_groups,
                         member_columns="own subset per member" if wide else "all", query_batch=qb, context=ctx_splits,
                         context_rows=int(len(yc)), amp=a.amp, pretrained=not a.no_pretrained, seed=a.seed,
                         metrics=metrics, ridge=ridge_info, timings=timings, gpu_peak_gb=gpu_gb(device, peak=True), env=env)),
              open(run_dir / "metrics.json", "w"), indent=2, allow_nan=False)
    log.info("=" * 110)
    log.info("done in %.1fs | GPU peak %s | results in %s", timings["total_s"], gb(device, peak=True), run_dir)


if __name__ == "__main__":
    main()
