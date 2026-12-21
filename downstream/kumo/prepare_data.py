#!/usr/bin/env python3
"""
prepare_data.py - PLINK BED + SNP selection + phenotype + split ids -> model-ready dataset.

Normally called by prepare.sh, which fills in all arguments from config.sh. Needs numpy only.

Every .bim row that is selected becomes one feature column holding its raw value (0/1/2, NaN = missing).
One-hot BEDs are not decoded: the _oh0/_oh1/_oh2 rows of a SNP are simply three columns.

Two ways to choose the rows:

A. --x1 <gVAMP iterate> (SELECTION_MODE=effects): the --select-max-snps rows with the largest |x1| are taken.
   The file is gVAMP's raw float64 vector {out_dir}{est_name}_it_{N}.bin (x1_hat; {est_name}_x2_hat_it_{N}.bin is
   x2_hat), one value per .bim row of --bed, in .bim order. With --x1-log, {iter} in the --x1 path is replaced by the
   iteration that gVAMP selected, and {est} by the estimate name (log file <est_name>_gvamp_output.log); several
   matching logs + {est}: the run with the best validation R2. Read like the eval code (parse_logs.py) from the
   log's model-selection summary:
       Best validation R2 = 0.4537 at iteration 3 using x2_hat
       Corresponding test R2 = 0.4119
   The x1 vector must have exactly one value per .bim row of --bed (checked).

B. --selection <file> (SELECTION_MODE=regions), two accepted formats:

  1. Region table, e.g. gVAMP's *.selection_full_bp.tsv (tab-separated, header with chrom/start/end):
         rank  gene_id  gene_name  chrom  start  end  score  n_snps  n_novel  cumulative
     A region covers every .bim row with start <= bp <= end. --region-pad widens gene rows (not intergenic_* rows).

  2. SNP list, one entry per line, in order of importance:
         8 143760000  /  chr8 143760000  /  8:143760000    every .bim row at that position
         rs2294008                                          that variant (a base ID also matches its _oh0/1/2 rows)

Two steps, two BEDs (they may be the same):
  selection  entries are taken in order, counting their rows in --select-bed (e.g. the 880k BED); rows already taken by
             an earlier, overlapping entry count once (like n_novel). Selection stops before the first entry that would
             push the count over --select-max-snps. The table's own n_snps is only used as a cross-check in the log.
  data       every row of the used entries in --bed (e.g. the 8M BED) becomes a column. If that is more than
             --max-columns, the script stops with an error. Above 500 columns Kumo itself gives each ensemble member a
             different 500-column subset.

Split: individuals are assigned by IID from the --train-ids / --val-ids / --test-ids files
(gVAMP's seed<N>_{train,val,test}.ids, "FID IID" per line). Genotype rows from all --bed prefixes are pooled first.

Output: <out-dir>/<name>/
    dataset.npz      X_train y_train X_val y_val X_test y_test  (X float16 = exact 0/1/2/NaN, y float32; rows in .ids-file order)
    ids_<split>.tsv  FID IID of every row
    columns.tsv      one line per feature column (variant, chr, pos, alleles, source entry, value counts)
    selection.tsv    regions: one line per selection entry (counts in the file vs found in this BED, used / dropped)
                     effects: the largest |x1| in rank order (used ones and the next 100)
    covariates.tsv   (with --cov) each covariate and whether it is numerical or part of a one-hot block
    meta.json        all settings and counts
    prepare.log      text log of this run
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import platform
import re
import sys
import time
from bisect import bisect_left, bisect_right
from datetime import datetime
from pathlib import Path

import numpy as np

log = logging.getLogger("prepare")

CHR_RE = re.compile(r"^(?:chr)?([0-9]{1,2}|X|Y|XY|MT|M)$", re.IGNORECASE)
CHRPOS_RE = re.compile(r"^(?:chr)?([0-9]{1,2}|X|Y|XY|MT|M):([0-9]+)$", re.IGNORECASE)
HEADER_WORDS = {"snp", "id", "rsid", "variant", "variant_id", "marker", "chr", "chrom", "#chrom"}
CHR_ALIASES = {"23": "X", "24": "Y", "25": "XY", "26": "MT", "M": "MT"}
MISSING_TOKENS = {"NA", "NAN", ".", ""}
# PLINK 1 .bed 2-bit codes -> count of the A1 allele (.bim column 5); 01 = missing
_LUT = np.array([2, np.nan, 1, 0], dtype=np.float32)
_SHIFTS = np.array([0, 2, 4, 6], dtype=np.uint8)


def die(msg: str):
    log.error(msg)
    raise SystemExit(f"ERROR: {msg}")


def norm_chr(c: str) -> str:
    c = c.strip()
    if c.lower().startswith("chr"):
        c = c[3:]
    c = c.upper()
    return CHR_ALIASES.get(c, c)


def setup_logging(path: Path) -> None:
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, mode="w")):
        h.setFormatter(fmt)
        log.addHandler(h)


# ----------------------------------------------------------------------------- selection
def _int_or_none(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def read_region_table(path: str, lines: list[str], region_pad: int) -> list[dict]:
    """selection_full_bp.tsv-style table -> region entries in rank order."""
    header_i = next(i for i, l in enumerate(lines) if l.strip() and not l.startswith("#"))
    sep = "\t" if "\t" in lines[header_i] else None
    hdr = [h.strip().lower() for h in lines[header_i].split(sep)]
    col = {h: i for i, h in enumerate(hdr)}
    cchr = col.get("chrom", col.get("chr"))
    entries = []
    for ln, line in enumerate(lines[header_i + 1:], header_i + 2):
        if not line.strip() or line.startswith("#"):
            continue
        f = [x.strip() for x in line.split(sep)]
        if len(f) < len(hdr):
            f += [""] * (len(hdr) - len(f))
        get = lambda k: f[col[k]] if k in col else ""  # noqa: E731
        c, s, e = f[cchr], _int_or_none(f[col["start"]]), _int_or_none(f[col["end"]])
        if not c or s is None or e is None or e < s:
            die(f"{path}:{ln}: bad region (chrom={c!r}, start={f[col['start']]!r}, end={f[col['end']]!r})")
        gid, gname = get("gene_id"), get("gene_name")
        intergenic = gid.lower().startswith("intergenic") or (not gname and not gid)
        pad = 0 if intergenic else region_pad
        rank = _int_or_none(get("rank"))
        name = gname or gid or f"region{len(entries) + 1}"
        entries.append(dict(
            kind="region", key=len(entries), chr=norm_chr(c), start=max(0, s - pad), end=e + pad,
            rank=rank if rank is not None else len(entries) + 1, name=name, gene_id=gid,
            file_n_snps=_int_or_none(get("n_snps")), file_n_novel=_int_or_none(get("n_novel")),
            label=f"#{rank if rank is not None else len(entries) + 1} {name} {norm_chr(c)}:{s}-{e}",
        ))
    if not entries:
        die(f"no regions in {path}")
    entries.sort(key=lambda x: x["rank"])
    for k, e in enumerate(entries):  # keys follow rank order
        e["key"] = k
    return entries


def read_snp_list(path: str, lines: list[str]) -> list[dict]:
    entries, seen = [], set()
    for ln, raw in enumerate(lines, 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        tok = [t for t in re.split(r"[\s,;]+", line) if t]
        e = None
        if len(tok) >= 2 and CHR_RE.match(tok[0]) and tok[1].isdigit():
            c, p = norm_chr(tok[0]), int(tok[1])
            e = dict(kind="pos", key=(c, p), label=f"{c}:{p}")
        elif len(tok) == 1 and (m := CHRPOS_RE.match(tok[0])):
            c, p = norm_chr(m.group(1)), int(m.group(2))
            e = dict(kind="pos", key=(c, p), label=f"{c}:{p}")
        elif len(tok) == 1 and tok[0].lower() not in HEADER_WORDS:
            e = dict(kind="id", key=tok[0], label=tok[0])
        elif not entries and tok[0].lower() in HEADER_WORDS:
            continue  # header line
        else:
            die(f"{path}:{ln}: cannot parse {line!r}; expected 'chr pos', a variant ID, or a region table")
        if (e["kind"], e["key"]) in seen:
            log.warning("selection entry %s listed twice (second ignored)", e["label"])
            continue
        seen.add((e["kind"], e["key"]))
        entries.append(e)
    if not entries:
        die(f"no SNPs found in selection file {path}")
    return entries


def read_selection(path: str, region_pad: int) -> tuple[list[dict], str]:
    with open(path) as fh:
        lines = fh.read().splitlines()
    first = next((l for l in lines if l.strip() and not l.startswith("#")), "")
    hdr = {h.strip().lower() for h in re.split(r"\t|\s+", first)}
    if {"start", "end"} <= hdr and ("chrom" in hdr or "chr" in hdr):
        return read_region_table(path, lines, region_pad), "regions"
    return read_snp_list(path, lines), "snps"


class RegionIndex:
    """Which region entries contain (chr, bp)? Regions per chromosome sorted by start; bisect on a window."""

    def __init__(self, entries: list[dict]):
        by: dict[str, list] = {}
        for e in entries:
            if e["kind"] == "region":
                by.setdefault(e["chr"], []).append((e["start"], e["end"], e["key"]))
        self.idx = {}
        for c, lst in by.items():
            lst.sort()
            self.idx[c] = ([s for s, _, _ in lst], lst, max(e - s for s, e, _ in lst),
                           min(s for s, _, _ in lst), max(e for _, e, _ in lst))

    def __bool__(self):
        return bool(self.idx)

    def find(self, c: str, p: int):
        t = self.idx.get(c)
        if t is None:
            return ()
        starts, lst, maxlen, lo, hi = t
        if p < lo or p > hi:
            return ()
        return [k for s, e, k in lst[bisect_left(starts, p - maxlen):bisect_right(starts, p)] if e >= p]


# ----------------------------------------------------------------------------- other inputs
def read_ids(path: str) -> list[str]:
    """gVAMP .ids file ('FID IID' per line) or a one-column IID list -> IIDs in file order."""
    iids = []
    with open(path) as fh:
        for line in fh:
            t = line.split()
            if not t or t[0].startswith("#"):
                continue
            iids.append(t[1] if len(t) >= 2 else t[0])
    if iids and iids[0].upper() == "IID":
        iids = iids[1:]
    if len(set(iids)) != len(iids):
        die(f"{path} contains duplicate IIDs")
    return iids


def read_phen(paths: list[str]):
    """'FID IID value' files -> {IID: value}; NA / NaN / -9 are skipped."""
    y: dict[str, float] = {}
    n_missing = 0
    for path in paths:
        with open(path) as fh:
            for ln, line in enumerate(fh, 1):
                t = line.split()
                if not t:
                    continue
                if len(t) < 3:
                    die(f"{path}:{ln}: expected 'FID IID value', got {line.strip()!r}")
                try:
                    v = float(t[2])
                except ValueError:
                    if t[2].upper() in MISSING_TOKENS:
                        n_missing += 1
                        continue
                    if ln == 1:
                        continue  # header
                    die(f"{path}:{ln}: cannot parse phenotype value {t[2]!r}")
                if not np.isfinite(v) or v == -9.0:
                    n_missing += 1
                    continue
                if t[1] in y and y[t[1]] != v:
                    die(f"IID {t[1]} has two different phenotype values")
                y[t[1]] = v
    return y, n_missing


def read_cov(paths: list[str]):
    """Covariate files 'FID IID v1 v2 ...' (header optional), pooled by IID -> ({IID: (file index, values)}, names)."""
    cov: dict[str, tuple[int, np.ndarray]] = {}
    names = None
    for fi, path in enumerate(paths):
        with open(path) as fh:
            for ln, line in enumerate(fh, 1):
                t = line.split()
                if not t:
                    continue
                try:
                    v = np.array([float(x) if x.upper() not in MISSING_TOKENS else np.nan for x in t[2:]], dtype=np.float32)
                except ValueError:
                    if ln == 1:
                        hdr = t[2:]
                        if names is not None and hdr != names:
                            die(f"{path}: header differs from the first covariate file")
                        names = hdr
                        continue
                    die(f"{path}:{ln}: non-numeric covariate value")
                if names is None:
                    names = [f"cov{j + 1:03d}" for j in range(len(v))]
                if len(v) != len(names):
                    die(f"{path}:{ln}: {len(v)} covariates, expected {len(names)}")
                if t[1] in cov:
                    die(f"IID {t[1]} appears in more than one covariate file / twice")
                cov[t[1]] = (fi, v)
    if not cov:
        die("covariate files are empty")
    return cov, names


def compact_covariates(C: np.ndarray, file_idx: np.ndarray):
    """Find runs of adjacent, mutually exclusive 0/1 columns (one-hot blocks; works on raw 0/1 or standardized data,
    also if each file was standardized separately) -> (numerical column indices, [categorical blocks]).
    A block becomes one categorical column: code k = column k of the block is 'on', 0 = none of them. Lossless."""
    n, p = C.shape
    binary = np.zeros(p, dtype=bool)
    for j in range(p):
        ok = True
        for f in np.unique(file_idx):
            vals = C[file_idx == f, j]
            if len(np.unique(vals[~np.isnan(vals)])) > 2:
                ok = False
                break
        binary[j] = ok
    on = np.nan_to_num(C, nan=-1.0) > 0  # a standardized or raw 0/1 column is > 0 exactly where it is 1
    numerical, blocks, j = [], [], 0
    while j < p:
        if not binary[j]:
            numerical.append(j)
            j += 1
            continue
        block, used = [j], on[:, j].copy()
        k = j + 1
        while k < p and binary[k] and not (used & on[:, k]).any():
            block.append(k)
            used |= on[:, k]
            k += 1
        if len(block) >= 2:
            blocks.append(block)
        else:
            numerical.append(j)
        j = k
    return numerical, blocks


# ----------------------------------------------------------------------------- gVAMP effects (x1)
# model-selection summary that gVAMP prints at the end of a run (same pattern as the eval code's parse_logs.py)
BEST_RE = re.compile(r"Best validation R2 = ([\d.e+-]+) at iteration (\d+) using (\S+)\s*\n"
                     r"(?:Corresponding test R2 = ([\d.e+-]+))?")
ITER_RE = re.compile(r"^\s*(\d+)\s+\|\s+(\S+)\s+(\S+)\s+\|", re.MULTILINE)   # it | val_x1 val_x2 | ...
# written after every iteration, also by a run that is killed before its model-selection summary
EVAL_RE = re.compile(r"\[eval\]\s+it=(\d+)\s+val_R2\(x1=([^,\s]+),\s*x2=([^)\s]+)\)\s+"
                     r"test_R2\(x1=([^,\s]+),\s*x2=([^)\s]+)\)")
OUT_RE = re.compile(r"filepath_out is\s+(\S+)")                                 # iterate files gVAMP wrote


def _floats(*xs):
    try:
        return tuple(float(x) for x in xs)
    except ValueError:
        return None


def parse_gvamp_log(path: str, allow_unfinished: bool = False):
    """-> (summary dict or None, number of per-iteration rows, iterate paths written).
    allow_unfinished: a log without the model-selection summary (the run was killed, e.g. at its time limit) still
    gives a summary if it has '[eval] it=N val_R2(x1=.., x2=..)' lines: the best of the evaluated iterations, chosen
    like gVAMP does (validation R2 over x1_hat and x2_hat)."""
    text = Path(path).read_text(errors="replace")
    found = list(BEST_RE.finditer(text))
    outs = OUT_RE.findall(text)
    evals = {}
    for it, *v in EVAL_RE.findall(text):               # an appended rerun: its rows win
        f = _floats(*v)
        if f:
            evals[int(it)] = f                          # (val_x1, val_x2, test_x1, test_x2)
    table = {}
    for it, v1, v2 in ITER_RE.findall(text):
        f = _floats(v1, v2)
        if f:
            table[int(it)] = f
    if not table:
        table = {i: v[:2] for i, v in evals.items()}
    n_rows = max(len(table), len(evals))
    if not found:
        cand = [(v[k], -i, i, est) for i, v in evals.items() for k, est in ((0, "x1_hat"), (1, "x2_hat")) if v[k] == v[k]]
        if not (allow_unfinished and cand):
            return None, n_rows, outs
        val, _, it, est = max(cand)                     # best validation R2; the earliest iteration on ties
        return dict(log=path, val_r2=val, iteration=it, estimator=est,
                    test_r2=evals[it][2 if est == "x1_hat" else 3], n_iterations_logged=n_rows, table=table,
                    unfinished=True, last_evaluated_iteration=max(evals)), n_rows, outs
    m = found[-1]
    if len({(x[1], x[2], x[3]) for x in found}) > 1:
        log.warning("%s has %d different model-selection summaries (appended reruns?); the last one is used", path, len(found))
    return dict(log=path, val_r2=float(m[1]), iteration=int(m[2]), estimator=m[3],
                test_r2=float(m[4]) if m[4] else None, n_iterations_logged=n_rows, table=table), n_rows, outs


LOG_SUFFIX = "_gvamp_output.log"


def est_of(log_path: str) -> str:
    """gVAMP writes <est_name>_gvamp_output.log next to <out_dir><est_name>_it_<N>.bin -> est_name."""
    b = os.path.basename(log_path)
    if not b.endswith(LOG_SUFFIX):
        die(f"X1_FILE uses {{est}}, but the log {b} is not named <est_name>{LOG_SUFFIX}; write the estimate name into "
            "X1_FILE instead of {est}")
    return b[: -len(LOG_SUFFIX)]


X1_RULES = ("gvamp-iteration", "x1-best", "gvamp-best")


def resolve_x1(template: str, log_pattern: str | None, rule: str = "gvamp-iteration", allow_unfinished: bool = False):
    """X1 path template + gVAMP log (glob) -> (path of the iterate to use, info).
    {iter} = the iteration gVAMP selected (best validation R2), {est} = the estimate name from the log's file name.
    Several matching logs: with {est} the one with the best validation R2 is used (as in the eval code, parse_logs.best);
    without {est} they must agree on the iteration.
    rule: gvamp-iteration = x1_hat at the iteration gVAMP selected (its best validation R2 over x1_hat and x2_hat);
          x1-best         = x1_hat at the iteration where x1_hat itself has the best validation R2 (per-iteration table);
          gvamp-best      = gVAMP's selected estimate itself: x1_hat or x2_hat (<est>_x2_hat_it_N.bin) of that iteration"""
    if not log_pattern:
        if "{iter}" in template or "{est}" in template:
            die(f"--x1 {template} contains {{iter}} / {{est}} but no --x1-log is given")
        if not os.path.isfile(template):
            die(f"x1 file not found: {template}")
        log.info("x1: %s (fixed file, no log)", template)
        return template, dict(log=None, iteration=None, estimator=None, val_r2=None, test_r2=None)
    if "{iter}" not in template:
        die(f"--x1 {template} has no {{iter}}: with --x1-log the iteration comes from the log (..._it_{{iter}}.bin)")
    files = sorted(f for f in glob.glob(os.path.expanduser(log_pattern)) if os.path.isfile(f))
    if not files:
        die(f"no gVAMP log matches X1_LOG={log_pattern}")
    parsed, skipped = [], []
    for f in files:
        info, n_rows, o = parse_gvamp_log(f, allow_unfinished)
        if info:
            info["outs"] = o
            parsed.append(info)
        else:
            skipped.append((f, n_rows))
    if not parsed:
        die(f"no 'Best validation R2 = ... at iteration N using ...' line in {[os.path.basename(f) for f in files]} "
            f"({max(n for _, n in skipped)} per-iteration rows found): the gVAMP run did not finish, or X1_LOG is not its log"
            + ("; X1_UNFINISHED=1 takes the best of its evaluated iterations" if max(n for _, n in skipped) else ""))
    for f, n_rows in skipped:
        log.warning("ignored %s: no model-selection summary in it (%d per-iteration rows)", f, n_rows)
    if "{est}" in template:
        parsed.sort(key=lambda p: -p["val_r2"])
        if len(parsed) > 1:
            log.info("%d gVAMP runs match X1_LOG; the one with the best validation R2 is used:", len(parsed))
            for p in parsed:
                log.info("  val R2 %.4f  test R2 %s  iteration %2d  %s", p["val_r2"],
                         "NA" if p["test_r2"] is None else f"{p['test_r2']:.4f}", p["iteration"], os.path.basename(p["log"]))
        best = parsed[0]
        best["est"] = est_of(best["log"])
    else:
        if len({p["iteration"] for p in parsed}) > 1:
            die("X1_LOG matches logs of different gVAMP runs (different best iterations): "
                + "; ".join(f"{os.path.basename(p['log'])} -> iteration {p['iteration']}" for p in parsed)
                + ". Make X1_LOG match only the log of the run that wrote X1_FILE, or use {est} in X1_FILE to take the best.")
        best = parsed[0]
    if best.get("unfinished"):
        log.warning("%s: the gVAMP run did not finish (no model-selection summary; last evaluated iteration %d): "
                    "the best of its %d evaluated iterations is used", best["log"], best["last_evaluated_iteration"],
                    best["n_iterations_logged"])
    template = template.replace("{est}", best.get("est", "{est}"))
    use_iter, kind = best["iteration"], "x1_hat"
    table = best.get("table") or {}
    if rule == "x1-best":
        ok = {i: v for i, v in table.items() if v[0] == v[0]}
        if not ok:
            die(f"X1_RULE=x1-best needs the per-iteration table (it | val_x1 val_x2 | ...) in {best['log']}; none found")
        use_iter = max(sorted(ok), key=lambda i: ok[i][0])        # earliest iteration with x1's best val R2
    elif rule == "gvamp-best" and best["estimator"] == "x2_hat":
        kind = "x2_hat"
    path = template.replace("{iter}", str(use_iter))
    if kind == "x2_hat":
        path = re.sub(r"_it_(\d+)\.bin$", r"_x2_hat_it_\1.bin", path)
    log.info("gVAMP log %s%s: best validation R2 %.4f at iteration %d using %s (test R2 %s)", best["log"],
             f" (+{len(parsed) - 1} more log(s) agreeing)" if len(parsed) > 1 and "est" not in best else "",
             best["val_r2"], best["iteration"], best["estimator"],
             "NA" if best["test_r2"] is None else f"{best['test_r2']:.4f}")
    if not os.path.isfile(path):
        avail = sorted(os.path.basename(f) for f in glob.glob(template.replace("{iter}", "*")))
        die(f"{path} not found (iteration {use_iter}, X1_RULE {rule}). Files matching X1_FILE: "
            f"{avail[:6]}{' ...' if len(avail) > 6 else ''}{'' if avail else ' none'}")
    outs = best["outs"] if "est" in best else [o for p in parsed for o in p["outs"]]
    if kind == "x1_hat" and outs and os.path.basename(path) not in {os.path.basename(o) for o in outs}:
        log.warning("the log says gVAMP wrote e.g. %s, not %s: are X1_FILE and X1_LOG from the same run?",
                    os.path.basename(outs[0]), os.path.basename(path))
    kind = "x2_hat" if "x2_hat" in os.path.basename(path) else "x1_hat"
    v_used = table.get(use_iter, (None, None))
    log.info("SNPs ranked by %s of iteration %d (X1_RULE %s%s): %s", kind, use_iter, rule,
             f"; its val R2 {v_used[0 if kind == 'x1_hat' else 1]:.4f}" if v_used[0] is not None else "", path)
    if rule == "gvamp-iteration" and best["estimator"] != kind:
        log.info("  (gVAMP's own best estimator at that iteration is %s)", best["estimator"])
    best = {k: v for k, v in best.items() if k not in ("outs", "table")}
    best.update(rule=rule, used_iteration=use_iter, used_estimate=kind,
                used_val_r2=v_used[0 if kind == "x1_hat" else 1])
    best["candidates"] = [dict(log=p["log"], val_r2=p["val_r2"], iteration=p["iteration"]) for p in parsed]
    return path, best


def load_x1(path: str) -> np.ndarray:
    size = os.path.getsize(path)
    if size == 0 or size % 8:
        die(f"{path}: {size} bytes is not a whole number of float64 values")
    beta = np.fromfile(path, dtype=np.float64)
    bad = int((~np.isfinite(beta)).sum())
    if bad:
        die(f"{path}: {bad} non-finite values (a diverged gVAMP iterate?)")
    return beta


def strip_oh(vid: str) -> str:
    """rs123_oh2 -> rs123: the one-hot channel rows of a SNP share its base ID."""
    return vid[:-4] if len(vid) > 4 and vid[-4:-1] == "_oh" and vid[-1].isdigit() else vid


def read_bim(prefix: str) -> dict:
    """Whole .bim -> dict of lists: id, chr (normalised), pos, a1, a2."""
    out = dict(id=[], chr=[], pos=[], a1=[], a2=[])
    cache: dict[str, str] = {}
    with open(f"{prefix}.bim") as fh:
        for row, line in enumerate(fh):
            p = line.split()
            if len(p) < 6:
                die(f"{prefix}.bim row {row}: expected 6 columns")
            c = cache.get(p[0])
            if c is None:
                c = cache[p[0]] = norm_chr(p[0])
            out["id"].append(p[1]); out["chr"].append(c); out["pos"].append(int(p[3]))
            out["a1"].append(p[4]); out["a2"].append(p[5])
    return out


def snp_scores(beta: np.ndarray, ids: list[str]):
    """Group .bim rows into SNPs (one-hot rows -> their SNP) and score each SNP by the L2 norm of its x1 values.
    -> (snp of each row, base IDs, first row of each SNP, rows per SNP, score). Without one-hot rows: score = |x1|."""
    first: dict[str, int] = {}
    bases, first_row = [], []
    snp_of_row = np.empty(len(ids), dtype=np.int64)
    for r, vid in enumerate(ids):
        b = strip_oh(vid)
        k = first.get(b)
        if k is None:
            k = first[b] = len(bases)
            bases.append(b)
            first_row.append(r)
        snp_of_row[r] = k
    n = len(bases)
    score = np.sqrt(np.bincount(snp_of_row, weights=beta.astype(np.float64) ** 2, minlength=n))
    return snp_of_row, bases, np.array(first_row), np.bincount(snp_of_row, minlength=n), score


def bim_records(prefix: str, rows: set) -> tuple[int, dict]:
    """-> (number of .bim rows, {row: record} for the requested rows)."""
    recs, n = {}, 0
    with open(f"{prefix}.bim") as fh:
        for row, line in enumerate(fh):
            n = row + 1
            if row in rows:
                p = line.split()
                if len(p) < 6:
                    die(f"{prefix}.bim row {row}: expected 6 columns")
                recs[row] = dict(row=row, chr=norm_chr(p[0]), pos=int(p[3]), id=p[1], a1=p[4], a2=p[5])
    return n, recs


def map_snps(prefix: str, cand, bases, xb, first_row, k: int):
    """Find the candidate SNPs (rank order) in another BED: by variant ID (rsX matches rsX and rsX_oh0/1/2), else by
    chr:pos with the same two alleles. Stops after k SNPs are found. -> (n .bim rows, [(snp, how, [records])], stats)."""
    entries = []
    for snp in cand:
        r = first_row[snp]
        entries.append(dict(kind="id", key=bases[snp]))
        entries.append(dict(kind="pos", key=(xb["chr"][r], xb["pos"][r])))
    n_var, hits = scan_bim(prefix, entries)
    found, st = [], dict(by_id=0, by_pos=0, missing=0, ambiguous=0, pos_mismatch=[], considered=0)
    for snp in cand:
        if len(found) == k:
            break
        st["considered"] += 1
        r = first_row[snp]
        alle = {xb["a1"][r], xb["a2"][r]}
        recs = hits.get(("id", bases[snp]), [])
        how = "id"
        if len(recs) > 1 and all(strip_oh(x["id"]) == x["id"] for x in recs):  # duplicated ID in a dosage BED
            same = [x for x in recs if {x["a1"], x["a2"]} == alle]
            recs = (same or recs)[:1]
        if recs:
            if any((x["chr"], x["pos"]) != (xb["chr"][r], xb["pos"][r]) for x in recs):
                st["pos_mismatch"].append(f"{bases[snp]} {xb['chr'][r]}:{xb['pos'][r]} vs {recs[0]['chr']}:{recs[0]['pos']}")
            st["by_id"] += 1
        else:
            how = "pos"
            recs = [x for x in hits.get(("pos", (xb["chr"][r], xb["pos"][r])), []) if {x["a1"], x["a2"]} == alle]
            if len({strip_oh(x["id"]) for x in recs}) > 1:
                st["ambiguous"] += 1
                found.append((snp, "ambiguous", []))
                continue
            if recs:
                st["by_pos"] += 1
            else:
                st["missing"] += 1
                found.append((snp, "not found", []))
                continue
        found.append((snp, how, recs))
    return n_var, found, st


def log_effects(beta, score, order, bases, first_row, n_rows, xb, chosen, status, x1_path, k):
    """Log the ranking; -> (selection.tsv lines, meta). chosen = SNPs used (rank order); status[snp] = (how, n data rows)."""
    total = float((beta.astype(np.float64) ** 2).sum())
    shown = order[:min(len(order), max([0] + [int(np.flatnonzero(order == s)[0]) for s in chosen[-1:]]) + 101)]
    cum = np.cumsum(score[shown] ** 2) / total
    used = set(int(s) for s in chosen)
    held = float((score[list(used)] ** 2).sum() / total) if used else 0.0
    by_chr: dict[str, int] = {}
    for s in chosen:
        c = xb["chr"][first_row[s]]
        by_chr[c] = by_chr.get(c, 0) + 1
    log.info("x1: %d rows = %d SNPs (%s rows per SNP), %d SNPs with x1 != 0; SNP score = |x1| (L2 norm over its rows)",
             len(beta), len(bases), "/".join(str(v) for v in sorted(set(n_rows.tolist()))), len(order))
    if chosen:
        log.info("the %d SNPs taken (of the %d asked for) go down to score %.4g and hold %.1f%% of sum(x1^2)",
                 len(chosen), k, score[chosen[-1]], 100 * held)
    log.info("chromosomes of the taken SNPs: %s", ", ".join(f"chr{c} {n}" for c, n in sorted(by_chr.items(), key=lambda t: -t[1])))
    log.info("  %5s  %-24s %-16s %5s %11s %9s  %s", "rank", "SNP", "chr:pos", "rows", "score", "cum_x1^2", "status")
    idx = list(range(min(len(shown), 12))) + [i for i, s in enumerate(shown) if int(s) not in used][:3]
    last_used = max([i for i, s in enumerate(shown) if int(s) in used], default=-1)
    idx += list(range(max(12, last_used - 1), last_used + 1))
    prev = -1
    for i in sorted(set(idx)):
        if i > prev + 1:
            log.info("  ...")
        prev = i
        s_ = int(shown[i])
        r = first_row[s_]
        how, nd = status.get(s_, ("", 0))
        st = "used" if s_ in used else (how if how in ("not found", "ambiguous") else "not used")
        log.info("  %5d  %-24s %-16s %5d %11.4g %8.1f%%  %s%s", i + 1, bases[s_][:24], f"{xb['chr'][r]}:{xb['pos'][r]}",
                 n_rows[s_], score[s_], 100 * cum[i], st, f" ({how}, {nd} data row(s))" if s_ in used and how != "same BED" else "")
    rows = []
    for i, s_ in enumerate(shown):
        s_ = int(s_)
        r = first_row[s_]
        how, nd = status.get(s_, ("", 0))
        st = "used" if s_ in used else (how if how in ("not found", "ambiguous") else "not used")
        x1v = f"{beta[r]:.6g}" if n_rows[s_] == 1 else ""
        rows.append(f"{i + 1}\t{bases[s_]}\t{xb['chr'][r]}\t{xb['pos'][r]}\t{n_rows[s_]}\t{x1v}\t{score[s_]:.6g}\t{cum[i]:.6f}\t"
                    f"{how if s_ in used else ''}\t{nd if s_ in used else ''}\t{st}\n")
    meta = dict(file=x1_path, n_values=int(len(beta)), n_snps=len(bases), n_nonzero=int(len(order)), n_asked=k,
                n_taken=len(chosen), score_cutoff=float(score[chosen[-1]]) if chosen else None, x1_sq_fraction=held,
                chromosomes=by_chr)
    return rows, meta


# ----------------------------------------------------------------------------- PLINK
def read_fam(prefix: str) -> list[tuple[str, str]]:
    with open(f"{prefix}.fam") as fh:
        return [(t[0], t[1]) for t in (line.split() for line in fh) if t]


def scan_bim(prefix: str, entries: list[dict]):
    """Stream the .bim once -> (n_rows, {(kind, key): [row records in .bim order]})."""
    pos_targets = {(e["key"][0], str(e["key"][1])) for e in entries if e["kind"] == "pos"}
    id_targets = {e["key"] for e in entries if e["kind"] == "id"}
    regions = RegionIndex(entries)
    hits: dict[tuple, list] = {}
    chr_cache: dict[str, str] = {}
    row = -1
    with open(f"{prefix}.bim") as fh:
        for row, line in enumerate(fh):
            p = line.split(None, 4)
            if len(p) < 5:
                if not line.strip():
                    continue
                die(f"{prefix}.bim row {row}: expected 6 columns")
            c = chr_cache.get(p[0])
            if c is None:
                c = chr_cache[p[0]] = norm_chr(p[0])
            matched = []
            if regions:
                matched += [("region", k) for k in regions.find(c, int(p[3]))]
            if pos_targets and (c, p[3]) in pos_targets:
                matched.append(("pos", (c, int(p[3]))))
            if id_targets:
                vid = p[1]
                if vid in id_targets:
                    matched.append(("id", vid))
                elif len(vid) > 4 and vid[-4:-1] == "_oh" and vid[:-4] in id_targets:
                    matched.append(("id", vid[:-4]))
            if matched:
                alleles = p[4].split()
                rec = dict(row=row, chr=c, pos=int(p[3]), id=p[1], a1=alleles[0], a2=alleles[1] if len(alleles) > 1 else "")
                for m in matched:
                    hits.setdefault(m, []).append(rec)
    return row + 1, hits


def choose_entries(entries, hits, cap):
    """Selection rule, counted on the selection BED: walk the entries in order, adding each entry's rows that are not
    already taken; stop before the first entry that would push the total over `cap`. -> per-entry stats."""
    used_rows, stats, stopped, total = set(), [], False, 0
    for e in entries:
        recs = hits.get((e["kind"], e["key"]), [])
        novel = [r for r in recs if r["row"] not in used_rows]
        st = dict(entry=e["label"], found=len(recs), novel=len(novel),
                  file_n_snps=e.get("file_n_snps"), file_n_novel=e.get("file_n_novel"))
        if stopped:
            st["status"] = "dropped (cap)"
        elif not recs:
            st["status"] = "not found"
        elif total + len(novel) > cap:
            st["status"] = "dropped (cap)"
            stopped = True
        else:
            st["status"] = "used"
            total += len(novel)
            used_rows.update(r["row"] for r in novel)
        st["cumulative"] = total
        stats.append(st)
    return stats


def collect_columns(entries, stats, hits):
    """Every data-BED row of the used entries (entry order, .bim order within an entry, no duplicates)."""
    cols, used_rows = [], set()
    for e, st in zip(entries, stats):
        if st["status"] != "used":
            continue
        recs = hits.get((e["kind"], e["key"]), [])
        new = [r for r in recs if r["row"] not in used_rows]
        st["data_found"], st["data_new"] = len(recs), len(new)
        for r in new:
            cols.append(dict(r, entry=e["label"]))
            used_rows.add(r["row"])
    return cols


def open_bed(prefix: str, n_ind: int, n_var: int) -> np.memmap:
    path = f"{prefix}.bed"
    with open(path, "rb") as fh:
        magic = fh.read(3)
    if magic[:2] != b"\x6c\x1b":
        die(f"{path} is not a PLINK 1 .bed file")
    if magic[2] != 1:
        die(f"{path} is individual-major; rewrite it with `plink --make-bed`")
    bpv = (n_ind + 3) // 4
    if os.path.getsize(path) != 3 + n_var * bpv:
        die(f"{path}: file size does not match {n_ind} individuals x {n_var} variants (.bed/.bim/.fam mismatch?)")
    return np.memmap(path, dtype=np.uint8, mode="r", offset=3, shape=(n_var, bpv))


def read_rows(bed: np.memmap, rows: list[int], n_ind: int) -> np.ndarray:
    G = np.empty((n_ind, len(rows)), dtype=np.float32)
    for j, r in enumerate(rows):
        codes = (np.asarray(bed[r])[:, None] >> _SHIFTS) & 3
        G[:, j] = _LUT[codes.reshape(-1)[:n_ind]]
    return G


# ----------------------------------------------------------------------------- main
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="dataset name -> <out-dir>/<name>/")
    ap.add_argument("--bed", required=True, nargs="+", metavar="PREFIX", help="PLINK prefix(es), individuals are pooled")
    ap.add_argument("--phen", required=True, nargs="+", help="phenotype file(s): FID IID value")
    ap.add_argument("--selection", default=None, help="region table (selection_full_bp.tsv) or SNP list")
    ap.add_argument("--x1", default=None, metavar="FILE",
                    help="gVAMP iterate (float64 per .bim row of --bed); take the --select-max-snps largest |x1|. "
                         "{iter} = the best iteration from --x1-log, {est} = the estimate name of the best log")
    ap.add_argument("--x1-log", default=None, metavar="LOG", help="gVAMP output log of the run that wrote --x1 (glob ok)")
    ap.add_argument("--x1-rule", choices=X1_RULES, default="gvamp-iteration",
                    help="which gVAMP estimate ranks the SNPs: x1_hat at gVAMP's best iteration (gvamp-iteration, "
                         "default), x1_hat at x1's own best iteration (x1-best), or gVAMP's best estimate x1/x2 (gvamp-best)")
    ap.add_argument("--x1-allow-unfinished", action="store_true",
                    help="a gVAMP log without the model-selection summary (run killed at its time limit): use the best "
                         "of its evaluated iterations ('[eval] it=N val_R2(...)' lines)")
    ap.add_argument("--x1-bed", default=None, metavar="PREFIX",
                    help="the BED the x1 vector belongs to (one value per .bim row), e.g. the gVAMP run's _train BED; "
                         "the top SNPs are then looked up in --bed by variant ID (else chr:pos + alleles). "
                         "Default: x1 belongs to --bed itself")
    ap.add_argument("--train-ids", required=True)
    ap.add_argument("--val-ids", default=None, help="optional")
    ap.add_argument("--test-ids", required=True)
    ap.add_argument("--select-bed", default=None, metavar="PREFIX",
                    help="BED whose .bim is used to count SNPs for the selection rule (default: the first --bed)")
    ap.add_argument("--select-max-snps", type=int, default=None,
                    help="regions: add entries until the SNP count in --select-bed would exceed this; "
                         "x1: number of SNPs taken (one-hot rows of a SNP count once) (default: --max-columns)")
    ap.add_argument("--max-columns", type=int, default=100,
                    help="hard limit on columns read from --bed; error if exceeded (>500: Kumo subsamples per estimator)")
    ap.add_argument("--region-pad", type=int, default=0, help="bp added on both sides of gene regions (not intergenic)")
    ap.add_argument("--cov", nargs="*", default=[], help="covariate file(s) 'FID IID v1 v2 ...', pooled by IID (optional)")
    ap.add_argument("--protein", default=None, help="recorded in meta.json (for summaries)")
    ap.add_argument("--split-seed", default=None, help="gVAMP split seed, recorded in meta.json (for summaries)")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if bool(a.selection) == bool(a.x1):
        ap.error("give exactly one of --selection (region table / SNP list) and --x1 (gVAMP effect vector)")
    if (a.x1_log or a.x1_bed) and not a.x1:
        ap.error("--x1-log / --x1-bed need --x1")
    return a


def log_selection(stats, fmt, same_bed=True):
    used = [s for s in stats if s["status"] == "used"]
    log.info("selection (%s), in order. sel_* = counted on the selection BED, data_* = rows read from the data BED:", fmt)
    log.info("  %-44s %7s %8s %9s %7s %8s %9s %8s  %s", "entry", "file_n", "file_new", "sel_found", "sel_new",
             "sel_cum", "data_found", "data_new", "status")
    shown = 0
    for s in stats:
        if s["status"] == "dropped (cap)" and shown > len(used) + 2:
            continue
        shown += 1
        opt = lambda k: "-" if s.get(k) is None else s[k]  # noqa: E731
        log.info("  %-44s %7s %8s %9d %7d %8d %9s %8s  %s", s["entry"][:44], opt("file_n_snps"), opt("file_n_novel"),
                 s["found"], s["novel"], s["cumulative"], opt("data_found"), opt("data_new"), s["status"])
    n_drop = sum(s["status"] == "dropped (cap)" for s in stats)
    if n_drop > shown - len(used):
        log.info("  ... %d more entries dropped (cap); all listed in selection.tsv", n_drop)
    nf = [s["entry"] for s in stats if s["status"] == "not found"]
    if nf:
        log.warning("%d selection entries have no row in the .bim: %s", len(nf), nf[:20])
    comparable = [s for s in used if s["file_n_snps"] is not None]
    if comparable:
        same = [s for s in comparable if s["found"] == s["file_n_snps"]]
        log.info("used regions whose SNP count in the selection BED equals the file's n_snps: %d / %d", len(same), len(comparable))
        if len(same) < len(comparable):
            log.warning("counts differ from the file for: %s. Expected if the selection BED is not the one the table was "
                        "made on (e.g. 8M or one-hot); on the same BED, gene rows may need --region-pad (bw, in bp).",
                        [f"{s['entry']} ({s['found']} vs {s['file_n_snps']})" for s in comparable if s["found"] != s["file_n_snps"]][:10])
    if not same_bed and used:
        ratio = sum(s.get("data_found", 0) for s in used) / max(1, sum(s["found"] for s in used))
        log.info("data BED has %.1fx as many rows as the selection BED in the used entries", ratio)


def main():
    a = parse_args()
    out = Path(a.out_dir) / a.name
    if (out / "dataset.npz").exists() and not a.overwrite:  # a folder left by a failed attempt is simply reused
        raise SystemExit(f"ERROR: {out} already exists (use --overwrite to replace it)")
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out / "prepare.log")
    t0 = time.time()
    log.info("command: %s", " ".join(sys.argv))
    log.info("python %s | numpy %s | host %s", platform.python_version(), np.__version__, platform.node())

    if a.protein or a.split_seed:
        log.info("protein %s | split seed %s", a.protein or "-", a.split_seed or "-")
    sel_cap = a.select_max_snps if a.select_max_snps is not None else a.max_columns
    # ---- selection, split, phenotype
    if a.x1:
        fmt = "effects"
        x1_path, x1_info = resolve_x1(a.x1, a.x1_log, a.x1_rule, a.x1_allow_unfinished)
        beta = load_x1(x1_path)
        if not beta.any():
            # e.g. gVAMP's best iteration is 1, where x1 is still exactly 0 (no signal found): rank by gVAMP's other
            # estimate of the same iteration, x2_hat (<est>_x2_hat_it_N.bin next to <est>_it_N.bin)
            m_it = re.search(r"_it_(\d+)\.bin$", x1_path)
            x2_path = re.sub(r"_it_(\d+)\.bin$", r"_x2_hat_it_\1.bin", x1_path) if m_it else None
            beta2, why = None, None
            if "x2_hat" in os.path.basename(x1_path) or not x2_path or not os.path.isfile(x2_path):
                why = f"no x2_hat file of iteration {m_it[1] if m_it else '?'}"
            else:
                size = os.path.getsize(x2_path)
                if size != 8 * len(beta):
                    why = f"x2_hat has {size} bytes, expected {8 * len(beta)}"
                else:
                    beta2 = np.fromfile(x2_path, dtype=np.float64)
                    bad = int((~np.isfinite(beta2)).sum())
                    if bad:
                        why = f"x2_hat has {bad} non-finite values (diverged)"
                    elif not beta2.any():
                        why = "x2_hat is all 0 too"
            x1_info["fallback"] = dict(reason="x1_hat all zero", x1_file=x1_path)
            if why is None:
                log.warning("x1 of iteration %s is all 0 (gVAMP found no signal past that point): the SNPs are ranked by "
                            "|x2_hat| of the same iteration instead: %s", m_it[1], x2_path)
                x1_info["fallback"].update(used=x2_path)
                x1_path, beta = x2_path, beta2
            else:
                # no usable SNP estimate at all: the dataset still holds phenotype, covariates and split; its SNP columns
                # are the first SNPs of the x1 BED (placeholders) and run_kumo.py always drops them (covariates only)
                log.warning("x1 of iteration %s is all 0 and %s: no usable gVAMP estimate. The dataset gets placeholder "
                            "SNP columns (the first SNPs of the x1 BED); Kumo runs it on the covariates only",
                            m_it[1] if m_it else "?", why)
                x1_info["fallback"].update(used=None, placeholder=True, x2_problem=why)
                beta = np.ones_like(beta)
    else:
        entries, fmt = read_selection(a.selection, a.region_pad)
        log.info("selection %s: %d %s, max %d columns%s", a.selection, len(entries), "regions" if fmt == "regions" else "SNP entries",
                 a.max_columns, f", gene regions padded by {a.region_pad} bp" if fmt == "regions" and a.region_pad else "")
    split_files = {"train": a.train_ids, "val": a.val_ids, "test": a.test_ids}
    split_iids = {s: read_ids(f) for s, f in split_files.items() if f}
    for s, ids in split_iids.items():
        log.info("split %-5s: %d IIDs in %s", s, len(ids), split_files[s])
    names = list(split_iids)
    for i, s1 in enumerate(names):
        for s2 in names[i + 1:]:
            if ov := set(split_iids[s1]) & set(split_iids[s2]):
                die(f"{len(ov)} IIDs are in both the {s1} and {s2} id files")
    phen, n_phen_missing = read_phen(a.phen)
    log.info("phenotype: %d IIDs with a value, %d missing (NA/-9) skipped", len(phen), n_phen_missing)
    cov, cov_names = (read_cov(a.cov) if a.cov else ({}, []))
    if a.cov:
        log.info("covariates: %d IIDs x %d columns from %d file(s)", len(cov), len(cov_names), len(a.cov))

    # ---- 1. selection
    if fmt == "effects":
        # the SNPs with the largest |x1| (one-hot rows of a SNP combined); x1 has one value per .bim row of x1_prefix
        x1_prefix = select_prefix = a.x1_bed or a.bed[0]
        t1 = time.time()
        xb = read_bim(x1_prefix)
        if len(xb["id"]) != len(beta):
            die(f"{x1_path} has {len(beta)} values but {x1_prefix}.bim has {len(xb['id'])} rows: the x1 vector belongs to "
                "another BED. " + ("Set X1_BED to the BED that gVAMP run was fitted on (its _train BED)." if a.x1_bed else
                                   "Set BED_PREFIXES to the BED the gVAMP run was fitted on, or X1_BED to it if the "
                                   "columns should come from another BED."))
        snp_of_row, bases, first_row, n_rows, score = snp_scores(beta, xb["id"])
        nz = np.flatnonzero(score > 0)
        order = nz[np.argsort(-score[nz], kind="stable")]
        if len(order) == 0:
            die(f"{x1_path}: all values are 0")
        if len(order) < sel_cap:
            log.warning("only %d SNPs with x1 != 0 (< SELECT_MAX_SNPS=%d): all of them are candidates", len(order), sel_cap)
        log.info("x1 BED %s: %d rows, %d SNPs (%.0fs)", x1_prefix, len(beta), len(bases), time.time() - t1)
        if a.x1_bed and os.path.exists(f"{a.x1_bed}.fam"):  # the people the gVAMP run was fitted on
            fitted = {iid for _, iid in read_fam(a.x1_bed)}
            ov = {s_: len(fitted & set(ids)) for s_, ids in split_iids.items()}
            log.info("x1 BED .fam (people the gVAMP run was fitted on): %d; of them in our %s", len(fitted),
                     ", ".join(f"{s_} {n}" for s_, n in ov.items()))
            if ov.get("test"):
                die(f"{ov['test']} of our test people are in {a.x1_bed}.fam: the gVAMP run that produced x1 was fitted on "
                    "them (test leakage). Use the run of the same split seed, and X1_BED = its _train BED.")
        same_bed = a.x1_bed is None
        cand = order[:min(len(order), max(2 * sel_cap, sel_cap + 1000))] if not same_bed else order[:sel_cap]
        status: dict[int, tuple[str, int]] = {}

        def columns_for(prefix):
            if same_bed:
                rows = np.flatnonzero(np.isin(snp_of_row, cand))
                n_var, recs = bim_records(prefix, set(rows.tolist()))
                if n_var != len(beta):
                    die(f"{prefix}.bim has {n_var} rows but {x1_prefix}.bim has {len(beta)}: pooled BEDs must have the same variants")
                by_snp: dict[int, list] = {}
                for r in rows:
                    by_snp.setdefault(int(snp_of_row[r]), []).append(recs[int(r)])
                found = [(int(sn), "same BED", by_snp.get(int(sn), [])) for sn in cand]
                st = None
            else:
                n_var, found, st = map_snps(prefix, cand, bases, xb, first_row, sel_cap)
            chosen = [sn for sn, how, recs in found if recs]
            rank = {int(sn): i + 1 for i, sn in enumerate(order[:len(cand)])}
            c = []
            for sn, how, recs in found:
                status[int(sn)] = (how, len(recs))
                for x in recs:
                    c.append(dict(x, entry=f"x1 rank {rank[int(sn)]} (score {score[sn]:.3g})", x1_score=float(score[sn])))
            c.sort(key=lambda x: x["row"])
            columns_for.chosen, columns_for.map_stats = chosen, st
            return n_var, c
    else:
        # entries in order until the SNP count in the selection BED would exceed the cap
        select_prefix = a.select_bed or a.bed[0]
        t1 = time.time()
        n_sel_rows, hits_sel = scan_bim(select_prefix, entries)
        stats = choose_entries(entries, hits_sel, sel_cap)
        used_entries = [e for e, s in zip(entries, stats) if s["status"] == "used"]
        log.info("selection BED %s: %d .bim rows scanned in %.0fs; %d entries used, %d SNPs in it (cap %d)",
                 select_prefix, n_sel_rows, time.time() - t1, len(used_entries), stats[-1]["cumulative"], sel_cap)
        if not used_entries:
            die(f"nothing selected in {select_prefix}.bim (chromosome naming / genome build / IDs, or the first entry "
                f"alone has more than {sel_cap} SNPs there)")

        def columns_for(prefix):
            n_var, hits = (n_sel_rows, hits_sel) if prefix == select_prefix else scan_bim(prefix, used_entries)
            return n_var, collect_columns(entries, stats, hits)

    # ---- 2. data: the selected rows of the data BED(s); individuals pooled
    cols = None
    fids, iids, blocks, prefixes = [], [], [], []
    for prefix in a.bed:
        t1 = time.time()
        fam = read_fam(prefix)
        n_var, c = columns_for(prefix)
        log.info("data BED %s: %d individuals, %d .bim rows (%.0fs), %d columns", prefix, len(fam), n_var, time.time() - t1, len(c))
        if not c:
            die(f"the selected entries have no rows in {prefix}.bim (different genome build / chromosome naming?)")
        if len(c) > a.max_columns:
            die(f"{len(c)} columns from {prefix} exceed MAX_COLUMNS={a.max_columns} (entries chosen on {select_prefix} "
                f"with SELECT_MAX_SNPS={sel_cap}). Raise MAX_COLUMNS or lower SELECT_MAX_SNPS in config.sh.")
        if cols is None:
            cols, first_prefix = c, prefix
        elif [(x["id"], x["chr"], x["pos"]) for x in c] != [(x["id"], x["chr"], x["pos"]) for x in cols]:
            die(f"{prefix}.bim and {first_prefix}.bim give different columns for this selection")
        bed = open_bed(prefix, len(fam), n_var)
        blocks.append(read_rows(bed, [x["row"] for x in c], len(fam)))
        fids += [f for f, _ in fam]
        iids += [i for _, i in fam]
        prefixes.append(dict(prefix=prefix, n_individuals=len(fam), n_bim_rows=n_var))
    assert cols is not None
    if fmt == "effects":
        chosen, mst = columns_for.chosen, columns_for.map_stats
        if mst is not None:
            log.info("SNPs looked up in the data BED (rank order, until %d found): %d by variant ID, %d by chr:pos + alleles, "
                     "%d not found, %d ambiguous", sel_cap, mst["by_id"], mst["by_pos"], mst["missing"], mst["ambiguous"])
            if mst["pos_mismatch"]:
                frac = len(mst["pos_mismatch"]) / max(1, mst["by_id"])
                (die if frac > 0.5 else log.warning)(
                    f"{len(mst['pos_mismatch'])} SNPs found by ID sit at another position in the data BED (genome build "
                    f"or ID mix-up?): {mst['pos_mismatch'][:5]}")
            if mst["missing"] + mst["ambiguous"] > 0.2 * max(1, mst["considered"]):
                log.warning("%.0f%% of the top SNPs are not in the data BED: are X1_BED and BED_PREFIXES the same variant set?",
                            100 * (mst["missing"] + mst["ambiguous"]) / max(1, mst["considered"]))
        if len(chosen) < sel_cap:
            log.warning("only %d SNPs taken (SELECT_MAX_SNPS=%d)", len(chosen), sel_cap)
        tsv_rows, sel_meta = log_effects(beta, score, order, bases, first_row, n_rows, xb, chosen, status, x1_path, sel_cap)
        with open(out / "selection.tsv", "w") as fh:
            fh.write("rank\tsnp\tchr\tpos\tx1_rows\tx1\tscore\tcum_x1_sq_fraction\tmatched_by\tdata_rows\tstatus\n")
            fh.writelines(tsv_rows)
        sel_meta.update(mode="effects", x1_template=a.x1, x1_log=a.x1_log, x1_bed=x1_prefix, gvamp=x1_info,
                        bed=a.bed[0], select_max_snps=sel_cap, max_columns=a.max_columns, lookup=mst)
        log.info("columns: %d (%d SNPs with the largest |x1|; SELECT_MAX_SNPS %d; MAX_COLUMNS %d)", len(cols), len(chosen),
                 sel_cap, a.max_columns)
    else:
        log_selection(stats, fmt, same_bed=(a.bed == [select_prefix]))
        with open(out / "selection.tsv", "w") as fh:
            fh.write("order\tentry\tfile_n_snps\tfile_n_novel\tselect_found\tselect_new\tselect_cumulative\t"
                     "data_found\tdata_new\tstatus\n")
            for i, s in enumerate(stats, 1):
                opt = lambda k: "" if s.get(k) is None else s[k]  # noqa: E731
                fh.write(f"{i}\t{s['entry']}\t{opt('file_n_snps')}\t{opt('file_n_novel')}\t{s['found']}\t{s['novel']}\t"
                         f"{s['cumulative']}\t{opt('data_found')}\t{opt('data_new')}\t{s['status']}\n")
        sel_meta = dict(mode="regions", file=a.selection, format=fmt, n_entries=len(entries), select_bed=select_prefix,
                        select_max_snps=sel_cap, max_columns=a.max_columns, entries=stats)
        log.info("columns: %d from %d %s (selection cap %d SNPs on %s; MAX_COLUMNS %d)", len(cols), len(used_entries),
                 "regions" if fmt == "regions" else "entries", sel_cap, Path(select_prefix).name, a.max_columns)
    if len(cols) > 500:
        log.warning("%d columns > 500: Kumo uses at most 500 per ensemble member (run_kumo.py gives each member its "
                    "own balanced subset); NUM_ESTIMATORS=auto adds members so every column is in ~8", len(cols))
    elif len(cols) > 100:
        log.info("note: %d columns is wider than the model's pretraining tables (<= 100 columns)", len(cols))

    G = np.concatenate(blocks, axis=0)
    index = {}
    for k, iid in enumerate(iids):
        if iid in index:
            die(f"IID {iid} appears in more than one BED file / twice in a .fam")
        index[iid] = k

    # ---- assign rows to splits (order = .ids file order)
    arrays, counts = {}, {}
    for s, ids in split_iids.items():
        keep = [i for i in ids if i in index and i in phen and (not a.cov or i in cov)]
        no_geno = sum(i not in index for i in ids)
        no_phen = sum(i in index and i not in phen for i in ids)
        no_cov = sum(i in index and i in phen and i not in cov for i in ids) if a.cov else 0
        counts[s] = dict(in_ids_file=len(ids), used=len(keep), no_genotype=no_geno, no_phenotype=no_phen, no_covariates=no_cov)
        log.info("split %-5s: %d used | dropped: %d without genotype, %d without phenotype%s", s, len(keep), no_geno,
                 no_phen, f", {no_cov} without covariates" if a.cov else "")
        if len(ids) and (no_geno + no_phen + no_cov) > 0.05 * len(ids):
            log.warning("split %s loses %.1f%% of its individuals; do the ids, BED, phenotype and covariate files belong "
                        "together?", s, 100 * (no_geno + no_phen + no_cov) / len(ids))
        if not keep:
            die(f"split {s} is empty after matching IIDs to genotypes, phenotypes and covariates")
        r = np.array([index[i] for i in keep])
        arrays[f"X_{s}"] = G[r].astype(np.float16)  # 0/1/2/NaN are exact in float16; half the disk of float32
        arrays[f"y_{s}"] = np.array([phen[i] for i in keep], dtype=np.float32)
        if a.cov:
            arrays[f"C_{s}"] = np.stack([cov[i][1] for i in keep]).astype(np.float32)
            arrays[f"Cfile_{s}"] = np.array([cov[i][0] for i in keep], dtype=np.int16)
        with open(out / f"ids_{s}.tsv", "w") as fh:
            fh.write("FID\tIID\n")
            fh.writelines(f"{fids[k]}\t{iids[k]}\n" for k in r)
    in_split = set().union(*split_iids.values())
    n_unassigned = sum(1 for i in iids if i not in in_split)
    log.info("individuals in the BED file(s) that are in none of the id files (not used): %d", n_unassigned)

    cov_meta = None
    if a.cov:
        Call = np.concatenate([arrays[f"C_{s}"] for s in split_iids])
        Fall = np.concatenate([arrays.pop(f"Cfile_{s}") for s in split_iids])
        num_idx, blocks = compact_covariates(Call, Fall)
        rng_ = lambda b: f"{cov_names[b[0]]}..{cov_names[b[-1]]}"  # noqa: E731
        log.info("covariates: %d columns -> %d numerical + %d categorical (one-hot blocks: %s)", len(cov_names),
                 len(num_idx), len(blocks), ", ".join(f"{rng_(b)} = {len(b)} columns -> {len(b) + 1} levels" for b in blocks) or "none")
        log.info("  numerical covariates: %s", ", ".join(cov_names[j] for j in num_idx))
        n_nan = int(np.isnan(Call).sum())
        if n_nan:
            log.warning("covariates contain %d missing values (kept as NaN; ridge uses 0 = mean after scaling)", n_nan)
        # were the files standardized separately? then a one-hot column's '0' value differs between files
        files = np.unique(Fall)
        if len(files) > 1 and blocks:
            bcols = [j for b in blocks for j in b]
            lows = np.array([[np.nanmin(Call[Fall == f, j]) for f in files] for j in bcols])
            frac = float(np.mean(np.nanmax(lows, 1) - np.nanmin(lows, 1) > 1e-6))
            if frac > 0.5:
                log.warning("the %d covariate files look standardized separately (one-hot values differ between files): "
                            "numerical covariates (age, PCs, ...) are then on slightly different scales in each file",
                            len(files))
        cov_meta = dict(files=a.cov, names=cov_names, numerical=num_idx, blocks=blocks,
                        n_model_columns=len(num_idx) + len(blocks))
        with open(out / "covariates.tsv", "w") as fh:
            fh.write("covariate\tindex\tused_as\n")
            for j, nm in enumerate(cov_names):
                b = next((k for k, bl in enumerate(blocks) if j in bl), None)
                fh.write(f"{nm}\t{j}\t{'numerical' if b is None else f'categorical block {b + 1}'}\n")
        log.info("with COV_MODE=columns the model sees %d SNP + %d covariate = %d columns",
                 len(cols), cov_meta["n_model_columns"], len(cols) + cov_meta["n_model_columns"])
    # compressed (0/1/2 dosages: ~10x smaller); written under another name and renamed at the very end, so a build
    # that is killed half way leaves no dataset.npz (prepare.sh then simply builds it again)
    np.savez_compressed(out / "dataset.partial.npz", **arrays)

    # ---- column table + QC on the training rows
    Xtr = arrays["X_train"].astype(np.float32)
    n_const = 0
    with open(out / "columns.tsv", "w") as fh:
        fh.write("col\tvariant\tchr\tpos\ta1\ta2\tentry\tbim_row\tn_0\tn_1\tn_2\tn_other\tn_missing\tmean\n")
        for j, x in enumerate(cols):
            v = Xtr[:, j]
            ok = ~np.isnan(v)
            n0, n1, n2 = (int((v == k).sum()) for k in (0, 1, 2))
            n_other = int(ok.sum()) - n0 - n1 - n2
            mean = float(v[ok].mean()) if ok.any() else float("nan")
            if ok.sum() == 0 or np.nanstd(v) == 0:
                n_const += 1
            x.update(n_0=n0, n_1=n1, n_2=n2, n_other=n_other, n_missing=int((~ok).sum()), mean=mean)
            fh.write(f"{j}\t{x['id']}\t{x['chr']}\t{x['pos']}\t{x['a1']}\t{x['a2']}\t{x['entry']}\t{x['row']}\t"
                     f"{n0}\t{n1}\t{n2}\t{n_other}\t{x['n_missing']}\t{mean:.4f}\n")
    log.info("train X: %s, NaN fraction %.4f, %d constant columns (the model drops those)",
             Xtr.shape, float(np.isnan(Xtr).mean()), n_const)
    for s in split_iids:
        y = arrays[f"y_{s}"]
        log.info("y_%-5s n=%-6d mean=%+.4f sd=%.4f", s, len(y), float(y.mean()), float(y.std()))

    meta = dict(
        name=a.name, protein=a.protein, split_seed=a.split_seed, created=datetime.now().isoformat(timespec="seconds"),
        command=sys.argv, args=vars(a), split_files=split_files,
        splits=list(split_iids), counts=counts, n_columns=len(cols), columns=cols, selection=sel_meta,
        bed=prefixes, n_unassigned_individuals=n_unassigned, n_phen_missing=n_phen_missing, covariates=cov_meta,
        host=platform.node(), python=platform.python_version(), numpy=np.__version__, seconds=round(time.time() - t0, 1),
    )
    with open(out / "meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    os.replace(out / "dataset.partial.npz", out / "dataset.npz")
    log.info("done in %.1fs -> %s", time.time() - t0, out)


if __name__ == "__main__":
    main()
