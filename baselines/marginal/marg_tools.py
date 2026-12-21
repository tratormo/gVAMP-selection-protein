#!/usr/bin/env python3
"""
marg_tools.py - the two small steps around PLINK 2 for the marginal baseline (called by marginal_plink.sh).

  prep    writes the PLINK input files of one split, for the TRAINING people only:
            train.keep   FID IID
            pheno.txt    #FID IID <protein> ...
            cov.txt      #FID IID <covariates>: constant and linearly dependent columns dropped (PLINK refuses those),
                         missing values set to the column mean
  scores  from PLINK's association table and clump report of one protein, writes for the Kumo pipeline
            <protein>_marginal.bin  the --n-top variants with the smallest p-value
            <protein>_clumped.bin   the first --n-top clump lead variants
          (float64, one value per .bim row: -log10 p of the chosen variants, 0 elsewhere) and a table of each.

Needs numpy only. Prints no participant IDs.
"""
import argparse
import os
import sys

import numpy as np

MISSING = {"NA", "NAN", ".", "", "-9"}


def die(msg):
    sys.exit("ERROR: " + msg)


def read_by_iid(path, want):
    """'FID IID v1 v2 ...' (header optional) -> ({IID: [floats]}, column names or None)."""
    out, names, width = {}, None, None
    with open(path) as fh:
        for ln, line in enumerate(fh, 1):
            t = line.split()
            if len(t) < 3:
                continue
            if ln == 1:
                try:
                    [float(x) for x in t[2:] if x.upper() not in MISSING]
                except ValueError:
                    names = t[2:]
                    continue
            if t[1] not in want:
                continue
            try:
                v = [float("nan") if x.upper() in MISSING else float(x) for x in t[2:]]
            except ValueError:
                die(f"{path}:{ln}: non-numeric value")
            if width is None:
                width = len(v)
            if len(v) != width:
                die(f"{path}:{ln}: {len(v)} values, expected {width}")
            out[t[1]] = v
    return out, names


def cmd_prep(a):
    os.makedirs(a.out, exist_ok=True)
    fam = [line.split()[:2] for line in open(a.bed + ".fam") if line.strip()]
    fid_of = {iid: fid for fid, iid in fam}
    train = []
    for line in open(a.train_ids):
        t = line.split()
        if t and not t[0].startswith("#") and t[-1].upper() != "IID":
            train.append(t[1] if len(t) >= 2 else t[0])
    absent = sum(i not in fid_of for i in train)
    if absent:
        die(f"{absent} of the {len(train)} training people are not in {a.bed}.fam")
    if len(set(train)) != len(train):
        die("duplicate IIDs in the training list")
    want = set(train)
    n = len(train)
    with open(f"{a.out}/train.keep", "w") as fh:
        for i in train:
            fh.write(f"{fid_of[i]}\t{i}\n")
    # covariates
    cov, names = read_by_iid(a.cov, want)
    lacking = sum(i not in cov for i in train)
    if lacking:
        die(f"{lacking} of the {n} training people have no row in {a.cov}")
    Z = np.array([cov[i] for i in train], dtype=np.float64)
    names = names or [f"cov{j + 1:03d}" for j in range(Z.shape[1])]
    n_nan = int(np.isnan(Z).sum())
    if n_nan:
        Z = np.where(np.isnan(Z), np.nanmean(Z, 0), Z)
    kept, basis = [], [np.ones(n) / np.sqrt(n)]
    for j in range(Z.shape[1]):
        c = Z[:, j] - Z[:, j].mean()
        norm0 = float(c @ c)
        if norm0 <= 1e-12 * max(1.0, float(Z[:, j] @ Z[:, j])):
            continue                                   # constant column
        for _ in range(2):                             # Gram-Schmidt against the intercept and the kept columns, twice
            for b in basis:
                c = c - (c @ b) * b
        if float(c @ c) <= 1e-8 * norm0:
            continue                                   # linear combination of the columns before it
        basis.append(c / np.sqrt(c @ c))
        kept.append(j)
    with open(f"{a.out}/cov.txt", "w") as fh:
        fh.write("#FID\tIID\t" + "\t".join(names[j] for j in kept) + "\n")
        for r, i in enumerate(train):
            fh.write(f"{fid_of[i]}\t{i}\t" + "\t".join(f"{Z[r, j]:.10g}" for j in kept) + "\n")
    # phenotypes
    Y, n_miss = [], 0
    for p in a.proteins:
        path = a.phen.replace("{protein}", p)
        if not os.path.isfile(path):
            die(f"phenotype file not found: {path}")
        ph, _ = read_by_iid(path, want)
        y = [ph[i][0] if i in ph else float("nan") for i in train]
        n_miss += sum(v != v for v in y)
        Y.append(y)
    with open(f"{a.out}/pheno.txt", "w") as fh:
        fh.write("#FID\tIID\t" + "\t".join(a.proteins) + "\n")
        for r, i in enumerate(train):
            fh.write(f"{fid_of[i]}\t{i}\t" + "\t".join("NA" if Y[k][r] != Y[k][r] else f"{Y[k][r]:.10g}" for k in range(len(Y))) + "\n")
    # variant IDs must be unique for the clump report to be mapped back
    seen, dup, n_var, chroms = set(), 0, 0, {}
    with open(a.bed + ".bim") as fh:
        for line in fh:
            t = line.split(None, 2)
            n_var += 1
            chroms[t[0]] = chroms.get(t[0], 0) + 1
            if t[1] in seen:
                dup += 1
            seen.add(t[1])
    print(f"training people {n} of {len(fam)} in the BED | covariate columns {Z.shape[1]}, kept {len(kept)} "
          f"(dropped {Z.shape[1] - len(kept)} constant or redundant), missing values set to the mean: {n_nan} | "
          f"proteins {len(a.proteins)}, missing protein values: {n_miss}")
    print(f"variants {n_var} on chromosomes {' '.join(chroms)} | duplicate variant IDs: {dup}")
    if dup:
        print("WARNING: duplicate variant IDs: the clump step needs unique IDs (PLINK 2: --set-all-var-ids).")


def cmd_scores(a):
    glm, clumps = f"{a.out}/glm/{a.protein}.glm.linear", f"{a.out}/clump/{a.protein}.clumps"
    # association table: variants with p below the filter, all chromosomes
    with open(glm) as fh:
        h = fh.readline().lstrip("#").split()
        ci, cc, cp, ct = (h.index(x) for x in ("ID", "CHROM", "POS", "T_STAT"))
        cl = h.index("NEG_LOG10_P") if "NEG_LOG10_P" in h else h.index("LOG10_P")
        rows = []
        for line in fh:
            t = line.split()
            if t[cl] != "NA":
                rows.append((float(t[cl]), t[ci], t[cc], int(t[cp]), float(t[ct])))
    if len(rows) < a.n_top:
        die(f"{a.protein}: only {len(rows)} variants pass the p-value filter, {a.n_top} wanted: rerun glm with a larger PFILTER")
    order = sorted(range(len(rows)), key=lambda k: -rows[k][0])
    info = {rows[k][1]: rows[k] for k in order}
    marginal = [rows[k][1] for k in order[:a.n_top]]
    # clump report: one line per lead variant
    leads = []
    with open(clumps) as fh:
        h = fh.readline().lstrip("#").split()
        ci, ct = h.index("ID"), h.index("TOTAL")
        cl = h.index("NEG_LOG10_P") if "NEG_LOG10_P" in h else h.index("LOG10_P")
        for line in fh:
            t = line.split()
            if t:
                leads.append((float(t[cl]), t[ci], int(t[ct])))
    leads.sort(key=lambda x: -x[0])
    if len(leads) < a.n_top:
        die(f"{a.protein}: only {len(leads)} clumps, {a.n_top} wanted: rerun glm and clump with a larger PFILTER")
    clumped = [x[1] for x in leads[:a.n_top]]
    in_clump = {x[1]: x[2] + 1 for x in leads}
    # .bim rows of the chosen variants
    need = set(marginal) | set(clumped)
    row_of, n_var = {}, 0
    with open(a.bed + ".bim") as fh:
        for r, line in enumerate(fh):
            n_var = r + 1
            vid = line.split(None, 2)[1]
            if vid in need:
                if vid in row_of:
                    die(f"variant ID {vid} is in the .bim twice")
                row_of[vid] = r
    if len(row_of) != len(need):
        die(f"{len(need) - len(row_of)} chosen variants are not in {a.bed}.bim")
    sdir = f"{a.out}/seed{a.seed}"
    os.makedirs(sdir, exist_ok=True)
    for name, ids in (("marginal", marginal), ("clumped", clumped)):
        score = np.zeros(n_var, dtype=np.float64)
        for v in ids:
            score[row_of[v]] = info[v][0]
        if int((score > 0).sum()) != len(ids):
            die(f"{a.protein} {name}: {len(ids) - int((score > 0).sum())} chosen variants have -log10 p = 0")
        score.tofile(f"{sdir}/{a.protein}_{name}.bin")
        with open(f"{sdir}/{a.protein}_{name}.tsv", "w") as fh:
            fh.write("rank\tvariant\tchr\tpos\tt\tminus_log10_p" + ("\tvariants_in_clump" if name == "clumped" else "") + "\n")
            for k, v in enumerate(ids):
                fh.write(f"{k + 1}\t{v}\t{info[v][2]}\t{info[v][3]}\t{info[v][4]:.4f}\t{info[v][0]:.3f}"
                         + (f"\t{in_clump[v]}" if name == "clumped" else "") + "\n")
    srt = sorted((info[v][2], info[v][3]) for v in marginal)
    loci = 1 + sum(1 for x, y in zip(srt, srt[1:]) if x[0] != y[0] or y[1] - x[1] > 1_000_000)
    line = (f"{a.protein}\t{len(rows)}\t{len(leads)}\t{loci}\t{len({info[v][2] for v in marginal})}\t{info[marginal[-1]][0]:.2f}\t"
            f"{len({info[v][2] for v in clumped})}\t{info[clumped[-1]][0]:.2f}\t{len(set(marginal) & set(clumped))}")
    with open(f"{sdir}/{a.protein}_summary.tsv", "w") as fh:
        fh.write("protein\tvariants_below_filter\tclumps\tmarginal_loci_1Mb\tmarginal_chromosomes\tmarginal_weakest_mlog10p\t"
                 "clumped_chromosomes\tclumped_weakest_mlog10p\tin_both\n" + line + "\n")
    print(f"{a.protein}: {len(rows)} variants below the filter, {len(leads)} clumps | marginal {a.n_top} in {loci} loci "
          f"(weakest -log10 p {info[marginal[-1]][0]:.1f}) | clumped {a.n_top} leads (weakest -log10 p {info[clumped[-1]][0]:.1f}) | "
          f"in both {len(set(marginal) & set(clumped))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prep", "scores"])
    ap.add_argument("--bed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-ids")
    ap.add_argument("--cov")
    ap.add_argument("--phen")
    ap.add_argument("--proteins", nargs="+")
    ap.add_argument("--protein")
    ap.add_argument("--seed", default="1")
    ap.add_argument("--n-top", type=int, default=1024)
    a = ap.parse_args()
    if a.cmd == "prep":
        if not (a.train_ids and a.cov and a.phen and a.proteins):
            ap.error("prep needs --train-ids, --cov, --phen and --proteins")
        cmd_prep(a)
    else:
        if not a.protein:
            ap.error("scores needs --protein")
        cmd_scores(a)


if __name__ == "__main__":
    main()
