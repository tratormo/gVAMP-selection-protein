#!/usr/bin/env python3
"""
check_demo_data.py - checks of the simulated demo data against its own design (numpy only).

    python demo/check_demo_data.py --data demo/small/data [--reference demo/small/expected/MD5SUMS]

It reads the PLINK files itself (no PLINK needed) and verifies the file formats, that the two panels hold the same
people and the reduced panel is a pruned subset of the dense one, that the planted effects are in the phenotypes,
and, with --reference, whether the files are byte-identical to the ones the expected demo results were made with.
Exit status 0 when every check passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

FAILED = []


def check(ok: bool, what: str, detail: str = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'}  {what}{(' | ' + detail) if detail else ''}")
    if not ok:
        FAILED.append(what)


def read_bim(path: Path):
    rows = [l.split() for l in open(path)]
    return [r[0] for r in rows], [r[1] for r in rows], np.array([int(r[3]) for r in rows])


def read_fam(path: Path):
    return [l.split()[1] for l in open(path)]


def read_bed(prefix: Path, n: int, m: int) -> np.ndarray:
    """PLINK 1 .bed -> people x variants int8 count of allele A1 (-1 = missing)."""
    raw = np.fromfile(f"{prefix}.bed", dtype=np.uint8)
    assert bytes(raw[:3]) == bytes([0x6C, 0x1B, 0x01]), "not a variant-major PLINK 1 .bed file"
    per = (n + 3) // 4
    assert raw.size == 3 + per * m, f"{prefix}.bed: size does not match {n} people x {m} variants"
    codes = raw[3:].reshape(m, per)
    two = np.stack([(codes >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(m, per * 4)[:, :n]
    return np.array([2, -1, 1, 0], dtype=np.int8)[two].T


def zscores(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xs = (x - x.mean(0)) / x.std(0)
    r = xs.T @ ((y - y.mean()) / y.std()) / len(y)
    return r * np.sqrt(len(y) - 2) / np.sqrt(1 - r * r)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder written by make_demo_data.py")
    ap.add_argument("--reference", help="MD5SUMS file of the reference data set (demo/<data set>/expected/MD5SUMS)")
    a = ap.parse_args()
    d = Path(a.data)
    design = json.loads((d / "truth" / "design.json").read_text())
    n = design["people"]

    print("files and panels")
    chr_d, id_d, bp_d = read_bim(d / "geno" / "dense.bim")
    chr_r, id_r, bp_r = read_bim(d / "geno" / "reduced.bim")
    fam_d, fam_r = read_fam(d / "geno" / "dense.fam"), read_fam(d / "geno" / "reduced.fam")
    check(len(fam_d) == n and fam_d == fam_r, "both panels hold the same people in the same order", f"{len(fam_d)} people")
    check(len(id_d) == design["dense_variants"] and len(id_r) == design["reduced_variants"], "variant counts as designed",
          f"dense {len(id_d)}, reduced {len(id_r)}")
    pos_in_dense = {v: i for i, v in enumerate(id_d)}
    cols = np.array([pos_in_dense.get(v, -1) for v in id_r])
    check(bool((cols >= 0).all() and (np.diff(cols) > 0).all()), "the reduced panel is a subset of the dense panel, in the same order")
    check(all((np.diff(bp_d[np.array(chr_d) == c]) > 0).all() for c in sorted(set(chr_d))), "positions increase along each chromosome")
    Gd = read_bed(d / "geno" / "dense", n, len(id_d))
    Gr = read_bed(d / "geno" / "reduced", n, len(id_r))
    check(bool((Gd >= 0).all() and (Gr >= 0).all()), "no missing genotype calls")
    check(bool((Gd[:, cols] == Gr).all()), "the reduced panel has the same genotypes as the dense panel at its variants")
    freq = Gd.mean(0) / 2
    check(bool((freq > 0.02).all() and (freq <= 0.5).all()), "allele A1 is the minor allele and no variant is rarer than 2%",
          f"frequency {freq.min():.3f} to {freq.max():.3f}")

    print("linkage disequilibrium")
    X = (Gd - Gd.mean(0)) / Gd.std(0)
    same_chr = np.array(chr_d[1:]) == np.array(chr_d[:-1])
    r2_adj = (np.einsum("ij,ij->j", X[:, 1:], X[:, :-1]) / n) ** 2
    share = float((r2_adj[same_chr] > 0.5).mean())
    check(share > 0.15, "neighbouring dense-panel variants are in LD", f"r2 > 0.5 for {100 * share:.0f}% of neighbouring pairs")
    Xr = X[:, cols]
    worst = 0.0
    for lag in range(1, 6):
        r2 = (np.einsum("ij,ij->j", Xr[:, lag:], Xr[:, :-lag]) / n) ** 2
        ok_chr = np.array(chr_r[lag:]) == np.array(chr_r[:-lag])
        worst = max(worst, float(r2[ok_chr].max()))
    check(worst < 0.501, "the reduced panel is LD-pruned at r2 0.5", f"largest r2 among the 5 nearest kept neighbours {worst:.3f}")

    print("phenotypes, covariates, annotation")
    cov_lines = [l.rstrip("\n").split("\t") for l in open(d / "cov" / "covariates.cov")]
    header, cov_rows = cov_lines[0], cov_lines[1:]
    check(header[:2] == ["FID", "IID"] and header[2:] == design["covariates"] and [r[1] for r in cov_rows] == fam_d,
          "covariate file: header, one row per person, same order as the .fam files", f"{len(header) - 2} columns")
    C = np.array([[float(v) for v in r[2:]] for r in cov_rows])
    centre = C[:, [i for i, h in enumerate(header[2:]) if h.startswith("centre_")]]
    batch = C[:, [i for i, h in enumerate(header[2:]) if h.startswith("batch_")]]
    check(bool((centre.sum(1) == 1).all() and (batch.sum(1) <= 1).all()), "centre is a complete indicator block, batch has a reference level")
    genes = [l.split("\t") for l in open(d / "annotation" / "demo_genes.gtf") if not l.startswith("#")]
    coding = [g for g in genes if g[2] == "gene" and 'gene_type "protein_coding"' in g[8]]
    check(len(coding) == design["protein_coding_genes"], "gene annotation: protein-coding genes as designed", f"{len(coding)} genes")
    truth = [dict(zip(("trait", "variant", "chrom", "bp", "a1_freq", "in_reduced", "effect", "share", "gene", "partner"), l.rstrip("\n").split("\t")))
             for l in list(open(d / "truth" / "causal_variants.tsv"))[1:]]
    Z = np.column_stack([np.ones(n), C[:, :-1]])       # covariates (one centre column dropped: collinear with the intercept)
    names = header[2:]
    age_s = (C[:, names.index("age")] - C[:, names.index("age")].mean()) / C[:, names.index("age")].std()
    Znl = np.column_stack([age_s ** 2, age_s * (C[:, names.index("sex")] - 0.5)])     # the two non-linear covariate terms
    for trait, spec in design["traits"].items():
        rows = [l.split() for l in open(d / "phen" / f"{trait}.phen")]
        y = np.array([float(r[2]) for r in rows])
        ids_ok = [r[1] for r in rows] == fam_d
        check(ids_ok and abs(y.mean()) < 1e-3 and abs(y.std() - 1) < 1e-3, f"{trait}: one standardised value per person, in .fam order")
        mine = [t for t in truth if t["trait"] == trait]
        j = np.array([pos_in_dense[t["variant"]] for t in mine])
        z = np.abs(zscores(Gd[:, j].astype(float), y))
        check(bool((z > 3.5).all()), f"{trait}: every planted variant is associated with the phenotype",
              f"|z| from {z.min():.1f} to {z.max():.1f} over {len(j)} variants")
        # variance explained by the planted variants (as genotype classes) and the covariates together
        D = [Z] + [np.column_stack([(Gd[:, k] == 1), (Gd[:, k] == 2)]).astype(float) for k in j]
        pair = [t for t in mine if t["partner"]]
        if pair:
            a_, b_ = pos_in_dense[pair[0]["variant"]], pos_in_dense[pair[0]["partner"]]
            D.append((Gd[:, a_] * (Gd[:, b_] > 0)).astype(float)[:, None])
        D_lin = np.column_stack(D)
        D = np.column_stack(D + [Znl])
        resid = y - D @ np.linalg.lstsq(D, y, rcond=None)[0]
        r2 = 1 - resid.var() / y.var()
        r2_lin = 1 - (y - D_lin @ np.linalg.lstsq(D_lin, y, rcond=None)[0]).var() / y.var()
        target = 1 - spec["variance_noise"]
        if trait == "protc":
            check(r2 - r2_lin > 0.08, "protc: part of the covariate effect is not linear in the covariate columns",
                  f"R2 {r2_lin:.3f} with linear covariate terms, {r2:.3f} with the two non-linear terms added")
        else:
            check(r2 - r2_lin < 0.01, f"{trait}: the covariate effects are linear", f"non-linear terms add {r2 - r2_lin:.4f}")
        check(abs(r2 - target) < 0.03, f"{trait}: planted variants and covariates explain all but the simulated noise",
              f"R2 {r2:.3f}, 1 - noise share {target:.3f}")

    print("checksums")
    sums = {l.split()[1]: l.split()[0] for l in open(d / "MD5SUMS")}
    now = {k: hashlib.md5((d / k).read_bytes()).hexdigest() for k in sums}
    check(now == sums, "files are unchanged since they were generated", f"{len(sums)} files")
    if a.reference:
        ref = {l.split()[1]: l.split()[0] for l in open(a.reference)}
        same = ref == sums
        print(f"  {'ok  ' if same else 'note'}  " + ("byte-identical to the reference data set: the expected demo results apply exactly" if same else
              "NOT byte-identical to the reference data set (another seed, size or numpy version): demo results will differ "
              "from the reference in the last digits or more"))

    print(f"\n{'ALL CHECKS PASSED' if not FAILED else 'FAILED: ' + '; '.join(FAILED)}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
