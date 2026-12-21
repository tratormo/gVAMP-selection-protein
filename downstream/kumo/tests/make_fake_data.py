#!/usr/bin/env python3
"""Fake data shaped like the real inputs, for testing the pipeline end to end.

Writes into --out:
  onehot_a.{bed,bim,fam}, onehot_b.{bed,bim,fam}   one-hot BED (rsJ_oh0/1/2), individuals split over two files
  plain.{bed,bim,fam}                              normal 0/1/2 BED of the same people (with some missing calls)
  phen/{psca,lilra3}.phen                          'FID IID value' with a header and some NA
  split/seed1_{train,val,test}.ids                 'FID IID', random split that cuts across the two BED files
  selection/psca.txt                               'chr pos' entries (40 SNPs -> 120 one-hot rows -> capped)
  selection/lilra3.txt                             variant IDs / chr:pos / single one-hot row
  truth.npz                                        genotypes, ids and SNP table for checking the outputs
"""
import argparse
from pathlib import Path

import numpy as np


def pack(values: np.ndarray) -> bytes:
    """A1-count values {0,1,2,nan} -> PLINK 1 SNP-major bytes."""
    codes = np.full(values.shape, 0b01, dtype=np.uint8)  # missing
    codes[values == 2] = 0b00
    codes[values == 1] = 0b10
    codes[values == 0] = 0b11
    codes = np.concatenate([codes, np.full((-len(codes)) % 4, 0b01, np.uint8)]).reshape(-1, 4)
    return (codes[:, 0] | codes[:, 1] << 2 | codes[:, 2] << 4 | codes[:, 3] << 6).astype(np.uint8).tobytes()


def write_plink(prefix, cols: np.ndarray, bim_rows, iids):
    with open(f"{prefix}.bed", "wb") as fh:
        fh.write(bytes([0x6C, 0x1B, 0x01]))
        for j in range(cols.shape[1]):
            fh.write(pack(cols[:, j]))
    with open(f"{prefix}.bim", "w") as fh:
        fh.writelines(f"{c}\t{vid}\t0\t{p}\t{a1}\t{a2}\n" for c, vid, p, a1, a2 in bim_rows)
    with open(f"{prefix}.fam", "w") as fh:
        fh.writelines(f"{i}\t{i}\t0\t0\t0\t-9\n" for i in iids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    for sub in ("phen", "split", "selection"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    n, m = a.n, 300
    iids = [str(1000000 + i) for i in range(n)]
    maf = rng.uniform(0.05, 0.5, m)
    G = rng.binomial(2, maf, size=(n, m)).astype(np.float32)
    snps = [("8", 143_700_000 + 1000 * j) if 100 <= j < 200 else ("1", 1_000_000 + 1000 * j) for j in range(m)]

    # one-hot BED: 3 rows per SNP, split over two files (people 0..2999 / 3000..n-1)
    onehot = np.stack([(G == k).astype(np.float32) for k in range(3)], axis=2).reshape(n, 3 * m)
    oh_bim = [(c, f"rs{j}_oh{k}", p, "A", "G") for j, (c, p) in enumerate(snps) for k in range(3)]
    cut = 3000
    write_plink(out / "onehot_a", onehot[:cut], oh_bim, iids[:cut])
    write_plink(out / "onehot_b", onehot[cut:], oh_bim, iids[cut:])

    # plain BED with 1% missing calls
    Gp = G.copy()
    Gp[rng.random(Gp.shape) < 0.01] = np.nan
    write_plink(out / "plain", Gp, [(c, f"rs{j}", p, "A", "G") for j, (c, p) in enumerate(snps)], iids)
    # "880k-like" BED: every 3rd SNP of the plain ("8M-like") BED, same people
    sub = list(range(0, m, 3))
    write_plink(out / "sparse", Gp[:, sub], [(snps[j][0], f"rs{j}", snps[j][1], "A", "G") for j in sub], iids)

    # phenotypes: cis-driven, with dominance and an interaction
    cis = np.arange(100, 200)
    beta = rng.normal(0, 1, len(cis)) * (rng.random(len(cis)) < 0.15)
    # covariates like the file of the manuscript: age, sex, centre one-hot (6, complete), batch one-hot (5, reference dropped), 4 PCs
    crng = np.random.default_rng(a.seed + 100)
    age = crng.normal(58, 8, n)
    sex = crng.integers(0, 2, n).astype(float)
    centre = crng.integers(0, 6, n)
    batch = crng.integers(0, 6, n)  # level 0 = reference (no column)
    pcs = crng.normal(0, 1, (n, 4))
    Craw = np.column_stack([age, sex, np.eye(6)[centre], np.eye(6)[batch][:, 1:], pcs])
    cov_effect = 0.03 * (age - 58) + 0.4 * sex + np.array([0, .3, -.3, .2, 0, -.2])[centre]

    for name, s in (("psca", 0), ("lilra3", 1), ("zp3", 2)):
        sig = G[:, cis] @ np.roll(beta, s) + 1.0 * (G[:, 105 + s] == 1) + 0.6 * (G[:, 110] > 0) * (G[:, 130] > 0)
        y = (sig - sig.mean()) / sig.std() * np.sqrt(0.5) + rng.normal(0, np.sqrt(0.5), n) + cov_effect
        with open(out / "phen" / f"{name}.phen", "w") as fh:
            fh.write(f"FID\tIID\t{name}\n")
            for i, (iid, v) in enumerate(zip(iids, y)):
                fh.write(f"{iid}\t{iid}\t{'NA' if i % 397 == 5 else f'{v:.6f}'}\n")

    # gVAMP-style split (FID IID, no header); test also lists 3 people with no genotypes
    perm = rng.permutation(n)
    parts = dict(test=perm[:400], val=perm[400:700], train=perm[700:])
    for s, idx in parts.items():
        extra = [f"99999{k}" for k in range(3)] if s == "test" else []
        with open(out / "split" / f"seed1_{s}.ids", "w") as fh:
            fh.writelines(f"{iids[i]} {iids[i]}\n" for i in idx)
            fh.writelines(f"{e} {e}\n" for e in extra)
        for name in ("psca", "lilra3", "zp3"):  # gVAMP-run style per-protein split phen files (same people)
            with open(out / "split" / f"{name}_run_{s}.phen", "w") as fh:
                fh.write("FID IID value\n")
                fh.writelines(f"{iids[i]} {iids[i]} 0.123\n" for i in idx)
                fh.writelines(f"{e} {e} 0.123\n" for e in extra)

    # covariate files, one per split, each standardized separately (like cov_all_seed1_{train,val,test}.cov), no header
    (out / "cov").mkdir(exist_ok=True)
    for s_, idx in parts.items():
        Z = Craw[idx]
        Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
        with open(out / "cov" / f"cov_all_seed1_{s_}.cov", "w") as fh:
            fh.writelines(f"{iids[i]} {iids[i]} " + " ".join(f"{v:.10g}" for v in z) + "\n" for i, z in zip(idx, Z))

    # region table like gVAMP's *.selection_full_bp.tsv (chr8 SNP j sits at 143_700_000 + 1000 j)
    bp = lambda j: 143_700_000 + 1000 * j  # noqa: E731
    regions = [  # rank, gene_id, gene_name, chrom, start, end, n_snps, n_novel
        (1, "ENSG01", "GENEA", "8", bp(105), bp(110), 6, 6),                 # j105-110
        (3, "ENSG03", "GENEC", "8", bp(108), bp(115), 8, 1),                 # overlaps 1 and 2: only j111 is new
        (2, "intergenic_8_7", "", "8", bp(112), bp(130), 19, 19),            # j112-130 (empty gene_name)
        (4, "ENSG04", "GENED", "8", bp(150), bp(199), 50, 50),               # j150-199 -> 76
        (5, "ENSG05", "GENEE", "8", bp(131) - 500, bp(149) + 500, 19, 19),   # j131-149 -> 95
        (6, "intergenic_1_1", "", "1", 1_000_000, 1_099_000, 100, 100),      # 100 SNPs -> would exceed 100: stop
        (7, "ENSG07", "GENEG", "8", bp(100), bp(104), 5, 5),                 # would fit, but selection stopped
    ]
    cum = 0
    with open(out / "selection" / "zp3.txt", "w") as fh:
        fh.write("rank\tgene_id\tgene_name\tchrom\tstart\tend\tscore\tn_snps\tn_novel\tcumulative\n")
        for r in regions:  # rank 3 written before rank 2 on purpose: the file is sorted by rank
            cum += r[7]
            fh.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]}\t{r[5]}\t{0.1 / r[0]:.6f}\t{r[6]}\t{r[7]}\t{cum}\n")

    # selections
    pick = [105, 110, 120, 130] + [int(j) for j in rng.choice([j for j in cis if j not in (105, 110, 120, 130)], 36, replace=False)]
    with open(out / "selection" / "psca.txt", "w") as fh:
        fh.write("chr\tpos\n")
        fh.write(f"chr8\t{snps[pick[0]][1]}\n8\t999999999   # not in the BED\n")
        fh.writelines(f"chr8\t{snps[j][1]}\n" for j in pick[1:])
    with open(out / "selection" / "lilra3.txt", "w") as fh:
        fh.write("SNP\nrs106\nrs110_oh1\n8:143811000\nrs999999\n")  # 143811000 = rs111
        fh.writelines(f"rs{j}\n" for j in range(150, 200))

    # ---- gVAMP-like per-seed layout (seeds 1 and 2; seed 3 deliberately absent):
    #   global/<seed>/fake/seed<seed>_{train,val,test}.ids, cov/cov_all_seed<seed>_*.cov,
    #   runs/run_seed<seed>_data/<protein>/intermediates/sel.tsv            region table
    #   runs/run_seed<seed>_data/<protein>/init_est/x1_hat_fake_it_<k>.bin  float64 per row of plain.bim, k = 1..4
    #   runs/run_seed<seed>_logs/<protein>/x1_hat_fake_gvamp_output.log     per-iteration table + model-selection summary
    x1_truth = {}
    best_iter = {1: 3, 2: 2}
    for seed in (1, 2):
        srng = np.random.default_rng(1000 + seed)
        if seed == 1:
            sparts = parts
        else:
            perm2 = srng.permutation(n)
            sparts = dict(test=perm2[:400], val=perm2[400:700], train=perm2[700:])
        d = out / "global" / str(seed) / "fake"
        d.mkdir(parents=True, exist_ok=True)
        for s_, idx in sparts.items():
            with open(d / f"seed{seed}_{s_}.ids", "w") as fh:
                fh.writelines(f"{iids[i]} {iids[i]}\n" for i in idx)
            if seed != 1:  # seed 1 covariate files exist already
                Z = Craw[idx]
                Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
                with open(out / "cov" / f"cov_all_seed{seed}_{s_}.cov", "w") as fh:
                    fh.writelines(f"{iids[i]} {iids[i]} " + " ".join(f"{v:.10g}" for v in z) + "\n" for i, z in zip(idx, Z))
        for k_, name in enumerate(("psca", "lilra3", "zp3")):
            run = out / "runs" / f"run_seed{seed}_data" / name
            (run / "intermediates").mkdir(parents=True, exist_ok=True)
            (run / "init_est").mkdir(parents=True, exist_ok=True)
            logd = out / "runs" / f"run_seed{seed}_logs" / name
            logd.mkdir(parents=True, exist_ok=True)
            # region table: zp3 gets the table above; the others one gene region j100-140 + one intergenic j150-170
            if name == "zp3":
                (run / "intermediates" / "sel.tsv").write_text((out / "selection" / "zp3.txt").read_text())
            else:
                (run / "intermediates" / "sel.tsv").write_text(
                    "rank\tgene_id\tgene_name\tchrom\tstart\tend\tscore\tn_snps\tn_novel\tcumulative\n"
                    f"1\tENSG10\tGENE{k_}\t8\t{bp(100)}\t{bp(140)}\t0.5\t41\t41\t41\n"
                    f"2\tintergenic_8_9\t\t8\t{bp(150)}\t{bp(170)}\t0.2\t21\t21\t62\n")
            # iterates: at the best iteration the largest |x1| sit on this protein's causal SNPs; other iterations
            # put their largest values elsewhere (chr1 SNPs), so using the wrong iterate is detectable
            causal = [int(j) for j in cis[np.roll(beta, k_) != 0]] + [105 + k_, 110, 130]
            lines, rows_ = [], []
            for it in range(1, 5):
                x = srng.normal(0, 1e-3, m)
                x[srng.random(m) < 0.3] = 0.0
                if it == best_iter[seed]:
                    x[causal] = srng.uniform(0.05, 0.5, len(causal)) * srng.choice([-1, 1], len(causal))
                    x1_truth[f"x1_{name}_s{seed}"] = x
                else:
                    hot = srng.choice(np.arange(0, 100), 15, replace=False)
                    x[hot] = srng.uniform(0.05, 0.5, 15)
                path = run / "init_est" / f"x1_hat_fake_it_{it}.bin"
                x.astype(np.float64).tofile(path)
                lines.append(f"filepath_out is {path}\n")
                v1, v2 = (0.30 + 0.05 * it, 0.31 + 0.05 * it) if it <= best_iter[seed] else (0.2, 0.21)
                rows_.append(f"   {it} | {v1:.10f} {v2:.10f} | {v1 - 0.02:.10f} {v2 - 0.02:.10f} |         -nan {v2 - 0.01:.10f}\n")
            bv = 0.31 + 0.05 * best_iter[seed]
            log_text = ("gVAMP fake log\n" + "".join(lines) + "\n  it |       val_x1       val_x2 |      test_x1      test_x2 |"
                        " test_x1_corr test_x2_corr\n" + "-" * 110 + "\n" + "".join(rows_) +
                        f"\n=== Model Selection Results ===\nBest validation R2 = {bv:.10f} at iteration {best_iter[seed]} "
                        f"using x2_hat\nCorresponding test R2 = {bv - 0.02:.10f}\nCorresponding test R2_corr = {bv - 0.01:.10f}\n"
                        "Covariate effects at best iteration: 0.1, -0.2\n")
            (logd / "x1_hat_fake_gvamp_output.log").write_text(log_text)
            # an unfinished run (no summary) and a log of another run with a different best iteration
            (logd / "x1_hat_fake_unfinished.log").write_text(log_text.split("=== Model")[0])
            (logd / "x1_hat_other_gvamp_output.log").write_text(log_text.replace(
                f"at iteration {best_iter[seed]} ", f"at iteration {best_iter[seed] % 4 + 1} "))

            # "large run on 8M one-hot" stand-in: one-hot rows of SNPs 100..199 (300 rows), BED split into
            # train/val/test files by this seed's split; two gVAMP runs (prA, prB) over these rows, prB has the better
            # validation R2 (0.60 at iteration 3) and its iterate 3 puts the largest |x1| on this protein's causal SNPs
            run8 = out / "runs" / f"run8_seed{seed}_data" / name
            (run8 / "intermediates").mkdir(parents=True, exist_ok=True)
            (run8 / "iterates").mkdir(parents=True, exist_ok=True)
            log8 = out / "runs" / f"run8_seed{seed}_logs" / name
            log8.mkdir(parents=True, exist_ok=True)
            rows8 = list(range(300, 600))
            for s_, idx in sparts.items():
                write_plink(run8 / "intermediates" / f"fake_mapped_{s_}", onehot[np.sort(idx)][:, rows8],
                            [oh_bim[r] for r in rows8], [iids[i] for i in np.sort(idx)])
            for est, (bit, bval) in (("prA", (2, 0.50)), ("prB", (3, 0.60))):
                lines8 = []
                for it in range(1, 4):
                    x = srng.normal(0, 1e-3, 300)
                    if est == "prB" and it == bit:
                        for j in causal:
                            x[3 * (j - 100) + srng.integers(0, 3)] = srng.uniform(0.05, 0.5) * srng.choice([-1, 1])
                        x1_truth[f"x1L_{name}_s{seed}"] = x
                    else:
                        x[srng.choice(300, 20, replace=False)] = srng.uniform(0.05, 0.5, 20)
                    p8 = run8 / "iterates" / f"x1_hat_fake_mapped_{est}_it_{it}.bin"
                    x.astype(np.float64).tofile(p8)
                    lines8.append(f"filepath_out is {p8}\n")
                (log8 / f"x1_hat_fake_mapped_{est}_gvamp_output.log").write_text(
                    "".join(lines8) + f"Best validation R2 = {bval:.10f} at iteration {bit} using x2_hat\n"
                    f"Corresponding test R2 = {bval - 0.02:.10f}\n")
            (log8 / "x1_hat_fake_gvamp_output.log").write_text(  # an init-run log the X1_LOG wildcard must not match
                "Best validation R2 = 0.9900000000 at iteration 1 using x1_hat\nCorresponding test R2 = 0.98\n")

    np.savez(out / "truth.npz", Craw=Craw, centre=centre, batch=batch, G=G, Gp=Gp, iids=np.array(iids), snp_chr=np.array([c for c, _ in snps]),
             snp_pos=np.array([p for _, p in snps]), pick=np.array(pick), **x1_truth)
    print(f"fake data in {out}: {n} people, {m} SNPs ({3 * m} one-hot rows in 2 files + plain BED)")


if __name__ == "__main__":
    main()
