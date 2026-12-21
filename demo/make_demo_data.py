#!/usr/bin/env python3
"""
make_demo_data.py - simulated data set for the demo (no real data, numpy only).

Writes, into --out:

  geno/dense.{bed,bim,fam}       dense panel: every simulated variant, with local LD
  geno/reduced.{bed,bim,fam}     reduced panel: LD-pruned subset of the dense panel (r2 < 0.5 to kept neighbours)
  phen/<trait>.phen              one file per trait: "FID IID value", standardised, no header
  cov/covariates.cov             "FID IID age sex pc1..pc4 centre_1..centre_4 batch_1..batch_2", with header
  annotation/demo_genes.gtf      gene annotation in GENCODE format (protein-coding genes and a few others)
  truth/causal_variants.tsv      the planted effects of every trait
  truth/true_signal.tsv          every person's planted signal (phenotype without its noise), per trait
  truth/genes.tsv                the simulated genes
  truth/design.json              all settings and summary numbers
  MD5SUMS                        checksum of every file above

Three traits stand in for three proteins:

  prota   linear: two additive cis variants in one gene and three additive trans variants; linear covariate effects
  protb   non-additive: a recessive cis variant, and a trans variant that acts only in carriers of a second trans
          variant
  protc   non-linear in the covariates: three additive variants, a curved effect of age and an effect of age that
          differs between the sexes

Everything is drawn from one seed with numpy's Generator (uniform and standard normal draws only), so the same
seed gives the same files. MD5SUMS lets you check that.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

TRAITS = ("prota", "protb", "protc")
PRESETS = {"small": dict(n=1600, variants_per_chrom=3000), "standard": dict(n=4000, variants_per_chrom=8000)}


# ----------------------------------------------------------------------------- genotypes
def simulate_chromosome(rng, n: int, m: int, start_bp: int):
    """Genotypes (n x m int8, count of allele A1) with block-wise LD, and their positions and LD block numbers.

    The chromosome is cut into LD blocks of 20 to 80 variants. Inside a block there are 3 to 7 founder haplotypes
    with random frequencies of at least 3%; each of the 2n haplotypes of the sample copies one founder per block,
    independently between blocks (a recombination hotspot at every block boundary), and 0.4% of the copied alleles
    are flipped. Variants of a block that separate the founders in the same way are therefore in near-perfect LD,
    as in a real imputed panel, and no variant is rarer than about 3%. Allele A1 is the minor allele in the sample.
    """
    geno = np.zeros((n, m), dtype=np.int8)
    block_id = np.zeros(m, dtype=np.int32)
    b0, k = 0, 0
    while b0 < m:
        length = min(int(20 + rng.random() * 60), m - b0)
        n_founders = 3 + int(rng.random() * 5)
        w = -np.log(rng.random(n_founders))
        w = 0.03 + (1 - 0.03 * n_founders) * w / w.sum()          # founder frequencies, each at least 3%
        founders = rng.random((n_founders, length)) < 0.35        # allele of each founder at each variant
        for j in np.where(founders.all(axis=0) | ~founders.any(axis=0))[0]:
            founders[:, j] = False                                # no variant may be the same in all founders
            founders[int(rng.random() * n_founders), j] = True
        copied = np.searchsorted(np.cumsum(w), rng.random(2 * n)).clip(max=n_founders - 1)
        hap = founders[copied] ^ (rng.random((2 * n, length)) < 0.004)
        geno[:, b0:b0 + length] = hap[:n].astype(np.int8) + hap[n:].astype(np.int8)
        block_id[b0:b0 + length] = k
        b0 += length
        k += 1
    flip = geno.mean(axis=0) > 1.0                                # count the minor allele
    geno[:, flip] = 2 - geno[:, flip]
    # positions: 150 to 550 bp between neighbours (about one variant per 350 bp, as in an imputed panel)
    pos = start_bp + np.cumsum((150 + 400 * rng.random(m)).astype(np.int64))
    return geno, pos, block_id


def ld_prune(geno: np.ndarray, r2_max: float = 0.5, lookback: int = 40) -> np.ndarray:
    """Greedy pruning along the chromosome: keep a variant if its r2 with each of the last kept variants is below
    r2_max. Monomorphic variants are dropped. Returns the kept column indices."""
    n, m = geno.shape
    kept: list[int] = []
    kept_std = np.empty((lookback, n), dtype=np.float32)   # ring buffer of the standardised kept columns
    for j in range(m):
        g = geno[:, j].astype(np.float32)
        s = g.std()
        if s == 0:
            continue
        g = (g - g.mean()) / s
        k = min(len(kept), lookback)
        if k:
            r = kept_std[:k] @ g / n
            if float(np.max(r * r)) >= r2_max:
                continue
        kept_std[len(kept) % lookback] = g
        kept.append(j)
    return np.asarray(kept, dtype=np.int64)


# ----------------------------------------------------------------------------- PLINK files
def write_bed(path: Path, geno: np.ndarray) -> None:
    """PLINK 1 binary genotypes, variant-major. geno holds the count of allele A1 (.bim column 5): 0, 1 or 2."""
    n, m = geno.shape
    lut = np.array([0b11, 0b10, 0b00], dtype=np.uint8)     # 0 copies of A1 -> 11, 1 -> 10, 2 -> 00
    pad = (-n) % 4
    with open(path, "wb") as fh:
        fh.write(bytes([0x6C, 0x1B, 0x01]))
        for c0 in range(0, m, 2000):
            codes = lut[geno[:, c0:c0 + 2000].T]            # variants x people
            if pad:
                codes = np.concatenate([codes, np.zeros((codes.shape[0], pad), np.uint8)], axis=1)
            codes = codes.reshape(codes.shape[0], -1, 4)
            packed = codes[:, :, 0] | (codes[:, :, 1] << 2) | (codes[:, :, 2] << 4) | (codes[:, :, 3] << 6)
            fh.write(packed.astype(np.uint8).tobytes())


def write_plink(prefix: Path, geno, bim_rows, iids) -> None:
    write_bed(Path(f"{prefix}.bed"), geno)
    with open(f"{prefix}.bim", "w") as fh:
        fh.writelines(f"{c}\t{vid}\t0\t{bp}\t{a1}\t{a2}\n" for c, vid, bp, a1, a2 in bim_rows)
    with open(f"{prefix}.fam", "w") as fh:
        fh.writelines(f"{i}\t{i}\t0\t0\t0\t-9\n" for i in iids)


# ----------------------------------------------------------------------------- genes
def simulate_genes(rng, chrom: str, pos: np.ndarray, first_number: int):
    """Genes laid along one chromosome: 20 to 60 kb long, 40 to 140 kb apart; every fifth one is not protein-coding."""
    genes, cursor, k = [], int(pos[0]) + 30_000, first_number
    while cursor + 50_000 < int(pos[-1]):
        length = int(20_000 + 40_000 * rng.random())
        biotype = "lncRNA" if k % 5 == 0 else "protein_coding"
        genes.append(dict(gene_id=f"DEMOG{k:05d}", gene_name=f"GENE{k:03d}", chrom=chrom, start=cursor,
                          end=cursor + length, strand="+" if rng.random() < 0.5 else "-", biotype=biotype))
        cursor += length + int(40_000 + 100_000 * rng.random())
        k += 1
    return genes


def write_gtf(path: Path, genes) -> None:
    with open(path, "w") as fh:
        fh.write("##description: simulated gene annotation for the demo (not a real genome)\n##format: gtf\n")
        for g in genes:
            attrs = (f'gene_id "{g["gene_id"]}.1"; gene_type "{g["biotype"]}"; gene_name "{g["gene_name"]}"; '
                     f'level 2;')
            fh.write(f'chr{g["chrom"]}\tDEMO\tgene\t{g["start"]}\t{g["end"]}\t.\t{g["strand"]}\t.\t{attrs}\n')
            tattrs = attrs + f' transcript_id "{g["gene_id"].replace("G", "T")}.1";'
            fh.write(f'chr{g["chrom"]}\tDEMO\ttranscript\t{g["start"]}\t{g["end"]}\t.\t{g["strand"]}\t.\t{tattrs}\n')


# ----------------------------------------------------------------------------- traits
def std(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / v.std()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder (created)")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="standard",
                    help="size of the data set: " + "; ".join(f"{k}: {v['n']:,} people, {v['variants_per_chrom']:,} "
                                                              "variants per chromosome" for k, v in sorted(PRESETS.items())))
    ap.add_argument("--n", type=int, default=None, help="people (default: from the preset)")
    ap.add_argument("--variants-per-chrom", type=int, default=None,
                    help="dense-panel variants per chromosome (default: from the preset)")
    ap.add_argument("--chromosomes", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261218)
    a = ap.parse_args()
    a.n = a.n or PRESETS[a.preset]["n"]
    a.variants_per_chrom = a.variants_per_chrom or PRESETS[a.preset]["variants_per_chrom"]
    out = Path(a.out)
    for sub in ("geno", "phen", "cov", "annotation", "truth"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    n = a.n
    iids = [f"ID{1000001 + i}" for i in range(n)]

    # ---- genotypes, gene annotation -------------------------------------------------------------------------
    alleles = ("A", "C", "G", "T")
    geno_parts, bim, genes, reduced_cols, block_parts = [], [], [], [], []
    offset = 0
    for c in range(1, a.chromosomes + 1):
        g, pos, block_id = simulate_chromosome(rng, n, a.variants_per_chrom, start_bp=1_000_000)
        keep = ld_prune(g)
        reduced_cols.append(keep + offset)
        for j in range(g.shape[1]):
            i1 = int(rng.random() * 4)
            i2 = (i1 + 1 + int(rng.random() * 3)) % 4
            bim.append((str(c), f"v{c}_{j + 1:05d}", int(pos[j]), alleles[i1], alleles[i2]))
        genes += simulate_genes(rng, str(c), pos, first_number=len(genes) + 1)
        geno_parts.append(g)
        block_parts.append(block_id + (block_parts[-1].max() + 1 if block_parts else 0))
        offset += g.shape[1]
    G = np.concatenate(geno_parts, axis=1)
    ld_block = np.concatenate(block_parts)
    reduced = np.concatenate(reduced_cols)
    m = G.shape[1]
    chrom = np.array([r[0] for r in bim])
    bp = np.array([r[2] for r in bim], dtype=np.int64)
    in_reduced = np.zeros(m, dtype=bool)
    in_reduced[reduced] = True
    freq = G.mean(axis=0) / 2.0                       # A1 (minor allele) frequency in the sample
    obs_maf = np.minimum(freq, 1 - freq)

    write_plink(out / "geno" / "dense", G, bim, iids)
    write_plink(out / "geno" / "reduced", G[:, reduced], [bim[j] for j in reduced], iids)
    write_gtf(out / "annotation" / "demo_genes.gtf", genes)

    # ---- covariates ---------------------------------------------------------------------------------------------
    age = 40 + 30 * rng.random(n)
    sex = (rng.random(n) < 0.5).astype(float)
    # four columns in the place of genetic principal components; the simulated population has no structure, so
    # they are noise and carry no effect
    pcs = rng.standard_normal((n, 4))
    centre = (rng.random(n) * 4).astype(int)          # 4 centres, complete indicator coding
    batch = (rng.random(n) * 3).astype(int)           # 3 batches, batch 0 is the reference (no column)
    centre_oh = np.stack([(centre == k).astype(float) for k in range(4)], axis=1)
    batch_oh = np.stack([(batch == k).astype(float) for k in (1, 2)], axis=1)
    cov_names = ["age", "sex"] + [f"pc{k}" for k in range(1, 5)] + [f"centre_{k}" for k in range(1, 5)] + \
                ["batch_1", "batch_2"]
    with open(out / "cov" / "covariates.cov", "w") as fh:
        fh.write("FID\tIID\t" + "\t".join(cov_names) + "\n")
        for i in range(n):
            vals = [f"{age[i]:.2f}", f"{int(sex[i])}"] + [f"{v:.5f}" for v in pcs[i]] + \
                   [f"{int(v)}" for v in centre_oh[i]] + [f"{int(v)}" for v in batch_oh[i]]
            fh.write(f"{iids[i]}\t{iids[i]}\t" + "\t".join(vals) + "\n")
    cov_effect = {
        "prota": 0.25 * std(age) + 0.30 * (sex - 0.5) + 0.35 * (batch == 1) - 0.25 * (batch == 2),
        "protb": -0.20 * std(age) + 0.50 * (sex - 0.5) + 0.30 * (centre == 2),
        # protc: besides a small linear part, a curved age effect (lowest in the middle of the age range) and an age
        # effect of opposite direction in the two sexes. Neither is a linear function of the covariate columns.
        "protc": 0.15 * std(age) + 0.354 * std(age) ** 2 + 0.447 * std(age) * (sex - 0.5),
    }

    # ---- planted effects ----------------------------------------------------------------------------------------
    coding = [g for g in genes if g["biotype"] == "protein_coding"]
    by_chrom = {c: [g for g in coding if g["chrom"] == c] for c in sorted({g["chrom"] for g in coding})}

    def in_gene(g):
        return np.where((chrom == g["chrom"]) & (bp >= g["start"]) & (bp <= g["end"]))[0]

    # Planted variants are taken from LD blocks that lie entirely inside a gene (or entirely between genes), so
    # that the reduced-panel variants that tag them are in the same gene window.
    n_blocks = int(ld_block.max()) + 1
    first = np.searchsorted(ld_block, np.arange(n_blocks), side="left")
    last = np.searchsorted(ld_block, np.arange(n_blocks), side="right") - 1
    genic = np.zeros(m, dtype=bool)
    for g in genes:
        genic[(chrom == g["chrom"]) & (bp >= g["start"] - 1000) & (bp <= g["end"] + 1000)] = True
    block_genic = np.array([genic[first[k]:last[k] + 1].any() for k in range(n_blocks)])
    used: set[int] = set()
    truth = []                      # one row per planted variant
    components = {t: [] for t in TRAITS}    # (standardised component, share of the trait's variance)

    def core(g):
        """Variants of the LD blocks that lie entirely inside gene g."""
        idx = in_gene(g)
        blocks = [k for k in np.unique(ld_block[idx]) if bp[first[k]] >= g["start"] and bp[last[k]] <= g["end"]]
        return idx[np.isin(ld_block[idx], blocks)]

    def candidates(pool, lo, hi, not_in_block=None):
        return [int(j) for j in pool if lo <= obs_maf[j] <= hi and int(j) not in used and ld_block[j] != not_in_block]

    def draw(cands):
        j = cands[int(rng.random() * len(cands))]
        used.add(j)
        return j

    def gene_with_variant(c, avoid, lo, hi, second=None):
        """A protein-coding gene on chromosome c, away from the genes in avoid, with a variant in the frequency
        range (and, with second=(lo, hi), another one in a different LD block). Returns the gene and the variant."""
        for min_dist in (400_000, 150_000, 0):
            ok = []
            for g in by_chrom[c]:
                if any(g is x or (g["chrom"] == x["chrom"] and abs(g["start"] - x["start"]) < min_dist) for x in avoid):
                    continue
                cands = candidates(core(g), lo, hi)
                if second:
                    cands = [j for j in cands if candidates(core(g), *second, not_in_block=ld_block[j])]
                if cands:
                    ok.append((g, cands))
            if ok:
                g, cands = ok[int(rng.random() * len(ok))]
                return g, draw(cands)
        raise RuntimeError(f"no gene on chromosome {c} has a variant with frequency {lo} to {hi}: use more variants "
                           "per chromosome or another seed")

    def add(trait, j, kind, share, gene=None, partner=None, component=None):
        truth.append(dict(trait=trait, variant=bim[j][1], chrom=bim[j][0], bp=int(bp[j]), a1_freq=round(float(freq[j]), 4),
                          in_reduced_panel=int(in_reduced[j]), effect=kind, variance_share=share,
                          gene=gene["gene_name"] if gene else "intergenic", partner=partner or ""))
        if component is not None:
            components[trait].append((std(component), share))

    def dosage(j):
        return G[:, j].astype(float)

    chroms = sorted(by_chrom)
    c1, c2 = chroms[0], chroms[-1]

    # prota: additive. Two cis variants in different LD blocks of one gene, two trans variants in genes, one between genes.
    gA, j = gene_with_variant(c1, [], 0.20, 0.50, second=(0.10, 0.50))
    add("prota", j, "additive, cis", 0.26, gA, component=dosage(j))
    j2 = draw(candidates(core(gA), 0.10, 0.50, not_in_block=ld_block[j]))
    add("prota", j2, "additive, cis", 0.08, gA, component=dosage(j2))
    gT1, j = gene_with_variant(c2, [], 0.10, 0.50)
    add("prota", j, "additive, trans", 0.04, gT1, component=dosage(j))
    gT2, j = gene_with_variant(c1, [gA], 0.10, 0.50)
    add("prota", j, "additive, trans", 0.03, gT2, component=dosage(j))
    planted = [r["bp"] for r in truth if r["chrom"] == c2]
    between = [j for j in np.where(~block_genic[ld_block] & (chrom == c2))[0] if all(abs(int(bp[j]) - x) > 300_000 for x in planted)]
    j = draw(candidates(between, 0.15, 0.50) or candidates(np.where(~block_genic[ld_block])[0], 0.05, 0.50))
    add("prota", j, "additive, trans", 0.03, component=dosage(j))

    # protb: non-additive. A recessive cis variant, and a trans variant that acts only in carriers of a second trans
    # variant (on another chromosome). Both variants of the pair have a frequency of 0.20 to 0.30: about two fifths
    # of that effect is then a pure interaction, which no model that is additive over variants can represent.
    gB, j = gene_with_variant(c2, [], 0.35, 0.50)
    add("protb", j, "recessive, cis", 0.15, gB, component=(G[:, j] == 2).astype(float))       # two copies of the minor allele
    gE1, j1 = gene_with_variant(c1, [], 0.20, 0.30)
    gE2, j2 = gene_with_variant(c2, [gB], 0.20, 0.30)
    add("protb", j1, "acts only in carriers of the partner, trans", 0.25, gE1, partner=bim[j2][1],
        component=dosage(j1) * (G[:, j2] > 0))
    add("protb", j2, "switches the partner's effect on, trans", 0.25, gE2, partner=bim[j1][1])

    # protc: three additive variants (one cis, two trans); its non-linear part is in the covariates (above).
    gC, j = gene_with_variant(c1, [], 0.25, 0.50)
    add("protc", j, "additive, cis", 0.16, gC, component=dosage(j))
    gC2, j = gene_with_variant(c2, [], 0.15, 0.50)
    add("protc", j, "additive, trans", 0.05, gC2, component=dosage(j))
    gC3, j = gene_with_variant(c1, [gC], 0.15, 0.50)
    add("protc", j, "additive, trans", 0.04, gC3, component=dosage(j))

    # ---- phenotypes ----------------------------------------------------------------------------------------------
    summary = {}
    signal = {}                     # the noise-free part of every trait, on the scale of the phenotype file
    for t in TRAITS:
        genetic = sum(np.sqrt(share) * comp for comp, share in components[t])
        cov_part = cov_effect[t] - cov_effect[t].mean()
        var_g = float(genetic.var())
        var_c = float(cov_part.var())
        resid = max(1.0 - sum(s for _, s in components[t]) - var_c, 0.05)
        noise = np.sqrt(resid) * rng.standard_normal(n)
        y = genetic + cov_part + noise
        total = float(y.var())
        signal[t] = (genetic + cov_part - y.mean()) / y.std()
        y = std(y)
        with open(out / "phen" / f"{t}.phen", "w") as fh:
            fh.writelines(f"{iids[i]}\t{iids[i]}\t{y[i]:.6f}\n" for i in range(n))
        summary[t] = dict(variance_genetic=round(var_g / total, 4), variance_covariates=round(var_c / total, 4),
                          variance_noise=round(float(noise.var()) / total, 4), planted_variants=len([r for r in truth if r["trait"] == t]))

    # ---- truth tables ----------------------------------------------------------------------------------------
    with open(out / "truth" / "causal_variants.tsv", "w") as fh:
        cols = ["trait", "variant", "chrom", "bp", "a1_freq", "in_reduced_panel", "effect", "variance_share", "gene", "partner"]
        fh.write("\t".join(cols) + "\n")
        for r in truth:
            fh.write("\t".join(str(r[c]) for c in cols) + "\n")
    with open(out / "truth" / "true_signal.tsv", "w") as fh:
        fh.write("FID\tIID\t" + "\t".join(TRAITS) + "\n")
        fh.writelines(f"{iids[i]}\t{iids[i]}\t" + "\t".join(f"{signal[t][i]:.6f}" for t in TRAITS) + "\n" for i in range(n))
    with open(out / "truth" / "genes.tsv", "w") as fh:
        fh.write("gene_id\tgene_name\tchrom\tstart\tend\tbiotype\tn_dense\tn_reduced\n")
        for g in genes:
            idx = in_gene(g)
            fh.write(f'{g["gene_id"]}\t{g["gene_name"]}\t{g["chrom"]}\t{g["start"]}\t{g["end"]}\t{g["biotype"]}\t'
                     f'{len(idx)}\t{int(in_reduced[idx].sum())}\n')
    design = dict(seed=a.seed, people=n, chromosomes=a.chromosomes, dense_variants=int(m), reduced_variants=int(len(reduced)),
                  genes=len(genes), protein_coding_genes=len(coding), covariate_columns=len(cov_names),
                  covariates=cov_names, traits=summary, numpy=np.__version__)
    for t, g_own in zip(TRAITS, (gA, gB, gC)):
        design["traits"][t]["cis_gene"] = g_own["gene_name"]
    (out / "truth" / "design.json").write_text(json.dumps(design, indent=2) + "\n")

    # ---- checksums -----------------------------------------------------------------------------------------------
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MD5SUMS" and p.name != "design.json")
    with open(out / "MD5SUMS", "w") as fh:
        for p in files:
            fh.write(f"{hashlib.md5(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}\n")

    print(f"people {n} | dense panel {m} variants | reduced panel {len(reduced)} variants "
          f"({100 * len(reduced) / m:.1f}%) | genes {len(genes)} ({len(coding)} protein-coding) | covariates {len(cov_names)}")
    for t in TRAITS:
        s = summary[t]
        print(f"  {t}: planted variants {s['planted_variants']}, variance from genotypes {s['variance_genetic']:.2f}, "
              f"from covariates {s['variance_covariates']:.2f}, noise {s['variance_noise']:.2f}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
