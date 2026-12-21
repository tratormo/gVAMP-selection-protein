# Demo

```bash
bash demo/run_demo.sh small        # 1.5 minutes: quick test of the installation
bash demo/run_demo.sh standard     # larger data set, two budgets
```

runs gVAMP and XGBoost on a simulated data set, and Kumo if it is installed, and compares the results with a
reference run. `WALKTHROUGH.md`
goes through the steps one by one. The files of this folder:

| File | Content |
|---|---|
| `run_demo.sh` | the demo, start to finish (`--help` lists its options) |
| `WALKTHROUGH.md` | every step explained, with its command and its files |
| `make_demo_data.py`, `check_demo_data.py` | the simulated data and their checks |
| `traits.txt` | the trait names |
| `small/`, `standard/` | per data set: `config.sh` (settings of the run), `paths.env` (where the files are), `kumo_config.sh` (settings of the optional Kumo stage), `expected/` (reference: checksums of the data, results table) |

The demo writes to `small/data`, `small/output`, `standard/data` and `standard/output`.

## The two data sets

Both are simulated with the same program and have the same file types as the real analysis. Nothing in them comes
from real people.

| | `small` | `standard` |
|---|---|---|
| People | 1,600: 1,000 for training, 300 for validation, 300 for testing | 4,000: 3,000 / 500 / 500 |
| Dense panel | 6,000 variants on two chromosomes | 16,000 variants on two chromosomes |
| Reduced panel (dense panel pruned at r² 0.5) | 972 variants | 2,793 variants |
| Gene annotation, in GENCODE's GTF format | 17 genes, 14 of them protein-coding | 44 genes, 36 of them protein-coding |
| Budgets | 10% of the reduced panel | 5% and 2.5% |
| Size of the data | 3 MB | 20 MB |

The dense panel has about one variant per 350 bp, in LD blocks of 20 to 80 variants, with minor-allele frequencies
of 3% to 50%. Inside an LD block there are 3 to 7 founder haplotypes; every simulated chromosome copies one
founder per block. Variants that separate the founders in the same way are in near-perfect LD, so the reduced
panel keeps about one variant in six and most planted variants are in the dense panel only, each tagged by a
reduced-panel variant. Genes are 20 to 60 kb long.

There are 12 covariates: age, sex, four columns in place of principal components, four centre indicators and two
batch indicators.

```bash
python demo/make_demo_data.py --preset small --out demo/small/data
python demo/check_demo_data.py --data demo/small/data --reference demo/small/expected/MD5SUMS
```

The first command takes a second or two; the second runs 26 checks and reports whether the files are
byte-identical to the reference (they were under Python 3.12 and 3.13 with numpy 1.26.4 and 2.5.5).

## The three traits

`prota`, `protb` and `protc` stand in for three proteins. Each has a few planted effects, so that it is easy to
see what the methods find:

| Trait | Genetic effects (share of the trait's variance) | Covariate effects | What it shows |
|---|---|---|---|
| `prota` | additive: two cis variants in different LD blocks of one gene (26% and 8%), two trans variants in genes (4% and 3%), one between genes (3%) | linear: age, sex, batch | a linear signal: gVAMP and XGBoost are close |
| `protb` | non-additive: a recessive cis variant (15%), and a trans variant that acts only in carriers of a second trans variant on the other chromosome (25%) | linear: age, sex, centre | non-linear genetics: Stage 2 with genotype classes gains over Stage 1, XGBoost gains further |
| `protc` | additive: a cis variant (16%) and two trans variants (5% and 4%) | non-linear: a curved effect of age, and an age effect that differs between the sexes (17% together with a linear age effect) | non-linear covariates: the genetics are found by gVAMP, the covariate signal by XGBoost |

`<data set>/data/truth/causal_variants.tsv` lists every planted variant, `truth/design.json` the settings and the
realised variance shares, and `truth/true_signal.tsv` every person's planted signal, that is, the phenotype
without its noise. The demo's results table uses the last one for its "ceiling" column: the accuracy of the
planted signal itself in the test people, which no model can exceed except by chance. A linear model on allele counts cannot capture all of `protb`: the recessive effect
needs the genotype classes, and the conditional effect needs a model with interactions. In `protc` the variants
are easy; what a linear model misses is in the covariates.

Other sizes or another seed: `python demo/make_demo_data.py --help`. The reference results in `expected/` belong
to the presets with the default seed.
