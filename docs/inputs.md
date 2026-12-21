# Input files

The formats below are the ones `demo/make_demo_data.py` writes, so `demo/small/data/` holds a small example of
each once the demo has run.
Their locations go into the paths file (`config/paths.env`).

## Genotypes

PLINK 1 binary files (`.bed`, `.bim`, `.fam`), variant-major. Two sets with the same people in the same order:

- **reduced panel** (`BED_REDUCED`), for Stage 1: a pruned set of variants (in the manuscript, LD r² below 0.5
  within 1 Mb);
- **dense panel** (`BED_DENSE`), for Stage 2: all variants.

Variants are sorted by chromosome and position. Chromosome codes are written without a `chr` prefix. Variant IDs
are unique. A person appears once, and FID and IID are identical (the XGBoost script matches people on the first
ID column).

Stage 2 reads the dense panel in **genotype-class coding** (`BED_DENSE_CHANNELED`): three columns per variant, one
indicator each for two, one and zero copies of the first allele of the `.bim` file. It is written once, before the
pipeline is started:

```bash
bash preprocess/make_channels.sh <dense panel prefix> <output prefix> --ntasks 8
```

The output is again a PLINK set; its `.bim` file names the three columns of a variant `<id>_oh0`, `<id>_oh1`,
`<id>_oh2`, and a missing genotype stays missing in all three. The pipeline reads this file with PLINK 1.9. If the
number of people is not a multiple of four, PLINK 2 rejects it (the unused bits of the last byte of a row are not
all zero); PLINK 1.9 ignores them.

## Phenotypes

One file per trait in the folder `PHEN_FULL_DIR`, named `<trait>.phen`, with one line per person and no header:

```
FID  IID  value
```

Separated by blanks or tabs. In the manuscript the values are standardised (mean 0 and variance 1 over all
people). Centre your values as well: the solver rescales a phenotype but does not remove its mean, and it has no
intercept unless the covariates span a constant (`solver/README.md`). The solver reads `NA` as a missing value;
the demo has none, and the XGBoost and Kumo steps were only run with complete phenotypes.

`PROTEINS_FILE` lists the trait names, one per line.

## Covariates

Start from one table for all traits with a header line and one line per person:

```
FID  IID  age  sex  pc1  ...
```

All columns are numbers; a categorical covariate is given as 0/1 indicator columns. Then

```bash
python preprocess/prepare_covariates.py --cov <table> --fam <reduced panel>.fam --out <file without header>
```

checks the table and writes the form the pipeline reads (`COV_BASE_RAW_FILE`): the same lines without the header,
for the people of the `.fam` file and in its order. It also prints the number of covariate columns, which is the
setting `C` of the pipeline config. A header line, a text entry or an empty field in that file would stop the
solver, which reads every entry as a number.

The XGBoost and Kumo steps and the marginal baseline read the table with its header: give its location as
`COV_TABLE_FILE`. The names in the header are how single covariates are referred to (the Kumo config names the
age and sex columns, for example).

## Gene annotation

A GTF file (`GTF_FILE`, not compressed). Only rows of feature type `gene` whose attributes hold
`gene_type "protein_coding"` (GENCODE) or `gene_biotype "protein_coding"` (Ensembl) are used, with their `gene_id`
and `gene_name`. The coordinates must be on the same genome build as the `.bim` files.

## Split

The pipeline draws the training, validation and test people itself, from a seed and the two set sizes of the
config, and writes the three groups as `seed<seed>_{train,val,test}.ids` (lines `FID IID`) next to the split
genotypes in `STORAGE_DIR/global_data/<seed>/<reduced panel name>/`.
