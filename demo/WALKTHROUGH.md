# The demo, step by step

`bash demo/run_demo.sh small` runs steps 1 to 5 below in one go, and step 6 if the Kumo model is installed. This page goes through them one at a time: what a
step does, the command behind it, what it reads and what it writes. All commands are run from the top folder of
the repository, with the tools available and the programs built (the recipes in `README.md`).

The page uses the `small` data set. The `standard` one works the same way: write `standard` wherever `small`
appears. Everything the demo writes goes to `demo/small/data/` (the simulated data) and `demo/small/output/`. Both
folders can be deleted at any time; `bash demo/run_demo.sh small --clean` does that before it starts.

| Step | | Time on two cores (`small`) |
|---|---|---|
| 1 | Simulated data | 2 s |
| 2 | Inputs derived from the data: covariate file, genotype-class coding | 1 s |
| 3 | gVAMP: split, regions, blocks, Stage 1, selection, mapping, Stage 2 | 45 s |
| 4 | XGBoost on the selected variants | 45 s |
| 5 | Results table and comparison with the reference run | 1 s |
| 6 | Optional: Kumo tabular foundation model | 1.5 min on a CPU; needs its own environment |
| 7 | Optional: marginal baseline | 2 s |

Steps 8 and 9 show how to check a run, repeat a part of it, and send the same jobs through SLURM. The times are
from an idle machine; on a shared one the solver can be two to three times slower.

## 1. Simulated data

```bash
python demo/make_demo_data.py --preset small --out demo/small/data
python demo/check_demo_data.py --data demo/small/data --reference demo/small/expected/MD5SUMS
```

Writes the input files of a small study: 1,600 people, a dense panel of 6,000 variants on two chromosomes with
local LD, an LD-pruned reduced panel of 972 variants, 12 covariates, an annotation of 17 genes and three traits
with planted effects. `demo/README.md` describes the data and the effects. The second command checks the files
(26 checks) and compares them with the reference checksums.

```
demo/small/data/geno/dense.{bed,bim,fam}       dense panel
demo/small/data/geno/reduced.{bed,bim,fam}     reduced panel
demo/small/data/phen/{prota,protb,protc}.phen  one phenotype file per trait
demo/small/data/cov/covariates.cov             covariate table with header
demo/small/data/annotation/demo_genes.gtf      gene annotation
demo/small/data/truth/                         the planted variants and signal (not an input: used in step 5 only)
```

## 2. Inputs derived from the data

```bash
python preprocess/prepare_covariates.py --cov demo/small/data/cov/covariates.cov \
    --fam demo/small/data/geno/reduced.fam --out demo/small/output/inputs/covariates_noheader.cov
bash preprocess/make_channels.sh demo/small/data/geno/dense demo/small/output/inputs/dense_channels --local
```

The first command checks the covariate table and writes it without its header line, which is the form the solver
needs; it prints `C = 12`, the number of covariate columns.

The second writes the dense panel in genotype-class coding: three columns per variant, one indicator each for two,
one and zero copies of the first allele. Stage 2 fits on these columns, so an effect that is not additive in the
allele count (a recessive one, say) can be picked up by a linear model. `--local` runs the program in this shell;
without it, on a cluster, the script submits it as a job, which is the way for a large panel
(`preprocess/README.md`).

`demo/small/paths.env` tells the pipeline where these files and the ones of step 1 are. It is the demo's version of
`config/paths.env`.

## 3. gVAMP

```bash
bash run.sh demo/small/config.sh --stages gvamp --local
```

`run.sh` is the entry point for every run, on the demo data and on real data. For the gVAMP stage it calls
`pipeline/wrapper.sh`, the script that ran the analysis of the manuscript on a SLURM cluster; the wrapper submits
every step as a job. `--local` puts stand-ins for `sbatch` and `srun` on the path, which run each job at once on
this machine (`tools/local_slurm/README.md`): one line is printed when a job starts and one when it ends, and the
command returns when all 20 jobs are done. Without `--local`, on a cluster, the jobs are submitted to SLURM
(step 9).

`demo/small/config.sh` holds the settings. It has the layout of `pipeline/config.sh`, the settings of the
manuscript runs, and a comment on every line where the two differ: fewer people in the validation and test sets,
one budget of 10% instead of budgets of 0.1% and 0.01%, a Stage 1 prior for 972 instead of 887,060 variants, and
one process instead of 20 to 40.

All output is below `demo/small/output/storage/`. The run is called `demo_small_seed1_bs-27_kl-1`, abbreviated
`<run>` below.

**Step 0, split.** 300 people are drawn at random for testing and 300 for validation; 1,000 remain for training.
The reduced panel, the phenotypes and the covariates are split accordingly, all in the same order of people.

```
global_data/1/reduced/reduced_{train,val,test}.{bed,bim,fam}
global_data/1/reduced/seed1_{train,val,test}.ids
runs/<run>_data/phen/<trait>_<run>_{train,val,test}.phen
runs/<run>_data/cov/<run>_{train,val,test}.cov
```

**Step 0.6, regions.** Every protein-coding gene of the annotation, widened by 1 kb on both sides, is one region;
every stretch between two genes is cut into further regions. Together they cover the reduced panel: 49 regions
here, listed with their variant counts in `global_data/1/reduced/gene_chunks_delta1kb.tsv`.

**Step 0.7, blocks.** The reduced panel is cut into blocks of 27 consecutive variants and the LD matrix of every
block is decomposed (`block_svd/block_svd_reduced_mb27.bin`). The solver uses these decompositions.

**Step 1, Stage 1.** gVAMP is fitted to all 972 variants of the reduced panel jointly, with the covariates, once
per trait. The log shows the accuracy in the validation and test people after every iteration:

```
runs/<run>_logs/prota/x1_hat_reduced_mb27_gvamp_output.log
...
Best validation R2 = 0.5191461945 at iteration 10 using x1_hat
Corresponding test R2 = 0.5620216026
```

The estimated effects of every iteration are in `runs/<run>_data/prota/init_est/`.

**Step 2, selection.** Every region gets a score: the largest absolute coefficient among its variants. Regions are
taken in the order of their score until they hold the budget's share of the reduced panel. For `prota` these are
4 regions with 123 variants:

```
runs/<run>_data/prota/intermediates/x1_hat_reduced_mb27_bw1_thr0p90_mask.txt.selection.tsv

rank  gene_id         gene_name  chrom  start    end      score         n_snps  n_novel  cumulative
1     DEMOG00003      GENE003    1      1240097  1292374  2.481123e-01  23      23       23
2     intergenic_2_3             2      1410663  1479941  7.293211e-02  33      33       56
3     DEMOG00017      GENE017    2      1986565  2042317  5.843272e-02  36      36       92
4     DEMOG00008      GENE008    1      1889265  1948049  3.418010e-02  31      31       123
```

GENE003 holds the two planted cis variants of `prota`, the second region its variant between genes, and GENE017
and GENE008 its two trans variants. The `.png` file next to the table shows the scores of all regions in
descending order with the cut-off, and the share of the panel taken as regions are added.

**Step 3, mapping to the dense panel.** All dense-panel variants inside the selected regions are extracted, in
genotype-class coding, for the three groups of people. For `prota`: 800 variants, so 2,400 columns.

```
runs/<run>_data/prota/intermediates/x1_hat_reduced_mb27_bw1_thr0p90_mask_mapped_{train,val,test}.{bed,bim,fam}
```

**Step 3.5 and 4, Stage 2.** Blocks are decomposed again for the selected columns, and gVAMP is fitted to them.
The log has the same form as in Stage 1:

```
runs/<run>_logs/prota/x1_hat_x1_hat_reduced_mb27_bw1_thr0p90_mask_mapped_kl1_pr0p99_lmmse0_r0p2_gvamp_output.log
...
Best validation R2 = 0.5123232325 at iteration 25 using x1_hat
Corresponding test R2 = 0.5798007990
```

With several budgets (the `standard` data set has two), steps 2 to 4 are repeated for each; the file names differ
in the threshold (`thr0p95`, `thr0p975`).

To list what all logs of a trait report:

```bash
python tools/parse_logs.py demo/small/output/storage/runs/demo_small_seed1_bs-27_kl-1_logs/prota
```

## 4. XGBoost on the selected variants

```bash
bash run.sh demo/small/config.sh --stages xgboost --local
```

The stage first checks, for every trait, that the selected variants of step 3 are there and complete; a trait
with missing inputs is named and left out. Then one job per trait trains gradient-boosted trees on the columns
Stage 2 was fitted on (the selected dense variants as genotype classes, plus the covariates). The 32 settings of
`downstream/xgboost/xgboost_hyperparameters_7.json` are compared on the validation people and the best one is
refitted on the training and validation people together. This is the grid of the manuscript.

```
demo/small/output/storage/xgboost/<run>/<trait>_thr0p90_xgboost.log            log, ends with the test metrics
demo/small/output/storage/xgboost/<run>/<trait>_thr0p90_test_metrics.csv       RMSE, R2, squared correlation (test)
demo/small/output/storage/xgboost/<run>/<trait>_thr0p90_final_model.json       the fitted model
```

Steps 3 and 4 in one command: `bash run.sh demo/small/config.sh --local` (the default stages are gVAMP and
XGBoost).

## 5. Results

```bash
bash demo/run_demo.sh small --results
```

collects the numbers from the files above into `demo/small/output/results.tsv`, prints them and compares them with
the reference run in `demo/small/expected/results.tsv`:

```
trait      budget  regions  variants selected  planted variants      R2 in the test people
                             reduced    dense      in selection    Stage 1  Stage 2   XGBoost   ceiling
prota         10%        4       123      800            5 of 5     0.5606   0.5784    0.6025    0.6276
protb         10%        4       102      773            3 of 3     0.2314   0.3029    0.4651    0.5226
protc         10%        5       117      819            3 of 3     0.2655   0.2549    0.4361    0.5121
ceiling: R2 of the planted signal itself in the test people, the most any model can reach on them

table: demo/small/output/results.tsv
DEMO CHECK PASSED: every R2 is within 0.05 of the reference run, and all counts are identical
```

`bash run.sh demo/small/config.sh --results` prints the same table without the three demo-only parts (the planted
variants, the ceiling and the comparison); that is the command for your own runs.

The gVAMP columns are a little lower than the "Corresponding test R2" lines of the solver logs above (0.5606 against
0.5620 for `prota` in Stage 1): the solver divides by n times the sample variance, the table by the sum of squares
around the mean, as XGBoost and Kumo do. With n test people the two are related by R2 = 1 - n / (n - 1) x (1 - R2 of
the log); n is 300 here. On data with several budgets a star marks, for Stage 2 and for XGBoost, the budget with the
higher R2 in the validation people.

How to read the table:

- **budget**: share of the reduced panel the selection may take. **variants selected**: what it took, counted on
  the reduced panel and on the dense panel.
- **planted variants in selection**: how many of the variants that were given an effect in the simulation lie in
  the selected regions. Most of them are not on the reduced panel; they are found through a neighbour in LD.
- **Stage 1 / Stage 2 / XGBoost**: R2 between prediction and phenotype in the 300 test people, covariates
  included. With 300 people these numbers have a standard error of roughly 0.03 to 0.04.
- **ceiling**: the same R2 for the planted signal itself, that is, the phenotype without its noise. No model can
  do better than this on these 300 people, except by chance. It differs from the share of variance that was
  planted (`demo/README.md`) because 300 people are a small sample.
- `prota` has additive effects only: the three models are close.
- `protb` has a recessive variant and a variant that acts only in carriers of another one. Stage 1, which is linear
  in the allele counts, misses most of it; Stage 2 with genotype classes recovers the recessive part, and XGBoost
  on the same columns also the conditional one.
- `protc` has additive variants, but its covariates act non-linearly: the effect of age is curved and differs
  between the sexes. Both gVAMP stages treat covariates linearly; XGBoost picks the rest up.

The numbers are specific to this simulated data set. They show that the code runs and what it writes, not how the
method performs on real data.

The check compares every R2 with the reference run. On the same software versions the results are identical; a
different compiler or library version can change the last digits, which is why the check allows a difference.

## 6. Optional: Kumo tabular foundation model

Needs the Kumo environment, installed once with `bash downstream/kumo/setup_env.sh --small` (`README.md`,
"Optional: add Kumo").

```bash
bash run.sh demo/small/config.sh --stages kumo --kumo-config demo/small/kumo_config.sh --local
bash run.sh demo/small/config.sh --results --kumo-config demo/small/kumo_config.sh
```

(`bash demo/run_demo.sh small` includes this step by itself when Kumo is installed.)

`demo/small/kumo_config.sh` is the demo's version of `downstream/kumo/config.sh`. Its first entry names the
pipeline config, from which it takes the locations of the gVAMP output. The stage takes, per trait, the 32
variants with the largest absolute coefficient in the Stage 2 fit and writes them, as allele counts, with the
covariates into one table per group of people (`demo/small/output/kumo/data/<trait>_stage2_top32/`). The
pretrained model gets the training and validation people as labelled examples and predicts the test people;
nothing is trained. A ridge regression on the same columns is fitted for comparison, and both results are written
to `demo/small/output/kumo/results/<trait>_stage2_top32/<run>/`. The second command adds the Kumo results below
the table of step 5.

The demo uses the small model, about half a minute per trait on a CPU:

```
Kumo, R2 in the test people (data set):
  prota       0.5773   (prota_stage2_top32)
  protb       0.5266   (protb_stage2_top32)
  protc       0.4997   (protc_stage2_top32)
```

Kumo sees 32 variants and the 12 covariates, far fewer columns than XGBoost, and all planted variants of `protb`
and `protc` are among them: it reaches the ceiling on these two traits and equals gVAMP on the linear one. (The
large model, the one of the manuscript, gave 0.5816, 0.5278 and 0.5032 on a GPU.)

On a cluster with GPUs, leave `--local` out: the stage then submits a launcher job, which builds the data sets and
submits one GPU job per trait. The name of the GPU partition is read from `config/kumo_site.env`. The launcher's
progress is in the file that the command names (`downstream/kumo/logs/run_all_run_<time>/status.txt`); it ends
with `DONE`.

## 7. Optional: marginal baseline

Variant lists from a marginal association scan on the training people, for comparison with the joint selection:

```bash
export BED=demo/small/data/geno/dense COV=demo/small/data/cov/covariates.cov \
       PHEN='demo/small/data/phen/{protein}.phen' \
       TRAIN_IDS=demo/small/output/storage/global_data/1/reduced/seed1_train.ids \
       PROTEINS="prota protb protc" OUT=demo/small/output/marginal \
       N_TOP=32 PFILTER=0.5 CLUMP_R2=0.2 CLUMP_KB=250
bash baselines/marginal/marginal_plink.sh prep
for chr in 1 2; do bash baselines/marginal/marginal_plink.sh glm $chr; done
for i in 0 1 2; do bash baselines/marginal/marginal_plink.sh select $i; done
```

This writes, per trait, the 32 variants with the smallest p-value
(`demo/small/output/marginal/seed1/<trait>_marginal.tsv`) and the 32 strongest lead variants after LD clumping
(`<trait>_clumped.tsv`). `baselines/marginal/README.md` has the settings of the manuscript.

## 8. Checking a run and repeating a part of it

```bash
bash run.sh demo/small/config.sh --check
```

lists, per stage, what is there and what is missing, and starts nothing. After the steps above it reports the
gVAMP stage as complete and 3 of 3 XGBoost results. "Complete" is checked on the files, not on file names alone: a
set of selected variants counts when its `.bed` file has the size its `.bim` and `.fam` files imply, and a fit when
its log holds the final result line, so the output of a job that was stopped half-way is not mistaken for a
finished one.

Every stage skips what is finished, so a command can be repeated safely. To see it, remove one result and run the
stage again:

```bash
rm demo/small/output/storage/xgboost/demo_small_seed1_bs-27_kl-1/protc_thr0p90_test_metrics.csv
bash run.sh demo/small/config.sh --stages xgboost --local       # fits protc only
```

`--force` runs a stage for all traits again. The gVAMP stage works the same way per trait: a trait whose Stage 2
fits are all finished is left out.

## 9. The same jobs through SLURM

On a cluster, in a shell where the tools are loaded:

```bash
bash demo/run_demo.sh small --clean --slurm  # steps 1 and 2, then the jobs of steps 3 and 4 are submitted
squeue -u $USER                              # the jobs: 20 for gVAMP, 3 for XGBoost, which wait for gVAMP
bash demo/run_demo.sh small --results        # when the queue is empty: step 5
```

- `--clean` starts from scratch. Without it, a run that is finished (for example by steps 3 and 4 above) is not
  submitted again, and the command says so.
- If the compute nodes are of another kind than the machine the programs were built on, rebuild for them first
  (`README.md`, "Starting over").
- Kumo is submitted too if it is installed and `config/kumo_site.env` names the partition with GPUs.
- The genotype-class coding of step 2 is submitted as a job too, and the command waits for it, so nothing but
  Python runs on the node you type on.
- The jobs start with an empty environment and are given the tools of the shell you submit from (its search paths
  and its active conda or virtual environment). `config/site_env.sh` is the alternative: commands written there
  are run by every job (`config/README.md`).
- If your cluster needs a partition, an account or a node type, set `SBATCH_PARTITION`, `SBATCH_ACCOUNT` or
  `SBATCH_CONSTRAINT` in the shell before the first command.
- If a job fails, the jobs that wait for it stay in the queue. `bash run.sh demo/small/config.sh --check` names
  them and prints the `scancel` command.

This is the way your own runs go: `bash run.sh <config.sh>` submits, `--check` and `--results` look at what came
out.

## From the demo to your own data

1. Bring your files into the formats of `docs/inputs.md` and write their locations into `config/paths.env`.
2. Do step 2 above for your covariate table and your dense panel (without `--local` on a cluster).
3. Copy `pipeline/config.sh`, set the traits, the split, the budgets and the number of covariates `C`, and adapt the
   job resources.
4. On a SLURM cluster, load the tools in the shell you submit from.
5. `bash run.sh <your config.sh>` runs gVAMP and XGBoost; `--stages` picks single stages, as in steps 3, 4 and 6.
   `bash run.sh <your config.sh> --check` and `--results` show where the run stands.
