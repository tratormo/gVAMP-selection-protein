# The two-stage pipeline

```bash
bash run.sh <config.sh> --stages gvamp          # the usual way; calls the wrapper
bash pipeline/wrapper.sh <config.sh>            # the wrapper itself
```

`wrapper.sh` reads one config file and submits every step as a SLURM job, with the dependencies between them.
`run.sh` adds three things: it leaves out traits that are finished, it hands the job numbers to the stages that
come after (XGBoost, Kumo), and it has `--check` and `--results`.
The preparation shared by all traits (steps 0 to 0.7: split genotypes, group files, regions, blocks of the reduced
panel) is skipped when its files exist, so runs with the same seed and panels share it; steps 1 to 4 are submitted
again by every call of the wrapper. Without SLURM, the same jobs run one after the other (`tools/local_slurm/`).

| Step | Script | What it does | Writes (below `STORAGE_DIR`) |
|---|---|---|---|
| 0 | `split_plink.sh`, `split_plink.py` | draws the test and validation people at random (seed in the config) and splits genotypes, phenotypes and covariates with PLINK 2 | `global_data/<seed>/<panel>/`, `runs/<run>_data/phen/`, `runs/<run>_data/cov/` |
| 0.5 | `maf_groups.sh`, `maf_groups.py` | group file by allele frequency (one group in the manuscript runs). With the block decomposition switched on, as in the manuscript, the solver is given the group file of step 0.7 or 3.5 instead, and step 3 only checks this one against the extracted variants | `global_data/<seed>/<panel>/k<K>/` |
| 0.6 | `build_gene_chunks.sh`, `build_gene_chunks.py` | regions for the selection: every protein-coding gene of the GTF file with a window on both sides, and the stretches between genes | `global_data/<seed>/<panel>/gene_chunks_delta<bw>kb.{pkl,tsv}` |
| 0.7 | `compute_block_svd.sh`, `compute_block_svd.cpp` | eigendecomposition of the LD matrix of every block of consecutive columns (27 per block in the manuscript: 27 variants of the reduced panel; blocks do not cross chromosomes), for the solver | `block_svd/` |
| 1 | `train_test.sh` | **Stage 1:** gVAMP on the reduced panel, all variants jointly | `runs/<run>_data/<trait>/init_est/`, logs in `runs/<run>_logs/<trait>/` |
| 2 | `snp_selection.sh`, `snp_selection_gtf.py` | scores every region by its largest absolute coefficient and takes regions in score order until the budget (1 − threshold, as a fraction of the reduced panel) is reached | `runs/<run>_data/<trait>/intermediates/*_mask.txt`, `*.selection.tsv`, `*.png` |
| 3 | `grp_mapping.sh`, `mapping.py`, `grp_mapping.py` | maps the selected regions to the dense panel and extracts their variants, in genotype-class coding, for the three groups of people (PLINK 1.9) | `runs/<run>_data/<trait>/intermediates/*_mask_mapped_{train,val,test}.{bed,bim,fam}` |
| 3.5 | `compute_block_svd.sh` (or `filter_block_svd.sh`) | block eigendecomposition for the selected variants | `runs/<run>_data/<trait>/intermediates/block_svd_*` |
| 4 | `train_test.sh` | **Stage 2:** gVAMP on the selected dense variants | `runs/<run>_data/<trait>/iterates/`, logs in `runs/<run>_logs/<trait>/` |

Steps 1 to 4 run once per trait; steps 2 to 4 once per threshold (and per bandwidth, block size and prior of the
grids in the config).

## Config file

`pipeline/config.sh` holds the settings of the manuscript runs; `demo/small/config.sh` and
`demo/standard/config.sh` the ones of the demo, with a comment wherever they differ. The settings that matter most
(demo column: the `small` data set):

| Setting | Meaning | Manuscript | Demo |
|---|---|---|---|
| `proteins` | traits of this run (names of the phenotype files) | 79 per run, 37 runs | 3 |
| `seed`, `n_test`, `n_val` | random split | 1; 2,000 and 2,000 | 1; 300 and 300 |
| `thresholds` | budget = 1 − threshold | 0.999, 0.9999 | 0.90 |
| `bandwidths` | window around a gene, kb | 1 | 1 |
| `block_sizes` | columns per block: variants in Stage 1, genotype-class columns (three per variant) in Stage 2 | 27 | 27 |
| `iterations_init`, `iterations_large` | iterations of Stage 1 and Stage 2 | 10, 30 | 10, 30 |
| `probs_init`, `vars_init` | Stage 1 prior (spike; slab) | `0.9999;0.01`, `0;0.00008192` | `0.99;0.01`, `0;0.01` |
| `probs_list`, `vars_large` | Stage 2 prior (spike and nine slabs) | see file | same |
| `channels_per_snp_init`, `channels_per_snp_large` | coding: 1 = allele count, 3 = genotype classes | 1, 3 | 1, 3 |
| `C` | number of covariate columns | 151 | 12 |
| `ntasks_*`, `mem_per_cpu_*`, `time_*` | processes, memory and time limit of the fits and block decompositions | see file; limits of 12 and 24 hours | one process, 2gb, 2 hours |
| `split_*`, `chunks_*`, `maf_groups_*`, `selection_*`, `grpmap_*` (`_mem`, `_time`) | memory and time limit of the jobs that run as one process | 16gb to 320gb, 12 hours | 2gb, 2 hours |
| `maf_groups_cpus` | cores of a group-file job | 40 | 1 |
| `xgb_cpus`, `xgb_mem`, `xgb_time` | resources of an XGBoost job (`run.sh`) | 8, 64G, 24 hours | 2, 4G, 2 hours |

In the manuscript config, "880k" stands for the reduced panel (887,060 variants) and "8mil" for the dense panel
(8,430,446 variants).

Paths are not in the config: it reads them from the paths file (`config/paths.env`, or the file named by
`GVAMP_PATHS`). How the jobs get their tools is described in `config/README.md`.

## Results of a run

```bash
bash run.sh <config.sh> --check        # which traits and thresholds are complete, what is missing
bash run.sh <config.sh> --results      # one row per trait and budget: selection size, R2 of every model
```

For one trait, `runs/<run>_logs/<trait>/` holds the solver logs of Stage 1 (`x1_hat_<panel>_mb<block>_gvamp_output.log`)
and of Stage 2 (`x1_hat_x1_hat_..._gvamp_output.log`). Both end with the accuracy per iteration and the best
iteration by validation R2 (see `solver/README.md`). To list the results of all logs below a folder:

```bash
python tools/parse_logs.py <STORAGE_DIR>/runs/<run>_logs/<trait>
```

The selection of a trait is in `runs/<run>_data/<trait>/intermediates/`: `*.selection.tsv` lists the chosen regions
in score order, and `*_mask_mapped_train.bim` the dense-panel variants passed to Stage 2 (three lines per variant,
one per genotype class: `<variant>_oh0`, `_oh1`, `_oh2`).

If a step of a trait fails on a SLURM cluster, the jobs of that trait that wait for it stay in the queue with the
reason `DependencyNeverSatisfied` (unless the cluster removes such jobs by itself). `bash run.sh <config.sh> --check`
names them, prints the `scancel` command and lists what is missing; the next `bash run.sh <config.sh>` runs that
trait again.

## What the later stages read

| Stage | Reads | Checked by |
|---|---|---|
| XGBoost | the selected dense variants of step 3 for the three groups of people, and the split phenotypes | `bash tools/check_gvamp.sh <config.sh> mapped` |
| Kumo | the same, and a finished Stage 2 fit (its estimates rank the variants) | `bash tools/check_gvamp.sh <config.sh> stage2` |

The check prints one line per trait and threshold that is not complete. A set of selected variants counts when its
`.bed` file has the size its `.bim` and `.fam` files imply, a fit when its log holds the line `Best validation R2`:
files left behind by a job that was stopped do not count. `run.sh` runs these checks before it starts a stage, and
the jobs of the later stages run them again when they start.
