# Sparse variable selection with gVAMP

Code for the manuscript *"Sparse variable selection unlocks machine learning for high-dimensional genomic
data"*.

This code predicts a quantitative trait from genome-wide genotypes. In the manuscript, the trait is the level of
a protein in blood plasma.

gVAMP, a Bayesian linear regression fitted to all variants at once, selects variants in two stages. XGBoost and
the Kumo tabular foundation model are then trained on the selected variants.

```
reduced panel (LD-pruned) ──► Stage 1  gVAMP fit on all variants jointly
gene annotation           ──►          score each gene window and each stretch between genes by its largest
                                       absolute coefficient; take regions in score order up to a budget
dense panel               ──► Stage 2  all dense-panel variants of the selected regions, coded as genotype
                                       classes; second gVAMP fit
                                         ├─► linear predictor (gVAMP)
                                         ├─► XGBoost on the selected variants
                                         └─► Kumo tabular foundation model on the highest-ranked variants
```

The repository includes a demo on simulated data. It runs in a few minutes and needs no real data.

--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------

## Contents

| To do this | Go to |
|---|---|
| See what you need | [System requirements](#system-requirements) |
| Install and run the demo on a workstation or laptop | [Install and run the demo on one machine](#install-and-run-the-demo-on-one-machine) |
| Install and run the demo on a cluster | [Install and run the demo on a cluster with SLURM](#install-and-run-the-demo-on-a-cluster-with-slurm) |
| Run something again, rebuild, or reset | [Starting over](#starting-over) |
| Understand the commands | [What the commands do](#what-the-commands-do) |
| Run your own data | [Instructions for use: your own data](#instructions-for-use-your-own-data) |
| Look up settings, run times, tested versions | [Reference](#reference) |
| Fix an error | [`docs/troubleshooting.md`](docs/troubleshooting.md) |

--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------

## System requirements

- **Linux, x86-64.** macOS and Windows are not supported.
- **One of these:**
  - a workstation or laptop with conda 23.10 or newer (or `mamba`). Conda installs everything else.
  - a cluster with SLURM and environment modules for a C++ compiler, Open MPI 4.1, Boost, Eigen, Python 3.10 or
    newer, PLINK 1.9 and PLINK 2.
- **For the demo:** two cores, 2 GB of free memory, 2.5 GB of disk (mostly the conda environment), and internet
  access during installation.
- **For data of the size in the manuscript** (39,125 people, 887,060 and 8,430,446 variants, 2,923 traits): a
  cluster. See [Run times and resources](#run-times-and-resources).
- **Kumo is optional.** The demo can run it on a CPU. Real data need a GPU.

Tested versions are listed under [Tested versions](#tested-versions).

--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------

## Install and run the demo on one machine

For a Linux workstation or laptop with conda. Takes about ten minutes, mostly downloads.

Run the commands in order. Each block is one command.

On a cluster login node without conda? Use steps 2 and 3 of
[the cluster recipe](#install-and-run-the-demo-on-a-cluster-with-slurm) in place of step 2 below.

--------------------------------------------------------------------------------------------------------------

### Step 1: Get the code

```bash
# download the repository
git clone https://github.com/tratormo/gVAMP-selection-protein.git
```

```bash
# go into its top folder, all later commands are run from here
cd gVAMP-selection-protein
```

--------------------------------------------------------------------------------------------------------------

### Step 2: Install the tools

About 2 GB. Takes a few minutes.

```bash
# check the conda version: it must be 23.10 or newer (older versions can take hours in the worst case on the next command)
conda --version
```

```bash
# create a conda environment named gvamp-selection with the compiler, MPI, PLINK and the Python packages
conda env create -f environment.yml
```

```bash
# switch to that environment
conda activate gvamp-selection
```

--------------------------------------------------------------------------------------------------------------

### Step 3: Build the programs

Takes about one minute.

```bash
# remove programs left from an earlier build, if there are any
make clean
```

```bash
# compile the three programs into bin/ (solver, block decomposition, genotype coding)
make -j3
```

`bin/` now contains three programs: `gvamp.exe`, `compute_block_svd.exe` and `bed_to_channels_streaming.exe`.

--------------------------------------------------------------------------------------------------------------

### Step 4: Run the demo

Should take two to four minutes.

```bash
# generate the simulated data, run gVAMP and XGBoost on it, and compare the results with a reference run
bash demo/run_demo.sh small --clean
```

The output ends like this:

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

`DEMO CHECK PASSED` means everything is installed correctly. If something failed, see
[`docs/troubleshooting.md`](docs/troubleshooting.md).

--------------------------------------------------------------------------------------------------------------

### Optional: add Kumo

Downloads up to a few GB. Needs Python 3.11 or newer, which the conda environment provides.

```bash
# install PyTorch (CPU build) and NVIDIA's Kumo library into downstream/kumo/venv, and download the small model
bash downstream/kumo/setup_env.sh --small --cpu
```

```bash
# run only Kumo, on the variants that the demo run of step 4 selected (about 30 seconds per trait)
bash demo/run_demo.sh small --stages kumo
```

The results table is printed again, with one extra line per trait for Kumo.

--------------------------------------------------------------------------------------------------------------

### Optional: the larger data set

Takes about seven minutes.

```bash
# the same demo on the standard data set: more people and variants, two budgets
bash demo/run_demo.sh standard --clean
```

**In a new shell**, run `cd gVAMP-selection-protein` and `conda activate gvamp-selection` first.

For your own data, see [Instructions for use: your own data](#instructions-for-use-your-own-data).

--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------

## Install and run the demo on a cluster with SLURM

For a cluster with environment modules and SLURM. Takes about fifteen minutes. Each step of the pipeline runs as
a SLURM job.

Run the commands on the login node, in order. Each block is one command unless noted.

--------------------------------------------------------------------------------------------------------------

### Step 1: Get the code

Use a file system that the compute nodes can also see.

```bash
# download the repository
git clone https://github.com/tratormo/gVAMP-selection-protein.git
```

```bash
# go into its top folder, all later commands are run from here
cd gVAMP-selection-protein
```

--------------------------------------------------------------------------------------------------------------

### Step 2: Load the tools

Module names differ between clusters. `module avail` shows yours.

```bash
# load a C++ compiler, Open MPI 4.1, the Boost and Eigen headers, and Python 3.10 or newer
module load gcc openmpi/4.1.6 boost eigen python
```

```bash
# load PLINK 1.9 (the command "plink")
module load plink
```

```bash
# load PLINK 2 (the command "plink2")
module load plink2
```

```bash
# check that both are found: this must print two paths
command -v plink plink2
```

Only one path? Then PLINK 1.9 and PLINK 2 are two versions of the same module on your cluster, and loading one
unloaded the other. Replace the two `module load plink...` commands with these four lines, then run the check
again:

```bash
# load PLINK 2, remember where it is, load PLINK 1.9, and put PLINK 2 back on the search path
module load plink/<version of PLINK 2>
plink2_dir="$(dirname "$(command -v plink2)")"
module load plink/<version of PLINK 1.9>
export PATH="$PATH:$plink2_dir"
```

--------------------------------------------------------------------------------------------------------------

### Step 3: Install the Python packages

Takes a minute or two.

```bash
# create a virtual environment in the folder venv/ that also sees the Python packages of the cluster
python -m venv --system-site-packages venv
```

```bash
# switch to it
source venv/bin/activate
```

```bash
# install numpy, pandas, matplotlib, scikit-learn, xgboost and bed-reader into it
pip install -r requirements.txt
```

--------------------------------------------------------------------------------------------------------------

### Step 4: Tell SLURM where the jobs should run

Skip this step unless your cluster requires it. Use only the lines you need.

```bash
export SBATCH_PARTITION=<partition>       # the queue the jobs go to, if not the cluster's default one ("sinfo" lists them)
export SBATCH_ACCOUNT=<account>           # the project the computing time is charged to, if your cluster requires one
export SBATCH_CONSTRAINT=<node type>      # run only on nodes of this type, if your cluster has several kinds of compute nodes
```

--------------------------------------------------------------------------------------------------------------

### Step 5: Build the programs on a compute node

Takes about one minute, plus the wait for a node.

```bash
# remove programs left from an earlier build, if there are any
make clean
```

```bash
# compile the three programs into bin/ on a compute node
# (add the --partition=... or --constraint=... of step 4 here if you set one)
srun --ntasks=1 --cpus-per-task=3 --mem=8G --time=00:30:00 make -j3
```

`bin/` now contains three programs: `gvamp.exe`, `compute_block_svd.exe` and `bed_to_channels_streaming.exe`.

--------------------------------------------------------------------------------------------------------------

### Step 6: Submit the demo

The command returns after about a minute.

```bash
# generate the simulated data and submit the jobs: one for the genotype coding, 20 for gVAMP, 3 for XGBoost
bash demo/run_demo.sh small --clean --slurm
```

--------------------------------------------------------------------------------------------------------------

### Step 7: Wait for the jobs

Takes a few minutes, depending on the queue.

```bash
# list your jobs; go on when none of the demo's jobs is left
squeue -u $USER
```

--------------------------------------------------------------------------------------------------------------

### Step 8: Look at the results

```bash
# print the results table and compare it with the reference run
bash demo/run_demo.sh small --results
```

This prints the same table as in [the one-machine recipe](#install-and-run-the-demo-on-one-machine) and ends with
`DEMO CHECK PASSED`: everything is installed correctly. If something failed, see
[`docs/troubleshooting.md`](docs/troubleshooting.md).

--------------------------------------------------------------------------------------------------------------

### Optional: add Kumo

Downloads several GB. Needs Python 3.11 or newer.

Kumo runs on a GPU if your cluster has one you can use. If not, it can run on the CPUs of a compute node.

```
install Kumo (below) ──► is there a partition with GPUs you can use?
                           ├─ yes ──► variant A: on a GPU
                           └─ no  ──► variant B: on the CPUs of a compute node
```

Install it first, in either case:

```bash
# install PyTorch and NVIDIA's Kumo library into downstream/kumo/venv, and download the small model
bash downstream/kumo/setup_env.sh --small
```

Then follow variant A or variant B, not both.

**Variant A: on a GPU.**

```bash
# enter the name of your cluster's partition with GPUs (sinfo lists the partitions)
sed -i 's/^KUMO_SLURM_PARTITION=.*/KUMO_SLURM_PARTITION="<partition with GPUs>"/' config/kumo_site.env
```

```bash
# submit only Kumo, on the variants that the demo run of step 6 selected
bash demo/run_demo.sh small --stages kumo --slurm
```

```bash
# list your jobs; go on when none of the Kumo jobs is left (a few minutes)
squeue -u $USER
```

```bash
# print the results table again, now with one Kumo R2 per trait
bash demo/run_demo.sh small --results
```

If GPUs must be requested by type on your cluster, also set `KUMO_SLURM_GRES` in `config/kumo_site.env`, for
example `gpu:H100:1`. The default is `gpu:1`.

**Variant B: on the CPUs of a compute node.** The first command waits for a compute node, runs Kumo there, and
prints the results table.

```bash
# run only Kumo on a compute node without a GPU (about 30 seconds per trait once it has started)
# (add the --partition=... or --constraint=... of step 4 here if you set one)
srun --ntasks=1 --cpus-per-task=4 --mem=16G --time=01:00:00 bash demo/run_demo.sh small --stages kumo
```

```bash
# print the results table again at any time, now with one Kumo R2 per trait
bash demo/run_demo.sh small --results
```

Variant B is for the demo only. The manuscript uses the large model, which needs a GPU.

**In a new shell**, repeat these before anything else: `cd gVAMP-selection-protein`, step 2, `source venv/bin/activate`,
and step 4.

For your own data, see [Instructions for use: your own data](#instructions-for-use-your-own-data).

--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------

## Starting over

Only two things persist between commands: the compiled programs in `bin/`, and the data and output of each demo
data set. Here is how to reset each.

| To do this | Run | Removes | Keeps |
|---|---|---|---|
| Run the demo again from scratch | `bash demo/run_demo.sh small --clean` (add `--slurm` on a cluster) | `demo/small/data/` and `demo/small/output/` | programs, tools, Kumo |
| Rebuild the programs | `make clean`, then the build command of your recipe (step 3 or step 5) | the three programs in `bin/` | everything else |
| Reinstall Kumo | `rm -r downstream/kumo/venv`, then `setup_env.sh` as in your recipe | the Kumo environment | the downloaded model |
| Start from nothing | delete the `gVAMP-selection-protein` folder and start the recipe again | everything in the folder | the conda environment (remove it with `conda env remove -n gvamp-selection`) |

When you need them:

- **`--clean`.** The demo does not repeat a finished run. Without `--clean`, it finds the old results and just
  prints them. The instructions so far use `--clean`, so they always run everything.
- **`make clean` and a rebuild.** The programs only run on the kind of CPU they were compiled on.
  `Illegal instruction` means they were built on one type of machine and run on another, for example built on the
  login node and run on a compute node. Run `make clean`, then build again on the machine that will run the code.
- **Switching between the two recipes.** Redo the build step of the recipe you are switching to, then its demo
  step. Nothing else needs to be undone.

--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------

## What the commands do

**`make -j3`** compiles three C++ programs into `bin/`:

- `gvamp.exe`, the solver
- `compute_block_svd.exe`, which computes eigendecompositions of blocks of variants
- `bed_to_channels_streaming.exe`, which converts genotypes to genotype-class coding

`-j3` builds the three in parallel. `make clean` deletes these three files and nothing else.

**`bash demo/run_demo.sh <small|standard>`** runs the whole demo:

1. Generates the simulated data in `demo/<name>/data/` and checks them.
2. Prepares the covariate file and the genotype-class coding of the dense panel.
3. Calls `run.sh`, which runs the two-stage pipeline, then XGBoost, then Kumo if it is installed. These are the
   same job scripts as for real data.
4. Prints the results table and compares it with the reference run in `demo/<name>/expected/`.

| Option | Effect |
|---|---|
| `--clean` | Remove the data and output of this data set first, so everything runs again |
| `--slurm` | Submit the jobs with `sbatch` instead of running them in this shell |
| `--results` | Only print the results table and compare it with the reference |
| `--stages gvamp,xgboost` | Choose which stages to run (`gvamp`, `xgboost`, `kumo`) |

Without `--slurm`, all jobs run in your shell, one after the other. Use an idle machine: the solver gets much
slower when it shares its cores.

[`demo/WALKTHROUGH.md`](demo/WALKTHROUGH.md) explains every step of the demo: the command behind it and the files
it reads and writes.

**`bash run.sh <config>`** is the entry point for real data. The demo calls it with `demo/<name>/config.sh`. See
[Instructions for use](#instructions-for-use-your-own-data).

### The demo data

The repository has two simulated data sets. No real data are involved.

| | `small` | `standard` |
|---|---|---|
| purpose | quick test of the installation | two budgets, larger samples |
| people (training / validation / test) | 1,600 (1,000 / 300 / 300) | 4,000 (3,000 / 500 / 500) |
| dense panel, reduced panel | 6,000 and 972 variants | 16,000 and 2,793 variants |
| genes in the annotation | 17 | 44 |
| budgets (share of the reduced panel) | 10% | 5% and 2.5% |
| run time on two cores | 1.5 to 4 minutes | about 7 minutes |
| added by Kumo (small model on the CPU) | about 30 seconds per trait | about 45 seconds per trait |
| size on disk (data and output) | 30 MB | 125 MB |

Both have 12 covariates and the same three traits. Each trait has a few planted effects:

| Trait | Planted signal | What to expect |
|---|---|---|
| `prota` | linear: five additive variants, linear covariate effects | all models are close |
| `protb` | non-additive genetics: a recessive variant, and a variant that acts only in carriers of a second one | XGBoost and Kumo clearly ahead of the linear fits |
| `protc` | non-linear covariates: three additive variants, a curved effect of age and an age effect that differs between the sexes | XGBoost and Kumo clearly ahead of the linear fits |

### Reading the results table

The table for the small data set is shown in the recipe above. With Kumo installed, three more lines follow it:

```
Kumo, R2 in the test people (data set):
  prota       0.5773   (prota_stage2_top32)
  protb       0.5266   (protb_stage2_top32)
  protc       0.4997   (protc_stage2_top32)
```

The standard data set has two budgets, so there are two rows per trait:

```
trait      budget  regions  variants selected  planted variants      R2 in the test people
                             reduced    dense      in selection    Stage 1  Stage 2   XGBoost   ceiling
prota        2.5%        4        97      608            5 of 5     0.5613   0.5821    0.5772*   0.6011
prota          5%        8       164      996            5 of 5     0.5613   0.5791*   0.5773    0.6011
protb        2.5%        3        72      477            3 of 3     0.3314   0.3892*   0.4687    0.4890
protb          5%        6       157     1058            3 of 3     0.3314   0.3807    0.4598*   0.4890
protc        2.5%        4        70      632            3 of 3     0.2296   0.2373*   0.3603*   0.3870
protc          5%        9       161     1427            3 of 3     0.2296   0.2161    0.3485    0.3870
*: the budget with the higher R2 in the validation people, chosen for each method separately
ceiling: R2 of the planted signal itself in the test people, the most any model can reach on them

table: demo/standard/output/results.tsv
DEMO CHECK PASSED: every R2 is within 0.05 of the reference run, and all counts are identical
```

- All R2 values are measured in the test people, as 1 - SSE / SST.
- With two budgets, the star marks the budget with the higher R2 in the validation people. It is chosen
  separately for each method, and the starred row is that method's result.
- `ceiling` is the R2 of the planted signal itself. No model can exceed it except by chance.
- Every planted variant lies in a selected region.
- On the linear trait, the models agree within the sampling error of a few hundred test people. On the two
  non-linear traits, XGBoost is well ahead of the linear fits. Kumo, which is given the 32 highest-ranked
  variants, reaches the ceiling.
- The final check compares gVAMP and XGBoost with the reference run. Other compiler or library versions can
  change the last digits due to floating point arithmetic, so the check allows a difference of 0.05. Kumo is not checked, because its values
  depend on the model version.


--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------

## Instructions for use: your own data

These are the steps the demo runs, with your files in place of the simulated ones. Load the tools and build the
programs first, as in the recipe for your machine.


**1. Inputs.** You need:

- two PLINK 1 binary genotype sets of the same people: a reduced panel for Stage 1 and a dense panel for Stage 2
- one phenotype file per trait
- one covariate table
- a list of trait names
- a gene annotation in GTF format

[`docs/inputs.md`](docs/inputs.md) describes the formats. After the demo has run, `demo/small/data/` holds a small
example of each. Write the locations of your files, and a working folder for the output, into `config/paths.env`.

**2. Prepare** the two derived inputs:

```bash
python preprocess/prepare_covariates.py --cov <covariate table> --fam <reduced panel>.fam --out <COV_BASE_RAW_FILE>
bash preprocess/make_channels.sh <dense panel prefix> <BED_DENSE_CHANNELED> --ntasks 8
```

The first command writes the covariate table without its header line, which is the form the solver reads. It
also prints the number of covariate columns, `C`. The second writes the dense panel in genotype-class coding. On
a cluster it submits a job and prints the job number; `--local` runs it in the shell instead.

**3. Settings.**

```bash
cp pipeline/config.sh my_config.sh
```

Then set these in `my_config.sh`: the traits (see below), the split (`seed`, `n_test`, `n_val`), the budgets
(`thresholds`), the number of covariates `C`, and the resources of the jobs. `pipeline/README.md` lists all
settings.

To choose the traits: `PROTEINS_FILE` in `config/paths.env` lists all trait names, and `proteins` in the config
picks the ones for this run. For a short list, write `proteins=(trait1 trait2)`. For all of them, write
`proteins=( "${all_proteins[@]}" )`. The manuscript ran its 2,923 traits in 37 groups of 79, chosen by
`group_id`.

**4. Run** gVAMP and XGBoost, and look at the outcome:

```bash
bash run.sh my_config.sh                     # submits the jobs (on a machine without SLURM: runs them)
squeue -u $USER                              # the jobs
bash run.sh my_config.sh --check             # afterwards: is everything there?
bash run.sh my_config.sh --results           # table: selection sizes, R2 of Stage 1, Stage 2 and XGBoost
```

The table gives R2 in the test people, 1 - SSE / SST, for every trait and budget. The solver's log uses a slightly
different denominator, and the table converts its values as the manuscript does. The formula is shown by
`python tools/results_table.py --help`.

With several budgets, a star marks the budget with the higher R2 in the validation people, separately for Stage 2
and for XGBoost. That is the value the manuscript reports for that method.

**5. Kumo.** Install it with the large model: `bash downstream/kumo/setup_env.sh`, without `--small`. Enter the
GPU partition in `config/kumo_site.env`, as in the cluster recipe. Then:

```bash
cp downstream/kumo/config.sh my_kumo_config.sh
```

Set two entries in `my_kumo_config.sh`:

- `GVAMP_CONFIG`: the path of `my_config.sh`. The locations of the gVAMP output, the panels, the phenotypes and
  the covariates are taken from it.
- `KEEP_COVARIATES`: the names of the age and sex columns in your covariate table.

Then:

```bash
bash run.sh my_config.sh --stages kumo --kumo-config my_kumo_config.sh
bash run.sh my_config.sh --results --kumo-config my_kumo_config.sh
```

**Marginal baseline.** For the PLINK 2 association scan, with and without clumping, see
`baselines/marginal/README.md`.

To try the whole procedure before a long run, restrict `proteins` in your config to two or three traits.

### Running the stages one at a time or together

```bash
bash run.sh my_config.sh                           # default: gVAMP, then XGBoost
bash run.sh my_config.sh --stages gvamp            # only gVAMP: Stage 1, selection, Stage 2
bash run.sh my_config.sh --stages xgboost          # only XGBoost, on the output of an earlier gVAMP run
bash run.sh my_config.sh --stages kumo --kumo-config my_kumo_config.sh
bash run.sh my_config.sh --stages gvamp,xgboost,kumo --kumo-config my_kumo_config.sh     # everything in one go
```

- XGBoost and Kumo read the output of gVAMP. Each first checks that its inputs are there and complete, and lists
  anything missing. This happens whether the stage runs alone or together with gVAMP.
- When started together with gVAMP, the later stages are submitted with a dependency on the gVAMP jobs and start
  when those finish. The result is the same as running the stages by hand, one after the other.
- Finished traits are skipped. gVAMP skips a trait once all its Stage 2 fits are finished, and XGBoost skips a
  trait whose results exist. `--force` runs them again.
- `--local` runs the jobs on this machine, one after the other, instead of submitting them.
- The preparation shared by all traits (split genotypes, regions, block decomposition of the reduced panel) is
  kept in the working folder. Later runs with the same seed and panels reuse it.

--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------

## Reference

### Repository contents

| Path | Content |
|---|---|
| `run.sh` | the entry point: runs gVAMP, XGBoost and Kumo, together or one at a time |
| `solver/` | the gVAMP solver (C++, MPI) |
| `pipeline/` | the two-stage pipeline: one wrapper, one config file, one job script per step |
| `preprocess/` | preparation of the inputs: genotype-class coding of a panel, covariate file |
| `downstream/xgboost/` | XGBoost on the selected variants |
| `downstream/kumo/` | Kumo tabular foundation model on the highest-ranked variants |
| `baselines/marginal/` | marginal and clumped variant lists with PLINK 2 |
| `config/` | where your data are (`paths.env`), and what depends on your cluster |
| `tools/` | running without SLURM (`local_slurm/`), checking a run (`check_gvamp.sh`), results table (`results_table.py`) |
| `demo/` | two simulated data sets, the demo run and its step-by-step walkthrough |
| `docs/` | input formats, troubleshooting |

Each folder has its own README.

### Changing the model settings

Every model setting is a line in your copy of `pipeline/config.sh`. No code needs to be changed.

| What | Setting | Manuscript value |
|---|---|---|
| Stage 1 prior: mixture probabilities and variances | `probs_init`, `vars_init` | `0.9999;0.01`, `0;0.00008192` |
| Stage 2 prior | `probs_list`, `vars_large` | a spike and nine slabs |
| Whether the prior variances are learned | `learn_vars_init`, `learn_vars` | 1 |
| Damping | `rho_init`, `rhos` | 0.2 |
| Block decomposition on or off, block size | `use_block_svd`, `block_sizes` | 1; 27 |
| Decomposition recomputed on each trait's selected variants | `online_svd` | 1 |
| Iterations of Stage 1 and Stage 2 | `iterations_init`, `iterations_large` | 10; 30 |
| Gene window in kb, budgets | `bandwidths`, `thresholds` | 1; 0.999 and 0.9999 |
| Split | `seed`, `n_test`, `n_val` | 1; 2,000 and 2,000 |

- **Give a changed setting a new `run_name`.** Outputs are filed under the run name, and finished traits are
  skipped. If you change the Stage 2 prior, for example, and keep the name, the old fits count as done and
  nothing runs. (`--force` runs them again and overwrites the old output.) The seed, the block size and the
  panels are already part of the name. The priors are not.
- `block_sizes`, `bandwidths`, `thresholds`, `probs_list`, `rhos` and `use_lmmse_damps` are lists. With several
  entries, every combination is run.
- The first entry of a prior is the spike at zero. The solver keeps its probability and rescales the others so
  that all sum to one. So `0.9999;0.01` with one slab means spike 0.9999, slab 0.0001.
- `use_lmmse_damp_init` and `use_lmmse_damps` are not read by the solver. They only appear in the output names.
  Leave them at 0.
- This release was tested with the manuscript values.

### What depends on your cluster

- **Tools in the jobs.** A job gets the tools of the shell that calls `run.sh`: its search paths and its active
  conda or virtual environment. So load the tools first, then submit. This assumes the compute nodes see the same
  software folders as the node you submit from. If they do not, write the commands that load the tools into
  `config/site_env.sh`. Every job then runs them itself, and the submitting shell no longer matters
  (`config/README.md`).
- **Partition, account, node type.** Set `SBATCH_PARTITION`, `SBATCH_ACCOUNT` or `SBATCH_CONSTRAINT` in the shell
  that calls `run.sh`. The jobs inherit them.
- **GPUs for Kumo.** Set the partition (`KUMO_SLURM_PARTITION`) and the GPU request (`KUMO_SLURM_GRES`) in
  `config/kumo_site.env`. Like the other jobs, the Kumo jobs get the tools of the shell you submit from, so they
  find the Python that installed Kumo. If you start the Kumo scripts by hand (`downstream/kumo/README.md`) and
  Python comes from an environment module, name that module in the same file (`KUMO_PYTHON_MODULE`).
- **Limits.** The time limits in `pipeline/config.sh` are generous: 12 or 24 hours per job. Lower them if your
  partition allows less. The memory and core requests are those of the manuscript runs. The largest are 320 GB
  and 40 cores for the group file of the dense panel (`maf_groups_mem`, `maf_groups_cpus`). Lower them if your
  nodes have less.
- **A failed step.** The jobs waiting for it stay in the queue. `bash run.sh my_config.sh --check` names them and
  prints the `scancel` command. The next `bash run.sh my_config.sh` runs that trait again.

### The Kumo installation, step by step

`downstream/kumo/setup_env.sh` runs the commands below. NVIDIA's library is installed unchanged, at the commit
used for the manuscript. The weights are downloaded from NVIDIA's Hugging Face page.

- Without `--small`, the script also downloads the large model, which is the one used in the manuscript.
- `--cpu` installs the CPU-only build of PyTorch. It is much smaller and enough for the demo.
- To change the build later, remove `downstream/kumo/venv` and run the script again.

```bash
python3 -m venv downstream/kumo/venv
source downstream/kumo/venv/bin/activate
pip install torch numpy matplotlib
pip install "structured-data-models @ git+https://github.com/NVIDIA/structured-data-models.git@6bc86cf660fdc2e94f2ebadf4a2feecbb6e237aa"
export HF_HOME="$PWD/downstream/kumo/hf_cache"                           # weights of https://huggingface.co/nvidia/Kumo-Tabular
python downstream/kumo/run_kumo.py --prefetch-only --size small          # the model of the demo
python downstream/kumo/run_kumo.py --prefetch-only --size large          # the model of the manuscript (not with --small)
```

### Run times and resources

Measured on the cluster of the manuscript runs, with three traits, 35,125 training people, 887,060 variants in
Stage 1, and everything computed from scratch. For the demo's run times, see [The demo data](#the-demo-data).

| Step | Resources set in `pipeline/config.sh` | Measured |
|---|---|---|
| Split of the reduced panel, phenotypes and covariates (once) | one process, 32 GB | 1 minute |
| Regions and group files (once) | one process, 32 GB and 320 GB | under 1 minute; 7 minutes for the dense panel |
| Block decomposition of the reduced panel (once) | 40 MPI processes with 16 GB each | 1 to 3 minutes |
| Stage 1, per trait | 20 MPI processes with 8 GB each | 34 to 38 minutes |
| Selection, extraction, block decomposition of the selection, per trait and budget | one process, up to 64 GB; 40 processes | 3 minutes |
| Stage 2, per trait and budget | one process with 8 GB | 12 to 28 minutes at the 0.01% budget; 50 minutes to 2.5 hours at 0.1% |
| XGBoost, per trait, both budgets | 8 cores, 64 GB | 39 to 69 minutes |
| Kumo, per trait | one GPU, 4 cores, 32 GB | 49 seconds on the small demo (H100) |

- XGBoost takes longer with more selected columns (a larger budget) and with more people. Its job uses all the
  cores it is given (`xgb_cpus` in the config). The results do not depend on the number of cores.
- `ntasks_init` and `ntasks_large` set the number of MPI processes of a Stage 1 and a Stage 2 fit. The manuscript
  config gives Stage 2 one process, because thousands of traits ran side by side. More processes can shorten a
  fit, but the estimates then differ slightly from those of a one-process fit.
- A job that reaches its time limit leaves its step unfinished. `--check` reports it, and the next
  `bash run.sh my_config.sh` runs that trait again.

### Settings of the manuscript

`pipeline/config.sh` holds the settings of the proteome-wide runs:

- 2,000 validation and 2,000 test people (seed 1)
- budgets of 0.1% and 0.01% of the reduced panel
- gene windows of ±1 kb around the protein-coding genes of GENCODE release 48, lifted to GRCh37
- blocks of 27 columns: 27 variants in Stage 1, and 9 variants with their three genotype-class columns in Stage 2
- 10 iterations in Stage 1 and 30 in Stage 2
- 151 covariates
- the priors of both stages

XGBoost used the grid in `downstream/xgboost/xgboost_hyperparameters_7.json` with the same covariates.

The Kumo model (`downstream/kumo/config.sh`) was given the 1,024 variants with the largest coefficients in the
Stage 2 fit of the 0.1% budget, with 20 ensemble members. Every member received the 128 highest-ranked variants,
age, sex and the two categorical covariates (assessment centre and genotyping batch). The remaining variants were
shared out over the members.

The manuscript also compares, for 34 proteins, Stage 2 on the reduced panel and with additive coding. Those
settings are not part of this release. It covers the proteome-wide setting: the dense panel in genotype-class
coding at both budgets.

The UK Biobank data of the manuscript cannot be distributed with this repository. Two sets of scripts are also
not part of this release: the ones that extract the phenotypes and covariates from the UK Biobank files, and the
ones that produce the tables and figures of the manuscript from the run outputs.

### Tested versions

Tested on Ubuntu 24.04 (conda environment) and on a cluster with environment modules and SLURM (Debian 12), where
the runs of the manuscript were made.

Jobs can run in two ways: through SLURM, or on a single Linux machine without a scheduler, where the same job
scripts run one after the other. Other schedulers are not supported.

| Dependency | Used for | Tested with (conda) | Tested with (modules) |
|---|---|---|---|
| C++ compiler | the three C++ programs | GCC 15.3 | GCC 10.5, GCC 16.1 |
| Open MPI | solver, block decomposition, genotype-class coding | 4.1.6 | 4.1.6 |
| Boost, Eigen (headers) | solver, block decomposition | 1.85, 5.0.1 | 1.86, 3.4.0 |
| PLINK 1.9 | extracting the selected variants | 1.9.0 | 1.90b6.10 |
| PLINK 2.0 | train/validation/test split, marginal baseline | 2.0.0-b.1.4 | 2.00a6 (26 May 2024) |
| Python | pipeline scripts | 3.12 | 3.11, 3.13 |
| numpy, pandas, matplotlib | pipeline scripts | 2.5.5, 3.1.2, 3.10.9 | |
| scikit-learn, xgboost | XGBoost step | 1.8.0, 3.2.0 | 1.8.0, 3.2.0 |
| bed-reader | XGBoost step | 1.3.0 | |
| PyTorch, NVIDIA structured-data-models | Kumo step (optional, own environment) | 2.16.0, commit `6bc86cf` | |

- Open MPI must be of the 4.1 series, because the job scripts select its `romio321` MPI-IO component.
- `xgboost` and `scikit-learn` are pinned to the versions of the manuscript runs.
- The marginal baseline needs a PLINK 2 that knows `--glm qt-residualize`. Version 2.00a6 of November 2023 does
  not.

--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------

## Licence

MIT, see `LICENSE`.

The solver in `solver/` is based on the gVAMP code at <https://github.com/medical-genomics-group/gVAMP> (MIT
licence). Its copyright notice is kept in `LICENSE`.

NVIDIA's structured-data-models library (Apache 2.0) and the Kumo Tabular weights (OpenMDW 1.1) are not part of
this repository. `downstream/kumo/setup_env.sh` downloads them from NVIDIA. They are used unchanged, through the
library's own interface.

--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------

## Citation

*To be added with the publication.*
