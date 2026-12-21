# Kumo tabular foundation model on the highest-ranked variants

[Kumo Tabular](https://huggingface.co/nvidia/Kumo-Tabular) is NVIDIA's pretrained tabular foundation model. It is
not trained on the data: the training and validation people are given as labelled context rows and the test people
are predicted in one forward pass. It runs through NVIDIA's open-source library
[structured-data-models](https://github.com/NVIDIA/structured-data-models), pinned here to commit `6bc86cf`.

```bash
bash downstream/kumo/setup_env.sh                                           # once: environment and weights
bash run.sh <pipeline config.sh> --stages kumo --kumo-config <kumo config.sh>
```

**Install.** `setup_env.sh` creates a virtual environment in `downstream/kumo/venv`, installs PyTorch and
structured-data-models at the pinned commit into it, and downloads the weights of the small and of the large
model from Hugging Face into `downstream/kumo/hf_cache`. With `--small` it downloads only the small model, which
is what the demo uses; with `--cpu` it installs the CPU-only build of PyTorch. These two folders are the defaults
of every Kumo config, so nothing has to be edited afterwards. Run it where the internet can be reached; the jobs work offline. The
revision of the weights it downloaded is written to `logs/weights_revision.txt`. The top-level `README.md`
("The Kumo installation, step by step") shows the single commands. The library is used as NVIDIA publishes it: `run_kumo.py` imports it and
composes its processing steps through the library's own interface.

**Your cluster.** `config/kumo_site.env` holds what the stage has to know about it: the partition with GPUs, the
GPU request of a job and, if the cluster's `python3` is older than 3.11, the module that provides a newer one.

**The config.** Copy `config.sh` and set its first entry, `GVAMP_CONFIG`, to the pipeline config of your gVAMP
run. The locations of the gVAMP output, the panels, the phenotypes, the covariate table and the split are taken
from there (`tools/gvamp_names.sh`); `THRESHOLD` says which budget's Stage 2 fit ranks the variants. What is left
to set: the names of the age and sex columns in your covariate table (`KEEP_COVARIATES`). The config can be kept
anywhere.

**What the stage does.** It first checks that the Stage 2 fits are finished, then, as jobs on the cluster:

| Step | Script | What it does |
|---|---|---|
| Build data sets | `prepare.sh`, `prepare_data.py` | per trait: the `SELECT_MAX_SNPS` variants with the largest absolute coefficient in the Stage 2 fit, as allele counts from the dense panel, plus the covariates |
| Predict | `submit.sh`, `run_kumo.sbatch`, `run_kumo.py` | one GPU job per trait |
| Collect | `summarize.sh`, `summarize.py` | table of the test R² (`<RESULTS_DIR>/summary_<name>.tsv`) |

`tools/run_all.sh` chains the three (it is what `run.sh` starts); `logs/run_all_<name>/status.txt` shows where the
chain is. Started together with the gVAMP stage (`--stages gvamp,kumo`), the chain waits for the gVAMP jobs. The
scripts can also be called one by one (`KUMO_CONFIG=<kumo config.sh> bash prepare.sh --check` lists the data sets
and what is missing for them); `python run_kumo.py --help` lists the model options.

Results of single traits are in `<RESULTS_DIR>/<trait>_<TAG>/<run>/metrics.json`;
`bash run.sh <pipeline config.sh> --results --kumo-config <kumo config.sh>` adds them to the results table.

**Without SLURM** (`bash run.sh ... --stages kumo --kumo-config ... --local`) the data sets are built and the model
is run on the CPU, one trait after the other (`run_local.sh`). That is meant for the demo
(`demo/WALKTHROUGH.md`, step 6) and for small data. A model other than the small one is slow on a CPU, and the
script says so; `MODEL_SIZE_LOCAL=small` in the config picks the small model for local runs only. The demo
configs use the small model throughout and pass `--device auto` to the GPU jobs (`KUMO_RUN_ARGS`), so that the
demo also runs with a CPU-only install; the template leaves the default, under which a GPU job without a usable
GPU stops.

## Settings of the manuscript

`config.sh` holds them: the 1,024 variants with the largest coefficients in the Stage 2 fit of the 0.1% budget,
ranked by gVAMP's best estimate (`X1_RULE=gvamp-best`); the large model with training and validation people as
context; covariates as model columns. The model takes at most 500 columns per ensemble member, so with more
columns every member gets the 128 highest-ranked variants (`KEEP_TOP_SNPS`), the age and sex covariates
(`KEEP_COVARIATES`) and the categorical covariates (assessment centre and genotyping batch in the manuscript,
each read as one column from its indicator columns; these go to every member in any case). The remaining
variants and covariates are shared out over the members; `NUM_ESTIMATORS=auto` then uses 20 members.

For a Stage 2 fit that reached its time limit, `X1_UNFINISHED=1` ranks the variants by the best iteration the fit
completed; for a trait without a usable fit at one budget, `THRESHOLD` can name the other.

## Tests

`tests/test_pipeline.sh` runs all steps on made-up data with random weights, on a CPU and without a download.

The weights are released by NVIDIA under the OpenMDW 1.1 licence and the library under Apache 2.0; neither is part
of this repository.
