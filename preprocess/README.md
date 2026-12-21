# Preparing the inputs

Two inputs of the pipeline are derived from your files once, before the first run (`docs/inputs.md`):

| Program | What it writes |
|---|---|
| `prepare_covariates.py` | the covariate table without its header line, restricted to the people of a `.fam` file and in its order (`COV_BASE_RAW_FILE`); with `--header`, the per-group tables the XGBoost script reads |
| `bed_channels/bed_to_channels_streaming.cpp` (built as `bin/bed_to_channels_streaming.exe`) | a PLINK set in genotype-class coding: three columns per variant, one indicator each for two, one and zero copies of the first allele (`BED_DENSE_CHANNELED`) |

```bash
python preprocess/prepare_covariates.py --cov <table> --fam <reduced panel>.fam --out <file>
bash preprocess/make_channels.sh <dense panel prefix> <output prefix> --ntasks 8
```

`make_channels.sh` runs the coding program. On a cluster it submits one job (`bed_channels/channels_job.sh`) and
prints its number; `--wait` makes it return only when the job has ended, `--local` runs the program in the shell
instead, and `--ntasks`, `--mem-per-cpu` and `--time` set the job's resources (`--help` lists the defaults). The
program itself is an MPI program and can also be called directly:
`mpirun -n <processes> bin/bed_to_channels_streaming.exe <dense panel prefix> <output prefix>`.

The coding program reads the panel in pieces, so its memory use does not grow with the number of variants; the
output is three times the size of the input `.bed` file.
