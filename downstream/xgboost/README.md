# XGBoost on the selected variants

```bash
bash run.sh <pipeline config.sh> --stages xgboost
```

submits one job per trait (`xgboost_job.sh`), which runs the model for every threshold of that trait. The stage
reads the output of the gVAMP stage: for each trait it first checks that the selected variants are there and
complete, and names the traits where they are not. Together with the gVAMP stage
(`--stages gvamp,xgboost`, the default of `run.sh`) the jobs wait for the gVAMP jobs of their trait. Traits whose
results exist are left out; `--force` fits them again.

| | |
|---|---|
| Results | `<STORAGE_DIR>/xgboost/<run name>/<trait>_thr<threshold>_test_metrics.csv` (RMSE, R2 and squared correlation in the test people), `..._xgboost.log`, `..._final_model.json` |
| Covariates | the table `COV_TABLE_FILE` of the paths file (header line, first columns `FID IID`): the same covariates as gVAMP |
| Resources | `xgb_cpus` (default 8), `xgb_mem` (64G) and `xgb_time` (24:00:00) in the pipeline config |
| Threads | the grid search uses all cores of the job; the results do not depend on the number of cores |

Run time grows with the number of columns (three per selected variant) and of people. In the manuscript runs
(35,125 training people) a trait took 4 to 12 minutes at the 0.01% budget and 1 to 4 hours on one core at the 0.1%
budget (20,000 to 34,000 columns); with eight cores, a trait that took 1 hour 57 minutes on one core took 38
minutes.

## The parts

`xgboost_job.sh` is the job script. It calls

```bash
bash downstream/xgboost/run_xgboost.sh <pipeline config.sh> <covariate table> <output folder> [trait ...]
```

which can also be used directly, for example in an interactive session. It takes the file names from the pipeline
config, writes the covariates of each group of people in the form the model script reads, and calls
`xgboost_infere.py` for every trait and threshold. The number of threads is the number of cores of the job
(`SLURM_CPUS_PER_TASK`), or `XGB_THREADS` if that is set, or what `OMP_NUM_THREADS` says.

`xgboost_infere.py` is the script of the manuscript runs. It reads three PLINK sets (training, validation, test:
the selected dense variants in genotype-class coding, as written by Step 3 of the pipeline) with the matching
phenotype and covariate files, standardises the columns with the training means and standard deviations, runs a
grid search over `xgboost_hyperparameters_7.json` (32 settings) scored on the validation people, refits the best
setting on training and validation people together and reports the accuracy in the test people.

```bash
python downstream/xgboost/xgboost_infere.py \
    --bed-train <prefix>_train.bed --bed-val <prefix>_val.bed --bed-test <prefix>_test.bed \
    --cov-train cov_train.cov --cov-val cov_val.cov --cov-test cov_test.cov \
    --phen-train <trait>_train.phen --phen-val <trait>_val.phen --phen-test <trait>_test.phen \
    --hyperparams downstream/xgboost/xgboost_hyperparameters_7.json --out <output prefix>
```

The covariate files here are tab-separated with a header and the `FID` and `IID` columns, and their rows are in
the order of the `.fam` files (`preprocess/prepare_covariates.py --header` writes them). Output:
`<output prefix>_test_metrics.csv` and `<output prefix>_final_model.json`; with `--out-pred <prefix>` also the
predictions for the three groups.

`utils.py` in this folder is empty. The model script imports a module of that name and uses nothing from it.

The versions of `xgboost` (3.2.0) and `scikit-learn` (1.8.0) are those of the manuscript runs; other versions of
`xgboost` give slightly different trees.
