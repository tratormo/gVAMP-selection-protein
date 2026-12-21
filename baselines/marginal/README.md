# Marginal baseline

Variant lists from a marginal association scan, for comparison with the joint selection:

- **marginal**: the `N_TOP` variants with the smallest p-value;
- **clumped**: the `N_TOP` strongest lead variants after LD clumping.

Both come from PLINK 2 (`--glm` with the covariates on the training people, then `--clump`). The lists are written
as score files that the Kumo and XGBoost steps read like a gVAMP estimate.

```bash
export BED=<dense panel prefix> TRAIN_IDS=<FID IID file of the training people> COV=<covariate table> \
       PHEN='<folder>/{protein}.phen' PROTEINS="prota protb" OUT=<output folder>
bash baselines/marginal/marginal_plink.sh prep          # PLINK input files
bash baselines/marginal/marginal_plink.sh glm 1         # association scan, once per chromosome
bash baselines/marginal/marginal_plink.sh select 0      # clumping and the two lists, once per trait (0-based index)
```

Settings (`N_TOP`, `PFILTER`, `CLUMP_R2`, `CLUMP_KB`) are read from the environment; the head of
`marginal_plink.sh` lists them. PLINK 2 must know `--glm qt-residualize` (v2.00a6 of November 2023 does not).

`TRAIN_IDS` is the file the pipeline writes in its split step
(`STORAGE_DIR/global_data/<seed>/<reduced panel name>/seed<seed>_train.ids`), so that the scan uses the same
training people as the joint selection. `COV` is the covariate table with its header line; constant and linearly
dependent columns are left out automatically.

The defaults are the values of the proteome-wide runs: `N_TOP=1024 PFILTER=0.002 CLUMP_R2=0.2 CLUMP_KB=1000`. On
small data fewer than `N_TOP` variants may pass the filter; the script then says so and a larger `PFILTER` is
needed. Step 7 of `demo/WALKTHROUGH.md` runs the baseline on the demo data, with settings for its small genome.
