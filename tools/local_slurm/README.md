# Running without SLURM

`pipeline/wrapper.sh` and `run.sh` submit their steps with `sbatch`, and the job scripts start MPI programs with
`srun`. This folder holds stand-ins for the two commands, so that the same scripts run on a workstation:

```bash
bash run.sh <config.sh> --local             # uses the stand-ins for this call
```

`run.sh` also uses them by itself on a machine that has no `sbatch`. To use them with other scripts,
`source tools/local_slurm/activate.sh` puts them first on `PATH` for the current shell.

- `sbatch` runs the job script at once and returns when it has finished. The jobs of a run therefore execute one
  after the other, in the order they are submitted. The job's output goes to the file named by `--output`, as with
  SLURM; start, end and run time of every job are printed to the terminal.
- `srun -n N program` becomes `mpirun -n N program`.
- A job submitted with `--dependency=afterok` is not run if a job it depends on failed, and is reported as
  `NOT RUN`; with `afterany` it runs in any case, as with SLURM.
- `--cpus-per-task` sets `SLURM_CPUS_PER_TASK` for the job. Other resource options (`--mem-per-cpu`, `--time`, ...)
  are ignored, and `#SBATCH` lines in the job scripts are not read.
- Exit codes of the jobs are kept in `$GVAMP_LOCAL_STATE` (set by `run.sh` to a folder below the run's log folder),
  one file per job.

The stand-ins are a few lines of bash written for this repository, not a scheduler. They are meant for the demo
and for small data; for data of the size in the manuscript use a cluster.
