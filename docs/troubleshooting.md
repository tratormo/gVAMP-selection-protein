# Troubleshooting

Find the message you see, or the step that failed. Each entry says why it happens and what to do. The recipes are
in the top-level [`README.md`](../README.md).

**Where are the logs?** Every job writes one, and `run.sh` prints the folder:

- `<working folder>/run_logs/<run name>/` for its own jobs
- `<working folder>/runs/<run name>_logs/<trait>/` for the fits

For the demo, the working folder is `demo/<name>/output/storage/`.

**What is finished, what is missing?** Run `bash run.sh <config.sh> --check` at any time.

## Installing the tools

**`conda env create` stays at "Collecting package metadata" or "Solving environment".**
Conda older than 23.10 is very slow on this environment and can take hours. Stop it with Ctrl-C. Then use a newer
conda, or run `mamba env create -f environment.yml`, which reads the same file. On a cluster, a newer conda is
often available as a module (`module avail conda miniforge mamba`). Or follow the cluster recipe, which needs no
conda.

**The demo stops at step 0 with `missing: plink` or `missing: plink2`.**
The tool is not loaded in this shell. On many clusters, PLINK 1.9 and PLINK 2 are two versions of one module, and
loading one unloads the other. The four lines in step 2 of the cluster recipe keep both. The demo prints them
too.

**The demo stops at step 0 with `missing: python module ...`.**
The conda environment or the virtual environment is not active in this shell. Run `conda activate gvamp-selection`
or `source venv/bin/activate`.

## Building the programs

**The demo stops at step 0 with `missing: bin/...`.**
The programs are not built. Run the build step of your recipe.

**A compiler warning says a folder is "not a directory".**
An include path set by an environment module. The build is fine.

**`Illegal instruction`.**
The programs only run on the kind of CPU they were compiled on. Build them again on the machine that runs them: `make clean`, then `make -j3` on this machine, or the `srun ... make -j3` line of the cluster recipe for the compute nodes of a cluster
(README, "Starting over").

## Running the demo

**The demo says "This run was complete already", or `run.sh` says `Nothing to submit`.**
The results already exist, and finished work is not repeated. For the demo, add `--clean`. For your own data, use
`--force`, or a new `run_name` if you changed a setting.

**`DEMO CHECK FAILED`.**
An R2 differs from the reference by more than 0.05, or a step did not run. The lines starting with `DIFFERENT` say
which. A step marked "not run" has a failed job. Its log is named in the output above the table.

**The demo is much slower than the times given.**
The solver gets much slower when it shares its cores with other programs. Use an idle machine. On a cluster, use
an interactive job, for example `srun --ntasks=1 --cpus-per-task=2 --mem=4G --time=01:00:00 --pty bash`.

## Running through SLURM

**`ERROR: the jobs would not find: ...`**
The tools are not loaded in the shell you submit from. Load them (step 2 and 3 of the cluster recipe) and submit
again. Or write the commands that load them into `config/site_env.sh`; every job then runs them itself.

**Jobs fail at once with "command not found" although the check passed.**
The compute nodes cannot see the software folders of the login node. Write the commands that load the tools into
`config/site_env.sh`. See `config/README.md`.

**A fit or the genotype-class coding fails within seconds, and its log shows a message from MPI or SLURM and
nothing from the program.**
`srun` does not know how to start your MPI library. In a shell where MPI works, run `echo $SLURM_MPI_TYPE` and
`srun --mpi=list`. Then write the setting into `config/site_env.sh`, for example `export SLURM_MPI_TYPE=pmi2`. See
`config/README.md`.

**`ERROR: the genotype-class coding job wrote no ...`, although its log ends with exit code 0.**
The node you submit from did not see the new files in time. This can happen on a network file system. The demo
waits up to a minute. Run the same command again without `--clean`, and the run continues from there.

**`sbatch` rejects a job (memory, time limit, partition).**
The config asks for more than your cluster or partition allows. Lower the value named in the message in your
config (`*_mem`, `mem_per_cpu_*`, `*_time`, `time_*`), or set `SBATCH_PARTITION` or `SBATCH_ACCOUNT`.

**Jobs stay in the queue with `DependencyNeverSatisfied`.**
A job they depend on has failed. `bash run.sh <config.sh> --check` names them and prints the `scancel` command.
After cancelling, run the stage again.

**`--check` lists "finished Stage 2 fit" as missing.**
The fit stopped, usually at its time limit. Raise `time_large` in your config and run the stage again. Only that
trait is redone.

## Kumo

**`ERROR: the Kumo environment is not installed`.**
Kumo was asked for without its environment. Run `bash downstream/kumo/setup_env.sh` (with `--small` for the demo).

**`ERROR: no GPU partition is set for the Kumo jobs`.**
SLURM needs to know where the GPUs are. Set `KUMO_SLURM_PARTITION` in `config/kumo_site.env`. Without a GPU, add
`--local` to run on the CPU of this machine. For the demo, see variant B in the Kumo section of the cluster recipe.

**Kumo with `--local` takes very long.**
Only the small model is practical on a CPU. Set `MODEL_SIZE_LOCAL=small` in your Kumo config, or run on a GPU
through SLURM.

**The Kumo chain stops (`status.txt` ends with `STOPPED`).**
The line above it gives the first error of the GPU jobs. Fix that, then run the Kumo stage again.

**Kumo jobs stop at once with a Python error (`python: not found`, `error while loading shared libraries`).**
The jobs cannot find the Python that installed Kumo. Submit from the shell in which you installed it, or name its
module in `config/kumo_site.env` (`KUMO_PYTHON_MODULE`).

## Your own data

**`ERROR: inputs of the gVAMP stage are missing or do not fit the config`.**
A path in `config/paths.env` is wrong, or `C` is not the number of covariate columns. Correct the entry named in
the list below the message.
