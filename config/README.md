# Configuration

| File | Content | Edit? |
|---|---|---|
| `paths.env` | where your input files are and where the pipeline may write | yes |
| `kumo_site.env` | Kumo stage on a cluster: the partition with GPUs, a Python module if needed | for Kumo through SLURM |
| `site_env.sh` | optional: commands that load the tools inside a job | only if you want jobs to load their tools themselves |
| `job_env.sh` | how the jobs get their tools (functions used by `run.sh`) | no |
| `internal.env` | locations inside this repository (scripts, programs in `bin/`) | no |
| `paths.sh` | reads `paths.env` and `internal.env`; sourced by the pipeline config | no |
| `load_paths.py` | the same for the Python scripts | no |

A pipeline config (`pipeline/config.sh`) starts by sourcing `paths.sh`. To keep several sets of paths, write each
into its own file and name it in the variable `GVAMP_PATHS` before `paths.sh` is sourced; `demo/small/config.sh`
does this with `demo/small/paths.env`.

`python config/load_paths.py` prints all paths as the scripts see them.

## How the jobs get their tools

The pipeline submits its jobs with `--export=NONE`, so a job starts with an empty environment, and every job
script first sources one file. Which file that is, is decided when `run.sh` submits:

1. **Default: the tools of the submitting shell.** If `site_env.sh` holds only comments, `run.sh` writes the
   search paths of the shell it is called from (`PATH`, `LD_LIBRARY_PATH`, the active conda or virtual
   environment) into `<working folder>/run_logs/<run>/job_env.sh`, and the jobs source that. What works in your
   shell works in the jobs, as long as the compute nodes see the same software folders as the node you submit
   from. Before it submits, `run.sh` checks that the commands, Python modules and libraries the jobs need are
   found, and stops with a list if they are not.
2. **Alternative: `site_env.sh`.** If you write commands into it (`module load ...`, `conda activate ...`; the file
   has examples), every job runs them, and the shell you submit from does not matter. Use this if the compute
   nodes have other software paths than the login node, or if you want the tools fixed in one place. `run.sh`
   then tries the file once on the node you submit from and warns if a tool is not found.

**How MPI programs are started.** Inside a job the programs are started with `srun`. On some clusters `srun` has to
be told which interface the MPI library uses, usually through the variable `SLURM_MPI_TYPE` (for example `pmi2` or
`pmix`), set by the MPI module or the login profile. SLURM hands the `SLURM_*` variables of the submitting shell
on to the jobs even with `--export=NONE`, so a setting made in your shell reaches them in both ways above. If you
submit from another shell than the one in which MPI works, write the setting into `site_env.sh`
(`export SLURM_MPI_TYPE=pmi2`); `srun --mpi=list` shows what your cluster offers.

When `run.sh` is called from inside a job or an allocation (a shell opened with `srun` or `salloc`), the
`SLURM_*` variables that describe that job are not handed on, because they would clash with the settings of the
new jobs; `SLURM_MPI_TYPE` is.

Runs with `--local` do not submit anything: the jobs run in your shell and use its tools.

`pipeline/wrapper.sh`, called directly instead of through `run.sh`, knows only the second way.
