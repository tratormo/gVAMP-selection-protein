# gVAMP solver

C++/MPI implementation of genomic Vector Approximate Message Passing (gVAMP) for Bayesian linear regression with a
spike-and-slab (Gaussian mixture) prior. The pipeline uses it in both stages, in the run mode `train_test`: it fits
on the training people and reports, for every iteration, the accuracy in the validation and test people.

The solver is based on the gVAMP code of Depope, Bajzik, Robinson and Mondelli
(<https://github.com/medical-genomics-group/gVAMP>, MIT licence), extended for this pipeline. The copyright notice
of that code is kept in the top-level `LICENSE`.

| File | Content |
|---|---|
| `main_real.cpp` | program entry: reads the options, runs the fit and the evaluation |
| `vamp.cpp`, `vamp.hpp` | the algorithm |
| `data.cpp`, `data.hpp`, `na_lut.hpp`, `dotp_lut.hpp` | reading PLINK `.bed`, phenotype and covariate files; products with the genotype matrix |
| `options.cpp`, `options.hpp` | command-line options |
| `utilities.cpp`, `utilities.hpp` | helpers |

## Build

`make` in the top folder of the repository builds `bin/gvamp.exe` from these files (and the two other programs).
The command is

```bash
mpic++ main_real.cpp vamp.cpp utilities.cpp data.cpp options.cpp \
       -march=native -Ofast -g -fopenmp -lstdc++fs -D_GLIBCXX_DEBUG -o gvamp.exe
```

which are the flags of the manuscript runs (there with GCC 10.5, Boost 1.86 and Open MPI 4.1.6).

## How the pipeline calls it

`pipeline/train_test.sh` holds the full command. The inputs are:

| Option | Input |
|---|---|
| `--bed-file`, `--bed-file-val`, `--bed-file-test` | genotypes of the three groups of people (PLINK `.bed`; the same variants in the same order) |
| `--N`, `--N-val`, `--N-test`, `--Mt`, `--Mt-test` | numbers of people and of variants (columns of the `.bed` file) |
| `--phen-files`, `--phen-files-val`, `--phen-files-test` | phenotypes: lines `FID IID value`, no header, in the order of the `.fam` file |
| `--cov-file`, `--cov-file-val`, `--cov-file-test`, `--C` | covariates: `C` numbers per line, no header, no ID columns, same order of people |
| `--group-file`, `--K` | group of every variant (one integer per line) and number of groups |
| `--prior-distribution`, `--probs`, `--vars` | prior: mixture weights and variances, the first component being the spike at zero |
| `--svd-file` | eigendecompositions of the blocks of variants, written by `bin/compute_block_svd.exe` |
| `--iterations`, `--rho`, `--rho_EM`, `--learn-vars`, ... | number of iterations, damping, updates of the prior |

Rows are matched by position: the n-th line of a phenotype or covariate file belongs to the n-th person of the
`.fam` file. `pipeline/split_plink.py` writes all three kinds of file in the same order.

## The algorithm and its settings

The fit is Algorithm 1 of the manuscript (Methods, "Stage 1: Genome-wide gVAMP"). Where the method's settings
are set:

| Method | Option or place | Value in the manuscript runs |
|---|---|---|
| Iterations | `--iterations` | 10 in Stage 1, 30 in Stage 2 |
| Prior | `--prior-distribution gaussian_mixture`, `--probs`, `--vars` | a spike at zero and one slab (Stage 1) or nine slabs (Stage 2). The first probability is that of the spike; the others are rescaled to sum to one minus the spike. The variances are multiplied by the number of training people |
| Update of the prior | `--EM-max-iter`, `--learn-vars`, `--merge-factor`; tolerance `--EM-err-thr` | at most 5 EM steps per iteration, variances learned, components merged below a relative difference of 0.5; tolerance 0.01 (the default) |
| Linear step | `--CG-max-iter`; tolerance in `vamp.cpp` | conjugate gradients, at most 100 iterations, relative residual 1e-5 |
| Damping of the messages | `--rho` | 0.2 |
| Scaling of the estimates on the validation people | `--rescale-iterate` | 1 (on) |
| Block rotation | `--svd-file` | blocks of 27 columns |
| Covariates | `--cov-file`, `--cov-file-val`, `--cov-file-test`, `--C` | refitted by least squares in every iteration |
| One prior for all columns | `--K`, `--group-file` | 1; a group file that puts every column into group 0 |
| Start values | in `main_real.cpp` and `vamp.cpp` | first input vector 0 (`--sigma-init 0`), its precision 1e-6, noise precisions 2 |

`train_test.sh` passes a few more options that do not change the fit: `--rho_EM 1` (the update of the prior is
not damped), `--use-lmmse-damp` (not read by this version of the solver), `--store-pvals 0` (no association
tests), `--estimate-file` (only read when a fit is started from a stored estimate, which the pipeline does not
do), `--model linear` and `--run-mode train_test` (the only model and mode of this release). All other options of
`options.cpp` keep their defaults, which leave the method as described: `--T 1`, `--alpha-scale 1`, `--h2`
unset, `--seed 1` (the random signs of the trace estimate), `--init-est 0`, `--use-freeze 0`, `--gam1-init`
unset.

`--prior-distribution` also accepts `gaussian_mixture_fixed_sparsity` (the weight of the spike is kept at its
start value) and `gaussian_mixture_cutoff`. The manuscript uses `gaussian_mixture` throughout, and this release
was run with that prior only.

How the data enter:

- Genotype columns are standardised within each of the three groups of people, from the genotypes of that group:
  the mean is taken over the observed genotypes, a missing genotype becomes 0 after standardisation, and a
  column without variation stays a zero column.
- The phenotype of each group is divided by its sample standard deviation in that group. Its mean is not removed,
  and the model has no intercept of its own: give centred phenotypes, or covariates that span a constant.
- R2 in the log is 1 − SSE / (n s²), with s² the sample variance (divisor n − 1) of the phenotype in the group. The
  usual R2, with the sum of squares around the mean in the denominator, is 1 − n / (n − 1) × (1 − R2 of the log).

## Output

In `--out-dir`, with the prefix given by `--out-name`, for every iteration `k`:

| File | Content |
|---|---|
| `<name>_it_<k>.bin` | `x1_hat`, the estimate of the denoising step: one 8-byte float per column of the `.bed` file |
| `<name>_x2_hat_it_<k>.bin` | `x2_hat`, the estimate of the linear (LMMSE) step |
| `<name>_r1_it_<k>.bin`, `<name>_r2_it_<k>.bin` | the vectors passed into the denoising step and into the linear step |
| `<name>_cov_eff_it_<k>.txt` | estimated effects of the covariates |
| `<name>_z1_it_<k>.csv` | fitted genetic values of the training people for `x1_hat` |

and once per fit `<name>_gam1s.csv`, `<name>_gam2s.csv` (the precisions of the two messages per iteration) and
`<name>_R2trains.csv` (R2 in the training people). Both estimates are stored after the scaling on the validation
people and in the coordinates of the genotype columns (the block rotation is undone): the prediction for a person
is the sum over the columns of standardised genotype × stored value, plus covariates × their effects.

The log ends with a table of R2 in the validation and test people for both estimates at every iteration, and the
lines the pipeline and `tools/parse_logs.py` read:

```
Best validation R2 = 0.5727780893 at iteration 6 using x1_hat
Corresponding test R2 = 0.5695469133
```

To read an estimate in Python: `numpy.fromfile("<name>_it_<k>.bin", dtype=numpy.float64)`; the entries are in the
order of the `.bim` file of the training genotypes.
