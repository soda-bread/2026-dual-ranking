# Unified experiment suite

This directory is the single home for experiment configurations, baselines,
unified runners, and result summaries.

The vendored baseline tree tracks only the Python packages required by
Prob-RVEA, Prob-MOEA/D, and TGPR-MO. Upstream plots, generated results, sample
archives, documentation builds, and caches remain excluded from Git.

Run the two configured experiment groups separately from the repository root:

```bash
# Six methods: normal and dr with GPR-RBF, GPR-Matern and QR.
# EBU-DR and the BNN methods run only when selected with --methods.
.venv/bin/python experiments/run_primary_methods.py --dry-run
.venv/bin/python experiments/run_primary_methods.py --resume

# Thirteen baselines: four classical main-registry baselines, six Off-MOO DL
# baselines, MOBO-Vallina, PCD, and ParetoFlow. The GradNorm and PcGrad
# trainers of End2End and MultiHead, MultipleModels-ICT and
# MultipleModels-TriMentoring are left out of the default run and can be added
# with --methods (see DL_MOBO_baseline/README.md).
.venv/bin/python experiments/run_baselines.py --dry-run
.venv/bin/python experiments/run_baselines.py --resume
```

Each entry covers the whole problem suite in one run: the 29 problems listed
in `config_official_pool.yaml` and the 27 discrete Off-MOO-Bench tasks, 56 in
all. Molecule and RFP are registered but left out; select Molecule with
`--problems`. Every ranking variant runs on every problem. `--problems`
restricts a run to any mix of continuous and discrete problems.

Both entries accept the same problem, sample-size, seed, output, resume, and
dry-run options. An explicit `--methods` selection must remain inside that
entry's method group. Both entries write to `output/` at the repository root by
default, each method to its own files, so one directory holds the whole
benchmark. The subset cache stays shared. `--resume` reads checkpoints from the
selected output directory. Use `--output-dir` explicitly to continue a run in
another directory.

```text
output/
  results/results_<method>.csv        one row per run, one file per method
  candidates/<method>/*.npz           final solutions of every successful run
  logs/*.log                          worker logs
  summary/                            tables and figures of the summary script
  ebu_dr_cache/                       EBU-DR calibration cache (when EBU-DR runs)
  experiment_manifest.json            settings of the primary entry
  experiment_manifest_baselines.json  settings of the classical baselines
```

All three underlying runners use the same TGPR-MO-style server progress line:
`[progress] completed/total (...) | success=... | failed=... | total_success=... | total_failed=... | skipped=... | problem | N=... | offline_seed=... | method`.
Verbose Python and native-library output from each fitted-model group is kept
under `<output-dir>/logs/` instead of being interleaved in the server terminal.

Create `.venv` with `python3.11 scripts/setup_environment.py`. The dispatcher
uses only that repository-local interpreter for real runs; it never inherits a
virtual environment belonging to a sibling project.

`run_all_methods.py` is an internal dispatcher for these two fixed entries. It
dispatches 18 default optimization methods (6 primary methods and 12
baselines) plus optional methods and rejects mixed primary/baseline runs.
XGBoost, Weighted Ensemble L2, and TabPFN remain in the low-level model
registry but are intentionally absent from the unified entries and cannot be
selected through them.

`config_official_pool.yaml` is the configuration of the experiments. Edit it
to change problem lists, seeds, population size, generations or sample sizes
of every method: the DL/MOBO and the generative baselines read these settings
from it too (`shared_settings.py`), and their own `config.yaml` files hold the
settings of their methods only. XGBoost, Weighted Ensemble,
and TabPFN remain only as hidden low-level implementations.

The configured paper suite is ZDT1/2/3/4/6, OmniTest, VLMOP1-3, DTLZ1-7,
RE21-25, RE31-37, and MO-Portfolio. Molecule remains available through an
explicit `--problems molecule` selection but is temporarily excluded from the
default suite. Both two- and three-objective
problems are supported.

## Generative baselines

PCD and ParetoFlow are available in `experiments/generative_baseline`.
They reuse the same official-pool subsets and final HV evaluation protocol;
see that directory's README for the comparison with the ICLR source tree and
the run commands.

## Training-size sensitivity experiment

Defaults are stored in `config_official_pool.yaml` under `sample_size_ablation`. The runner uses
the complete method registry in `sample_size_common.py`; CLI flags override
only the requested run.

The default design is:

- training sizes: `50, 100, 200, 400, 1000`;
- offline-data seeds: `1..10`;
- optimization seeds: `1..10`.
- XGBoost, Weighted Ensemble L2, and TabPFN are excluded from both unified
  experiment entries.

```bash
# Use 72 only when the job allocation provides 72 CPU cores.
.venv/bin/python experiments/run_primary_methods.py --resume --max-workers 72
.venv/bin/python experiments/run_baselines.py --resume --max-workers 72
.venv/bin/python experiments/sample_size_summary.py
```

The summary command reads `output/` by default. It merges every
`results/results_*.csv`, maps `offline_seed` to `lhs_seed` and generative
`configured_output_size` to the common population-size column, then writes
one cross-group set of statistics under `output/summary/`. Use
`--input-dir` to select other result directories.

The statistics are the Mean, Std and Rank of Off-MOO-Bench. They are computed
by the functions of the benchmark's `process_results.py`, which
`src/off_moo_statistics.py` runs from `external/offline-moo`. A seed of the
benchmark's tables is one run here: one offline seed with one optimization
seed.

- **Mean and Std** (`csv/mean_std.csv`): the mean and the population standard
  deviation (`numpy.std`) of a metric over the runs of a method on a problem
  at one training size. `runs` is the number of runs counted.
- **Rank** (`csv/average_rank.csv`): within one run the methods are ranked on
  each problem, the larger hypervolume first and ties sharing the average
  rank. A method's ranks are averaged over the problems of a task type
  (`Synthetic`, `MONAS`, `MOCO`, `Sci-Design`, `RE Suite`, as the benchmark
  groups its tasks; MO-Portfolio belongs to `MOCO`) and over all problems
  (`Avg. Rank`). `mean_rank` and `std_rank` are the mean and the population
  standard deviation of these averages over the runs. `seeds` is the number
  of runs that gave the method a rank. `MSEpre` and `MSEsur_real` are ranked
  the same way with the smaller value first, each by its own values.

**Missing runs.** The summary ranks as the upstream script does: a method
without a result on a problem in a run has no rank there, the other methods
are ranked among themselves, and each method's ranks are averaged over the
problems it has. A failed or unfinished run therefore changes the Average
Rank: the method is not charged for the problem it misses (it gets a better
average when it would have ranked low there), and every method below it moves
up one place on that problem. The same holds for an error metric that a run
has no finite value of. `cells` and `cells_total` in `average_rank.csv` give
the (run, problem) pairs that gave a method a rank and all pairs, and a
warning reports missing results. `--complete-case-ranks` ranks a pair only
when every method that has the metric has a result on it, so that all methods
are ranked on the same pairs and a missing run moves none of them. With
complete results the two rules give the same rank. Mean and Std always use
every run a method has; compare `runs` between the methods.

**Validity of a metric.** The hypervolume and the errors of the surrogate are
valid or not each on their own. A run is a success when its three hypervolumes
are finite. `MSEpre` or `MSEsur_real` is NaN when the surrogate cannot predict
or its predictions are not finite numbers; the cause is written to the log as
a warning. Such a run keeps its hypervolume in Mean, Std and Rank, is left out
of the statistics of that error only, and is not run again on resume.

**Removed methods.** Result files may still hold rows of methods that the
repository no longer has (`REMOVED_METHODS` in `method_registry.py`: the
`EBU-only` and `EBU-only-ori-sorting` variants). They take no part in any
statistic or rank and are listed in `stale_protocol_rows.csv`.

The plots `average_rank_*.png` show `Avg. Rank` against the training size.
Known methods are filtered to their current `protocol_version` before the
latest row is selected. `protocol_inventory.csv` lists every protocol/config
identity found, and `stale_protocol_rows.csv` records excluded legacy rows; a
mixed identity set also emits a runtime warning.

No statistic mixes two configurations of one method. The neural and the
generative baselines record a hash of their settings (`configuration_hash`),
and a run with other settings appends its rows under the same method name and
protocol. The configuration of the last row of a method is the one in use: the
rows of an earlier configuration are left out of Mean, Std and Rank, also for
the runs that the later configuration has not finished, and are listed in
`superseded_configuration_rows.csv`. Two result files that end with different
configurations of one method have no order; the summary stops and asks for
them to be summarized separately.

Primary methods run as surrogate-family stages. For each
`(problem, N, offline_seed, surrogate family)` cell, one worker trains the final
surrogate once and then runs the selected categories in the order normal, DR,
EBU-DR, each over the pending optimization seeds. EBU-DR fits or loads its OOF
parameters once. Resume may omit already-successful categories or seeds from
the same shared group. Baselines retain independent method stages.

Successful runs of the primary methods and of every baseline save the exact
evaluated decisions and objective arrays (`X`, `F_real`, and `F_surrogate`)
in `candidates/<method>/` under the run output directory. The CSV stores the
relative `candidate_file` path. Resume runs a successful row again when its
candidate file is missing.
For all primary methods, the runner writes one CSV batch after all pending
optimization seeds for a problem, sample size, offline seed, and method have
finished. The default plan has up to ten rows per batch.
Resume schedules successful primary rows again when their candidate file is missing.
The current primary protocol includes `primary_candidate_metrics_v1`. Primary
rows from earlier versions are scheduled again even if their CSV row and
candidate archive are present.

With `--max-workers 72`, every family or baseline-method stage can use up to 72
workers only when 72 CPU cores have been allocated. Each worker is explicitly capped at one
OpenMP, MKL, OpenBLAS, NumExpr, BLIS, Accelerate, and Torch compute thread, so
the recommended worker count is `allocated CPU cores / 1`, capped by pending
groups. The same value is forwarded to the DL/MOBO and generative
runners. Their independent `(method, problem, N, offline_seed)` groups use
spawned worker processes. QR is the deliberate exception: `--max-workers` is
treated as its total CPU budget. In the default mode, the runner reads the SLURM
or cgroup memory limit, reserves 32 GiB, budgets 160 GiB per resident AutoGluon
group, and automatically selects up to two groups. Each group forks as many one-CPU pending
`(normal/dr/ebu_dr, optimization_seed)` jobs as fit in the CPU budget, capped at
40. If memory cannot be detected, it safely falls back to one resident group.
Each AutoGluon fit may use up to eight CPUs (bounded by the total CPU budget),
while every forked optimization task is forced back to one native thread.
`--qr-oof-workers 2` also allows two independent EBU fold-model fits per group
when both the CPU and memory budgets permit it. Calibration defaults to one fit
at a time. The memory planner reserves one configured group allowance per
concurrent fit, so one group requires at least 352 GiB for two fits under the
default configuration. The dry-run plan and QR worker log show the selected
calibration concurrency.
`--qr-pipeline` overlaps QR optimization with the next group's training and
calibration. Two groups can also optimize together, sharing the total CPU
budget with at most 40 optimizer processes per group. With `--max-workers 60`,
the first group can use 40 processes and the second can use 20 if the first is
still optimizing. The flag enables two group slots regardless of the detected
memory. The memory budget still limits additional concurrent calibration fits.
Each group runs in a fresh process.
The fitted predictors are loaded before `fork`, so children inherit them through
copy-on-write instead of training or serializing another copy. Each outer QR
process handles exactly one offline-data cell and then exits, ensuring native
AutoGluon memory cannot accumulate across cells. Other primary families retain
sequential categories and optimization seeds inside a fitted-model group.
The effective process count is capped by the number of pending groups.

Result rows are written to `results/` in the output directory and the summary
tables to `summary/csv/`. Primary rows are grouped by surrogate family and
optimization category. Each file contains that combination's rows across every
optimization problem:

```text
results_gpr_rbf_normal.csv
results_gpr_rbf_dr.csv
results_gpr_matern_normal.csv
results_gpr_matern_dr.csv
results_qr_normal.csv
results_qr_dr.csv
```

The methods outside the default run write the same way when they are selected,
for example `results_gpr_rbf_ebu_dr.csv` or `results_bnn_normal.csv`.

Every baseline has one file as well, for example `results_tgpr_mo.csv`,
`results_multiplemodels_iom.csv`, `results_pcd.csv` and `results_d_best.csv`
(`result_recording.BASELINE_RESULT_NAMES` lists the names).
At startup, rows found in a file of another method are moved to the file of
their own method. Surrogate models are
not persisted as PKL files: each primary surrogate family trains one model per
objective, uses it for normal/DR/EBU-DR and all requested optimizer seeds in
that offline-data cell, and releases it after the shared group has been
appended and flushed to CSV. AutoGluon uses
temporary model directories that are explicitly removed immediately after the
CSV write. At startup, obsolete
`surrogate_*.pkl` files and the legacy `AutogluonModels/` directory are removed.
After each shared primary group or baseline method group, every worker runs
Python garbage collection and clears the PyTorch CUDA cache when CUDA is
already in use.
After every complete, error-free main run, the runner rewrites the protocol
inventory and the lists of stale and failed rows from the accumulated raw
result CSV files. `sample_size_summary.py` writes the statistics.
At startup, `exp*_results.csv` files of an older run that lie directly in the
output directory are copied into `results/` without duplicating successful runs.
The resume plan skips only experiment keys that already have a successful CSV
row. Failed rows are automatically retried by `--resume`, matching the DL/MOBO
and generative runners. The cached offline subsets are reused; models needed by
incomplete groups are retrained.
A successful unique key is `(problem, method, training_size, lhs_seed, opt_seed)`.
The legacy `--retry-failed` flag remains accepted for command-line
compatibility but is no longer necessary. Resume skips successful keys whose
HV used the current reference point.
Top-level Prob-RVEA and Prob-MOEA/D errors are isolated to their method group:
failed rows, including the traceback, are written to the corresponding problem
CSV and the worker continues with the next method.
HV follows Off-MOO-Bench. Objectives are min-max normalized with the bounds of
the official training and test objectives, and the reference point is the
upstream nadir point, normalized in the same way and multiplied by 2.2.
`HVreal` scores all returned solutions; `HVreal_75th` and `HVreal_50th` score
what is left after the best 25% and 50% are removed with the NSGA-II selection.
Before the true evaluation, the returned designs of a continuous task are
clipped to the problem bounds, as `Task.predict` of Off-MOO-Bench does since
upstream commit `64773b5`; discrete designs are evaluated as they are.
`run_baselines.py` also scores `D(best)`, the best `pop_size` solutions of the N
offline samples, as the reference entry of Off-MOO-Bench
(`results/results_d_best.csv`). As upstream, D(best) has one hypervolume, which
is entered at all three percentiles. Its designs are selected by their stored
objective values and scored after the objective function of the task has
evaluated them, as the solutions of every method are. The column
`HVreal_stored` keeps the hypervolume of the stored values, which
Off-MOO-Bench reports; the summary lists its mean and standard deviation and
does not rank it. The root README describes the protocol in full.

Three things are the same for every method and come from the Off-MOO-Bench
code:

- **True objective function.** The upstream problem class of
  `external/offline-moo`, for all 56 problems.
- **Search bounds.** The bounds `xl` and `xu` of that problem class. A method
  that searches logits (the neural baselines on the MO-NAS and sequence
  tasks) searches the logits of the designs inside those bounds. PCD and
  ParetoFlow generate designs without a search box and clip them to the bounds.
- **Initial population.** The primary methods, TGPR-MO, DDMOEA-GAN, Prob-RVEA,
  Prob-MOEA/D and the neural baselines start from the initial population
  of the upstream solver (`src/official_initialization.py`): the N offline rows
  in non-dominated-sorting order, cut to `pop_size`, and filled up with
  upstream's Latin hypercube rows when N is smaller (uniformly drawn valid
  designs on a discrete problem). These methods start from the same designs
  for the same offline and optimization seed, on every problem: a neural
  baseline that searches logits starts from the logits of those designs.
  MOBO-Vallina, PCD and ParetoFlow have no such population and keep the start
  of their own official code.

All methods use the shared final-candidate evaluator after optimization or
generation. Like the upstream scripts, the evaluator leaves out a returned
solution only when its design or its true objective vector is not finite.
Every method reports `HVreal`, `HVreal_75th` and `HVreal_50th` on the final
candidates. Every method with a surrogate also reports `MSEsur_real` on the
final candidates, with the prediction and the true value taken at the same
design (the clipped one), and `MSEpre`, the error of the surrogate on the test
pool of the task. PCD and D(best) have no surrogate and report only true-objective
indicators.

The methods that search in generations record the same metrics for the
populations of generations 1, 10, 20, ..., `n_gen` in the JSON column
`generation_metrics`: the primary methods, TGPR-MO, DDMOEA-GAN, Prob-RVEA,
Prob-MOEA/D and the neural baselines. The summary writes their means to
`summary/csv/generation_curves.csv`. The search only copies the decisions of those
populations; they are scored after the run, and the time this takes is kept
out of `runtime_surrogate_training` and `runtime_optimization`. Each recorded
population is scored like the final one of its method. The neural baselines
score a recorded population that duplicate elimination left below `pop_size`
as it is, while their final population is filled up by repeating rows, as
upstream does. MOBO-Vallina, PCD, ParetoFlow and D(best) have no such
generations.

All official runners use the
positive RE22 search bound. DL/MOBO and generative RE22 rows use the revised
protocol identifier so older runs with a zero lower bound are rescheduled.

The primary entry exposes three categories: `normal`, `dr`, and `ebu_dr`.
Its default run is `normal` and `dr` with GPR-RBF, GPR-Matern and QR. The
`ebu_dr` methods and every BNN method run when
they are named with `--methods` (`run_primary_methods.py --list-methods` marks
them). All
DR uncertainty bounds use the configured one-sided quantile (0.90 by default).
GPR exposes latent/epistemic standard deviation; q80, q90, and q95
use the matching Gaussian weights 0.8416, 1.2816, and 1.6449 instead of one
fixed standard-deviation multiplier. BNN derives its standard deviation and
q80/q90/q95 from posterior function-mean samples rather than observation
samples. QR uses the native learned quantile without reflecting crossings. No
empirical coverage adjustment is applied.

EBU-DR uses deterministic five-fold out-of-fold predictions from the same
selected N-row offline subset to estimate its empirical-Bayes parameters. It
then ranks on the concatenated mean and adjusted views while crowding remains
on the mean objectives. One cache is maintained per problem, surrogate family,
dataset source, N, offline seed, selected-row hash, protocol, and EBU-DR
configuration. Consequently, runs at N=50/100/200/400/1000 remain independent;
changing N, the subset, or the configuration forces parameter refitting.
The cache files are in `ebu_dr_cache/` of the output directory; each JSON file
holds `m`, `tau2`, `c`, `slope`, `s2max`, and `signal` for every objective.

The two ablations of EBU-DR, `EBU-only` (a search on the adjusted objectives
alone) and `EBU-only-ori-sorting` (adjusted objectives for sorting, raw
predictions for crowding and mating), have been removed.

The current EBU-DR v2 estimator uses the positive-part James-Stein correction
and fold-centered moments with `N - K` degrees of freedom. The shared
rank-and-crowding protocol is also versioned as v2. Results produced before
these versions are not resumed; once a current replacement row is written for
the same experiment identity, the superseded raw CSV row is removed. Thus the
normal, DR, and EBU-DR categories must all be regenerated under the current
protocol before making a combined comparison.

The analysis below compares EBU-DR with its controls, so it needs EBU-DR
results, which the default run does not produce. After the normal, DR and
EBU-DR categories finish, create the paired per-cell Cliff's delta table and
aggregate one-sided Wilcoxon table with:

```bash
.venv/bin/python experiments/analysis_dr.py \
  --results-dir output \
  --metric HVreal
```

The default controls are `normal`, `dr`, and a duplicated-normal null control
(`ctrl_duplicate`).

The GPR, QR, and BNN methods train one final surrogate per objective on 100% of
the selected offline dataset. BNN training uses two deterministic five-fold
passes. The first checks validation posterior-mean MSE every 100 SVI steps and
selects the median best step count separately for each objective. The second
trains fresh fold models for those fixed budgets and supplies EBU-DR's formal
OOF predictions, avoiding reuse of checkpoint-selection predictions. The
full-data BNN trained for the selected budget is shared by normal, DR, and
EBU-DR. Selected and fold-level step counts and losses are written to the
result CSV. Each AutoGluon QR fit, including EBU-DR fold fits, uses an automatic
CPU allowance capped at eight and zero GPUs. Post-fit optimization jobs are
fork-parallel and explicitly limited to one native thread. Normally only `--max-workers`
should be specified; `--qr-max-workers` and `--qr-optimization-workers` remain
available as expert overrides of the automatic memory-safe plan.

## Official Off-MOO training-pool mode

`config_official_pool.yaml` configures the small-data setting on the official
pools, the only data source. `run_all.py`, called directly, reads it by
default and writes to `output/`, the directory of the two entries. The earlier
mode that sampled the offline data by Latin hypercube sampling at runtime was
removed: `--dataset-source` accepts `official_pool` only, and rows of that
mode in an old result file are never resumed and are reported as stale by the
summary.

```bash
python experiments/run_all.py \
  --config experiments/config_official_pool.yaml \
  --dry-run

python experiments/run_all.py \
  --config experiments/config_official_pool.yaml \
  --resume
```

The official mode loads the untouched pools with
`off_moo_bench.make(task_name)` and copies `task.x`, `task.y`, `task.x_test`,
and `task.y_test`. It does not pass dataset-size or percentile filters to the
official API.

For each problem and offline seed, one permutation is cached under:

```text
data_subsets/{problem}/offline_seed_{seed}/
  permutation.npy
  indices_N50.npy
  indices_N100.npy
  indices_N200.npy
  indices_N400.npy
  indices_N1000.npy
  metadata.json
```

Every `indices_N*.npy` is a prefix of the same permutation, so the configured
offline datasets are nested. Here, `N` always means the number of selected
official training-pool rows; it is distinct from the optimizer population size,
which is configured separately as `pop_size=100`. The Off-MOO neural
baselines (the three Vallina models, End2End and MultiHead with GradNorm and
PcGrad, and MultipleModels-COM, -IOM, -RoMA, -ICT and -TriMentoring) use the
upstream 90/10 training and validation split on the unpruned subset. They
initialize NSGA-II using all N rows in Pareto-front order, filling any shortage,
and search inside the bounds of the official problem, as every other method
does. Test objectives contribute to evaluation only. The offline
and optimization seeds are recorded separately.

In official-pool mode, every method that searches in generations runs the
configured `n_gen` with the same convention: the initial population is
generation 1, followed by `n_gen - 1` offspring generations. NSGA-II and
DDMOEA-GAN keep `pop_size` designs, and with the defaults their runs are
checked for exactly 10,000 surrogate evaluations.

Prob-RVEA, Prob-MOEA/D and TGPR-MO are decomposition-based: they keep at most
one design per reference vector, so the number of vectors is their population
size. The vectors are the simplex lattice of the official code. Two objectives
use 99 divisions, which gives 100 vectors, the population of the other methods
(`lattice_100_two_objectives_v1`; the official default is 50). A lattice of
three objectives cannot have 100 vectors, so they keep the official 105. The
runs start with one design per vector and last `n_gen` generations
(`n_gen_generations_v1`); the official drivers stop after 40,000 evaluations
(Prob-RVEA, Prob-MOEA/D) or 1,000 generations (TGPR-MO).

- Prob-MOEA/D keeps one design per vector: 10,000 evaluations for two
  objectives and 10,500 for three.
- Prob-RVEA and TGPR-MO leave a vector without a design empty, as the official
  code does (`official_variable_population_v1`). Their population, their
  evaluations and the number of designs that a run submits are therefore at
  most those of Prob-MOEA/D and change from run to run
  (`submitted_solution_count` holds the number). On a problem whose surrogate
  objectives are nearly degenerate, such as RE24, only one or two designs can
  be left.

Raw result rows record the generations and the evaluations of every run.

In Prob-RVEA and Prob-MOEA/D the vectors are adapted to the objective ranges of
the population before every tenth generation, as their paper states. The
published code does so for Prob-MOEA/D only: the call is commented out in its
Prob-RVEA class, and the runner restores it (`reference_vector_adaptation_v1`).
A TGPR-MO search has ten iterations of equal length, as the official driver has
(ten of 100 generations there), and the vectors are adapted before each
(`ten_iterations_v1`). With the defaults every method adapts ten times. As in
the official code, no method skips an adaptation when an objective is constant
in the population (`unguarded_adaptation_v1`): the vectors then lose the
direction of that objective until the next adaptation.

All pymoo-based primary optimizers and DDMOEA-GAN use polynomial mutation with
individual probability `1.0`, per-variable probability `1 / n_var`, and
`eta=20`. This explicit split is required by pymoo 0.6; its `prob` argument is
the individual-level probability, while `prob_var` is the variable-level
probability. A method-specific protocol suffix prevents resume from reusing
rows produced by the earlier, weaker `prob=1 / n_var` interpretation. TGPR-MO,
Prob-RVEA, and Prob-MOEA/D do not use this mutation suffix.

These settings of those baselines follow their official code
(`github.com/industrial-optimization-group`, `offline_data_driven_moea@0b3d9ff`
and `TreedGP_MOEA@bed51d9`). Each method has its own protocol suffix, so rows saved
before the change are rerun by `--resume`. The Kriging of Prob-RVEA and
Prob-MOEA/D does not follow the official code: it normalizes inputs and
outputs, fits one length scale per variable and uses `alpha=1e-8`. The
official model (one length scale, no normalization, `alpha=0`) cannot be
fitted when the offline rows repeat a design, as on VLMOP1 at N = 100.

- **Prob-RVEA** and Prob-MOEA/D (`official_mutation_input_v1`,
  `official_reference_vectors_v1`) clip children to the bounds after the
  polynomial mutation only, and use the official reference vectors described
  above. In Prob-RVEA the time ratio of the angle penalty is the share of the
  generations completed, which the official class uses when it has no
  evaluation budget and which is the formula of the paper
  (`official_time_penalty_v1`). In Prob-MOEA/D theta grows with the share of
  the evaluations done, as in the official class.
- **Prob-MOEA/D** (also `official_probability_selection_v1`) runs the class of
  the official driver, `ProbMOEAD` with `ProbMOEAD_select`: an offspring replaces a
  neighbor when more than half of the 1,000 x 1,000 sample pairs score the
  neighbor's PBI above the offspring's. The official selection file is used
  unedited (`test_official_alignment.py` checks its hash). The runner leaves
  out the figure and the line the file writes for every offspring and the
  density fit whose result the rule does not read, and counts the pairs by
  sorting, which gives the same count. The PBI distance along the reference
  vector is signed and theta grows with all evaluations, the initial population
  included, as in the official class. The selection needs 20 neighbors.
- **TGPR-MO** (`official_leaf_minimum_v1`, `official_prediction_input_v1`,
  `official_time_penalty_v1`, `official_reference_vectors_v1`,
  `official_refresh_generation_v1`, `official_gp_building_loop_v1`,
  `ten_iterations_v1`, `building_search_as_final_v1`) builds
  its trees with the official leaf minimum of `10 * n_var` rows. With fewer
  than `20 * n_var` offline rows the tree does not split, and the surrogate is
  one GP fitted on every row. As in the official code, a design is predicted
  where it lies; it is no longer clipped to the range of the training rows.
  The factor `n_obj * t**2` of the angle penalty is capped at 1, as in the
  official code; `t` is the share of the generations completed. The leaf GPs
  are placed by the loop of the official code: at most `N / (10 * n_var)`
  rounds of 50 generations, one more generation after every round, and an early
  end only after the fifth round, when the last two rounds found no leaf
  without a GP. That search starts from seeded designs, so the surrogate of a
  seed is reproducible. It has the settings of the final search
  (`building_search_as_final_v1`): the same lattice, the repair of the problem
  and, on a discrete problem, the discrete operators, with uniformly drawn
  valid designs as its random initial population. The fitting of a leaf GP
  stays the project's.

`protocol_version` is part of every resume/result key, so unversioned results
and results from the older uncertainty protocol are rerun instead of mixed.
Configured `n_gen` and `pop_size` are also part of that identity, so CLI budget
overrides cannot accidentally reuse results from another optimizer budget.

DDMOEA-GAN trains its stochastic WGAN and surrogate pool once per offline
dataset using `model_seed = offline_seed`. Its optimizer still uses the
critic-adjusted fitness internally, but final MSE and HV are evaluated from
the surrogate ensemble predictions at the final candidates, not from that
internal selection score. Two- and three-objective tasks use the corresponding
dynamic generator/discriminator dimensions. The GAN follows the paper's
one-hidden-layer architecture and uses a `D`-dimensional noise vector. An
optional `ddmoea_gan` section of `config_official_pool.yaml` sets the switches
of the small-data adaptations. The file has no such section, so the runs use
the defaults `poly_ridge: false`, `rbf_width: paper`, `rbf_center_cap: none`,
`accumulate_synthetic: true`, `score_norm: data_minmax` and `critic_form: auto`:

- `poly_ridge: false` restores the paper's second-order ordinary least squares;
  the enabled RidgeCV variant searches `1e-3` through `1e2`, avoiding an
  effectively unregularized `1e-6` choice on small underdetermined fits;
- `rbf_width: paper` restores `sigma=1`, while `mean_distance` estimates the
  width from the fitted centers;
- `rbf_center_cap: none` restores `D` centers, while `half_train` caps them at
  half of the current RBFN training set;
- `accumulate_synthetic: true` follows Algorithm 1, whose set `Ds` of synthetic
  rows grows from one surrogate to the next; `false` gives every surrogate its
  own rows only;
- `critic_form: auto` uses the paper's Eq. (10), the ensemble mean times
  `1 - alpha * score`, on problems without negative objective values, and the
  shifted form described below on the others (`bikp50`, `bikp100`,
  `mo-portfolio`, `omnitest`, `re33`, `re37`, `regex`, `vlmop3`, `zinc`);
  `paper` and `shifted` force one;
- `score_norm: sigmoid` restores the previous mapping, while `data_minmax`
  scales scores by the real offline data's 5th and 95th percentiles.

Its NSGA-II crosses a pair of parents with probability `1 / n_var`
(`crossover_1overd_v1`): Section IV-A of the paper sets "the crossover
probability and mutation probability" to `1/D` and both distribution indexes to
20. The other NSGA-II methods of this project cross every pair. On a discrete
problem the crossover of the benchmark (order crossover on the permutation
tasks, SBX on the MO-NAS tasks) gets the same pair probability. The sequence
tasks have no crossover, because the benchmark's operators switch it off, and
get none.

The paper's RBFN intercept is fitted explicitly. When the initial population
repeats a design, which the offline rows of a discrete task can do, the
repeated rows are retained by
disabling pymoo duplicate elimination for that run; this preserves the exact
`population_size * n_gen` surrogate-evaluation budget. There is no official
code; `paper_algorithm1_eq10_wgan_batches_v1` marks the version that follows
Algorithm 1 and Eq. (10) and draws a real batch for every critic step, as
WGAN-GP does. With negative objective values Eq. (10) as printed would make a
more credible design worse. In the shifted form that such runs use, the
affine origin is placed one observed objective span below the observed minimum.
Applying the confidence multiplier in that positive coordinate system keeps
higher confidence as a reward when objective minima are nonzero or negative,
including predictions below a positive observed minimum that remain above the
lower affine origin.

Run the appendix diagnostic with the paper's full epoch counts:

```bash
python experiments/baseline/diagnose_ddmoea_gan.py
```

For a fast pipeline check, add `--gan-epochs 2 --neural-epochs 2`. The script
holds the small-data settings that it compares with the paper's. The CSV
reports paper-literal versus small-data RBF activation, polynomial prediction
ranges, critic separation, and `MSEpre`, together with the
MultipleModels-Vallina `MSEpre` reference.

### Text for the paper: the four uncertainty-aware baselines

Draft wording for the manuscript; it is not in the manuscript yet. It says what
is run for Prob-RVEA, Prob-MOEA/D, TGPR-MO and DDMOEA/GAN and where that departs
from the original methods. The paragraphs above hold the details and the
protocol labels of the code.

**Main text.**

> Prob-RVEA and Prob-MOEA/D (Mazumdar et al., 2022) and TGPR-MO (Mazumdar et
> al., 2023) are run from the code released by their authors, with the
> algorithm classes and selection operators unchanged. DDMOEA/GAN (Zhang et
> al., 2024) has no released code and is re-implemented from its paper. All
> four are placed in the protocol of the other methods: they start from the
> offline designs, run 100 generations, and their final population is evaluated
> with the true objective functions. Appendix X lists the remaining departures
> from the original settings.

**Appendix.**

> *Shared protocol.* Every method runs 100 generations, the initial population
> being the first. The original experiments stop after 40,000 surrogate
> evaluations (Prob-RVEA, Prob-MOEA/D), 1,000 generations (TGPR-MO), or 100,000
> to 200,000 evaluations (DDMOEA/GAN). The initial population holds the offline
> designs in non-dominated-sorting order instead of random designs. On discrete
> problems the crossover and mutation operators of the benchmark replace
> simulated binary crossover and polynomial mutation, and the repair that the
> benchmark defines for MO-Portfolio is applied.
>
> *Decomposition-based baselines.* Prob-RVEA, Prob-MOEA/D and TGPR-MO keep at
> most one design per reference vector, so the number of vectors is their
> population size. We keep the simplex-lattice design of the released code. For
> two objectives we use 100 vectors, the population size of the other methods
> (the default of the code is 50); for three objectives a lattice cannot have
> 100 vectors and we keep the default of 105. Prob-MOEA/D therefore evaluates
> 10,000 designs for two objectives and 10,500 for three. Prob-RVEA and TGPR-MO
> leave a vector without a design empty, as the released code does. They can
> therefore evaluate fewer designs and return fewer than 100 or 105, down to
> one or two on a problem with a nearly constant objective such as RE24. The
> reference vectors are adapted ten times in a run: before every tenth
> generation in Prob-RVEA and Prob-MOEA/D, as their paper states (the released
> Prob-RVEA class has this step disabled, and we enable it), and in ten equal
> iterations in TGPR-MO, whose original setting is every 100 of 1,000
> generations. Because a run ends after a fixed number of generations, the time
> ratio in the angle penalty of Prob-RVEA is the share of the generations
> completed, as in the formula of its paper.
>
> *Surrogates.* For Prob-RVEA and Prob-MOEA/D the Kriging model normalizes the
> inputs, standardizes the outputs, fits one length scale per variable and adds
> a jitter of 1e-8. The released model (raw data, one length scale, no jitter)
> cannot be fitted when the offline data repeat a design. For TGPR-MO the
> regression tree, the choice of the leaves and the loop that adds the leaf GPs
> are those of the released code, and the search that chooses the leaves has the
> settings of the final search. The fit of a leaf GP scales its inputs,
> standardizes its outputs, bounds the noise variance to [1e-10, 1e-2], and
> falls back to the prediction of the tree when it fails, where the released
> code stops.
>
> *Prob-MOEA/D.* The probability that an offspring replaces a neighbor is the
> Monte Carlo pair count of the released code; the paper describes a kernel
> density estimate.
>
> *DDMOEA/GAN.* The following follow the paper: the architecture and training
> of the WGAN-GP; the pool of D radial-basis-function networks with D Gaussian
> units and sigma = 1; the selection of the top 20% of the synthetic samples,
> their labeling by a second-order polynomial and their accumulation over the
> pool (Algorithm 1); the critical fitness (Eq. 10, alpha = 0.1); and the
> NSGA-II settings (distribution indexes 20, crossover and mutation probability
> 1/D). The population has 100 designs for two and for three objectives (200
> for three in the paper). On the nine problems with negative objective values
> (BiKP50, BiKP100, MO-Portfolio, OmniTest, RE33, RE37, Regex, VLMOP3, ZINC)
> Eq. (10) is applied after the objectives are shifted to positive values,
> because multiplying a negative value by 1 - alpha * C would penalize a
> credible design. The paper leaves the following open, and we set them as
> stated: the discriminator score is scaled to [0, 1] by the 5th and 95th
> percentiles of the scores of the offline data; hidden layers use ReLU; the
> batch size is 64, with five critic steps per generator step and a gradient
> penalty coefficient of 10; the centers of a network come from k-means on
> inputs scaled to [-1, 1], and its weights from least squares with a ridge
> term of 1e-6; the polynomial has all second-order terms. On discrete problems
> the crossover of the benchmark is applied with probability 1/D (the sequence
> tasks have no crossover), and synthetic samples are projected onto valid
> designs.
>
> *Numerical safeguards.* Non-finite decision values are replaced by the
> midpoint of the bounds, and the sampling and selection code of the baselines
> has lower bounds on standard deviations and norms. These act only on
> degenerate values.

The nine problems are those with a negative objective value in their official
pool; RFP could not be checked on the development machine.

HV normalization in official-pool mode uses fixed evaluation-only bounds from
the complete official training and test pools, making values comparable
across sample sizes, offline seeds, and methods. Those bounds are never used for
surrogate fitting or optimization normalization.

For primary ablation runs, `run_primary_methods.py --paired-resume` requires all
requested methods and optimization seeds for each family and offline-data cell
to share one `surrogate_fit_id`. A partial or mixed cell is scheduled together.
