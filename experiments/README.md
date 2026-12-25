# Unified experiment suite

This directory is the single home for experiment configurations, notebooks,
baselines, unified runners, and result summaries.

The vendored baseline tree tracks only the Python packages required by
Prob-RVEA, Prob-MOEA/D, and TGPR-MO. Upstream plots, generated results, sample
archives, documentation builds, and caches remain excluded from Git.

Run the two configured experiment groups separately from the repository root:

```bash
# Sixteen GPR/QR/BNN methods: four normal, dr, ebu_dr, and ebu_only variants each.
.venv/bin/python experiments/run_primary_methods.py --dry-run
.venv/bin/python experiments/run_primary_methods.py --resume

# Ten baselines: four classical main-registry baselines, four Off-MOO DL/MOBO
# baselines, PCD, and ParetoFlow.
.venv/bin/python experiments/run_baselines.py --dry-run
.venv/bin/python experiments/run_baselines.py --resume
```

Both entries accept the same problem, sample-size, seed, output, resume, and
dry-run options. An explicit `--methods` selection must remain inside that
entry's method group. The default output directories are `output/primary_methods/`
and `output/baselines/` at the repository root. The subset cache stays shared.
`--resume` reads checkpoints from the selected output directory. Use
`--output-dir` explicitly to continue a run in an older directory.

All three underlying runners use the same TGPR-MO-style server progress line:
`[progress] completed/total (...) | success=... | failed=... | total_success=... | total_failed=... | skipped=... | problem | N=... | offline_seed=... | method`.
Verbose Python and native-library output from each fitted-model group is kept
under `<output-dir>/logs/` instead of being interleaved in the server terminal.

Create `.venv` with `python3.11 scripts/setup_environment.py`. The dispatcher
uses only that repository-local interpreter for real runs; it never inherits a
virtual environment belonging to a sibling project.

`run_all_methods.py` is an internal dispatcher for these two fixed entries. It
exposes only the 26 active experiment methods and rejects mixed
primary/baseline runs.
XGBoost, Weighted Ensemble L2, and TabPFN remain in the low-level model
registry but are intentionally absent from the unified entries and cannot be
selected through them.

`config.yaml` is the canonical LHS configuration. Edit it to change problem
lists, seeds, population size, or sample sizes. XGBoost, Weighted Ensemble,
and TabPFN remain only as hidden low-level implementations.

The configured paper suite is ZDT1/2/3/4/6, OmniTest, VLMOP1-3, DTLZ1-7,
RE21-25, RE31-37, and MO-Portfolio. Molecule remains available through an
explicit `--problems molecule` selection but is temporarily excluded from the
default suite. Both two- and three-objective
problems are supported.

## Generative baselines

PCD and ParetoFlow are available in `experiments/generative_baseline`.
They reuse the same official-pool subsets and final HV/IGD+ evaluation protocol;
see that directory's README for the comparison with the ICLR source tree and
the run commands.

## Training-size sensitivity experiment

Defaults are stored in `config.yaml` under `sample_size_ablation`. The runner uses
the complete method registry in `sample_size_common.py`; CLI flags override
only the requested run.

The default design is:

- training sizes: `50, 100, 200, 400, 1000`;
- offline-data/LHS seeds: `1..10`;
- optimization seeds: `1..10`.
- XGBoost, Weighted Ensemble L2, and TabPFN are excluded from both unified
  experiment entries.

```bash
# Use 72 only when the job allocation provides 72 CPU cores.
.venv/bin/python experiments/run_primary_methods.py --resume --max-workers 72
.venv/bin/python experiments/run_baselines.py --resume --max-workers 72
.venv/bin/python experiments/sample_size_summary.py
```

The summary command reads `output/primary_methods/` and `output/baselines/` by
default. It merges `exp*_results.csv`, `dl_baselines.csv`, and
`generative_baselines.csv`, maps `offline_seed` to `lhs_seed` and generative
`configured_output_size` to the common population-size column, then produces
one cross-group set of summaries and ranks under `output/summary/`. Use
`--input-dir` to select other result directories.
Known methods are filtered to their current `protocol_version` before the
latest row is selected. `protocol_inventory.csv` lists every protocol/config
identity found, and `stale_protocol_rows.csv` records excluded legacy rows; a
mixed identity set also emits a runtime warning.

Primary methods run as surrogate-family stages. For each
`(problem, N, offline_seed, surrogate family)` cell, one worker trains the final
surrogate once and then runs normal, DR, EBU-DR, and EBU-only in that order, each over
the pending optimization seeds. EBU-DR and EBU-only fit or load shared OOF
parameters once. Resume may omit already-successful categories or seeds from
the same shared group. Baselines retain independent method stages.

Successful primary runs save the exact evaluated decisions and objective
arrays (`X`, `F_real`, and `F_surrogate`) in `candidates/<method>/` under
the run output directory. The CSV stores the relative `candidate_file` path.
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
`(normal/dr/ebu_dr/ebu_only, optimization_seed)` jobs as fit in the CPU budget, capped at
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

Raw and summary CSV files are written under `results/csv/`. Primary rows are
grouped by surrogate family and optimization category. Each file contains that
combination's rows across every optimization problem:

```text
results_gpr_rbf_normal.csv
results_gpr_rbf_dr.csv
results_gpr_rbf_ebu_dr.csv
results_gpr_rbf_ebu_only.csv
results_gpr_matern_normal.csv
results_gpr_matern_dr.csv
results_gpr_matern_ebu_dr.csv
results_gpr_matern_ebu_only.csv
results_qr_normal.csv
results_qr_dr.csv
results_qr_ebu_dr.csv
results_qr_ebu_only.csv
results_bnn_normal.csv
results_bnn_dr.csv
results_bnn_ebu_dr.csv
results_bnn_ebu_only.csv
```

Classical baseline rows keep the existing per-problem `exp1_results.csv` form.
At startup, primary rows found in an old mixed, per-problem, or per-category
CSV are migrated to the appropriate surrogate/category file.
Paired dataset archives are stored under `results/npz/`. Surrogate models are
not persisted as PKL files: each primary surrogate family trains one model per
objective, uses it for normal/DR/EBU-DR/EBU-only and all requested optimizer seeds in
that offline-data cell, and releases it after the shared group has been
appended and flushed to CSV. AutoGluon uses
temporary model directories that are explicitly removed immediately after the
CSV write. At startup, obsolete
`surrogate_*.pkl` files and the legacy `AutogluonModels/` directory are removed.
After each shared primary group or baseline method group, every worker runs
Python garbage collection and clears the PyTorch CUDA cache when CUDA is
already in use.
After every complete, error-free main run, the runner automatically regenerates
all five summary CSV files from the accumulated raw result CSV files.
At startup, legacy `results/exp*_results.csv` rows missing from the new CSV
directory are copied into `results/csv/` without duplicating successful runs.
The resume plan skips only experiment keys that already have a successful CSV
row. Failed rows are automatically retried by `--resume`, matching the DL/MOBO
and generative runners. Dataset NPZ files are reused; models needed by
incomplete groups are retrained.
A successful unique key is `(problem, method, training_size, lhs_seed, opt_seed)`.
The legacy `--retry-failed` flag remains accepted for command-line
compatibility but is no longer necessary. Resume skips successful keys with
compatible HV and IGD+ references.
Top-level Prob-RVEA and Prob-MOEA/D errors are isolated to their method group:
failed rows, including the traceback, are written to the corresponding problem
CSV and the worker continues with the next method.
HV and IGD+ share the same min-max transform derived only from the offline
training objectives. HV uses `1.1` for each normalized objective, as in
QI-distortion. IGD+ uses the QI-distortion benchmark fronts where available and an
offline non-dominated front otherwise. The paper itself
reports HV only; IGD+ is an additional normalized metric in this repository.

All methods use the shared final-candidate evaluator after optimization or
generation. The evaluator scores aligned, finite and feasible candidate rows.
The primary methods report `HVreal`, `IGDplus`, and `MSEsur_real` on the final
candidates. They skip the independent test-set prediction pass. PCD reports
only true-objective indicators. All official runners use the
positive RE22 search bound. DL/MOBO and generative RE22 rows use the revised
protocol identifier so older runs with a zero lower bound are rescheduled.

The primary entry exposes four categories: `normal`, `dr`, `ebu_dr`, and `ebu_only`. All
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
`ebu_dr_params.csv` records `m`, `tau2`, `c`, `slope`, `s2max`, and `signal`
for every objective.

EBU-only uses exactly the same adjustment and cached OOF parameters, but its
optimization objective vector contains only the adjusted values. Sorting,
crowding, and mating dominance all operate on this single view; no raw/adjusted
concatenation is used. The raw surrogate values are retained separately for
`MSEsur_real`. HV and IGD+ use the true objectives at the returned decisions.
Sample sizes, offline/optimization
seeds, initial population, and evaluation budget match the other categories.
EBU-only has its own protocol suffix and CSVs, leaving existing resume keys
unchanged. To run only the four added methods against the existing results:

```bash
.venv/bin/python experiments/run_primary_methods.py \
  --methods "GPR-RBF + NSGA-II + EBU-only,GPR-Matern + NSGA-II + EBU-only,QR + NSGA-II + EBU-only,BNN + NSGA-II + EBU-only" \
  --max-workers 72 --resume
```

Use `analysis_dr.py --controls normal,dr,ebu_only` to compare EBU-DR against
all three ablations after collecting the new results.

`EBU-only-ori-sorting` uses the adjusted objectives for non-dominated
sorting and the raw predictions for crowding and mating, as in EBU-DR.
Select it explicitly with `--methods`. To compare both methods using one
surrogate fit per offline dataset, run them together with `--paired-resume`:

```bash
.venv/bin/python experiments/run_primary_methods.py \
  --methods "GPR-Matern + NSGA-II + EBU-DR,GPR-Matern + NSGA-II + EBU-only-ori-sorting" \
  --output-dir output/ebu_sorting_ablation --paired-resume
```

The new CSV is `csv/results_gpr_matern_ebu_only_sort.csv` under the selected
output directory. Use `analysis_dr.py --controls ebu_only_sort` on that directory
for the paired comparison.

The current EBU-DR v2 estimator uses the positive-part James-Stein correction
and fold-centered moments with `N - K` degrees of freedom. The shared
rank-and-crowding protocol is also versioned as v2. Results produced before
these versions are not resumed; once a current replacement row is written for
the same experiment identity, the superseded raw CSV row is removed. Thus the
normal, DR, and EBU-DR categories must all be regenerated under the current
protocol before making a combined comparison.

After the three primary categories finish, create the paired per-cell Cliff's
delta table and aggregate one-sided Wilcoxon table with:

```bash
.venv/bin/python experiments/analysis_dr.py \
  --results-dir output/primary_methods \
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

### Rebuttal controls (X02–X04)

Select problems after reviewing the completed primary results. This example
prints the plan for two representative problems. Remove `--dry-run` to execute it.

```bash
.venv/bin/python experiments/run_rebuttal_controls.py \
  --problems zdt1,dtlz2 --families gpr_matern,qr \
  --train-sizes 50,1000 --beta 1 --shuffle-seeds 1,2,3 \
  --output-dir output/rebuttal_controls --dry-run
```

Run the new controls with `bash rebuttal/server_experiments.sh combined all`
or replace `all` with a single surrogate family. This mode uses `--new-only`
and reads the problems, offline sample sizes, both seed grids, and optimization
budget from the original official-pool configuration. It searches with
EBU-only-ori-sorting, the uncertainty penalty, and the three shuffle
replicates. Use the existing primary CSVs for Normal, DR, EBU-DR, and the
original EBU-only. Historical performance comparisons match data subset,
both seeds, budget, and metric references. The new variants share a fit
within their group. Historical rows carry their own recorded fit IDs.

The combined run saves OOF predictions, standard deviations, targets,
and fold IDs under `ebu_dr_cache/`. `oof_diagnostics.csv` reports pooled,
within-fold, and leave-one-fold-out calibration. `fit_profile.csv` records
final fitting, BNN model selection, cold EBU calibration, and process and
child RSS high-water marks. The search rows record surrogate evaluation and
non-dominated sorting time separately from the total optimization time.
The diagnostic tables also evaluate the duplicated raw view on the same pools.
Copy the complete combined-run directory when collecting these results.

Normal, fixed-quantile DR, EBU-DR, the uncertainty penalty, and each shuffle
replicate share one fitted surrogate per problem, sample size, and offline seed.
Each optimization seed starts from the same population and uses the official
100-generation, 100-individual budget by default. The penalty ranks on
`F_sur + beta * s`. The shuffle permutes entire rows of the EBU-adjusted view
before concatenating with the original view at each survival step. Both
controls use the original objectives for crowding and mating dominance. Set
`beta` and the shuffle seeds before inspecting the controls' results.

Combined mode follows the primary layout and writes one search CSV per method
to `output/rebuttal_primary_methods/csv/results_<family>_<variant>.csv`.
Each file contains all problems and sample sizes for its method. Separate
jobs of the same family can run disjoint problem lists against the same
directory. The coordinator locks the CSVs only while reading or writing.
Concurrent jobs are prevented from running the same family's problem twice.
Search and diagnostic CSVs grow as each group finishes. Jobs keep diagnostics,
candidates, calibration archives, logs and a manifest under
`output/rebuttal_primary_methods/runs/`. Problem subsets use distinct run
directories by default. `--output-dir` overrides the run directory. The
`run_output_dir` column identifies the base directory for `candidate_file`.
On resume, the runner checks the per-method search CSVs for one successful row
per expected optimization seed and a shared fit. Rows outside the job's
plan are preserved. It recovers interrupted writes from staging and
imports completed records from the run's old `csv/`, root, or per-group files.
P0 mode records its indicators and paired differences against EBU-DR in
`results.csv`, where positive differences favor EBU-DR.
`dominance_diagnostics.csv` evaluates each view on common pre-survival
populations at the first, middle, and last generations. The combined mode
captures them from EBU-only-ori-sorting and the first shuffled control, then
replays the raw and hybrid ranking views on those pools. True objectives are
queried after the searches. Front counts use the recorded population and
dominance counts use candidates with valid true objectives.
The shuffle preserves the distribution of the second view within each pool.
Use the front sizes and edge counts to assess any differences in selection
pressure. For summaries, average shuffle replicates within each paired
optimization seed.

Use `bash rebuttal/server_experiments.sh combined gpr_rbf --max-workers 15`
to run independent groups in parallel. The runner uses `--max-workers` as its
worker budget and limits concurrent QR groups by available memory. CUDA
BNN uses one group on the default device. The terminal uses the primary
runner's `[progress]` format, and detailed group output goes to `logs/`.
After fitting and EBU calibration, GPR-RBF, GPR-Matern, QR, and CPU BNN
optimizer processes inherit the fitted predictors and run individual
variant/seed searches in parallel. QR divides the CPU budget across active
groups and uses up to eight CPUs per AutoGluon fit, including EBU folds.
GPR-RBF, GPR-Matern, and CPU BNN share the CPU budget across fitting
and optimization. Each group uses at most 50 optimizer workers.
The group log and `fit_profile.csv` record the actual search worker count.
Platforms without `fork` use sequential optimization.
Resuming with a different worker count reuses completed
groups in the same output directory. Use distinct output directories for
separate server jobs. The combined mode logs failed cells in `failed_cells.csv`.
Use `--problems` with a comma-separated list for a separate subset experiment.
Keep the problem list unchanged when resuming an existing run.

## Official Off-MOO training-pool mode

`config_official_pool.yaml` enables the independent small-data mode. The
default `config.yaml` uses the existing LHS protocol. When calling `run_all.py`
directly, these configs write to `output/standalone/official_pool/` and
`output/standalone/lhs/`, respectively.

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
which is configured separately as `pop_size=100`. Every surrogate and baseline
fits all N selected rows.
Optimization-seeded initial
populations are also drawn from the complete selected N rows. When N=50 and
`pop_size=100`, the deterministic draw uses replacement and preserves all 100
initial-population entries. The complete
official test pool is used only for prediction-reliability evaluation. For VLMOP3
and MO-Portfolio, IGD+ uses the fixed non-dominated front of the
official training pool for evaluation only; it is not used by training,
surrogate normalization, uncertainty construction, or optimization. Offline/model
seed and optimization seed are recorded separately, and optimization-seeded
initial populations are shared across methods.

In official-pool mode, NSGA-II, Prob-RVEA, Prob-MOEA/D, TGPR-MO, and
DDMOEA-GAN all use the configured `n_gen` with the same convention: the initial
population is generation 1, followed by `n_gen - 1` offspring generations.
Prob-RVEA and TGPR-MO keep APD-selected solutions and deterministically fill
empty reference-vector slots by Pareto rank and crowding so the live population
remains exactly `pop_size`. Prob-MOEA/D uses exactly `pop_size` deterministic
reference directions and a rebuilt matching neighborhood matrix. With the
default `n_gen=100` and `pop_size=100`, every method is checked for exactly
10,000 surrogate evaluations. Raw result rows record both counters. Legacy LHS mode
retains the original 10,000-FE termination for the DESDEO baselines.
All pymoo-based primary optimizers and DDMOEA-GAN use polynomial mutation with
individual probability `1.0`, per-variable probability `1 / n_var`, and
`eta=20`. This explicit split is required by pymoo 0.6; its `prob` argument is
the individual-level probability, while `prob_var` is the variable-level
probability. A method-specific protocol suffix prevents resume from reusing
rows produced by the earlier, weaker `prob=1 / n_var` interpretation. TGPR-MO,
Prob-RVEA, and Prob-MOEA/D are unaffected and retain their existing resume keys.
`protocol_version` is part of every resume/result key, so unversioned results
and results from the older uncertainty protocol are rerun instead of mixed.
Configured `n_gen` and `pop_size` are also part of that identity, so CLI budget
overrides cannot accidentally reuse results from another optimizer budget.

DDMOEA-GAN trains its stochastic WGAN and surrogate pool once per offline
dataset using `model_seed = offline_seed`. Its optimizer still uses the
critic-adjusted fitness internally, but final MSE/HV/IGD+ are evaluated from
the surrogate ensemble predictions at the final candidates, not from that
internal selection score. Two- and three-objective tasks use the corresponding
dynamic generator/discriminator dimensions. The GAN follows the paper's
one-hidden-layer architecture and uses a `D`-dimensional noise vector. The
`ddmoea_gan` section of `config.yaml` exposes the small-data adaptations:

- `poly_ridge: false` restores the paper's second-order ordinary least squares;
  the enabled RidgeCV variant searches `1e-3` through `1e2`, avoiding an
  effectively unregularized `1e-6` choice on small underdetermined fits;
- `rbf_width: paper` restores `sigma=1`, while `mean_distance` estimates the
  width from the fitted centers;
- `rbf_center_cap: none` restores `D` centers, while `half_train` caps them at
  half of the current RBFN training set;
- `accumulate_synthetic: false` uses the bagging interpretation of Algorithm 1;
  `true` reproduces its literal cumulative `Ds` update;
- `score_norm: sigmoid` restores the previous mapping, while `data_minmax`
  scales scores by the real offline data's 5th and 95th percentiles.

The paper's RBFN intercept is fitted explicitly. When an offline subset is
smaller than the NSGA-II population, repeated initializer rows are retained by
disabling pymoo duplicate elimination for that run; this preserves the exact
`population_size * n_gen` surrogate-evaluation budget. For Eq. (10), the
affine origin is placed one observed objective span below the observed minimum.
Applying the confidence multiplier in that positive coordinate system keeps
higher confidence as a reward when objective minima are nonzero or negative,
including predictions below a positive observed minimum that remain above the
lower affine origin.

Run the appendix diagnostic with the paper's full epoch counts:

```bash
python experiments/baseline/diagnose_ddmoea_gan.py
```

For a fast pipeline check, add `--gan-epochs 2 --neural-epochs 2`. The CSV
reports paper-literal versus small-data RBF activation, polynomial prediction
ranges, critic separation, and `MSEpre`, together with the
MultipleModels-Vallina `MSEpre` reference.

HV and IGD+ normalization in official-pool mode uses fixed evaluation-only
bounds from the complete official training pool, making values comparable
across sample sizes, offline seeds, and methods. Those bounds are never used for
surrogate fitting or optimization normalization.

The formal suite reports IGD+ for 29 tasks. All runners load the same 27 bundled
QI-distortion fronts, each with its SHA-256 recorded in `igdplus_reference_source`.
VLMOP3 and MO-Portfolio retain their official-pool references. The prior and
current point sets are identical on 15 tasks. Historical IGD+ needs rescoring on
ZDT3, OmniTest, VLMOP1, DTLZ5–7, RE31–35, and RE37. Historical HV using the
paper's per-task reference needs rescoring under the fixed normalized reference.
Resume schedules rows with outdated references unless they have been rescored.
Summaries omit each outdated metric and rank HV and IGD+ using shared seed pairs.

Run this from the repository root on the server where the candidate NPZ files
are saved. The script creates `output/` at the repository root and writes one
CSV per primary surrogate family or baseline method. Each row retains its
original `method` label. By default, the script checks the archived `results/`
directories, then the legacy experiment directories, then the new formal run
directories under `output/`. To select a new run explicitly, pass
`--results-dir output/primary_methods` or `--results-dir output/baselines`.

```bash
python scripts/rescore_igd_plus.py
```

For a different server layout, pass `--results-dir` and `--candidates-dir`.
Both options can be repeated for separate input roots. Each results directory
can contain run CSVs directly, under `csv/`, or in the archive layout above.

```bash
python scripts/rescore_igd_plus.py --results-dir /path/to/results --candidates-dir /path/to/candidates
```

Use `--max-workers 60` to rescore candidates in parallel on a node with enough
allocated CPU cores. The parent process writes to the CSVs every 100 rescored
rows and flushes the final partial batch. Rerun the same command to continue
from the last committed batch. Keep the input CSVs and output checkpoint
unchanged while a rescore is in progress. An older output without a checkpoint
needs a different output path.

The script verifies each candidate archive against the recorded `HVreal`,
bounds, and reference point. For the exported `HVreal`, `IGDplus`, and
`MSEsur_real`, it uses the same `candidate_metric_context` and
`evaluate_final_candidates` functions as the formal primary runs. It derives
normalization bounds from the complete official training pool and exports
those bounds. The official-pool non-dominated front is used where the QI
benchmark front is unavailable. `MSEsur_real` is NaN when the archive has only
true objectives. Exports started under the old evaluation settings need a
new output path when rescored with this version.
If validation fails, completed batches remain available for resume. The
explicit `OLD.csv RESCORED.csv` invocation is available for a single output CSV.

To rescore the four traditional baselines from a QI-distortion server archive,
pass its candidate directory to the same script.

```bash
python scripts/rescore_igd_plus.py \
  --qi-solutions-dir /path/to/2026_QI_distortion/output/opt_solutions/main_experiment \
  --output-dir "$PWD/output/rescore_qi_baselines" \
  --max-workers 20
```

The main archive supplies `N=100`. Repeat `--qi-solutions-dir` with its sibling
`dataset_size_sensitivity` directory to include `N=50,200,400,1000`. Use a
separate output directory when changing the archive selection. Keep the QI
project code, exported run tables, indexed candidate files, and
`solution_index.sqlite3` in the original layout. The script uses the QI block
IDs to read `f_true_*` and `f_pred_*`, then applies the shared evaluation and
100-row checkpoint logic. The output identifies the original QI protocol.

For primary ablation runs, `run_primary_methods.py --paired-resume` requires all
requested methods and optimization seeds for each family and offline-data cell
to share one `surrogate_fit_id`. A partial or mixed cell is scheduled together.
