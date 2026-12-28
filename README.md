# Offline Data-Driven Multi-Objective Optimization

This repository contains experiments for offline data-driven multi-objective
optimization (MOO), using the task and metric settings in
`paper/xue24b.pdf`.

## Repository Layout

```text
experiments/           Experiment entries, configurations, baselines, and result summaries
external/offline-moo/  Off-MOO-Bench source (git submodule)
output/                Results, final solutions, logs, and summaries of the runs (not tracked)
src/                   Shared data loading, model, optimization, and metric code
```

## Repository-local environment

The project is self-contained and must not be run from another repository's
virtual environment. Python 3.11 and packages for the 26 active experiment methods,
plus the three hidden implementations, are defined by the root
`requirements.txt`. Set up the repository-owned `.venv`
from the repository root:

```bash
python3.11 scripts/setup_environment.py
```

The setup script initializes the pinned `external/offline-moo` submodule,
creates `.venv`, installs the unified dependency set, and validates it. It does
not read code, packages, configuration, or data from sibling projects.

Check an existing environment without starting experiments, one experiment
group at a time:

```bash
.venv/bin/python experiments/run_primary_methods.py --check-environment
.venv/bin/python experiments/run_baselines.py --check-environment
```

Real unified runs reject any interpreter other than this repository's `.venv`.
The dependency-free `--list-methods` command remains available before setup;
after setup, `--dry-run` also routes every child runner through the local
environment.

## Benchmark Problem Protocol

The configured suite contains:

- two-objective ZDT1/2/3/4/6 and OmniTest;
- VLMOP1/2 and three-objective VLMOP3;
- three-objective DTLZ1-7;
- RE21-25, RE31-37, and MO-Portfolio. Molecule remains supported but is
  temporarily excluded from default runs and can be selected explicitly.

Every problem uses the implementation in `external/offline-moo`, for every
method. This includes ZDT, DTLZ, and OmniTest, which used pymoo's classes
before; the two implementations have the same bounds and their objective
values differ by rounding only.

The true problem object is built through:

```python
from off_moo_bench.problem import get_problem
problem = get_problem("re21")
```

The corresponding source classes are in:

```text
external/offline-moo/off_moo_bench/problem/synthetic_func.py
```

These functions are explicit engineering-design benchmark formulas in the source code. In the offline optimization protocol, they are treated as black-box oracles: they are used to generate offline samples and to evaluate final solutions, but the optimizer itself uses only surrogate predictions.

### Offline Data

The two experiment entries take their offline data from the official
Off-MOO-Bench datasets (`dataset_source: official_pool`, the default). The
loader calls `off_moo_bench.make(task_name)` and copies the training and test
pools of the task as they are, for RE21:

```text
off_moo_bench/data/re21/re21-x-0.npy
off_moo_bench/data/re21/re21-y-0.npy
off_moo_bench/data/re21/re21-test-x-0.npy
off_moo_bench/data/re21/re21-test-y-0.npy
```

No quality or percentile filter is applied. For each problem and offline seed
one permutation of the training pool is drawn, and the offline dataset of size
`N` is its first `N` rows, so the datasets of the five sizes are nested. The
test pool is used for evaluation only. This is implemented in:

```text
src/official_pool.py
```

The settings are in:

```text
experiments/config_official_pool.yaml
```

The training-size study uses sample sizes `50, 100, 200, 400, 1000`,
offline-data seeds `1..10`, and optimization seeds `1..10`.

The earlier protocol generates the offline data at runtime instead: it samples
the designs by Latin hypercube sampling and evaluates them with the problem
(`src/data.py`). `experiments/config.yaml` selects it when
`experiments/run_all.py` is called directly, and its results go to
`output/lhs/`. It covers the methods of that runner on the continuous
problems; the Off-MOO and generative baselines, D(best) and the discrete
problems need the official pools.

### True Evaluation

After surrogate optimization finishes, final candidate solutions are evaluated twice:

```python
obj = benchmark_problem_GPR.evaluate(solution, return_values_of=["F"])
f_real = problem.evaluate(solution, return_values_of=["F"])
```

- `obj`: surrogate-predicted objective values.
- `f_real`: true objective values from the offline-moo benchmark problem.

Metrics are then computed as:

- `MSEpre`: MSE of the surrogate on the test pool of the task, recorded for
  every method that has a surrogate.
- `MSEsur_real`: MSE between `obj` and `f_real`. Both belong to the same
  designs: the surrogate predicts at the designs that are evaluated, after the
  clipping described below. The error is taken over the solutions with a
  finite prediction.
- `HVreal`: hypervolume of the true objectives of all returned solutions (the
  100th percentile of Off-MOO-Bench).
- `HVreal_75th`, `HVreal_50th`: hypervolume of what is left after the best 25%
  and the best 50% of the returned solutions are removed.

### Metric Protocol

The evaluation follows Off-MOO-Bench. Objective values are min-max normalized
with the bounds of the official training and test objectives of the task, which
are the same for every N, seed, and method:

```text
y_norm = (y - y_min) / (y_max - y_min)
```

The HV reference point is the nadir point of the task, normalized in the same
way and multiplied by 2.2. The nadir point is the one the upstream problem
returns from `get_nadir_point()`. `src/problem_specs.py` lists the values and
the data loader checks them against the upstream task. The normalized nadir
point is not exactly one on every task, so the reference point differs between
tasks: 2.2 per objective on most of them, about (0.56, 0.59) on VLMOP1.

Before the true evaluation, the returned designs of a continuous task are
clipped to the problem bounds `[xl, xu]`, as `Task.predict` of Off-MOO-Bench
does since upstream commit `64773b5` (`src.metrics.clip_continuous_designs`;
the submodule is pinned before that commit). The designs of the discrete tasks
are evaluated as they are, as upstream does. Objective values are not clipped.

A returned solution is left out of the hypervolume exactly when the upstream
experiment scripts leave it out (their `visible_masks`): when its design or its
true objective vector holds a NaN or an infinity. Nothing else removes a
solution, so the hypervolume does not depend on the predictions of the
surrogate.

For the 75th and 50th percentile, the best solutions are chosen with the
NSGA-II selection: whole non-dominated fronts in order, then the largest
crowding distances in the last front. The number of removed solutions is
rounded down. The selection is the upstream code itself:
`src/off_moo_selection.py` holds `get_quantile_solutions` and the functions it
calls, copied from `utils.py` of lamda-bbo/offline-moo at commit `64773b5`.
The submodule is pinned before the upstream fix of this selection (`03c0867`),
so the functions are copied instead of imported. The crowding distance is
computed in single precision with PyTorch, as upstream does, here always on
the CPU.

`D(best)` is the reference entry of Off-MOO-Bench: the best solutions that are
already in the offline data. `experiments/d_best.py` applies the same selection
to the N offline samples a method is trained on, keeps as many solutions as a
method returns (`pop_size`), and scores their stored objective values.
Off-MOO-Bench computes one hypervolume for D(best) and enters it at the 100th,
75th and 50th percentile (`process_results.py`), so `HVreal`, `HVreal_75th` and
`HVreal_50th` of a D(best) row are the same value.
`run_baselines.py` writes it to `results/results_d_best.csv`, with one row per
optimization seed so that the summary ranks it next to the methods. D(best) has
no surrogate, so it has no MSE.

The column `HVreal_reevaluated` of a D(best) row is the hypervolume of the
same designs after the objective function of the task has evaluated them, as
it evaluates the solutions of every method; `reevaluated_solution_count` is
the number of designs that entered it. The stored objective values of the
MO-NAS tasks differ from what the objective function returns for the same
designs, so on those tasks `HVreal` of D(best) and `HVreal` of a method are
not measured on the same values. Off-MOO-Bench reports the stored values
only; the summary therefore ranks D(best) by `HVreal` and lists the mean and
standard deviation of `HVreal_reevaluated` without ranking it. If the
re-evaluation fails, the row keeps its stored-value result, the column stays
empty and `error_message` holds the reason.

Every method that searches in generations also records these metrics for the
populations of generations 1, 10, 20, ..., `n_gen` in the JSON column
`generation_metrics`: the primary methods, TGPR-MO, DDMOEA-GAN, Prob-RVEA,
Prob-MOEA/D and the neural baselines. Generation 1 is the initial population.
The populations are scored after the run, outside the measured runtimes. The
summary writes their means to `summary/csv/generation_curves.csv` for plotting.
MOBO-Vallina, PCD, ParetoFlow and D(best) have no such generations and record
the final solutions only.

Every successful run saves its final solutions (`X`, `F_real` and, where a
surrogate exists, `F_surrogate`) under `candidates/<method>/`.

### Uncertainty Protocol

The primary methods are grouped as `normal`, `dr`, and `ebu_dr`. DR uses the
configured one-sided quantile (0.90 by default). GPR
predictions use latent function variance only (`include_likelihood=False`), so
fitted likelihood noise is not counted as epistemic uncertainty. Gaussian q80,
q90, and q95 candidates use `mean + z_q * epistemic_std`, with weights 0.8416,
1.2816, and 1.6449 respectively. BNN standard deviations and quantiles are
computed from posterior function-mean samples, excluding observation noise. QR
uses the model's native q80/q90/q95 directly; crossed quantiles are not reflected
or converted into heuristic upper bounds. No empirical coverage adjustment is
applied. EBU-DR estimates its objective-wise shrinkage parameters from
deterministic five-fold out-of-fold predictions on the selected N rows. Its
cache key includes the problem, surrogate family, dataset source, N, offline
seed, selected-row hash, protocol, and EBU-DR configuration, so the
50/100/200/400/1000 experiments cannot reuse parameters from another dataset
size or subset. The cache is `ebu_dr_cache/` in the output directory.

The categories share one final surrogate per offline-data cell.

The GPR, QR, and BNN methods train one final surrogate per objective using
100% of the selected offline dataset. BNN first uses deterministic five-fold
cross-validation, checking validation posterior-mean MSE every 100 SVI steps,
and selects the per-objective median of the five best step counts. A separate
fixed-budget five-fold pass produces the honest out-of-fold predictions used
by EBU-DR; the final BNN is retrained on all selected rows for the chosen
number of steps and is shared by normal, DR, and EBU-DR. The independent test
set is used only to report prediction error. AutoGluon QR fits use up to eight
CPUs and zero GPUs, including the EBU-DR out-of-fold fits. On Linux,
`--max-workers` is the QR total CPU budget. The primary runner
uses the visible SLURM/cgroup memory allocation to choose one or two resident
QR groups conservatively, then assigns up to 40 one-CPU optimization children
to each group. The final predictors are inherited through copy-on-write, so
normal, DR, EBU-DR, and their optimization seeds run concurrently without
retraining the QR surrogate. Each outer QR process exits after one offline-data
cell so native-library memory is fully reclaimed. Manual QR worker flags remain
available as expert overrides.

An independent Off-MOO-Bench training-pool small-data mode is configured in
`experiments/config_official_pool.yaml`. It leaves the default LHS mode unchanged,
uses nested random prefixes for sample sizes 50/100/200/400/1000, and caches
the shared subset indices under `experiments/data_subsets/`. Here N is the selected
offline-dataset cardinality, while the optimizer population size is separately
fixed at 100. The Off-MOO neural baselines split all N selected rows
into 90% training and 10% validation without pruning.
Every population-based optimizer starts from the Off-MOO-Bench initial
population (`src/official_initialization.py`, which follows upstream
`Solver._get_sampling` with `pop_init_method="nds"`): the selected N rows in
non-dominated-sorting order, cut to `pop_size`. When N=50 and `pop_size=100`,
the 50 missing rows are rows of upstream's Latin hypercube function, mapped to
the problem bounds and seeded by the optimization seed. Those rows are real
numbers, so a discrete problem is filled with uniformly drawn valid designs
instead. The neural baselines search the logits of the MO-NAS and sequence
tasks; they start from the same designs, written as logits. The default
official-pool optimization seeds are 1..10, matching the
default LHS mode and remaining independently controlled from offline/model
seeds 1..10.

The official-pool configuration uses a common generation budget across
NSGA-II, Prob-RVEA, Prob-MOEA/D, TGPR-MO, and DDMOEA-GAN: generation 1 is the
initial population and the optimizer then executes `n_gen - 1` offspring
generations. Actual surrogate-evaluation counts are recorded separately because
Prob-RVEA and TGPR-MO deterministically fill empty APD reference-vector slots to
keep a live population of 100. Prob-MOEA/D likewise uses exactly 100 reference
directions and matching neighborhoods. Every official-pool run is checked for
100 generations, population size 100, and 10,000 surrogate evaluations.
Versioned result keys prevent resume from reusing results produced
under an older official-pool termination protocol; configured generation and
population budgets are included in the same identity.
The legacy LHS DESDEO termination remains unchanged at 10,000 counted surrogate
evaluations.

For `RE22`-`RE25`, the second objective in the offline-moo implementation is the sum of constraint violations, not a separate physical performance objective.

## Running Benchmark Experiments

The experiments run from the two entries in `experiments/`. Under the
official-pool protocol the problems, seeds, sample sizes, population size and
generations of every method are set in one file,
`experiments/config_official_pool.yaml`.
`experiments/DL_MOBO_baseline/config.yaml` and
`experiments/generative_baseline/config.yaml` hold the settings of the
Off-MOO and the generative baselines themselves and nothing else; a shared
setting that one of them repeats is an error. The options `--problems`,
`--training-sizes`, `--offline-seeds`, `--optimization-seeds`, `--n-gen` and
`--pop-size` of an entry apply to every method it runs; `--pop-size` is also
the number of designs that a generative run submits.

The active suite is split into two fixed experiment entries. The primary
entry runs six methods by default: `normal` and `dr` with GPR-RBF, GPR-Matern
and QR. EBU-DR (`ebu_dr`) and every BNN
method are registered but not part of the default run; select them with
`--methods`, for example `--methods "GPR-RBF + NSGA-II + EBU-DR"` or
`--methods "BNN + NSGA-II,BNN + NSGA-II + DR"`.
The baseline entry runs TGPR-MO, DDMOEA-GAN, Prob-RVEA, Prob-MOEA/D, six
Off-MOO neural baselines (End2End-Vallina, MultiHead-Vallina,
MultipleModels-Vallina, MultipleModels-COM, MultipleModels-IOM,
MultipleModels-RoMA), MOBO-Vallina, PCD, and ParetoFlow. The default
run also scores D(best). Six more Off-MOO baselines are registered but not
part of the default run: End2End-GradNorm, End2End-PcGrad, MultiHead-GradNorm,
MultiHead-PcGrad, MultipleModels-ICT and MultipleModels-TriMentoring; select
them with `--methods`.
See the [neural and MOBO protocols](experiments/DL_MOBO_baseline/README.md).

```bash
python3 experiments/run_primary_methods.py --list-methods
python3 experiments/run_baselines.py --list-methods
.venv/bin/python experiments/run_primary_methods.py --resume
.venv/bin/python experiments/run_baselines.py --resume
```

Each entry runs all 56 problems by default: the 29 problems listed in
`experiments/config_official_pool.yaml` and the 27 discrete Off-MOO-Bench
tasks. Use `--problems` for a subset.

Each fixed entry accepts `--methods` only for a subset of its own group. The
internal dispatcher rejects requests that mix primary methods and baselines.
Both entries write to `output/` at the repository root by default and use the
shared official-pool subset cache. Pass `--output-dir` to choose a different
directory. One output directory holds:

```text
results/results_<method>.csv        one row per run, one file per method
candidates/<method>/*.npz           final solutions of every successful run
logs/*.log                          worker logs
summary/                            tables and figures of the summary script
ebu_dr_cache/                       EBU-DR calibration cache (when EBU-DR runs)
experiment_manifest.json            settings of the primary entry
experiment_manifest_baselines.json  settings of the classical baselines
```

The dispatcher uses the official-pool protocol by default and routes methods
to the main, Off-MOO DL/MOBO, or generative runner without duplicating algorithm
implementations. Use `--methods` to select any comma-separated subset.

The XGBoost, Weighted Ensemble, and TabPFN surrogate implementations remain in
`src/models.py`, but they are hidden experimental code. They are excluded from
both unified experiment entries and cannot be enabled there with `--methods`.

Run only the main registry's default LHS plan from the repository root:

```bash
python experiments/run_all.py --dry-run
python experiments/run_all.py --resume
```

Use `experiments/config_official_pool.yaml` for the official-pool protocol.

Raw results and worker logs are written under the configured output directory:

```text
output/lhs/results/results_*.csv
output/lhs/logs/*.log
```

## Notes

- RE problems are real-world engineering design benchmarks with explicit
  analytical oracles.
- In benchmark experiments, the optimizer should not directly use the true oracle during optimization; the oracle is reserved for offline data generation and final evaluation.
- Molecule uses the scientific-design code and assets bundled by the upstream
  offline-moo project. Its RDKit and Chemprop runtime dependencies are pinned
  in this repository's `requirements.txt` and checked before real runs. The
  upstream decoder runs on CUDA only, so Molecule needs an NVIDIA GPU. Its two
  property models were saved with scikit-learn 0.21, and
  `src/offline_moo_adapter.py` converts them on load for the pinned release.
  Confirm the oracle on the target machine with
  `experiments/discrete_benchmark/check_oracles.py --problems molecule`.
- XGBoost, Weighted Ensemble L2, and TabPFN are intentionally excluded from
  both unified experiment entries.
