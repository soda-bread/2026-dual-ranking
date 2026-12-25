# Offline Data-Driven Multi-Objective Optimization

This repository contains experiments for offline data-driven multi-objective
optimization (MOO), using the task and metric settings in
`paper/xue24b.pdf`.

## Repository Layout

```text
experiments/           Original notebooks and shared recording utilities
external/offline-moo/  Vendored offline-moo benchmark source
results/               Benchmark result txt/csv files
src/                   Shared data generation, model, optimization, and metric code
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

RE, VLMOP, MO-Portfolio, and Molecule use the implementations in
`external/offline-moo`; ZDT, DTLZ, and OmniTest use pymoo.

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

### Offline Data Generation

The current experiment code does not load the official offline-moo `.npy` datasets for `re21`-`re25`. Instead, it generates offline data at runtime:

```python
X_train = sampling(problem, sample_size, seed=train_seed).get("X")
y_train = problem.evaluate(X_train, return_values_of=["F"])
```

This is implemented in:

```text
src/data.py
```

Current default settings are in:

```text
experiments/config.yaml
```

The training-size study uses sample sizes `50, 100, 200, 400, 1000`,
offline-data seeds `1..10`, and optimization seeds `1..10`.

The original offline-moo benchmark registers `RE21-Exact-v0` etc. with precomputed dataset shards such as:

```text
off_moo_bench/data/re21/re21-x-0.npy
off_moo_bench/data/re21/re21-y-0.npy
off_moo_bench/data/re21/re21-test-x-0.npy
off_moo_bench/data/re21/re21-test-y-0.npy
```

The default experiment scripts still use the existing LHS path. The independent
small-data configuration described below loads these official training and test
pools without quality/percentile filtering.

### True Evaluation

After surrogate optimization finishes, final candidate solutions are evaluated twice:

```python
obj = benchmark_problem_GPR.evaluate(solution, return_values_of=["F"])
f_real = problem.evaluate(solution, return_values_of=["F"])
```

- `obj`: surrogate-predicted objective values.
- `f_real`: true objective values from the offline-moo benchmark problem.

Metrics are then computed as:

- `MSEsur_real`: MSE between `obj` and `f_real`.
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
tasks: 2.2 per objective on most of them, about (0.56, 0.59) on VLMOP1. No
clipping is applied to final solutions.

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
`run_baselines.py` writes it to `results_d_best.csv`, with one row per
optimization seed so that the summary ranks it next to the methods. D(best) has
no surrogate, so it has no MSE.

Primary runs also record these metrics for the populations of generations 1,
10, 20, ..., `n_gen` in the JSON column `generation_metrics`. Generation 1 is
the initial population. The populations are scored after the run, outside the
measured optimization time. The summary writes their means to
`csv/generation_curves.csv` for plotting.

### Uncertainty Protocol

The primary methods are grouped as `normal`, `dr`, `ebu_dr`, and `ebu_only`. DR uses the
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
size or subset. Estimated parameters are also written to
`ebu_dr_params.csv`.

EBU-only is the single-view ablation: it uses the same EBU adjustment and OOF
parameters as EBU-DR, but optimizes only the adjusted objective vector, without
concatenating the original surrogate predictions. Non-dominated sorting,
crowding distance, and mating dominance all use that vector. Reported
`MSEsur_real` compares the original surrogate predictions with true objectives
at the returned decisions. HV uses true objectives.
All four categories share one final surrogate per offline-data cell and EBU-DR
and EBU-only share the calibration cache. Existing categories' protocol keys
are unchanged; adding EBU-only does not invalidate their completed results.

The GPR, QR, and BNN methods train one final surrogate per objective using
100% of the selected offline dataset. BNN first uses deterministic five-fold
cross-validation, checking validation posterior-mean MSE every 100 SVI steps,
and selects the per-objective median of the five best step counts. A separate
fixed-budget five-fold pass produces the honest out-of-fold predictions used
by EBU-DR; the final BNN is retrained on all selected rows for the chosen
number of steps and is shared by normal, DR, EBU-DR, and EBU-only. The independent test
set is used only to report prediction error. AutoGluon QR fits use up to eight
CPUs and zero GPUs, including the EBU-DR out-of-fold fits. On Linux,
`--max-workers` is the QR total CPU budget. The primary runner
uses the visible SLURM/cgroup memory allocation to choose one or two resident
QR groups conservatively, then assigns up to 40 one-CPU optimization children
to each group. The final predictors are inherited through copy-on-write, so
normal, DR, EBU-DR, EBU-only, and their optimization seeds run concurrently without
retraining the QR surrogate. Each outer QR process exits after one offline-data
cell so native-library memory is fully reclaimed. Manual QR worker flags remain
available as expert overrides.

An independent Off-MOO-Bench training-pool small-data mode is configured in
`experiments/config_official_pool.yaml`. It leaves the default LHS mode unchanged,
uses nested random prefixes for sample sizes 50/100/200/400/1000, and caches
the shared subset indices under `experiments/data_subsets/`. Here N is the selected
offline-dataset cardinality, while the optimizer population size is separately
fixed at 100. The four Off-MOO neural baselines split all N selected rows
into 90% training and 10% validation without pruning.
Optimizer initial populations use the complete selected N rows. The default
official-pool optimization seeds are 1..10, matching the default LHS mode and
remaining independently controlled from offline/model seeds 1..10. When N=50
and `pop_size=100`, the seeded initializer samples selected rows with
replacement while preserving the configured 100-member initial population.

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

The benchmark notebooks are in `experiments/`. Edit `experiments/config.yaml`
to change problem names, seeds, population size, generations, or sample sizes.

The active suite is split into two fixed experiment entries. The primary
entry runs 16 GPR, QR, and BNN methods: four variants in each of `normal`,
`dr`, `ebu_dr`, and `ebu_only`.
The baseline entry runs TGPR-MO, DDMOEA-GAN, Prob-RVEA, Prob-MOEA/D, the four
Off-MOO neural baselines (End2End-Vallina, MultiHead-Vallina,
MultipleModels-Vallina, MultipleModels-COM), PCD, and ParetoFlow. The default
run also scores D(best). Use `--methods MOBO-Vallina` to select MOBO separately.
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
Their default outputs are under `output/primary_methods/` and
`output/baselines/` at the repository root. Both use the shared official-pool
subset cache. Pass `--output-dir` to choose a different result directory.

The dispatcher uses the official-pool protocol by default and routes methods
to the main, Off-MOO DL/MOBO, or generative runner without duplicating algorithm
implementations. Use `--methods` to select any comma-separated subset.

Main notebooks include:

```text
Exp1_GPR_RBF.ipynb
Exp2_GPR_Matern.ipynb
Exp3_Autogluon_QR.ipynb
Exp4_BNN.ipynb
Exp5_Prob_RVEA_2022.ipynb
Exp6_Prob_MOEAD_2022.ipynb
Exp7_TGPR_MO_2023.ipynb
Exp8_DDMOEA_GAN_2024.ipynb
```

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
output/standalone/lhs/csv/exp*_results.csv
output/standalone/lhs/logs/*.log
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
