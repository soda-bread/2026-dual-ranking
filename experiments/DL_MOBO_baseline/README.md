# Off-MOO DL and MOBO baselines

The default baseline entry runs four neural methods from
[Off-MOO-Bench](https://github.com/lamda-bbo/offline-moo).
The names retain the upstream spelling `Vallina`. The submodule is pinned to
`1f62a521a171b94ab90e73715a272931f42a1395`.

- `End2End-Vallina` predicts all objectives with one MLP.
- `MultiHead-Vallina` trains a shared feature extractor and one head per objective.
- `MultipleModels-Vallina` trains a separate MLP per objective.
- `MultipleModels-COM` trains a separate conservative model per objective.

The fifth method, [MOBO-Vallina](#mobo-vallina), is available by explicit
selection. This directory's `run.py` also supports all five methods directly.

## Neural training and search

`official_neural.py` uses the upstream networks, trainers and data loader.
All four neural methods receive the same N-row offline subset without pruning.
The loader's `val_ratio: 0.9` assigns `int(0.9 * N)` rows to training and the
remainder to validation. The two MultipleModels methods create a fresh split
per objective, following the upstream training loop. The joint models use
one split across objectives. Search uses the final epoch's weights.

The Vallina settings are 200 epochs, batch size 128 and Adam with an initial
learning rate of 0.001 and cosine annealing. MultiHead uses the first entry
of `neural.hidden_size` (2048) for both shared layers. The adapter passes
every objective index to `MultiHeadModel` in dataset order for both NSGA-II
and prediction error measurement.

NSGA-II starts from the offline rows in Pareto-front order and eliminates
duplicates. The default budget is 100 generations with a population of 100.
Continuous designs and logits use the min-max bounds of the official train
and test designs. Permutations stay in their original representation.
Training uses only the selected offline subset. The final HV calculation
uses the official train and test objective bounds and 2.2 times the
normalized nadir point.

### Where the search departs from the upstream code

The search follows upstream `MOEASolver` as `end2end/experiment.py` and
`multiple_models/experiment.py` call it: `[0, 1]` of the dataset min-max
envelope, pymoo's default operators on continuous designs and logits, order
crossover, inversion mutation and start-from-zero repair on permutations,
duplicate elimination, and a final population below 100 filled by repeating
rows. The departures:

- **Budget.** 100 generations with a population of 100; upstream runs 50
  generations with a population of 256.
- **Decoding of searched logits.** On the MO-NAS and sequence tasks upstream
  converts the searched logits with `to_integers`. `to_logits` writes `k`
  columns for a position with `k` classes, but `to_integers` reads `k - 1`
  columns per position, so from the second position on it reads columns of
  other positions. None of the 12,084 official C-10/MOP1 training designs is
  recovered by `to_logits` followed by `to_integers` (58% of the positions
  match). `aligned_to_integers` reads the columns that belong to each
  position. `search.keep_upstream_to_integers: true` calls upstream's
  function instead.
- **Model inputs on permutation tasks.** Upstream trains on the raw
  permutations (`normalize_xs: False`), but its surrogate problem passes every
  searched permutation through `denormalize_x` (min-max) and `normalize_x`
  (z-score) before the model. Here the model receives the permutation as it
  was trained.
- **Small data.** Upstream fills a population shortage with its `lhs`
  function, which returns real numbers. On permutation tasks the shortage is
  filled with random permutations.
- **Infeasible architectures.** A search over logits can return C-10/MOP1
  architectures that the benchmark rejects. The shared evaluator drops them
  before scoring, as upstream does. In a trial at `N = 50` with 5 training
  epochs, between 0 and 82 of the 100 returned architectures were feasible; a
  run without a feasible architecture is recorded as failed.
- **Portfolio repair.** As upstream, the repair acts on the normalized
  designs during the search. The returned designs are repaired once more in
  task coordinates, so that every submitted portfolio is valid.

To select MultiHead alone, use
`.venv/bin/python experiments/run_baselines.py --methods MultiHead-Vallina`.
Its results are written to `results_multihead_vallina.csv` in the selected
output directory.

## MultipleModels-COM

The COM adapter keeps the upstream model, optimizer, particle updates and
conservative loss. Setting `com.data_pruning: false` disables both the
top-20% filter and its fivefold loss multiplier. The official 90/10 split
applies to all N rows. At N = 50, each model trains on 45 rows and validates
on the other 5. All 50 rows remain available for search initialization.

## MOBO-Vallina

MOBO-Vallina is not part of the default baseline run. Select it with
`--methods MOBO-Vallina` on `run_baselines.py` or on this directory's
`run.py`. The reasons, found while aligning it with the upstream code:

- **Upstream normalizes the designs twice.** `mobo/experiment.py` min-max
  normalizes them, and `MOBOContinuous` normalizes the result again with the
  raw problem bounds. On a task whose bounds are not `[0, 1]`, every candidate
  is mapped outside the box and then clamped by `Task.predict`. On RE21 at
  `N=50`, all 100 submitted solutions were the upper corner `(3, 3, 3, 3)` of
  the box. ZDT1 and DTLZ2, whose bounds are `[0, 1]`, are not affected.
- **Upstream compares a raw reference point with normalized objectives.** The
  qNEHVI reference point is `1.1 * nadir` in raw objective units, while the
  objectives are min-max normalized.
- **Cost.** One run that selects 100 solutions took 1.6 minutes on RE21, 7
  minutes on ZDT1 and 15 minutes on DTLZ2 at `N=50` on one Apple M1 thread.
  A ZDT1 run at `N=1000` was stopped unfinished after 28 minutes. The
  continuous tasks alone need 14,500 such runs.
- **The upstream sequence branch stops with an error.** For the MO-NAS and
  sequence tasks `mobo/experiment.py` unpacks three array dimensions from
  logits that the official tasks return as two-dimensional arrays (checked on
  C-10/MOP1 and Regex).

What the implementation does:

- Continuous tasks: `official_mobo.py` holds upstream's `MOBOContinuous`
  class, copied without changes; a unit test compares it with the submodule.
  The class fixes the qNEHVI settings (128 MC samples, 256 raw samples, 10
  restarts, 200 L-BFGS-B iterations, 100 solutions selected sequentially) and
  the GP training cap of 256 rows in NSGA-II order. The module supplies the
  data as `mobo/experiment.py` does: min-max normalized designs and
  objectives, the problem bounds and `1.1 * nadir`.
  `mobo.keep_upstream_normalization: false` normalizes the designs once and
  expresses the reference point in normalized objective units instead.
- BoTorch 0.10 does not accept the `partitioning` argument that the upstream
  class passes to qNEHVI. BoTorch 0.8.5, which upstream pins, accepts and
  ignores it, so the argument is dropped.
- Discrete tasks: `discrete_mobo.py` follows `MOBOPermutation` and
  `MOBOSequence`: the same GP training rows, min-max objectives, fixed noise
  levels, marginal likelihoods and lower confidence bound, with 200 NSGA-II
  generations and duplicate elimination. Designs stay integer coordinates.
  The order kernel computes the upstream kernel in vectorized form (a unit
  test compares the two). The categorical kernel divides the number of
  differing positions by the number of positions, as the upstream docstring
  states; the upstream code divides by the number of rows of its first
  argument, which is constant in an upstream run but not here. The search
  uses the operators of `experiments/discrete_benchmark/`.

## Installation

From the repository root:

```bash
git submodule update --init external/offline-moo
python3.11 scripts/setup_environment.py
```

The DL requirements redirect to the repository's single Python 3.11 dependency
set. Historical upstream pins are retained only as provenance in the vendored
source and must not be installed over this environment. Scientific-design
tasks such as `molecule` additionally need their repository-owned task data.

## Usage

Inspect the complete plan without importing PyTorch, Pymoo, or BoTorch:

```bash
python3 experiments/DL_MOBO_baseline/run.py --dry-run
```

Small End2End smoke run:

```bash
.venv/bin/python experiments/DL_MOBO_baseline/run.py \
  --methods End2End-Vallina \
  --problems zdt1 \
  --training-sizes 50 \
  --offline-seeds 1 \
  --optimization-seeds 1 \
  --epochs 2 \
  --n-gen 2 \
  --pop-size 10 \
  --device cpu
```

The following command includes MOBO-Vallina alongside the four neural baselines.

```bash
.venv/bin/python experiments/DL_MOBO_baseline/run.py \
  --methods End2End-Vallina,MultiHead-Vallina,MultipleModels-Vallina,MultipleModels-COM,MOBO-Vallina \
  --problems zdt1 \
  --training-sizes 100 \
  --offline-seeds 1 \
  --optimization-seeds 1
```

Run independent model/data groups on up to 72 CPU workers when the allocation
provides 72 CPU cores:

```bash
.venv/bin/python experiments/DL_MOBO_baseline/run.py \
  --resume \
  --device cpu \
  --max-workers 72
```

One worker owns a complete `(method, problem, N, offline_seed)` group and
reuses its fitted model for all requested optimization seeds. Result rows are
sent to the parent immediately after each optimization seed, including failed
seeds. The parent is the only CSV writer and flushes and fsyncs each row before
acknowledging it; the worker starts the next seed only after that acknowledgement.
Progress is also reported per seed, without waiting for the whole group.
This applies even with `--max-workers 1`. If a 12-hour allocation ends mid-group,
`--resume` retains the saved successful seeds and reruns only the remaining or
failed seeds. A partially optimized seed is not checkpointed and must restart.
The GP is refitted on a later job, but is still reused within each group.
This persistence-only change does not change the protocol version, algorithm
configuration hash, candidate budget, or validity of existing results.

The effective worker count is
capped by the number of groups. Every worker is initialized with native BLAS,
OpenMP, and Torch thread counts set to one, preventing process/thread
oversubscription. In general, use `allocated CPU cores / threads per worker`;
the enforced threads-per-worker value here is one.
The CPU allocation is an upper bound, not a memory guarantee: for a 70-core
allocation, start with 24--36 workers and use measured peak RSS to decide whether
more concurrent qNEHVI groups fit in the available RAM.

Successful runs are skipped by default. Use `--no-resume` to run them again.
Runs write one `results_<method>.csv` per method directly under the selected
output directory and store candidate objectives under `candidates/<method>/`.
Resume reads both the per-method files and an existing `dl_baselines.csv`.

The `+com_unpruned_90_10_v1` revision in `protocol_version` separates COM
results from earlier runs with pruning or no validation holdout. Resume
and summary selection use the current method revision.

Protocol v3 fixes the LHS-fill seed used by neural methods when `N < 256`.
Existing neural results for `N=50/100/200` must therefore be rerun. Neural
results for `N=400/1000` and all MOBO results are numerically unaffected, but
the v3 resume key intentionally treats their v2 rows as incomplete too. To
retain those unaffected rows, change only their `protocol_version` field in the
CSV from `off_moo_dl_baselines_official_pool_v2` to
`off_moo_dl_baselines_official_pool_v3` before resuming.
