# Off-MOO DL and MOBO baselines

The default baseline entry runs seven methods from
[Off-MOO-Bench](https://github.com/lamda-bbo/offline-moo): six neural methods
and MOBO.
The names retain the upstream spelling `Vallina`. The submodule is pinned to
`1f62a521a171b94ab90e73715a272931f42a1395`.

- `End2End-Vallina` predicts all objectives with one MLP.
- `MultiHead-Vallina` trains a shared feature extractor and one head per objective.
- `MultipleModels-Vallina` trains a separate MLP per objective.
- `MultipleModels-COM` trains a separate conservative model per objective.
- `MultipleModels-IOM` trains a separate invariant objective model per objective.
- `MultipleModels-RoMA` trains a separate RoMA model per objective.
- `MOBO-Vallina` fits a GP per objective and selects the solutions with one
  round of Bayesian optimization ([details](#mobo-vallina)).

Six more methods are registered and run only by explicit selection
(`--methods`):

- `End2End-GradNorm`, `End2End-PcGrad`, `MultiHead-GradNorm` and
  `MultiHead-PcGrad` train the End2End and the MultiHead model with the
  upstream GradNorm and PcGrad trainers
  ([details](#end2end-and-multihead-with-gradnorm-and-pcgrad)).
- `MultipleModels-ICT` trains three proxies per objective and lets each pair
  learn from the third around one candidate ([details](#multiplemodels-ict)).
- `MultipleModels-TriMentoring` trains three proxies per objective and
  fine-tunes them with Tri-Mentoring; it is left out for its [cost](#cost).

This directory's `run.py` also supports all thirteen methods directly.

## Neural training and search

`official_neural.py` uses the upstream networks, trainers and data loader.
All twelve neural methods (every method except MOBO-Vallina) receive the same
N-row offline subset without pruning.
The loader's `val_ratio: 0.9` assigns `int(0.9 * N)` rows to training and the
remainder to validation. The MultipleModels methods create a fresh split
per objective, following the upstream training loop. The joint models use
one split across objectives. Search uses the weights that the trainer leaves
in memory, as upstream does.

The Vallina settings are 200 epochs, batch size 128 and Adam with an initial
learning rate of 0.001 and cosine annealing. MultiHead uses the first entry
of `neural.hidden_size` (2048) for both shared layers. The adapter passes
every objective index to `MultiHeadModel` in dataset order for both NSGA-II
and prediction error measurement.

NSGA-II starts from the offline rows in Pareto-front order and eliminates
duplicates. The default budget is 100 generations with a population of 100.
The budget, the problems, the sample sizes, the seeds and the output folders
are the settings of every method of the experiment and are read from
`../config_official_pool.yaml`; `config.yaml` holds the settings of the
methods and may not repeat them. `--shared-config` names another file.
Continuous designs use the bounds `xl` and `xu` of the official problem, and
logits the values that `to_logits` gives to the designs inside those bounds.
Permutations stay in their original representation.
Training uses only the selected offline subset. The final HV calculation
uses the official train and test objective bounds and 2.2 times the
normalized nadir point.

### Where the search departs from the upstream code

The search follows upstream `MOEASolver` as `end2end/experiment.py` and
`multiple_models/experiment.py` call it: a search in `[0, 1]`, pymoo's default
operators on continuous designs and logits, order
crossover, inversion mutation and start-from-zero repair on permutations,
duplicate elimination, and a final population below 100 filled by repeating
rows. The departures:

- **Search bounds.** Upstream maps `[0, 1]` to the min-max envelope of its
  dataset (training and test pool together). Here `[0, 1]` is mapped to the
  bounds of the official problem, so that these baselines search the same
  designs as every other method. The envelope never exceeds the bounds. On 28
  of the 29 continuous problems it cuts at most 2.1% off a dimension; on
  MO-Portfolio it cuts up to 88% off the upper bound, and End2End-Vallina and
  MultipleModels-Vallina scored a lower hypervolume inside it (on average by
  0.20 at `N = 50` and by 0.33 at `N = 1000`, six paired runs each). On the
  logits tasks the two boxes are equal except on ZINC: its pools hold
  positions up to 30 and tokens up to 19, while the problem allows positions
  up to 256 and tokens up to 105. `search.keep_upstream_dataset_bounds: true`
  selects the upstream envelope.
- **Budget.** 100 generations with a population of 100; upstream runs 50
  generations with a population of 256.
- **pymoo version.** On continuous designs and logits (45 of the 56
  problems) the search uses the operators that the installed pymoo gives
  NSGA-II by default, as upstream does. The installed version is 0.6.1.6;
  upstream runs 0.5.0. Both versions use simulated binary crossover
  (probability 0.9, eta 15) and polynomial mutation (eta 20, a variable
  changes with probability `1 / n_var`). In 0.5.0 every offspring passes
  through the mutation; in 0.6.1.6 an offspring does so with probability
  0.9, and the probability per variable is at most 0.5. This is a difference
  of the library version, not of a setting, and it is kept. The operators of
  the permutation tasks are set by name and do not depend on it.
- **Small data.** Upstream fills a population shortage with its `lhs`
  function, which returns real numbers of the searched cube. Continuous tasks
  keep that fill; in task coordinates these are the rows that every other
  method is filled up with. On the permutation, MO-NAS and sequence tasks the
  shortage is filled with the uniformly drawn valid designs of
  `src/official_initialization.py`, which every other method starts from; a
  search over logits starts from the logits of those designs. With
  `search.keep_upstream_dataset_bounds: true` a search over logits keeps
  upstream's `lhs` fill.
- **Infeasible architectures.** A search over logits can return C-10/MOP1
  architectures that the benchmark rejects. The shared evaluator drops them
  before scoring, as upstream does. In a trial at `N = 50` with 5 training
  epochs, between 0 and 82 of the 100 returned architectures were feasible; a
  run without a feasible architecture is recorded as failed.

### Upstream defects that the search corrects

Every method of this repository may use the `N` offline rows and the
definition of the problem (its objectives, bounds and repair), and returns
its designs under one rule: values inside the bounds, and repaired
MO-Portfolio weights. Three properties of the upstream search are defects of
the upstream code or do not keep to that rule. The defaults correct them, and
each switch selects the upstream behaviour for a comparison.

- **Decoding of searched logits.** On the MO-NAS and sequence tasks upstream
  converts the searched logits with `to_integers`. `to_logits` writes `k`
  columns for a position with `k` classes, but `to_integers` reads `k - 1`
  columns per position, so from the second position on it reads columns of
  other positions. None of the 12,084 official C-10/MOP1 training designs is
  recovered by `to_logits` followed by `to_integers` (58% of the positions
  match). With upstream's function the designs that are evaluated are not the
  designs whose logits the search scored, and the offline designs of the
  initial population are decoded to other designs as well. The default,
  `search.keep_upstream_to_integers: false`, decodes with
  `aligned_to_integers`, which reads the columns that belong to each position
  and limits the largest logit to the bounds of the position. The limit
  matters where the values of a position start at 1 (14 of the 25 positions
  of IN-1K/MOP1 to 3, 10 of the 21 of IN-1K/MOP7 and 8). Every official
  design of the logits tasks is recovered by `to_logits` followed by
  `aligned_to_integers`. `true` calls upstream's function.
- **Model inputs on permutation tasks.** Upstream trains on the raw
  permutations (`normalize_xs: False`), but its surrogate problem passes every
  searched permutation through `denormalize_x` (min-max) and `normalize_x`
  (z-score) before the model: for a searched permutation `x` the model
  receives `((x * (x_max - x_min) + x_min) - mean) / std`. On a tour of 20
  cities the pools hold the values 1 to 19 at every position after the first,
  so a value `v` becomes `18 v + 1` before the z-score, and the search ranks
  permutations by predictions at inputs far from those the model was trained
  on. `x_min` and `x_max` are the minima and maxima of the official training
  and test pools (upstream `get_xy_min_max`), which is design information
  outside the `N` offline rows. The default,
  `search.keep_upstream_permutation_inputs: false`, gives the model the
  permutation, the input it was trained on. With `true` the search uses
  upstream's inputs, with the z-score statistics of the `N` offline rows.
  `MSEpre` and `MSEsur_real` are computed from the model as it was trained in
  both cases.
- **Returned designs.** Upstream evaluates the searched designs as they are
  after `denormalize_x` and `to_integers`. The default,
  `search.keep_upstream_final_designs: false`, applies the rule of every
  method: a decoded value outside the bounds is moved to the nearest allowed
  value (the default decoding returns none), and the designs of MO-Portfolio
  are repaired in task coordinates, so that their weights sum to one. With
  `true` the designs are evaluated as upstream evaluates them:
  - `to_integers` returns the values 0 to `k - 1` also where the designs of a
    position hold the values 1 to `k`, so a decoded architecture can hold a 0
    that the bounds exclude. Of 4,000 uniformly drawn rows of logits, 24%
    decoded to such an architecture on IN-1K/MOP1 to 3 and 2.3% on IN-1K/MOP7
    and 8. The upstream oracle answers it with infinite objectives on
    IN-1K/MOP1 to 3 (150 of 150 such architectures on each task), and the
    shared evaluator drops a row with a non-finite objective, as the upstream
    scripts do. On IN-1K/MOP7 and 8 the oracle returns finite objectives (92
    of 92), and the architecture is scored. The other logits tasks have no
    such position. In a trial of End2End-Vallina on IN-1K/MOP1 (`N=50`, 3
    training epochs, 5 generations) with both upstream settings, 20 of the
    100 returned architectures were kept; with the defaults all 100 were.
  - On MO-Portfolio upstream's repair acts on the normalized designs during
    the search, and the returned designs are evaluated without another
    repair. With the default box, the bounds 0 and 1 of the problem, the
    normalized designs are the designs, so the returned weights sum to one
    either way. With `search.keep_upstream_dataset_bounds: true` they do not.

The four `search` switches are part of the configuration of every DNN
baseline, so a change of one of them makes `--resume` run these baselines
again on every problem.

To select MultiHead alone, use
`.venv/bin/python experiments/run_baselines.py --methods MultiHead-Vallina`.
Its results are written to `results/results_multihead_vallina.csv` in the
selected output directory.

## MultipleModels-COM

The COM adapter keeps the upstream model, optimizer, particle updates and
conservative loss. Setting `com.data_pruning: false` disables both the
top-20% filter and its fivefold loss multiplier. The official 90/10 split
applies to all N rows. At N = 50, each model trains on 45 rows and validates
on the other 5. All 50 rows remain available for search initialization.

## End2End and MultiHead with GradNorm and PcGrad

`End2End-GradNorm`, `End2End-PcGrad`, `MultiHead-GradNorm` and
`MultiHead-PcGrad` use the upstream trainer classes `End2EndGradNormTrainer`,
`End2EndPcGradTrainer`, `MultiHeadGradNormTrainer` and
`MultiHeadPcGradTrainer` on the upstream `End2EndModel` and `MultiHeadModel`,
called as `end2end/experiment.py` and `multi_head/experiment.py` call them.
The `gradnorm` and `pcgrad` blocks of `config.yaml` hold the values of the
upstream algorithm files, which are the same for the two models. As for COM,
`data_pruning: false` keeps all N rows (upstream keeps the best 20%), and the
90/10 split applies to all N rows. A unit test compares the trained weights
with those of the upstream calls.

These four methods are not part of the default baseline run. Select them with
`--methods` on `run_baselines.py` or on this directory's `run.py`.

Properties of the upstream code that apply here as well (the pinned commit
and upstream main `64773b5`):

- **The GradNorm task weights stay at 1.** `launch` computes the gradient
  norms from the unweighted task losses, so its balancing loss does not depend
  on the task weights. `gradnorm_loss.backward()` leaves the gradient of the
  weights empty and adds the gradient of the balancing loss to the gradient of
  the network, which the optimizer of the network then applies. The trainer is
  therefore equal-weight training on the mean squared error of each objective
  with a penalty on unbalanced gradient norms. It does not adapt the task
  weights, as the GradNorm paper does. A unit test records this.
- **PcGrad** draws the order of its projections from Python's `random`, which
  the seed of the run fixes.
- Both trainers average the squared errors of a batch per objective. The
  Vallina trainers sum them over the batch.

## MultipleModels-IOM, MultipleModels-RoMA and MultipleModels-TriMentoring

[MultipleModels-ICT](#multiplemodels-ict) is described further below.
The trainers are the upstream classes `InvariantObjectiveTrainer`,
`RoMATrainer` and `TriMentoringTrainer`, called as
`multiple_models/experiment.py` calls them. As for COM, `data_pruning: false`
keeps all N rows (upstream keeps the best 20%), and the 90/10 split applies
to all N rows. Every other entry of the `iom`, `roma` and `trimentoring`
blocks of `config.yaml` is the value of the upstream algorithm file.

Besides the data loaders, each trainer receives what upstream passes to it:

- `best_x` and `best_y`: the `num_solutions` rows with the lowest standardized
  value of the objective being trained, among all N rows.
  `num_solutions: 256` is the value of upstream `configs/default.yaml`; below
  N = 256 these are all N rows. IOM uses them as its particles, RoMA as its
  solutions, and Tri-Mentoring takes its `topk: 128` candidates from them.
- `x` and `y`: all N rows, from which Tri-Mentoring labels the neighbours of
  a candidate.
- `is_discrete`: the entry of the upstream task file
  (`configs/task/<task>.yaml`). RoMA adds Gaussian noise to the training
  designs unless it is true. It is true on the permutation, MO-NAS and
  sequence tasks except NAS-Bench-201-Test, whose upstream file has no such
  entry.

Properties of the upstream code that apply here as well:

- **IOM** fixes its network sizes (two hidden layers of 2048 units in the
  representation and the forward model, a 128-unit representation, 512 units
  in the discriminator) and does not read `hidden_size`.
- **RoMA** fixes the hidden size at 64 and trains for `warmup_epochs: 50`; it
  does not train for `n_epochs`. The 300 `updates` that follow change a copy
  of the model and the solution particles, and upstream keeps neither. The
  model that NSGA-II searches is the one after the warm-up: its weights are
  identical with 0 and with 4 updates.
- **Tri-Mentoring** always seeds its three proxies with 2024, 2025 and 2026;
  the seed of the run decides the 90/10 split. After training, each of the
  128 candidates is followed for `Tmax: 200` steps, and every step fine-tunes
  the proxies. NSGA-II searches the mean of the three proxies. The trainer
  needs the `higher` package (`requirements.txt`).

### The upstream IOM training step does not run

Two statements of `InvariantObjectiveTrainer.train_step` stop with an error.
Both are in upstream main `64773b5`, and the upstream issue tracker does not
mention them.

- It passes two vectors to `spearman_correlation`, which reads the number of
  columns of a matrix (`IndexError`). The value is only logged.
  `vector_rank_correlation` passes the vectors on as one-column matrices.
- It updates the forward model and then backpropagates the next loss through
  the graph of the same forward pass. torch 1.5 and later stop there
  (`modified by an inplace operation`); upstream installs torch 2.0.1.

The step clears the gradients once and then runs

```python
total_loss1.backward(retain_graph=True); forward_opt.step()
total_loss2.backward(retain_graph=True); rep_opt.step()
d_loss.backward(retain_graph=True);      discriminator_opt.step()
```

with `total_loss1 = total_loss2 = mse - mmd_param * d_loss`.

The default, `iom.keep_upstream_update_order: true` together with
`iom.keep_upstream_gradient_accumulation: true`, executes these statements in
this order. An optimizer step raises the version counter of the weights it
writes, and the next `backward` refuses a graph that holds an older version.
`run_updates_in_upstream_order` restores the version counters after each of
the three optimizer steps, so the statements run as they did before torch
1.5, when optimizers wrote the weights through `.data`. A unit test compares
the trained weights bit for bit with an Adam that writes through `.data`.
What the statements compute:

- The forward model is updated with the gradient of
  `mse - mmd_param * d_loss`.
- The second `backward` multiplies by the forward weights that the first step
  has already changed, while the graph holds the activations from before that
  step. Its gradient is added to that of the first call, and the
  representation model is updated with the sum.
- The discriminator is updated with the sum of all three calls,
  `1 - 2 * mmd_param = -3` times the gradient of its loss, so it moves to
  increase that loss.

The upstream code cannot run on the torch version that upstream installs, so
it does not show how the published IOM results were produced. The other
settings:

- `keep_upstream_update_order: false` applies the three updates when the step
  returns (`apply_updates_after_backward`) and leaves torch's check on. All
  gradients are then taken at the weights from before the step.
  `keep_upstream_gradient_accumulation: true` adds the gradients up over the
  three `backward` calls, as `.grad` does.
- With `keep_upstream_gradient_accumulation: false` as well, each optimizer
  applies the gradient of the loss whose `backward` call precedes its `step`:
  `mse - mmd_param * d_loss` for the forward and the representation model and
  `d_loss` for the discriminator. This is the training of the IOM paper: the
  discriminator learns to tell the two sets of representations apart, and the
  representation learns to make them alike.

`keep_upstream_update_order: true` needs
`keep_upstream_gradient_accumulation: true`; the other combination is
rejected.

### The upstream IOM particles do not move

`InvariantObjectiveTrainer.optimize` computes the representation of the
particles inside `torch.no_grad()`, and `entropy_coefficient` is 0. The
gradient of the predicted score with respect to the particles is therefore
zero, and the particles stay at the best offline rows for the whole training
(`train/distance_from_start` stays 0; the same in upstream main `64773b5`).
The IOM paper moves the particles through the representation,
`x <- x + eta * grad_x f(phi(x))` (Algorithm 1, line 6), and upstream's COM
trainer differentiates its score in the same step.

The default, `iom.keep_upstream_fixed_particles: true`, keeps the upstream
behaviour. With `false`, `track_particle_gradient` runs the upstream
statements of `optimize` with gradient tracking on. Each training step then
moves the particles by `particle_lr` times the gradient of the predicted
score, downhill because the benchmark minimizes.

A local check at `N = 50` (offline seed 1, optimization seeds 1 to 3, the full
budget) gave these means:

| Problem | Particles | `MSEpre` | `MSEsur_real` | `HVreal` |
| --- | --- | --- | --- | --- |
| ZDT1 | fixed (upstream, default) | 0.48 | 0.31 | 4.26 |
| ZDT1 | moving | 1.52 | 0.07 | 4.18 |
| RE21 | fixed (upstream, default) | 11,501 | 4,294 | 4.24 |
| RE21 | moving | 20,233 | 2,262 | 4.03 |
| DTLZ2 | fixed (upstream, default) | 0.118 | 0.321 | 12.39 |
| DTLZ2 | moving | 0.100 | 0.051 | 12.26 |

With moving particles the particles end 2 to 3 standardized units from their
start, and the model is closer to the truth at the solutions it returns. On
these three problems the hypervolume is lower by 0.08 to 0.21. One offline
seed does not decide which of the two is better. MultipleModels-Vallina
scored 4.69, 4.59 and 12.14 in the same runs.

## MultipleModels-ICT

The trainer is the upstream class `ICTTrainer` on the upstream `ICTModel`,
called as `multiple_models/experiment.py` calls it. As for the trainers
above, `data_pruning: false` keeps all N rows, the 90/10 split applies to all
N rows, and the trainer receives the `num_solutions` best rows of the
objective. Every other entry of the `ict` block of `config.yaml` is the value
of the upstream algorithm file. ICT is not part of the default baseline run;
select it with `--methods MultipleModels-ICT`.

ICT trains three proxies per objective with the seeds 2024, 2025 and 2026, as
Tri-Mentoring does. It then follows one candidate, the best offline row of
the objective, for `Tmax: 100` steps. In every step the candidate descends
the mean of the proxies, 128 points are drawn around it, and each pair of
proxies is updated on the labels of the third, with sample weights that
`higher` differentiates through a validation loss. NSGA-II searches the mean
of the three proxies. The trainer needs the `higher` package
(`requirements.txt`).

**The upstream trainer stops without CUDA.** `loss_coteaching` sorts its
losses with `np.argsort(...).cuda()` (also in upstream main `64773b5`).
`sort_on_run_device` runs the upstream statements unchanged and lets that
call move the sorted indices to the device of the run. On the default CUDA
device the two are the same. A unit test compares the trained weights with
those of the upstream calls under this bridge.

Properties of the upstream code that apply here as well:

- The validation rows of the sample weights are the `topk: 128` rows with the
  highest values of the objective among the rows that the trainer receives
  (`indexs[-self.topk:]`); below N = 128 these are all N rows.
- One noise value is drawn per neighbour and added to every coordinate of the
  candidate.
- The eight sample weights multiply a column of losses and broadcast to a
  matrix, so every loss is scaled by the sum of the weights. The update of a
  proxy uses all 128 neighbours with that common factor.
- `loss_coteaching` is written for 128 neighbours (`view(128)`), so `K` has
  to stay 128. The trainer does not read `if_coteach`, `if_reweight` and
  `interval`.

### Cost

Measured on one Apple M1 thread with 30 variables, two objectives and the
configured network sizes, from a few epochs and steps each:

| Method | N = 50 | N = 1000 |
| --- | --- | --- |
| End2End-GradNorm, MultiHead-GradNorm | 0.3 minutes | 0.8 to 1.5 minutes |
| End2End-PcGrad, MultiHead-PcGrad | 0.6 minutes | 3.8 minutes |
| IOM | 0.6 minutes | 5.5 minutes |
| RoMA | 0.8 minutes | 1.3 minutes |
| ICT | 2.9 minutes | 5.7 minutes |
| Tri-Mentoring | 13 minutes | 2.6 hours |

Tri-Mentoring spends this time in the mentoring steps: `min(N, 128)`
candidates times 200 steps per objective, and every step passes all N rows
through the three proxies. The 56 problems, five sample sizes and ten offline
seeds need 2,800 such models, so Tri-Mentoring is not part of the default
baseline run. Select it with `--methods MultipleModels-TriMentoring` on
`run_baselines.py` or on this directory's `run.py`.

## MOBO-Vallina

MOBO-Vallina is part of the default baseline run. On continuous tasks the
default, `mobo.keep_upstream_normalization: false`, normalizes the designs
once, by the bounds of the problem, and the solver uses `[0, 1]` bounds. The
qNEHVI reference point is `1.1 * normalize_y(nadir)`, with the per-objective
minima and maxima of the training targets, those of the `N` offline rows. No
design outside the `N` rows enters the method. The flag does not change the
discrete search or the final HV evaluation. `true` selects the two upstream
choices that the first two items below describe; both are defects of the
upstream code.

- **Upstream normalizes the designs twice.** `mobo/experiment.py` min-max
  normalizes them with the range of its dataset, the minima `x_min` and
  maxima `x_max` of the official training and test designs, and
  `MOBOContinuous` normalizes the result again with the raw problem bounds
  `L` and `U`. The candidates go back the same two steps, and `Task.predict`
  clamps them: a solver candidate `z` in `[L, U]` is evaluated as
  `clip(x_min + (x_max - x_min) * z, L, U)`. The range of the dataset is
  upstream's own: it does not depend on `N` or on the seed, and it is design
  information outside the `N` offline rows. The objectives are normalized
  with the `N` offline rows.
  - Where `L >= 1`, the result lies between `x_max` and `U`. On the RE
    problems that gap is at most 0.1% of the width of the box, so
    MOBO-Vallina returns one design, the upper corner up to that gap, on
    RE21, RE23, RE33, RE34 and RE36, whose dimensions all have `L >= 1`. One
    dimension of RE25 and of RE31 and six of the seven of RE35 are fixed in
    the same way. On RE21 at `N=50`, all 100 submitted solutions were the
    upper corner `(3, 3, 3, 3)` (measured with `L` and `U` in the place of
    `x_min` and `x_max`).
  - On MO-Portfolio the largest weight of an asset in the dataset is between
    0.12 and 0.53, while the upper bound is 1, so the candidates stay inside
    that range: on average 24% of the width of a dimension.
  - On ZDT1 and DTLZ2 the second design transform is the identity.
- **Upstream compares a raw reference point with normalized objectives.** The
  qNEHVI reference point is `1.1 * nadir` in raw objective units, while the
  objectives are min-max normalized.
- **Cost.** With the upstream setting, one run that selects
  100 solutions took 1.6 minutes on RE21 at `N=50` on one Apple M1 thread
  (offline seed 1, optimization seed 1) and returned one point 100 times.
  With the default, `keep_upstream_normalization: false`, the run took 10.3
  minutes and returned 100 distinct solutions. On ZDT1 and DTLZ2, where the second design
  transform is the identity, the upstream setting took 7 minutes and 15
  minutes at `N=50`, and a ZDT1 run at `N=1000` was stopped unfinished after
  28 minutes. The continuous tasks alone need 14,500 such runs, and the 56
  problems 28,000.
- **The upstream sequence branch stops with an error.** For the MO-NAS and
  sequence tasks `mobo/experiment.py` unpacks three array dimensions from
  logits that the official tasks return as two-dimensional arrays (checked on
  C-10/MOP1 and Regex).
- **NASBench201Test goes to the continuous solver.** `MOBOVallina` picks its
  solver from the task table of `off_moo_bench/task_set.py`. The table lists
  NASBench201Test, its only `MONASLogits` task, with the continuous tasks;
  every other MO-NAS task is a sequence task. The default,
  `mobo.keep_upstream_logits_route: true`, follows the table: qNEHVI on the
  30 logits of the 6 positions. Upstream's own run stops on this task before
  the solver starts, in three places: the dataset class rejects a keyword,
  `experiment.py` unpacks three array dimensions from the two-dimensional
  logits, and `MOBOContinuous` cannot write the 6 bounds of the task into the
  30 bounds of the logits. The repairs are choices of this repository: the
  logits stay one row per design, and the solver searches the unit cube of
  the normalized logits. With the default normalization the logits are
  normalized once, by the box of the logits that the designs of the problem
  have. With `keep_upstream_normalization: true` they are normalized by their
  range in upstream's dataset, and every logit column gets the bounds that
  upstream's problem has in each of its 6 entries, 0 and 1, so that the
  solver's second normalization is the identity. The candidates are mapped
  back and decoded position by position, as the DNN baselines decode
  (`mobo.keep_upstream_to_integers: false`); `true` calls upstream's
  `to_integers`. A check at `N=50` that selected 4 solutions with the
  defaults took 24 seconds on one Apple M1 thread and returned 2 distinct
  architectures; with the upstream normalization it took 2.8 minutes. A run
  that selects 100 was not timed. With `keep_upstream_logits_route: false`
  the task runs the NSGA-II on the lower confidence bound that the other
  MO-NAS tasks use.
- **Returned designs.** The default, `mobo.keep_upstream_final_designs:
  false`, applies the rule of every method: the designs of MO-Portfolio are
  repaired, so that their weights sum to one, and decoded NASBench201Test
  values lie inside the bounds. Upstream evaluates the candidates as they are
  after the clamp (`true`). In a check at `N=50` that selected 4 solutions
  (offline and optimization seed 1) with both upstream settings, the weights
  of the four designs summed to 2.3 to 2.8, their risk was 0.48 to 0.62
  against a nadir of 0.29, and the hypervolume was 0; repaired, the same four
  candidates scored 3.15. The same check with the defaults returned four
  designs whose weights sum to one, with a hypervolume of 4.32.

What the implementation does:

- Continuous tasks: `official_mobo.py` holds upstream's `MOBOContinuous`
  class, copied without changes; a unit test compares it with the submodule.
  The class fixes the qNEHVI settings (128 MC samples, 256 raw samples, 10
  restarts, 200 L-BFGS-B iterations, 100 solutions selected sequentially) and
  the GP training cap of 256 rows in NSGA-II order.
- BoTorch 0.10 does not accept the `partitioning` argument that the upstream
  class passes to qNEHVI. BoTorch 0.8.5, which upstream pins, accepts and
  ignores it, so the argument is dropped.
- Discrete tasks: `discrete_mobo.py` follows `MOBOPermutation` and
  `MOBOSequence`: the same GP training rows, min-max objectives, fixed noise
  levels, marginal likelihoods and lower confidence bound, with duplicate
  elimination. As in upstream `experiment.py`, the normalized objectives pass
  through single precision before the GP rows are selected and the GP is
  fitted (`upstream_solver_inputs`). The rounding makes or breaks ties
  between rows, which decides some of the 256 rows when `N` is larger than
  256. The NSGA-II runs the `n_gen` generations of every search of
  the experiment, 100, where upstream runs 200; a number in
  `mobo.permutation_n_gen` or `mobo.sequence_n_gen` replaces it. Designs stay
  integer coordinates.
  The order kernel computes the upstream kernel in vectorized form (a unit
  test compares the two). The search uses the operators of
  `experiments/discrete_benchmark/`.
- **The categorical kernel divides by the number of positions, a correction
  of the upstream code.** The upstream docstring of the kernel of the MO-NAS
  and sequence tasks divides the number of differing positions by the number
  of positions. The upstream code divides by the number of rows of its first
  argument. An upstream run has 256 GP rows and populations of 256 rows, so
  its divisor is always 256. Here the GP has `min(N, 256)` rows and the
  search evaluates populations of `pop_size` rows, 100 by default, so the
  upstream expression is fitted with one divisor and evaluated with another,
  except at `N = 100`. The default, `mobo.keep_upstream_categorical_kernel:
  false`, computes the formula of the docstring, the same kernel for every
  number of rows. On these tasks MOBO-Vallina is therefore a corrected
  version of the official implementation and is to be declared as such where
  its results are reported. With `true` the kernel computes the upstream code
  (a unit test compares the two). NSGA-II then also evaluates offspring in
  smaller calls after it removes duplicates, and those calls have their own
  divisor; for `MSEpre` and `MSEsur_real` the model predicts in calls of
  `pop_size` rows, the last one filled up with copies of its last row, a rule
  of this repository.

## Installation

From the repository root:

```bash
git submodule update --init external/offline-moo
python3.11 scripts/setup_environment.py
```

The DL requirements redirect to the repository's single Python 3.11 dependency
set, which includes `higher` for ICT and Tri-Mentoring. Historical upstream pins are retained only as provenance in the vendored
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

The following command runs MOBO-Vallina alongside four of the neural baselines.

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
Runs write one `results/results_<method>.csv` per method in the selected
output directory and store the final solutions under `candidates/<method>/`.
Resume reads the per-method files and a `dl_baselines.csv` of an older run that
lies directly in the output directory.

The `+com_unpruned_90_10_v2` revision in `protocol_version` separates COM
results from earlier runs with pruning or no validation holdout, and the
`_v2` revisions of the Vallina methods and COM separate their results from
earlier runs that searched the dataset envelope. IOM, RoMA and Tri-Mentoring
carry `+iom_unpruned_90_10_v2`, `+roma_unpruned_90_10_v1` and
`+trimentoring_unpruned_90_10_v1`; `_v2` separates IOM results from runs whose
particles did not move. MOBO-Vallina carries `+upstream_mobo_v2`: since that
revision its upstream setting reads the design range of upstream's dataset.
Resume
and summary selection use the current method revision.

Protocol v4 (`off_moo_dl_baselines_official_pool_v4`) changes three things:
the decoding of searched logits on the tasks with positions whose values start
at 1, the fill-up of the initial population on the logits tasks, and the
clipping of continuous designs before the true evaluation (see the root
README). Rows of v3 and earlier are treated as incomplete and run again.

Protocol v5 changes the shared evaluator in two ways. A returned solution is
left out of the hypervolume only when its design or its true objectives are not
finite, as in the upstream scripts; a non-finite prediction no longer removes
it, and a non-finite design no longer fails the run. `MSEsur_real` uses the
predictions at the clipped designs, the ones that are evaluated.
