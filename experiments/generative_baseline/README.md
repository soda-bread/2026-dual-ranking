# Generative Offline Multi-Objective Baselines

These methods belong only to the baseline entry
`.venv/bin/python experiments/run_baselines.py`. This directory's `run.py`
remains the direct entry point for generative-only runs.

This directory contains repository-local adapters for PCD and ParetoFlow.
Their implementations and runtime do not import from the earlier comparison
project or any other sibling checkout.
These are protocol adapters rather than complete copies of the original method
directories, datasets, evaluation scripts, and duplicate network definitions.

## Comparison Summary

| Aspect | ICLR `model_generative` | dual-ranking implementation |
| --- | --- | --- |
| Data | Each method loads, filters, or normalizes data independently | Fixed subsets and train/test splits from `src.official_pool` |
| Surrogate | ParetoFlow uses independent objective MLPs with exponential LR decay and validation-PCC checkpoints | Trained by the proxy trainer class of `external/offline-moo` |
| ParetoFlow network | Method directory contains separate `FlowMatching` and `VectorFieldNet` implementations | Built, trained and sampled by the implementations in `external/offline-moo` |
| True function | Original scripts call it during their respective evaluation stages | Called once by the unified evaluator after final candidates are selected |
| Metrics | Commonly task min-max normalization, a `1.1` reference point, and D-best | Off-MOO-Bench HV: min-max normalization with the official training and test pools, reference point 2.2 times the normalized nadir point, 100th/75th/50th percentile; D(best) is scored once for all methods by `experiments/d_best.py` |
| Failures and reproducibility | Recorded independently by each method | Configuration and subset hashes, failure rows, independent model/optimization seeds, and resume support |

The adapters preserve the following core mechanisms:

- **PCD**: dominance-count and objective-bin reweighting, objective-condition
  dropout, EDM-preconditioned loss, classifier-free guidance, and
  reference-direction extrapolation beyond the observed Pareto front.
- **ParetoFlow**: unconditional flow matching and the complete upstream
  `FlowMatching.paretoflow_sample` procedure, including offspring generation,
  neighborhood and angle filtering, archive updates, D-best initialization,
  and late-stage surrogate-gradient guidance.

PCD is a direct conditional generator without a separate objective surrogate.
Its `MSEpre` and `MSEsur_real` values are NaN. HV is computed from true
objectives.

## Fidelity and Protocol Adaptations

### ParetoFlow

ParetoFlow runs the implementation vendored under
`external/offline-moo/off_moo_baselines/paretoflow`. `paretoflow.py` issues
the calls of upstream `paretoflow_experiments.py` on the `N` offline rows:

1. Designs and objectives are z-scored with the statistics of the `N` rows.
   On a task of categorical designs the designs are first replaced by
   their logits (upstream `to_logits`), as the upstream scripts do.
2. **Proxies** (`train_proxies`): upstream `MultipleModels`, `get_dataloader`
   and `SingleModelBaseTrainer`. One 2048-2048 MLP per objective, 200 epochs,
   batch size 128, Adam at 0.001 decayed by 0.98 per epoch, a random 90%/10%
   split. Sampling uses the checkpoint with the highest validation PCC.
3. **Flow model** (`train_flow_matching`): upstream `VectorFieldNet`,
   `FlowMatching` and `training`. Adam at 0.001, batch size 128, at most 1,000
   epochs. An epoch is as many optimizer steps as upstream makes in one pass
   over its dataset of the problem, 461 for a 60,000-row dataset. After every
   epoch the validation NLL is computed with `log_prob`; training stops when
   it has not improved for more than 20 epochs, and sampling uses the
   checkpoint with the lowest validation NLL.
4. **Sampling** (`sampling`): upstream `FlowMatching.paretoflow_sample` with
   the upstream arguments (1,000 steps, 5 offspring, `n_obj + 1` neighbours,
   guidance scale 2 from `t = 0.8`, D-best initialization).
5. **Selection**: as the end of `paretoflow_sample`. Upstream
   `remove_duplicates` drops repeated rows, the rest is denormalized and, on
   a discrete problem, decoded, and `output_size` designs are kept by
   non-dominated rank and crowding distance of the proxy predictions, with
   the Off-MOO-Bench selection code. When fewer unique designs than
   `output_size` are left, all of them are returned, as upstream does: the
   run is a success, the set is scored as it is and is not filled up, and
   `submitted_solution_count` holds its size. A PCD run returns `output_size`
   designs or fails.

The `proxy` and `paretoflow` blocks of `config.yaml` carry upstream's argument
names and values; a unit test compares them with upstream
`paretoflow_args.py`. A second unit test checks that the trained proxies and
flow model equal those of the upstream statements bit for bit, given the same
rows, seed and batches.

Two steps are corrections of the upstream code by default: the scores of
the start designs and the inputs of the selection, both described below. The
ParetoFlow of the default run is therefore a corrected version of the
official implementation and is to be declared as such where its results are
reported. `keep_upstream_initial_scores: true` and `keep_upstream_selection:
true` together restore the two upstream steps.

Two more steps concern the 27 discrete problems, on which the upstream code
either stops with an error or has no decoding: the logits of the category
tasks and the decoding before the selection, both described below. They
follow the design of the upstream code and repair it where it does not run,
and belong to the same declaration. `logits_on_category_tasks: false` and
`select_after_decoding: false` restore what this adapter did before
2026-12-28.

What differs from an upstream run, besides the common protocol below:

- **Validation rows of the flow model.** Upstream holds out the last 1,000
  rows of its dataset. The offline datasets here hold 50 to 1,000 rows, so
  the last 10% of the `N` rows are held out (`validation_fraction`).
- **`fit_size` of a ParetoFlow row.** Neither model is fitted on all `N`
  rows: each proxy trains on a random `int(0.9 * N)` rows (upstream
  `get_dataloader` with `proxies_val_ratio`) and the flow model on the rows
  before its validation rows. The result row records the training rows of
  the proxies in `fit_size` (45 at `N = 50`), next to `training_size = N`.
  A PCD row has `fit_size = N`; PCD holds no row out.
- **Passes per epoch.** Upstream's epoch is one pass over its dataset without
  the validation rows: `ceil((rows - 1000) / 128)` optimizer steps. That is
  461 steps for the 60,000-row datasets, 368 for ZINC, 344 for Bi-CVRP, 321
  for Regex, 198 for C-10/MOP2, 146 for C-10/MOP3 and 87 for C-10/MOP1. An
  epoch here has the same number of steps, so the validations and the early
  stopping come after as many steps as upstream; early stopping needs at
  least 22 epochs, which is 10,142 steps at 461 per epoch. The 45 to 900
  training rows are passed over again, in a new shuffled order, whenever
  they run out within an epoch. With one pass per epoch the flow model
  stopped after 22 optimizer steps at `N = 50` and after 272 at `N = 1000`
  on ZDT1.
- **Cost.** On ZDT1 with offline seed 1 the flow model stopped after 81
  epochs (37,341 steps) at `N = 50` and after 23 epochs (10,603 steps) at
  `N = 1000`. Proxies and flow model took 189 s and 202 s to train on one
  Apple M1 thread. The validation NLL keeps the graph of its 1,000
  integration steps in memory: the run peaked at 1.1 GB at `N = 50` and at
  1.9 GB at `N = 1000`.
- **Start designs.** The sampler starts from one offline design per weight
  vector, 300 or more. A dataset with fewer rows is repeated.
- **Scores of the start designs (correction).** For every weight vector,
  upstream's D-best initialization takes the offline design with the largest
  weighted sum of the standardized objectives and stores that sum as the
  score that an offspring has to beat. The objectives are minimized, so this
  is the worst offline design of the weight vector. The score of an offspring
  is a weighted sum of negated proxy predictions, the opposite direction. The
  default, `keep_upstream_initial_scores: false`, hands the initialization
  the negated standardized objectives: the start design is the best offline
  design of its weight vector, and its score has the direction of the scores
  of the offspring. With `true` the initialization runs as upstream.
- **No true evaluations inside the sampler.** Upstream's sampler calls the
  true problem for a hypervolume that it prints. Here that call returns proxy
  predictions; the true objectives are queried only by the shared evaluator.
- **Selection inputs (correction).** The sampler returns one design per
  weight vector, 300 or more, and upstream's `get_N_non_dominated_solutions`
  keeps `output_size` of them. It gives the proxies denormalized designs,
  although they were trained on normalized ones, and ranks the negated
  predictions as if they were minimized. With the default,
  `keep_upstream_selection: false`, the proxies predict from normalized
  designs and the predictions are ranked as minimized objectives, with the
  same selection code. With `true` the upstream function is called as it is.
- **One remaining design.** When the duplicates of the archive leave one
  design, the upstream selection squeezes the row dimension of its
  predictions away and its sorting fails, in the sampler and in the final
  selection. `selection_keeps_single_design` returns the one design in that
  case; with two or more designs the upstream function runs unchanged.
- **Rows of the last front.** That upstream function takes its row numbers
  from `get_N_nondominated_indices` of `off_moo_bench/utils.py`. At the
  pinned revision this function returns positions inside the last front as
  rows of the archive; upstream commit 03c0867 fixed it.
  `selection_indices_of_upstream_main` puts the function of upstream `main`
  (commit 64773b5) in place while the selection runs.
- **Category tasks: logits (correction).** On a discrete task the upstream
  scripts replace the designs by `task.to_logits` of them, so that the
  proxies and the flow model work on logits, and decode the samples with
  `to_integers`. The default run has 16 such tasks: 13 MO-NAS tasks,
  NASBench201Test, Regex and ZINC. On all of them the scripts stop with an
  error: they unpack three array dimensions from logits that have two,
  because the positions differ in their number of classes. With the default,
  `logits_on_category_tasks: true`, the models take the same logits as one
  row per design, z-scored with the statistics of the `N` rows, and the
  sampler receives the logits of its start designs from the adapter instead
  of calling `to_logits` itself. Sampled logits are decoded position by
  position (`aligned_to_integers`, the decoding of the neural baselines;
  upstream's `to_integers` reads columns of other positions) and moved into
  the bounds. The network, the training and the sampler are unchanged; only
  the number of input columns grows, from 26 to 57 on C-10/MOP1 and from 4
  to 112 on Regex. With `false` the models take the integers of the designs
  and a sampled row is rounded to the nearest design. In the three runs per
  problem of the measurement under "Decoding before the selection" (`N = 50`,
  both encodings with `select_after_decoding: true`), the 100th-percentile
  hypervolume on Regex was 4.91, 5.76 and 4.91 with logits and 6.32, 5.81
  and 6.47 with integers; on C-10/MOP1 it was 4.36, 4.37 and 4.37 against
  4.32, 4.38 and 4.38. One offline seed does not rank the two encodings.
- **Permutation tasks.** A permutation task is not a discrete task upstream,
  and upstream has no decoding for its samples. The 11 permutation tasks are
  modelled as real vectors with either setting, and a sampled row becomes
  the permutation of its ranks (`project_discrete_decisions`).
- **Decoding before the selection (correction).** Upstream's sampler decodes
  the rows of a discrete task before it selects among them, and its
  `remove_duplicates` compares the rows before the decoding, within `1e-3`.
  Different rows decode to one design, so the selected set repeats designs.
  With the default, `select_after_decoding: true`, the rows of a discrete
  problem are decoded after `remove_duplicates`, a design that occurs more
  than once is kept once (at its first row), the proxies predict from the
  decoded designs, and at most `output_size` of them are selected. With
  `false`, `output_size` rows are selected first and decoded afterwards.
  Measured at `N = 50` with offline seed 1 and generation seeds 1 to 3: the
  100 designs submitted with `false` held 12 to 14 different designs on
  C-10/MOP1, 24 to 50 on Bi-TSP-20 and 42 to 47 on Regex (the models taking
  integers). With `true`, 23 to 26, 53 to 89 and 70 to 88 designs were
  submitted, each once; with logits as well, 19 to 30 on C-10/MOP1 and 35 to
  41 on Regex. With integers in both cases, the 100th-percentile
  hypervolume of a run rose by 0.08 to 0.22 on Bi-TSP-20, by 0 to 0.51 on
  Regex and by 0 to 0.01 on C-10/MOP1: the designs submitted with `true`
  include every different design submitted with `false`. The 75th and 50th
  percentiles are taken over fewer designs than before.
  Continuous problems are not affected.
- **One decision variable.** Upstream's sampler squeezes the designs that it
  stores and the two archives that it stacks. With one variable (VLMOP1) the
  stored designs then have two different shapes and `torch.stack` stops with
  an error. `keep_design_dimension` keeps the stored designs at shape `(D,)`
  and the runner restores the `(rows, D)` shape of the archives. The upstream
  file is not edited, and with two or more variables the sampler returns the
  same archive with and without it.
- **Bounds inside the sampler.** The pinned upstream revision clips samples
  to the task bounds only if the problem is a `DTLZ` or a `SyntheticProblem`;
  upstream `main` (commit 64773b5) clips on every continuous task. Of the 29
  continuous default problems this changes MO-Portfolio alone: the ZDT,
  VLMOP, OmniTest and RE problems are `SyntheticProblem`s. The runner follows
  `main` without editing the upstream file, and
  `clip_every_continuous_task: false` selects the pinned behaviour. The
  designs of the discrete tasks are not clipped inside the sampler.
- **Returned designs of MO-Portfolio.** Upstream evaluates the selected
  designs without a repair, so their weights need not sum to one. The
  default, `paretoflow.keep_upstream_final_designs: false`, repairs them as
  the designs of every method are repaired; `true` selects the upstream
  behaviour.

### PCD

PCD follows the official dominance-count weighting, fixed 30-bin density
weighting, residual MLP denoiser, EMA sampling weights, cosine learning-rate
schedule, AdamW parameter groups, and reference-direction conditioning in
z-score objective space. It uses up to 32 energy reference directions with the
upstream fixed seed 42; for 100 outputs, the associated base points are tiled
with ceiling division and truncated rather than reducing the direction count
to 25. EMA uses the official 100-step copy warmup, 10-step update interval,
and inverse-power decay capped at 0.995. Its D-best source is
the leading 256 solutions (or the complete set when smaller) selected from the
official-pool subset by non-dominated rank and crowding. Synthetic tasks use
the published synthetic configuration; RE21--RE37 use the wider four-block
network and RE-specific training and churn values from `config/re.gin`.
`molecule` and `mo-portfolio` intentionally retain the synthetic configuration;
the former does not use upstream `scientific.gin` in this comparison, and the
latter is outside the original PCD task suite. The
official 80/20 split is not used because validation is logging-only and would
unnecessarily reduce these small training subsets.

Two minor training differences are retained for the small-data protocol:
mini-batches are drawn with replacement on every step instead of iterating
through epoch-wise shuffled data, and LayerNorm weights are excluded from
weight decay by the local parameter-name grouping (the upstream grouping may
decay `ln.weight`).

### Common protocol

The common protocol intentionally requests 100 outputs rather than the
upstream 256, fits x/y standardization on the selected official-pool subset
rather than the full dataset, and applies final task-bound clipping plus the
repository's portfolio repair. PCD conditions are not clipped in objective
space. Protocol v2 invalidated results produced by the earlier simplified
ParetoFlow and PCD adapters.

Protocol v3, the current one, changes the shared evaluator in two ways. A
returned solution is left out of the hypervolume only when its design or its
true objectives are not finite, as in the upstream scripts. `MSEsur_real` uses
the predictions at the clipped designs, the ones that are evaluated. The
protocol version is part of the resume key, so rows of v2 and earlier are run
again.

ParetoFlow rows created before the upstream training functions and selection
were adopted are invalidated automatically by the configuration hash, because
the `proxy` and `paretoflow` settings changed. The fixed PCD reference
direction seed likewise changes PCD's configuration hash, so older PCD rows are
not resumed. The shared protocol version is intentionally not increased
because invalidation is method-specific.

## Running the Baselines

Dependencies are shared with the existing DL/MOBO baselines:

```bash
git submodule update --init external/offline-moo
python3.11 scripts/setup_environment.py
```

Before a formal run, download each task's official `.npy` pool into
`external/offline-moo/data/<task>/`. Every pool used with `N=1000` must contain
at least 1,000 training rows; the official released pools satisfy this.

Independent `(method, problem, N, offline_seed)` groups can use multiple CPU
workers while optimization seeds within a group reuse one fitted model. Use 72
workers only for a job allocation with 72 CPU cores:

```bash
.venv/bin/python experiments/generative_baseline/run.py \
  --resume \
  --device cpu \
  --max-workers 72
```

The parent process serializes CSV writes, and the effective worker count is
capped by the number of pending groups. Native BLAS/OpenMP and Torch thread
pools are capped at one thread inside every worker, so the general worker rule
is `allocated CPU cores / 1`. Multi-worker execution is intended for CPU runs;
using many processes against one GPU can exhaust device memory.

Off-MOO task data must also exist in the expected `data/<task>/` directories.
Initializing only the code submodule without its data causes full runs to
report the missing `.npy` files explicitly.

Inspect the full experiment plan without loading PyTorch or data:

```bash
python3 experiments/generative_baseline/run.py --dry-run
```

Exercise the complete pipeline for both methods with a minimal training
configuration:

```bash
.venv/bin/python experiments/generative_baseline/run.py \
  --methods PCD,ParetoFlow \
  --problems zdt1 \
  --training-sizes 50 \
  --offline-seeds 1 \
  --optimization-seeds 1 \
  --device cpu \
  --smoke
```

Example full run for one task:

```bash
.venv/bin/python experiments/generative_baseline/run.py \
  --methods PCD \
  --problems zdt1 \
  --training-sizes 1000 \
  --offline-seeds 1 \
  --optimization-seeds 1
```

The settings of the methods are defined in `config.yaml`. The problems, the
sample sizes, the seeds, the number of submitted designs (`pop_size`) and the
output folders are the settings of every method of the experiment and are
read from `../config_official_pool.yaml`; `config.yaml` may not repeat them,
and `--shared-config` names another file. Run records are written to
`results/results_pcd.csv` and `results/results_paretoflow.csv` in the selected
output directory. Final candidates are stored in its `candidates/<method>/`
subdirectory. Resume also reads a `generative_baselines.csv` of an older run
that lies directly in the output directory.
Successful rows are resumed by default. Use `--no-resume` to force a rerun.

A generative run has no generations. Its rows still carry `configured_n_gen`,
the generations of the methods it is compared with (`n_gen` of the shared
settings, or `--n-gen`), next to `configured_output_size`: the two name the
budget of the experiment, and the summary ranks the rows of one budget
together. Another `n_gen` is therefore another run, as it is for MOBO and
D(best). A row saved before the column existed counts as 100 generations.

## Implementation Scope

All 30 current benchmark tasks use fixed-length continuous decision
representations supported by this directory. Portfolio candidates continue to
pass through the repository's existing repair logic. The adapters do not copy
wandb or gin integration, task duplicates, plotting scripts, result
post-processing, surrogate duplicates, or ParetoFlow network duplicates from
the ICLR directory. This avoids having two definitions of the same protocol
drift apart over time.
