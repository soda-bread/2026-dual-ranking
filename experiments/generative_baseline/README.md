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
   `remove_duplicates` drops repeated designs, the rest is denormalized, and
   `output_size` designs are kept by non-dominated rank and crowding distance
   of the proxy predictions, with the Off-MOO-Bench selection code. When
   fewer unique designs than `output_size` are left, all of them are returned,
   as upstream does: the run is a success, the set is scored as it is and is
   not filled up, and `submitted_solution_count` holds its size. A PCD run
   returns `output_size` designs or fails.

The `proxy` and `paretoflow` blocks of `config.yaml` carry upstream's argument
names and values; a unit test compares them with upstream
`paretoflow_args.py`. A second unit test checks that the trained proxies and
flow model equal those of the upstream statements bit for bit, given the same
rows, seed and batches.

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
- **No true evaluations inside the sampler.** Upstream's sampler calls the
  true problem for a hypervolume that it prints. Here that call returns proxy
  predictions; the true objectives are queried only by the shared evaluator.
- **Selection inputs.** The sampler returns one design per weight vector,
  300 or more, and upstream's `get_N_non_dominated_solutions` keeps
  `output_size` of them. It gives the proxies denormalized designs, although
  they were trained on normalized ones, and ranks the negated predictions as
  if they were minimized. The default, `keep_upstream_selection: true`, calls
  the upstream function as it is. With `false` the proxies predict from
  normalized designs and the predictions are ranked as minimized objectives.
- **Rows of the last front.** That upstream function takes its row numbers
  from `get_N_nondominated_indices` of `off_moo_bench/utils.py`. At the
  pinned revision this function returns positions inside the last front as
  rows of the archive; upstream commit 03c0867 fixed it.
  `selection_indices_of_upstream_main` puts the function of upstream `main`
  (commit 64773b5) in place while the selection runs.
- **Discrete tasks.** Upstream's ParetoFlow stops with an error on the MO-NAS
  and sequence tasks (it unpacks three array dimensions from two-dimensional
  logits) and has no decoding for permutations. Here the integer designs are
  modelled as real vectors and the returned designs are decoded by
  `project_discrete_decisions`.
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
