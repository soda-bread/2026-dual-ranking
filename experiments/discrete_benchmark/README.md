# Discrete benchmark

The discrete Off-MOO-Bench tasks that have at most three objectives and at most 100 items are part of the default problem suite: `experiments/run_primary_methods.py` and `experiments/run_baselines.py` run them together with the continuous problems and write to `output/`. The primary entry runs `NSGA-II` and `NSGA-II + DR` with GPR-RBF, GPR-Matérn, and QR on them; `NSGA-II + EBU-DR` and the BNN methods run when they are selected with `--methods`. This page describes the tasks, their assets, and the two entries that run the discrete tasks alone. The runner uses the offline sample sizes and seeds in `experiments/config_official_pool.yaml`. By default it runs $N \in \{50,100,200,400,1000\}$, with 100 matched seed combinations per method, problem, and size, and 10,000 surrogate evaluations per run.

| Family | Problems | Decision variables |
|---|---|---|
| MOCO | BiTSP20/50/100, TriTSP20/50/100, BiKP50/100, BiCVRP20/50/100 | one permutation; CVRP vectors also hold the depot |
| MO-NAS | C10MOP1/2/3/8/9, IN1KMOP1-8, NASBench201Test | 5 to 34 categorical architecture genes |
| Scientific design | Regex, ZINC, RFP | four integer edit coordinates |

The default suite is the 27 problems other than RFP. Every problem class, instance, and dataset comes from `external/offline-moo`; `src/discrete_benchmark.py` only connects them to pymoo 0.6.

Use the [official revised data folders](https://drive.google.com/drive/folders/1vcrumexX2LcUDmeMtZnyRz3TX1M020xc). Place one folder per problem under `external/offline-moo/data/`: `bi_tsp_{20,50,100}`, `tri_tsp_{20,50,100}`, `bi_kp_{50,100}`, `bi_cvrp_{20,50,100}`, `c10mop{1,2,3,8,9}`, `in1kmop{1,...,8}`, `nb201_test`, `regex`, `zinc`, and `rfp`. Keep the official training and test arrays and the `_fronts.json` file in each folder. The one exception is `in1kmop2/in1kmop2-y-0.npy`: take it from `in1kmop2` in the [earlier official folder](https://drive.google.com/drive/folders/1LskxxyUodHmDZtuCXM9F8kwAFOWmU0sL) (`data_old`; see the IN1KMOP2 item below). Its SHA-256 is `94a34b6822c8e02253d454f1560ab59342546d242a54bb0d47ad4b2fae9533a8`. The pinned Offline-MOO checkout supplies the permutation instances and the Regex and ZINC oracle objects.

From the project root, activate the existing experiment environment. Install the additional oracle packages with:

```bash
python -m pip install -r experiments/discrete_benchmark/requirements.txt
```

The MO-NAS oracles query EvoXBench. Download the database and data archives linked from `external/offline-moo/README.md` and unpack them so that `external/offline-moo/off_moo_bench/problem/mo_nas/database/db.sqlite3` exists and `external/offline-moo/off_moo_bench/problem/mo_nas/data/` holds the `nb101`, `nb201`, `nats`, `darts`, `resnet`, `transformer`, and `mnv3` folders. Together they take about 4 GB. Importing `off_moo_bench` records both paths in `~/.config/evoxbench/config.json`.

RFP is registered but left out of the default suite because upstream does not ship its oracle. Generate `proxy_rfp_problem.pkl` with FoldX as described in `external/offline-moo/README.md`, place it in `external/offline-moo/off_moo_bench/problem/lambo/data/experiments/test/`, confirm it against the official data with `check_oracles.py --problems rfp`, and then select it with `--problems rfp`.

The permutation tasks use order crossover and inversion mutation. The TSP and CVRP tasks rotate tours to start at node zero. Regex, ZINC, and RFP use the integer edit coordinates from the official datasets and the LaMBO local mutation port for pymoo 0.6. The MO-NAS tasks use the settings of upstream `get_genetic_operator`, ported from pymoo 0.5: SBX with mating probability 1.0 and $\eta = 30$, polynomial mutation with per-variable probability 0.9 and $\eta = 20$, and one rounding repair after both. The official task classes compute the true objectives. The compatibility loader supplies the original serialized transformation and adapts legacy pickle references.

## Properties of the upstream MO-NAS tasks

These come from Off-MOO-Bench and EvoXBench themselves and apply to every method alike.

- **Search-time data, test-time oracle.** The error column of the official datasets is EvoXBench's search-time value (validation error of one noisy trial), while the upstream oracles return the test error. HV normalized by the official pool therefore shifts. Evaluating the official first front with the oracle changes its HV from 1.08 to 0.66 on IN1KMOP1, from 1.06 to 0.67 on IN1KMOP3, from 0.89 to 0.38 on IN1KMOP7, from 0.77 to 0.40 on IN1KMOP8, and from 1.08 to 1.51 on C10MOP3. It moves by at most 0.1 on the other tasks.
- **IN1KMOP2.** The training labels come from the earlier official release (`data_old`), because the labels in the revised release (`data_fix_250528`) do not belong to the training designs. The designs and the test arrays are identical in both releases. On 5,000 random training rows the rank correlation between the stored and the oracle value is 0.989 (first objective) and 0.994 (second) with the earlier labels, and 0.000 and $-0.018$ with the revised ones. The revised second objective is on the parameter-count scale ($6.6\times10^6$ to $4.0\times10^7$), while the earlier labels, the test rows, and the oracle are on the FLOPs scale ($6\times10^8$ to $1.2\times10^{10}$). Results computed with the revised labels must be deleted before a rerun: the resume check does not detect the change.
- **Random draws inside the oracle.** EvoXBench draws the training trial behind a NASBench201Test error, and the unused genes of skipped ResNet50 and MobileNetV3 layers (IN1KMOP1-3, IN1KMOP7, IN1KMOP8), from the global numpy and `random` generators. The adapter seeds both from the architecture and restores them afterwards, so each architecture has one reproducible objective vector.
- **NASBench201Test.** The upstream dataset class passes a keyword that its base class rejects, and the problem class keeps the default $[0, 1]$ bounds. The adapter runs the same base initializer on the same files and reads the bounds from the EvoXBench search space. Most of its official error values are not entries of the EvoXBench table, but the HV of the official first front differs by less than 0.1% between the two.
- **Invalid architectures.** About a quarter of randomly sampled NAS-Bench-101 encodings (C10MOP1, C10MOP2) are not valid cells. Upstream returns infinity for them and they are dropped before scoring, so `number_of_feasible_solutions` can be below the population size.

To run the discrete tasks alone, with their own output folder:

```bash
python -u experiments/discrete_benchmark/run.py --dry-run
python -u experiments/discrete_benchmark/run.py --max-workers 70 --resume
```

Use `--problems` to run a subset, for example `--problems BiTSP20,TriTSP20,BiKP50,BiCVRP20` or `--problems C10MOP1,C10MOP2,C10MOP3`. Results and candidate archives are written under `output/discrete_benchmark/`. Each surrogate and ranking method has one result CSV covering all requested problems. Resume reads the same result CSVs and associated candidate archives.

## Baselines

`run_baselines.py` runs its thirteen baselines and the `D(best)` reference entry on these tasks as part of its default suite. `run_baselines.py --discrete` runs them on the discrete tasks alone and writes to `output/discrete_benchmark/`, the folder of the discrete primary entry. The runner uses the existing baseline configs for the five offline sample sizes (50, 100, 200, 400, and 1000), the 100 matched seed combinations per size, and each method's training and search budget. Use `--methods` or `--problems` to select a subset.

```bash
python -u experiments/run_baselines.py --discrete --dry-run
python -u experiments/run_baselines.py --discrete --max-workers 70 --resume
```

TGPR-MO, DDMOEA-GAN, Prob-RVEA and Prob-MOEA/D use the discrete operators described above. The neural baselines search permutations directly and use normalized logits where applicable. End2End-GradNorm, End2End-PcGrad, MultiHead-GradNorm, MultiHead-PcGrad, MultipleModels-ICT and MultipleModels-TriMentoring are not part of the default run and are selected with `--methods`. MOBO-Vallina follows Off-MOO's discrete GP and lower-confidence-bound search: the order kernel for permutation tasks, the transformed categorical kernel for the sequence and MO-NAS tasks, min-max objectives, and the GP training rows that the upstream code selects. NSGA-II searches the LCB with the same discrete operators and eliminates duplicates, as upstream does; it runs the 100 generations of every search of the experiment, where upstream runs 200. Earlier MOBO results have a different protocol version and are rerun by `--resume`. PCD and ParetoFlow generate in continuous coordinates. Before scoring, they rank coordinates to recover permutations, or round and clamp the edit coordinates or architecture genes to their allowed values. DDMOEA-GAN uses the same projection for its synthetic training inputs.

The three Vallina models, End2End and MultiHead with GradNorm and PcGrad, and
MultipleModels-COM, -IOM, -RoMA, -ICT and -TriMentoring
use the official logit encoder on discrete tasks that support it. The
neural baselines use the 90/10 training and validation split without data
pruning. Permutations enter their models without normalization. See
[the neural baseline protocol](../DL_MOBO_baseline/README.md#neural-training-and-search).

With `--discrete`, the output root is `output/discrete_benchmark/`. Every method has one raw result file under `results/`, for example `results/results_tgpr_mo.csv`, `results/results_prob_rvea.csv` and `results/results_multihead_vallina.csv`. Each `candidate_file` path is relative to the output root. With `--resume`, saved successful rows with candidate archives are skipped. Failed rows, missing rows, and rows with missing archives are run again.

## Server files and Slurm submission

Sync the current `src/` and `experiments/` source trees and the root `requirements.txt`. Include `experiments/discrete_benchmark/run_baselines.sbatch` and the vendored Prob-RVEA/Prob-MOEA-D and TGPR-MO packages under `experiments/baseline/`. Copy the working-tree versions of the source files, including the new discrete adapter files.

Use the pinned `external/offline-moo` checkout at `1f62a521a171b94ab90e73715a272931f42a1395`. If the server has a Git checkout of this project, run `git submodule update --init external/offline-moo` there. Otherwise copy the submodule code to the same relative path. The permutation `.pt` instances and the Regex and ZINC oracle `.pkl` files live in that checkout. Separately copy the official data folders listed above to `external/offline-moo/data/`, and the EvoXBench `database` and `data` directories to `external/offline-moo/off_moo_bench/problem/mo_nas/`. Git does not carry these three paths, because the upstream `.gitignore` excludes them. Each data folder contains the train and test `x` and `y` arrays and its `_fronts.json` file.

Create the virtual environment on the server from the project root. A new run needs only the code, the official datasets, and the EvoXBench assets. A resumed run also needs the original `node-*` result directories and the candidate archives referenced by their CSVs. Preserve the shared `experiments/data_subsets/` directory if it is already available on the server.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install -r requirements.txt -r experiments/discrete_benchmark/requirements.txt
.venv/bin/python experiments/run_baselines.py --discrete --check-environment
```

Check the uploaded assets before submitting jobs.

```bash
.venv/bin/python experiments/discrete_benchmark/check_oracles.py
```

The command builds the 27 default oracles, evaluates the first 50 official training designs twice, and prints the largest gap to the official objective values as a fraction of each objective's range. Expect gaps near zero for the MOCO, Regex, and ZINC tasks, and the offsets described above for the MO-NAS tasks. It exits with status 1 if an oracle cannot be built or is not repeatable. Pass `--problems` to check a subset, RFP, or Molecule.

The Slurm array runs five jobs, each requesting one node and 72 CPUs. Each method runs on one node with its full configured problem, sample-size, and seed grid. Each array index writes to `output/discrete_benchmark/baselines/node-<index>/`. Submit from the project root and pass any account, partition, memory, or wall-time settings required by the cluster to `sbatch`.

```bash
# Preview one array slot without submitting it.
SLURM_ARRAY_TASK_ID=1 bash experiments/discrete_benchmark/run_baselines.sbatch --dry-run

# Submit all five slots, or replace the array range with the slots to resume.
sbatch experiments/discrete_benchmark/run_baselines.sbatch
sbatch --array=1,4 experiments/discrete_benchmark/run_baselines.sbatch
```

On independently managed servers, start the same script once per server and assign `SLURM_ARRAY_TASK_ID=1` through `5`.

```bash
SLURM_ARRAY_TASK_ID=1 bash experiments/discrete_benchmark/run_baselines.sbatch
```

Summarize all five output directories after the jobs finish.

```bash
root=output/discrete_benchmark/baselines
.venv/bin/python experiments/sample_size_summary.py \
    --input-dir "$root/node-1" --input-dir "$root/node-2" \
    --input-dir "$root/node-3" --input-dir "$root/node-4" \
    --input-dir "$root/node-5" --output-dir "$root/summary"
```

From a separate 72-CPU allocation, run the two GPR-RBF reference methods in the primary runner.

```bash
.venv/bin/python -u experiments/discrete_benchmark/run.py \
    --methods 'GPR-RBF + NSGA-II,GPR-RBF + NSGA-II + EBU-DR' \
    --max-workers 72 --resume
```
