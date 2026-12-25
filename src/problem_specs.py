"""Problem dimensions and HV reference points from Xue et al. (2024).

The source values are reported in Tables 3 and 6 and Appendix B of
``paper/xue24b.pdf``.  Molecule is treated as two-objective because Appendix
B.5, its reported reference point, and the bundled Off-MOO implementation are
all two-objective (despite Table 1 listing three objectives).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProblemSpec:
    n_var: int
    n_obj: int
    reference_point: tuple[float, ...]
    family: str


PROBLEM_SPECS = {
    "zdt1": ProblemSpec(30, 2, (1.10, 8.58), "synthetic"),
    "zdt2": ProblemSpec(30, 2, (1.10, 9.59), "synthetic"),
    "zdt3": ProblemSpec(30, 2, (1.10, 8.74), "synthetic"),
    "zdt4": ProblemSpec(10, 2, (1.10, 300.42), "synthetic"),
    "zdt6": ProblemSpec(10, 2, (1.07, 10.27), "synthetic"),
    "omnitest": ProblemSpec(2, 2, (2.40, 2.40), "synthetic"),
    "vlmop1": ProblemSpec(1, 2, (4.0, 4.0), "synthetic"),
    "vlmop2": ProblemSpec(6, 2, (1.10, 1.10), "synthetic"),
    "vlmop3": ProblemSpec(2, 3, (9.07, 66.62, 0.23), "synthetic"),
    "dtlz1": ProblemSpec(7, 3, (558.21, 552.30, 568.36), "synthetic"),
    "dtlz2": ProblemSpec(10, 3, (2.77, 2.78, 2.93), "synthetic"),
    "dtlz3": ProblemSpec(10, 3, (1703.72, 1605.54, 1670.48), "synthetic"),
    "dtlz4": ProblemSpec(10, 3, (3.03, 2.83, 2.78), "synthetic"),
    "dtlz5": ProblemSpec(10, 3, (2.65, 2.61, 2.70), "synthetic"),
    "dtlz6": ProblemSpec(10, 3, (9.80, 9.78, 9.78), "synthetic"),
    "dtlz7": ProblemSpec(10, 3, (1.10, 1.10, 33.43), "synthetic"),
    "re21": ProblemSpec(4, 2, (3144.44, 0.05), "real"),
    "re22": ProblemSpec(3, 2, (829.08, 2407217.25), "real"),
    "re23": ProblemSpec(4, 2, (713710.88, 1288669.78), "real"),
    "re24": ProblemSpec(2, 2, (5997.83, 43.67), "real"),
    "re25": ProblemSpec(3, 2, (124.79, 10038735.00), "real"),
    "re31": ProblemSpec(3, 3, (808.85, 6893375.82, 6793450.00), "real"),
    "re32": ProblemSpec(4, 3, (290.66, 16552.46, 388265024.00), "real"),
    "re33": ProblemSpec(4, 3, (8.01, 8.84, 2343.30), "real"),
    "re34": ProblemSpec(5, 3, (1702.52, 11.68, 0.26), "real"),
    "re35": ProblemSpec(7, 3, (7050.79, 1696.67, 397.83), "real"),
    "re36": ProblemSpec(4, 3, (10.21, 60.00, 0.97), "real"),
    "re37": ProblemSpec(4, 3, (0.99, 0.96, 0.99), "real"),
    "mo-portfolio": ProblemSpec(20, 2, (0.29, -0.13), "real"),
    "molecule": ProblemSpec(32, 2, (0.09, 0.04), "real"),
    # Discrete tasks: dimensions and nadir points as declared by the upstream
    # Off-MOO-Bench problem classes.  CVRP vectors hold the customers plus the
    # depot, which the upstream repair keeps in the first position.
    "bitsp20": ProblemSpec(20, 2, (12.23731232, 11.58497334), "discrete"),
    "bitsp50": ProblemSpec(50, 2, (24.1007843, 26.50193977), "discrete"),
    "bitsp100": ProblemSpec(100, 2, (48.83366013, 52.39511108), "discrete"),
    "tritsp20": ProblemSpec(20, 3, (11.38083839, 16.21029663, 10.02484703), "discrete"),
    "tritsp50": ProblemSpec(50, 3, (28.13719368, 39.39593506, 26.49636459), "discrete"),
    "tritsp100": ProblemSpec(100, 3, (51.48603821, 76.25702667, 50.1726265), "discrete"),
    "bikp50": ProblemSpec(50, 2, (-3.46616459, -4.13344097), "discrete"),
    "bikp100": ProblemSpec(100, 2, (-9.92121315, -11.35636044), "discrete"),
    "bicvrp20": ProblemSpec(21, 2, (30.0, 4.0), "discrete"),
    "bicvrp50": ProblemSpec(51, 2, (45.0, 4.0), "discrete"),
    "bicvrp100": ProblemSpec(101, 2, (80.0, 4.0), "discrete"),
    "regex": ProblemSpec(4, 3, (0.64954899, 0.7886475, 0.73789501), "discrete"),
    "zinc": ProblemSpec(4, 2, (1.36227612, 2.25588286), "discrete"),
    "rfp": ProblemSpec(4, 2, (4.0, 4.0), "discrete"),
    # MO-NAS tasks with at most three objectives (Xue et al., Tables 4 and 5).
    "nasbench201test": ProblemSpec(6, 3, (90.288, 1.531546, 11.69270039), "discrete"),
    "c10mop1": ProblemSpec(26, 2, (3.49158645e-01, 3.13890660e07), "discrete"),
    "c10mop2": ProblemSpec(26, 3, (9.04947914e-01, 3.05153380e07, 8.96841524e09), "discrete"),
    "c10mop3": ProblemSpec(5, 3, (23.11200001, 0.713674, 274.399882), "discrete"),
    "c10mop8": ProblemSpec(32, 2, (2.60839215e-01, 1.55274600e06), "discrete"),
    "c10mop9": ProblemSpec(32, 3, (2.71840124e-01, 1.48977000e06, 2.46631744e08), "discrete"),
    "in1kmop1": ProblemSpec(25, 2, (2.8064380e-01, 3.9453704e07), "discrete"),
    "in1kmop2": ProblemSpec(25, 2, (2.79503105e-01, 1.15401719e10), "discrete"),
    "in1kmop3": ProblemSpec(25, 3, (2.80709580e-01, 3.86586880e07, 1.26246722e10), "discrete"),
    "in1kmop4": ProblemSpec(34, 2, (1.83413892e-01, 7.24852720e07), "discrete"),
    "in1kmop5": ProblemSpec(34, 2, (1.83367384e-01, 1.48670599e10), "discrete"),
    "in1kmop6": ProblemSpec(34, 3, (1.83166683e-01, 7.09963360e07, 1.47570987e10), "discrete"),
    "in1kmop7": ProblemSpec(21, 2, (2.64243178e-01, 9.97696000e06), "discrete"),
    "in1kmop8": ProblemSpec(21, 3, (2.65494391e-01, 1.00460160e07, 1.33675395e09), "discrete"),
}

DISCRETE_BENCHMARK_PROBLEMS = tuple(
    name for name, spec in PROBLEM_SPECS.items() if spec.family == "discrete"
)
# RFP needs an oracle that upstream generates with FoldX and does not ship, so
# default suites leave it out; request it explicitly once that file exists.
DISCRETE_DEFAULT_PROBLEMS = tuple(
    name for name in DISCRETE_BENCHMARK_PROBLEMS if name != "rfp"
)


PROBLEM_ALIASES = {
    "mo_portfolio": "mo-portfolio",
    "portfolio": "mo-portfolio",
    "portfolio-exact-v0": "mo-portfolio",
    "molecule-exact-v0": "molecule",
    **{f"{name}-exact-v0": name for name in DISCRETE_BENCHMARK_PROBLEMS},
    **{f"bi-tsp-{size}": f"bitsp{size}" for size in (20, 50, 100)},
    **{f"tri-tsp-{size}": f"tritsp{size}" for size in (20, 50, 100)},
    **{f"bi-kp-{size}": f"bikp{size}" for size in (50, 100)},
    **{f"bi-cvrp-{size}": f"bicvrp{size}" for size in (20, 50, 100)},
    "nb201-test": "nasbench201test",
    "nas-bench-201-test": "nasbench201test",
    **{f"c-10/mop{number}": f"c10mop{number}" for number in (1, 2, 3, 8, 9)},
    **{f"in-1k/mop{number}": f"in1kmop{number}" for number in range(1, 9)},
    **{
        f"re{number}-exact-v0": f"re{number}"
        for number in (*range(21, 26), *range(31, 38))
    },
}


BENCHMARK_PROBLEMS = tuple(
    name for name, spec in PROBLEM_SPECS.items() if spec.family == "synthetic"
)
REAL_WORLD_PROBLEMS = tuple(
    name for name, spec in PROBLEM_SPECS.items() if spec.family == "real"
)
EXPERIMENT_PROBLEMS = BENCHMARK_PROBLEMS + REAL_WORLD_PROBLEMS


def canonical_problem_name(problem_name):
    name = str(problem_name).strip().lower().replace("_", "-")
    return PROBLEM_ALIASES.get(name, name)


def problem_search_protocol(version, problem_name, *, re22_revision=1, discrete_revision=1):
    name = canonical_problem_name(problem_name)
    if name == "re22":
        return f"{version}+re22_positive_x2_v{re22_revision}"
    if name in DISCRETE_BENCHMARK_PROBLEMS:
        return f"{version}+discrete_benchmark_v{discrete_revision}"
    return version


def get_problem_spec(problem_name):
    name = canonical_problem_name(problem_name)
    try:
        return PROBLEM_SPECS[name]
    except KeyError as error:
        raise ValueError(f"Problem settings are not configured for '{problem_name}'.") from error


def get_paper_reference_point(problem_name):
    return np.asarray(get_problem_spec(problem_name).reference_point, dtype=float)
