"""Problem dimensions and nadir points of the Off-MOO-Bench tasks.

Every nadir point is the value the upstream problem class returns from
``get_nadir_point()`` (lamda-bbo/offline-moo); the upstream evaluation scales
it into the hypervolume reference point.  ``load_official_pool`` compares
these values with the loaded upstream task on every run.  Molecule is
two-objective, as in the bundled Off-MOO implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProblemSpec:
    n_var: int
    n_obj: int
    nadir_point: tuple[float, ...]
    family: str


PROBLEM_SPECS = {
    "zdt1": ProblemSpec(30, 2, (1.0, 7.8250663), "synthetic"),
    "zdt2": ProblemSpec(30, 2, (1.0, 9.74316166), "synthetic"),
    "zdt3": ProblemSpec(30, 2, (1.0, 9.83643758), "synthetic"),
    "zdt4": ProblemSpec(10, 2, (1.0, 273.25533168), "synthetic"),
    "zdt6": ProblemSpec(10, 2, (1.0, 9.34365208), "synthetic"),
    "omnitest": ProblemSpec(2, 2, (2.0, 2.0), "synthetic"),
    "vlmop1": ProblemSpec(1, 2, (4.0, 4.0), "synthetic"),
    "vlmop2": ProblemSpec(6, 2, (1.0, 1.0), "synthetic"),
    "vlmop3": ProblemSpec(2, 3, (10.0, 60.0, 1.0), "synthetic"),
    "dtlz1": ProblemSpec(7, 3, (507.46516068, 502.09050332, 516.68985527), "synthetic"),
    "dtlz2": ProblemSpec(10, 3, (2.51925352, 2.53011955, 2.66682285), "synthetic"),
    "dtlz3": ProblemSpec(10, 3, (1548.83497615, 1459.58638514, 1518.61926977), "synthetic"),
    "dtlz4": ProblemSpec(10, 3, (2.75747516, 2.57674881, 2.52558196), "synthetic"),
    "dtlz5": ProblemSpec(10, 3, (3.0, 3.0, 3.0), "synthetic"),
    "dtlz6": ProblemSpec(10, 3, (10.0, 10.0, 10.0), "synthetic"),
    "dtlz7": ProblemSpec(10, 3, (1.0, 1.0, 30.79227037), "synthetic"),
    "re21": ProblemSpec(4, 2, (2971.23988, 0.0485512338), "real"),
    "re22": ProblemSpec(3, 2, (829.079443, 2407217.25), "real"),
    "re23": ProblemSpec(4, 2, (713710.875, 1288669.78054), "real"),
    "re24": ProblemSpec(2, 2, (5997.8316325, 43.67584229), "real"),
    "re25": ProblemSpec(3, 2, (124.795202, 10038735.0), "real"),
    "re31": ProblemSpec(3, 3, (808.852742, 6893375.82, 6793450.0), "real"),
    "re32": ProblemSpec(4, 3, (290.661885, 16552.4628, 388265024.0), "real"),
    "re33": ProblemSpec(4, 3, (8.01164324, 8.83604223, 2343.29711914), "real"),
    "re34": ProblemSpec(5, 3, (1702.51811, 11.6807224, 0.263918844), "real"),
    "re35": ProblemSpec(7, 3, (7050.78959905, 1696.66697789, 397.83456421), "real"),
    "re36": ProblemSpec(4, 3, (10.21185714, 60.0, 0.97335988), "real"),
    "re37": ProblemSpec(4, 3, (0.98949120096, 0.956587924661, 0.987530948586), "real"),
    "mo-portfolio": ProblemSpec(20, 2, (0.29405603, -0.1361627), "real"),
    "molecule": ProblemSpec(32, 2, (0.0, 0.0), "real"),
    # Discrete tasks.  CVRP vectors hold the customers plus the depot, which
    # the upstream repair keeps in the first position.
    "bitsp20": ProblemSpec(20, 2, (12.23731232, 11.58497334), "discrete"),
    "bitsp50": ProblemSpec(50, 2, (24.1007843, 26.50193977), "discrete"),
    "bitsp100": ProblemSpec(100, 2, (48.83366013, 52.39511108), "discrete"),
    "tritsp20": ProblemSpec(20, 3, (11.38083839, 16.21029663, 10.02484703), "discrete"),
    "tritsp50": ProblemSpec(50, 3, (28.13719368, 39.39593506, 26.49636459), "discrete"),
    "tritsp100": ProblemSpec(100, 3, (51.48603821, 76.25702667, 50.1726265), "discrete"),
    "bikp50": ProblemSpec(50, 2, (-3.46616459, -4.13344097), "discrete"),
    "bikp100": ProblemSpec(100, 2, (-9.92121315, -11.35636044), "discrete"),
    "bicvrp20": ProblemSpec(21, 2, (12.5288353, 5.61969852), "discrete"),
    "bicvrp50": ProblemSpec(51, 2, (34.34570312, 8.17745972), "discrete"),
    "bicvrp100": ProblemSpec(101, 2, (46.15801239, 8.90400982), "discrete"),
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


def get_nadir_point(problem_name):
    """Nadir point of the upstream Off-MOO-Bench problem."""
    return np.asarray(get_problem_spec(problem_name).nadir_point, dtype=float)
