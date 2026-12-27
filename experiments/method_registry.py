"""Dependency-free method registry shared by all experiment entry points."""

from dataclasses import dataclass


# The reference entry of Off-MOO-Bench: the best solutions already in the
# offline data.  It is scored by experiments/d_best.py and is not a method.
D_BEST_METHOD = "D(best)"


@dataclass(frozen=True)
class MethodSpec:
    name: str
    family: str
    category: str = "normal"
    optimizer_name: str = "NSGA-II"


METHOD_REGISTRY = {
    spec.name: spec
    for spec in (
        MethodSpec("GPR-RBF + NSGA-II", "gpr_rbf", "normal"),
        MethodSpec("GPR-Matern + NSGA-II", "gpr_matern", "normal"),
        MethodSpec("QR + NSGA-II", "qr", "normal"),
        MethodSpec("BNN + NSGA-II", "bnn", "normal"),
        MethodSpec("GPR-RBF + NSGA-II + DR", "gpr_rbf", "dr"),
        MethodSpec("GPR-Matern + NSGA-II + DR", "gpr_matern", "dr"),
        MethodSpec("QR + NSGA-II + DR", "qr", "dr"),
        MethodSpec("BNN + NSGA-II + DR", "bnn", "dr"),
        MethodSpec("GPR-RBF + NSGA-II + EBU-DR", "gpr_rbf", "ebu_dr"),
        MethodSpec("GPR-Matern + NSGA-II + EBU-DR", "gpr_matern", "ebu_dr"),
        MethodSpec("QR + NSGA-II + EBU-DR", "qr", "ebu_dr"),
        MethodSpec("BNN + NSGA-II + EBU-DR", "bnn", "ebu_dr"),
        MethodSpec("GPR-RBF + NSGA-II + EBU-only-ori-sorting", "gpr_rbf", "ebu_only_sort"),
        MethodSpec("GPR-Matern + NSGA-II + EBU-only-ori-sorting", "gpr_matern", "ebu_only_sort"),
        MethodSpec("QR + NSGA-II + EBU-only-ori-sorting", "qr", "ebu_only_sort"),
        MethodSpec("BNN + NSGA-II + EBU-only-ori-sorting", "bnn", "ebu_only_sort"),
        MethodSpec("XGBoost + NSGA-II", "xgboost", "hidden"),
        MethodSpec("WeightedEnsemble L2 + NSGA-II", "ensemble", "hidden"),
        MethodSpec("TGPR-MO", "tgpr_mo", "baseline"),
        MethodSpec("DDMOEA-GAN", "ddmoea_gan", "baseline"),
        MethodSpec("Prob-RVEA", "prob_rvea", "baseline"),
        MethodSpec("Prob-MOEA/D", "prob_moead", "baseline"),
        MethodSpec("TabPFN + NSGA-II", "tabpfn", "hidden"),
    )
}

BASELINE_FAMILIES = {"prob_rvea", "prob_moead", "tgpr_mo", "ddmoea_gan"}

NORMAL_METHODS = tuple(
    spec.name for spec in METHOD_REGISTRY.values() if spec.category == "normal"
)
DR_METHODS = tuple(
    spec.name for spec in METHOD_REGISTRY.values() if spec.category == "dr"
)
EBU_DR_METHODS = tuple(
    spec.name for spec in METHOD_REGISTRY.values() if spec.category == "ebu_dr"
)
EBU_ONLY_SORT_METHODS = tuple(
    spec.name for spec in METHOD_REGISTRY.values() if spec.category == "ebu_only_sort"
)

# Registered and selectable with --methods, but part of no default plan, on
# the user's decision: EBU-DR, its sorting ablation EBU-only-ori-sorting, and
# every method of the BNN family.  The default primary run is Normal and DR
# with GPR-RBF, GPR-Matern and QR.
OPTIONAL_PRIMARY_CATEGORIES = ("ebu_dr", "ebu_only_sort")
OPTIONAL_PRIMARY_FAMILIES = ("bnn",)
OPTIONAL_PRIMARY_METHODS = tuple(
    spec.name
    for spec in METHOD_REGISTRY.values()
    if spec.category in OPTIONAL_PRIMARY_CATEGORIES
    or spec.family in OPTIONAL_PRIMARY_FAMILIES
)

OTHER_MOEA_METHODS = {
    method: METHOD_REGISTRY[method] for method in (*NORMAL_METHODS, *EBU_DR_METHODS)
}
for optimizer_name in ("NSGA-III", "SMS-EMOA"):
    for method in (*NORMAL_METHODS, *EBU_DR_METHODS):
        spec = METHOD_REGISTRY[method]
        name = method.replace("NSGA-II", optimizer_name)
        OTHER_MOEA_METHODS[name] = MethodSpec(name, spec.family, spec.category, optimizer_name)
ALL_METHOD_SPECS = {**METHOD_REGISTRY, **OTHER_MOEA_METHODS}

# These implementations remain registered and can be selected explicitly, but
# are temporarily excluded from the default experiment plan.
DEFAULT_DISABLED_METHODS = (
    "TabPFN + NSGA-II",
    "WeightedEnsemble L2 + NSGA-II",
    "XGBoost + NSGA-II",
)

__all__ = [
    "ALL_METHOD_SPECS",
    "BASELINE_FAMILIES",
    "DEFAULT_DISABLED_METHODS",
    "DR_METHODS",
    "EBU_DR_METHODS",
    "EBU_ONLY_SORT_METHODS",
    "METHOD_REGISTRY",
    "MethodSpec",
    "NORMAL_METHODS",
    "OPTIONAL_PRIMARY_CATEGORIES",
    "OPTIONAL_PRIMARY_FAMILIES",
    "OPTIONAL_PRIMARY_METHODS",
    "OTHER_MOEA_METHODS",
]
