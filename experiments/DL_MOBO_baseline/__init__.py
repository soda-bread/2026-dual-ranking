"""Deep-learning and MOBO baselines adapted from Off-MOO-Bench."""

VALLINA_NAMES = (
    "End2End-Vallina",
    "MultiHead-Vallina",
    "MultipleModels-Vallina",
)
# In the order of the Off-MOO-Bench tables.
BASELINE_NAMES = (
    "End2End-Vallina",
    "End2End-GradNorm",
    "End2End-PcGrad",
    "MultiHead-Vallina",
    "MultiHead-GradNorm",
    "MultiHead-PcGrad",
    "MultipleModels-Vallina",
    "MultipleModels-COM",
    "MultipleModels-IOM",
    "MultipleModels-RoMA",
    "MultipleModels-ICT",
    "MultipleModels-TriMentoring",
    "MOBO-Vallina",
)
PROTOCOL_VERSION = "off_moo_dl_baselines_official_pool_v5"

__all__ = ["BASELINE_NAMES", "VALLINA_NAMES", "PROTOCOL_VERSION"]
