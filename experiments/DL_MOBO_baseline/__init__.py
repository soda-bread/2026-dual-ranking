"""Deep-learning and MOBO baselines adapted from Off-MOO-Bench."""

VALLINA_NAMES = (
    "End2End-Vallina",
    "MultiHead-Vallina",
    "MultipleModels-Vallina",
)
BASELINE_NAMES = (
    *VALLINA_NAMES,
    "MultipleModels-COM",
    "MOBO-Vallina",
)
PROTOCOL_VERSION = "off_moo_dl_baselines_official_pool_v3"

__all__ = ["BASELINE_NAMES", "VALLINA_NAMES", "PROTOCOL_VERSION"]
