"""Experiment settings that every method family reads from one file.

The problems, the offline sample sizes, the seeds, the search budget and the
output folders are written once, in ``config_official_pool.yaml``.  The
primary methods, the classical baselines and D(best) read that file
themselves.  The DL/MOBO and the generative baselines have a configuration
file of their own for the settings of their methods; ``apply_shared_settings``
adds the settings of the experiment to it and refuses a file that repeats one
of them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

SHARED_CONFIG_PATH = Path(__file__).resolve().parent / "config_official_pool.yaml"

# Keys of a family configuration that the shared file supplies.
FAMILY_SHARED_KEYS = (
    "problems",
    "problem_names",
    "dataset_source",
    "training_sizes",
    "offline_sample_sizes",
    "offline_seeds",
    "optimization_seeds",
    "optimizer",
    "n_gen",
    "pop_size",
    "output_size",
    "output_dir",
    "subset_cache_dir",
)


def _resolved(value, base: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def load_shared_settings(path: Path | None = None) -> dict[str, Any]:
    """Read the settings of the experiment from the main configuration file.

    ``n_gen`` and ``pop_size`` are read as the main runner reads them: from
    ``sample_size_ablation`` and, when that block has none, from the top
    level.  ``pop_size`` is also the number of designs that a run submits.
    """

    import yaml

    path = Path(path or SHARED_CONFIG_PATH).resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    block = config.get("sample_size_ablation") or {}

    def budget(name):
        return block.get(name, config.get(name))

    values = {
        "problem_names": config.get("problem_names"),
        "sample_size_ablation.dataset_source": block.get("dataset_source"),
        "sample_size_ablation.offline_sample_sizes": block.get("offline_sample_sizes"),
        "sample_size_ablation.offline_seeds": block.get("offline_seeds"),
        "sample_size_ablation.optimization_seeds": block.get("optimization_seeds"),
        "sample_size_ablation.n_gen": budget("n_gen"),
        "sample_size_ablation.pop_size": budget("pop_size"),
        "sample_size_ablation.output_dir": block.get("output_dir"),
        "sample_size_ablation.subset_cache_dir": block.get("subset_cache_dir"),
    }
    missing = [name for name, value in values.items() if value in (None, [], "")]
    if missing:
        raise ValueError(f"{path} is missing the shared settings {missing}.")
    return {
        "path": path,
        "problems": [str(name) for name in values["problem_names"]],
        "dataset_source": str(values["sample_size_ablation.dataset_source"]),
        "training_sizes": [
            int(size) for size in values["sample_size_ablation.offline_sample_sizes"]
        ],
        "offline_seeds": [
            int(seed) for seed in values["sample_size_ablation.offline_seeds"]
        ],
        "optimization_seeds": [
            int(seed) for seed in values["sample_size_ablation.optimization_seeds"]
        ],
        "n_gen": int(values["sample_size_ablation.n_gen"]),
        "pop_size": int(values["sample_size_ablation.pop_size"]),
        "output_dir": _resolved(values["sample_size_ablation.output_dir"], path.parent),
        "subset_cache_dir": _resolved(
            values["sample_size_ablation.subset_cache_dir"], path.parent
        ),
    }


def apply_shared_settings(
    config: dict[str, Any], config_path: Path, shared_path: Path | None = None
) -> dict[str, Any]:
    """Add the settings of the experiment to a family configuration.

    The family configuration receives the keys that its runner reads:
    ``problems``, ``dataset_source``, ``training_sizes``, ``offline_seeds``,
    ``optimization_seeds``, ``optimizer`` (``n_gen`` and ``pop_size``),
    ``output_size`` (the designs that a run submits, ``pop_size``),
    ``output_dir`` and ``subset_cache_dir``.
    """

    shared = load_shared_settings(shared_path)
    repeated = sorted(set(config) & set(FAMILY_SHARED_KEYS))
    if repeated:
        raise ValueError(
            f"{config_path} sets {repeated}. These settings are shared by every "
            f"method and are written only in {shared['path']}."
        )
    config.update(
        problems=list(shared["problems"]),
        dataset_source=shared["dataset_source"],
        training_sizes=list(shared["training_sizes"]),
        offline_seeds=list(shared["offline_seeds"]),
        optimization_seeds=list(shared["optimization_seeds"]),
        optimizer={"n_gen": shared["n_gen"], "pop_size": shared["pop_size"]},
        output_size=shared["pop_size"],
        output_dir=str(shared["output_dir"]),
        subset_cache_dir=str(shared["subset_cache_dir"]),
    )
    return config
