"""Keep the population of selected generations so its metrics can be plotted.

The search only copies decision vectors.  They are scored after the run ends,
so neither the search nor its measured runtime changes.
"""

from __future__ import annotations

import json

import numpy as np
from pymoo.core.callback import Callback


# Generation 1 is the initial population.  With 100 generations the recorded
# ones are 1, 10, 20, ..., 100.
HISTORY_STEP = 10
# Result column that holds the recorded metrics of one run as JSON.
HISTORY_COLUMN = "generation_metrics"


def history_generations(n_gen, step=HISTORY_STEP):
    """Generations that are recorded: the first, every ``step``-th and the last."""

    n_gen, step = int(n_gen), int(step)
    if n_gen < 1 or step < 1:
        raise ValueError("The generation count and the recording step must be positive.")
    return tuple(sorted({1, n_gen, *range(step, n_gen + 1, step)}))


class PopulationSnapshots(Callback):
    """Copy the decisions and constraint violations of the selected generations."""

    def __init__(self, generations, *, use_population=True):
        super().__init__()
        self.generations = frozenset(int(generation) for generation in generations)
        self.use_population = bool(use_population)
        self.snapshots = {}

    def notify(self, algorithm):
        generation = int(algorithm.n_gen)
        if generation not in self.generations:
            return
        members = algorithm.pop if self.use_population else algorithm.opt
        if members is None or not len(members):
            return
        violation = members.get("CV")
        self.snapshots[generation] = {
            "X": np.array(members.get("X"), dtype=float, copy=True),
            "CV": None if violation is None else np.array(violation, dtype=float, copy=True),
        }


class CallbackChain(Callback):
    """Run several pymoo callbacks in order; pymoo itself accepts one."""

    def __init__(self, *callbacks):
        super().__init__()
        self.callbacks = tuple(callback for callback in callbacks if callback is not None)

    def notify(self, algorithm):
        for callback in self.callbacks:
            callback(algorithm)


def collect_history(snapshots, score, *, known=None):
    """Score every snapshot and return the metrics as lists by generation.

    ``score(snapshot)`` returns a dict of numbers and may raise when a
    generation has no solution that can be scored; that generation is recorded
    with empty values.  ``known`` maps a generation to metrics that were
    already computed, so the final population is not evaluated twice.
    """

    known = known or {}
    scored = {}
    for generation in sorted(snapshots):
        if generation in known:
            scored[generation] = dict(known[generation])
            continue
        try:
            scored[generation] = dict(score(snapshots[generation]))
        except Exception:
            scored[generation] = {}
    names = list(dict.fromkeys(name for values in scored.values() for name in values))
    history = {"generation": [int(generation) for generation in scored]}
    for name in names:
        history[name] = [_plain(values.get(name)) for values in scored.values()]
    return history


def _plain(value):
    """A JSON value: a count, a finite number, or null."""
    if value is None:
        return None
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    value = float(value)
    return value if np.isfinite(value) else None


def history_to_json(history):
    """Text of the result column; empty when nothing was recorded."""
    if not history or not history.get("generation"):
        return ""
    return json.dumps(history, allow_nan=False)


def history_from_json(text):
    """Recorded metrics of one result row, or ``None`` when the row has none."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    text = str(text).strip()
    if not text:
        return None
    try:
        history = json.loads(text)
    except ValueError:
        return None
    if not isinstance(history, dict) or not history.get("generation"):
        return None
    count = len(history["generation"])
    if any(not isinstance(values, list) or len(values) != count for values in history.values()):
        return None
    return history
