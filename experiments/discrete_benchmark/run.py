#!/usr/bin/env python3
"""Run the official discrete benchmarks with the primary sample sizes."""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None):
    from experiments.run_all import main as run_experiments

    return run_experiments(argv, discrete_benchmark=True)


if __name__ == "__main__":
    raise SystemExit(main())
