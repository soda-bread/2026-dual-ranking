#!/usr/bin/env python3
"""Compare Normal and EBU-DR across NSGA-II, NSGA-III, and SMS-EMOA at N=100."""

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--list-methods" in argv:
        from experiments.method_registry import OTHER_MOEA_METHODS

        print("other_MOEA methods:")
        for method in OTHER_MOEA_METHODS:
            print(f"  {method}")
        return 0

    from experiments.run_all import main as run_experiments

    return run_experiments(argv, other_moea=True)


if __name__ == "__main__":
    raise SystemExit(main())
