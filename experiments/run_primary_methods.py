#!/usr/bin/env python3
"""Run the GPR/QR/BNN primary methods and their ablations."""

from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.run_all_methods import (  # noqa: E402
    DR_METHODS,
    EBU_DR_METHODS,
    EBU_ONLY_SORT_METHODS,
    NORMAL_METHODS,
    OPTIONAL_PRIMARY_METHODS,
    PRIMARY_EXPERIMENT_METHODS,
    fixed_group_main,
)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--list-methods" in argv:
        for category, methods in (
            ("normal", NORMAL_METHODS),
            ("dr", DR_METHODS),
            ("ebu_dr", EBU_DR_METHODS),
            ("ebu_only_sort", EBU_ONLY_SORT_METHODS),
        ):
            print(f"{category} ({len(methods)}):")
            for method in methods:
                note = "  (not in the default run)" if method in OPTIONAL_PRIMARY_METHODS else ""
                print(f"  {method}{note}")
        return 0
    return fixed_group_main(
        "primary methods",
        PRIMARY_EXPERIMENT_METHODS,
        argv,
        optional_methods=OPTIONAL_PRIMARY_METHODS,
    )


if __name__ == "__main__":
    raise SystemExit(main())
