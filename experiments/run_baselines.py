#!/usr/bin/env python3
"""Run the thirteen active baseline methods and the D(best) reference entry.

The GradNorm and PcGrad trainers of the End2End and MultiHead models,
MultipleModels-ICT and MultipleModels-TriMentoring are not part of the default
run; ``--methods`` selects them by name.
"""

from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.run_all_methods import (  # noqa: E402
    BASELINE_EXPERIMENT_METHODS,
    OPTIONAL_BASELINE_METHODS,
    REFERENCE_ENTRIES,
    fixed_group_main,
)


def main(argv=None):
    return fixed_group_main(
        "baselines",
        (*BASELINE_EXPERIMENT_METHODS, *REFERENCE_ENTRIES),
        argv,
        optional_methods=OPTIONAL_BASELINE_METHODS,
    )


if __name__ == "__main__":
    raise SystemExit(main())
