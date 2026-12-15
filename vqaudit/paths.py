"""Locations of the project directories, and the warning filter of the scripts.

The scripts read `data/` and write `results/` and `figures/` at the root of the
repository, whatever the directory they are launched from.
"""
from __future__ import annotations

import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"


def quiet_third_party_warnings() -> None:
    """Hide deprecation notices, which the dependencies raise in numbers.

    Every `DeprecationWarning` and `FutureWarning` is silenced, whichever
    module raises it. Numerical warnings and those of the solvers are left
    visible, because they say something about a result.
    """
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
