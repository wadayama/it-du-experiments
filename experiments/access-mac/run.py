"""Two-user MIMO MAC, weighted sum-rate: IEEE Access version.

Usage (from the repository root):

    uv run python experiments/access-mac/run.py

Runs the driver of experiments/mac-weighted-sum-rate (same model, inputs and starting
points) with this folder's config.yaml, which selects the Armijo line search,
and writes results/results.npz and results/metadata.json in this folder. The
results of experiments/mac-weighted-sum-rate (ITW 2027 version) are not touched.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "mac-weighted-sum-rate"

if __name__ == "__main__":
    sys.argv = [str(BASE / "run.py"), "--config", str(HERE / "config.yaml"),
                "--results-dir", str(HERE / "results")]
    runpy.run_path(str(BASE / "run.py"), run_name="__main__")
