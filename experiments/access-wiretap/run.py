"""MIMO wiretap channel, leakage-penalized objective: IEEE Access version.

Usage (from the repository root):

    uv run python experiments/access-wiretap/run.py

Runs the driver of experiments/wiretap-secrecy (same model, inputs and starting
points) with this folder's config.yaml, which selects the Armijo line search,
and writes results/results.npz and results/metadata.json in this folder. The
results of experiments/wiretap-secrecy (ITW 2027 version) are not touched.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "wiretap-secrecy"

if __name__ == "__main__":
    sys.argv = [str(BASE / "run.py"), "--config", str(HERE / "config.yaml"),
                "--results-dir", str(HERE / "results")]
    runpy.run_path(str(BASE / "run.py"), run_name="__main__")
