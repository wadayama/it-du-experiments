"""Write the table of the multi-hop ensemble (access/tables/ensemble_table.tex).

Every entry is computed from experiments/access-multihop-ensemble/results;
nothing is typed by hand. Usage (from the project root):

    uv run python access/scripts/make_ensemble_table.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Works both in the paper workspace (access/scripts/, table in access/tables/)
# and in the public experiment repository (scripts/, table in tables/).
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiments").is_dir())
TABDIR = ROOT / "access/tables" if (ROOT / "access").is_dir() else ROOT / "tables"
RESULTS = ROOT / "experiments/access-multihop-ensemble/results/results.npz"
OUT = TABDIR / "ensemble_table.tex"


def build() -> str:
    """Return the LaTeX rows (one per network, then a summary row)."""
    d = np.load(RESULTS)
    n = len(d["network_seeds"])
    rows, ratios = [], []
    for k in range(1, n + 1):
        p = f"net{k:02d}_"
        s, x = d[p + "scalar_final_U"], d[p + "matrix_final_U"]
        ratio = x[0] / s[0]                      # both from the deterministic initial point
        ratios.append(ratio)
        rows.append(f"{k} & {len(d[p + 'edges'])} ({int(d[p + 'n_skip_edges'])}) & "
                    f"{float(d[p + 'conventional_U']):.2f} & {s.min():.2f}--{s.max():.2f} & "
                    f"{x.min():.2f}--{x.max():.2f} & {ratio:.2f} \\\\")
    r = np.array(ratios)
    rows.append("\\midrule")
    rows.append(f"\\multicolumn{{6}}{{@{{}}r@{{}}}}{{Ratio (minimum / median / maximum): "
                f"{r.min():.2f} / {np.median(r):.2f} / {r.max():.2f}}} \\\\")
    rows.append("\\bottomrule")          # kept here: a rule after \input inside a tabular fails
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build())
    print(f"wrote {OUT}")
    print(build())
