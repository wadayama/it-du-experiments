"""Figure of the four basic topologies: MI versus iteration for 21 initial points.

Drawn strictly from experiments/access-verification/results/results.npz
(single link, virtual edge) and experiments/access-basic-topologies/results/
results.npz (diamond, two-hop relay).

Usage (from the project root):
    uv run python access/scripts/plot_basic.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Works both in the paper workspace (access/scripts/, figures in access/figures/)
# and in the public experiment repository (scripts/, figures in figures/).
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiments").is_dir())
FIGDIR = ROOT / "access/figures" if (ROOT / "access").is_dir() else ROOT / "figures"
VER = ROOT / "experiments/access-verification/results/results.npz"
BAS = ROOT / "experiments/access-basic-topologies/results/results.npz"
OUT = FIGDIR / "basic_topologies.pdf"
C_MAIN, C_RAND, C_REF = "#3b0f8f", "#b8a6d9", "#d8576b"

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 7, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})


def panel(ax, d, tag, title, ref=None, logx=False):
    n = len([k for k in d.files if k.startswith(f"{tag}_start") and k.endswith("_traj")])
    for i in range(n - 1, -1, -1):                       # deterministic initial point drawn last (on top)
        t = d[f"{tag}_start{i:02d}_traj"]
        x = np.arange(len(t))
        if logx:
            x, t = x[1:], t[1:]
        ax.plot(x, t, "-", color=C_MAIN if i == 0 else C_RAND, linewidth=1.0 if i == 0 else 0.5,
                label={0: "deterministic initial point", 1: "random initial points"}.get(i))
    if ref is not None:
        ax.axhline(ref, color=C_REF, linestyle="--", linewidth=0.7, label="closed-form optimum")
    if logx:
        ax.set_xscale("log")
    else:
        ax.set_xlim(0, None)
    top = max(float(d[f"{tag}_start{i:02d}_traj"].max()) for i in range(n))
    ax.set_ylim(0, 1.15 * max(top, ref or 0.0))          # headroom between the curves and the frame
    ax.set_title(title)
    ax.set_xlabel("iteration")
    return n


def main() -> None:
    v, b = np.load(VER), np.load(BAS)
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.95))
    panel(axes[0], v, "direct", "(a) single link", ref=float(v["waterfilling"]))
    panel(axes[1], b, "diamond", "(b) diamond", ref=float(b["diamond_reference"]))
    panel(axes[2], b, "relay", "(c) two-hop relay", logx=True)
    panel(axes[3], v, "virtual", "(d) virtual edge", ref=float(v["waterfilling"]))
    axes[0].set_ylabel("MI (nats)")
    fig.tight_layout(pad=0.3, w_pad=1.0, rect=(0.0, 0.1, 1.0, 1.0))
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index(x) for x in ("deterministic initial point", "random initial points", "closed-form optimum")]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=3, frameon=False,
               handlelength=1.6, columnspacing=1.4, handletextpad=0.5, borderaxespad=0.1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", dpi=300)
    fig.savefig(OUT.with_suffix(".preview.png"), bbox_inches="tight", dpi=300)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
