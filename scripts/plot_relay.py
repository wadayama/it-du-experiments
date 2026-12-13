"""ITW 2027 Fig. (multi-hop relay network): two side-by-side panels, drawn strictly
from experiments/access-multihop/results/results.npz.

(a) the network (sources left, sink right); edges that skip a layer are dashed.
(b) objective versus iteration (log axis) for matrix AF and optimized scalar AF,
    all starts, with the level of full-power scalar AF (no optimization). A dot
    marks a run that terminated before the budget because no step increased the
    objective in double precision.

Usage (from the project root):
    uv run python access/scripts/plot_relay.py
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

# Works both in the paper workspace (access/scripts/, figures in access/figures/)
# and in the public experiment repository (scripts/, figures in figures/).
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiments").is_dir())
FIGDIR = ROOT / "access/figures" if (ROOT / "access").is_dir() else ROOT / "figures"
NPZ = ROOT / "experiments/access-multihop/results/results.npz"
OUT = FIGDIR / "multihop_relay.pdf"
NAME = "w21"                      # the problem shown in the paper: w = (2, 1)
C_MATRIX, C_SCALAR = "#3b0f8f", "#d8576b"   # two ends of the palette used in the MAC figure

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 7, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.35, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
})


def draw_network(ax, d) -> None:
    edges, layer = d["edges"], d["layer"]
    sources, relays, sink = [int(x) for x in d["sources"]], [int(x) for x in d["relays"]], int(d["sink"])
    by_layer: dict[int, list[int]] = {}
    for n, ell in enumerate(layer):
        by_layer.setdefault(int(ell), []).append(n)
    pos = {}
    for ell, nodes in by_layer.items():
        for k, n in enumerate(sorted(nodes)):
            pos[n] = (float(ell), k - (len(nodes) - 1) / 2.0)

    for child, parent in edges:
        child, parent = int(child), int(parent)
        skip = int(layer[child] - layer[parent]) >= 2
        ax.add_patch(FancyArrowPatch(
            pos[parent], pos[child], arrowstyle="-|>", mutation_scale=5,
            connectionstyle="arc3,rad=0",
            linestyle=(0, (3, 2)) if skip else "-",
            color=C_SCALAR if skip else "0.2", linewidth=0.55 if skip else 0.4,
            shrinkA=3.6, shrinkB=3.6, zorder=1))
    ax.scatter([pos[n][0] for n in relays], [pos[n][1] for n in relays], s=34, color="0.85",
               edgecolors="k", linewidths=0.4, zorder=2)
    ends = sources + [sink]
    ax.scatter([pos[n][0] for n in ends], [pos[n][1] for n in ends], marker="s", s=34,
               color="white", edgecolors="k", linewidths=0.6, zorder=2)
    for n, lab in zip(ends, (r"$s_1$", r"$s_2$", r"$t$")):
        above = pos[n][1] >= 0
        ax.annotate(lab, pos[n], textcoords="offset points", xytext=(0, 6 if above else -6),
                    ha="center", va="bottom" if above else "top", fontsize=7)
    ax.set_title("(a) network")
    ax.set_xlabel("layer")
    ax.set_xticks(sorted(by_layer))
    ax.set_yticks([])
    ax.set_xlim(-0.5, float(layer.max()) + 0.5)
    ax.set_ylim(-1.55, 1.55)


def draw_objective(ax, d) -> None:
    n_starts = len(d[f"{NAME}_matrix_final_U"])
    # iteration budget = length of the longest run; a shorter run terminated by itself
    xmax = max(len(d[f"{NAME}_{st}_start{s:02d}_U"]) - 1
               for st in ("matrix", "scalar") for s in range(n_starts))
    for structure, color, label in (("matrix", C_MATRIX, "matrix AF, optimized"),
                                    ("scalar", C_SCALAR, "scalar AF, optimized")):
        for s in range(n_starts - 1, -1, -1):
            u = d[f"{NAME}_{structure}_start{s:02d}_U"]
            it = np.arange(1, len(u))                 # iteration 0 cannot be shown on a log axis
            if len(u) - 1 < xmax:      # terminated early: no step increased the objective
                ax.plot(len(u) - 1, u[-1], "o", color=color, markersize=1.6, markeredgewidth=0,
                        alpha=1.0 if s == 0 else 0.7, zorder=4)
            if s == 0:
                ax.plot(it, u[1:], "-", color=color, linewidth=0.7, zorder=3, label=label)
            else:
                ax.plot(it, u[1:], "-", color=color, linewidth=0.3, alpha=0.35, zorder=2)
    conv = float(d[f"{NAME}_conventional_U"])
    ax.axhline(conv, linestyle="--", color="0.3", linewidth=0.5, zorder=1, label="scalar AF, full power")
    w1, w2 = (float(x) for x in d[f"{NAME}_weights"])
    ax.set_xscale("log")
    ax.set_xlim(1, xmax)
    ax.set_ylim(0.0, None)
    ax.set_xlabel("iteration")
    ax.set_ylabel(rf"$U={w1 - w2:g}I_1+{w2:g}I_{{12}}$ (nats)".replace("=1I", "=I").replace("+1I", "+I"))
    ax.set_title("(b) objective")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, default=NPZ)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    d = np.load(args.npz)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(5.8, 2.4), gridspec_kw={"width_ratios": [1.0, 1.0]})
    draw_network(axA, d)
    draw_objective(axB, d)
    fig.tight_layout(pad=0.3, w_pad=2.2, rect=(0.0, 0.085, 1.0, 1.0))
    # legend outside the axes, in one row below both panels, so that it hides no curve
    handles, labels = axB.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7,
               handlelength=1.6, columnspacing=1.2, handletextpad=0.5, borderaxespad=0.1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", dpi=300)
    fig.savefig(args.out.with_suffix(".preview.png"), bbox_inches="tight", dpi=400)
    plt.close(fig)
    if shutil.which("pdftocairo"):
        tmp = args.out.with_suffix(".cairo.pdf")
        subprocess.run(["pdftocairo", "-pdf", str(args.out), str(tmp)], check=True)
        tmp.replace(args.out)
    print(f"wrote {args.out} from {args.npz}")


if __name__ == "__main__":
    main()
