"""ITW 2027 Fig. (MAC, weighted sum-rate): two side-by-side panels, drawn strictly
from experiments/access-mac/results/results.npz.

(a) rate-region pentagon of the current precoders at selected iterations of
    start 0 (colors as the numbered markers in (b)), and its corner point (I1, I12 - I1).
(b) objective versus iteration for all starts, with the convex optimum.

Usage (from the project root):
    uv run python access/scripts/plot_mac.py
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Works both in the paper workspace (access/scripts/, figures in access/figures/)
# and in the public experiment repository (scripts/, figures in figures/).
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "experiments").is_dir())
FIGDIR = ROOT / "access/figures" if (ROOT / "access").is_dir() else ROOT / "figures"
NPZ = ROOT / "experiments/access-mac/results/results.npz"
OUT = FIGDIR / "mac_weighted.pdf"
NAME = "w21"                      # the problem shown in the paper: w = (2, 1)
DRAW_ITERS = [0, 6, 12, 20]       # plus the final iterate of start 0

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 7, "xtick.labelsize": 8, "ytick.labelsize": 8,
})


def pentagon_vertices(I1: float, I2: float, I12: float):
    """Vertices of {R1<=I1, R2<=I2, R1+R2<=I12}; requires max(I1,I2)<=I12<=I1+I2."""
    assert max(I1, I2) <= I12 <= I1 + I2
    return [(0.0, 0.0), (I1, 0.0), (I1, I12 - I1), (I12 - I2, I2), (0.0, I2)]


def main() -> None:
    d = np.load(NPZ)
    w1, w2 = (float(x) for x in d[f"{NAME}_weights"])
    U = d[f"{NAME}_start00_U"]
    pent = d[f"{NAME}_start00_pentagon"]          # (n+1, 3): I1, I2, I12
    n_final = len(U) - 1
    draw = DRAW_ITERS + [n_final]
    u_star = float(d[f"{NAME}_bench_upper_bound"])  # certified upper bound on the optimum
    n_starts = len(d[f"{NAME}_final_U"])

    cmap = mpl.cm.plasma
    col = lambda i: cmap(0.05 + 0.67 * i / (len(draw) - 1))  # noqa: E731

    mpl.rcParams.update({"axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(5.8, 2.3),
                                   gridspec_kw={"width_ratios": [1.0, 1.0]})

    # ---- (a) pentagons and corner points --------------------------------------
    for i, t in enumerate(draw):
        I1, I2, I12 = (float(x) for x in pent[t])
        v = pentagon_vertices(I1, I2, I12)
        xs = [p[0] for p in v] + [v[0][0]]
        ys = [p[1] for p in v] + [v[0][1]]
        axA.plot(xs, ys, "-", color=col(i), linewidth=0.55)
        axA.plot(I1, I12 - I1, "o", color=col(i), markersize=2.6, markeredgecolor="k",
                 markeredgewidth=0.3, zorder=3)
    xmax = 1.08 * float(pent[:, 0].max())
    ymax = 1.08 * float(pent[:, 1].max())
    axA.set_xlabel(r"$R_1$ (nats)")
    axA.set_ylabel(r"$R_2$ (nats)")
    axA.set_title("(a) rate region")
    axA.set_xlim(0.0, xmax)
    axA.set_ylim(0.0, ymax)

    # ---- (b) objective, all starts --------------------------------------------
    for s in range(1, n_starts):
        us = d[f"{NAME}_start{s:02d}_U"]
        axB.plot(np.arange(len(us)), us, "-", color="0.78", linewidth=0.35, zorder=1)
    axB.plot([], [], "-", color="0.78", linewidth=0.35, label=f"{n_starts - 1} random starts")
    axB.plot(np.arange(len(U)), U, "-", color="0.25", linewidth=0.6, zorder=2, label="equal-power start")
    for i, t in enumerate(draw):
        axB.plot(t, U[t], "o", color=col(i), markersize=3, markeredgecolor="k",
                 markeredgewidth=0.3, zorder=3)
        last = i == len(draw) - 1
        axB.annotate(str(t), xy=(t, U[t]), xytext=(0, -7) if last else (4, -5),
                     textcoords="offset points", fontsize=6, ha="center" if last else "left", va="center")
    axB.axhline(u_star, linestyle="--", color="tab:red", linewidth=0.5, zorder=0, label="convex optimum")
    axB.set_xlabel("iteration")
    axB.set_ylabel(rf"$U={w1 - w2:g}I_1+{w2:g}I_{{12}}$ (nats)".replace("=1I", "=I").replace("+1I", "+I"))
    axB.set_title("(b) objective")
    axB.set_xlim(0, max(len(d[f"{NAME}_start{s:02d}_U"]) for s in range(n_starts)) - 1)
    axB.legend(loc="lower right", framealpha=0.9, handlelength=1.4, borderpad=0.3, labelspacing=0.25)

    fig.tight_layout(pad=0.3, w_pad=2.2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", dpi=300)
    fig.savefig(OUT.with_suffix(".preview.png"), bbox_inches="tight", dpi=400)
    plt.close(fig)
    if shutil.which("pdftocairo"):
        tmp = OUT.with_suffix(".cairo.pdf")
        subprocess.run(["pdftocairo", "-pdf", str(OUT), str(tmp)], check=True)
        tmp.replace(OUT)
    print(f"wrote {OUT} from {NPZ}")


if __name__ == "__main__":
    main()
