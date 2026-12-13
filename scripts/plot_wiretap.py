"""ITW 2027 Fig. (MIMO wiretap): two side-by-side panels, drawn strictly from
experiments/access-wiretap/results/results.npz.

(a) I(X;Y), I(X;Z) and their difference versus iteration for lam = 1, start 0.
(b) the (I(X;Z), I(X;Y)) points reached for every lam of the sweep (best start;
    all starts agree to ~1e-13), with the water-filling capacity at lam = 0.

Usage (from the project root):
    uv run python access/scripts/plot_wiretap.py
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
NPZ = ROOT / "experiments/access-wiretap/results/results.npz"
OUT = FIGDIR / "wiretap.pdf"
C_Y, C_Z = "#3b0f8f", "#d8576b"

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 7, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})


def main() -> None:
    d = np.load(NPZ)
    rates = d["traj_start00_rates"]                 # (n+1, 2): I(X;Y), I(X;Z)
    it = np.arange(len(rates))
    lam = d["lam_grid"]
    best = d["sweep_best_start"]
    idx = np.arange(len(lam))
    IY, IZ = d["sweep_IY"][idx, best], d["sweep_IZ"][idx, best]
    wf = float(d["waterfilling_capacity"])

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(5.8, 2.4))

    axA.plot(it, rates[:, 0], "-", color=C_Y, linewidth=0.6, label=r"$I(X;Y)$")
    axA.plot(it, rates[:, 1], "-", color=C_Z, linewidth=0.6, label=r"$I(X;Z)$")
    axA.plot(it, rates[:, 0] - rates[:, 1], "-", color="0.25", linewidth=0.6, label=r"$I(X;Y)-I(X;Z)$")
    axA.set_xlabel("iteration")
    axA.set_ylabel("nats")
    axA.set_title(r"(a) $\lambda=1$")
    axA.set_xlim(0, int(it[-1]))
    axA.set_ylim(0.0, None)

    n = len(lam)
    cmap = mpl.cm.plasma
    lcol = lambda i: cmap(0.05 + 0.80 * (i / (n - 1)))  # noqa: E731
    axB.plot(IZ, IY, "-", color="0.6", linewidth=0.45, zorder=1)
    for i in range(n):
        axB.plot(IZ[i], IY[i], "o", color=lcol(i), markersize=3, markeredgecolor="k",
                 markeredgewidth=0.3, zorder=2)
    i1 = int(np.argmin(np.abs(lam - 1.0)))
    axB.plot(IZ[i1], IY[i1], "o", markersize=6, markerfacecolor="none", markeredgecolor="k",
             markeredgewidth=0.5, zorder=3, label=r"$\lambda=1$")
    axB.axhline(wf, linestyle="--", color="0.3", linewidth=0.5, zorder=0, label="water-filling capacity")
    for i, off, ha in ((0, (2, 7), "right"), (n - 1, (5, -1), "left")):
        axB.annotate(rf"$\lambda={lam[i]:g}$", (IZ[i], IY[i]), textcoords="offset points",
                     xytext=off, ha=ha, va="center", fontsize=6)
    axB.set_xlabel(r"$I(X;Z)$ (nats)")
    axB.set_ylabel(r"$I(X;Y)$ (nats)")
    axB.set_title(r"(b) $\lambda$-sweep")
    axB.set_xlim(0.0, None)
    axB.set_ylim(0.0, 1.2 * wf)
    axB.set_yticks(np.arange(0.0, 1.2 * wf, 2.0))

    fig.tight_layout(pad=0.3, w_pad=2.2, rect=(0.0, 0.085, 1.0, 1.0))
    hA, lA = axA.get_legend_handles_labels()
    hB, lB = axB.get_legend_handles_labels()
    fig.legend(hA, lA, loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=3, frameon=False, fontsize=7,
               handlelength=1.2, columnspacing=0.6, handletextpad=0.3, borderaxespad=0.1)
    fig.legend(hB, lB, loc="lower right", bbox_to_anchor=(1.0, 0.0), ncol=2, frameon=False, fontsize=7,
               handlelength=1.4, columnspacing=0.6, handletextpad=0.3, borderaxespad=0.1)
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
