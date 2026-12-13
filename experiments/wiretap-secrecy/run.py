"""Leakage-penalized precoding on the MIMO wiretap channel.

Usage (from the repository root):

    uv run python experiments/wiretap-secrecy/run.py

Reads config.yaml, runs every (lam, start) pair and the single-receive-antenna
check, and writes results/results.npz and results/metadata.json.
Nothing is plotted here.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "experiments"))

import model  # noqa: E402
from common import meta  # noqa: E402
from common.pga import line_search_options, pga_backtracking  # noqa: E402


def random_start(d_tx: int, d_s: int, total_power: float, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    f = torch.complex(torch.randn(d_tx, d_s, generator=gen, dtype=torch.float64),
                      torch.randn(d_tx, d_s, generator=gen, dtype=torch.float64))
    return f * (np.sqrt(total_power) / torch.linalg.norm(f))


def optimize_all(H_Y, H_Z, s2, P, lam, starts, ocfg):
    """Run every start for one lam. Returns per-start results."""
    project = model.make_projector(P)
    runs = []
    for st in starts:
        res = pga_backtracking(
            lambda ps: model.objective(ps, H_Y, H_Z, s2, lam), [st], project,
            max_iters=int(ocfg["max_iters"]), eta0=float(ocfg["eta0"]),
            grow=float(ocfg["grow"]), shrink=float(ocfg["shrink"]),
            max_backtrack=int(ocfg["max_backtrack"]), eta_min=float(ocfg["eta_min"]),
            stop_window=int(ocfg["stop_window"]), stop_rtol=float(ocfg["stop_rtol"]),
                **line_search_options(ocfg),
            record=lambda ps: [float(x) for x in model.rates(ps[0], H_Y, H_Z, s2)],
        )
        runs.append(res)
    return runs


def main() -> None:
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=HERE / "config.yaml")
    ap.add_argument("--results-dir", type=Path, default=HERE / "results")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    mcfg, ocfg, icfg = cfg["model"], cfg["optimization"], cfg["initialization"]
    s2, P = float(mcfg["noise_var"]), float(mcfg["total_power"])

    src = np.load(HERE / mcfg["channel_file"])
    HYn, HZn, F0n = np.array(src["H_Y"]), np.array(src["H_Z"]), np.array(src["F_init"])
    H_Y, H_Z = torch.from_numpy(HYn), torch.from_numpy(HZn)
    d = HYn.shape[1]
    seeds = [-1] + [int(icfg["seed"]) + s for s in range(1, int(icfg["num_random"]) + 1)]
    starts = [torch.from_numpy(F0n)] + [random_start(d, d, P, s) for s in seeds[1:]]

    lam_grid = [float(x) for x in cfg["sweep"]["lam_grid"]]
    n_l, n_s = len(lam_grid), len(starts)
    out: dict[str, np.ndarray] = {
        "H_Y": HYn, "H_Z": HZn, "noise_var": np.array(s2), "total_power": np.array(P),
        "start_seeds": np.array(seeds), "F_starts": np.stack([s.numpy() for s in starts]),
        "lam_grid": np.array(lam_grid),
    }
    L = np.zeros((n_l, n_s)); IY = np.zeros((n_l, n_s)); IZ = np.zeros((n_l, n_s))
    PW = np.zeros((n_l, n_s)); NI = np.zeros((n_l, n_s), dtype=int)
    F_fin = np.zeros((n_l, n_s, d, d), dtype=complex)
    reasons = []
    t0 = time.perf_counter()
    for li, lam in enumerate(lam_grid):
        runs = optimize_all(H_Y, H_Z, s2, P, lam, starts, ocfg)
        reasons.append([r.stop_reason for r in runs])
        for si, r in enumerate(runs):
            L[li, si] = r.objective[-1]
            IY[li, si], IZ[li, si] = r.records[-1]
            PW[li, si] = float(torch.linalg.norm(r.params[0]) ** 2)
            NI[li, si] = len(r.objective) - 1
            F_fin[li, si] = r.params[0].numpy()
            if lam == float(cfg["sweep"]["trajectory_lam"]):
                out[f"traj_start{si:02d}_L"] = np.array(r.objective)
                out[f"traj_start{si:02d}_rates"] = np.array(r.records)     # (n+1, 2): I(S;Y), I(S;Z)
        print(f"lam {lam:5.2f}: L best {L[li].max():.8f}  spread {L[li].max() - L[li].min():.2e}  "
              f"(IY, IZ) at best = ({IY[li, L[li].argmax()]:.4f}, {IZ[li, L[li].argmax()]:.4f})  "
              f"iters {NI[li].min()}..{NI[li].max()}", flush=True)
    sweep_s = time.perf_counter() - t0
    best = L.argmax(axis=1)
    out.update({"sweep_L": L, "sweep_IY": IY, "sweep_IZ": IZ, "sweep_power": PW,
                "sweep_num_iters": NI, "sweep_F_final": F_fin, "sweep_best_start": best,
                "trajectory_lam": np.array(float(cfg["sweep"]["trajectory_lam"]))})

    # ---- closed-form reference at lam = 0 -------------------------------------
    wf = model.waterfilling_capacity(HYn, s2, P)
    out["waterfilling_capacity"] = np.array(wf)

    # ---- single-receive-antenna check (lam = 1) -------------------------------
    row = int(cfg["misome_check"]["receiver_row"])
    hn = HYn[row:row + 1, :]
    cap = model.misome_secrecy_capacity(hn, HZn, s2, P)
    t0 = time.perf_counter()
    runs = optimize_all(torch.from_numpy(hn), H_Z, s2, P, 1.0, starts, ocfg)
    miso_s = time.perf_counter() - t0
    miso_L = np.array([r.objective[-1] for r in runs])
    out.update({"misome_h": hn, "misome_capacity": np.array(cap), "misome_L": miso_L,
                "misome_num_iters": np.array([len(r.objective) - 1 for r in runs]),
                "misome_F_final": np.stack([r.params[0].numpy() for r in runs])})
    print(f"lam = 0: PGA {L[lam_grid.index(0.0)].max():.10f}  water-filling {wf:.10f}")
    print(f"single receive antenna: PGA best {miso_L.max():.10f} (min {miso_L.min():.10f})  closed form {cap:.10f}")

    res_dir = args.results_dir
    res_dir.mkdir(parents=True, exist_ok=True)
    np.savez(res_dir / "results.npz", **out)
    li0 = lam_grid.index(0.0)
    summary = {
        "sweep": [{"lam": lam, "best_L": float(L[i].max()), "worst_L": float(L[i].min()),
                   "IY_at_best": float(IY[i, best[i]]), "IZ_at_best": float(IZ[i, best[i]]),
                   "power_at_best": float(PW[i, best[i]]), "num_iters_min": int(NI[i].min()),
                   "num_iters_max": int(NI[i].max()), "stop_reasons": sorted(set(reasons[i]))}
                  for i, lam in enumerate(lam_grid)],
        "lam0_vs_waterfilling": {"pga_best": float(L[li0].max()), "pga_worst": float(L[li0].min()),
                                 "waterfilling": wf},
        "misome": {"closed_form_secrecy_capacity": cap, "pga_best": float(miso_L.max()),
                   "pga_worst": float(miso_L.min()), "pga_all": miso_L.tolist()},
    }
    metadata = {"config": cfg, "environment": meta.collect(REPO),
                "durations_s": {"sweep_s": sweep_s, "misome_s": miso_s}, "summary": summary, "units": "nats"}
    (res_dir / "metadata.json").write_text(json.dumps(metadata, indent=1) + "\n")
    print(f"saved {res_dir / 'results.npz'}")


if __name__ == "__main__":
    main()
