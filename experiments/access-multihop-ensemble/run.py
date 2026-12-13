"""Ensemble of random multi-hop relay networks: IEEE Access version.

Usage (from the repository root):

    uv run python experiments/access-multihop-ensemble/run.py

Repeats the weighted sum-rate experiment of experiments/access-multihop on
several networks drawn by the same rule (see config.yaml), one process per
network, and writes results/results.npz and results/metadata.json. Every
network and every starting point is stored; nothing is selected or dropped.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = REPO / "experiments" / "multihop-relay"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(REPO / "experiments"))

import model  # noqa: E402
import network  # noqa: E402
from common import meta  # noqa: E402
from common.pga import line_search_options, pga_backtracking  # noqa: E402


def random_start(net, structure: str, p_relay: float, seed: int) -> list[torch.Tensor]:
    """Same rule as experiments/multihop-relay/run.py: CN(0,1) entries scaled to norm sqrt(P_relay)."""
    gen = torch.Generator().manual_seed(seed)
    shape = (net.d, net.d) if structure == "matrix" else (1,)
    out = []
    for _ in net.relays:
        v = torch.complex(torch.randn(*shape, generator=gen, dtype=torch.float64),
                          torch.randn(*shape, generator=gen, dtype=torch.float64))
        out.append(v * (np.sqrt(p_relay) / torch.linalg.norm(v)))
    return out


def model_kwargs(mcfg: dict) -> dict:
    return dict(n_relay_layers=int(mcfg["n_relay_layers"]), layer_width=int(mcfg["layer_width"]),
                d=int(mcfg["d"]), edge_prob=float(mcfg["edge_prob"]), skip_decay=float(mcfg["skip_decay"]),
                channel_sigma2=float(mcfg["channel_sigma2"]), noise_var=float(mcfg["noise_var"]))


def run_network(job: tuple[int, int, dict]) -> dict:
    """Optimize one network (index k, generation seed) and return its arrays."""
    k, seed, cfg = job
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    mcfg, ocfg, icfg, w = cfg["model"], cfg["optimization"], cfg["initialization"], cfg["weights"]
    p_relay, w1, w2 = float(mcfg["p_relay"]), float(w["w1"]), float(w["w2"])
    net, rejected = network.generate(seed, **model_kwargs(mcfg))
    assert net.seed == seed and not rejected
    H = torch.from_numpy(net.H)
    project = model.make_projector(p_relay)
    span = net.layer[net.edges[:, 0]] - net.layer[net.edges[:, 1]]
    out = {"seed": np.array(seed), "edges": net.edges, "H": net.H, "layer": net.layer,
           "n_skip_edges": np.array(int((span >= 2).sum()))}

    conv = model.conventional_af(net, p_relay)
    with torch.no_grad():
        cp = [float(x) for x in model.rates(net, H, conv, "scalar")]
    out["conventional_U"] = np.array((w1 - w2) * cp[0] + w2 * cp[2])

    seeds = [int(icfg["seed"]) + s for s in range(1, int(icfg["num_random"]) + 1)]
    for structure in cfg["structures"]:
        objective = lambda ps: model.weighted_sum_rate(net, H, ps, structure, w1, w2)  # noqa: E731
        starts = [conv if structure == "scalar" else model.scalar_to_matrix(net, H, conv)]
        starts += [random_start(net, structure, p_relay, s) for s in seeds]
        t0 = time.perf_counter()
        traj, n_iters, reasons, powers = [], [], [], []
        for st in starts:
            res = pga_backtracking(
                objective, st, project,
                max_iters=int(ocfg["max_iters"]), eta0=float(ocfg["eta0"]),
                grow=float(ocfg["grow"]), shrink=float(ocfg["shrink"]),
                max_backtrack=int(ocfg["max_backtrack"]), eta_min=float(ocfg["eta_min"]),
                stop_window=int(ocfg["stop_window"]), stop_rtol=float(ocfg["stop_rtol"]),
                **line_search_options(ocfg),
            )
            with torch.no_grad():
                fw = model.forward(net, H, res.params, structure)
            u = np.full(int(ocfg["max_iters"]) + 1, np.nan)     # NaN-padded if the run ended early
            u[:len(res.objective)] = res.objective
            traj.append(u)
            n_iters.append(len(res.objective) - 1)
            reasons.append(res.stop_reason)
            powers.append([float(fw["power"][r]) for r in net.relays])
        out[f"{structure}_U"] = np.stack(traj)                   # (starts, max_iters + 1)
        out[f"{structure}_final_U"] = np.array([t[n] for t, n in zip(traj, n_iters)])
        out[f"{structure}_num_iters"] = np.array(n_iters)
        out[f"{structure}_stop_reason"] = np.array(reasons)
        out[f"{structure}_final_power"] = np.array(powers)
        out[f"{structure}_duration_s"] = np.array(time.perf_counter() - t0)
    print(f"network {k:2d} (seed {seed}, {len(net.edges)} edges, {int(out['n_skip_edges'])} skipping): "
          f"full-power scalar {float(out['conventional_U']):.4f}; "
          f"scalar start0 {out['scalar_final_U'][0]:.4f} best {out['scalar_final_U'].max():.4f}; "
          f"matrix start0 {out['matrix_final_U'][0]:.4f} best {out['matrix_final_U'].max():.4f}", flush=True)
    return {f"net{k:02d}_{key}": v for key, v in out.items()}


def main() -> None:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    ecfg = cfg["ensemble"]

    # Draw the network seeds first (connectivity only; no optimization involved).
    jobs, rejected_all, seed = [], [], int(ecfg["first_seed"])
    for k in range(1, int(ecfg["num_networks"]) + 1):
        net, rejected = network.generate(seed, **model_kwargs(cfg["model"]))
        rejected_all += rejected
        jobs.append((k, net.seed, cfg))
        seed = net.seed + 1
    print("network seeds:", [j[1] for j in jobs], "| rejected seeds:", [r["seed"] for r in rejected_all])

    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(int(ecfg["num_workers"])) as pool:
        parts = pool.map(run_network, jobs, chunksize=1)
    wall = time.perf_counter() - t0

    out: dict[str, np.ndarray] = {"network_seeds": np.array([j[1] for j in jobs])}
    for p in parts:
        out.update(p)
    res_dir = HERE / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(res_dir / "results.npz", **out)
    metadata = {"config": cfg, "environment": meta.collect(REPO), "wall_time_s": wall,
                "network_seeds": [j[1] for j in jobs], "rejected_seeds": rejected_all, "units": "nats"}
    (res_dir / "metadata.json").write_text(json.dumps(metadata, indent=1) + "\n")
    print(f"saved {res_dir / 'results.npz'} ({wall:.0f} s wall time)")


if __name__ == "__main__":
    main()
