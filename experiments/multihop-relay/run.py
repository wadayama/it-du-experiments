"""Weighted sum-rate maximization on a multi-hop MIMO relay network.

Usage (from the repository root):

    uv run python experiments/multihop-relay/run.py

Reads config.yaml, generates the network, evaluates the conventional AF
baseline, optimizes every (weight, structure, start) triple, and writes
results/results.npz and results/metadata.json. Nothing is plotted here.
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
import network  # noqa: E402
from common import meta  # noqa: E402
from common.pga import line_search_options, pga_backtracking  # noqa: E402


def random_start(net, structure: str, p_relay: float, seed: int) -> list[torch.Tensor]:
    """i.i.d. CN(0,1) entries; each relay variable scaled to norm sqrt(P_relay)."""
    gen = torch.Generator().manual_seed(seed)
    shape = (net.d, net.d) if structure == "matrix" else (1,)
    out = []
    for _ in net.relays:
        v = torch.complex(torch.randn(*shape, generator=gen, dtype=torch.float64),
                          torch.randn(*shape, generator=gen, dtype=torch.float64))
        out.append(v * (np.sqrt(p_relay) / torch.linalg.norm(v)))
    return out


def main() -> None:
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=HERE / "config.yaml")
    ap.add_argument("--results-dir", type=Path, default=HERE / "results")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    mcfg, ocfg, icfg = cfg["model"], cfg["optimization"], cfg["initialization"]
    p_relay = float(mcfg["p_relay"])

    net, rejected = network.generate(
        int(mcfg["network_seed"]),
        n_relay_layers=int(mcfg["n_relay_layers"]), layer_width=int(mcfg["layer_width"]),
        d=int(mcfg["d"]), edge_prob=float(mcfg["edge_prob"]), skip_decay=float(mcfg["skip_decay"]),
        channel_sigma2=float(mcfg["channel_sigma2"]), noise_var=float(mcfg["noise_var"]),
    )
    H = torch.from_numpy(net.H)
    span = net.layer[net.edges[:, 0]] - net.layer[net.edges[:, 1]]
    print(f"network seed {net.seed}: {net.n_nodes} nodes, {len(net.edges)} edges "
          f"({int((span == 1).sum())} adjacent, {int((span >= 2).sum())} skipping); rejected seeds: {rejected}")

    project = model.make_projector(p_relay)
    out: dict[str, np.ndarray] = {
        "edges": net.edges, "H": net.H, "layer": net.layer,
        "sources": np.array(net.sources), "relays": np.array(net.relays), "sink": np.array(net.sink),
        "network_seed_used": np.array(net.seed), "noise_var": np.array(net.noise_var),
        "p_relay": np.array(p_relay), "d": np.array(net.d),
    }
    summary: dict = {"network": {"seed_used": net.seed, "rejected": rejected, "n_edges": int(len(net.edges)),
                                 "n_adjacent_edges": int((span == 1).sum()),
                                 "n_skip_edges": int((span >= 2).sum())}}
    durations = {}

    # ---- conventional AF (no optimization) -----------------------------------
    conv = model.conventional_af(net, p_relay)
    with torch.no_grad():
        conv_pent = [float(x) for x in model.rates(net, H, conv, "scalar")]
    out["conventional_pentagon"] = np.array(conv_pent)

    seeds = [-1] + [int(icfg["seed"]) + s for s in range(1, int(icfg["num_random"]) + 1)]
    out["start_seeds"] = np.array(seeds)

    for w in cfg["weights"]:
        name, w1, w2 = w["name"], float(w["w1"]), float(w["w2"])
        conv_U = (w1 - w2) * conv_pent[0] + w2 * conv_pent[2]
        out[f"{name}_weights"] = np.array([w1, w2])
        out[f"{name}_conventional_U"] = np.array(conv_U)
        summary[name] = {"w1": w1, "w2": w2, "conventional_AF": {"U": conv_U, "I1_I2_I12": conv_pent}}
        print(f"[{name}] w=({w1:g},{w2:g})  conventional AF: U = {conv_U:.6f}")

        for structure in cfg["structures"]:
            key = f"{name}_{structure}"
            objective = lambda ps: model.weighted_sum_rate(net, H, ps, structure, w1, w2)  # noqa: E731
            record = lambda ps: [float(x) for x in model.rates(net, H, ps, structure)]  # noqa: E731
            starts = [conv if structure == "scalar" else model.scalar_to_matrix(net, H, conv)]
            starts += [random_start(net, structure, p_relay, s) for s in seeds[1:]]

            t0 = time.perf_counter()
            finals, pents, n_iters, reasons, final_vars, final_powers = [], [], [], [], [], []
            for idx, st in enumerate(starts):
                res = pga_backtracking(
                    objective, st, project,
                    max_iters=int(ocfg["max_iters"]), eta0=float(ocfg["eta0"]),
                    grow=float(ocfg["grow"]), shrink=float(ocfg["shrink"]),
                    max_backtrack=int(ocfg["max_backtrack"]), eta_min=float(ocfg["eta_min"]),
                    stop_window=int(ocfg["stop_window"]), stop_rtol=float(ocfg["stop_rtol"]),
                **line_search_options(ocfg),
                    record=record,
                )
                with torch.no_grad():
                    fw = model.forward(net, H, res.params, structure)
                finals.append(res.objective[-1])
                pents.append(res.records[-1])
                n_iters.append(len(res.objective) - 1)
                reasons.append(res.stop_reason)
                final_vars.append(np.stack([p.numpy() for p in res.params]))
                final_powers.append([float(fw["power"][r]) for r in net.relays])
                out[f"{key}_start{idx:02d}_U"] = np.array(res.objective)
                out[f"{key}_start{idx:02d}_pentagon"] = np.array(res.records)
                out[f"{key}_start{idx:02d}_eta"] = np.array(res.step_sizes)
                if idx == 0:
                    out[f"{key}_start00_F"] = np.stack([fw["F"][r].numpy() for r in net.relays])
                print(f"    {structure:6s} start {idx:2d}: {res.objective[0]:9.5f} -> {res.objective[-1]:.8f} "
                      f"({n_iters[-1]} iters, {res.stop_reason})", flush=True)
            durations[f"{key}_all_starts_s"] = time.perf_counter() - t0

            fa = np.array(finals)
            best = int(fa.argmax())
            out[f"{key}_final_U"] = fa
            out[f"{key}_final_pentagon"] = np.array(pents)
            out[f"{key}_num_iters"] = np.array(n_iters)
            out[f"{key}_final_vars"] = np.stack(final_vars)          # whitened variables
            out[f"{key}_final_power"] = np.array(final_powers)       # radiated power per relay
            out[f"{key}_start_vars"] = np.stack([np.stack([p.numpy() for p in st]) for st in starts])
            summary[name][structure] = {
                "start0_final_U": finals[0], "start0_final_I1_I2_I12": pents[0], "start0_num_iters": n_iters[0],
                "best_start": best, "best_final_U": float(fa.max()), "best_final_I1_I2_I12": pents[best],
                "all_starts_final_U_min": float(fa.min()), "all_starts_final_U_median": float(np.median(fa)),
                "all_starts_final_U_max": float(fa.max()), "final_U_all_starts": finals,
                "stop_reasons": reasons, "num_iters": n_iters,
                "max_radiated_power": float(np.max(final_powers)),
            }
            print(f"  [{key}] start 0: {finals[0]:.6f}; all {len(starts)} starts: "
                  f"min {fa.min():.6f}  median {np.median(fa):.6f}  max {fa.max():.6f}  "
                  f"({durations[f'{key}_all_starts_s']:.0f} s)")

    # ---- one long run of start 0: how much does the iteration budget leave? ---
    lcfg = cfg["long_run"]
    lw = next(w for w in cfg["weights"] if w["name"] == lcfg["weights"])
    lw1, lw2, lstruct = float(lw["w1"]), float(lw["w2"]), lcfg["structure"]
    lstart = conv if lstruct == "scalar" else model.scalar_to_matrix(net, H, conv)
    t0 = time.perf_counter()
    lres = pga_backtracking(
        lambda ps: model.weighted_sum_rate(net, H, ps, lstruct, lw1, lw2), lstart, project,
        max_iters=int(lcfg["max_iters"]), eta0=float(ocfg["eta0"]),
        grow=float(ocfg["grow"]), shrink=float(ocfg["shrink"]),
        max_backtrack=int(ocfg["max_backtrack"]), eta_min=float(ocfg["eta_min"]),
        stop_window=int(ocfg["stop_window"]), stop_rtol=float(ocfg["stop_rtol"]),
                **line_search_options(ocfg),
    )
    durations["long_run_s"] = time.perf_counter() - t0
    lkey = f"{lcfg['weights']}_{lstruct}"
    out[f"{lkey}_long_U"] = np.array(lres.objective)
    budget = int(ocfg["max_iters"])
    summary["long_run"] = {
        "weights": lcfg["weights"], "structure": lstruct, "num_iters": len(lres.objective) - 1,
        "stop_reason": lres.stop_reason, "final_U": lres.objective[-1],
        "U_at_budget": lres.objective[min(budget, len(lres.objective) - 1)],
    }
    print(f"long run [{lkey}]: U at {budget} iters {summary['long_run']['U_at_budget']:.6f}, "
          f"at {len(lres.objective) - 1} iters {lres.objective[-1]:.6f} ({lres.stop_reason})")

    res_dir = args.results_dir
    res_dir.mkdir(parents=True, exist_ok=True)
    np.savez(res_dir / "results.npz", **out)
    metadata = {"config": cfg, "environment": meta.collect(REPO), "durations_s": durations,
                "summary": summary, "units": "nats"}
    (res_dir / "metadata.json").write_text(json.dumps(metadata, indent=1) + "\n")
    print(f"saved {res_dir / 'results.npz'}")


if __name__ == "__main__":
    main()
