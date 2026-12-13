"""Weighted sum-rate maximization on the two-user MIMO MAC.

Usage (from the repository root):

    uv run python experiments/mac-weighted-sum-rate/run.py

Reads config.yaml, runs every (weight, start) pair, solves the convex
benchmark, and writes results/results.npz and results/metadata.json.
Nothing is plotted here; figures are produced from the result files.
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

import benchmark  # noqa: E402
import model  # noqa: E402
from common import meta  # noqa: E402
from common.pga import line_search_options, pga_backtracking  # noqa: E402


def random_start(d_tx: int, d_s: int, total_power: float, seed: int) -> list[torch.Tensor]:
    """Two precoders with i.i.d. CN(0,1) entries, scaled to total power exactly P."""
    gen = torch.Generator().manual_seed(seed)
    fs = []
    for _ in range(2):
        re = torch.randn(d_tx, d_s, generator=gen, dtype=torch.float64)
        im = torch.randn(d_tx, d_s, generator=gen, dtype=torch.float64)
        fs.append(torch.complex(re, im) / np.sqrt(2.0))
    norm2 = sum(float(torch.linalg.norm(f) ** 2) for f in fs)
    return [f * np.sqrt(total_power / norm2) for f in fs]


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
    H1n, H2n = np.array(src["H1"]), np.array(src["H2"])
    H1, H2 = torch.from_numpy(H1n), torch.from_numpy(H2n)
    d = H1.shape[1]

    starts = [[torch.from_numpy(np.array(src["F1_init"])), torch.from_numpy(np.array(src["F2_init"]))]]
    seeds = [-1]
    for s in range(1, int(icfg["num_random"]) + 1):
        seeds.append(int(icfg["seed"]) + s)
        starts.append(random_start(d, d, P, seeds[-1]))

    project = model.make_projector(P)
    out: dict[str, np.ndarray] = {
        "H1": H1n, "H2": H2n, "noise_var": np.array(s2), "total_power": np.array(P),
        "start_seeds": np.array(seeds),
        "F1_starts": np.stack([st[0].numpy() for st in starts]),
        "F2_starts": np.stack([st[1].numpy() for st in starts]),
    }
    summary = {}
    durations = {}

    for w in cfg["weights"]:
        name, w1, w2 = w["name"], float(w["w1"]), float(w["w2"])
        objective = lambda ps: model.weighted_sum_rate(ps, H1, H2, s2, w1, w2)  # noqa: E731
        record = lambda ps: [float(x) for x in model.pentagon(ps[0], ps[1], H1, H2, s2)]  # noqa: E731

        # ---- convex benchmark -------------------------------------------------
        t0 = time.perf_counter()
        sol = benchmark.solve(H1n, H2n, s2, P, w1, w2, solver=cfg["benchmark"]["solver"])
        Q1, Q2 = benchmark.feasible_point(sol["Q1"], sol["Q2"], P)
        cert = benchmark.certificate(Q1, Q2, H1n, H2n, s2, P, w1, w2)
        bi1, bi2, bi12 = benchmark.rates(Q1, Q2, H1n, H2n, s2)
        durations[f"{name}_benchmark_s"] = time.perf_counter() - t0

        # ---- projected gradient ascent, all starts ----------------------------
        t0 = time.perf_counter()
        finals, final_pent, n_iters, n_evals, reasons, powers = [], [], [], [], [], []
        F1_final, F2_final = [], []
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
            finals.append(res.objective[-1])
            final_pent.append(res.records[-1])
            n_iters.append(len(res.objective) - 1)
            n_evals.append(res.n_evals)
            reasons.append(res.stop_reason)
            powers.append(sum(float(torch.linalg.norm(p) ** 2) for p in res.params))
            F1_final.append(res.params[0].numpy())
            F2_final.append(res.params[1].numpy())
            # full trajectory of every start (ragged -> one array per start)
            out[f"{name}_start{idx:02d}_U"] = np.array(res.objective)
            out[f"{name}_start{idx:02d}_pentagon"] = np.array(res.records)   # (n+1, 3): I1, I2, I12
            out[f"{name}_start{idx:02d}_eta"] = np.array(res.step_sizes)
        durations[f"{name}_pga_all_starts_s"] = time.perf_counter() - t0

        finals_a = np.array(finals)
        # optimality certificate of every PGA end point (Q_k = F_k F_k^H is feasible)
        pga_gaps = np.array([
            benchmark.certificate(a @ a.conj().T, b @ b.conj().T, H1n, H2n, s2, P, w1, w2)["fw_gap"]
            for a, b in zip(F1_final, F2_final)
        ])
        out[f"{name}_final_fw_gap"] = pga_gaps
        out[f"{name}_weights"] = np.array([w1, w2])
        out[f"{name}_final_U"] = finals_a
        out[f"{name}_final_pentagon"] = np.array(final_pent)
        out[f"{name}_num_iters"] = np.array(n_iters)
        out[f"{name}_num_evals"] = np.array(n_evals)
        out[f"{name}_final_power"] = np.array(powers)
        out[f"{name}_F1_final"] = np.stack(F1_final)
        out[f"{name}_F2_final"] = np.stack(F2_final)
        out[f"{name}_bench_Q1"] = Q1
        out[f"{name}_bench_Q2"] = Q2
        out[f"{name}_bench_value"] = np.array(cert["value"])
        out[f"{name}_bench_upper_bound"] = np.array(cert["upper_bound"])
        out[f"{name}_bench_fw_gap"] = np.array(cert["fw_gap"])
        out[f"{name}_bench_pentagon"] = np.array([bi1, bi2, bi12])

        summary[name] = {
            "w1": w1, "w2": w2,
            "benchmark": {
                "solver_status": sol["status"], "value_solver": sol["value_solver"],
                "value_at_feasible_point": cert["value"], "fw_gap": cert["fw_gap"],
                "upper_bound": cert["upper_bound"], "I1_I2_I12": [bi1, bi2, bi12],
            },
            "pga": {
                "start0_initial_U": float(out[f"{name}_start00_U"][0]),
                "start0_final_U": finals[0],
                "start0_final_I1_I2_I12": final_pent[0],
                "start0_num_iters": n_iters[0],
                "all_starts_final_U_min": float(finals_a.min()),
                "all_starts_final_U_max": float(finals_a.max()),
                "all_starts_final_U_mean": float(finals_a.mean()),
                "start0_fw_gap": float(pga_gaps[0]),
                "all_starts_fw_gap_max": float(pga_gaps.max()),
                "stop_reasons": reasons,
                "num_iters": n_iters,
            },
            "gap_to_benchmark_start0": cert["value"] - finals[0],
            "gap_to_benchmark_worst_start": cert["value"] - float(finals_a.min()),
        }
        print(f"[{name}] w=({w1:g},{w2:g})  benchmark {cert['value']:.10f} (FW gap {cert['fw_gap']:.2e}, {sol['status']})")
        print(f"        start 0: {out[f'{name}_start00_U'][0]:.6f} -> {finals[0]:.10f} in {n_iters[0]} iters")
        print(f"        PGA optimality gap (certified): start 0 {pga_gaps[0]:.2e}, worst start {pga_gaps.max():.2e}")
        print(f"        all {len(starts)} starts: min {finals_a.min():.10f}  max {finals_a.max():.10f}")

    res_dir = args.results_dir
    res_dir.mkdir(parents=True, exist_ok=True)
    np.savez(res_dir / "results.npz", **out)
    metadata = {"config": cfg, "environment": meta.collect(REPO), "durations_s": durations,
                "summary": summary, "units": "nats"}
    (res_dir / "metadata.json").write_text(json.dumps(metadata, indent=1) + "\n")
    print(f"saved {res_dir / 'results.npz'}")


if __name__ == "__main__":
    main()
