"""End-to-end MI maximization on two basic topologies: diamond and two-hop relay.

Usage (from the repository root):

    uv run python experiments/access-basic-topologies/run.py

Reads config.yaml, runs the projected gradient method (Armijo rule) from every
starting point on both networks, and writes results/results.npz and
results/metadata.json. Nothing is plotted here.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments"))

from cmi_dag import GaussianDAG, project_total_power  # noqa: E402
from common import meta  # noqa: E402
from common.pga import line_search_options, pga_backtracking  # noqa: E402

DTYPE = torch.complex128


def cgauss(shape, gen, var=1.0) -> torch.Tensor:
    re = torch.randn(*shape, generator=gen, dtype=torch.float64)
    im = torch.randn(*shape, generator=gen, dtype=torch.float64)
    return torch.complex(re, im) * np.sqrt(var / 2.0)


def eye(n: int) -> torch.Tensor:
    return torch.eye(n, dtype=DTYPE)


def waterfilling_capacity(H: np.ndarray, s2: float, P: float) -> float:
    """Capacity of Y = H X + N, N ~ CN(0, s2 I), tr Cov(X) <= P (same routine as access-verification)."""
    g = np.linalg.svd(H, compute_uv=False) ** 2 / s2
    g = np.sort(g[g > 1e-14])[::-1]
    for k in range(len(g), 0, -1):
        mu = (P + np.sum(1.0 / g[:k])) / k
        p = mu - 1.0 / g[:k]
        if p[-1] > 0:
            return float(np.sum(np.log1p(g[:k] * p)))
    return 0.0


def diamond_mi(A_as, A_bs, A_ya, A_yb, s2: float) -> torch.Tensor:
    d = A_as.shape[0]
    dag = GaussianDAG()
    dag.add_source("S", cov=eye(A_as.shape[1]))
    dag.add_node("A", parents={"S": A_as}, noise=s2 * eye(d))
    dag.add_node("B", parents={"S": A_bs}, noise=s2 * eye(d))
    dag.add_node("Y", parents={"A": A_ya, "B": A_yb}, noise=s2 * eye(d))
    return dag.cmi(A=["S"], B=["Y"])


def relay_forward(Fhat, H1, H2, s2: float):
    """Two-hop relay with the whitened variable Fhat; returns (MI, F, radiated power)."""
    d = H1.shape[0]
    dag = GaussianDAG()
    dag.add_source("S", cov=eye(H1.shape[1]))
    dag.add_node("R", parents={"S": H1}, noise=s2 * eye(d))
    K = dag.cov("R")
    K = (K + K.conj().T) / 2
    L = torch.linalg.cholesky(K)
    F = torch.linalg.solve_triangular(L, Fhat, upper=False, left=False)   # F L = Fhat
    dag.add_node("Y", parents={"R": H2 @ F}, noise=s2 * eye(d))
    return dag.cmi(A=["S"], B=["Y"]), F, torch.real(torch.trace(F @ K @ F.conj().T))


def run_all(objective, starts, project, opt) -> dict:
    finals, iters, reasons, trajs, params = [], [], [], [], []
    for st in starts:
        r = pga_backtracking(objective, st, project, **opt)
        finals.append(r.objective[-1]); iters.append(len(r.objective) - 1)
        reasons.append(r.stop_reason); trajs.append(np.array(r.objective))
        params.append(np.stack([p.numpy() for p in r.params]))
    return {"final": np.array(finals), "num_iters": np.array(iters), "stop_reason": np.array(reasons),
            "trajs": trajs, "params": np.stack(params)}


def main() -> None:
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    dc, rc, o, ic = (cfg[k] for k in ("diamond", "relay", "optimization", "initialization"))
    opt = dict(max_iters=int(o["max_iters"]), eta0=float(o["eta0"]), grow=float(o["grow"]),
               shrink=float(o["shrink"]), max_backtrack=int(o["max_backtrack"]), eta_min=float(o["eta_min"]),
               stop_window=int(o["stop_window"]), stop_rtol=float(o["stop_rtol"]), **line_search_options(o))
    seeds = [int(ic["seed"]) + s for s in range(1, int(ic["num_random"]) + 1)]
    out: dict[str, np.ndarray] = {"start_seeds": np.array([-1] + seeds)}
    summary: dict = {}
    t0 = time.perf_counter()

    # ---- diamond -----------------------------------------------------------------
    d, s2, P = int(dc["d"]), float(dc["noise_var"]), float(dc["total_power"])
    gen = torch.Generator().manual_seed(int(dc["seed"]))
    _, _, A_ya, A_yb = (cgauss((d, d), gen) for _ in range(4))
    starts = [[eye(d) * np.sqrt(P / (2 * d)), eye(d) * np.sqrt(P / (2 * d))]]
    for s in seeds:
        g = torch.Generator().manual_seed(s)
        a, b = cgauss((d, d), g), cgauss((d, d), g)
        c = np.sqrt(P / float(torch.linalg.norm(a) ** 2 + torch.linalg.norm(b) ** 2))
        starts.append([a * c, b * c])
    res = run_all(lambda ps: diamond_mi(ps[0], ps[1], A_ya, A_yb, s2), starts,
                  lambda ps: project_total_power(list(ps), P), opt)
    # Closed-form optimum. Y = [A_ya A_yb] [A_as; A_bs] S + (A_ya Z_A + A_yb Z_B + Z_Y): a single link
    # with channel Hc = [A_ya A_yb], stacked precoder with squared norm <= P, and colored noise
    # N = s2 (A_ya A_ya^H + A_yb A_yb^H + I) that does not depend on the precoders. Whitening the
    # noise gives the channel N^{-1/2} Hc with unit noise; its water-filling solution has rank <= d,
    # so it is attained by a stacked precoder with d columns.
    Hc = np.hstack([A_ya.numpy(), A_yb.numpy()])
    N = s2 * (A_ya.numpy() @ A_ya.numpy().conj().T + A_yb.numpy() @ A_yb.numpy().conj().T + np.eye(d))
    w, U = np.linalg.eigh(N)
    ref = waterfilling_capacity((U / np.sqrt(w)) @ U.conj().T @ Hc, 1.0, P)
    out.update({"diamond_A_ya": A_ya.numpy(), "diamond_A_yb": A_yb.numpy(), "diamond_reference": np.array(ref),
                "diamond_final": res["final"], "diamond_num_iters": res["num_iters"],
                "diamond_stop_reason": res["stop_reason"], "diamond_final_params": res["params"]})
    for i, t in enumerate(res["trajs"]):
        out[f"diamond_start{i:02d}_traj"] = t
    fa = res["final"]
    summary["diamond"] = {"reference": ref, "final_min": float(fa.min()), "final_max": float(fa.max()),
                          "max_abs_gap": float(np.abs(fa - ref).max())}
    print(f"[diamond] closed form {ref:.10f}; {len(fa)} starts: min {fa.min():.10f} max {fa.max():.10f} "
          f"(max |gap| {np.abs(fa - ref).max():.2e}), start-0 initial value {res['trajs'][0][0]:.6f}, "
          f"iters {res['num_iters'].min()}..{res['num_iters'].max()}")

    # ---- two-hop relay -------------------------------------------------------------
    d, s2, Pr = int(rc["d"]), float(rc["noise_var"]), float(rc["p_relay"])
    gen = torch.Generator().manual_seed(int(rc["channel_seed"]))
    H1, H2 = cgauss((d, d), gen, float(rc["channel_sigma2"])), cgauss((d, d), gen, float(rc["channel_sigma2"]))
    K = H1 @ H1.conj().T + s2 * eye(d)
    L = torch.linalg.cholesky(K)
    g0 = np.sqrt(Pr / float(torch.real(torch.trace(K))))
    starts = [[g0 * L]]                                   # F = g0 I  ->  Fhat = g0 L, full power
    for s in seeds:
        v = cgauss((d, d), torch.Generator().manual_seed(s))
        starts.append([v * (np.sqrt(Pr) / torch.linalg.norm(v))])
    radius = np.sqrt(Pr)

    def project(ps):
        nrm = float(torch.linalg.norm(ps[0]))
        return [ps[0] * (radius / nrm) if nrm > radius else ps[0].clone()]

    res = run_all(lambda ps: relay_forward(ps[0], H1, H2, s2)[0], starts, project, opt)
    powers, Fs = [], []
    with torch.no_grad():
        for p in res["params"]:
            _, F, pw = relay_forward(torch.from_numpy(p[0]), H1, H2, s2)
            powers.append(float(pw)); Fs.append(F.numpy())
    out.update({"relay_H1": H1.numpy(), "relay_H2": H2.numpy(), "relay_final": res["final"],
                "relay_num_iters": res["num_iters"], "relay_stop_reason": res["stop_reason"],
                "relay_final_params": res["params"], "relay_final_F": np.stack(Fs),
                "relay_final_power": np.array(powers)})
    for i, t in enumerate(res["trajs"]):
        out[f"relay_start{i:02d}_traj"] = t
    fa = res["final"]
    summary["relay"] = {"final_min": float(fa.min()), "final_max": float(fa.max()),
                        "start0_initial": float(res["trajs"][0][0]), "max_radiated_power": float(max(powers))}
    print(f"[relay] {len(fa)} starts: min {fa.min():.10f} max {fa.max():.10f} (spread {fa.max() - fa.min():.2e}); "
          f"start-0 initial value {res['trajs'][0][0]:.6f}; radiated power {min(powers):.6f}..{max(powers):.6f}; "
          f"iters {res['num_iters'].min()}..{res['num_iters'].max()}; stop {sorted(set(res['stop_reason']))}")

    res_dir = HERE / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    np.savez(res_dir / "results.npz", **out)
    metadata = {"config": cfg, "environment": meta.collect(REPO), "duration_s": time.perf_counter() - t0,
                "summary": summary, "units": "nats"}
    (res_dir / "metadata.json").write_text(json.dumps(metadata, indent=1) + "\n")
    print(f"saved {res_dir / 'results.npz'}")


if __name__ == "__main__":
    main()
