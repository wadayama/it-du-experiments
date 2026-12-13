"""Correctness checks against closed forms.

Usage (from the repository root):

    uv run python experiments/access-verification/run.py

Reads config.yaml and writes results/results.npz and results/metadata.json.

Checks (all quantities in nats):
  1. single-link MIMO: projected gradient method vs the water-filling capacity;
  2. AD gradient vs the Palomar-Verdu closed form (1/s2) H^H H F E, where
     E = (I + F^H H^H H F / s2)^{-1} is the MMSE matrix (PyTorch returns twice
     the conjugate Wirtinger derivative of a real function);
  3. AD gradient vs central finite differences;
  4. virtual edge: the precoder is modeled as an edge S -> X followed by a fixed
     edge X -> Y; same optimum as check 1;
  5. diamond network: covariances and I(S;Y) from the K-recursion vs the closed
     form Sigma = (I - A)^{-1} D (I - A)^{-H} of the structural equations.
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


def mi_direct(F: torch.Tensor, H: torch.Tensor, s2: float) -> torch.Tensor:
    """I(S;Y) for Y = H F S + N via cmi-dag."""
    dag = GaussianDAG()
    dag.add_source("S", cov=eye(F.shape[1]))
    dag.add_node("Y", parents={"S": H @ F}, noise=s2 * eye(H.shape[0]))
    return dag.cmi(A=["S"], B=["Y"])


def mi_virtual(Q: torch.Tensor, H: torch.Tensor, s2: float, eps: float) -> torch.Tensor:
    """I(S;Y) for X = Q S + N_X (variance eps), Y = H X + N via cmi-dag."""
    dag = GaussianDAG()
    dag.add_source("S", cov=eye(Q.shape[1]))
    dag.add_node("X", parents={"S": Q}, noise=eps * eye(Q.shape[0]))
    dag.add_node("Y", parents={"X": H}, noise=s2 * eye(H.shape[0]))
    return dag.cmi(A=["S"], B=["Y"])


def waterfilling_capacity(H: np.ndarray, s2: float, P: float) -> float:
    g = np.linalg.svd(H, compute_uv=False) ** 2 / s2
    g = np.sort(g[g > 1e-14])[::-1]
    for k in range(len(g), 0, -1):
        mu = (P + np.sum(1.0 / g[:k])) / k
        p = mu - 1.0 / g[:k]
        if p[-1] > 0:
            return float(np.sum(np.log1p(g[:k] * p)))
    return 0.0


def palomar_verdu(F: np.ndarray, H: np.ndarray, s2: float) -> np.ndarray:
    """Conjugate Wirtinger derivative of I(S;Y) with respect to F."""
    G = H.conj().T @ H / s2
    E = np.linalg.inv(np.eye(F.shape[1]) + F.conj().T @ G @ F)
    return G @ F @ E


def ad_grad(f, F: torch.Tensor) -> torch.Tensor:
    x = F.clone().requires_grad_(True)
    return torch.autograd.grad(f(x), x)[0].detach()


def main() -> None:
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=HERE / "config.yaml")
    ap.add_argument("--results-dir", type=Path, default=HERE / "results")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    m, o, ic, gc, dc = (cfg[k] for k in ("model", "optimization", "initialization", "gradient_check", "diamond"))
    d, s2, P, eps = int(m["d"]), float(m["noise_var"]), float(m["total_power"]), float(m["virtual_edge_eps"])

    H = cgauss((d, d), torch.Generator().manual_seed(int(m["channel_seed"])), float(m["channel_sigma2"]))
    Hn = H.numpy()
    starts = [eye(d) * np.sqrt(P / d)]
    seeds = [-1]
    for s in range(1, int(ic["num_random"]) + 1):
        seeds.append(int(ic["seed"]) + s)
        f = cgauss((d, d), torch.Generator().manual_seed(seeds[-1]))
        starts.append(f * (np.sqrt(P) / torch.linalg.norm(f)))
    project = lambda ps: project_total_power(list(ps), P)  # noqa: E731
    opt = dict(max_iters=int(o["max_iters"]), eta0=float(o["eta0"]), grow=float(o["grow"]),
               shrink=float(o["shrink"]), max_backtrack=int(o["max_backtrack"]), eta_min=float(o["eta_min"]),
               stop_window=int(o["stop_window"]), stop_rtol=float(o["stop_rtol"]), **line_search_options(o))

    out: dict[str, np.ndarray] = {"H": Hn, "noise_var": np.array(s2), "total_power": np.array(P),
                                  "start_seeds": np.array(seeds), "F_starts": np.stack([s.numpy() for s in starts])}
    summary: dict[str, float] = {}
    t0 = time.perf_counter()

    # ---- 1. single link vs water-filling; 4. virtual edge -----------------------
    wf = waterfilling_capacity(Hn, s2, P)
    out["waterfilling"] = np.array(wf)
    for tag, f in (("direct", lambda ps: mi_direct(ps[0], H, s2)),
                   ("virtual", lambda ps: mi_virtual(ps[0], H, s2, eps))):
        finals, iters, F_fin, reasons = [], [], [], []
        for idx, st in enumerate(starts):
            r = pga_backtracking(f, [st], project, **opt)
            finals.append(r.objective[-1]); iters.append(len(r.objective) - 1)
            F_fin.append(r.params[0].numpy()); reasons.append(r.stop_reason)
            out[f"{tag}_start{idx:02d}_traj"] = np.array(r.objective)
        out[f"{tag}_final"] = np.array(finals)
        out[f"{tag}_num_iters"] = np.array(iters)
        out[f"{tag}_F_final"] = np.stack(F_fin)
        out[f"{tag}_stop_reason"] = np.array(reasons)
        fa = np.array(finals)
        summary[f"{tag}_final_min"], summary[f"{tag}_final_max"] = float(fa.min()), float(fa.max())
        summary[f"{tag}_max_abs_gap_to_waterfilling"] = float(np.abs(fa - wf).max())
        print(f"[{tag}] water-filling {wf:.10f}; {len(starts)} starts: min {fa.min():.10f} max {fa.max():.10f} "
              f"(max |gap| {np.abs(fa - wf).max():.2e}), iters {min(iters)}..{max(iters)}")

    # ---- 2. AD vs Palomar-Verdu; 3. AD vs finite differences ----------------------
    gen = torch.Generator().manual_seed(int(gc["seed"]))
    f1 = lambda F: mi_direct(F, H, s2)  # noqa: E731
    points = [torch.from_numpy(out["direct_F_final"][0])]
    for _ in range(int(gc["num_points"])):
        F = cgauss((d, d), gen)
        points.append(F * (np.sqrt(P) / torch.linalg.norm(F)))
    pv_err, fd_err = [], []
    h = float(gc["fd_step"])
    for F in points:
        g = ad_grad(f1, F)
        ref = 2.0 * palomar_verdu(F.numpy(), Hn, s2)
        pv_err.append(float(np.linalg.norm(g.numpy() - ref) / np.linalg.norm(ref)))
        for _ in range(int(gc["num_directions"])):
            D = cgauss((d, d), gen)
            D = D / torch.linalg.norm(D)
            fd = (float(f1(F + h * D)) - float(f1(F - h * D))) / (2.0 * h)
            an = float(torch.sum((g.conj() * D).real))       # directional derivative from AD
            fd_err.append(abs(fd - an) / abs(an))
    out["pv_rel_error"] = np.array(pv_err)       # entry 0: optimized precoder of start 0; others: random points
    out["fd_rel_error"] = np.array(fd_err)
    summary["pv_rel_error_max"], summary["fd_rel_error_max"] = max(pv_err), max(fd_err)
    print(f"[gradient] AD vs Palomar-Verdu: max rel. error {max(pv_err):.2e} over {len(points)} points; "
          f"AD vs finite differences: max rel. error {max(fd_err):.2e} over {len(fd_err)} directions")

    # ---- 5. diamond network vs closed-form covariance ----------------------------
    dd, ds2 = int(dc["d"]), float(dc["noise_var"])
    gen = torch.Generator().manual_seed(int(dc["seed"]))
    A_as, A_bs, A_ya, A_yb = (cgauss((dd, dd), gen) for _ in range(4))
    dag = GaussianDAG()
    dag.add_source("S", cov=eye(dd))
    dag.add_node("A", parents={"S": A_as}, noise=ds2 * eye(dd))
    dag.add_node("B", parents={"S": A_bs}, noise=ds2 * eye(dd))
    dag.add_node("Y", parents={"A": A_ya, "B": A_yb}, noise=ds2 * eye(dd))
    # closed form: V = A V + W  ->  Sigma = (I - A)^{-1} D (I - A)^{-H}, node order S, A, B, Y
    Amat = np.zeros((4 * dd, 4 * dd), dtype=complex)
    blk = lambda i: slice(i * dd, (i + 1) * dd)  # noqa: E731
    Amat[blk(1), blk(0)] = A_as.numpy(); Amat[blk(2), blk(0)] = A_bs.numpy()
    Amat[blk(3), blk(1)] = A_ya.numpy(); Amat[blk(3), blk(2)] = A_yb.numpy()
    Dmat = np.eye(4 * dd, dtype=complex) * ds2
    Dmat[blk(0), blk(0)] = np.eye(dd)
    T = np.linalg.inv(np.eye(4 * dd) - Amat)
    Sig = T @ Dmat @ T.conj().T
    cov_err = max(float(np.abs(dag.cov(n).numpy() - Sig[blk(i), blk(i)]).max()) for i, n in enumerate("SABY"))
    Sy, Sys, Ss = Sig[blk(3), blk(3)], Sig[blk(3), blk(0)], Sig[blk(0), blk(0)]
    mi_closed = float(np.linalg.slogdet(Sy)[1] - np.linalg.slogdet(Sy - Sys @ np.linalg.inv(Ss) @ Sys.conj().T)[1])
    mi_dag = float(dag.cmi(A=["S"], B=["Y"]))
    # the same quantity with the cross-covariance of the two branches dropped (what is lost without it)
    Sy_nocross = (A_ya.numpy() @ Sig[blk(1), blk(1)] @ A_ya.numpy().conj().T
                  + A_yb.numpy() @ Sig[blk(2), blk(2)] @ A_yb.numpy().conj().T + ds2 * np.eye(dd))
    out.update({"diamond_A_as": A_as.numpy(), "diamond_A_bs": A_bs.numpy(), "diamond_A_ya": A_ya.numpy(),
                "diamond_A_yb": A_yb.numpy(), "diamond_cov_max_abs_error": np.array(cov_err),
                "diamond_mi_krecursion": np.array(mi_dag), "diamond_mi_closed_form": np.array(mi_closed),
                "diamond_covY_error_without_cross": np.array(float(np.abs(Sy_nocross - Sy).max()))})
    summary.update({"diamond_cov_max_abs_error": cov_err, "diamond_mi_abs_error": abs(mi_dag - mi_closed)})
    print(f"[diamond] covariance blocks: max abs error {cov_err:.2e}; I(S;Y) K-recursion {mi_dag:.12f} "
          f"closed form {mi_closed:.12f}; error in Cov(Y) if the cross-covariance is dropped: "
          f"{float(out['diamond_covY_error_without_cross']):.3f}")

    res_dir = args.results_dir
    res_dir.mkdir(parents=True, exist_ok=True)
    np.savez(res_dir / "results.npz", **out)
    metadata = {"config": cfg, "environment": meta.collect(REPO), "duration_s": time.perf_counter() - t0,
                "summary": summary, "units": "nats"}
    (res_dir / "metadata.json").write_text(json.dumps(metadata, indent=1) + "\n")
    print(f"saved {res_dir / 'results.npz'}")


if __name__ == "__main__":
    main()
