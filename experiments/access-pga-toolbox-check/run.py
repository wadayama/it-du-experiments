"""Reproduce two results of the paper with the public libraries only.

Usage (from the repository root):

    uv run python experiments/access-pga-toolbox-check/run.py

Reads config.yaml and writes results/results.npz and results/metadata.json.

The objective is built with cmi-dag and maximized with
pga_toolbox.pga_ascent_armijo; nothing from experiments/common is used for the
optimization. Channels, starting points and reference values are read from the
result files of experiments/access-verification and experiments/access-mac.
All mutual informations are in nats.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from cmi_dag import GaussianDAG
from pga_toolbox import pga_ascent_armijo, project_total_power

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "experiments"))

from common import meta  # noqa: E402  (run metadata only)

DTYPE = torch.complex128


def eye(n: int) -> torch.Tensor:
    return torch.eye(n, dtype=DTYPE)


def commit_of(package: str) -> str:
    try:
        info = json.loads(md.distribution(package).read_text("direct_url.json"))
        return info["vcs_info"]["commit_id"]
    except Exception:  # noqa: BLE001 - metadata only
        return "unknown"


def solve(objective, starts: list[list[torch.Tensor]], power: float, o: dict):
    """Run pga_ascent_armijo from every starting point.

    Returns the final values, the numbers of accepted iterations, the
    trajectories (initial value followed by the accepted values) and the
    final powers.
    """
    finals, iters, trajs, powers = [], [], [], []
    projector = lambda ps: project_total_power(ps, power)  # noqa: E731
    for st in starts:
        params = [p.clone().requires_grad_(True) for p in st]
        closure = lambda: objective(params)  # noqa: E731
        with torch.no_grad():
            initial = float(closure())
        history = pga_ascent_armijo(
            closure, params, projector=projector,
            max_iter=int(o["max_iter"]),
            e0=float(o["first_trial_step"]) / float(o["grow"]),
            e_min=float(o["e_min"]), e_max=float(o["e_max"]),
            c=float(o["c"]), grow=float(o["grow"]), shrink=float(o["shrink"]),
            max_bt=int(o["max_bt"]),
        )
        with torch.no_grad():
            final = float(closure())
            powers.append(sum(float(torch.linalg.norm(p) ** 2) for p in params))
        finals.append(final)
        iters.append(len(history))
        trajs.append(np.array([initial, *history]))
    return np.array(finals), np.array(iters), trajs, np.array(powers)


def main() -> None:
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=HERE / "config.yaml")
    ap.add_argument("--results-dir", type=Path, default=HERE / "results")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    o = cfg["optimization"]
    out: dict[str, np.ndarray] = {}
    summary: dict[str, dict] = {}
    t0 = time.perf_counter()

    # ---- single link: I(S;Y) for Y = H F S + N, ||F||_F^2 <= P -------------------
    ref = np.load(REPO / "experiments" / cfg["problems"]["single_link"]["reference"] / "results" / "results.npz")
    H = torch.from_numpy(ref["H"])
    s2, P = float(ref["noise_var"]), float(ref["total_power"])
    starts = [[torch.from_numpy(f)] for f in ref["F_starts"]]

    def mi_single(ps):
        dag = GaussianDAG()
        dag.add_source("S", cov=eye(ps[0].shape[1]))
        dag.add_node("Y", parents={"S": H @ ps[0]}, noise=s2 * eye(H.shape[0]))
        return dag.cmi(A=["S"], B=["Y"])

    fin, its, trajs, pw = solve(mi_single, starts, P, o)
    wf = float(ref["waterfilling"])
    out.update(single_final=fin, single_num_iters=its, single_final_power=pw,
               single_waterfilling=np.array(wf), single_reference_final=ref["direct_final"],
               single_reference_num_iters=ref["direct_num_iters"])
    for i, t in enumerate(trajs):
        out[f"single_start{i:02d}_traj"] = t
    summary["single_link"] = {
        "num_starts": len(starts),
        "waterfilling": wf,
        "final_min": float(fin.min()), "final_max": float(fin.max()),
        "max_abs_gap_to_waterfilling": float(np.abs(fin - wf).max()),
        "max_abs_diff_to_reference_runs": float(np.abs(fin - ref["direct_final"]).max()),
        "iters_min": int(its.min()), "iters_max": int(its.max()),
        "reference_iters_min": int(ref["direct_num_iters"].min()),
        "reference_iters_max": int(ref["direct_num_iters"].max()),
        "num_starts_with_same_iteration_count": int(np.sum(its == ref["direct_num_iters"])),
    }
    print("[single link]", json.dumps(summary["single_link"]))

    # ---- two-user MAC: U = (w1 - w2) I(S1;Y|S2) + w2 I(S1,S2;Y) ------------------
    pm = cfg["problems"]["mac_wsr"]
    ref = np.load(REPO / "experiments" / pm["reference"] / "results" / "results.npz")
    name = pm["weights_name"]
    H1, H2 = torch.from_numpy(ref["H1"]), torch.from_numpy(ref["H2"])
    s2, P = float(ref["noise_var"]), float(ref["total_power"])
    w1, w2 = (float(x) for x in ref[f"{name}_weights"])
    starts = [[torch.from_numpy(a), torch.from_numpy(b)] for a, b in zip(ref["F1_starts"], ref["F2_starts"])]

    def wsr(ps):
        dag = GaussianDAG()
        dag.add_source("S1", cov=eye(ps[0].shape[1]))
        dag.add_source("S2", cov=eye(ps[1].shape[1]))
        dag.add_node("Y", parents={"S1": H1 @ ps[0], "S2": H2 @ ps[1]}, noise=s2 * eye(H1.shape[0]))
        i1 = dag.cmi(A=["S1"], B=["Y"], C=["S2"])
        i12 = dag.cmi(A=["S1", "S2"], B=["Y"])
        return (w1 - w2) * i1 + w2 * i12

    fin, its, trajs, pw = solve(wsr, starts, P, o)
    bench = float(ref[f"{name}_bench_value"])
    ref_fin = ref[f"{name}_final_U"]
    out.update(mac_final=fin, mac_num_iters=its, mac_final_power=pw, mac_weights=np.array([w1, w2]),
               mac_bench_value=np.array(bench), mac_reference_final=ref_fin,
               mac_reference_num_iters=ref[f"{name}_num_iters"])
    for i, t in enumerate(trajs):
        out[f"mac_start{i:02d}_traj"] = t
    summary["mac_wsr"] = {
        "num_starts": len(starts), "weights": [w1, w2],
        "convex_benchmark": bench,
        "final_min": float(fin.min()), "final_max": float(fin.max()),
        "max_abs_gap_to_convex_benchmark": float(np.abs(fin - bench).max()),
        "max_abs_diff_to_reference_runs": float(np.abs(fin - ref_fin).max()),
        "iters_min": int(its.min()), "iters_max": int(its.max()),
        "reference_iters_min": int(ref[f"{name}_num_iters"].min()),
        "reference_iters_max": int(ref[f"{name}_num_iters"].max()),
        "note": "the reference runs stop by a window rule (gain over 50 iterations below 1e-12 |U|); "
                "pga-toolbox runs until no step is accepted, so the iteration counts differ",
    }
    print("[MAC]", json.dumps(summary["mac_wsr"]))

    args.results_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.results_dir / "results.npz", **out)
    info = meta.collect(REPO)
    info["packages"]["pga-toolbox"] = md.version("pga-toolbox")
    info["pga_toolbox_commit"] = commit_of("pga-toolbox")
    info.update(config=cfg, summary=summary, wall_seconds=round(time.perf_counter() - t0, 2))
    (args.results_dir / "metadata.json").write_text(json.dumps(info, indent=2))
    print(f"wall {info['wall_seconds']} s")


if __name__ == "__main__":
    main()
