"""Projected gradient ascent with a backtracking line search.

Shared by all experiments in this repository. The loop is deliberately small:

    candidate = project(params + eta * grad)
    accept the candidate only if the objective strictly increases
        (default), or, with armijo_sigma > 0, only if it satisfies the Armijo
        sufficient-increase condition along the projection arc,
            f(cand) - f(params) >= armijo_sigma * Re<grad, cand - params>
        accepted -> eta *= grow
        rejected -> eta *= shrink, retry (up to max_backtrack times)

The gradient is obtained by reverse-mode automatic differentiation of the
objective closure (for a real objective of complex parameters, PyTorch returns
the steepest-ascent direction, i.e. twice the conjugate Wirtinger derivative).

Every accepted iterate is passed to an optional ``record`` callback, so the
trajectory stored on disk is exactly the sequence of iterates the optimizer
visited. Nothing is smoothed, interpolated, or resampled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch

Objective = Callable[[Sequence[torch.Tensor]], torch.Tensor]
Projector = Callable[[Sequence[torch.Tensor]], list[torch.Tensor]]


@dataclass
class PGAResult:
    params: list[torch.Tensor]          # final iterate (detached)
    objective: list[float]              # objective at iterate 0, 1, ..., n_accepted
    step_sizes: list[float]             # accepted step size of iterate 1, ..., n_accepted
    n_evals: int                        # number of objective evaluations
    stop_reason: str                    # "window", "step_underflow", or "max_iters"
    records: list = field(default_factory=list)   # record(params) at each iterate


def pga_backtracking(
    objective: Objective,
    params0: Sequence[torch.Tensor],
    project: Projector,
    *,
    max_iters: int,
    eta0: float,
    grow: float = 1.2,
    shrink: float = 0.5,
    max_backtrack: int = 30,
    eta_min: float = 1e-14,
    stop_window: int = 0,
    stop_rtol: float = 0.0,
    armijo_sigma: float = 0.0,
    eta_trial_min: float = 0.0,
    eta_trial_max: float = float("inf"),
    record: Callable[[Sequence[torch.Tensor]], object] | None = None,
) -> PGAResult:
    """Maximize ``objective`` over the feasible set defined by ``project``.

    Args:
        objective: maps a list of tensors to a real scalar tensor.
        params0: initial point (projected onto the feasible set before use).
        project: Euclidean projection onto the feasible set (returns new tensors).
        max_iters: maximum number of accepted iterations.
        eta0: initial step size.
        grow, shrink: step-size multipliers after acceptance / rejection.
        max_backtrack: maximum number of rejections per iteration.
        eta_min: stop when the step size falls below this value.
        stop_window, stop_rtol: if stop_window > 0, stop when the objective
            gain over the last ``stop_window`` accepted iterations is below
            ``stop_rtol * |objective|``.
        armijo_sigma: if 0 (default), a candidate is accepted when the objective
            strictly increases. If > 0, it is accepted when
            f(cand) - f(params) >= armijo_sigma * Re<grad, cand - params>,
            the Armijo rule along the projection arc. ``grad`` is the gradient
            returned by PyTorch, for which Re<grad, d> is the directional
            derivative of the real objective along d.
        eta_trial_min, eta_trial_max: the trial step that opens each iteration
            (the previously accepted step times ``grow``) is clipped to this
            interval. The defaults (0, inf) leave it unclipped. A bounded trial
            step is what the convergence results for the gradient projection
            method with an Armijo rule assume.
        record: optional callback evaluated (without gradients) at the initial
            point and after every accepted iteration.
    """
    with torch.no_grad():
        params = [p.clone() for p in project([p.detach() for p in params0])]

    n_evals = 0

    def value_and_grad(ps: list[torch.Tensor]):
        nonlocal n_evals
        leaves = [p.clone().requires_grad_(True) for p in ps]
        val = objective(leaves)
        grads = torch.autograd.grad(val, leaves)
        n_evals += 1
        return float(val.detach()), [g.detach() for g in grads]

    def value(ps: list[torch.Tensor]) -> float:
        nonlocal n_evals
        with torch.no_grad():
            n_evals += 1
            return float(objective(ps))

    def snapshot(ps: list[torch.Tensor]):
        with torch.no_grad():
            return record(ps) if record is not None else None

    val, grads = value_and_grad(params)
    traj = [val]
    steps: list[float] = []
    records = [snapshot(params)] if record is not None else []
    eta = eta0
    stop_reason = "max_iters"

    for _ in range(max_iters):
        accepted = False
        for _ in range(max_backtrack):
            with torch.no_grad():
                cand = project([p + eta * g for p, g in zip(params, grads)])
            cand_val = value(cand)
            if armijo_sigma > 0.0:
                with torch.no_grad():
                    slope = sum(float(torch.sum((g.conj() * (c - p)).real))
                                for g, c, p in zip(grads, cand, params))
                ok = slope > 0.0 and cand_val - val >= armijo_sigma * slope
            else:
                ok = cand_val > val
            if ok:
                accepted = True
                break
            eta *= shrink
            if eta < eta_min:
                break
        if not accepted:
            stop_reason = "step_underflow"
            break

        params = [c.clone() for c in cand]
        steps.append(eta)
        val, grads = value_and_grad(params)
        traj.append(val)
        if record is not None:
            records.append(snapshot(params))
        eta = min(max(eta * grow, eta_trial_min), eta_trial_max)

        if stop_window and len(traj) > stop_window:
            if traj[-1] - traj[-1 - stop_window] < stop_rtol * abs(traj[-1]):
                stop_reason = "window"
                break

    return PGAResult(
        params=[p.detach().clone() for p in params],
        objective=traj,
        step_sizes=steps,
        n_evals=n_evals,
        stop_reason=stop_reason,
        records=records,
    )


def line_search_options(cfg: dict) -> dict:
    """Optional line-search settings of an ``optimization`` config section.

    Keys that are absent keep the defaults of ``pga_backtracking`` (accept any
    strict increase, unclipped trial step), so older configs behave as before.
    """
    keys = ("armijo_sigma", "eta_trial_min", "eta_trial_max")
    return {k: float(cfg[k]) for k in keys if k in cfg}
