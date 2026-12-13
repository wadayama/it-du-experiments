"""Convex benchmark for the weighted sum-rate of the two-user MIMO MAC.

In the input covariances Q_k = F_k F_k^H the problem

    maximize   (w1 - w2) log det(I + H1 Q1 H1^H / s2)
               + w2 log det(I + (H1 Q1 H1^H + H2 Q2 H2^H) / s2)
    subject to Q1, Q2 Hermitian PSD,  tr(Q1) + tr(Q2) <= P

is concave for w1 >= w2 >= 0, so a conic solver returns the global optimum.
For w1 = w2 it is the sum capacity under the sum power constraint.

Two independent pieces:

* ``solve`` -- CVXPY model. A complex Hermitian log-det is expressed through
  the real embedding  R(M) = [[Re M, -Im M], [Im M, Re M]],  for which
  log det R(M) = 2 log det M.
* ``certificate`` -- a solver-independent optimality certificate in NumPy.
  For a concave U and any feasible Q,
      U* <= U(Q) + max_{Q' feasible} <grad U(Q), Q' - Q>
          = U(Q) + P * max(lmax(G1), lmax(G2), 0) - tr(G1 Q1) - tr(G2 Q2),
  where G_k is the gradient of U with respect to Q_k. The second term (the
  Frank-Wolfe gap) is a rigorous bound on the suboptimality of Q.
  It holds for ANY feasible Q, however it was obtained, so it is applied both
  to the solver output and to Q_k = F_k F_k^H of the projected-gradient result.
  The gap is first order in the distance to the optimum while the objective
  error is second order; an interior-point solution accurate to ~1e-8 in the
  objective therefore certifies itself only to ~1e-4.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np


def _real_embed(m):
    return cp.bmat([[cp.real(m), -cp.imag(m)], [cp.imag(m), cp.real(m)]])


def solve(H1: np.ndarray, H2: np.ndarray, noise_var: float, total_power: float,
          w1: float, w2: float, *, solver: str = "CLARABEL") -> dict:
    """Solve the concave covariance problem. Returns the optimum and the solver status."""
    if not (w1 >= w2 >= 0):
        raise ValueError("the problem is concave only for w1 >= w2 >= 0")
    d_y, d1 = H1.shape
    d2 = H2.shape[1]
    Q1 = cp.Variable((d1, d1), hermitian=True)
    Q2 = cp.Variable((d2, d2), hermitian=True)
    eye = np.eye(d_y)
    S1 = H1 @ Q1 @ H1.conj().T / noise_var
    S2 = H2 @ Q2 @ H2.conj().T / noise_var
    # log det of the complex matrix = 0.5 * log det of its real embedding
    obj = 0.5 * w2 * cp.log_det(_real_embed(eye + S1 + S2))
    if w1 > w2:
        obj = obj + 0.5 * (w1 - w2) * cp.log_det(_real_embed(eye + S1))
    cons = [Q1 >> 0, Q2 >> 0, cp.real(cp.trace(Q1)) + cp.real(cp.trace(Q2)) <= total_power]
    prob = cp.Problem(cp.Maximize(obj), cons)
    prob.solve(solver=solver)
    return {
        "status": prob.status,
        "solver": solver,
        "value_solver": float(prob.value),
        "Q1": np.asarray(Q1.value),
        "Q2": np.asarray(Q2.value),
    }


def rates(Q1: np.ndarray, Q2: np.ndarray, H1: np.ndarray, H2: np.ndarray,
          noise_var: float) -> tuple[float, float, float]:
    """(I1, I2, I12) in nats for input covariances Q1, Q2 (NumPy, explicit log-dets)."""
    eye = np.eye(H1.shape[0])
    a1 = H1 @ Q1 @ H1.conj().T / noise_var
    a2 = H2 @ Q2 @ H2.conj().T / noise_var
    ld = lambda m: float(np.linalg.slogdet(m)[1])  # noqa: E731
    return ld(eye + a1), ld(eye + a2), ld(eye + a1 + a2)


def feasible_point(Q1: np.ndarray, Q2: np.ndarray, total_power: float):
    """Map a solver output to an exactly feasible point (Hermitian, PSD, trace <= P)."""
    def psd(q):
        q = (q + q.conj().T) / 2
        lam, v = np.linalg.eigh(q)
        return (v * np.clip(lam, 0.0, None)) @ v.conj().T

    Q1, Q2 = psd(Q1), psd(Q2)
    tr = float(np.real(np.trace(Q1) + np.trace(Q2)))
    if tr > total_power:
        Q1, Q2 = Q1 * (total_power / tr), Q2 * (total_power / tr)
    return Q1, Q2


def certificate(Q1: np.ndarray, Q2: np.ndarray, H1: np.ndarray, H2: np.ndarray,
                noise_var: float, total_power: float, w1: float, w2: float) -> dict:
    """Objective value at a feasible (Q1, Q2) and a rigorous upper bound on the optimum."""
    eye = np.eye(H1.shape[0])
    a1 = H1 @ Q1 @ H1.conj().T / noise_var
    a2 = H2 @ Q2 @ H2.conj().T / noise_var
    inv1 = np.linalg.inv(eye + a1)
    inv12 = np.linalg.inv(eye + a1 + a2)
    # d/dQ log det(I + H Q H^H / s2) = H^H (I + ...)^{-1} H / s2
    G1 = ((w1 - w2) * H1.conj().T @ inv1 @ H1 + w2 * H1.conj().T @ inv12 @ H1) / noise_var
    G2 = (w2 * H2.conj().T @ inv12 @ H2) / noise_var
    i1, _, i12 = rates(Q1, Q2, H1, H2, noise_var)
    value = (w1 - w2) * i1 + w2 * i12
    lmax = max(np.linalg.eigvalsh(G1)[-1], np.linalg.eigvalsh(G2)[-1], 0.0)
    gap = total_power * lmax - float(np.real(np.trace(G1 @ Q1) + np.trace(G2 @ Q2)))
    return {"value": float(value), "fw_gap": float(gap), "upper_bound": float(value + gap)}


def waterfilling_capacity(H: np.ndarray, noise_var: float, total_power: float) -> float:
    """Single-user MIMO capacity (nats) by water-filling; used only as a test oracle."""
    g = np.linalg.svd(H, compute_uv=False) ** 2 / noise_var
    g = np.sort(g[g > 1e-14])[::-1]
    for k in range(len(g), 0, -1):
        mu = (total_power + np.sum(1.0 / g[:k])) / k
        p = mu - 1.0 / g[:k]
        if p[-1] > 0:
            return float(np.sum(np.log1p(g[:k] * p)))
    return 0.0
