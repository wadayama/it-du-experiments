"""MIMO wiretap channel: leakage-penalized objective and closed-form references.

Model (complex, circularly symmetric):

    X = F S,  S ~ CN(0, I),   Y = H_Y X + N_Y,   Z = H_Z X + N_Z,
    N_Y, N_Z ~ CN(0, s2 I) independent,   ||F||_F^2 <= P.

Objective (nats), evaluated by cmi-dag:

    L_lam(F) = I(S; Y) - lam * I(S; Z).

For lam = 1 this is an achievable secrecy rate with the Gaussian input of
covariance F F^H. It is a difference of two concave functions of F F^H, so
projected gradient ascent is only guaranteed to reach a stationary point.

Closed-form references (NumPy, independent of cmi-dag):
  * lam = 0: the capacity of H_Y under a total power constraint (water-filling).
  * single-antenna legitimate receiver (MISOME), lam = 1: the secrecy capacity
        C = { log lmax( I + P h h^H / s2 ,  I + P H_e^H H_e / s2 ) }^+
    with lmax the largest generalized eigenvalue (Khisti and Wornell, IEEE
    Trans. Inf. Theory, vol. 56, no. 7, 2010, Theorem 2; stated there for unit
    noise variance and base-2 logarithms).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import scipy.linalg
import torch
from cmi_dag import GaussianDAG, project_total_power

DTYPE = torch.complex128


def rates(F: torch.Tensor, H_Y: torch.Tensor, H_Z: torch.Tensor, noise_var: float):
    """(I(S;Y), I(S;Z)) in nats via cmi-dag."""
    dag = GaussianDAG()
    dag.add_source("S", cov=torch.eye(F.shape[1], dtype=DTYPE))
    dag.add_node("Y", parents={"S": H_Y @ F}, noise=noise_var * torch.eye(H_Y.shape[0], dtype=DTYPE))
    dag.add_node("Z", parents={"S": H_Z @ F}, noise=noise_var * torch.eye(H_Z.shape[0], dtype=DTYPE))
    return dag.cmi(A=["S"], B=["Y"]), dag.cmi(A=["S"], B=["Z"])


def objective(params: Sequence[torch.Tensor], H_Y, H_Z, noise_var: float, lam: float) -> torch.Tensor:
    iy, iz = rates(params[0], H_Y, H_Z, noise_var)
    return iy - lam * iz


def make_projector(total_power: float):
    def project(params: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        return project_total_power(list(params), total_power)
    return project


def rates_explicit(F: np.ndarray, H_Y: np.ndarray, H_Z: np.ndarray, noise_var: float):
    """Textbook log-det formulas (tests only)."""
    Q = F @ F.conj().T
    ld = lambda H: float(np.linalg.slogdet(np.eye(H.shape[0]) + H @ Q @ H.conj().T / noise_var)[1])  # noqa: E731
    return ld(H_Y), ld(H_Z)


def waterfilling_capacity(H: np.ndarray, noise_var: float, total_power: float) -> float:
    """Capacity (nats) of Y = H X + N under tr(Q) <= P."""
    g = np.linalg.svd(H, compute_uv=False) ** 2 / noise_var
    g = np.sort(g[g > 1e-14])[::-1]
    for k in range(len(g), 0, -1):
        mu = (total_power + np.sum(1.0 / g[:k])) / k
        p = mu - 1.0 / g[:k]
        if p[-1] > 0:
            return float(np.sum(np.log1p(g[:k] * p)))
    return 0.0


def misome_secrecy_capacity(h: np.ndarray, H_e: np.ndarray, noise_var: float, total_power: float) -> float:
    """Secrecy capacity (nats) for a single-antenna legitimate receiver with channel row h."""
    h = np.asarray(h).reshape(-1, 1)                 # column vector h; y = h^H x in the reference,
    n = h.shape[0]                                    # here y = (row) x, so the Gram matrix is conj(h) h^T
    row = h.reshape(1, -1)
    A = np.eye(n) + total_power * row.conj().T @ row / noise_var
    B = np.eye(n) + total_power * H_e.conj().T @ H_e / noise_var
    lmax = float(scipy.linalg.eigh(A, B, eigvals_only=True)[-1])
    return max(0.0, float(np.log(lmax)))
