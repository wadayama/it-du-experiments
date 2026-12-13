"""Two-user MIMO MAC: conditional mutual informations and the weighted sum-rate.

Model (complex, circularly symmetric):

    Y = H1 F1 S1 + H2 F2 S2 + N,   S_k ~ CN(0, I),   N ~ CN(0, sigma^2 I)

with precoders F1, F2 under the sum power constraint
||F1||_F^2 + ||F2||_F^2 <= P. All mutual informations are in nats.

The three pentagon quantities are evaluated through the cmi-dag library
(K-recursion + log-det of Schur complements):

    I1  = I(S1; Y | S2),   I2 = I(S2; Y | S1),   I12 = I(S1, S2; Y).

Objective (weights w1 >= w2 >= 0):

    U_w = (w1 - w2) * I1 + w2 * I12,

the weighted sum-rate w1 R1 + w2 R2 at the corner point
(R1, R2) = (I1, I12 - I1) of the pentagon (user 1 decoded last).
"""

from __future__ import annotations

from typing import Sequence

import torch
from cmi_dag import GaussianDAG, project_total_power

DTYPE = torch.complex128


def pentagon(F1: torch.Tensor, F2: torch.Tensor, H1: torch.Tensor, H2: torch.Tensor,
             noise_var: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (I1, I2, I12) in nats via cmi-dag."""
    d_s1, d_s2, d_y = F1.shape[1], F2.shape[1], H1.shape[0]
    dag = GaussianDAG()
    dag.add_source("S1", cov=torch.eye(d_s1, dtype=DTYPE))
    dag.add_source("S2", cov=torch.eye(d_s2, dtype=DTYPE))
    dag.add_node(
        "Y",
        parents={"S1": H1 @ F1, "S2": H2 @ F2},
        noise=noise_var * torch.eye(d_y, dtype=DTYPE),
    )
    i1 = dag.cmi(A=["S1"], B=["Y"], C=["S2"])
    i2 = dag.cmi(A=["S2"], B=["Y"], C=["S1"])
    i12 = dag.cmi(A=["S1", "S2"], B=["Y"])
    return i1, i2, i12


def weighted_sum_rate(params: Sequence[torch.Tensor], H1: torch.Tensor, H2: torch.Tensor,
                      noise_var: float, w1: float, w2: float) -> torch.Tensor:
    """U_w = (w1 - w2) I1 + w2 I12 for params = [F1, F2]."""
    i1, _, i12 = pentagon(params[0], params[1], H1, H2, noise_var)
    return (w1 - w2) * i1 + w2 * i12


def make_projector(total_power: float):
    """Euclidean projection onto {||F1||_F^2 + ||F2||_F^2 <= P}."""
    def project(params: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        return project_total_power(list(params), total_power)
    return project


def pentagon_explicit(F1, F2, H1, H2, noise_var: float):
    """Textbook log-det formulas, independent of cmi-dag (used only in tests)."""
    d_y = H1.shape[0]
    eye = torch.eye(d_y, dtype=DTYPE)
    a1 = H1 @ F1 @ F1.conj().T @ H1.conj().T / noise_var
    a2 = H2 @ F2 @ F2.conj().T @ H2.conj().T / noise_var
    ld = lambda m: torch.linalg.slogdet(m)[1]  # noqa: E731
    return ld(eye + a1), ld(eye + a2), ld(eye + a1 + a2)
