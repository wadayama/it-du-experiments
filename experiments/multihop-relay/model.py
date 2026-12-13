"""Multi-hop relay network: forward pass with sequential whitening, and rates.

Signal model (complex, circularly symmetric). V_i denotes the signal RECEIVED
by node i:

    sources  s in {s1, s2}:  V_s = S_s ~ CN(0, I)            (isotropic, power d)
    relay / sink  i:         V_i = sum_{j in pa(i)} H_ij X_j + N_i,  N_i ~ CN(0, s2 I)
    transmitted signals:     X_s = V_s,   X_r = F_r V_r      (relay precoding matrix F_r)

Per-relay radiated power constraint, with K_rr = Cov(V_r):

    tr(F_r K_rr F_r^H) <= P_relay.

K_rr depends on every upstream relay matrix. With the Cholesky factor
K_rr = L_r L_r^H and the whitened variable  Fhat_r = F_r L_r,  the constraint is
the fixed Frobenius ball ||Fhat_r||_F^2 <= P_relay. The forward pass visits the
relays in topological order, reads K_rr from the K-recursion (cmi-dag), and
recovers F_r = Fhat_r L_r^{-1}; gradients flow through this recovery.

Relay structures:
    "matrix": Fhat_r is a free d x d complex matrix (relay precoding matrix).
    "scalar": F_r = g_r I with one complex gain per relay (scalar-gain AF). The
              optimization variable is ghat_r with |ghat_r|^2 <= P_relay and
              g_r = ghat_r / sqrt(tr K_rr), so that the radiated power is |ghat_r|^2.

Rates (nats), evaluated by cmi-dag:
    I1 = I(S1; V_t | S2),  I2 = I(S2; V_t | S1),  I12 = I(S1, S2; V_t).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from cmi_dag import GaussianDAG

from network import Network

DTYPE = torch.complex128


def _name(i: int) -> str:
    return f"V{i}"


def forward(net: Network, H: torch.Tensor, variables: Sequence[torch.Tensor], structure: str) -> dict:
    """Build the DAG for the given whitened variables.

    Args:
        net: network description.
        H: (n_edges, d, d) channel tensor.
        variables: one tensor per relay, in the order of ``net.relays``.
            "matrix": d x d;  "scalar": shape (1,) complex.
        structure: "matrix" or "scalar".

    Returns: dict with the DAG, the relay matrices F_r, and the radiated powers.
    """
    d = net.d
    eye = torch.eye(d, dtype=DTYPE)
    dag = GaussianDAG()
    for s in net.sources:
        dag.add_source(_name(s), cov=eye)
    F: dict[int, torch.Tensor] = {s: eye for s in net.sources}
    power: dict[int, torch.Tensor] = {}
    var = dict(zip(net.relays, variables))

    for i in list(net.relays) + [net.sink]:
        parents = {_name(p): H[e] @ F[p] for p, e in net.parents(i)}
        dag.add_node(_name(i), parents=parents, noise=net.noise_var * eye)
        if i == net.sink:
            break
        K = dag.cov(_name(i))
        K = (K + K.conj().T) / 2
        if structure == "matrix":
            L = torch.linalg.cholesky(K)
            # F L = Fhat  ->  F = Fhat L^{-1}
            F[i] = torch.linalg.solve_triangular(L, var[i], upper=False, left=False)
        elif structure == "scalar":
            g = var[i] / torch.sqrt(torch.real(torch.trace(K)))
            F[i] = g * eye
        else:
            raise ValueError(structure)
        power[i] = torch.real(torch.trace(F[i] @ K @ F[i].conj().T))
    return {"dag": dag, "F": F, "power": power}


def rates(net: Network, H: torch.Tensor, variables: Sequence[torch.Tensor], structure: str):
    """(I1, I2, I12) in nats."""
    dag = forward(net, H, variables, structure)["dag"]
    s1, s2, t = _name(net.sources[0]), _name(net.sources[1]), _name(net.sink)
    i1 = dag.cmi(A=[s1], B=[t], C=[s2])
    i2 = dag.cmi(A=[s2], B=[t], C=[s1])
    i12 = dag.cmi(A=[s1, s2], B=[t])
    return i1, i2, i12


def weighted_sum_rate(net: Network, H: torch.Tensor, variables: Sequence[torch.Tensor],
                      structure: str, w1: float, w2: float) -> torch.Tensor:
    """U_w = (w1 - w2) I1 + w2 I12."""
    dag = forward(net, H, variables, structure)["dag"]
    s1, s2, t = _name(net.sources[0]), _name(net.sources[1]), _name(net.sink)
    i12 = dag.cmi(A=[s1, s2], B=[t])
    if w1 == w2:
        return w2 * i12
    return (w1 - w2) * dag.cmi(A=[s1], B=[t], C=[s2]) + w2 * i12


def make_projector(p_relay: float):
    """Project each relay variable onto its own ball ||.||_F^2 <= P_relay."""
    radius = float(np.sqrt(p_relay))

    def project(params: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        out = []
        for p in params:
            nrm = float(torch.linalg.norm(p))
            out.append(p * (radius / nrm) if nrm > radius else p.clone())
        return out
    return project


def conventional_af(net: Network, p_relay: float) -> list[torch.Tensor]:
    """Scalar-gain AF at full power with zero phase: ghat_r = sqrt(P_relay)."""
    return [torch.full((1,), float(np.sqrt(p_relay)), dtype=DTYPE) for _ in net.relays]


def scalar_to_matrix(net: Network, H: torch.Tensor, scalars: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Whitened matrix variables Fhat_r = g_r L_r that realize a given scalar-gain design."""
    out = forward(net, H, scalars, "scalar")
    dag, F = out["dag"], out["F"]
    res = []
    for r in net.relays:
        K = dag.cov(_name(r))
        K = (K + K.conj().T) / 2
        res.append((F[r] @ torch.linalg.cholesky(K)).detach())
    return res


# ---------------------------------------------------------------------------
# Independent reference (tests only): structural-equation solution in NumPy.
# ---------------------------------------------------------------------------
def explicit_reference(net: Network, F: dict[int, np.ndarray]) -> dict:
    """Solve V = A V + B S + N for all non-source nodes by one matrix inverse.

    Independent of the K-recursion: stacks every relay/sink signal, inverts
    (I - A), and reads covariances and rates from the closed-form joint Gaussian.
    """
    d = net.d
    nodes = list(net.relays) + [net.sink]
    pos = {n: k for k, n in enumerate(nodes)}
    m = len(nodes) * d
    A = np.zeros((m, m), dtype=complex)
    B = np.zeros((m, 2 * d), dtype=complex)
    for e, (c, p) in enumerate(net.edges):
        c, p = int(c), int(p)
        rows = slice(pos[c] * d, (pos[c] + 1) * d)
        if p in net.sources:
            k = net.sources.index(p)
            B[rows, k * d:(k + 1) * d] += net.H[e]
        else:
            A[rows, pos[p] * d:(pos[p] + 1) * d] += net.H[e] @ F[p]
    T = np.linalg.inv(np.eye(m) - A)
    G = T @ B                                   # signal transfer from [S1; S2]
    Cn = net.noise_var * T @ T.conj().T         # covariance of the propagated noise
    cov = G @ G.conj().T + Cn

    def block(mat, n):
        s = slice(pos[n] * d, (pos[n] + 1) * d)
        return mat[s, s]

    power = {r: float(np.real(np.trace(F[r] @ block(cov, r) @ F[r].conj().T))) for r in net.relays}
    ts = slice(pos[net.sink] * d, (pos[net.sink] + 1) * d)
    Gt, Nt = G[ts], Cn[ts, ts]
    G1, G2 = Gt[:, :d], Gt[:, d:]
    ld = lambda x: float(np.linalg.slogdet(x)[1])  # noqa: E731
    i1 = ld(Nt + G1 @ G1.conj().T) - ld(Nt)
    i2 = ld(Nt + G2 @ G2.conj().T) - ld(Nt)
    i12 = ld(Nt + Gt @ Gt.conj().T) - ld(Nt)
    return {"I1": i1, "I2": i2, "I12": i12, "power": power,
            "K": {r: block(cov, r) for r in net.relays}}
