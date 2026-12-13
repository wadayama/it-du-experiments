"""Minimal example: maximize a mutual information on a small network.

    uv run python examples/minimal.py

A source S reaches a destination D over a direct link and through a relay R:

    R = H1 F S + N_R,        D = H3 F S + H2 G R + N_D.

The source precoder F and the relay matrix G are designed to maximize I(S; D)
under Frobenius-norm budgets. The example is not part of the experiments of
the paper; it only shows the three steps of a design problem:

  1. declare the DAG and the objective          (cmi-dag),
  2. define the projection onto the constraints  (pga-toolbox),
  3. run the projected gradient method           (pga-toolbox).

To treat another network, change `objective`; to treat another rate function,
combine several calls of `dag.cmi(A=..., B=..., C=...)` in it.
"""

import torch
from cmi_dag import GaussianDAG
from pga_toolbox import pga_ascent_armijo, project_frobenius_ball

torch.set_default_dtype(torch.float64)
DTYPE = torch.complex128
d, noise_var = 3, 0.1           # antennas per node, noise variance
P_source, P_relay = 3.0, 3.0    # budgets ||F||_F^2 <= P_source, ||G||_F^2 <= P_relay
gen = torch.Generator().manual_seed(0)


def cgauss(*shape):
    """Matrix with i.i.d. CN(0, 1) entries."""
    re = torch.randn(*shape, generator=gen)
    im = torch.randn(*shape, generator=gen)
    return torch.complex(re, im) / 2**0.5


eye = torch.eye(d, dtype=DTYPE)
H1, H2, H3 = cgauss(d, d), cgauss(d, d), cgauss(d, d)   # fixed channels

# Design parameters (leaf tensors), started inside the feasible set.
F = (eye * (P_source / d) ** 0.5).clone().requires_grad_(True)
G = (eye * (P_relay / d) ** 0.5).clone().requires_grad_(True)
params = [F, G]


def objective():
    # Step 1: declare the DAG. Each node lists its parents with the edge
    # matrices, and its noise covariance.
    dag = GaussianDAG()
    dag.add_source("S", cov=eye)
    dag.add_node("R", parents={"S": H1 @ F}, noise=noise_var * eye)
    dag.add_node("D", parents={"S": H3 @ F, "R": H2 @ G}, noise=noise_var * eye)
    # Any conditional MI between groups of nodes: dag.cmi(A=[...], B=[...], C=[...]).
    return dag.cmi(A=["S"], B=["D"])          # I(S; D) in nats


def projector(ps):
    # Step 2: Euclidean projection onto the feasible set (one ball per matrix).
    return [project_frobenius_ball(ps[0], P_source), project_frobenius_ball(ps[1], P_relay)]


with torch.no_grad():
    start = float(objective())

# Step 3: projected gradient ascent with the Armijo rule along the projection arc.
history = pga_ascent_armijo(objective, params, projector=projector, max_iter=2000)

print(f"I(S;D) at the starting point : {start:.4f} nats")
print(f"I(S;D) after {len(history):4d} iterations: {history[-1]:.4f} nats")
with torch.no_grad():
    print(f"||F||_F^2 = {float(torch.linalg.norm(F) ** 2):.4f},  ||G||_F^2 = {float(torch.linalg.norm(G) ** 2):.4f}")

# Notes
# - The gradient is obtained by automatic differentiation; nothing is derived
#   by hand. Changing the topology or the objective changes only `objective`.
# - The budget on G bounds its Frobenius norm, not the power radiated by the
#   relay, tr(G K_RR G^H). For that constraint see the change of variables in
#   experiments/multihop-relay/model.py.
# - The problem is nonconvex: the result is a stationary point, and several
#   starting points should be tried (see the experiments of this repository).
