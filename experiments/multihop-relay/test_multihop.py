"""Checks for the multi-hop relay experiment. Run from the repository root:

    uv run pytest experiments/multihop-relay -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0]))

import model  # noqa: E402
import network  # noqa: E402
from common.pga import pga_backtracking  # noqa: E402

P = 3.0
KW = dict(n_relay_layers=3, layer_width=2, d=3, edge_prob=0.7, skip_decay=0.6,
          channel_sigma2=1.0, noise_var=0.8)


@pytest.fixture
def net():
    n, _ = network.generate(11, **KW)
    return n


def rand_vars(net, structure, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    shape = (net.d, net.d) if structure == "matrix" else (1,)
    out = []
    for _ in net.relays:
        v = torch.complex(torch.randn(*shape, generator=g, dtype=torch.float64),
                          torch.randn(*shape, generator=g, dtype=torch.float64))
        out.append(scale * v * (np.sqrt(P) / torch.linalg.norm(v)))
    return out


def test_network_is_valid_and_has_skip_edges(net):
    assert network._invalid_reason(net) is None
    span = net.layer[net.edges[:, 0]] - net.layer[net.edges[:, 1]]
    assert (span >= 1).all() and (span >= 2).any()          # not a purely layered network
    assert (net.edges[:, 0] > net.edges[:, 1]).all()        # topological indexing


def test_generation_is_deterministic():
    a, _ = network.generate(11, **KW)
    b, _ = network.generate(11, **KW)
    assert np.array_equal(a.edges, b.edges) and np.array_equal(a.H, b.H)


@pytest.mark.parametrize("structure", ["matrix", "scalar"])
def test_radiated_power_equals_whitened_norm(net, structure):
    H = torch.from_numpy(net.H)
    for scale in (1.0, 0.4):
        v = rand_vars(net, structure, 0, scale)
        out = model.forward(net, H, v, structure)
        for r, x in zip(net.relays, v):
            assert abs(float(out["power"][r]) - float(torch.linalg.norm(x) ** 2)) < 1e-10


@pytest.mark.parametrize("structure", ["matrix", "scalar"])
def test_matches_explicit_structural_equation_solution(net, structure):
    H = torch.from_numpy(net.H)
    v = rand_vars(net, structure, 1)
    out = model.forward(net, H, v, structure)
    F = {r: out["F"][r].numpy() for r in net.relays}
    ref = model.explicit_reference(net, F)
    i1, i2, i12 = (float(x) for x in model.rates(net, H, v, structure))
    assert abs(i1 - ref["I1"]) < 1e-10
    assert abs(i2 - ref["I2"]) < 1e-10
    assert abs(i12 - ref["I12"]) < 1e-10
    for r in net.relays:
        assert abs(float(out["power"][r]) - ref["power"][r]) < 1e-10
        assert abs(ref["power"][r] - P) < 1e-10              # full-power variables


@pytest.mark.parametrize("structure", ["matrix", "scalar"])
def test_autograd_gradient_matches_finite_difference(net, structure):
    H = torch.from_numpy(net.H)
    f = lambda ps: model.weighted_sum_rate(net, H, ps, structure, 2.0, 1.0)  # noqa: E731
    v = rand_vars(net, structure, 2)
    leaves = [x.clone().requires_grad_(True) for x in v]
    grads = torch.autograd.grad(f(leaves), leaves)
    eps = 1e-6
    for seed in range(3):
        D = rand_vars(net, structure, 100 + seed)
        fd = (float(f([x + eps * dx for x, dx in zip(v, D)]))
              - float(f([x - eps * dx for x, dx in zip(v, D)]))) / (2 * eps)
        ad = sum(float(torch.real(torch.sum(g.conj() * dx))) for g, dx in zip(grads, D))
        assert abs(fd - ad) < 1e-6 * max(1.0, abs(fd))


def test_scalar_design_is_reproduced_by_matrix_variables(net):
    H = torch.from_numpy(net.H)
    g = rand_vars(net, "scalar", 3)
    m = model.scalar_to_matrix(net, H, g)
    a = [float(x) for x in model.rates(net, H, g, "scalar")]
    b = [float(x) for x in model.rates(net, H, m, "matrix")]
    assert np.allclose(a, b, atol=1e-10)
    for x in m:
        assert abs(float(torch.linalg.norm(x) ** 2) - P) < 1e-10


def test_projection(net):
    proj = model.make_projector(P)
    v = rand_vars(net, "matrix", 4, scale=3.0)
    a = proj(v)
    assert all(abs(float(torch.linalg.norm(x) ** 2) - P) < 1e-12 for x in a)
    small = rand_vars(net, "matrix", 5, scale=0.3)
    assert all(torch.equal(x, y) for x, y in zip(proj(small), small))


@pytest.mark.parametrize("structure", ["matrix", "scalar"])
def test_pga_is_monotone_and_respects_the_power_constraint(net, structure):
    H = torch.from_numpy(net.H)
    f = lambda ps: model.weighted_sum_rate(net, H, ps, structure, 2.0, 1.0)  # noqa: E731
    res = pga_backtracking(f, rand_vars(net, structure, 6), model.make_projector(P),
                           max_iters=100, eta0=0.01)
    assert all(b > a for a, b in zip(res.objective, res.objective[1:]))
    out = model.forward(net, H, res.params, structure)
    assert all(float(out["power"][r]) <= P * (1 + 1e-10) for r in net.relays)


def test_matrix_started_from_scalar_design_is_no_worse(net):
    H = torch.from_numpy(net.H)
    g = model.conventional_af(net, P)
    f = lambda ps: model.weighted_sum_rate(net, H, ps, "matrix", 2.0, 1.0)  # noqa: E731
    u0 = float(model.weighted_sum_rate(net, H, g, "scalar", 2.0, 1.0))
    res = pga_backtracking(f, model.scalar_to_matrix(net, H, g), model.make_projector(P),
                           max_iters=50, eta0=0.01)
    assert abs(res.objective[0] - u0) < 1e-10
    assert res.objective[-1] >= u0
