"""Checks for the MAC experiment. Run from the repository root:

    uv run pytest experiments/mac-weighted-sum-rate -q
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

import benchmark  # noqa: E402
import model  # noqa: E402
from common.pga import pga_backtracking  # noqa: E402

S2, P = 0.7, 5.0


def cplx(rng, *shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


@pytest.fixture
def setup():
    rng = np.random.default_rng(0)
    H1, H2 = cplx(rng, 3, 4), cplx(rng, 3, 2)          # non-square on purpose
    F1, F2 = cplx(rng, 4, 4), cplx(rng, 2, 2)
    return [torch.from_numpy(a) for a in (H1, H2, F1, F2)]


def test_cmi_dag_matches_explicit_logdet(setup):
    H1, H2, F1, F2 = setup
    got = model.pentagon(F1, F2, H1, H2, S2)
    ref = model.pentagon_explicit(F1, F2, H1, H2, S2)
    for g, r in zip(got, ref):
        assert abs(float(g) - float(r)) < 1e-12


def test_autograd_gradient_matches_finite_difference(setup):
    H1, H2, F1, F2 = setup
    f = lambda ps: model.weighted_sum_rate(ps, H1, H2, S2, 2.0, 1.0)  # noqa: E731
    leaves = [F1.clone().requires_grad_(True), F2.clone().requires_grad_(True)]
    grads = torch.autograd.grad(f(leaves), leaves)
    rng = np.random.default_rng(1)
    eps = 1e-6
    for _ in range(5):
        D = [torch.from_numpy(cplx(rng, *F1.shape)), torch.from_numpy(cplx(rng, *F2.shape))]
        fd = (float(f([F1 + eps * D[0], F2 + eps * D[1]]))
              - float(f([F1 - eps * D[0], F2 - eps * D[1]]))) / (2 * eps)
        # real objective of complex variables: dU = Re <grad, D>
        ad = sum(float(torch.real(torch.sum(g.conj() * d))) for g, d in zip(grads, D))
        assert abs(fd - ad) < 1e-7 * max(1.0, abs(fd))


def test_projection_is_feasible_and_idempotent(setup):
    _, _, F1, F2 = setup
    proj = model.make_projector(P)
    a = proj([10 * F1, 10 * F2])
    assert abs(sum(float(torch.linalg.norm(x) ** 2) for x in a) - P) < 1e-12
    b = proj(a)
    assert all(torch.allclose(x, y) for x, y in zip(a, b))
    small = [0.01 * F1, 0.01 * F2]
    assert all(torch.equal(x, y) for x, y in zip(proj(small), small))   # interior untouched


def test_pga_is_monotone_and_feasible(setup):
    H1, H2, F1, F2 = setup
    f = lambda ps: model.weighted_sum_rate(ps, H1, H2, S2, 2.0, 1.0)  # noqa: E731
    res = pga_backtracking(f, [F1, F2], model.make_projector(P), max_iters=200, eta0=0.01)
    assert all(b > a for a, b in zip(res.objective, res.objective[1:]))
    assert sum(float(torch.linalg.norm(x) ** 2) for x in res.params) <= P * (1 + 1e-12)
    assert abs(float(f(res.params)) - res.objective[-1]) < 1e-13


def test_benchmark_reduces_to_waterfilling_when_user2_is_absent():
    rng = np.random.default_rng(2)
    H1, H2 = cplx(rng, 4, 4), np.zeros((4, 4), dtype=complex)
    sol = benchmark.solve(H1, H2, S2, P, 1.0, 1.0)
    Q1, Q2 = benchmark.feasible_point(sol["Q1"], sol["Q2"], P)
    cert = benchmark.certificate(Q1, Q2, H1, H2, S2, P, 1.0, 1.0)
    wf = benchmark.waterfilling_capacity(H1, S2, P)
    assert abs(cert["value"] - wf) < 1e-6
    assert cert["upper_bound"] >= wf - 1e-9


@pytest.mark.parametrize("w", [(2.0, 1.0), (1.0, 1.0), (3.0, 0.5)])
def test_benchmark_certificate_and_pga_agreement(w):
    rng = np.random.default_rng(3)
    H1n, H2n = cplx(rng, 4, 4), cplx(rng, 4, 4)
    sol = benchmark.solve(H1n, H2n, S2, P, *w)
    Q1, Q2 = benchmark.feasible_point(sol["Q1"], sol["Q2"], P)
    cert = benchmark.certificate(Q1, Q2, H1n, H2n, S2, P, *w)
    assert sol["status"] == "optimal"
    # The gap is first order in the solver's error in Q (the objective error is
    # second order), so an interior-point solution certifies itself only to ~1e-4.
    assert 0 <= cert["fw_gap"] < 1e-3
    # any feasible precoder pair is bounded by the certified upper bound
    H1, H2 = torch.from_numpy(H1n), torch.from_numpy(H2n)
    f = lambda ps: model.weighted_sum_rate(ps, H1, H2, S2, *w)  # noqa: E731
    F0 = [torch.from_numpy(cplx(rng, 4, 4)), torch.from_numpy(cplx(rng, 4, 4))]
    res = pga_backtracking(f, F0, model.make_projector(P), max_iters=3000, eta0=0.01)
    assert res.objective[-1] <= cert["upper_bound"] + 1e-9
    # the same certificate applied to the PGA point Q_k = F_k F_k^H
    F1n, F2n = (p.numpy() for p in res.params)
    c2 = benchmark.certificate(F1n @ F1n.conj().T, F2n @ F2n.conj().T, H1n, H2n, S2, P, *w)
    assert abs(c2["value"] - res.objective[-1]) < 1e-10
    assert c2["fw_gap"] >= -1e-10
    assert c2["upper_bound"] >= cert["value"] - 1e-9     # both bounds are consistent


def test_benchmark_value_matches_precoder_evaluation():
    """U(Q) from NumPy equals U(F) from cmi-dag when F F^H = Q."""
    rng = np.random.default_rng(4)
    H1n, H2n = cplx(rng, 4, 4), cplx(rng, 4, 4)
    F1n, F2n = cplx(rng, 4, 4), cplx(rng, 4, 4)
    i_np = benchmark.rates(F1n @ F1n.conj().T, F2n @ F2n.conj().T, H1n, H2n, S2)
    i_t = model.pentagon(*[torch.from_numpy(a) for a in (F1n, F2n, H1n, H2n)], S2)
    for a, b in zip(i_np, i_t):
        assert abs(a - float(b)) < 1e-12
