"""Checks for the wiretap experiment. Run from the repository root:

    uv run pytest experiments/wiretap-secrecy -q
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
from common.pga import pga_backtracking  # noqa: E402

S2, P = 0.7, 5.0


def cplx(rng, *shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def test_cmi_dag_matches_explicit_logdet():
    rng = np.random.default_rng(0)
    HY, HZ, F = cplx(rng, 3, 4), cplx(rng, 5, 4), cplx(rng, 4, 4)
    got = model.rates(*[torch.from_numpy(a) for a in (F, HY, HZ)], S2)
    ref = model.rates_explicit(F, HY, HZ, S2)
    assert all(abs(float(g) - r) < 1e-12 for g, r in zip(got, ref))


def test_autograd_gradient_matches_finite_difference():
    rng = np.random.default_rng(1)
    HY, HZ, F = (torch.from_numpy(cplx(rng, 4, 4)) for _ in range(3))
    f = lambda ps: model.objective(ps, HY, HZ, S2, 1.3)  # noqa: E731
    leaf = F.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(f([leaf]), [leaf])
    eps = 1e-6
    for _ in range(5):
        D = torch.from_numpy(cplx(rng, 4, 4))
        fd = (float(f([F + eps * D])) - float(f([F - eps * D]))) / (2 * eps)
        ad = float(torch.real(torch.sum(g.conj() * D)))
        assert abs(fd - ad) < 1e-7 * max(1.0, abs(fd))


def test_lam0_reaches_waterfilling_capacity():
    rng = np.random.default_rng(2)
    HYn, HZn = cplx(rng, 4, 4), cplx(rng, 4, 4)
    HY, HZ = torch.from_numpy(HYn), torch.from_numpy(HZn)
    res = pga_backtracking(lambda ps: model.objective(ps, HY, HZ, S2, 0.0),
                           [torch.from_numpy(cplx(rng, 4, 4))], model.make_projector(P),
                           max_iters=5000, eta0=0.01)
    assert abs(res.objective[-1] - model.waterfilling_capacity(HYn, S2, P)) < 1e-8


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_misome_closed_form_is_an_upper_bound_and_is_reached(seed):
    rng = np.random.default_rng(seed)
    hn, HEn = cplx(rng, 1, 4), cplx(rng, 3, 4)
    cap = model.misome_secrecy_capacity(hn, HEn, S2, P)
    h, HE = torch.from_numpy(hn), torch.from_numpy(HEn)
    best = -np.inf
    for k in range(5):
        res = pga_backtracking(lambda ps: model.objective(ps, h, HE, S2, 1.0),
                               [torch.from_numpy(cplx(rng, 4, 4))], model.make_projector(P),
                               max_iters=5000, eta0=0.01)
        assert res.objective[-1] <= cap + 1e-9          # never above the secrecy capacity
        best = max(best, res.objective[-1])
    assert abs(best - cap) < 1e-6


def test_misome_closed_form_matches_beamforming_evaluation():
    """The closed form equals the secrecy rate of the generalized-eigenvector beamformer."""
    import scipy.linalg
    rng = np.random.default_rng(6)
    hn, HEn = cplx(rng, 1, 4), cplx(rng, 3, 4)
    A = np.eye(4) + P * hn.conj().T @ hn / S2
    B = np.eye(4) + P * HEn.conj().T @ HEn / S2
    _, V = scipy.linalg.eigh(A, B)
    psi = V[:, -1] / np.linalg.norm(V[:, -1])
    F = np.zeros((4, 4), dtype=complex)
    F[:, 0] = np.sqrt(P) * psi                          # rank-one covariance P psi psi^H
    iy, iz = model.rates_explicit(F, hn, HEn, S2)
    assert abs((iy - iz) - model.misome_secrecy_capacity(hn, HEn, S2, P)) < 1e-10
