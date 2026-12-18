"""Hybrid-scheme sensor with turbulence transport rows (SA nvars=6, SST nvars=7).

The pressure sensor only reads the five Euler rows, so a state carrying extra
transport rows must give the same theta as the five-row state.
"""

import numpy as np

from openjaxTur import solver


def _state(nvars, nk=8, nj=8, ni=8, seed=0):
    rng = np.random.default_rng(seed)
    shape = (nvars, nk + 8, nj + 8, ni + 8)
    q = rng.uniform(0.5, 1.5, size=shape).astype(np.float32)
    q[0] += 1.0                                   # rho > 0
    if nvars >= 5:
        q[4] += 5.0                               # E large enough for p > 0
    return q


def test_hybrid_theta_inner_accepts_extra_transport_rows():
    five = _state(5)
    want = np.asarray(solver.hybrid_theta_inner(five, 1.4))
    for nvars in (6, 7):
        extra = np.concatenate(
            [five, _state(nvars - 5, seed=nvars)], axis=0)
        got = np.asarray(solver.hybrid_theta_inner(extra, 1.4))
        assert got.shape == want.shape
        np.testing.assert_array_equal(got, want)


def test_hybrid_theta_inner_five_rows_unchanged():
    five = _state(5)
    theta = np.asarray(solver.hybrid_theta_inner(five, 1.4))
    assert theta.shape == (8, 8, 8)
    assert np.isfinite(theta).all()
