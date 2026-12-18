"""two-float fallback path tests (no jax.lax.fma required)."""

import numpy as np

from openjaxTur import twofloat


def _f32(values):
    return np.asarray(values, dtype=np.float32)


def test_two_prod_is_exact_without_fma(monkeypatch):
    monkeypatch.setattr(twofloat, "_LAX_FMA", None)
    rng = np.random.default_rng(0)
    a = _f32(rng.uniform(-2.0, 2.0, 256))
    b = _f32(rng.uniform(-2.0, 2.0, 256))
    p, e = twofloat.two_prod(a, b)
    approx = np.asarray(p, dtype=np.float64) + np.asarray(e, dtype=np.float64)
    exact = a.astype(np.float64) * b.astype(np.float64)
    np.testing.assert_array_equal(approx, exact)


def test_pair_mul_coeff_accuracy_without_fma(monkeypatch):
    monkeypatch.setattr(twofloat, "_LAX_FMA", None)
    rng = np.random.default_rng(1)
    ch, cl = twofloat.COEFFS["one_third"]
    ch64, cl64 = float(ch), float(cl)
    vh = _f32(rng.uniform(-2.0, 2.0, 256))
    vl = _f32(rng.uniform(-1e-6, 1e-6, 256))
    hi, lo = twofloat.pair_mul_coeff((ch, cl), (vh, vl))
    got = np.asarray(hi, dtype=np.float64) + np.asarray(lo, dtype=np.float64)
    want = (ch64 * vh.astype(np.float64) + ch64 * vl.astype(np.float64)
            + cl64 * vh.astype(np.float64))
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)


def test_pair_mul_scalar_accuracy_without_fma(monkeypatch):
    monkeypatch.setattr(twofloat, "_LAX_FMA", None)
    rng = np.random.default_rng(2)
    scalar = np.float32(0.1)
    vh = _f32(rng.uniform(-2.0, 2.0, 256))
    vl = _f32(rng.uniform(-1e-6, 1e-6, 256))
    hi, lo = twofloat.pair_mul_scalar(scalar, (vh, vl))
    got = np.asarray(hi, dtype=np.float64) + np.asarray(lo, dtype=np.float64)
    want = float(scalar) * (vh.astype(np.float64) + vl.astype(np.float64))
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)
