"""Defaults that protect GPU memory, and FP32-safe scheme entry points."""

import os

import jax.numpy as jnp
import numpy as np


def test_memory_env_defaults_are_set():
    # Importing the package sets both XLA variables when the caller left them unset
    # (they must be set before the first device is created; see openjaxTur/__init__.py).
    import openjaxTur  # noqa: F401
    assert os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE")
    assert (os.environ.get("XLA_CLIENT_MEM_FRACTION")
            or os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"))
    # never both: jaxlib rejects the two memory-fraction names together
    assert not (os.environ.get("XLA_CLIENT_MEM_FRACTION")
                and os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"))


def test_muscl3_accepts_fp32_stable_kwarg():
    # The solver passes stable=True on the FP32 flux chain; MUSCL3 has no epsilon
    # and must swallow the keyword instead of raising TypeError.
    from openjaxTur import schemes
    g = jnp.linspace(0.0, 1.0, 4 * 8 * 12, dtype=jnp.float32).reshape(4, 8, 12)
    du = schemes.SOLVE_SCHEMES["MUSCL3"](g, g, 1.0, stable=True)
    assert du.dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(du)))


def test_cd6_derivative_matches_analytic_on_linear_field():
    from openjaxTur import viscous
    n = 16
    h = 0.5
    x = jnp.arange(n, dtype=jnp.float32) * h
    g = jnp.broadcast_to(x[None, None, :], (4, 5, n))
    d = viscous.cd_along_axis(g, 2, h, 6)
    assert d.dtype == jnp.float32
    inner = np.asarray(d[:, :, 3:-3])
    assert np.allclose(inner, 1.0, atol=1e-6)


def test_sa_and_dsm_guards_stay_finite_at_zero_mu_in_float32():
    # 1e-300 floors underflow to 0 in the FP32 chain and turn zero-mu ghost points into 0/0.
    from openjaxTur import turbulentModel as tm
    zeros = jnp.zeros((4, 6, 8), dtype=jnp.float32)
    mu = zeros
    rho = jnp.ones_like(zeros)
    mu_t = tm.sa_mu_t(rho, zeros, mu)
    assert mu_t.dtype == jnp.float32 and np.all(np.isfinite(np.asarray(mu_t)))
    # dsm_cs2 with zero strain (MM=0, LM=0) must return cs_min rather than NaN
    cs2 = tm.dsm_cs2(zeros, zeros, zeros, (zeros,) * 9, 0.01, (1.0, 1.0, 1.0))
    assert cs2.dtype == jnp.float32 and np.all(np.isfinite(np.asarray(cs2)))
