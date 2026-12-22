"""WALE subgrid model (les-wale): registration, shear/near-wall properties and config."""

import numpy as np
import pytest
import jax.numpy as jnp

from openjaxTur import main, runtime_config, turbulentModel as tm


def test_wale_registration_and_config(tmp_path):
    assert tm.MODEL_TABLE["les-wale"] == (5, "les")
    assert tm.n_vars("les-wale") == 5
    assert tm.transport_names("les-wale") == ()
    assert "les-wale" in tm.LES_MODELS
    assert "les-wale" in runtime_config.TURBULENCE_MODELS
    ns = main.build_parser().parse_args(["--dt", "1e-4", "--turbulence", "les-wale"])
    assert ns.turbulence == "les-wale"
    mesh = tmp_path / "mesh.cgns"
    mesh.write_bytes(b"")
    cfg = runtime_config.config_from_dict({
        "case": {"name": "external_flow"},
        "mesh": {"format": "cgns", "file": str(mesh)},
        "boundary": {"wall_temperature": 1.0},
        "physics": {"turbulence": "les-wale"},
        "numerics": {"viscous": True},
    })
    assert cfg.values["turbulence"] == "les-wale"


def test_wale_vanishes_in_pure_shear_and_zero_gradient():
    shape = (1, 1, 1)
    z = jnp.zeros(shape, jnp.float32)
    one = jnp.ones(shape, jnp.float32)
    # 纯剪切 u_y = 1：g^2 = 0，S^d = 0，WALE 应为 0
    shear = (z, one, z, z, z, z, z, z, z)
    mu = np.asarray(tm.wale_mu_t(one, z, shear, one))
    np.testing.assert_array_equal(mu, np.zeros(shape, np.float32))
    zero = (z, z, z, z, z, z, z, z, z)
    np.testing.assert_array_equal(np.asarray(tm.wale_mu_t(one, z, zero, one)),
                                  np.zeros(shape, np.float32))


def test_wale_near_wall_cubic_scaling():
    # 近壁：u_y=1、w_y=1、v_y=2y（v~y^2），WALE 应给出 mu_t ~ y^3
    y = np.array([1e-4, 2e-4, 4e-4], np.float32).reshape(1, 1, 3)
    z = jnp.zeros_like(y)
    one = jnp.ones_like(y)
    derivs = (z, one, z, z, 2.0 * y, z, z, one, z)
    mu = np.asarray(tm.wale_mu_t(one, z, derivs, one))
    assert np.isfinite(mu).all() and mu.min() >= 0.0
    assert mu[0, 0, 1] / mu[0, 0, 0] == pytest.approx(8.0, rel=1e-4)
    assert mu[0, 0, 2] / mu[0, 0, 1] == pytest.approx(8.0, rel=1e-4)


def test_wale_callback_is_finite_and_follows_cw():
    shape = (3, 4, 5)
    z = np.zeros(shape, np.float32)
    one = np.ones(shape, np.float32)
    y = np.linspace(1e-4, 1e-3, shape[1], dtype=np.float32)[None, :, None] * one
    derivs = tuple(jnp.asarray(v) for v in (
        z, one, 0.2 * z, z, 2.0 * y, z, 0.1 * z, one, z))
    cb = tm._les_wale_callback((0.1, 0.1, 0.1), shape, cw=tm.WALE_CW)
    args = (jnp.asarray(one), jnp.asarray(one), jnp.asarray(z), jnp.asarray(z),
            jnp.asarray(z), derivs, None)
    mu = np.asarray(cb(*args))
    assert mu.shape == shape and np.isfinite(mu).all() and mu.max() > 0.0
    cb2 = tm._les_wale_callback((0.1, 0.1, 0.1), shape, cw=2.0 * tm.WALE_CW)
    mu2 = np.asarray(cb2(*args))
    np.testing.assert_allclose(mu2, 4.0 * mu, rtol=1e-6, atol=1e-12)
