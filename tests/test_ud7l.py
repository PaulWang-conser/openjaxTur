"""UD7L low-dissipation upwind scheme: coefficients, order, boundary and config."""

import numpy as np
import pytest
import jax.numpy as jnp

from openjaxTur import boundary, main, runtime_config, schemes, solver
from openjaxTur.fields import Grid

LAP = schemes.LAP


def _periodic(func, n):
    x = np.arange(n) / n
    g = func(x)
    return x, np.concatenate([g[-LAP:], g, g[:LAP]])


def test_ud7l_coefficients_and_up7_limit():
    cp, cm = schemes.ud7l_coefficients(1.0)
    assert cp == tuple((2.0 * np.array(schemes._UD7L_UD7_COEFFS)).tolist())
    assert cm == cp[::-1]
    rng = np.random.default_rng(1)
    n = 24
    fp = jnp.asarray(rng.normal(size=n + 2 * LAP))
    fm = jnp.asarray(rng.normal(size=n + 2 * LAP))
    for bound in (None, (True, True)):
        got = schemes.ud7l_rhs_along_last_axis(
            fp, fm, 0.1, diss=1.0, bound=bound, band_eps=1e-6, stable=True)
        ref = schemes.up7_rhs_along_last_axis(
            fp, fm, 0.1, bound=bound, band_eps=1e-6, stable=True)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


def test_ud7l_reconstruction_order():
    for diss, order_min in ((0.0, 7.5), (0.5, 6.7), (1.0, 6.7)):
        errs = []
        for n in (16, 32, 64):
            x, gp = _periodic(lambda t: np.sin(2.0 * np.pi * t), n)
            fp = jnp.asarray(gp)
            fm = jnp.zeros_like(fp)
            got = np.asarray(schemes.ud7l_rhs_along_last_axis(fp, fm, 1.0 / n, diss=diss))
            exact = -2.0 * np.pi * np.cos(2.0 * np.pi * x)
            errs.append(float(np.sqrt(np.mean((got - exact) ** 2))))
        assert all(np.isfinite(errs))
        order = np.log(errs[1] / errs[2]) / np.log(2.0)
        assert order > order_min, (diss, errs, order)


def test_ud7l_rejects_out_of_range_dissipation():
    with pytest.raises(ValueError):
        schemes.ud7l_coefficients(-0.1)
    with pytest.raises(ValueError):
        schemes.ud7l_coefficients(1.1)


def test_ud7l_inviscid_rhs_dispatch_and_up7_limit(tmp_path):
    ni = nj = nk = 8
    grid = Grid(ni, nj, nk, nvars=5, turbulence=None)
    state = jnp.array([1.0, 0.1, 0.0, 0.0, 1.0 / 1.4 / 0.4 + 0.005])
    cons = jnp.broadcast_to(state[:, None, None, None],
                            (5, nk + 8, nj + 8, ni + 8))
    bcs = (boundary.PERIODIC,) * 3
    kwargs = dict(gamma=1.4, bcs=bcs, axes=(0, 1, 2), dx=(0.1, 0.1, 0.1),
                  scheme="UD7L", flux_scale=1.0)
    ud7 = np.asarray(solver.inviscid_rhs(cons, grid, ud7l_diss=1.0, **kwargs))
    up7_kwargs = dict(kwargs, scheme="UP7")
    up7 = np.asarray(solver.inviscid_rhs(cons, grid, **up7_kwargs))
    np.testing.assert_array_equal(ud7, up7)
    ud_half = np.asarray(solver.inviscid_rhs(cons, grid, ud7l_diss=0.5, **kwargs))
    assert np.isfinite(ud_half).all()
    # A non-uniform periodic state exercises the UD7L coefficient blend.
    x = np.arange(ni) / ni
    rho = 1.0 + 0.05 * np.sin(2.0 * np.pi * x)
    wave = np.zeros((5, nk + 8, nj + 8, ni + 8))
    rho_b = np.broadcast_to(rho[None, None, :], (nk, nj, ni))
    wave[0, 4:-4, 4:-4, 4:-4] = rho_b
    wave[1, 4:-4, 4:-4, 4:-4] = rho_b * 0.1
    wave[4, 4:-4, 4:-4, 4:-4] = rho_b * (1.0 / 1.4 / 0.4 + 0.5 * 0.01)
    du = np.asarray(solver.inviscid_rhs(jnp.asarray(wave), grid, ud7l_diss=0.5, **kwargs))
    inner = (slice(None), slice(4, 4 + nk), slice(4, 4 + nj), slice(4, 4 + ni))
    assert np.isfinite(du[inner]).all() and np.any(du[inner] != 0.0)


def test_ud7l_config_and_cli(tmp_path):
    mesh = tmp_path / "mesh.cgns"
    mesh.write_bytes(b"")
    base = {
        "case": {"name": "external_flow"},
        "mesh": {"format": "cgns", "file": str(mesh)},
        "boundary": {"wall_temperature": 1.0},
        "numerics": {"scheme": "UD7L", "ud7l_diss": 0.3},
    }
    cfg = runtime_config.config_from_dict(base)
    assert cfg.values["scheme"] == "UD7L" and cfg.values["ud7l_diss"] == pytest.approx(0.3)
    ns = main.build_parser().parse_args(["--dt", "1e-4", "--scheme", "UD7L"])
    assert ns.scheme == "UD7L" and ns.ud7l_diss == pytest.approx(schemes.UD7L_DISS)
    for bad in (-0.01, 1.01):
        raw = dict(base, numerics={"scheme": "UD7L", "ud7l_diss": bad})
        with pytest.raises(runtime_config.ConfigError, match="ud7l_diss"):
            runtime_config.config_from_dict(raw)
