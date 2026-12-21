"""DPLUR / DP2M implicit time integration: math kernels, assembly and restart.

The tests cover the analytic flux Jacobian-vector product, the diagonal
preconditioner and spectral radii, the residual formulas, the one-ghost delta
padding, single-block whole-step jit versus the host multi-block path, a viscous
wall case, two-block interface exchange, configuration validation, checkpoint
history IO and an end-to-end CGNS run with restart.
"""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import h5py
import numpy as np
import pytest

import jax
import jax.numpy as jnp

from openjaxTur import (boundary, cases, config, io, main, multiblock,
                        runner, runtime_config, solver, turbulentModel, viscous)
from openjaxTur.fields import Grid
from openjaxTur.mesh import METRIC_KEYS, face_boundary

LAP = boundary.LAP
GAMMA = 1.4
PARAMS = viscous.PhysParams(gamma=GAMMA, Ama=0.1, Re=1000.0, Ref_T=288.15, Pr=0.7)


@pytest.fixture(autouse=True)
def _restore_precision():
    mode, geo = config.mode(), config.geometry_fp64()
    yield
    config.set_mode(mode)
    config.set_geometry_fp64(geo)


# ---------------------------------------------------------------- helpers

def _metrics(ni, nj, nk, scale=(1.0, 1.0, 1.0)):
    """Uniform Cartesian metric fields with cofactor magnitudes scale."""
    full = (nk + 2 * LAP, nj + 2 * LAP, ni + 2 * LAP)
    host = {key: np.zeros(full, dtype=np.float32) for key in METRIC_KEYS}
    host["Ajac"][:] = 1.0
    host["Akx"][:] = scale[0]
    host["Aiy"][:] = scale[1]
    host["Asz"][:] = scale[2]
    return host


def _periodic_faces(sides=("i-", "i+", "j-", "j+", "k-", "k+"), node_periodic=False):
    order = ("i-", "i+", "j-", "j+", "k-", "k+")
    faces = []
    for side in order:
        if side in sides:
            face = face_boundary(side, boundary.PERIODIC, "test")
            faces.append(replace(face, node_periodic=node_periodic))
    return tuple(faces)


def _make_block(name, ni, nj, nk, cons0, faces, metrics_host, params=PARAMS,
                prepare=True):
    grid = Grid(ni, nj, nk, nvars=5, turbulence=None)
    execution = boundary.build_block_execution(
        grid, faces, inflow=None, farfield=None, phys=params)
    return multiblock.Block(
        name=name, grid=grid, dxs=(1.0, 1.0, 1.0), axes=(0, 1, 2),
        coords=MappingProxyType({}), metrics=MappingProxyType(metrics_host),
        faces=faces, execution=execution, cons0=cons0, window=None,
        prepare=prepare, viscous_dtype=jnp.float32, device=None)


def _wave_state(ni, nj, nk, x0=0, length=12.0, amplitude=0.05, u=1.0, T=1.0):
    """Periodic density wave on uniform flow (conservative, ghosts zero)."""
    full = (nk + 2 * LAP, nj + 2 * LAP, ni + 2 * LAP)
    x = np.arange(x0, x0 + ni)
    rho = 1.0 + amplitude * np.sin(2.0 * np.pi * x / length)
    rho_b = np.broadcast_to(rho[None, None, :], (nk, nj, ni))
    state = np.zeros((5,) + full, dtype=np.float32)
    inner = (slice(LAP, LAP + nk), slice(LAP, LAP + nj), slice(LAP, LAP + ni))
    state[0][inner] = rho_b
    state[1][inner] = rho_b * u
    state[4][inner] = rho_b * (PARAMS.Cv * T + 0.5 * u * u)
    return state


def _inner(block):
    return (slice(LAP, LAP + block.grid.nk),
            slice(LAP, LAP + block.grid.nj),
            slice(LAP, LAP + block.grid.ni))


def _single_periodic_built(ni=12, nj=4, nk=4, scale=(1.0, 1.0, 1.0)):
    metrics = _metrics(ni, nj, nk, scale)
    faces = _periodic_faces()
    cons0 = _wave_state(ni, nj, nk)
    block = _make_block("Zone1", ni, nj, nk, cons0, faces, metrics)
    return multiblock.BlockSet(blocks=(block,), tables=(), gamma=GAMMA)


# ---------------------------------------------------------------- math kernels

def test_flux_jacobian_vec_matches_finite_difference():
    rng = np.random.default_rng(1)
    cons = np.array([1.2, 0.3, -0.2, 0.1, 3.0])
    delta = rng.normal(size=5)
    normal = np.array([0.7, -0.4, 0.3]) * 2.5

    def flux(u):
        d, mx, my, mz, E = u
        uu, vv, ww = mx / d, my / d, mz / d
        p = (GAMMA - 1.0) * (E - 0.5 * d * (uu * uu + vv * vv + ww * ww))
        un = uu * normal[0] + vv * normal[1] + ww * normal[2]
        return np.array([d * un, mx * un + p * normal[0], my * un + p * normal[1],
                         mz * un + p * normal[2], (E + p) * un])

    eps = 1e-7
    fd = (flux(cons + eps * delta) - flux(cons - eps * delta)) / (2.0 * eps)
    got = np.asarray(solver.flux_jacobian_vec(
        jnp.asarray(cons, jnp.float32), jnp.asarray(delta, jnp.float32),
        tuple(jnp.float32(v) for v in normal), GAMMA))
    np.testing.assert_allclose(got, fd, rtol=2e-5, atol=2e-5)


def test_dplur_pack_diagonal_spectral_radius_and_viscous_term():
    ni, nj, nk = 6, 4, 3
    scale = (2.0, 1.5, 1.0)
    metrics = {k: jnp.asarray(v) for k, v in _metrics(ni, nj, nk, scale).items()}
    grid = Grid(ni, nj, nk, nvars=5, turbulence=None)
    state = jnp.asarray(_wave_state(ni, nj, nk), dtype=jnp.float32)
    dt = 0.02
    c0 = 1.5
    inner = (slice(LAP, LAP + nk), slice(LAP, LAP + nj), slice(LAP, LAP + ni))
    q = np.asarray(state[(slice(None),) + inner], dtype=np.float64)
    rho, mx, my, mz, rhoE = q
    u, v, w = mx / rho, my / rho, mz / rho
    p = (GAMMA - 1.0) * (rhoE - 0.5 * rho * (u * u + v * v + w * w))
    c = np.sqrt(GAMMA * p / rho)
    temp = (rhoE - 0.5 * rho * (u * u + v * v + w * w)) / (rho * PARAMS.Cv)
    mu = PARAMS.amu_C0 * temp ** 1.5 / (PARAMS.Tsb + temp)
    speeds = (u, v, w)
    for viscous_on in (False, True):
        inv_D, pack = solver.dplur_pack(
            state, grid, GAMMA, metrics, (1.0, 1.0, 1.0), (0, 1, 2), dt, c0,
            PARAMS, viscous=viscous_on)
        diag = np.full(rho.shape, c0)
        for axis in range(3):
            gamma_v = scale[axis] * (np.abs(speeds[axis]) + c)
            if viscous_on:
                gamma_v = gamma_v + (2.0 * GAMMA * mu / (PARAMS.Pr * rho)) * scale[axis] ** 2
            diag = diag + dt * gamma_v
            A1, A2, A3, half_wg, half_w = (np.asarray(a) for a in pack[axis])
            assert (A1, A2, A3)[axis].min() == pytest.approx(scale[axis])
            assert half_w.min() == pytest.approx(0.5 * dt)
            assert half_wg.min() == pytest.approx(0.5 * dt * gamma_v.min())
        np.testing.assert_allclose(np.asarray(inv_D), 1.0 / diag, rtol=2e-5)
        assert np.asarray(inv_D).shape == (nk, nj, ni)
        assert len(pack) == 3 and all(len(item) == 5 for item in pack)


def test_dplur_pack_includes_eddy_viscosity():
    ni, nj, nk = 6, 4, 3
    scale = (2.0, 1.5, 1.0)
    metrics = {k: jnp.asarray(v) for k, v in _metrics(ni, nj, nk, scale).items()}
    grid = Grid(ni, nj, nk, nvars=5, turbulence=None)
    state = jnp.asarray(_wave_state(ni, nj, nk), dtype=jnp.float32)
    dt, c0 = 0.02, 1.5
    inner = (slice(LAP, LAP + nk), slice(LAP, LAP + nj), slice(LAP, LAP + ni))
    q = np.asarray(state[(slice(None),) + inner], dtype=np.float64)
    rho, mx, my, mz, rhoE = q
    temp = (rhoE - 0.5 * (mx * mx + my * my + mz * mz) / rho) / (rho * PARAMS.Cv)
    mu = PARAMS.amu_C0 * temp ** 1.5 / (PARAMS.Tsb + temp)
    mu_t = 2.5 * mu
    inv0, _ = solver.dplur_pack(state, grid, GAMMA, metrics, (1.0, 1.0, 1.0),
                                (0, 1, 2), dt, c0, PARAMS, viscous=True, mu_t=None)
    inv1, _ = solver.dplur_pack(state, grid, GAMMA, metrics, (1.0, 1.0, 1.0),
                                (0, 1, 2), dt, c0, PARAMS, viscous=True,
                                mu_t=jnp.asarray(mu_t, jnp.float32))
    delta_D = dt * (2.0 * GAMMA / (PARAMS.Pr * rho)) * mu_t * sum(s * s for s in scale)
    got = 1.0 / np.asarray(inv1, dtype=np.float64) - 1.0 / np.asarray(inv0, dtype=np.float64)
    np.testing.assert_allclose(got, delta_D, rtol=5e-4, atol=1e-6)


def test_dplur_les_sm_eddy_viscosity_in_diagonal_and_matches_rk3():
    config.set_mode(config.MODE_EXACT_COEFF)
    ni, nj, nk = 12, 4, 4
    metrics = _metrics(ni, nj, nk)
    faces = _periodic_faces()
    grid = Grid(ni, nj, nk, nvars=5, turbulence=None)
    execution = boundary.build_block_execution(
        grid, faces, inflow=None, farfield=None, phys=PARAMS)
    x = np.arange(ni)
    rho = 1.0 + 0.05 * np.sin(2.0 * np.pi * x / ni)
    v = 0.2 * np.sin(2.0 * np.pi * x / ni)
    cons0 = np.zeros((5, nk + 2 * LAP, nj + 2 * LAP, ni + 2 * LAP), np.float32)
    inner = (slice(LAP, LAP + nk), slice(LAP, LAP + nj), slice(LAP, LAP + ni))
    rho_b = np.broadcast_to(rho[None, None, :], (nk, nj, ni))
    v_b = np.broadcast_to(v[None, None, :], (nk, nj, ni))
    cons0[0][inner] = rho_b
    cons0[1][inner] = rho_b
    cons0[2][inner] = rho_b * v_b
    cons0[4][inner] = rho_b * (PARAMS.Cv + 0.5 * (1.0 + v_b * v_b))
    block = _make_block("Zone1", ni, nj, nk, cons0, faces, metrics)
    built = multiblock.BlockSet(blocks=(block,), tables=(), gamma=GAMMA)
    mu_fn = turbulentModel.les_callback(
        (1.0, 1.0, 1.0), tuple(grid.shape[1:]), model="les-sm", grid=grid,
        params=PARAMS, faces=faces, metrics=metrics, dif_bound=execution.band,
        order=6, dif_axis_map=(0, 1, 2), coords=None)
    kernels = multiblock.compile_blocks(built, (1.0, 1.0, 1.0), 6, "WENO7",
                                        mu_t_fn=mu_fn, prt=0.9)
    dplur = multiblock.DplurKernels(built, kernels, variant="dp2m", residual="bdf2",
                                    m_max=4, p_max=20, eps=1e-7)
    assert dplur.flux_mu[0] is not None and dplur.mu_t_fns[0] is not None
    state0 = execution.prepare(jnp.asarray(cons0))
    ev_ref = np.asarray(kernels.flux[0](state0))
    ev_mu, mu_t = dplur.flux_mu[0](state0)
    np.testing.assert_array_equal(np.asarray(ev_mu), ev_ref)
    assert float(jnp.max(jnp.abs(mu_t))) > 0.0
    assert mu_t.shape == (nk, nj, ni)

    dt = 1e-4
    rk = multiblock.whole_step(kernels)
    ref = jnp.asarray(cons0)
    for _ in range(2):
        ref = rk(ref, dt)
    ref_i = np.asarray(ref)[:, inner[0], inner[1], inner[2]]
    step = multiblock.whole_step_dplur(dplur)
    q = jnp.asarray(cons0)
    hist = jnp.zeros((5, nk, nj, ni), jnp.float32)
    first = 1
    for _ in range(2):
        q, hist, converged, iters = step(q, hist, dt, first)
        first = 0
        assert bool(converged)
    got = np.asarray(q)[:, inner[0], inner[1], inner[2]]
    np.testing.assert_allclose(got, ref_i, rtol=1e-5, atol=1e-5)


def test_dplur_residual_formulas():
    shape = (5, 2, 2, 2)
    rng = np.random.default_rng(2)
    rhs = jnp.asarray(rng.normal(size=shape), jnp.float32)
    up = jnp.asarray(rng.normal(size=shape), jnp.float32)
    un = jnp.asarray(rng.normal(size=shape), jnp.float32)
    uprev = jnp.asarray(rng.normal(size=shape), jnp.float32)
    rhs_n = jnp.asarray(rng.normal(size=shape), jnp.float32)
    dt = 0.03
    bdf1 = solver.dplur_residual(rhs, up, un, uprev, dt, 1)
    bdf2 = solver.dplur_residual(rhs, up, un, uprev, dt, 0)
    cn = solver.dplur_residual(rhs, up, un, uprev, dt, 0, residual="cn", rhs_n=rhs_n)
    np.testing.assert_allclose(np.asarray(bdf1), np.asarray(dt * rhs - (up - un)), rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(bdf2), np.asarray(dt * rhs - (1.5 * up - 2.0 * un + 0.5 * uprev)),
        rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(cn), np.asarray(0.5 * dt * (rhs_n + rhs) - (1.5 * up - 2.0 * un + 0.5 * uprev)),
        rtol=1e-6)
    # first step is always BDF1, also in cn mode
    cn_first = solver.dplur_residual(rhs, up, un, uprev, dt, 1, residual="cn", rhs_n=rhs_n)
    np.testing.assert_allclose(np.asarray(cn_first), np.asarray(dt * rhs - (up - un)),
                               rtol=1e-6)


def test_dplur_pad_delta_one_ghost_layer_and_fixed_boundaries():
    ni, nj, nk = 5, 4, 3
    grid = Grid(ni, nj, nk, nvars=5, turbulence=None)
    faces = (
        replace(face_boundary("i-", boundary.PERIODIC, "t"), node_periodic=False),
        replace(face_boundary("i+", boundary.PERIODIC, "t"), node_periodic=False),
        face_boundary("j-", boundary.WALL, "t"),
        face_boundary("j+", boundary.FARFIELD, "t"),
        face_boundary("k-", boundary.PERIODIC, "t"),
        face_boundary("k+", boundary.PERIODIC, "t"),
    )
    delta = jnp.asarray(np.arange(5 * nk * nj * ni, dtype=np.float32).reshape(5, nk, nj, ni))
    full = np.asarray(solver.dplur_pad_delta(delta, faces, grid))
    assert full.shape == (5, nk + 2, nj + 2, ni + 2)
    inner = full[:, 1:-1, 1:-1, 1:-1]
    # fixed boundary interior points are zeroed (j- wall and j+ farfield)
    assert np.all(inner[:, :, 0, :] == 0.0)
    assert np.all(inner[:, :, -1, :] == 0.0)
    # wall/farfield ghosts are zero
    assert np.all(full[:, 1:-1, 0, 1:-1] == 0.0)
    assert np.all(full[:, 1:-1, -1, 1:-1] == 0.0)
    # cell-centred i periodicity: low ghost <- last interior, high ghost <- first interior
    np.testing.assert_array_equal(full[:, 1:-1, 1:-1, 0], inner[:, :, :, -1])
    np.testing.assert_array_equal(full[:, 1:-1, 1:-1, -1], inner[:, :, :, 0])
    # node-based k periodicity: skip the duplicated end point
    np.testing.assert_array_equal(full[:, 0, 1:-1, 1:-1], inner[:, -2, :, :])
    np.testing.assert_array_equal(full[:, -1, 1:-1, 1:-1], inner[:, 1, :, :])
    # interior untouched except fixed faces
    np.testing.assert_array_equal(inner[:, :, 1:-1, :], np.asarray(delta)[:, :, 1:-1, :])


def test_dplur_pad_delta_outflow_copies_boundary_point():
    ni, nj, nk = 5, 3, 3
    grid = Grid(ni, nj, nk, nvars=5, turbulence=None)
    faces = (
        face_boundary("i-", boundary.OUTFLOW, "t"),
        face_boundary("i+", boundary.OUTFLOW, "t"),
    )
    delta = jnp.asarray(np.arange(5 * nk * nj * ni, dtype=np.float32).reshape(5, nk, nj, ni))
    full = np.asarray(solver.dplur_pad_delta(delta, faces, grid))
    inner = full[:, 1:-1, 1:-1, 1:-1]
    np.testing.assert_array_equal(full[:, 1:-1, 1:-1, 0], inner[:, :, :, 0])
    np.testing.assert_array_equal(full[:, 1:-1, 1:-1, -1], inner[:, :, :, -1])


# ---------------------------------------------------------------- time stepping

def test_dplur_single_block_matches_rk3_and_host_path():
    config.set_mode(config.MODE_EXACT_COEFF)
    built = _single_periodic_built()
    kernels = multiblock.compile_blocks(built, (1.0, 1.0, 1.0), None, "WENO7")
    block = built.blocks[0]
    sl = _inner(block)
    dt = 1e-4
    cons0 = np.asarray(block.cons0)

    rk = multiblock.whole_step(kernels)
    ref = jnp.asarray(cons0)
    for _ in range(3):
        ref = rk(ref, dt)
    ref = np.asarray(ref)[:, sl[0], sl[1], sl[2]]

    dplur = multiblock.DplurKernels(built, kernels, variant="dp2m", residual="bdf2",
                                    m_max=4, p_max=20, eps=1e-6)
    step = multiblock.whole_step_dplur(dplur)
    cons = jnp.asarray(cons0)
    hist = jnp.zeros((5, block.grid.nk, block.grid.nj, block.grid.ni), jnp.float32)
    first = 1
    for _ in range(3):
        cons, hist, converged, iters = step(cons, hist, dt, first)
        first = 0
        assert bool(converged) and 1 <= int(iters) <= 20
    got = np.asarray(cons)[:, sl[0], sl[1], sl[2]]
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

    # host multi-block scheduler uses the same kernels: identical result
    names = ["Zone1"]
    hcons = {"Zone1": jnp.asarray(cons0)}
    hhist = {"Zone1": jnp.zeros_like(hist)}
    hfirst = 1
    for _ in range(3):
        hcons, hhist, converged, iters = multiblock.dplur_step(
            dplur, hcons, hhist, dt, hfirst)
        hfirst = 0
        assert converged
    diff = float(np.max(np.abs(np.asarray(hcons["Zone1"]) - np.asarray(cons))))
    assert diff < 1e-6

    # not converged within p_max returns converged=False and the iteration count
    strict = multiblock.DplurKernels(built, kernels, variant="dp2m", residual="bdf2",
                                     m_max=1, p_max=1, eps=1e-30)
    _, _, converged, iters = multiblock.dplur_step(
        strict, {"Zone1": jnp.asarray(cons0)}, {"Zone1": jnp.zeros_like(hist)}, dt, 1)
    assert converged is False and iters == 1


@pytest.mark.parametrize("variant,residual", [("dp2", "bdf2"), ("dp2m", "cn")])
def test_dplur_variants_and_cn_residual_match_rk3(variant, residual):
    config.set_mode(config.MODE_EXACT_COEFF)
    built = _single_periodic_built()
    kernels = multiblock.compile_blocks(built, (1.0, 1.0, 1.0), None, "WENO7")
    block = built.blocks[0]
    sl = _inner(block)
    dt = 1e-4
    cons0 = np.asarray(block.cons0)
    rk = multiblock.whole_step(kernels)
    ref = jnp.asarray(cons0)
    for _ in range(2):
        ref = rk(ref, dt)
    ref = np.asarray(ref)[:, sl[0], sl[1], sl[2]]
    dplur = multiblock.DplurKernels(built, kernels, variant=variant, residual=residual,
                                    m_max=4, p_max=20, eps=1e-7)
    cons = {"Zone1": jnp.asarray(cons0)}
    hist = {"Zone1": jnp.zeros((5, block.grid.nk, block.grid.nj, block.grid.ni), jnp.float32)}
    first = 1
    for _ in range(2):
        cons, hist, converged, iters = multiblock.dplur_step(dplur, cons, hist, dt, first)
        first = 0
        assert converged
    got = np.asarray(cons["Zone1"])[:, sl[0], sl[1], sl[2]]
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_dplur_viscous_wall_matches_rk3():
    config.set_mode(config.MODE_EXACT_COEFF)
    ni, nj, nk = 8, 8, 4
    metrics = _metrics(ni, nj, nk)
    faces = [replace(face_boundary(s, boundary.PERIODIC, "t"), node_periodic=False)
             for s in ("i-", "i+")]
    faces += [face_boundary("j-", boundary.WALL, "t"),
              face_boundary("j+", boundary.WALL, "t")]
    faces += [replace(face_boundary(s, boundary.PERIODIC, "t"), node_periodic=False)
              for s in ("k-", "k+")]
    faces = cases.external_flow_faces(tuple(faces), 1.0)
    full = (nk + 2 * LAP, nj + 2 * LAP, ni + 2 * LAP)
    y = np.arange(nj) / (nj - 1)
    u_prof = np.sin(np.pi * y)
    cons0 = np.zeros((5,) + full, dtype=np.float32)
    inner = (slice(LAP, LAP + nk), slice(LAP, LAP + nj), slice(LAP, LAP + ni))
    u_b = np.broadcast_to(u_prof[None, :, None], (nk, nj, ni))
    cons0[0][inner] = 1.0
    cons0[1][inner] = u_b
    cons0[4][inner] = PARAMS.Cv + 0.5 * u_b * u_b
    block = _make_block("Zone1", ni, nj, nk, cons0, faces, metrics)
    built = multiblock.BlockSet(blocks=(block,), tables=(), gamma=GAMMA)
    kernels = multiblock.compile_blocks(built, (1.0, 1.0, 1.0), 6, "WENO7")
    dt = 1e-4
    rk = multiblock.whole_step(kernels)
    ref = jnp.asarray(cons0)
    for _ in range(2):
        ref = rk(ref, dt)
    sl = _inner(block)
    ref = np.asarray(ref)[:, sl[0], sl[1], sl[2]]
    dplur = multiblock.DplurKernels(built, kernels, variant="dp2m", residual="bdf2",
                                    m_max=4, p_max=20, eps=1e-7)
    step = multiblock.whole_step_dplur(dplur)
    cons = jnp.asarray(cons0)
    hist = jnp.zeros((5, nk, nj, ni), jnp.float32)
    first = 1
    for _ in range(2):
        cons, hist, converged, iters = step(cons, hist, dt, first)
        first = 0
        assert bool(converged)
    got = np.asarray(cons)[:, sl[0], sl[1], sl[2]]
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
    assert np.allclose(got[1, :, 0, :], 0.0, atol=1e-6)  # wall no-slip


def test_dplur_two_block_interface_matches_rk3():
    config.set_mode(config.MODE_EXACT_COEFF)
    ni, nj, nk = 6, 4, 4
    full = (nk + 2 * LAP, nj + 2 * LAP, ni + 2 * LAP)

    def exchange(zone, side, donor_zone, donor_side, layers):
        layers = np.asarray(layers)
        if side == "i+":
            slot_i = LAP + ni - 1 + layers
            src_i = LAP + layers
        else:
            slot_i = LAP - layers
            src_i = LAP + ni - 1 - layers
        kk = np.arange(LAP, LAP + nk)
        jj = np.arange(LAP, LAP + nj)
        K, J, I = np.meshgrid(kk, jj, slot_i, indexing="ij")
        Ks, Js, Is = np.meshgrid(kk, jj, src_i, indexing="ij")
        it = multiblock.Interface(
            kind="cut", zone=zone, side=side, donor_zone=donor_zone, donor_side=donor_side,
            point_range=((0, 0, 0), (ni - 1, nj - 1, nk - 1)),
            point_range_donor=((0, 0, 0), (ni - 1, nj - 1, nk - 1)),
            names=("a", "b"), points=nj * nk, max_gap=0.0, tolerance=1e-12)
        empty = np.zeros((3, 0), dtype=np.int64)
        return multiblock.Exchange(
            interface=it,
            slots=np.stack([K.reshape(-1), J.reshape(-1), I.reshape(-1)]),
            sources=np.stack([Ks.reshape(-1), Js.reshape(-1), Is.reshape(-1)]),
            yielded_slots=empty, yielded_sources=empty)

    t1 = exchange("Zone1", "i+", "Zone2", "i-", np.arange(1, LAP + 1))
    t2 = exchange("Zone2", "i-", "Zone1", "i+", np.arange(1, LAP + 1))
    d1 = exchange("Zone1", "i+", "Zone2", "i-", [1])
    d2 = exchange("Zone2", "i-", "Zone1", "i+", [1])
    faces = _periodic_faces(("j-", "j+", "k-", "k+"))
    b1 = _make_block("Zone1", ni, nj, nk, _wave_state(ni, nj, nk, 0), faces, _metrics(ni, nj, nk))
    b2 = _make_block("Zone2", ni, nj, nk, _wave_state(ni, nj, nk, 6), faces, _metrics(ni, nj, nk))
    built = multiblock.BlockSet(blocks=(b1, b2), tables=(t1, t2), gamma=GAMMA,
                                theta_tables=(d1, d2))
    kernels = multiblock.compile_blocks(built, (1.0, 1.0, 1.0), None, "WENO7")
    names = ["Zone1", "Zone2"]
    dt = 1e-4
    cons = {n: jnp.asarray(b.cons0) for n, b in zip(names, built.blocks)}
    for _ in range(2):
        cons = multiblock.solve_step(kernels, cons, dt, lean=True).final
    ref = {n: np.asarray(cons[n]) for n in names}

    dplur = multiblock.DplurKernels(built, kernels, variant="dp2m", residual="bdf2",
                                    m_max=4, p_max=20, eps=1e-7)
    cons = {n: jnp.asarray(b.cons0) for n, b in zip(names, built.blocks)}
    hist = {n: jnp.zeros((5, nk, nj, ni), jnp.float32) for n in names}
    first = 1
    for _ in range(2):
        cons, hist, converged, iters = multiblock.dplur_step(dplur, cons, hist, dt, first)
        first = 0
        assert converged
    for name, block in zip(names, built.blocks):
        sl = _inner(block)
        a = ref[name][:, sl[0], sl[1], sl[2]]
        b = np.asarray(cons[name])[:, sl[0], sl[1], sl[2]]
        np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------- config / io

def _cfg(tmp_path, **extra):
    mesh = tmp_path / "mesh.cgns"
    mesh.write_bytes(b"")
    raw = {"case": {"name": "external_flow"},
           "mesh": {"format": "cgns", "file": str(mesh)},
           "boundary": {"wall_temperature": 1.0}}
    for section, fields in extra.items():
        raw[section] = fields
    return raw


def test_dplur_config_defaults_and_cli(tmp_path):
    ns = main.build_parser().parse_args(["--dt", "1e-4"])
    assert ns.time_scheme == "rk3" and ns.implicit_variant == "dp2"
    assert ns.implicit_residual == "bdf2" and ns.m_max == 4 and ns.p_max == 20
    assert ns.eps == pytest.approx(1e-5)
    ns = main.build_parser().parse_args(
        ["--dt", "1e-4", "--time-scheme", "dplur", "--implicit-variant", "dp2",
         "--implicit-residual", "cn", "--m-max", "3", "--p-max", "10", "--eps", "1e-6"])
    assert (ns.time_scheme, ns.implicit_variant, ns.implicit_residual,
            ns.m_max, ns.p_max, ns.eps) == ("dplur", "dp2", "cn", 3, 10, 1e-6)
    cfg = runtime_config.config_from_dict(_cfg(
        tmp_path, time={"scheme": "dplur", "implicit_variant": "dp2",
                        "implicit_residual": "cn", "m_max": 2, "p_max": 8, "eps": 1e-6}))
    assert cfg.values["time_scheme"] == "dplur"
    assert cfg.values["implicit_variant"] == "dp2"
    assert cfg.values["implicit_residual"] == "cn"
    assert (cfg.values["m_max"], cfg.values["p_max"], cfg.values["eps"]) == (2, 8, 1e-6)


@pytest.mark.parametrize("extra", [
    {"time": {"scheme": "bdf"}},
    {"time": {"scheme": "dplur", "implicit_variant": "x"}},
    {"time": {"scheme": "dplur", "implicit_residual": "x"}},
    {"time": {"scheme": "dplur", "eps": 0.0}},
    {"time": {"scheme": "dplur", "eps": -1.0}},
    {"time": {"scheme": "dplur", "m_max": 0}},
    {"time": {"scheme": "dplur", "p_max": 0}},
    {"time": {"scheme": "dplur"}, "numerics": {"precision_plan": "two-float"}},
])
def test_dplur_config_rejections(tmp_path, extra):
    raw = _cfg(tmp_path, **extra)
    with pytest.raises(runtime_config.ConfigError):
        runtime_config.config_from_dict(raw)


def test_dplur_config_accepts_specific_boundary(tmp_path):
    raw = _cfg(tmp_path, time={"scheme": "dplur"})
    raw["specificboundary"] = "blow_suction_wall.py"
    cfg = runtime_config.config_from_dict(raw)
    assert cfg.values["specificboundary"] == "blow_suction_wall.py"


def test_load_hist_roundtrip_and_errors(tmp_path):
    path = tmp_path / "c.npz"
    field = np.zeros((5, 4, 3, 2), dtype=np.float32)
    hist = np.arange(5 * 3 * 4 * 2, dtype=np.float32).reshape(5, 3, 4, 2)
    io.save_checkpoint(path, {"b0": field}, meta={}, extra={"_hist0": hist})
    meta, blocks, fields = io.load_checkpoint(path)
    assert len(fields) == 1 and fields[0].shape == field.shape
    got = io.load_hist(path)
    assert got is not None and len(got) == 1
    np.testing.assert_array_equal(got[0], hist)
    with pytest.raises(io.CheckpointError):
        io.load_hist(tmp_path / "missing.npz")
    plain = tmp_path / "plain.npz"
    io.save_checkpoint(plain, {"b0": field}, meta={})
    assert io.load_hist(plain) is None
    bad = tmp_path / "bad.npz"
    io.save_checkpoint(bad, {"b0": field}, meta={}, extra={"_histX": hist})
    with pytest.raises(io.CheckpointError):
        io.load_hist(bad)
    nan = hist.copy()
    nan[0, 0, 0, 0] = np.nan
    bad2 = tmp_path / "bad2.npz"
    io.save_checkpoint(bad2, {"b0": field}, meta={}, extra={"_hist0": nan})
    with pytest.raises(io.CheckpointError):
        io.load_hist(bad2)


# ---------------------------------------------------------------- end to end

def _write_small_cgns(path):
    ni = nj = nk = 9
    with h5py.File(path, "w") as f:
        base = f.create_group("Base")
        base.attrs["label"] = np.bytes_("CGNSBase_t")
        base.create_dataset(" data", data=np.array([3, 3], dtype=np.int32))
        zone = base.create_group("Zone")
        zone.attrs["label"] = np.bytes_("Zone_t")
        zone.create_dataset(" data", data=np.array(
            [[ni, nj, nk], [ni - 1, nj - 1, nk - 1], [0, 0, 0]], dtype=np.int32))
        zt = zone.create_group("ZoneType")
        zt.attrs["label"] = np.bytes_("ZoneType_t")
        zt.create_dataset(" data", data=np.bytes_(b"Structured"))
        gc = zone.create_group("GridCoordinates")
        gc.attrs["label"] = np.bytes_("GridCoordinates_t")
        X = np.broadcast_to(np.linspace(0, 1, ni)[None, None, :], (nk, nj, ni))
        Y = np.broadcast_to(np.linspace(0, 1, nj)[None, :, None], (nk, nj, ni))
        Z = np.broadcast_to(np.linspace(0, 1, nk)[:, None, None], (nk, nj, ni))
        for name, arr in (("CoordinateX", X), ("CoordinateY", Y), ("CoordinateZ", Z)):
            g = gc.create_group(name)
            g.attrs["label"] = np.bytes_("DataArray_t")
            g.create_dataset(" data", data=np.asarray(arr, dtype=np.float64))
        zbc = zone.create_group("ZoneBC")
        zbc.attrs["label"] = np.bytes_("ZoneBC_t")
        patches = [
            ("i-minus", "BCFarfield", [[1, 1, 1], [1, nj, nk]]),
            ("i-plus", "BCFarfield", [[ni, 1, 1], [ni, nj, nk]]),
            ("j-minus", "BCWall", [[1, 1, 1], [ni, 1, nk]]),
            ("j-plus", "BCFarfield", [[1, nj, 1], [ni, nj, nk]]),
            ("k-minus", "BCFarfield", [[1, 1, 1], [ni, nj, 1]]),
            ("k-plus", "BCFarfield", [[1, 1, nk], [ni, nj, nk]]),
        ]
        for name, bc, rng in patches:
            g = zbc.create_group(name)
            g.attrs["label"] = np.bytes_("BC_t")
            g.create_dataset(" data", data=np.bytes_(bc.encode()))
            pr = g.create_group("PointRange")
            pr.attrs["label"] = np.bytes_("IndexRange_t")
            pr.create_dataset(" data", data=np.array(rng, dtype=np.int32))


def _run_e2e(mesh, out_dir, end_time, restart=None, dt=1e-4, scheme="dplur",
             turbulence="laminar", eps=1e-6, kstep_save=1):
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = {
        "case": {"name": "external_flow"},
        "mesh": {"format": "cgns", "file": str(mesh)},
        "boundary": {"wall_temperature": 1.0},
        "physics": {"turbulence": turbulence},
        "numerics": {"scheme": "WENO7", "viscous": True, "vis_order": "CD6"},
        "time": {"dt": dt, "end_time": end_time, "scheme": scheme,
                 "m_max": 4, "p_max": 20, "eps": eps},
        "output": {"dir": str(out_dir), "kstep_show": 100, "kstep_save": kstep_save},
    }
    if restart is not None:
        raw["time"]["restart"] = str(restart)
    args = runtime_config.resolve_args(
        {}, runtime_config.config_from_dict(raw), main.build_parser().parse_args([]))
    started = runner.start(runner.prepare(args, runner.select_mesh(args)))
    last = None
    for step, t, cons in runner.advance(started):
        last = (step, t, {name: np.asarray(value) for name, value in cons.items()})
    return last


def test_dplur_end_to_end_cgns_checkpoint_and_restart(tmp_path):
    mesh = tmp_path / "small.cgns"
    _write_small_cgns(mesh)
    step, t, cons = _run_e2e(mesh, tmp_path / "run1", 2e-4)
    assert step == 2 and t == pytest.approx(2e-4)
    ckpts = sorted((tmp_path / "run1").glob("*-istep-*.npz"))
    assert [p.name for p in ckpts] == ["small-istep-00000001.npz",
                                       "small-istep-00000002.npz"]
    meta = io.load_meta(ckpts[-1])
    assert meta["time_scheme"] == "dplur"
    assert meta["precision_plan"] == "fp32-exact-coeff"
    hist = io.load_hist(ckpts[-1])
    assert hist is not None and len(hist) == 1 and hist[0].shape == (5, 9, 9, 9)
    assert hist[0].dtype == np.float32 and np.isfinite(hist[0]).all()

    step_r, t_r, cons_r = _run_e2e(mesh, tmp_path / "run2", 2e-4, restart=ckpts[0])
    assert step_r == 2 and t_r == pytest.approx(2e-4)
    np.testing.assert_allclose(cons_r["Zone"], cons["Zone"], rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("turbulence,nvars", [("sa", 6), ("sst", 7)])
def test_dplur_transport_models_end_to_end_match_rk3(tmp_path, turbulence, nvars):
    mesh = tmp_path / "small.cgns"
    _write_small_cgns(mesh)
    step_r, t_r, cons_r = _run_e2e(mesh, tmp_path / "rk3", 2e-4, scheme="rk3",
                                   turbulence=turbulence)
    step_d, t_d, cons_d = _run_e2e(mesh, tmp_path / "dplur", 2e-4, turbulence=turbulence)
    assert (step_r, step_d) == (2, 2)
    assert t_r == pytest.approx(2e-4) and t_d == pytest.approx(2e-4)
    a, b = cons_r["Zone"], cons_d["Zone"]
    assert b.shape[0] == nvars and np.isfinite(b).all()
    inner = (slice(None), slice(LAP, LAP + 9), slice(LAP, LAP + 9), slice(LAP, LAP + 9))
    np.testing.assert_allclose(b[inner][:5], a[inner][:5], rtol=2e-4, atol=2e-4)
    assert float(np.mean(np.abs(b[inner][5:]))) > 0.0
    ckpts = sorted((tmp_path / "dplur").glob("*-istep-*.npz"))
    hist = io.load_hist(ckpts[-1])
    assert hist is not None and hist[0].shape[0] == nvars


def test_dplur_transport_restart_matches_uninterrupted(tmp_path):
    mesh = tmp_path / "small.cgns"
    _write_small_cgns(mesh)
    step, t, cons = _run_e2e(mesh, tmp_path / "run1", 3e-4, turbulence="sst",
                             dt=1e-4, kstep_save=1)
    ckpts = sorted((tmp_path / "run1").glob("*-istep-*.npz"))
    assert len(ckpts) == 3
    hist = io.load_hist(ckpts[1])
    assert hist is not None and hist[0].shape[0] == 7
    step_r, t_r, cons_r = _run_e2e(mesh, tmp_path / "run2", 3e-4, turbulence="sst",
                                   dt=1e-4, kstep_save=1, restart=ckpts[1])
    assert step_r == 3
    inner = (slice(None), slice(LAP, LAP + 9), slice(LAP, LAP + 9), slice(LAP, LAP + 9))
    np.testing.assert_allclose(cons_r["Zone"][inner], cons["Zone"][inner],
                               rtol=1e-4, atol=1e-4)


def test_dplur_config_accepts_digital_filter(tmp_path):
    profile = tmp_path / "profile.dat"
    profile.write_text("y rho u v T\n0 1 1 0 1\n", encoding="utf-8")
    target = tmp_path / "target.dat"
    target.write_text(
        "y uu uv uw vv vw ww Lx Ly Lz\n0 1e-4 0 0 1e-4 0 1e-4 0.05 0.02 0.02\n",
        encoding="utf-8")
    cfg = runtime_config.config_from_dict(_cfg(
        tmp_path, time={"scheme": "dplur"},
        boundary={"wall_temperature": 1.0, "inflow": "digital_filter",
                  "inflow_profile": str(profile)},
        digitalfilter={"target": str(target), "seed": 42}))
    assert cfg.values["time_scheme"] == "dplur"
    assert cfg.values["boundary_inflow"] == "digital_filter"


def _write_digital_mesh(tmp_path, blocks):
    mesh = tmp_path / ("df_%d.cgns" % blocks)
    script = (Path(__file__).resolve().parents[1] / "case" / "les-dsm-df-hybrid"
              / "make_plate_df_cgns.py")
    subprocess.run(
        [sys.executable, str(script), "--ramp", "0.2", "--ramp-n", "8",
         "--study", "0.1", "--study-n", "6", "--buffer-n", "3",
         "--ny", "9", "--nz", "9", "--blocks", str(blocks), "--out", str(mesh)],
        check=True, capture_output=True, text=True)
    with h5py.File(mesh, "r") as f:
        y_arr = f["Base/Zone1/GridCoordinates/CoordinateY/ data"][:]
    y = np.asarray(y_arr[0, :, 0], dtype=np.float64)
    inlet = tmp_path / "df_inlet.dat"
    target = tmp_path / "df_target.dat"
    with open(inlet, "w", encoding="utf-8") as fh:
        fh.write("y rho u v T\n")
        for j, yv in enumerate(y):
            u = 0.0 if j == 0 else min(1.0, float(yv / y[-1]) ** 0.3)
            fh.write(f"{yv:.16e} 1.0 {u:.16e} 0.0 1.0\n")
    with open(target, "w", encoding="utf-8") as fh:
        fh.write("y uu uv uw vv vw ww Lx Ly Lz\n")
        for j, yv in enumerate(y):
            amp = 0.0 if j == 0 else 1e-4
            fh.write(f"{yv:.16e} {amp} 0.0 0.0 {amp} 0.0 {amp} 0.05 0.02 0.02\n")
    return mesh, inlet, target


def _run_digital(mesh, inlet, target, out_dir, end_time, *, scheme="dplur", dt=1e-5,
                 restart=None, residual="bdf2"):
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = {
        "case": {"name": "external_flow"},
        "mesh": {"format": "cgns", "file": str(mesh)},
        "boundary": {"wall_temperature": 1.0, "inflow": "digital_filter",
                     "inflow_profile": str(inlet)},
        "digitalfilter": {"target": str(target), "seed": 42, "temperature": 0.0, "u0": 1.0},
        "physics": {"turbulence": "laminar"},
        "numerics": {"scheme": "WENO7", "viscous": True, "vis_order": "CD6"},
        "time": {"dt": dt, "end_time": end_time, "scheme": scheme, "m_max": 4,
                 "p_max": 20, "eps": 1e-6, "implicit_residual": residual},
        "output": {"dir": str(out_dir), "kstep_show": 1000, "kstep_save": 1},
    }
    if restart is not None:
        raw["time"]["restart"] = str(restart)
    args = runtime_config.resolve_args(
        {}, runtime_config.config_from_dict(raw), main.build_parser().parse_args([]))
    started = runner.start(runner.prepare(args, runner.select_mesh(args)))
    last = None
    for step, t, cons in runner.advance(started):
        last = (step, t, {name: np.asarray(v) for name, v in cons.items()}, started)
    return last


@pytest.mark.parametrize("blocks", [1, 2])
def test_dplur_digital_filter_inflow_matches_rk3_and_restart(tmp_path, blocks):
    mesh, inlet, target = _write_digital_mesh(tmp_path, blocks)
    rk3 = _run_digital(mesh, inlet, target, tmp_path / "rk3", 2e-5, scheme="rk3")
    dplur = _run_digital(mesh, inlet, target, tmp_path / "dplur", 2e-5)
    assert rk3[0] == dplur[0] == 2
    for block in dplur[3].blocks:
        a = rk3[2][block.name][block.grid.inner()]
        b = dplur[2][block.name][block.grid.inner()]
        rel = np.max(np.abs(a - b)) / np.max(np.abs(a))
        assert rel < 2e-3
    ckpts = sorted((tmp_path / "dplur").glob("*-istep-*.npz"))
    keys = set(np.load(ckpts[-1]).files)
    assert {"_df_vf", "_df_history", "_df_key"} <= keys
    hist = io.load_hist(ckpts[-1])
    assert len(hist) == blocks and all(np.isfinite(h).all() for h in hist)
    restarted = _run_digital(mesh, inlet, target, tmp_path / "restart", 2e-5,
                             restart=ckpts[0])
    assert restarted[0] == 2
    for block in dplur[3].blocks:
        a = dplur[2][block.name][block.grid.inner()]
        b = restarted[2][block.name][block.grid.inner()]
        assert np.max(np.abs(a - b)) / np.max(np.abs(a)) < 1e-5



def _write_two_zone_cgns(path):
    ni = nj = nk = 9

    def add_zone(base, name, x0, x1, bcs, conns):
        zone = base.create_group(name)
        zone.attrs["label"] = np.bytes_("Zone_t")
        zone.create_dataset(" data", data=np.array(
            [[ni, nj, nk], [ni - 1, nj - 1, nk - 1], [0, 0, 0]], dtype=np.int32))
        zt = zone.create_group("ZoneType")
        zt.attrs["label"] = np.bytes_("ZoneType_t")
        zt.create_dataset(" data", data=np.bytes_(b"Structured"))
        gc = zone.create_group("GridCoordinates")
        gc.attrs["label"] = np.bytes_("GridCoordinates_t")
        x = np.linspace(x0, x1, ni)
        y = np.linspace(0.0, 1.0, nj)
        z = np.linspace(0.0, 1.0, nk)
        X = np.broadcast_to(x[None, None, :], (nk, nj, ni))
        Y = np.broadcast_to(y[None, :, None], (nk, nj, ni))
        Z = np.broadcast_to(z[:, None, None], (nk, nj, ni))
        for cname, arr in (("CoordinateX", X), ("CoordinateY", Y), ("CoordinateZ", Z)):
            g = gc.create_group(cname)
            g.attrs["label"] = np.bytes_("DataArray_t")
            g.create_dataset(" data", data=np.asarray(arr, dtype=np.float64))
        zbc = zone.create_group("ZoneBC")
        zbc.attrs["label"] = np.bytes_("ZoneBC_t")
        for bname, bc, rng in bcs:
            g = zbc.create_group(bname)
            g.attrs["label"] = np.bytes_("BC_t")
            g.create_dataset(" data", data=np.bytes_(bc.encode()))
            pr = g.create_group("PointRange")
            pr.attrs["label"] = np.bytes_("IndexRange_t")
            pr.create_dataset(" data", data=np.array(rng, dtype=np.int32))
        zgc = zone.create_group("ZoneGridConnectivity")
        zgc.attrs["label"] = np.bytes_("ZoneGridConnectivity_t")
        for cname, donor, rng, drng in conns:
            g = zgc.create_group(cname)
            g.attrs["label"] = np.bytes_("GridConnectivity1to1_t")
            g.create_dataset(" data", data=np.bytes_(donor.encode()))
            pr = g.create_group("PointRange")
            pr.attrs["label"] = np.bytes_("IndexRange_t")
            pr.create_dataset(" data", data=np.array(rng, dtype=np.int32))
            pd = g.create_group("PointRangeDonor")
            pd.attrs["label"] = np.bytes_("IndexRange_t")
            pd.create_dataset(" data", data=np.array(drng, dtype=np.int32))
            tr = g.create_group("Transform")
            tr.attrs["label"] = np.bytes_("int[3]")
            tr.create_dataset(" data", data=np.array([1, 2, 3], dtype=np.int32))

    with h5py.File(path, "w") as f:
        base = f.create_group("Base")
        base.attrs["label"] = np.bytes_("CGNSBase_t")
        base.create_dataset(" data", data=np.array([3, 3], dtype=np.int32))
        common = [
            ("j-minus", "BCWall", [[1, 1, 1], [ni, 1, nk]]),
            ("j-plus", "BCFarfield", [[1, nj, 1], [ni, nj, nk]]),
            ("k-minus", "BCFarfield", [[1, 1, 1], [ni, nj, 1]]),
            ("k-plus", "BCFarfield", [[1, 1, nk], [ni, nj, nk]]),
        ]
        add_zone(base, "Zone1", 0.0, 0.5,
                 [("i-minus", "BCFarfield", [[1, 1, 1], [1, nj, nk]])] + common,
                 [("i-plus-to-Zone2", "Zone2", [[ni, 1, 1], [ni, nj, nk]],
                   [[1, 1, 1], [1, nj, nk]])])
        add_zone(base, "Zone2", 0.5, 1.0,
                 [("i-plus", "BCFarfield", [[ni, 1, 1], [ni, nj, nk]])] + common,
                 [("i-minus-to-Zone1", "Zone1", [[1, 1, 1], [1, nj, nk]],
                   [[ni, 1, 1], [ni, nj, nk]])])
    path.with_suffix(".json").write_text(
        json.dumps({"global_vertices": [17, 9, 9]}), encoding="utf-8")


def _wall_scale_callback(q, info):
    if "j-" not in info.faces:
        return q
    kz, jy, ix = info.edge("j-")
    q = q.at[:, kz, jy, ix].set(q[:, kz, jy, ix] * 1.01)
    hz, hj, hi = info.ghosts("j-")
    q = q.at[:, hz, hj, hi].set(q[:, hz, hj, hi] * 0.99)
    return q


def _run_boundary(mesh, out_dir, end_time, *, scheme="dplur", dt=1e-4,
                  restart=None, boundary=None, specific=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = {
        "case": {"name": "external_flow"},
        "mesh": {"format": "cgns", "file": str(mesh)},
        "boundary": {"wall_temperature": 1.0},
        "physics": {"turbulence": "laminar"},
        "numerics": {"scheme": "WENO7", "viscous": True, "vis_order": "CD6"},
        "time": {"dt": dt, "end_time": end_time, "scheme": scheme, "m_max": 4,
                 "p_max": 20, "eps": 1e-6},
        "output": {"dir": str(out_dir), "kstep_show": 1000, "kstep_save": 1},
    }
    if restart is not None:
        raw["time"]["restart"] = str(restart)
    if specific is not None:
        raw["specificboundary"] = specific
    args = runtime_config.resolve_args(
        {}, runtime_config.config_from_dict(raw), main.build_parser().parse_args([]))
    started = runner.start(runner.prepare(args, runner.select_mesh(args)),
                           boundary=boundary)
    last = None
    for step, t, cons in runner.advance(started):
        last = (step, t, {name: np.asarray(v) for name, v in cons.items()}, started)
    return last


@pytest.mark.parametrize("blocks", [1, 2])
def test_dplur_boundary_callback_matches_rk3_and_restart(tmp_path, blocks):
    mesh = tmp_path / "cb.cgns"
    if blocks == 1:
        _write_small_cgns(mesh)
        dt = 1e-4
    else:
        _write_two_zone_cgns(mesh)
        dt = 1e-3
    rk3 = _run_boundary(mesh, tmp_path / "rk3", 2 * dt, scheme="rk3", dt=dt,
                        boundary=_wall_scale_callback)
    dplur = _run_boundary(mesh, tmp_path / "dplur", 2 * dt, dt=dt,
                          boundary=_wall_scale_callback)
    assert rk3[0] == dplur[0] == 2
    for block in dplur[3].blocks:
        a = rk3[2][block.name][block.grid.inner()]
        b = dplur[2][block.name][block.grid.inner()]
        assert np.max(np.abs(a - b)) / np.max(np.abs(a)) < 2e-3
    ckpts = sorted((tmp_path / "dplur").glob("*-istep-*.npz"))
    restarted = _run_boundary(mesh, tmp_path / "restart", 2 * dt, dt=dt,
                              restart=ckpts[0], boundary=_wall_scale_callback)
    assert restarted[0] == 2
    for block in dplur[3].blocks:
        a = dplur[2][block.name][block.grid.inner()]
        b = restarted[2][block.name][block.grid.inner()]
        assert np.max(np.abs(a - b)) / np.max(np.abs(a)) < 1e-5


def test_dplur_specific_boundary_script_matches_rk3(tmp_path):
    mesh = tmp_path / "small.cgns"
    _write_small_cgns(mesh)
    rk3 = _run_boundary(mesh, tmp_path / "rk3", 2e-4, scheme="rk3",
                        specific="blow_suction_wall.py")
    dplur = _run_boundary(mesh, tmp_path / "dplur", 2e-4,
                          specific="blow_suction_wall.py")
    assert rk3[0] == dplur[0] == 2
    block = dplur[3].blocks[0]
    a = rk3[2][block.name][block.grid.inner()]
    b = dplur[2][block.name][block.grid.inner()]
    assert np.max(np.abs(a - b)) / np.max(np.abs(a)) < 2e-3
    assert np.isfinite(b).all()
