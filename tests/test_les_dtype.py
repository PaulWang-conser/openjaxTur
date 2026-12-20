"""Regression tests: wall-bounded LES callbacks stay in the FP32 solver chain."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from openjaxTur import config  # noqa: F401  (production enables x64 for geometry)
from openjaxTur import turbulentModel as tm
from openjaxTur.boundary import WALL
from openjaxTur.fields import Grid


def _call_with_float64_geometry(model):
    grid = Grid(ni=8, nj=8, nk=8)
    full = grid.shape[1:]
    nk, nj, ni = full
    x = jnp.arange(ni, dtype=jnp.float64)[None, None, :] * jnp.ones((nk, nj, 1))
    y = jnp.arange(nj, dtype=jnp.float64)[None, :, None] * jnp.ones((nk, 1, ni)) * 1e-3
    z = jnp.arange(nk, dtype=jnp.float64)[:, None, None] * jnp.ones((1, nj, ni))
    coords = {"Axx": x, "Ayy": y, "Azz": z}
    faces = (SimpleNamespace(kind=WALL, axis=1, side="j-"),)
    ones = jnp.ones(full, dtype=jnp.float64)
    metrics = {key: ones for key in (
        "Ajac", "Akx", "Aky", "Akz", "Aix", "Aiy", "Aiz",
        "Asx", "Asy", "Asz")}
    callback = tm.les_callback(
        (1.0, 1.0, 1.0), full, model=model, grid=grid, faces=faces,
        metrics=metrics, coords=coords)
    zeros = jnp.zeros(full, dtype=jnp.float32)
    mu = jnp.full(full, 1e-4, dtype=jnp.float32)
    derivs = tuple(zeros for _ in range(9))
    mu_t = callback(jnp.ones(full, dtype=jnp.float32), zeros, zeros, zeros,
                    mu, derivs, None)
    return mu_t


def test_les_wall_callbacks_keep_float32_and_finite():
    for model in ("les-dsm", "les-sm"):
        mu_t = _call_with_float64_geometry(model)
        assert mu_t.dtype == jnp.float32
        assert np.all(np.isfinite(np.asarray(mu_t)))
