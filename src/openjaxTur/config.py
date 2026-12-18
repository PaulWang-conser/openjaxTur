"""Precision mode: the whole solver chain is fixed FP32.

Two state modes (``numerics.precision_plan``):

- ``two-float`` (default): the state is stored as a (hi, lo) pair of FP32 values,
  RK combination uses pair arithmetic (:mod:`twofloat`); ``lo`` is kept across steps.
- ``fp32-exact-coeff``: the state is a single FP32, RK coefficients are exact pairs;
  only hi is kept in the combination.

``jax_enable_x64`` stays on: geometry may be FP64 (``numerics.geometry_fp64``),
diagnostics and host conversions may use float64; the solver chain itself is FP32.

Import this module first; it must be imported before any array is created.
"""

import jax

jax.config.update("jax_enable_x64", True)

MODE_TWO_FLOAT = "two-float"
MODE_EXACT_COEFF = "fp32-exact-coeff"
MODES = (MODE_TWO_FLOAT, MODE_EXACT_COEFF)

_MODE = MODE_TWO_FLOAT
_GEOMETRY_FP64 = False


def set_mode(name):
    """Set the precision mode (called by :func:`init.configure_runtime`)."""
    global _MODE
    if name not in MODES:
        raise ValueError(f"unknown precision mode {name!r}; options: {MODES}")
    _MODE = name


def mode():
    """Current precision mode name."""
    return _MODE


def set_geometry_fp64(flag):
    """Whether device geometry (metrics and area coefficients) is FP64."""
    global _GEOMETRY_FP64
    _GEOMETRY_FP64 = bool(flag)


def geometry_fp64():
    """Whether device geometry is FP64 (default False: all FP32)."""
    return _GEOMETRY_FP64


def precision_name():
    """Solver-chain precision name: fixed float32."""
    return "float32"


def wide_enabled():
    """JAX x64 switch (FP64 geometry and diagnostics)."""
    return bool(jax.config.jax_enable_x64)


def precision_plan():
    """Active precision mode name (startup banner and checkpoints)."""
    return _MODE


def reset():
    """Restore module defaults (library and tests)."""
    global _MODE, _GEOMETRY_FP64
    _MODE = MODE_TWO_FLOAT
    _GEOMETRY_FP64 = False
