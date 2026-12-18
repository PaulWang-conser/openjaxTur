"""CGNS external-flow helpers: physical parameters, free stream, inlet profile and face rules.

The solver only runs CGNS meshes (one zone or several). This module keeps the
shared helpers that the CGNS assembly path (:mod:`multiblock`) and the restart
reader (:mod:`io`) use; there are no built-in meshes or case builders.
"""

from dataclasses import replace
import math
from typing import Any

import jax.numpy as jnp

from . import inflow
from .boundary import FARFIELD, WALL
from .errors import SetupError
from .viscous import PhysParams

#: Name accepted for ``case.name`` in input.json and `--case`.
CASE_NAMES = ("external_flow",)
CGNS_CASES = ("external_flow",)
PUBLIC_CASE_NAMES = CASE_NAMES


def physical_params(args) -> PhysParams:
    """Build the physical parameters from Re, Ama, reference temperature and Pr.

    Ref_T is the dimensional reference temperature (K): Tsb = 110.4/Ref_T and
    amu_C0 = (1 + 110.4/Ref_T)/Re, so mu(T=1) = 1/Re does not depend on Ref_T,
    while the Sutherland curve at T != 1 does. Default 288.15 K (air).
    """
    ref_t = getattr(args, "ref_t", None)
    if ref_t is None:
        ref_t = 288.15
    return PhysParams(gamma=1.4, Ama=args.Ama, Re=args.Re,
                      Ref_T=ref_t, Pr=getattr(args, "pr", 0.7))


def cons_from_state(value, params) -> Any:
    """Convert primitive {rho, u, v, w, T} to the five conservative variables."""
    rho, u, v, w, T = (value[k] for k in ("rho", "u", "v", "w", "T"))
    return jnp.asarray([rho, rho*u, rho*v, rho*w,
                        rho*(params.Cv*T + 0.5*(u*u + v*v + w*w))])


def free_stream(aoa, aoss, params):
    """Free-stream conservative state (5,): rho = 1, T = 1, speed 1.

    The direction is set by the angle of attack ``aoa`` and the sideslip angle
    ``aoss`` (degrees): u = cos(aoa)cos(aoss), v = sin(aoa),
    w = cos(aoa)sin(aoss). It is used for far-field faces and the initial field;
    inflow faces take their profile from the inflow profile file instead.
    """
    aoa, aoss = math.radians(float(aoa)), math.radians(float(aoss))
    return cons_from_state({"rho": 1.0, "u": math.cos(aoa) * math.cos(aoss),
                            "v": math.sin(aoa), "w": math.cos(aoa) * math.sin(aoss),
                            "T": 1.0}, params)


def _profile_error(args, text):
    """Inlet-profile configuration error carrying the parameter origin."""
    from . import runtime_config
    return runtime_config.ConfigError(runtime_config.blame(
        getattr(args, "config_sources", None), "inflow_profile", text, case=args.case))


def check_inlet_profile(args, has_inlet):
    """A mesh with an inflow face (BCInflow) requires an inflow profile file.

    Without an inflow face the profile has nowhere to go and is ignored.
    """
    given = getattr(args, "inflow_profile", None)
    if has_inlet and not given:
        raise _profile_error(args, "the mesh has an inflow face, a profile file must be given")


def inlet_profile(args, inlet_sides, nj, params):
    """Read the inflow profile for external_flow: returns (5, nj) conservative state.

    ``inlet_sides`` are the inflow face names; only i-normal faces are supported.
    The file must have one row per j grid point ``nj`` (no interpolation).
    """
    off = sorted({side for side in inlet_sides if side[0] != "i"})
    if off:
        raise _profile_error(
            args, f"the mesh has inflow faces on {', '.join(off)}; the inflow profile only "
                  "supports inflow faces whose normal is in the i direction")
    try:
        return inflow.read_inflow_profile(args.inflow_profile, nj, params.Cv)
    except SetupError as exc:
        raise _profile_error(args, str(exc)) from exc


def external_flow_faces(faces, wall_temperature, farfield_band=False):
    """Face rules for a CGNS external-flow mesh: isothermal walls, far-field band.

    Walls become isothermal at ``wall_temperature``. Far-field faces get their
    one-sided difference band turned off unless ``farfield_band`` is true.
    """
    return tuple(replace(f, thermal="isothermal", params={"Tw": wall_temperature})
                 if f.kind == WALL else
                 replace(f, dif_band=False) if (f.kind == FARFIELD and not farfield_band) else f
                 for f in faces)
