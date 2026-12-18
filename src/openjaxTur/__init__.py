"""openjaxTur: JAX finite-difference solver for compressible Navier-Stokes.

Conservative variables, numerical schemes, spatial discretisation and time stepping.
"""

from . import config, fields, schemes, solver

__all__ = ["config", "fields", "schemes", "solver"]
