"""openjaxTur: JAX finite-difference solver for compressible Navier-Stokes.

Conservative variables, numerical schemes, spatial discretisation and time stepping.
"""

from importlib.metadata import PackageNotFoundError, version as _distribution_version

from . import config, fields, schemes, solver

try:
    __version__ = _distribution_version("openjaxTur")
except PackageNotFoundError:      # running from a source tree that is not installed
    __version__ = "1.0.0"

__all__ = ["config", "fields", "schemes", "solver", "__version__"]
