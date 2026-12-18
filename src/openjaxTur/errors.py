"""Exception layers of the run entry points.

``SetupError`` covers startup failures: mesh validation, block assembly, checkpoint
checks; written as one line "init error" by ``main.main``, exit code 2.
``RuntimeExecutionError`` covers the four stages after computation starts: RHS
assembly, RHS warm-up, time stepping, saving; keeps the original exception chain and
location context, printed with the full traceback by the uncaught path.
Both leave the original exception type untouched and only wrap at the boundary.
"""


class SetupError(Exception):
    """Startup failure; the message includes the case, mesh origin and original error."""


class RuntimeExecutionError(RuntimeError):
    """RHS assembly, warm-up, time stepping or saving failure; chained with ``raise ... from exc``."""
