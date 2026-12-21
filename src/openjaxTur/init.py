"""Runtime configuration: precision mode, compilation cache and special boundary scripts.

``configure_runtime(args)`` must be called before any JAX array is created so the
precision mode and compile cache take effect.
"""

import importlib.util
import os
import tempfile
from pathlib import Path

import jax

from . import config
from .errors import SetupError

# specificboundary script directory
SPECIAL_BOUNDARY_DIR = Path(__file__).resolve().parent / "special_boundaries"


def _cache_is_live() -> bool:
    """Whether JAX has already created its compilation cache object (process-wide, set once)."""
    try:
        from jax._src import compilation_cache
        return bool(compilation_cache._cache_initialized)
    except (ImportError, AttributeError):
        return False


def _note_cache_stays(current, asked) -> None:
    print(f"note: the compile cache stays at {current or 'off'}: it is a process-level "
          f"setting and JAX keeps the cache it set up first ({asked} was asked for)")


def configure_compile_cache(args) -> None:
    """Set up the persistent compilation cache before any JAX array is created.

    Process-level setting: JAX builds the cache object on first compilation, so it
    is set once here if not built yet; later configs only print a note.

    No ``numerics.compile_cache`` key means do nothing; an explicit false does not
    turn off a cache already on (a library call must not change the caller's
    setting). Environment variables ``JAX_ENABLE_COMPILATION_CACHE`` /
    ``JAX_COMPILATION_CACHE_DIR`` take precedence when already set. If the
    directory cannot be created the cache stays off with a note.
    """
    if (os.environ.get("JAX_ENABLE_COMPILATION_CACHE")
            or os.environ.get("JAX_COMPILATION_CACHE_DIR")):
        return
    flag = getattr(args, "compile_cache", None)
    if flag is None:
        return
    current = jax.config.jax_compilation_cache_dir
    if flag is not True:
        if current is not None:
            _note_cache_stays(current, "off")
        return
    directory = getattr(args, "compile_cache_dir", None)
    if not directory:
        out_dir = getattr(args, "out_dir", None)
        directory = str(Path(out_dir) / "jax-cache") if out_dir else None
    if not directory:
        return
    wanted = str(directory)
    if jax.config.jax_enable_compilation_cache and current == wanted:
        return
    if jax.config.jax_enable_compilation_cache is False:
        print(f"note: the compile cache stays off: it was turned off explicitly in this "
              f"process ({wanted} was asked for)")
        return
    if current is not None or _cache_is_live():
        _note_cache_stays(current, wanted)
        return
    path = Path(wanted)
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path, prefix=".openjaxTur_probe_", delete=True):
            pass
    except (OSError, ValueError) as exc:
        print(f"note: the compile cache is off: cannot write to {path} ({exc})")
        return
    jax.config.update("jax_enable_compilation_cache", True)
    jax.config.update("jax_compilation_cache_dir", wanted)
    print(f"compile-cache: {path}")


def configure_runtime(args) -> None:
    """Set the precision mode and compile cache before any JAX array is created.

    Precision mode (``numerics.precision_plan``): two-float (default) or
    fp32-exact-coeff, see :mod:`config`. The solver chain is fixed FP32; x64 stays
    enabled only for optional FP64 geometry (``numerics.geometry_fp64``) and
    diagnostic conversions.
    """
    from . import runtime_config
    plan = getattr(args, "precision_plan", None)
    if plan is None:
        plan = runtime_config.DEFAULT_PRECISION_PLAN
    if getattr(args, "time_scheme", "rk3") == "dplur":
        # DPLUR 的 δU 与状态都用单 FP32（不用 two-float pair）：强制单 FP32 档
        if plan != config.MODE_EXACT_COEFF:
            print("note: time.scheme=dplur keeps a single-FP32 state; "
                  "precision-plan is fp32-exact-coeff")
        plan = config.MODE_EXACT_COEFF
    config.set_mode(plan)
    config.set_geometry_fp64(bool(getattr(args, "geometry_fp64", False)))
    configure_compile_cache(args)


def load_script(args):
    """Load a special boundary script, returning its ``build_special_boundary`` entry.

    Missing file, bad suffix, path escape or missing entry all raise ``SetupError``.
    The script runs with solver process privileges; it must be trusted and placed
    in ``SPECIAL_BOUNDARY_DIR``.
    """
    name = getattr(args, "specificboundary", None)
    if not name:
        return None

    def fail(text: str) -> None:
        from . import runtime_config
        raise SetupError(runtime_config.blame(
            getattr(args, "config_sources", None), "specificboundary", text))

    if (name != Path(name).name or "/" in name or "\\" in name
            or name in (".", "..")):
        fail(f"only a plain file name under {SPECIAL_BOUNDARY_DIR} is accepted, got {name!r}")
    if not name.endswith(".py"):
        fail(f"only .py scripts are accepted, got {name!r}")
    path = SPECIAL_BOUNDARY_DIR / name
    if not path.is_file():
        fail(f"script does not exist: {path} (only .py file names under that directory are "
             f"accepted)")
    resolved = path.resolve()
    if resolved.parent != SPECIAL_BOUNDARY_DIR.resolve():
        fail(f"resolves outside the directory: {resolved} (symlink escape is not allowed)")
    spec = importlib.util.spec_from_file_location(
        f"openjaxTur_special_boundaries.{path.stem}", resolved)
    if spec is None or spec.loader is None:
        fail(f"cannot build a module loader for {resolved}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        fail(f"error while loading the special boundary script {name}: {type(exc).__name__}: {exc}")
    entry = getattr(module, "build_special_boundary", None)
    if not callable(entry):
        fail(f"{path} has no entry build_special_boundary(case)")
    return entry


def call_script(entry, case, args) -> object:
    """Call the script entry, wrapping its errors; checks the result has callable ``bc_apply``."""
    sources = getattr(args, "config_sources", None)
    name = getattr(args, "specificboundary", None)

    def fail(text: str) -> None:
        from . import runtime_config
        raise SetupError(runtime_config.blame(sources, "specificboundary", text))

    try:
        special = entry(case)
    except Exception as exc:
        fail(f"error in build_special_boundary(case) of the special boundary script {name}: "
             f"{type(exc).__name__}: {exc}")
    callback = getattr(special, "bc_apply", None)
    if not callable(callback):
        fail(f"the object returned by build_special_boundary of {SPECIAL_BOUNDARY_DIR / name} has "
             f"no bc_apply")
    return special
