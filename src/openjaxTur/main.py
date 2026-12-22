"""Command-line entry point.

Usage (from the repository root):
    python -m openjaxTur.main --config input.json
    python -m openjaxTur.main --config input.json --dt 1e-4 --end-time 2.0

This module only handles the command line: argument definitions, config merge,
input file checks, output directory and the exit behaviour on startup errors.
Mesh selection and startup live in :mod:`runner`, the time loop in
:mod:`advance`; the library interface (``library.py``) uses the same startup and
advance and takes its defaults from :func:`build_parser` here.
"""

import argparse
import os
import sys

import numpy as np

from . import runner, runtime_config, turbulentModel
from .errors import SetupError
from .schemes import HYBRID_THETAS, UD7L_DISS


def build_parser(explicit_only=False):
    """构造命令行解析器。

    ``explicit_only=True`` 时所有选项的缺省值改为 ``SUPPRESS``，用于区分
    “用户显式给了这个参数”与“参数取了缺省值”，从而让 JSON 配置只在用户
    没有显式覆盖时生效。两套解析器共用同一份参数定义，避免默认值漂移。
    """
    p = argparse.ArgumentParser(description="openjaxTur runner")

    def add(*names, **kwargs):
        if explicit_only:
            kwargs["default"] = argparse.SUPPRESS
        p.add_argument(*names, **kwargs)

    add("--config", default=None,
        help="input.json run config; explicit CLI arguments take precedence over JSON")
    add("--case", default="external_flow",
        choices=runtime_config.CASE_NAMES)
    add("--specificboundary", default=None,
        help="name of a script under openjaxTur/special_boundaries/")
    add("--inflow-profile", default=None,
        help="inflow profile file (header on the first line, then y rho u v T), matching the "
             "mesh points along j one for one; required when the mesh has an inflow face "
             "(BCInflow), ignored when it has none (JSON key boundary.inflow_profile)")
    add("--mesh-format", default=None, choices=runtime_config.MESH_FORMATS,
        help="mesh format: cgns (CGNS/HDF5 file, single-block or multi-block)")
    add("--mesh", default=None,
        help="CGNS/HDF5 mesh path; read as cgns by default when given, may be a multi-zone file")
    add("--cgns-zone", default=None,
        help="read only the zone of the CGNS file with this name (blanks at either end and "
             "repeated blanks in the name do not count); when not given, all zones in the file "
             "are read")
    add("--scheme", default="WENO7",
        choices=runtime_config.SCHEMES)
    add("--dt", type=float, default=None,
        help="fixed time step (required; CFL adaptation is no longer offered)")
    add("--end-time", type=float, default=0.2,
        help="the run stops when the accumulated time reaches this (JSON key time.end_time)")
    add("--time-scheme", dest="time_scheme", default="rk3",
        choices=runtime_config.TIME_SCHEMES,
        help="time integration: rk3 (explicit SSP-RK3, default) or dplur (implicit BDF2/DP2M "
             "with data-parallel lower-upper relaxation; JSON key time.scheme)")
    add("--implicit-variant", dest="implicit_variant",
        default=runtime_config.DEFAULT_IMPLICIT_VARIANT,
        choices=runtime_config.IMPLICIT_VARIANTS,
        help="DPLUR variant: dp2 (default, Eq. (22), diagonal and residual both use dt) or dp2m "
             "(Eq. (25), diagonal dt/2 with residual dt*L(U^p); use small/moderate CFL or "
             "--implicit-residual cn); JSON key time.implicit_variant")
    add("--implicit-residual", dest="implicit_residual", default="bdf2",
        choices=runtime_config.IMPLICIT_RESIDUALS,
        help="DPLUR residual fixed point: bdf2 (default, Eq. (25)) or cn (strict Eq. (24)); "
             "JSON key time.implicit_residual")
    add("--m-max", dest="m_max", type=int, default=4,
        help="DPLUR relaxation steps per inner iteration (default 4); JSON key time.m_max")
    add("--p-max", dest="p_max", type=int, default=20,
        help="DPLUR maximum inner iterations per physical step (default 20); JSON key "
             "time.p_max")
    add("--eps", type=float, default=1e-5,
        help="DPLUR inner-iteration convergence tolerance on mean(|delta rho|)/rho0 "
             "(default 1e-5); JSON key time.eps")
    add("--Re", type=float, default=1.0e3)
    add("--Ama", type=float, default=0.1)
    add("--ref-t", type=float, default=None,
        help="dimensional reference temperature (K) for the Sutherland viscosity law"
             " (default 288.15 K)")
    add("--pr", type=float, default=0.7, help="Prandtl number")
    add("--turbulence", default="laminar", choices=runtime_config.TURBULENCE_MODELS,
        help="turbulence model: laminar (treated as dns, mu_t is zero) or bl "
             "(zero-equation Baldocchi-Lo model, adds an eddy viscosity to the molecular "
             "one; needs the viscous terms); JSON key physics.turbulence")
    add("--prt", type=float, default=0.9,
        help="turbulent Prandtl number; only enters the heat "
             "conduction term when a turbulence model is active; JSON key physics.prt")
    add("--sst-tu", type=float, default=turbulentModel.SST_TU_INF,
        help="SST freestream turbulence intensity Tu = u'/U_inf (fraction, 0.001 = 0.1 "
             "percent); k_inf = 1.5*Tu^2; JSON key physics.sst_tu")
    add("--sst-nu-ratio", type=float, default=3.0,
        help="SST freestream eddy-viscosity ratio R = (mu_t/mu)_inf; the omega initial "
             "field is derived from it as omega_inf = k_inf/(nu_inf*R); JSON key "
             "physics.sst_nu_ratio")
    add("--sa-nu-ratio", type=float, default=5.0,
        help="SA freestream nu_tilde/nu ratio; JSON key physics.sa_nu_ratio")
    add("--vis-order", default="CD6", choices=runtime_config.VIS_ORDERS,
        help="derivative scheme of the viscous terms")
    add("--viscous", action="store_true")
    add("--no-viscous", action="store_true",
        help="explicitly turn off the viscous terms (overrides true from JSON)")
    add("--kstep-show", type=int, default=50)
    add("--kstep-save", type=int, default=500)
    add("--kstep-check", type=int, default=1,
        help="interval in steps for the fast interior state check "
             "(JSON key output.kstep_check, default 1; show/save/final steps always check)")
    add("--restart", default=None,
        help="restart from this checkpoint (the current format, or the older single-block format);"
             " when not given, start from the initial field")
    add("--restart-allow-mismatch", dest="restart_allow_mismatch", action="store_true",
        help="restart even when the checkpoint was written for other mesh coordinates or "
             "connections, or for other physical properties (deliberate migration; the mismatch "
             "is printed); structure (case, zone names, sizes, mesh format) is still checked "
             "(JSON key time.restart_allow_mismatch, default off)")
    add("--out-dir", default="output")
    add("--rolling-plt", dest="rolling_plt", action="store_true",
        help="after every saved checkpoint also write <prefix>-field.plt (Tecplot binary, one zone "
             "per block, float32) next to it, replacing the previous one; CGNS meshes only "
             "(JSON key output.rolling_plt, default off)")
    add("--geometry-fp64", dest="geometry_fp64", action="store_true",
        help="keep the device geometry (metrics and area coefficients) in FP64; default off: "
             "the whole solver chain is FP32 (JSON key numerics.geometry_fp64)")
    if not explicit_only:
        # 混合格式的阈值只有 JSON 入口（numerics.theta），命令行不给。显式解析器不带这个缺省，
        # 否则它会被当成"命令行显式给的"，压掉 JSON 里的值
        p.set_defaults(theta=HYBRID_THETAS, ud7l_diss=UD7L_DISS)
    return p


_NEGATIVE_FLAGS = (("no_viscous", "viscous"),)


def resolve_cli(parsed):
    """把一次显式命令行解析结果整理成配置合并所需的字典。

    负向开关（``--no-*``）在这里折叠成对应布尔参数；互相冲突的显式开关抛 ``ConfigError``。
    返回 ``(config_path, explicit)``。
    """
    explicit = dict(parsed)
    config_path = explicit.pop("config", None)
    for negative, positive in _NEGATIVE_FLAGS:
        if explicit.pop(negative, False):
            if explicit.get(positive):
                raise runtime_config.ConfigError(
                    runtime_config.blame(None, positive, "cannot both be given"))
            explicit[positive] = False
    return config_path, explicit


def run(args):
    """Run one full calculation: select the mesh, prepare, start, then advance to ``end_time``.

    ``args`` usually comes from :func:`main`'s CLI parser; the run stops after the whole
    number of steps to ``end_time`` (:func:`io.steps_to_end`). Output contains the
    physical interior only, no ghost cells. The library interface (``library.py``) uses
    the same :func:`runner.start` and :func:`runner.advance`.
    """
    selection = runner.select_mesh(args)
    for _ in runner.advance(runner.start(runner.prepare(args, selection))):
        pass


def _validate_input_paths(args):
    """启动前检查输入文件；避免进入 JIT 后才因缺文件报错。"""
    sources = getattr(args, "config_sources", None)
    if args.dt is None or not (np.isfinite(args.dt) and args.dt > 0.0):
        raise runtime_config.ConfigError(runtime_config.blame(
            sources, "dt", "a fixed dt must be given explicitly and be a positive finite number"))
    runner.check_end_time(args)
    if getattr(args, "mesh_format", None) == "cgns" \
            and not getattr(args, "mesh", None):
        raise runtime_config.ConfigError(runtime_config.blame(
            sources, "mesh", "mesh_format=cgns needs --mesh / mesh.file"))
    for name in ("mesh", "restart", "inflow_profile"):
        value = getattr(args, name, None)
        if value and not os.path.isfile(value):
            wrong = ("does not exist or is unreadable" if not os.path.exists(value)
                     else "is not a regular file")
            raise runtime_config.ConfigError(
                f"{runtime_config.where(name, getattr(args, 'case', None))}: "
                f"file {runtime_config.given_by(sources, name)} {wrong}: {value}")


def _make_out_dir(out_dir: str) -> None:
    """建输出目录；建不出来是配置错误。"""
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        entries = ", ".join(runtime_config.origins("out_dir"))
        raise runtime_config.ConfigError(
            f"cannot create the output directory: {out_dir} ({entries}): {exc}") from exc


def main(argv=None):
    """解析命令行与 JSON 配置，创建输出目录，并交给 :func:`run` 执行。

    解析命令行以后，配置错误和初始化错误各只往 stderr 写一行、退出码 2，不带用法说明；
    用法说明只在命令行本身解析不了时由 argparse 打印。运行期异常（含
    ``RuntimeExecutionError``）不在这里捕获，保留原始类型和 traceback。
    """
    defaults = build_parser().parse_args([])
    explicit_parser = build_parser(explicit_only=True)
    try:
        config_path, explicit = resolve_cli(vars(explicit_parser.parse_args(argv)))
        cfg = runtime_config.load_config(
            config_path, case=explicit.get("case")) if config_path else None
        args = runtime_config.resolve_args(explicit, cfg, defaults)
        _validate_input_paths(args)
        _make_out_dir(args.out_dir)
        run(args)
    except runtime_config.ConfigError as exc:
        _fail("config error", exc)
    except SetupError as exc:
        _fail("init error", exc)


def _fail(kind: str, exc: Exception) -> None:
    """启动错误只写一行，退出码 2。"""
    sys.stderr.write(f"{kind}: {str(exc).replace(chr(10), ' ')}\n")
    sys.exit(2)


if __name__ == "__main__":
    main()

