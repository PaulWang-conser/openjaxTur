"""Multi-block entry point: topology validation, block assembly, exchange, RK3 and DPLUR.

The implementation lives in :mod:`topology`, :mod:`exchange`, :mod:`blocks`,
:mod:`kernels` and :mod:`dplur`; this module keeps the public entry ``enter``
and re-exports every name for compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import mesh, runtime_config
from .cases import check_inlet_profile
from .errors import SetupError
from .solver import scales_from_sizes

from .topology import (CUT, GEOMETRY_ATOL, GEOMETRY_RTOL, INTERFACE, MAX_VERTICES,
                       MIN_DONOR_VERTICES, MIN_FACE_VERTICES, PERIODIC_FACE, PHYSICAL, SELF,
                       FaceInfo, Interface, Topology, _block_list, _global_sizes, _sidecar,
                       _why_not_sizes, _window, build_topology)
from .exchange import (CollinearCandidates, Exchange, _check_single_writer, _expected_slots,
                       _interface_tables, _vertex_owners, audit_collinear, build_exchange_tables,
                       exchange)
from .blocks import (Block, BlockSet, _TURBULENCE_MODEL, _attach, _block_devices, _block_info,
                     _block_windows, _check_sizes_match, _checked_callback, _device_area,
                     _device_key, _device_metrics, _digital_inlet, _face_kinds, _inlet_rows,
                     _inlet_sides, _initial_stream, _merge, _pad_block_transport, _put_state,
                     _rights, _to_device, _verify_partition, _window_kji, _zone_model,
                     _zone_nvars, attach_boundaries, attach_script_boundaries, attach_source,
                     build_blocks, build_sync_tables, set_turbulence_model, single_info,
                     single_zone_info)
from .kernels import (BlockKernels, StepTrace, _plain_kernels, compile_blocks,
                      divergence_kernel, divergence_sum_kernel, flux_kernel, flux_mu_t_kernel,
                      rhs_flux_kernel, solve, solve_step, tur_rhs_kernel, whole_step)
from .dplur import DplurKernels, dplur_step, whole_step_dplur

CD_ORDER = {"CD6": 6, "CD8": 8}           # viscous derivative order; runtime_config.VIS_ORDERS lists names
# 无粘 RHS 与粘性通量是否融成一个 jit（rhs_flux_kernel）。默认关闭：实测（10.14M 单块、WENO7+CD6、
# two-float）融合内核的临时量比分开两段高，显存峰值 8440 -> 7637 MiB（-9.5%），14.59M 四块在默认
# BFC 下从 OOM 变为可跑；数值逐位一致、每步耗时相同。打开时改回 True。
_FUSED_RHS = False


# ---- 入口判定与放行校验 ----

# Parameters that only accept their default value; giving one explicitly is an error.
_NOT_GIVEN = ()


@dataclass(frozen=True)
class MultiSetup:
    """CGNS 网格的入口结果：校验过的拓扑和参考尺度。"""

    topology: Topology
    flux_scale: tuple[float, float, float]


def _given(args, name) -> bool:
    """这个参数是用户显式给出的（JSON 或命令行），不是取了缺省值。"""
    return getattr(args, "config_sources", {}).get(name, "default") != "default"


def _check_release(args) -> None:
    """放行校验：生效值不在放行清单里、或显式给出了不参与的参数，都报错。"""
    sources = getattr(args, "config_sources", None)

    def stop(name: str, text: str) -> None:
        raise SetupError(
            f"not allowed on a CGNS mesh: {runtime_config.blame(sources, name, text)}")

    if getattr(args, "case", None) != "external_flow":
        stop("case", f"the case is {getattr(args, 'case', None)!r}, only external_flow is allowed")
    dt = getattr(args, "dt", None)
    if dt is None or not np.isfinite(dt) or dt <= 0:
        stop("dt", f"dt={dt!r}, a fixed positive finite step size is needed")
    end_time = getattr(args, "end_time", None)
    if end_time is None or not np.isfinite(end_time) or end_time <= 0:
        stop("end_time", f"end_time={end_time!r}, a positive finite end time is needed")
    for name in _NOT_GIVEN:
        if _given(args, name):
            stop(name, "this option was given explicitly; a run on a CGNS mesh only allows its "
                       "default value, and giving a value equal to the default counts as given")


def _flux_scale(mesh, meta) -> tuple[float, float, float]:
    """自动算三轴分裂通量参考尺度（WENO epsilon 换算用）。

    等价单块的全局顶点数 ``(Ni, Nj, Nk)``：一个 zone（或 ``--cgns-zone`` 选出的一个）
    用它自己的 ``vertex_size``；多个 zone 取网格旁记里的 ``global_vertices``。各轴尺度
    为另外两轴 ``(N - 1)`` 的乘积，见 :func:`solver.scales_from_sizes`。
    """
    if len(meta) == 1:
        dims = tuple(int(value) for value in meta[0].vertex_size)
    else:
        whole = _global_sizes(mesh)
        if whole is None:
            path = Path(mesh).with_suffix(".json")
            raise SetupError(
                f"the multi-block CGNS mesh needs global_vertices in its sidecar {path} "
                "to compute flux_scale automatically (the equivalent whole-block vertex "
                "count (Ni, Nj, Nk)); write it with the mesh generator or add it to the "
                "sidecar JSON")
        dims = tuple(int(value) for value in whole)
    return tuple(float(value) for value in scales_from_sizes(dims))


def _check_config(args) -> None:
    """配置层面的要求：输出间隔为正，壁温为正。"""
    sources = getattr(args, "config_sources", None)
    for name in ("kstep_show", "kstep_save", "kstep_check"):
        default = 1 if name == "kstep_check" else 0
        value = getattr(args, name, default)
        if name == "kstep_check" and value is None:
            value = 1
        if value <= 0:
            raise runtime_config.ConfigError(runtime_config.blame(
                sources, name, f"the output interval {name} must be positive, "
                               f"got {getattr(args, name)}"))
    if getattr(args, "boundary_wall_temperature", None) is None:
        raise runtime_config.ConfigError(
            "a run on a CGNS mesh lacks the boundary parameter "
            "['boundary.wall_temperature']; the wall temperature is given in the JSON, there "
            "is no corresponding command-line option")
    if args.boundary_wall_temperature <= 0:
        raise runtime_config.ConfigError(runtime_config.blame(
            sources, "boundary_wall_temperature",
            "external_flow on a CGNS mesh requires the isothermal wall "
            f"boundary.wall_temperature to be greater than 0, got "
            f"{args.boundary_wall_temperature:g}"))


def enter(args) -> MultiSetup | None:
    """CGNS 网格的入口：放行校验、选 zone、拓扑校验。返回 None 表示走内置网格。

    命令行（``main.run``）和库接口的 ``load`` 开头都走它（校验同一套）。给了 CGNS 网格就都从
    这儿进：一个 zone 和多个 zone 同一套放行检查、
    同一个读取器、同一段拓扑校验。``--cgns-zone`` 只读名字对得上的那一个 zone，按一块的网格走。

    顺序：先用 zone 元数据定下要算的 zone（显式选了就先挑，没选中的坏 zone 不挡路），再做放行
    校验和参考尺度的下界——都在读取坐标以前；然后读坐标做拓扑校验；有没有入口面要知道全部边条
    才定得下来，放在读完网格以后。文件打不开、没有 Base 或 Zone，在读元数据时就报。
    精度不在这里设置（库的调用者有自己的全局精度），挪到了 ``runner.start``。
    """
    if getattr(args, "mesh_format", None) != "cgns":
        return None
    try:
        meta = mesh.zone_metadata(args.mesh)
        chosen = getattr(args, "cgns_zone", None)
        if chosen is not None:
            meta = (meta[mesh.pick_zone([zone.name for zone in meta], chosen, args.mesh)],)
    except mesh.CgnsError as exc:
        raise SetupError(f"the CGNS mesh cannot be read: {exc}") from exc
    problems = [zone.problem for zone in meta if zone.problem is not None]
    if problems:
        raise SetupError(f"the CGNS mesh failed validation: {problems[0]}")
    _check_release(args)
    _check_config(args)
    scale = _flux_scale(args.mesh, meta)
    try:
        topology = build_topology(
            mesh.read_cgns_zones(args.mesh, zone=getattr(args, "cgns_zone", None)))
    except mesh.CgnsError as exc:
        raise SetupError(f"the CGNS mesh failed validation: {exc}") from exc
    except Exception as exc:
        # 读的是用户的文件：节点残缺的方式枚举不完，读取器抛出的任何异常都是网格
        # 没通过校验。消息里带着原始异常的类型和文字。
        raise SetupError(
            f"the CGNS mesh failed validation: {type(exc).__name__}: {exc}") from exc
    # 有没有入口面，要知道全部 zone 的边条才定得下来，所以放在读完网格以后
    check_inlet_profile(args, bool(_inlet_sides(topology)))
    print(topology.report)
    return MultiSetup(topology=topology, flux_scale=scale)
