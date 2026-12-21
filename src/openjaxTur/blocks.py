"""Multi-block assembly: block sets, metrics, boundary hooks and device helpers.

Pure-move split from :mod:`multiblock`; the names are re-exported there.
"""

from __future__ import annotations

import inspect
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from . import boundary, config, device_assign, digitalfilter, mesh, runtime_config
from .axes import AXIS_NAMES, SIDES
from .boundary import LAP, NVARS, PERIODIC, WALL, MeshInfo
from .cases import (check_inlet_profile, external_flow_faces, free_stream, inlet_profile,
                    physical_params)
from .errors import SetupError
from .exchange import Exchange, _interface_tables, build_exchange_tables
from .fields import INFLOW, Grid
from .mesh import (COORD_KEYS, METRIC_KEYS, bc_kind, compute_metrics_from_coords,
                   face_boundary, pad_coords, shift_periodic_coords)
from .topology import (CUT, INTERFACE, PERIODIC_FACE, PHYSICAL, Topology, _sidecar, _window)


@dataclass(frozen=True)
class Block:
    """一个运行块：自己的网格、坐标、度量、面的子集和边界执行器。

    ``coords`` 和 ``metrics`` 含鬼胞（:func:`build_single` 装出来的那一块直接用算例自己的坐标，内核不读它）。
    ``faces`` 只含物理面和块内周期面，接口面不在其中。轴级的 ``execution.bcs`` 是占位值，``faces``
    非空时 ``prepare`` 不读它。``window`` 是本块在等价整块里的范围 ((i0,j0,k0),(i1,j1,k1))，
    左闭右开，从旁记来；旁记没记位置时是 None（边界函数的 ``info.position`` 用它）。

    ``prepare`` 为 False 的块跳过 ``execution.prepare``。缺省 False：没有物理面的块不能准备，免得拿轴级
    的占位值去填接口。有面的块显式传 True——多块由 :func:`build_blocks` 按 ``faces`` 传，单块由
    :func:`build_single` 传：它的 ``faces`` 是完整的六侧，``prepare`` 走的是逐面的规则。
    ``dif_axis_map`` 是差分带的六侧标志按哪根轴排：多块是 (0, 1, 2)，内置平板是 (0, 2, 1)。
    ``sources`` 是加在无粘和黏性之后的源项函数，依次是 ``source(q) -> du``：单块是算例的体积力和库装
    进来的 ``source=``，多块没有。``viscous_dtype`` 是黏性散度累加的精度：单块传守恒量的精度（与统一
    以前一致），多块不传（与 ``Ev`` 相同）。
    """

    name: str
    grid: Grid
    dxs: tuple
    axes: tuple
    coords: Mapping
    metrics: Mapping
    faces: tuple
    execution: boundary.BoundaryExecution
    cons0: Any
    window: tuple | None = None
    prepare: bool = False
    dif_axis_map: tuple = (0, 1, 2)
    sources: tuple = ()
    viscous_dtype: Any = None
    # 多块且有多张卡时本块绑定的 JAX 设备；单设备路径是 None（保持原来的默认设备行为）
    device: Any = None


@dataclass(frozen=True)
class BlockSet:
    """装配好的全部块和它们的交换表。

    ``gamma`` 是物性参数里的比热比；``kernels`` 缓存编好的求解函数，按（参考尺度、
    粘性导数的阶数、格式）分开。``sync_tables`` 是普通切口层的同步表
    （:func:`build_sync_tables`），只在挂了边界函数或特殊边界脚本时有
    （:func:`attach_boundaries`），否则是空元组。``theta_tables`` 是三段式混合差分用的
    一层交换表（接口面外侧那一层节点 ← 邻块内区节点），单块没有接口，是空元组。
    """

    blocks: tuple[Block, ...]
    tables: tuple[Exchange, ...]
    gamma: float
    sync_tables: tuple = ()
    theta_tables: tuple = ()
    kernels: dict = field(default_factory=dict, compare=False, repr=False)
    # 各块设备上的度量和面积系数（:func:`_device_metrics`、:func:`_device_area`），按块名
    # 缓存，第一次编译时才建；无粘、黏性通量、散度的内层 jit 共用同一份
    device: dict = field(default_factory=dict, compare=False, repr=False)
    # 多 GPU 分配的摘要（:func:`device_assign.assign_blocks` 的 info）；单设备是 {"mode": "single"}
    parallel_info: dict = field(default_factory=dict, compare=False, repr=False)

    def __getitem__(self, name: str) -> Block:
        for block in self.blocks:
            if block.name == name:
                return block
        raise KeyError(name)


def build_sync_tables(topology, blocks) -> list:
    """普通切口两侧共享的那层内点的同步写入：每个共享点一个源，其余副本各一条写入。

    切口层上每个点两块各存一份，归等价整块里靠前的那块管。
    但一个点可以同时落在几个方向的切口上——t3 的 (i=50, j=20) 顶点同时在 i 向和
    j 向切口上——按"接收面"一张一张建表，同一副本会被写两次、或者从还没同步的副本
    里取值，几份副本仍可能不一致。所以先把全部普通切口在 r=0 的点对收起来（下标映射
    见 :func:`build_exchange_tables` 的表，正反两张都要），用并查集把同一物理点的副本
    连成一组，每组选一个源，从源到组内其他副本各写一条：一个目标恰好一条写入，源不被
    任何一条写，全部写入都从交换前的快照读，先后顺序无关。

    源**优先选有写权的副本**——本块的物理面窗口含这个点（:func:`_rights` 的掩码）：组里可能有
    窗口起点更靠前、但切口层被裁掉的块（t3v 的上块 j- 切口层裁掉，k- 周期边界点层的
    True 也跟着被裁），让它的快照当源会把有写权那块回调写的值盖掉。
    写权是排序的首项，其后的候选（包括整组都没有写权的情形——这个点谁的窗口都不在，
    回调本来就改不了它）一律沿用窗口起点、再按 zone 在文件里的顺序（没有旁记的块排在
    有旁记的后面）。同步不因"没有写权"而跳过：两份副本在准备后若有差异，选源决定送进
    右端项的状态。

    返回 [(源块名, 目标块名, 源下标 (3, 点数), 目标下标 (3, 点数), ...)]，数组下标含
    鬼胞偏移。没挂回调时不建（``attach_boundaries`` 才调），推进路径不变。
    """
    order = {zone.name: n for n, zone in enumerate(topology.zones)}
    window_of = {block.name: block.window for block in blocks}
    rights = {block.name: _rights(topology, block, _block_info(topology, block))
              for block in blocks}

    def source_key(node):
        zone, idx = node
        window = window_of.get(zone)        # 窗口起点靠前的排前；没有旁记的排在有旁记的后面
        rank = (1, order[zone]) if window is None else (0, window[0], order[zone])
        return (not bool(rights[zone][tuple(int(v) for v in idx)]), *rank)   # 写权是首项

    parent = {}

    def find(node):
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:               # 路径压缩
            parent[node], node = root, parent[node]
        return root

    for table in _interface_tables(topology, np.zeros(1, dtype=int), "sync table"):
        it = table.interface
        for slot, source in zip(table.slots.T, table.sources.T):
            recv, give = (it.zone, tuple(slot)), (it.donor_zone, tuple(source))
            for node in (recv, give):
                parent.setdefault(node, node)
            a, b = find(recv), find(give)
            if a != b:
                parent[a] = b
    groups = {}
    for node in parent:
        groups.setdefault(find(node), []).append(node)

    writes = {}
    for members in groups.values():
        source = min(members, key=source_key)
        for node in members:
            if node == source:
                continue
            pair = writes.setdefault((source[0], node[0]), ([], []))
            pair[0].append(source[1])
            pair[1].append(node[1])
    return [(src, dst, np.array(src_idx).T, np.array(dst_idx).T)
            for (src, dst), (src_idx, dst_idx) in writes.items()]


def _inlet_sides(topology) -> dict[str, list[str]]:
    """有入口面的块和它们的入口面 {块名: [面]}，按 zone 的顺序；没有入口面的块不在其中。"""
    inlets = {}
    for zone in topology.zones:
        sides = [side for side in SIDES
                 if (face := topology.faces[(zone.name, side)]).kind == PHYSICAL
                 and bc_kind(face.bc_type) == INFLOW]
        if sides:
            inlets[zone.name] = sides
    return inlets


def _digital_inlet(args, topology, inlets, rows, coords, params, zone_devices=None):
    """数字滤波入口的装配：校验网格和入口面，
    从补了鬼胞的坐标里逐点取入口的几何（法向间距、沿展向的累计弧长、展向周期、鬼胞间距），
    读目标列文件并核对它的高度，组出那一块的 :class:`digitalfilter.Inlet`。配置的错都报
    带出处的 ``ConfigError``。

    入口块是恰好一个有 i− 入口的块（多块网格里只有它走数字滤波，别的块照旧），它的 i− 是
    入口面、k− 和 k+ 都是块内周期面。曲线入口、间距沿展向变化的入口都照实际的几何走：核和
    搬运距离逐点算。CGNS 网格的展向周期是节点式（首末点重合），一圈的弧长就是
    ``arc[:, -1]``，按行取；配置的 ``digitalfilter.period`` 给了时要和它一致（容差 1e-4）。
    鬼胞的层序要沿入流方向，从最外一层鬼胞到第一个内点每一段都查。目标文件和均值剖面的
    每一行高度要和入口对上（容差 1e-4·max(1, |y|)，各行按入口从 j=0 到 j=nj-1 排）。
    均值剖面 ``rows[块名]`` (5, nj) 换成原始量，温度由 ``params.Cv`` 反算。
    交回 ``(Inlet, 入口块名)``。"""
    from . import inflow
    sources = getattr(args, "config_sources", None)

    def bad(key, reason):
        return runtime_config.ConfigError(
            runtime_config.blame(sources, key, reason, case=args.case))

    if len(inlets) != 1:
        raise bad("boundary_inflow",
                  f"the digital-filter inlet needs exactly one block with an i- inflow face, "
                  f"got {inlets or 'no inflow face'}")
    inlet_name, inlet_sides = next(iter(inlets.items()))
    if inlet_sides != ["i-"]:
        raise bad("boundary_inflow",
                  f"the digital-filter inlet needs the block's i- inflow face, got {inlets}")
    zone = next(zone for zone in topology.zones if zone.name == inlet_name)
    for side in ("k-", "k+"):
        face = topology.faces[(zone.name, side)]
        if face.kind != PERIODIC_FACE:
            raise bad("boundary_inflow",
                      f"the digital-filter inlet needs the {side} face to be a periodic face "
                      f"of the block, it is {face.kind}")
    grid = Grid(*zone.vertex_size, nvars=_zone_nvars(zone),
                turbulence=_zone_model(zone))
    # 逐点的入口几何：都从补了鬼胞的坐标里取，轴排成 (nj, nk, ...)。
    points = np.stack([np.asarray(coords[zone.name][key])[LAP:LAP + grid.nk,
                        LAP:LAP + grid.nj, LAP] for key in COORD_KEYS],
                       axis=-1).transpose(1, 0, 2)                  # (nj, nk, 3)
    ghosts = np.stack([np.asarray(coords[zone.name][key])[LAP:LAP + grid.nk,
                       LAP:LAP + grid.nj, :LAP] for key in COORD_KEYS],
                      axis=-1).transpose(1, 0, 2, 3)                # (nj, nk, LAP, 3)
    # 法向间距沿 j（轴 0）差分；arc 沿 k（轴 1）差分
    dn = np.empty((grid.nj, grid.nk))
    dn[0, :] = np.linalg.norm(points[1, :] - points[0, :], axis=-1)
    dn[-1, :] = np.linalg.norm(points[-1, :] - points[-2, :], axis=-1)
    dn[1:-1, :] = 0.5 * (np.linalg.norm(points[2:, :] - points[1:-1, :], axis=-1)
                         + np.linalg.norm(points[1:-1, :] - points[:-2, :], axis=-1))
    if np.any(dn <= 0.0):
        raise bad("boundary_inflow",
                  "the normal spacing at the inlet must be positive, got non-positive values")
    arc = np.zeros((grid.nj, grid.nk))
    arc[:, 1:] = np.cumsum(np.linalg.norm(np.diff(points, axis=1), axis=-1), axis=1)
    k_edges = np.linalg.norm(np.diff(points, axis=1), axis=-1)   # (nj, nk-1) 每一行的全部展向边长
    if np.any(k_edges <= 0.0):
        raise bad("boundary_inflow",
                  "the spanwise edge length at the inlet must be positive, "
                  "got zero-length edges")
    # 展向周期：CGNS 网格是节点式的（首末点重合，BCSymmetryPolar 周期面声明 node_periodic），
    # 一圈的弧长就是 arc[:, -1]（首点是 0、末点就是同一个物理点），按行取。配置给了
    # digitalfilter.period 时要求它和弧长一致（容差 1e-4）；没给就取弧长。
    period = np.asarray(arc[:, -1], dtype=np.float64).copy()
    given = getattr(args, "digitalfilter_period", None)
    if given is not None:
        tol = 1e-4 * np.maximum(1.0, np.abs(period))
        bad_rows = np.nonzero(np.abs(period - float(given)) > tol)[0]
        if bad_rows.size:
            row = int(bad_rows[0])
            raise bad("digitalfilter_period",
                      f"the spanwise period of this node-periodic mesh is the arc length "
                      f"from the first to the last point of the inlet (row {row}: "
                      f"{period[row]:.6g}), got digitalfilter.period={float(given):.6g}; the "
                      f"first and last spanwise points are the same physical point, so give "
                      f"that arc length or leave digitalfilter.period out")
    if np.any(period <= 0.0):
        raise bad("boundary_inflow",
                  "the periodic arc length at the inlet must be positive, "
                  "got non-positive values")
    gap = np.transpose(np.linalg.norm(np.diff(ghosts, axis=2), axis=-1),
                       (2, 0, 1))                                   # (3, nj, nk) 逐点鬼胞间距
    if np.any(gap <= 0.0):
        raise bad("boundary_inflow",
                  "the spacings between the inlet's ghost layers must be positive, "
                  "got non-positive values")
    # 沿 j 的累计弧长（用来逐点算法向核到抽头的实际距离）
    s_arc = np.zeros((grid.nj, grid.nk))
    s_arc[1:, :] = np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=-1), axis=0)
    if not np.all(np.isfinite(s_arc)):
        raise bad("boundary_inflow", "the inlet arc length along j contains non-finite values")
    # 鬼胞层序：从最外一层鬼胞到第一个内点，每段位移都必须沿入流方向（最外层鬼胞指向第一个
    # 内点的平均向量）。四层鬼胞之间的三段是历史搬运要用的间距，最后一段（最里层鬼胞到第一个
    # 内点）不搬运，但折回去的网格一样不对。
    ref_vec = np.mean(points - ghosts[:, :, 0, :], axis=(0, 1))     # (3,) 入流方向参考
    chain = np.concatenate([ghosts, points[:, :, None, :]], axis=2)  # (nj, nk, LAP+1, 3)
    dot_product = np.sum(np.diff(chain, axis=2) * ref_vec[None, None, None, :], axis=-1)
    if np.any(dot_product <= 0.0):
        bad_segments = np.argwhere(dot_product <= 0.0)
        g = int(bad_segments[0, 2])
        raise bad("boundary_inflow",
                  "the inlet's ghost layers are not ordered along the inflow direction: "
                  f"layer {g} to {'layer ' + str(g + 1) if g < LAP - 1 else 'the first interior point'} "
                  "has non-positive displacement along the inflow reference at some (j, k)")
    heights = np.mean(np.asarray(coords[zone.name]["Ayy"])[LAP:LAP + grid.nk,
                                                          LAP:LAP + grid.nj, LAP], axis=0)
    tol = 1e-4 * np.maximum(1.0, np.abs(heights))
    try:
        target = digitalfilter.read_target(args.digitalfilter_target, grid.nj)
    except digitalfilter.SetupError as exc:
        raise bad("digitalfilter_target", str(exc))
    bad_rows = np.nonzero(np.abs(target.y - heights) > tol)[0]
    if bad_rows.size:
        row = int(bad_rows[0])
        raise bad("digitalfilter_target",
                  f"row {row} of the target file has y = {target.y[row]:.6g}, the inlet has "
                  f"y = {heights[row]:.6g}; the target rows must hold the inlet heights, "
                  f"ordered from j = 0 to j = {grid.nj - 1} (tolerance 1e-4 * max(1, |y|))")
    try:
        _, profile_heights = inflow.read_inflow_profile(args.inflow_profile, grid.nj,
                                                        params.Cv, heights=True)
    except inflow.SetupError as exc:
        raise bad("inflow_profile", str(exc))
    bad_rows = np.nonzero(np.abs(profile_heights - heights) > tol)[0]
    if bad_rows.size:
        row = int(bad_rows[0])
        raise bad("inflow_profile",
                  f"row {row} of the inflow profile has y = {profile_heights[row]:.6g}, the "
                  f"inlet has y = {heights[row]:.6g}; the profile rows must hold the inlet "
                  f"heights, ordered from j = 0 to j = {grid.nj - 1} "
                  f"(tolerance 1e-4 * max(1, |y|))")
    rho = rows[zone.name][0]
    u, v, w = rows[zone.name][1] / rho, rows[zone.name][2] / rho, rows[zone.name][3] / rho
    mean = np.stack([rho, u, v, w,
                     (rows[zone.name][4] / rho - 0.5 * (u * u + v * v + w * w)) / params.Cv])
    u0 = getattr(args, "digitalfilter_u0", 1.0)
    try:
        plan = digitalfilter.build_plan(target, dn, s_arc, arc, period, gap, grid.nk, u0)
    except digitalfilter.SetupError as exc:
        raise bad("digitalfilter_target", str(exc))
    chi = getattr(args, "digitalfilter_temperature", 0.0)
    # 初场扰动：只在从头算而且 initial > 0 的时候才算流向的几何和半宽；
    # 续算不叠，initial=0（缺省）也不叠——别的情形一个字都不多算。stream 只决定初场：不进
    # Plan、不进 identity 指纹，也不进检查点。
    stream = None
    if getattr(args, "digitalfilter_initial", 0.0) > 0.0 and not getattr(args, "restart", None):
        if len(topology.zones) != 1:
            raise bad("digitalfilter_initial",
                      "the digital-filter initial perturbation (digitalfilter.initial > 0) only "
                      "supports a mesh with a single block; set digitalfilter.initial to 0 or "
                      "use a single-block mesh")
        # 实际是壁面的那一行（j− 或 j+，两个面都是就两行都查）的目标应力必须是 0：否则壁面
        # 上会叠上脉动（Cholesky 在零应力的行给零脉动，靠的就是这个）。
        for side, row in (("j-", 0), ("j+", grid.nj - 1)):
            face = topology.faces[(zone.name, side)]
            if face.kind == PHYSICAL and bc_kind(face.bc_type) == WALL \
                    and np.any(target.stress[:, :, row] != 0.0):
                raise bad("digitalfilter_target",
                          "the digital-filter initial perturbation needs zero stress in the wall "
                          f"row (row {row}, the {side} face is a wall) of the target file, but it "
                          f"carries uu={target.stress[0, 0, row]:g} "
                          f"vv={target.stress[1, 1, row]:g} ww={target.stress[2, 2, row]:g}")
        stream = _initial_stream(zone, grid, coords, plan, bad)
    identity = {
        "kernel": digitalfilter.fingerprint(plan.dn, plan.s, plan.ly, plan.arc, plan.period,
                                            plan.lz, plan.gap, plan.amat, plan.tau,
                                            plan.half, plan.nj, plan.nk),
        "mean": digitalfilter.fingerprint(mean),
        "params": digitalfilter.fingerprint(u0, chi, params.gamma, params.Ama),
    }
    device = None if zone_devices is None else zone_devices.get(zone.name)
    mean_array = (jnp.asarray(mean) if device is None
                  else jax.device_put(np.ascontiguousarray(mean), device))
    return digitalfilter.Inlet(plan=plan, mean=mean_array,
                               identity=identity, gamma=params.gamma, ama=params.Ama,
                               temperature=chi, stream=stream), zone.name


def _initial_stream(zone, grid, coords, plan, bad):
    """初场扰动要用的流向几何：内区每条网格线 ``(j, k)`` 沿 i 的累计
    弧长 ``s_x (ni, nj, nk)``、首末面的当地间距 ``dx0``、``dx1 (nj, nk)``，和按法向同一套
    标准选出的流向半宽 ``half_x``（截掉的核尾平方和占比不超过 1e-6、上限 5000，
    :func:`digitalfilter._half_width_lines`）。长度尺度用每一行的 ``Lx``（目标文件的第一列，
    ``plan.tau * plan.u0``）。只在从头算而且开着初场扰动时调用；相邻点的距离要有限、为正。"""
    ni = grid.ni
    points = np.stack([np.asarray(coords[zone.name][key])[LAP:LAP + grid.nk,
                       LAP:LAP + grid.nj, LAP:LAP + ni] for key in COORD_KEYS],
                      axis=-1).transpose(2, 1, 0, 3)                 # (ni, nj, nk, 3)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=-1)         # (ni-1, nj, nk) 相邻点的距离
    if not np.all(np.isfinite(steps)) or np.any(steps <= 0.0):
        raise bad("boundary_inflow",
                  "the streamwise spacing of the interior must be positive and finite, "
                  "got non-positive or non-finite values")
    s_x = np.zeros((ni, grid.nj, grid.nk))
    s_x[1:] = np.cumsum(steps, axis=0)
    lx = np.asarray(plan.tau, dtype=np.float64) * plan.u0            # (nj,) 每行的 Lx
    try:
        half_x = digitalfilter._half_width_lines(s_x, steps[0], steps[-1], lx[:, None], 1e-6)
    except digitalfilter.SetupError as exc:
        raise bad("digitalfilter_target", str(exc))
    return digitalfilter.Stream(s_x=s_x, dx0=steps[0], dx1=steps[-1], half_x=int(half_x))


def _block_windows(note, zones):
    """旁记里各块的范围 [(start, stop)]，按 zone 的顺序，下标从 0 开始、左闭右开。

    旁记没记位置、块名或尺寸与网格对不上、或范围里有负数时返回 None。
    """
    entries = note.get("blocks") if note else None
    if not (isinstance(entries, list) and len(entries) == len(zones)
            and all(isinstance(entry, dict) and entry.get("name") == zone.name
                    and _window(entry, list(zone.vertex_size))
                    and min(entry["start"]) >= 0
                    for entry, zone in zip(entries, zones))):
        return None
    return [(tuple(entry["start"]), tuple(entry["stop"])) for entry in entries]


def _verify_partition(windows, topology, sources, case) -> None:
    """核对旁记里的窗口恰好把等价整块划分开：每个面元恰好属于一块，普通切口两侧的
    顶点在全局下标里重合。错位的旁记会在这里被拒，不会静默取错剖面的行。
    """
    def fail(text):
        raise runtime_config.ConfigError(runtime_config.blame(
            sources, "inflow_profile", text, case=case))

    size = [max(stop[a] for _, stop in windows) for a in range(3)]
    owner = np.full([n - 1 for n in size[::-1]], -1, dtype=np.int64)   # 每个面元属于哪块
    for number, ((i0, j0, k0), (i1, j1, k1)) in enumerate(windows):
        cells = owner[k0:k1 - 1, j0:j1 - 1, i0:i1 - 1]
        if np.any(cells >= 0):
            fail(f"in the sidecar of the multi-block mesh, the window of block "
                 f"{topology.zones[number].name} covers the same face cells as another block; "
                 "the sidecar windows do not match the mesh")
        cells[...] = number
    if np.any(owner < 0):
        fail(f"in the sidecar of the multi-block mesh, {int((owner < 0).sum())} face cells of "
             "the equivalent whole block belong to no block; the sidecar windows do not match "
             "the mesh")
    where = {zone.name: number for number, zone in enumerate(topology.zones)}
    for pair in topology.interfaces:
        start_recv = np.array(windows[where[pair.zone]][0])
        start_donor = np.array(windows[where[pair.donor_zone]][0])
        recv = np.array(pair.point_range)
        donor = np.array(pair.point_range_donor)
        box_recv = (recv.min(axis=0) + start_recv, recv.max(axis=0) + start_recv)
        box_donor = (donor.min(axis=0) + start_donor, donor.max(axis=0) + start_donor)
        if not (np.array_equal(box_recv[0], box_donor[0])
                and np.array_equal(box_recv[1], box_donor[1])):
            fail(f"in the sidecar of the multi-block mesh, the two sides of interface "
                 f"{pair.names[0]} do not have matching indices in the equivalent whole block "
                 f"(receiving {box_recv[0].tolist()}..{box_recv[1].tolist()}, donor "
                 f"{box_donor[0].tolist()}..{box_donor[1].tolist()}); the sidecar windows do "
                 "not match the mesh")


def _check_sizes_match(windows, whole, mesh) -> None:
    """旁记同时记着各块的窗口和等价整块的顶点数时，两者必须对上：整块尺寸取窗口的
    最大终点。对不上说明旁记自相矛盾——检查点记 ``global_vertices``、拼整块、
    ``info.position`` 三处会各用各的，先在这里拒绝（与 :func:`_global_sizes` 同报
    初始化错误）。
    """
    derived = tuple(max(stop[a] for _, stop in windows) for a in range(3))
    given = tuple(int(value) for value in whole)
    if given != derived:
        raise SetupError(
            f"the sidecar {Path(mesh).with_suffix('.json')} of the multi-block mesh contradicts "
            f"itself: global_vertices={given!r}, but the block windows add up to {derived}; "
            "both must use the same equivalent whole-block size")


def _inlet_rows(args, topology, inlets, params, windows) -> dict[str, np.ndarray]:
    """有入口面的各块该用的剖面行 {块名: (5, 这一块 j 向的点数)}。

    剖面的行数核对的是等价整块 j 向的点数；每一块取旁记里自己的 j 向范围那几行。窗口
    在 ``build_blocks`` 里已经通过划分校验（:func:`_verify_partition`），这里只核对
    有没有窗口。
    """
    sources = getattr(args, "config_sources", None)
    if windows is None:
        raise runtime_config.ConfigError(runtime_config.blame(
            sources, "inflow_profile",
            "the multi-block mesh has an inflow face but has no usable sidecar next to it, so "
            "the profile rows of each block cannot be determined; generate one with "
            "Grid/assemble_single.py", case=args.case))
    whole = max(stop[1] for _, stop in windows)
    profile = inlet_profile(
        args, [side for sides in inlets.values() for side in sides], whole, params)
    rows = {}
    for zone, (start, stop) in zip(topology.zones, windows):
        if zone.name not in inlets:
            continue
        piece = profile[:, start[1]:stop[1]]
        if piece.shape[1] != zone.nj:
            raise runtime_config.ConfigError(runtime_config.blame(
                sources, "inflow_profile",
                f"the j range {start[1]}..{stop[1]} of block {zone.name} in the sidecar exceeds "
                f"the {whole} points of the equivalent whole block, the profile rows cannot be "
                "determined", case=args.case))
        rows[zone.name] = piece
    return rows


def _block_devices(topology, args):
    """每块的设备（``Block.device``）和分配摘要，见 :mod:`device_assign`。

    单块网格不启用多设备（显式给 ``parallel.gpus`` / ``parallel.assign`` 报错）。多块时按
    ``parallel.gpus`` / ``parallel.assign`` 分配（缺省自动用全部可见设备）。只用到默认设备 0
    时返回 ``(None, info)``，走原来的单设备路径（``Block.device`` 是 None）；否则返回每块的
    设备对象列表。
    """
    zones = topology.zones
    gpus = getattr(args, "parallel_gpus", None)
    assign = getattr(args, "parallel_assign", None)
    if len(zones) == 1:
        if gpus is not None or assign not in (None, "auto"):
            raise SetupError(
                "parallel.gpus / parallel.assign only apply to a mesh with more than one "
                "block; a single-zone mesh always runs on one device")
        return None, {"mode": "single"}
    visible = list(jax.local_devices())
    interfaces = [(it.zone, it.donor_zone, it.points, it.kind) for it in topology.interfaces]
    chosen, info = device_assign.assign_blocks(
        [zone.name for zone in zones], [zone.vertex_size for zone in zones],
        interfaces, len(visible), gpus=gpus, assign=assign)
    unique = sorted(set(chosen))
    if len(unique) == 1 and unique[0] == 0:
        return None, info
    return [visible[index] for index in chosen], info


def build_blocks(topology, args, whole=None) -> BlockSet:
    """把校验过的拓扑变成可计算的块。

    ``whole`` 是等价单块的全局顶点数 (Ni, Nj, Nk)，从旁记来；没有时各块按自己
    的轴长选坐标鬼层的规则。远场的来流和初场都按两个角给（inflow 边界不用它们，
    入口面的值来自剖面文件）；有入口面的块用剖面文件里属于自己的那几行。每块依次做四件事：

    1. 坐标：按块内周期和 ``whole`` 铺满，再按交换表把接口旁的四层换成供体的；
    2. 度量：用逐侧标志算，切口一侧为 0，物理面为 1；
    3. 切口旁四层的度量换成供体的内区度量；
    4. 取出物理面和块内周期面，按规范的六侧顺序交给 ``build_block_execution``。
    """
    params = physical_params(args)
    block_devices, parallel_info = _block_devices(topology, args)
    first_device = None if block_devices is None else block_devices[0]
    with nullcontext() if first_device is None else jax.default_device(first_device):
        raw_stream = free_stream(getattr(args, "boundary_aoa", 0.0),
                                 getattr(args, "boundary_aoss", 0.0), params)
    stream_host = np.ascontiguousarray(np.asarray(raw_stream))
    stream_default = raw_stream if block_devices is None else None
    zone_devices = (None if block_devices is None
                    else {zone.name: dev for zone, dev in zip(topology.zones, block_devices)})
    inlets = _inlet_sides(topology)
    check_inlet_profile(args, bool(inlets))
    sources = getattr(args, "config_sources", None)
    if len(topology.zones) == 1:            # 只有一块：它就是整张网格，用不着旁记
        windows = [((0, 0, 0), tuple(topology.zones[0].vertex_size))]
    else:
        windows = _block_windows(_sidecar(args.mesh), topology.zones)
        if windows is not None:
            # 窗口有三处用：入口剖面按它取行，边界函数的 info.position 报告位置，
            # 检查点和拼整块按 global_vertices 记全局尺寸。错位或自相矛盾的旁记
            # 在这里被拒，三处都不会静默取错。
            _verify_partition(windows, topology, sources, args.case)
            if whole is not None:
                _check_sizes_match(windows, whole, args.mesh)
    rows = _inlet_rows(args, topology, inlets, params, windows) if inlets else {}
    tables = build_exchange_tables(topology)
    face_of = topology.faces

    def sides(name, axis):
        return (face_of[(name, AXIS_NAMES[axis] + "-")],
                face_of[(name, AXIS_NAMES[axis] + "+")])

    coords = {}
    periodic_axis = {}          # 块名 → 哪些轴是块内周期（度量装配要传下去）
    for zone in topology.zones:
        in_block = tuple(face_of[(zone.name, AXIS_NAMES[a] + "-")].kind == PERIODIC_FACE
                         for a in range(3))
        periodic_axis[zone.name] = in_block
        padded = {key: pad_coords(value, periodic=in_block, lengths=whole)
                  for key, value in zone.coords.items()}
        # 块内周期轴：坐标鬼层做节点式周期延拓（跳过重复的首末点、加减周期向量），跨缝坐标才
        # 连续，周期面才能改用中心差分。接口面的坐标覆盖在下面按交换表做，不受影响。
        coords[zone.name] = (shift_periodic_coords(padded, periodic=in_block)
                             if any(in_block) else padded)
    for table in tables:
        it = table.interface
        for key in COORD_KEYS:
            coords[it.zone][key][tuple(table.slots)] = (
                coords[it.donor_zone][key][tuple(table.sources)])

    # 数字滤波的湍流入口：选了 digital_filter 才装；多块网格里只有
    # 入口块（恰好一块有 i− 入口）带 digital，别的块照旧。没选时两个都是 None，装配的其余
    # 部分和以前完全一样。放在算度量以前：入口鬼胞层序的检查（退化列、交出去的场）比网格
    # 检查更具体，先报它。
    digital, digital_zone = (
        _digital_inlet(args, topology, inlets, rows, coords, params, zone_devices=zone_devices)
        if getattr(args, "boundary_inflow", None) == "digital_filter"
        else (None, None))

    metrics = {}
    for number, zone in enumerate(topology.zones):
        zone_device = None if block_devices is None else block_devices[number]
        flags = tuple(0 if face.kind == INTERFACE else 1
                      for axis in range(3) for face in sides(zone.name, axis))
        # 块内周期轴要传下去：度量鬼层在周期轴上取对侧内区（不是复制本侧边界点）。
        # 不传的话 compute_metrics_from_coords 吃缺省 (True, False, True)，对任意拓扑都不可靠。
        in_block = periodic_axis[zone.name]
        with nullcontext() if zone_device is None else jax.default_device(zone_device):
            computed = compute_metrics_from_coords(
                coords[zone.name], (1.0, 1.0, 1.0), 6,
                side_flags=(flags[0:2], flags[2:4], flags[4:6]),
                periodic=in_block,
                # 坐标鬼层已做节点式周期延拓，块内周期轴的边界带改走中心差分（缝旁 4 层六阶）。
                periodic_central=any(in_block),
                where=f"block {zone.name!r}")
        metrics[zone.name] = {key: np.array(value) for key, value in computed.items()}
    for table in tables:
        for key in METRIC_KEYS:
            metrics[table.interface.zone][key][tuple(table.slots)] = (
                metrics[table.interface.donor_zone][key][tuple(table.sources)])

    blocks = []
    for number, zone in enumerate(topology.zones):
        block_device = None if block_devices is None else block_devices[number]
        block_stream = (stream_default if block_device is None
                        else jax.device_put(stream_host, block_device))
        grid = Grid(*zone.vertex_size, nvars=_zone_nvars(zone),
                turbulence=_zone_model(zone))
        faces = []
        for side in SIDES:
            face = face_of[(zone.name, side)]
            if face.kind == PHYSICAL:
                faces.append(face_boundary(
                    side, bc_kind(face.bc_type),
                    f"CGNS {face.bc_type} {list(face.sources)}"))
            elif face.kind == PERIODIC_FACE:
                faces.append(face_boundary(side, PERIODIC, "in-block periodic"))
        faces = external_flow_faces(
            tuple(faces), args.boundary_wall_temperature,
            bool(getattr(args, "boundary_farfield_band", False)))
        inlet = rows.get(zone.name)
        if block_device is None:
            execution = boundary.build_block_execution(
                grid, faces, inflow=None if inlet is None else inlet.reshape(5, 1, grid.nj),
                farfield=block_stream, phys=params,
                digital=digital if zone.name == digital_zone else None)
        else:
            # 执行器里提前建的 jnp 常量（远场等）也落在本块的设备上
            with jax.default_device(block_device):
                execution = boundary.build_block_execution(
                    grid, faces, inflow=None if inlet is None else inlet.reshape(5, 1, grid.nj),
                    farfield=block_stream, phys=params,
                    digital=digital if zone.name == digital_zone else None)
        if block_device is not None and execution.digital is not None:
            # 数字滤波入口的均值剖面跟着入口块走，避免闭包常量留在 0 号卡上
            execution = replace(execution, digital=replace(
                execution.digital, mean=jax.device_put(execution.digital.mean, block_device)))
        # 初场：5 个 Euler 分量取来流；带输运方程的模型再补第 6/7 行（SA 的
        # ρν̃、SST 的 ρk/ρω）。不补的话那几行是 0，SST 的 mu_t = ρk/ω 恒为 0、
        # 输运方程从零起步，与内置网格（cases._pad_transport）的口径不一致。
        if block_device is None:
            initial = _pad_block_transport(grid, block_stream, params,
                                           coords.get(zone.name))
        else:
            # 初场直接落在本块的设备上，不在默认设备上再留一份
            with jax.default_device(block_device):
                initial = _pad_block_transport(grid, block_stream, params,
                                               coords.get(zone.name))
        blocks.append(Block(
            name=zone.name, grid=grid, dxs=(1.0, 1.0, 1.0), axes=(0, 1, 2),
            coords=MappingProxyType(coords[zone.name]),
            metrics=MappingProxyType(metrics[zone.name]), faces=faces,
            execution=execution, cons0=initial,
            window=windows[number] if windows else None, prepare=bool(faces),
            # 只有一块时按守恒量的精度累加黏性散度（单块一直是这样）；多块按 Ev 的精度
            viscous_dtype=initial.dtype if len(topology.zones) == 1 else None,
            device=block_device))
    return BlockSet(blocks=tuple(blocks), tables=tables, gamma=params.gamma,
                    theta_tables=_interface_tables(topology, np.array([1]), "theta table"),
                    parallel_info=parallel_info)


def _face_kinds(topology, name) -> dict:
    """六面的边条 {面: 类别}：物理面按边条、块内周期面记 periodic、接口面记 interface。

    接口面旁边的鬼胞由交换写，给边界函数的 ``info.faces`` 里记出来，改它不生效。
    """
    kinds = {}
    for side in SIDES:
        face = topology.faces[(name, side)]
        if face.kind == PHYSICAL:
            kinds[side] = bc_kind(face.bc_type)
        elif face.kind == PERIODIC_FACE:
            kinds[side] = PERIODIC
        else:
            kinds[side] = INTERFACE
    return kinds


def _window_kji(window):
    """等价整块的窗口从旁记的 (i, j, k) 序转成 ``MeshInfo`` 的 (k, j, i) 序；None 原样过。"""
    if window is None:
        return None
    (i0, j0, k0), (i1, j1, k1) = window
    return ((k0, k1), (j0, j1), (i0, i1))


def single_info(grid, coords, faces) -> MeshInfo:
    """给单块造 ``MeshInfo``：六侧的边条、内区坐标（内置网格没有坐标，``coords`` 是 ``None``）、
    整块的窗口。库交出去的 ``case.info``（:func:`runner.prepare`）和挂回调用的
    （``_block_info``）是同一个。"""
    return MeshInfo(grid, coords, tuple(faces),
                    position=_window_kji(((0, 0, 0), (grid.ni, grid.nj, grid.nk))))


def single_zone_info(topology) -> MeshInfo:
    """只有一块的 CGNS 网格给库的 ``case.info``（:func:`runner.prepare`）：那一块的六面边条、
    内区坐标、整块的窗口。用拓扑里的边条造，不用先算度量、不重读网格。"""
    [zone] = topology.zones
    kinds = _face_kinds(topology, zone.name)
    return single_info(Grid(*zone.vertex_size, nvars=_zone_nvars(zone),
                            turbulence=_zone_model(zone)), zone.coords,
                       [SimpleNamespace(side=side, kind=kind) for side, kind in kinds.items()])


def attach_source(built: BlockSet, source) -> BlockSet:
    """把库的 ``source=`` 装到只有一块的块集上：加在无粘和黏性之后（和内置网格的那一块一样）。
    多块的网格不收源项，由调用方先拒。"""
    [block] = built.blocks
    return replace(built, blocks=(replace(block, sources=block.sources + (source,)),), kernels={})


def _block_info(topology, block) -> MeshInfo:
    """按块构造 ``MeshInfo``：六面的边条（接口面记 ``interface``）、内区坐标、等价整块
    窗口。库的边界函数（:func:`attach_boundaries`）和特殊边界脚本共用。

    ``topology`` 给出时是多块：边条取自拓扑，窗口取自旁记（没记位置时是 ``None``），坐标取
    含鬼胞的 ``block.coords`` 的内区。``topology`` 是 ``None`` 时是单块（一块、没有接口）：
    边条取自块自己的 ``faces``，坐标本来就是内区的，窗口是整块（:func:`single_info`）。"""
    if topology is None:
        return single_info(block.grid, block.coords, block.faces)
    faces = tuple(SimpleNamespace(side=side, kind=kind)
                  for side, kind in _face_kinds(topology, block.name).items())
    inner = tuple(slice(LAP, LAP + n)
                  for n in (block.grid.nk, block.grid.nj, block.grid.ni))
    return MeshInfo(block.grid, {key: value[inner] for key, value in block.coords.items()},
                    faces, position=_window_kji(block.window))


def _rights(topology, block, info):
    """本块物理面的读写窗口：布尔掩码，形状同 ``q`` 的空间维。

    窗口 = 本块 ``faces``（物理面和块内周期面）上边界点一层 + 外面的鬼胞。普通切口
    的高侧那块（切口是它的 "-" 接口面，它在等价整块里靠后）多裁一层：切口层不在
    窗口里。切口层上每个点两块各存一份，归低侧那块管（统一写入者
    定）；高侧那份由程序按 :func:`build_sync_tables` 的表同步过来，回调在高侧改切口
    层等于没改。``topology`` 是 ``None``（单块，没有切口）时只有前两层。
    """
    shape = tuple(n + 2 * LAP for n in (block.grid.nk, block.grid.nj, block.grid.ni))
    mask = np.zeros(shape, dtype=bool)
    for face in block.faces:
        mask[info.edge(face.side)] = True
        mask[info.ghosts(face.side)] = True
    if topology is None:
        return mask
    for side in SIDES:
        face = topology.faces[(block.name, side)]
        if (face.kind == INTERFACE and side.endswith("-")
                and any(segment.kind == CUT for segment in face.interfaces)):
            mask[info.edge(side)] = False
    return mask


def _merge(q_new, q_old, mask):
    """只有掩码里的改动生效：掩码外一律还原成 ``q_old``。

    权限的落实（KTD3）：边界函数改了接口槽、切口层（高侧那块）或别的窗口外的东西，
    合并时被丢弃——不用每次子步做设备到主机的比较，改了等于没改。
    """
    return jnp.where(mask[None], q_new, q_old)


def _attach(built: BlockSet, topology: Topology, callbacks) -> BlockSet:
    """把逐块的回调装进各自的执行器，配上普通切口层的同步表（``topology`` 是 ``None`` 的
    单块没有切口，也就没有同步表）。

    缓存换成空的：挂了回调的块集是另一套块，不能和原来的共用编好的求解函数（编译
    缓存按参考尺度和格式等取键，不看回调）。
    """
    blocks = tuple(replace(block, execution=replace(block.execution, callback=callback))
                   for block, callback in zip(built.blocks, callbacks))
    return replace(built, blocks=blocks,
                   sync_tables=() if topology is None else build_sync_tables(topology, blocks),
                   kernels={})


def _checked_callback(callback, what):
    """给回调包一层：返回的形状必须和 ``q`` 相同——能广播的形状（比如整块只有一个值）在这里
    就拦下，不让它借合并时 ``jnp.where`` 的广播写成一整片；dtype 归到 ``q`` 的，不让回调把状态
    的精度提上去。``what`` 是报错里对这个回调的说法。形状不对在第一次取步、右端项预热时报
    ``SetupError``，外面套着 ``RuntimeExecutionError``。库的边界函数和特殊边界脚本共用这一段。
    """
    def call(q, info):
        out = callback(q, info)
        if getattr(out, "shape", None) != q.shape:
            raise SetupError(f"{what} did not return an array of the same shape {q.shape} as q, "
                             f"got {getattr(out, 'shape', out)!r}")
        return jnp.asarray(out, dtype=q.dtype)

    return call


def attach_boundaries(built: BlockSet, topology, boundary) -> BlockSet:
    """把库的边界函数装进每块：每块一次 ``boundary(q, info)``，返回后只保留物理面窗口
    里的改动。

    窗口见 :func:`_rights`。``info`` 是按块构造的 :class:`boundary.MeshInfo`（六面的
    边条里接口面记 ``interface``，``position`` 是等价整块里的窗口）。返回值和特殊边界脚本
    一样查：形状必须和 ``q`` 相同，dtype 归到 ``q`` 的（:func:`_checked_callback`）。要在
    ``compile_blocks`` 之前调用：执行器带着回调编译进求解函数。``topology`` 给出时是
    多块；``None`` 是单块（:func:`build_single` 装出来的一块、没有接口），单块的 ``info``
    是整块的窗口，写权是它六个面的边界点和外侧鬼胞——单块和多块走同一段、权限相同
    。
    """
    callbacks = []
    for block in built.blocks:
        info = _block_info(topology, block)
        mask = _rights(topology, block, info)
        if block.device is not None:
            mask = jax.device_put(mask, block.device)
        checked = _checked_callback(boundary, f"the library boundary function on block {block.name}")
        callbacks.append(lambda q, _info=info, _mask=mask, _call=checked: _merge(_call(q, _info), q, _mask))
    return _attach(built, topology, callbacks)


def attach_script_boundaries(built: BlockSet, topology, args) -> BlockSet:
    """把配置的特殊边界脚本装进每块：``build_special_boundary(case)`` 拿到
    ``{"blocks": {"iblk0": 网格信息, "iblk1": 网格信息, …}, "params": 物性}``——块按顺序编号，
    和库交出的流场一个编法；返回对象的 ``bc_apply(q, info)`` 每块每
    子步调用一次，权限和库的边界函数相同。``name`` 可给可不给；还声明了非空的 ``faces`` 就报
    迁移错——面类型、执行器和差分带由网格和算例决定，脚本只给边界状态。

    ``bc_apply`` 要能以两个位置参数调用：单参的 ``bc_apply(q)``拒绝，
    拿不到 ``info`` 就分不清块。没有物理面的块 ``faces`` 为空，``solve_step`` 不调它的
    ``prepare``，回调自然一次也不跑。加载、文件名校验、错误包装是 ``init.load_script`` /
    ``init.call_script``。要在 ``compile_blocks`` 之前调用。``topology`` 是 ``None`` 时是单块
    （:func:`init.attach_specificboundary` 从这儿走），写权和多块一样。
    """
    from .init import call_script, load_script       # 运行期导入：init 不依赖本模块
    name = getattr(args, "specificboundary", None)
    infos = [_block_info(topology, block) for block in built.blocks]
    special = call_script(load_script(args),
                          {"blocks": {f"iblk{index}": info for index, info in enumerate(infos)},
                           "params": physical_params(args)}, args)
    apply_one = special.bc_apply
    if getattr(special, "faces", ()):
        raise SetupError(runtime_config.blame(
            getattr(args, "config_sources", None), "specificboundary",
            f"the special boundary script {name} still declares faces; faces have left the script "
            "contract, the mesh and the case decide the six sides: remove faces from what "
            "build_special_boundary returns"))
    needs_info = SetupError(
        "a special boundary script must define bc_apply(q, info): q is the conserved variables of "
        "this block, info is the mesh information of this block (the single-argument form "
        "bc_apply(q) is no longer accepted)")
    try:
        signature = inspect.signature(apply_one)
    except (TypeError, ValueError):
        signature = None                          # 看不出签名的，按双参放行
    if signature is not None:
        try:
            signature.bind(None, None)            # 能以两个位置参数调用
        except TypeError:
            raise needs_info from None

    callbacks = []
    for block, info in zip(built.blocks, infos):
        mask = _rights(topology, block, info)
        if block.device is not None:
            mask = jax.device_put(mask, block.device)
        call = _checked_callback(apply_one,
                                 f"bc_apply of special boundary script {name} on block {block.name}")
        callbacks.append(lambda q, _call=call, _info=info, _mask=mask: _merge(_call(q, _info), q, _mask))
    return _attach(built, topology, callbacks)


# 当前算例的湍流模型名，由 :func:`set_turbulence_model` 在装配块集以前设置。
# CGNS 的 ``CgnsZoneMeta`` 只带网格元数据（没有湍流配置字段），所以模型名走这个
# 模块级开关，而不是从 zone 上取。
_TURBULENCE_MODEL = None


def set_turbulence_model(model):
    """设置当前算例的湍流模型；``runner`` 在装配块集以前调用。"""
    global _TURBULENCE_MODEL
    _TURBULENCE_MODEL = model


def _pad_block_transport(grid, stream, params, coords=None):
    """CGNS 一块的初场：5 个 Euler 分量取来流 ``stream``，再按模型补运输行。

    内置网格的同类逻辑在 ``cases._pad_transport``，两处口径必须一致（同一份手册
    描述）：SA 的 ρν̃ = ρ*(5*mu)、SST 的 ρk = ρ*(10*Kt_Inf)、ρω = ρ*Wt_Inf、
    运输行只写内区，鬼层留 0。
    """
    # grid.inner() 带变量轴（全部分量），stream 只有 5 个分量，所以只写前 5 行。
    # 直接 set(stream.reshape(5,1,1,1)) 在 nvars>5 时会广播失败：
    # "Incompatible types for broadcasting: float64[5,1,1,1] vs float64[6,4,5,6]"。
    inner5 = (slice(0, 5),) + grid.inner()[1:]
    # 初场按 FP32 分配：x64 开着时 grid.alloc() 缺省给 float64，整块 5 行就是一份 FP64 全场
    # （10.14M 点 540 MiB）常驻在设备上，而推进一开始就把它舍到 FP32（runner._put_state）。
    # 先舍到 FP32 与原来"float64 建好再舍"逐位相同（舍入逐元素），显存省一半。
    initial = grid.alloc(dtype=jnp.float32).at[inner5].set(stream.reshape(5, 1, 1, 1))
    if grid.nvars <= 5:
        return initial
    from . import turbulentModel
    model = getattr(grid, "turbulence", None)
    inner = grid.inner()[1:]
    rho = float(stream[0])          # 来流密度（标量，内区处处相同）

    def row(values):
        """把标量或内区形状的场写成 (1, ...) 的一行，**鬼层按 edge 延拓**。

        与 ``cases._pad_transport`` 同口径：入口面 i- 是 INFLOW（HALO_KEEP），
        鬼层留 0 会让 CD6 跨落差差分放大 7 个量级。
        """
        shape = (grid.nk, grid.nj, grid.ni)
        field = jnp.broadcast_to(jnp.asarray(values, dtype=initial.dtype), shape)
        return turbulentModel.edge_padded_row(field, grid, dtype=initial.dtype)

    # initial 是 grid.alloc()，已经是 nvars 行；运输行从这里追加，所以只取前 5 行。
    # 初场量走 turbulentModel 的模块级配置（physics.sst_tu / sst_nu_ratio /
    # sa_nu_ratio），与 cases._pad_transport 同一套访问器，两处口径一致。
    rows = [initial[:5]]
    if model == "sst":
        # 与 cases._pad_transport 同口径：k = 1.5*Tu^2，omega 用同一个 k 反推。
        rows.append(row(rho * turbulentModel.sst_initial_k_field()))
    else:
        rows.append(row(rho * turbulentModel.sa_freestream_nu_tilde(
            params, ratio=turbulentModel.sa_initial_ratio())))
    if grid.nvars >= 7:
        # SST 的 rho*omega 初场取来流值。
        #
        # 试过给壁面渐近（omega_wall = 60*mu/(rho*beta1*dw^2)，实测近壁 3.5e3），
        # 结果更糟：SST 的 omega 方程破坏项 -rho*beta*omega^2 在大 omega 下给出
        # qw = -1.05e6，要求 dt < 1e-8 才能推进。
        #
        # 正确的做法是**从温和的初值起步、让方程自己长到壁面值**：壁面 omega
        # 的渐近由 sst_callback 写在鬼层上（2*omega_wall - 内点），sst_rhs
        # 在壁面层整层不推进，近壁的 omega 由方程在推进中建立。
        #
        # 来流值按 mu_t/mu = R 反推（omega_inf = k_inf/(nu_inf*R)）；固定的
        # Wt_Inf=1e-2 在 1/Re 口径下会让 mu_t/mu 到 2500，所以不用。
        rows.append(row(rho * turbulentModel.sst_initial_omega(params)))
    return jnp.concatenate(rows, axis=0)




def _zone_model(zone):
    """该 zone 的湍流模型名：zone 上带就用它，否则用模块级开关。"""
    return getattr(zone, "turbulence", None) or _TURBULENCE_MODEL or None


def _zone_nvars(zone):
    """该 zone 的守恒量个数（层流 5，SA 6，SST 7）。"""
    model = _zone_model(zone)
    if not model:
        return NVARS
    from . import turbulentModel
    return turbulentModel.n_vars(model)


def _device_key(device) -> tuple | None:
    """设备缓存键；None 表示单设备路径。"""
    return None if device is None else (device.platform, device.id)


def _to_device(value, dtype, device):
    """把主机或默认设备上的数组按 dtype 放到块自己的设备上。"""
    if device is None:
        return jnp.asarray(value, dtype=dtype)
    if isinstance(value, np.ndarray):
        return jax.device_put(np.ascontiguousarray(value, dtype=np.dtype(dtype)), device)
    with jax.default_device(device):
        array = jnp.asarray(value, dtype=dtype)
    if isinstance(array, jax.Array) and array.devices() == {device}:
        return array
    return jax.device_put(array, device)


def _put_state(value, device):
    """把一块的守恒量放到块设备上并确保 FP32；device=None 时沿用默认设备路径。"""
    if device is None:
        return jnp.asarray(value, dtype=jnp.float32)
    if isinstance(value, jax.Array) and value.dtype == jnp.float32 and value.devices() == {device}:
        return value
    if isinstance(value, np.ndarray):
        return jax.device_put(np.ascontiguousarray(value, dtype=np.float32), device)
    with jax.default_device(device):
        array = jnp.asarray(value, dtype=jnp.float32)
    if isinstance(array, jax.Array) and array.devices() == {device}:
        return array
    return jax.device_put(array, device)


def _device_metrics(built: BlockSet, block: Block) -> dict:
    """一块的设备上的度量：10 个 METRIC_KEYS 数组，第一次用时建，此后共用同一份。

    主机上的 ``block.metrics`` 不动（CFL 报告、诊断和别处还要用）；这里用 ``jnp.asarray``
    放一份到设备上（dtype 跟第一次编译时的精度，和闭包常量当时的转换一致，所以按精度分
    开存）。它们当无粘、黏性通量、散度内层 jit 的**参数**传（不能留在闭包里当常量：JAX
    对闭包常量不做跨函数的去重，设备数组也一样，整步的 jit 会一份一份地抬），多块在宿主
    端逐段调时按引用传，不上传。
    """
    device = getattr(block, "device", None)
    key = (block.name, config.precision_name(), config.geometry_fp64(), _device_key(device))
    cached = built.device.get(key)
    if cached is None:
        dtype = jnp.float64 if config.geometry_fp64() else jnp.float32
        cached = built.device[key] = {
            "m": {name: _to_device(block.metrics[name], dtype, device) for name in METRIC_KEYS}}
    return cached["m"]


def _device_area(built: BlockSet, block: Block) -> tuple:
    """一块的九个面积系数 ``Ajac × 余子式``：沿用主机上 NumPy 的乘法、dtype 和舍入（和
    ``viscous.viscous_fluxes`` 不给 ``area`` 时现乘的同一批数，逐位相同），乘完放到设备上，
    和度量一起当内层 jit 的参数传。不在显卡上现乘。组的顺序同 ``viscous`` 里的 ``ak`` 表：k/i/s 三个计算方向，每组是 x、y、z
    三个分量，顺序和 :func:`viscous.viscous_fluxes` 的 ``area`` 参数一致。第一次用时建。
    """
    device = getattr(block, "device", None)
    key = (block.name, config.precision_name(), config.geometry_fp64(), _device_key(device))
    cached = built.device.get(key)
    if cached is None:
        _device_metrics(built, block)
        cached = built.device[key]
    if "a" not in cached:
        aj = block.metrics["Ajac"]
        cofactors = (("Akx", "Aky", "Akz"), ("Aix", "Aiy", "Aiz"), ("Asx", "Asy", "Asz"))
        dtype = jnp.float64 if config.geometry_fp64() else jnp.float32
        cached["a"] = tuple(tuple(_to_device(aj * block.metrics[name], dtype, device)
                                   for name in keys)
                             for keys in cofactors)
    return cached["a"]
