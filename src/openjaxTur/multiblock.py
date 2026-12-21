"""Multi-block topology, assembly, exchange and orchestration.

``enter`` is the entry for CGNS meshes (one zone or several): it runs the release
checks before reading coordinates, reads the requested zones, validates them with
``build_topology`` and prints the interface report.

``build_topology`` 把读进来的全部 zone 变成一个校验过的 :class:`Topology`。
校验按固定的顺序做，前一步有问题就不进入下一步：

1. 连接：逐条按文件顺序查 ``Transform``、所在侧面、范围、切向增量、倒写；再把
   两条互逆的方向记录配成接口对，查几何；
2. 边条：必须是落在某个侧面上的面片，类型在可执行子集内；
3. 覆盖表：每个面元恰好被一个来源覆盖，带面积的重叠和缺口都报错；
4. 面的归类：物理面、接口面、块内周期面，混着的报错；
5. 尺寸：物理面和块内周期面所在的轴至少 7 个顶点，普通切口的供体在法向至少 5 个。

``build_blocks`` 把拓扑变成可计算的块：先按交换表把接口旁的坐标换成供体的，
再算度量（普通切口一侧走中心模板，并把切口旁四层换成供体的内区度量），最后
取出物理面和块内周期面，交给 ``boundary.build_block_execution``。

``solve_step`` advances one whole step: in each RK stage every block prepares its state,
all blocks synchronously exchange conservative ghost cells, each block computes the
inviscid RHS, and with viscosity on also computes the viscous fluxes ``Ev``, exchanges
them once across all blocks, differentiates the exchanged ``Ev`` and adds the result;
then sources are added and the stage state is combined. A single-zone mesh runs the
same function wrapped in one jit by :func:`whole_step`.
The time loop (stopping, truncation, display/save cadence) is in :mod:`advance`,
startup (assembly, callbacks, restart, warm-up) in :mod:`runner`; this module only
handles topology, assembly, exchange and the whole step. Checkpoints are written every
save step with one array per block plus a block list.

``DplurKernels`` 封装可选的 DPLUR/DP2M 隐式推进：单块用 ``whole_step_dplur`` 把整步编成一个
jit（``lax.while_loop`` 跑内迭代、``lax.fori_loop`` 跑松弛），多块用 ``dplur_step`` 在宿主端
逐块调度；数学核在 :mod:`solver`，δU 只有 1 层鬼胞、跨块只交换这一层。
"""

from __future__ import annotations

import inspect
import json
import numbers
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from . import boundary, config, device_assign, digitalfilter, inflow, mesh, runtime_config
from .axes import AXIS_NAMES, SIDES, side_axis
from .boundary import (HALO_COPY, HALO_PERIODIC, LAP, NVARS, PERIODIC, WALL,
                       MeshInfo, face_halo_mode)
from .cases import (check_inlet_profile, external_flow_faces, free_stream,
                    inlet_profile, physical_params)
from .errors import SetupError
from .fields import INFLOW, Grid
from .mesh import (COORD_KEYS, METRIC_KEYS, CgnsError, CgnsZone, bc_kind, check_extent,
                   compute_metrics_from_coords, face_axes, face_boundary, pad_coords,
                   shift_periodic_coords, side_of_face)
from .schemes import HYBRID_SCHEME, HYBRID_THETAS, theta_with_ghost_layer
from .solver import (dplur_error, dplur_pack, dplur_pad_delta, dplur_relax, dplur_relax_transport,
                     dplur_residual, dplur_transport_pack, dplur_zero_fixed_inner,
                     hybrid_theta_inner, inviscid_rhs, rk3_q1,
                     rk3_q1_exact, rk3_q1_pair, rk3_q1_pair_hi, rk3_q2, rk3_q2_exact,
                     rk3_q2_pair, rk3_q2_pair_hi, rk3_q3, rk3_q3_exact, rk3_q3_pair,
                     scales_from_sizes)
from .viscous import viscous_divergence, viscous_fluxes

CUT, SELF = "cut", "self"             # 接口的类别：块间的普通切口、块内自连接（周期）
PHYSICAL, INTERFACE, PERIODIC_FACE = "physical", "interface", "periodic"   # 面的归类
GEOMETRY_RTOL = 1e-6        # 几何容差：两侧坐标最大绝对值（不小于 1）的相对值
GEOMETRY_ATOL = 1e-12       # 几何容差的下限
MIN_FACE_VERTICES = 7       # 物理面、块内周期面所在的轴：度量的单侧带
MIN_DONOR_VERTICES = 5      # 普通切口的供体在法向
MAX_VERTICES = 2**31 - 1    # 旁记里全局顶点数的上限：CGNS 的下标范围是 32 位整数
CD_ORDER = {"CD6": 6, "CD8": 8}           # viscous derivative order; runtime_config.VIS_ORDERS lists names
# 无粘 RHS 与粘性通量是否融成一个 jit（rhs_flux_kernel）。默认关闭：实测（10.14M 单块、WENO7+CD6、
# two-float）融合内核的临时量比分开两段高，显存峰值 8440 -> 7637 MiB（-9.5%），14.59M 四块在默认
# BFC 下从 OOM 变为可跑；数值逐位一致、每步耗时相同。打开时改回 True。
_FUSED_RHS = False


@dataclass(frozen=True)
class Interface:
    """一个接口对：接收块的一个侧面接供体的一个侧面。

    由两条互逆的方向记录合计而成，``names`` 是这两条记录的原名
    （``zone 名 / 连接名``）。范围是 0-based 的有向闭区间，保留文件里的书写方向。
    ``max_gap`` 是两侧对应顶点的最大坐标差，``tolerance`` 是它的几何容差。块内
    自连接也用这个类表示，类别是 ``SELF``，不进接口对的计数。
    """

    kind: str
    zone: str
    side: str
    donor_zone: str
    donor_side: str
    point_range: tuple
    point_range_donor: tuple
    names: tuple[str, str]
    points: int
    max_gap: float
    tolerance: float


@dataclass(frozen=True)
class FaceInfo:
    """一个块的一个侧面：归类、边条的类型与来源、落在它上面的接口段。"""

    zone: str
    side: str
    kind: str                         # PHYSICAL / INTERFACE / PERIODIC_FACE
    bc_type: str | None = None        # 物理面的 BCType；块内周期面是边条的类型或 None
    sources: tuple[str, ...] = ()     # 边条 patch 的名字，或块内自连接两条记录的原名
    interfaces: tuple[Interface, ...] = ()


@dataclass(frozen=True)
class Topology:
    """校验过的多块拓扑。"""

    zones: tuple[CgnsZone, ...]
    interfaces: tuple[Interface, ...]      # 跨块的接口对，按第一条记录在文件里的顺序
    faces: dict[tuple[str, str], FaceInfo]  # (zone 名, 侧面) → 面的信息
    report: str


def _record(zone: CgnsZone, conn) -> str:
    """方向记录的原名 ``zone 名 / 连接名``；名字里的连续空格原样保留。"""
    return f"{zone.name} / {conn.name}"


def _bc_side(zone: CgnsZone, bc):
    """边条 patch 落在哪个侧面；不是面片或不在表面上返回 None。"""
    axes = face_axes(*bc.point_range)
    if axes is None:
        return None
    return side_of_face(axes[0], bc.point_range[0], zone.vertex_size)


def _covers_whole_face(tangential, lo, hi, vertex) -> bool:
    """面片是否铺满这个侧面（不管书写的方向）。"""
    return all(min(lo[a], hi[a]) == 0 and max(lo[a], hi[a]) == vertex[a] - 1
               for a in tangential)


def _points(rng) -> int:
    """面片上的顶点数，不管范围是怎么写的方向。"""
    lo, hi = rng
    return ((abs(hi[0] - lo[0]) + 1) * (abs(hi[1] - lo[1]) + 1)
            * (abs(hi[2] - lo[2]) + 1))


def _span(rng) -> tuple:
    """范围不计书写方向：((各轴的最小下标), (各轴的最大下标))。"""
    return (tuple(map(min, rng[0], rng[1])), tuple(map(max, rng[0], rng[1])))


def _patch(coords, rng) -> np.ndarray:
    """按有向范围取出面片上的坐标点，形状 (点数, 3)，点的顺序沿有向范围。"""
    lo, hi = rng
    index = np.ix_(*[np.arange(lo[a], hi[a] + (1 if hi[a] >= lo[a] else -1),
                               1 if hi[a] >= lo[a] else -1) for a in (2, 1, 0)])
    return np.stack([np.asarray(coords[key])[index].reshape(-1)
                     for key in COORD_KEYS], axis=1)


def _check_record(zone: CgnsZone, conn, sizes: dict) -> tuple[str, str]:
    """校验一条方向记录，返回它落在接收块的哪个侧面、接供体的哪个侧面。"""
    tag = _record(zone, conn)
    if conn.transform != (1, 2, 3):
        raise CgnsError(
            f"{tag}: Transform={list(conn.transform)}; flips, axis swaps and zero components are "
            "not supported, only (1, 2, 3) is")
    donor = conn.donor_zone
    if donor not in sizes:
        raise CgnsError(
            f"{tag}: donor zone {donor!r} does not exist; the zones in the file are {list(sizes)}")
    lo, hi = conn.point_range
    dlo, dhi = conn.point_range_donor
    check_extent(lo, hi, zone.vertex_size, tag)     # 多块读取时读取器不查，留到这里
    recv = face_axes(lo, hi)
    if recv is None:
        raise CgnsError(
            f"{tag}: PointRange={lo}..{hi} is not a face patch; a connection must lie on one "
            "side face of the block")
    give = face_axes(dlo, dhi)
    check_extent(dlo, dhi, sizes[donor], tag)
    if give is None:
        raise CgnsError(f"{tag}: PointRangeDonor={dlo}..{dhi} is not a face patch")
    normal, *tangential = recv
    if give[0] != normal:
        raise CgnsError(
            f"{tag} lies on the {AXIS_NAMES[normal]} side face, but the donor range lies on the "
            f"{AXIS_NAMES[give[0]]} side face; axis swaps are not supported, only same-axis "
            "connections")
    side = side_of_face(normal, lo, zone.vertex_size)
    if side is None:
        raise CgnsError(f"{tag}: PointRange={lo}..{hi} is not on the surface of {zone.name}")
    donor_side = side_of_face(normal, dlo, sizes[donor])
    if donor_side is None:
        raise CgnsError(
            f"{tag}: PointRangeDonor={dlo}..{dhi} is not on the surface of donor {donor}")
    if side[-1] == donor_side[-1]:
        raise CgnsError(
            f"{tag} connects the {side} face of {zone.name} to the {donor_side} face of {donor}; "
            "only low side to high side or high side to low side")
    for axis in tangential:
        span, donor_span = hi[axis] - lo[axis], dhi[axis] - dlo[axis]
        if abs(span) != abs(donor_span):
            raise CgnsError(
                f"{tag} receives {abs(span) + 1} points and the donor gives {abs(donor_span) + 1} "
                f"points along {AXIS_NAMES[axis]}; the point counts of the two tangential axes "
                "must be assigned the same way")
        if span != donor_span:
            raise CgnsError(
                f"{tag} reverses only one side along {AXIS_NAMES[axis]} (receiving {span:+d}, "
                f"donor {donor_span:+d}); both sides must be reversed together")
    if donor == zone.name:
        if not (_covers_whole_face(tangential, lo, hi, zone.vertex_size)
                and _covers_whole_face(tangential, dlo, dhi, sizes[donor])):
            raise CgnsError(
                f"{tag} is a same-block self-connection but does not cover the two opposite "
                "whole faces; in-block periodicity only accepts self-connections of opposite "
                "whole faces")
    return side, donor_side


def _pair_interfaces(records, placed, by_name):
    """把方向记录配成接口对，查几何；返回 (跨块的接口对, 块内自连接对)。"""
    used = [False] * len(records)
    cross, in_block = [], []
    back = {}                  # (供体所在的块, 接回的块, 它落在的两个侧面) → 记录的下标
    for j, (other, c) in enumerate(records):
        back.setdefault((other.name, c.donor_zone, placed[j]), []).append(j)
    for index, (zone, conn) in enumerate(records):
        if used[index]:
            continue
        tag = _record(zone, conn)
        side, donor_side = placed[index]
        donor = by_name[conn.donor_zone]
        candidates = back.get((donor.name, zone.name, (donor_side, side)), [])
        if not candidates:
            raise CgnsError(
                f"{tag} has no inverse directed record in {donor.name}; there should be a record "
                f"from the {donor_side} face of {donor.name} back to the {side} face of "
                f"{zone.name}")
        # 两条记录各有“两侧一同倒写”的检查，所以只看范围覆盖哪些点，不看怎么写
        mutual = [j for j in candidates
                  if _span(records[j][1].point_range) == _span(conn.point_range_donor)
                  and _span(records[j][1].point_range_donor) == _span(conn.point_range)]
        if not mutual:
            other = records[candidates[0]][1]
            raise CgnsError(
                f"{tag} and {_record(donor, other)} are not inverse to each other: the donor "
                f"range of {tag} is {conn.point_range_donor}, but the range the other record "
                f"connects back with is {other.point_range}..{other.point_range_donor}")
        free = [j for j in mutual if not used[j]]
        if not free:
            raise CgnsError(
                f"{tag} and {_record(donor, records[mutual[0]][1])} describe the same interface "
                "twice")
        if len(free) > 1:
            raise CgnsError(
                f"{tag} has {len(free)} inverse directed records in {donor.name}: "
                f"{[_record(donor, records[j][1]) for j in free]}")
        partner = records[free[0]][1]
        used[index] = used[free[0]] = True
        names = (tag, _record(donor, partner))
        common = dict(zone=zone.name, side=side, donor_zone=donor.name,
                      donor_side=donor_side, point_range=conn.point_range,
                      point_range_donor=conn.point_range_donor, names=names,
                      points=_points(conn.point_range))
        if donor is zone:
            in_block.append(Interface(kind=SELF, max_gap=0.0,
                                      tolerance=0.0, **common))
            continue
        receiving = _patch(zone.coords, conn.point_range)
        giving = _patch(donor.coords, conn.point_range_donor)
        if not (np.isfinite(receiving).all() and np.isfinite(giving).all()):
            raise CgnsError(f"{tag}: the coordinates of the paired vertices on the two sides "
                            "contain non-finite values")
        scale = max(1.0, float(np.abs(receiving).max()),
                    float(np.abs(giving).max()))
        tolerance = max(GEOMETRY_ATOL, GEOMETRY_RTOL * scale)
        gap = float(np.abs(receiving - giving).max())    # 普通切口：两侧是同一批顶点
        if gap > tolerance:
            raise CgnsError(
                f"{tag}: the coordinates of the paired vertices on the two sides do not "
                f"coincide, max coordinate gap {gap:.3e} (tolerance {tolerance:.1e})")
        cross.append(Interface(kind=CUT, max_gap=gap, tolerance=tolerance, **common))
    return cross, in_block


def _check_periodic_origins(zones, in_block):
    """同一块的同一轴上，``BCSymmetryPolar`` 边条和自连接不能各占一面。"""
    for zone in zones:
        for axis, name in enumerate(AXIS_NAMES):
            origins = []
            for side in (name + "-", name + "+"):
                if any(it.zone == zone.name and it.side == side for it in in_block):
                    origins.append("conn")
                elif any(bc_kind(bc.bc_type) == PERIODIC and _bc_side(zone, bc) == side
                         for bc in zone.bcs):
                    origins.append("bc")
                else:
                    origins.append(None)
            if "bc" in origins and "conn" in origins:
                raise CgnsError(
                    f"{zone.name}: the two sides of the {name}-axis periodicity have different "
                    f"sources ({origins[0]}/{origins[1]}); BCSymmetryPolar must pair the + and - "
                    "whole faces on the same axis, not mixed with 1to1 self-connections")


def _collect_sources(zones, interfaces, in_block):
    """校验边条 patch，并列出每个面上的来源：边条、接口段、自连接。"""
    sources = {(zone.name, side): [] for zone in zones for side in SIDES}
    for zone in zones:
        for bc in zone.bcs:
            tag = f"{zone.name} / {bc.name}"
            lo, hi = bc.point_range
            axes = face_axes(lo, hi)
            if axes is None:
                raise CgnsError(
                    f"{tag}: PointRange={lo}..{hi} is not a face patch; a BC patch must lie on "
                    "one side face of the block")
            side = side_of_face(axes[0], lo, zone.vertex_size)
            if side is None:
                raise CgnsError(
                    f"{tag}: PointRange={lo}..{hi} is not on the surface of {zone.name}")
            if bc_kind(bc.bc_type) is None:
                raise CgnsError(f"{tag}: BCType={bc.bc_type!r} is not in the supported subset")
            sources[(zone.name, side)].append(("bc", bc))
    for it in interfaces + in_block:
        sources[(it.zone, it.side)].append((it.kind, it))
        sources[(it.donor_zone, it.donor_side)].append((it.kind, it))
    return sources


def _describe(item, zone_name) -> tuple[str, tuple]:
    """一个来源在报错里的说法，和它在这个面上的范围。"""
    kind, obj = item
    if kind == "bc":
        return f"BC patch {obj.name} ({obj.bc_type})", obj.point_range
    if kind == SELF:
        what = f"self-connection {obj.names[0]} <-> {obj.names[1]}"
    else:
        what = f"interface segment {obj.names[0]} <-> {obj.names[1]}"
    here = obj.zone == zone_name
    return what, (obj.point_range if here else obj.point_range_donor)


def _check_coverage(zone: CgnsZone, side: str, items):
    """每个面元恰好被一个来源覆盖；带面积的重叠和缺口都报错。"""
    normal = side_axis(side)
    first, second = [axis for axis in range(3) if axis != normal]
    vertex = zone.vertex_size
    owner = np.full((vertex[second] - 1, vertex[first] - 1), -1, dtype=np.int64)
    for number, item in enumerate(items):
        what, (lo, hi) = _describe(item, zone.name)
        cells = (slice(min(lo[second], hi[second]), max(lo[second], hi[second])),
                 slice(min(lo[first], hi[first]), max(lo[first], hi[first])))
        if np.any(owner[cells] >= 0):
            old_what, (old_lo, old_hi) = _describe(
                items[int(owner[cells][owner[cells] >= 0][0])], zone.name)
            raise CgnsError(
                f"{zone.name} {side} face: overlapping face cells: {what} ({lo}..{hi}) and "
                f"{old_what} ({old_lo}..{old_hi}) cover the same face cells")
        owner[cells] = number
    if np.any(owner < 0):
        missing = owner < 0
        rows = np.where(missing.any(axis=1))[0]
        cols = np.where(missing.any(axis=0))[0]
        raise CgnsError(
            f"{zone.name} {side} face has a gap: {int(missing.sum())} face cells are covered by "
            f"no BC patch or connection (0-based vertex range {AXIS_NAMES[first]}={cols[0]}.."
            f"{cols[-1] + 1}, {AXIS_NAMES[second]}={rows[0]}..{rows[-1] + 1})")


def _classify(zone_name, side, items) -> FaceInfo:
    """给一个面归类：全是边条是物理面，全是接口段是接口面，自连接是块内周期面。"""
    where = f"{zone_name} {side} face"
    bcs = [obj for kind, obj in items if kind == "bc"]
    segments = [obj for kind, obj in items if kind != "bc"]
    if bcs and segments:
        raise CgnsError(
            f"{where}: BC patches and interface segments coexist (BC patches "
            f"{[b.name for b in bcs]}, interfaces {[s.names[0] for s in segments]}); a face must "
            "be all physical BC patches or all interfaces")
    if bcs:
        if len({bc.bc_type for bc in bcs}) > 1:
            raise CgnsError(
                f"{where}: BC patches of different kinds ("
                f"{[f'{bc.bc_type} {bc.name}' for bc in bcs]}); "
                "the BC patches on one face must all be of the same kind")
        return FaceInfo(zone_name, side, PHYSICAL, bc_type=bcs[0].bc_type,
                        sources=tuple(bc.name for bc in bcs))
    if segments[0].kind == SELF:
        return FaceInfo(zone_name, side, PERIODIC_FACE, sources=segments[0].names)
    return FaceInfo(zone_name, side, INTERFACE, interfaces=tuple(segments))


def _is_polar(face: FaceInfo) -> bool:
    """面是不是由 ``BCSymmetryPolar`` 边条铺成的（已经归为块内周期面的也算）。

    自连接铺成的块内周期面没有边条类型，不算：它和 ``BCSymmetryPolar`` 不能各占一面。
    """
    return (face.bc_type is not None and bc_kind(face.bc_type) == PERIODIC
            and face.kind in (PHYSICAL, PERIODIC_FACE))


def _pair_polar_faces(faces):
    """``BCSymmetryPolar`` 的两个面必须同块同轴成对，成对后归为块内周期面。"""
    for (zone_name, side), face in list(faces.items()):
        if face.kind != PHYSICAL or not _is_polar(face):
            continue
        opposite = side[0] + ("+" if side[1] == "-" else "-")
        if not _is_polar(faces[(zone_name, opposite)]):
            raise CgnsError(
                f"the {side} face of {zone_name} is BCSymmetryPolar but the opposite {opposite} "
                "face is not; periodic BC patches must be paired on the same axis in the same "
                "block (periodicity must stay in the same block, periodic seams across blocks are "
                "not supported)")
        faces[(zone_name, side)] = replace(face, kind=PERIODIC_FACE)


def _check_sizes(faces, sizes):
    """按每个面实际用到的模板诊断块的尺寸。"""
    for (zone_name, side), face in faces.items():
        axis = side_axis(side)
        label = {PHYSICAL: "a physical face",
                 PERIODIC_FACE: "an in-block periodic face"}.get(face.kind)
        if label is not None:
            if sizes[zone_name][axis] < MIN_FACE_VERTICES:
                raise CgnsError(
                    f"the {side} face of {zone_name} is {label}, but the {AXIS_NAMES[axis]} "
                    f"direction has only {sizes[zone_name][axis]} vertices, at least "
                    f"{MIN_FACE_VERTICES} are needed")
            continue
        for it in face.interfaces:            # 普通切口：看供体在法向的顶点数
            donor = it.donor_zone if it.zone == zone_name else it.zone
            if sizes[donor][axis] < MIN_DONOR_VERTICES:
                raise CgnsError(
                    f"the {side} face of {zone_name} connects to {donor} via {it.names[0]}, but "
                    f"the donor has only {sizes[donor][axis]} vertices along {AXIS_NAMES[axis]}, "
                    f"at least {MIN_DONOR_VERTICES} are needed")


def _report(zones, interfaces, faces) -> str:
    """接口报告：接口对只数跨块的，块内周期另列。"""
    periodic = [(zone.name, name, faces[(zone.name, name + "-")])
                for zone in zones for name in AXIS_NAMES
                if faces[(zone.name, name + "-")].kind == PERIODIC_FACE]
    lines = [f"CGNS mesh: {len(zones)} zone{'' if len(zones) == 1 else 's'}; {len(interfaces)} interface pair(s) "
             f"(all plain cuts); {len(periodic)} in-block periodic axes"]
    for number, it in enumerate(interfaces, 1):
        line = (f"interface {number}: {it.names[0]} <-> {it.names[1]}; "
                f"{it.zone} {it.side} face <-> {it.donor_zone} {it.donor_side} face; "
                f"range {it.point_range[0]}..{it.point_range[1]} <-> "
                f"{it.point_range_donor[0]}..{it.point_range_donor[1]}; "
                f"{it.points} paired points")
        line += f"; plain cut; max coordinate gap {it.max_gap:.1e}"
        lines.append(line + f"; geometry tolerance {it.tolerance:.1e}")
    for zone_name, name, face in periodic:
        if face.bc_type is not None:          # 边条铺成的；自连接的没有 bc_type
            source = f"{face.bc_type} {list(face.sources)}"
        else:
            source = f"{face.sources[0]} <-> {face.sources[1]}"
        lines.append(f"in-block periodic: {zone_name} {name} axis ({source})")
    return "\n".join(lines)


def build_topology(zones) -> Topology:
    """校验全部 zone 的连接、边条、覆盖、面的归类和尺寸，返回拓扑。

    顺序见模块说明。任何一处不合要求都抛 ``CgnsError``，消息用原名指出错在
    哪个 zone 的哪条连接或边条上。
    """
    zones = tuple(zones)
    if not zones:
        raise CgnsError("the multi-block mesh has no zone")
    sizes = {}
    for zone in zones:
        if zone.name in sizes:
            raise CgnsError(
                f"zone name {zone.name!r} occurs more than once; donors are resolved by the "
                "original zone name, so names must be unique")
        sizes[zone.name] = zone.vertex_size
    by_name = {zone.name: zone for zone in zones}

    # 1. 连接：先逐条按文件顺序校验，再配对、查几何
    records = [(zone, conn) for zone in zones for conn in zone.connections]
    placed = [_check_record(zone, conn, sizes) for zone, conn in records]
    interfaces, in_block = _pair_interfaces(records, placed, by_name)
    _check_periodic_origins(zones, in_block)

    # 2. 边条
    sources = _collect_sources(zones, interfaces, in_block)

    # 3. 覆盖表
    for zone in zones:
        for side in SIDES:
            _check_coverage(zone, side, sources[(zone.name, side)])

    # 4. 面的归类
    faces = {key: _classify(*key, items) for key, items in sources.items()}
    _pair_polar_faces(faces)

    # 5. 尺寸
    _check_sizes(faces, sizes)

    return Topology(zones=zones, interfaces=tuple(interfaces), faces=faces,
                    report=_report(zones, interfaces, faces))


# ---- 块的装配：交换表、坐标、度量、面的子集、边界执行器 ----


@dataclass(frozen=True)
class Exchange:
    """一个接口段在一个方向上的交换表。

    ``slots`` 是接收块含鬼胞数组里的 (k, j, i) 下标，``sources`` 是供体块里对应
    的下标，都是 (3, 点数) 的整数数组。点按数组轴 (k, j, i) 的 C 序铺开，法向轴
    上排的是鬼层号。接收槽全在鬼胞，供体源全在内区，两者不相交，所以从一个快照
    里读、往另一个块里写，先后顺序无关。坐标、度量、守恒量、粘性通量 ``Ev`` 共用
    这一张表。

    ``yielded_slots`` / ``yielded_sources`` 是本段让给别的段的顶点：T 形共线处的一条
    棱，阶梯或角点上的一个点。本段本来会往这些槽里写的值取自这些源。运行时不写
    它们，只留给审计核对。
    """

    interface: Interface
    slots: np.ndarray
    sources: np.ndarray
    yielded_slots: np.ndarray
    yielded_sources: np.ndarray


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


def _vertex_owners(side: str, segments, vertex) -> list[np.ndarray]:
    """接收面上每个顶点归哪一段接口：返回每一段自己负责的顶点（布尔表，按段的范围排）。

    ``segments`` 是落在接收面上的接口段，每项是 (接口对, 这个面是不是它的接收侧)；
    ``vertex`` 是接收块的顶点数。一个面上有几段时，它们只在棱或角上相接。相接的
    顶点归“两个切向轴上下标都较小的那个相邻面元”所属的段；顶点在面的边上、那一侧
    没有面元时，取有的那个。T 形共线处这就是切向起点较小的段拥有那条棱；长棱对着
    两条短棱的阶梯、四段相接的角点也只剩一个写入者，与段的先后无关。每个面元恰好
    属于一段（覆盖表查过），所以每个顶点恰好归一段。
    """
    first, second = [axis for axis in range(3) if axis != side_axis(side)]
    cells = np.full((vertex[second] - 1, vertex[first] - 1), -1, dtype=np.int64)
    spans = []
    for number, (pair, here) in enumerate(segments):
        rng = pair.point_range if here else pair.point_range_donor
        box = [sorted((rng[0][axis], rng[1][axis])) for axis in (first, second)]
        cells[box[1][0]:box[1][1], box[0][0]:box[0][1]] = number    # 顶点 lo..hi 的面元是 lo..hi-1
        spans.append(box)
    owned = []
    for number, (along_first, along_second) in enumerate(spans):
        cell_first = np.maximum(np.arange(along_first[0], along_first[1] + 1) - 1, 0)
        cell_second = np.maximum(np.arange(along_second[0], along_second[1] + 1) - 1, 0)
        owned.append(cells[cell_second[:, None], cell_first[None, :]] == number)
    return owned


def _expected_slots(name: str, side: str, sizes) -> np.ndarray:
    """接收面 ``name`` 的 ``side`` 上应收的鬼胞槽 (3, 点数)：接口面的内区顶点，
    往面外数四层。"""
    index = [np.arange(LAP, LAP + n) for n in sizes[name]]
    normal = side_axis(side)
    index[normal] = (np.arange(LAP) if side[1] == "-" else
                     np.arange(LAP + sizes[name][normal],
                               LAP + sizes[name][normal] + LAP))
    return np.stack(np.meshgrid(*(index[a] for a in (2, 1, 0)),
                                indexing="ij")).reshape(3, -1)


def _check_single_writer(topology, tables) -> None:
    """建表后的自检：每个接收面上应收的鬼胞槽恰好被一张表写到。

    应收的面从拓扑来（每个跨块接口的两侧），应收的槽按块的尺寸算（见
    :func:`_expected_slots`）。所以除了重复和漏写，写到了别的槽、或者整个面没有
    表，也查得出来。
    """
    sizes = {zone.name: zone.vertex_size for zone in topology.zones}
    faces = {(pair.zone, pair.side) for pair in topology.interfaces}
    faces |= {(pair.donor_zone, pair.donor_side) for pair in topology.interfaces}
    written = {}
    for table in tables:
        written.setdefault((table.interface.zone, table.interface.side),
                           []).append(table.slots)
    stray = sorted(set(written) - faces)
    if stray:
        raise CgnsError(f"the exchange table writes to {stray}, which is not an interface face")
    for name, side in sorted(faces):
        wanted = _expected_slots(name, side, sizes)
        slots = (np.concatenate(written[(name, side)], axis=1) if (name, side) in written
                 else np.zeros((3, 0), dtype=np.int64))
        if (slots.shape[1] != wanted.shape[1]
                or not np.array_equal(np.unique(slots, axis=1), np.unique(wanted, axis=1))):
            raise CgnsError(
                f"{name} {side} face should receive {wanted.shape[1]} ghost cell slots, but the "
                f"exchange tables write {slots.shape[1]}, which do not match the expected slots; "
                "each slot must be written by exactly one table")


def build_exchange_tables(topology) -> tuple[Exchange, ...]:
    """为每个跨块的接口段建交换表，一对接口有来去两张。

    下标映射：

    ============  ======================  ===========================
    接口类型       接收块的低侧面          接收块的高侧面
                  （接供体的高侧面）      （接供体的低侧面）
    ============  ======================  ===========================
    普通切口       n-1-r                  r
    ============  ======================  ===========================

    接收范围只取面内区对应的部分，切向的鬼胞不换。一个接收面上有几段时，相接的
    顶点归哪一段见 :func:`_vertex_owners`；建完自检每个接收槽恰好被一张表写到。
    """
    tables = _interface_tables(topology, np.arange(1, LAP + 1), "exchange table")
    _check_single_writer(topology, tables)
    return tables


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


def _interface_tables(topology, layers, what) -> tuple[Exchange, ...]:
    """:func:`build_exchange_tables` 和 :func:`build_sync_tables` 共用的建表：接收块
    ``layers`` 给的各层 ← 供体的对应层（接口都是普通切口），``what`` 用在报错里。"""
    sizes = {zone.name: zone.vertex_size for zone in topology.zones}
    on_face = {}                # 接收面 → 落在它上面的接口段 (接口对, 这个面是不是它的接收侧)
    for pair in topology.interfaces:
        on_face.setdefault((pair.zone, pair.side), []).append((pair, True))
        on_face.setdefault((pair.donor_zone, pair.donor_side), []).append((pair, False))
    owned = {face: _vertex_owners(face[1], segments, sizes[face[0]])
             for face, segments in on_face.items()}
    tables = []
    for pair in topology.interfaces:
        back = Interface(                       # 反方向：供体接收，原接收块供体
            kind=pair.kind, zone=pair.donor_zone, side=pair.donor_side,
            donor_zone=pair.zone, donor_side=pair.side,
            point_range=pair.point_range_donor, point_range_donor=pair.point_range,
            names=pair.names[::-1], points=pair.points, max_gap=pair.max_gap,
            tolerance=pair.tolerance)
        for it in (pair, back):
            axis = side_axis(it.side)
            low = it.side.endswith("-")
            n = sizes[it.donor_zone][axis]
            depth = n - 1 - layers if low else layers      # 普通切口
            face = (it.zone, it.side)              # 接收面，以及本段在它上面负责的顶点
            segments = on_face[face]
            keep = owned[face][[pair is segment for segment, _ in segments].index(True)]
            first, second = [a for a in range(3) if a != axis]
            mine, theirs = [], []
            for a in range(3):
                if a == axis:
                    mine.append(-layers if low else sizes[it.zone][axis] - 1 + layers)
                    theirs.append(depth)
                    continue
                lo, hi = sorted((it.point_range[0][a], it.point_range[1][a]))
                mine.append(np.arange(lo, hi + 1))
                # 两条记录的有向增量已经校验相等，倒写与否不影响这个差
                theirs.append(it.point_range_donor[0][a]
                              + (mine[-1] - it.point_range[0][a]))
            grid = np.meshgrid(*(mine[a] for a in (2, 1, 0)), indexing="ij")
            source = np.meshgrid(*(theirs[a] for a in (2, 1, 0)), indexing="ij")
            shape = [1, 1, 1]                      # 布尔表补上法向轴，好广播到各层
            shape[2 - second] = keep.shape[0]      # 计算轴 a 对应数组轴 2-a
            shape[2 - first] = keep.shape[1]
            edge = ~np.broadcast_to(keep.reshape(shape), grid[0].shape)
            slots = (np.stack(grid) + LAP).reshape(3, -1)
            sources = (np.stack(source) + LAP).reshape(3, -1)
            edge = edge.reshape(-1)
            slot_depth, source_depth = slots[2 - axis] - LAP, sources[2 - axis] - LAP
            # 接收槽在鬼胞里（交换表）或面的内点层上（同步表），总之不在内区内部
            if not (np.all(~((slot_depth > 0) & (slot_depth < sizes[it.zone][axis] - 1)))
                    and np.all((source_depth >= 0) & (source_depth < n))):
                raise ValueError(f"the {what} of {it.names[0]} is out of range: receiving slots "
                                 "must be in the ghost cells or on the inner layer of the face, "
                                 "and donor sources must be in the interior")
            tables.append(Exchange(
                interface=it, slots=slots[:, ~edge], sources=sources[:, ~edge],
                yielded_slots=slots[:, edge], yielded_sources=sources[:, edge]))
    return tuple(tables)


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


def exchange(tables, states, devices=None) -> dict:
    """从交换前的快照同步交换各块的守恒量鬼胞，返回新的各块状态。

    ``states`` 是 {块名: 准备好的状态}，每个表从供体的内区读、往接收块的鬼胞写，
    读的都是交换前的 ``states``。``tables`` 的先后顺序不影响结果：表只写鬼胞、
    只读内区，不同的表写的槽互不重叠。调用方可以把它连同一个 jit 编译。
    给了 ``devices``（{块名: 设备}）时，跨设备的供体切片先搬到接收块设备再写入；
    单设备路径不传它，行为与以前完全一样。
    """
    out = dict(states)
    for table in tables:
        it = table.interface
        value = states[it.donor_zone][(slice(None),) + tuple(table.sources)]
        if devices is not None:
            dst = devices.get(it.zone)
            src = devices.get(it.donor_zone)
            if dst is not None and (src is None or dst != src):
                value = jax.device_put(value, dst)
        out[it.zone] = out[it.zone].at[(slice(None),) + tuple(table.slots)].set(value)
    return out


@dataclass(frozen=True)
class CollinearCandidates:
    """T 形共线处一条被让掉的棱上的两个候选。"""

    interface: Interface       # 让掉这条棱的段
    written: Any               # 拥有者写进这些槽的值，从交换后的接收块上读
    candidate: Any             # 本段的供体在这些槽上的值，从交换前的供体上读


def audit_collinear(tables, before, after) -> tuple[CollinearCandidates, ...]:
    """导出相接处的候选：让掉棱或角点的段本来会写入的值，和拥有者实际写入的值。

    第一步时两个候选逐位相同（各块从同一份源数据切出）；各自推进之后由验收按
    容差核对。运行路径不开审计。
    """
    out = []
    for table in tables:
        if table.yielded_slots.shape[1] == 0:
            continue
        it = table.interface
        out.append(CollinearCandidates(
            interface=it,
            written=after[it.zone][(slice(None),) + tuple(table.yielded_slots)],
            candidate=before[it.donor_zone][(slice(None),) + tuple(table.yielded_sources)]))
    return tuple(out)


# ---- 编排：逐 RK 阶段做准备、交换、求导、组合 ----

@dataclass(frozen=True)
class StepTrace:
    """一个整步里各阶段的量，诊断用。

    ``final`` 是整步后准备并交换过的状态，也是下一步的起点。``du`` 是三个阶段的
    右端项（粘性打开时含粘性项；单块装出来的那一块还含源项），``prepared`` 是三个阶段和整步末尾的四次准备，都是
    {块名: 数组}。``q1``、``q2`` 是准备之前的阶段态。``audits`` 是四次准备各次的共线
    候选，没开审计时每项都是空元组。

    ``viscous`` 是粘性打开时三个阶段的粘性分项 {块名: 数组}，关闭时是空元组。
    ``flux`` 是审计打开且粘性打开时三个阶段交换过的 ``Ev``，否则是空元组。
    ``inlet`` 是数字滤波入口在整步终点（tₙ+dt）的新状态；``cold`` 是 χ 不为 0 时中点和终点两份
    入口面上温度非法的标记归约成的 ``(非法点的个数, 第一个非法点在 (2, nj, nk) 里展平的位置)``
    （推进循环拿去停算），否则是 ``None``；没开数字滤波两个都是 ``None``。

    ``lo`` 是 two-float 模式的 pair 低位整步后的新值
    {块名: 数组}，下一步的起点要带着它；别的策略下是 ``None``。
    """

    final: dict
    du: tuple
    prepared: tuple
    q1: dict
    q2: dict
    audits: tuple
    viscous: tuple = ()
    flux: tuple = ()
    inlet: Any = None
    cold: Any = None
    lo: Any = None


class BlockKernels:
    """各块 jit 好的物理准备、无粘 RHS、粘性的两段，以及整轮的同步交换。

    单块和多块用的是这同一套函数，差别只在 :class:`Block` 上带着什么：多块由 :func:`build_blocks`
    装出来，单块由 :func:`build_single` 装出来。

    无粘 RHS 直接调 :func:`inviscid_rhs`：

    ===============  ==========================================================
    实参              取自
    ===============  ==========================================================
    cons             准备且交换过的块状态
    grid             block.grid
    gamma            built.gamma
    bcs              block.execution.bcs（多块里是占位值，块自己的面不读它）
    axes             block.axes
    dx               block.dxs
    scheme           ``scheme``
    theta            ``theta``：混合格式（``hybrid-up7w7w5JAM``）的两个阈值；其他格式不读
    metrics          块集里共享的设备上那份（:func:`_device_metrics`）：主机上的
                     ``block.metrics`` 不动，这里 ``jnp.asarray`` 了一份，当内层 jit 的
                     **参数**传
    dif_bound        block.execution.band
    dif_axis_map     block.dif_axis_map
    farfield         block.execution.farfield
    faces            block.faces
    flux_scale       ``flux_scale``：按等价单块全局顶点数自动算出的三元组
                     （:func:`_flux_scale`），按 i、j、k 排列
    zero_state_ghosts  False
    fill_state_halos   False
    ===============  ==========================================================

    ``vis_order`` 不是 ``None`` 时粘性打开，每块多两个函数，阶数是 ``vis_order``
    （CD6 是 6，CD8 是 8）。``flux`` 由状态算粘性通量 ``Ev``，直接调 :func:`viscous_fluxes`：
    ``cons``、``grid``、``bcs``、``axes``、``dx``、``metrics``、``dif_bound``、``dif_axis_map``、
    ``farfield``、``faces``、``zero_state_ghosts``、``fill_state_halos`` 与上表相同，另有两项：

    ====================  ==========================================================
    实参                  取自
    ====================  ==========================================================
    params                block.execution.phys
    order                 ``vis_order``
    area                  九个面积系数 ``Ajac × 余子式``（:func:`_device_area`）：主机上
                          用 NumPy 乘好、放到设备上，和度量一起当参数传（不在显卡上
                          现乘）
    ====================  ==========================================================

    ``divergence`` 对交换过的 ``Ev`` 求导，直接调 :func:`viscous_divergence`：
    ``grid``、``axes``、``dx``、``metrics``、``dif_bound``、``dif_axis_map`` 与第一张表相同，
    ``order`` 同 ``flux``，``dtype`` 是 ``block.viscous_dtype``（None 时与 ``Ev`` 相同）。

    ``divergence_sum`` 是正式多块推进用的那一半：对交换过的 ``Ev`` 求导
    并直接加到无粘右端项上，交回合计的右端项（:func:`divergence_sum_kernel`）。参数与
    ``divergence`` 相同，另加无粘右端项；黏性分项不落地、不交回。

    ``swap`` 搬的是含鬼胞数组的下标，最前面一根轴整段一起搬：守恒量是 5 个分量，
    ``Ev`` 是 12 个平面，都用它。

    源项（体积力、库的 ``source=``）只有 :func:`build_single` 装出来的那一块有（``Block.sources``），在无粘
    和黏性相加之后依次累加。``prepare`` 为 False 的块没有 ``prepare``。
    """

    def __init__(self, built: BlockSet, flux_scale, vis_order=None, plain=None,
                 scheme="WENO7", theta=HYBRID_THETAS, mu_t_fn=None, prt=None,
                 tur_rhs=None):
        self.blocks = built.blocks
        self.names = [block.name for block in built.blocks]
        self.tables = built.tables
        self.devices = tuple(getattr(block, "device", None) for block in built.blocks)
        self.multi_device = any(device is not None for device in self.devices)
        self.vis_order = vis_order
        # 湍流涡黏回调（turbulentModel.bl_callback）与湍流 Prandtl 数；None 是纯层流。
        # ``mu_t_fn`` 可以是**单个**回调（几何只和网格有关、可跨块共用：SA/LES 的回调
        # 就是这样），也可以是**逐块**的列表（CGNS 多块：BL/SST 的回调带壁面距离和度量，
        # 每块的几何不同，必须各造一份）。列表时长度必须与块数一致，按顺序配对。
        # 原来只收单个，多块 BL/SST 会把第 0 块的几何套到所有块上。
        self.mu_t_fn = mu_t_fn
        self.prt = prt
        if mu_t_fn is None:
            self.mu_t_fns = [None] * len(built.blocks)
        elif isinstance(mu_t_fn, (list, tuple)):
            if len(mu_t_fn) != len(built.blocks):
                raise SetupError(
                    f"mu_t_fn gives {len(mu_t_fn)} callbacks for {len(built.blocks)} blocks; "
                    "one per block is required when a list is passed")
            self.mu_t_fns = list(mu_t_fn)
        else:
            self.mu_t_fns = [mu_t_fn] * len(built.blocks)
        if plain is None:
            plain = _plain_kernels(built, flux_scale, scheme, theta)
        # 与粘性阶数无关的函数用同一批：compile_blocks 在同一组参考尺度、同一种格式下
        # 已经编过时就传进来
        self.prepare, self.rhs = plain.prepare, plain.rhs
        # 三段式混合差分的传感器：阶段层把各块状态换成节点 θ 场；其他格式是 None
        self.theta_nodes = plain.theta_nodes
        self.q1, self.q2, self.q3, self.swap = plain.q1, plain.q2, plain.q3, plain.swap
        self.swap_ev = plain.swap_ev
        # DPLUR 的 δU 只有 1 层鬼胞：接口上只交换一层（1 层交换表）
        self.swap_delta = plain.swap_delta
        # 两种 FP32 模式都走增量形式（two-float 用 pair 状态，fp32-exact-coeff 用单 FP32 + 精确系数）
        self.q1d, self.q2d, self.q3d = plain.q1d, plain.q2d, plain.q3d
        # 普通切口层的同步（挂了回调时才有）：各块准备好以后、交换以前走一步
        self.sync = plain.sync if built.sync_tables else None
        # 粘性关闭时不编这两个函数，求解函数与无粘时相同
        self.flux = ([flux_kernel(block, vis_order, built, mu_t_fn=fn, prt=prt)
                      for block, fn in zip(built.blocks, self.mu_t_fns)]
                     if vis_order is not None else [])
        # 融合版：同一阶段状态同时算无粘右端项和粘性通量（viscous 开着时才有）。
        # 默认关闭（见 _FUSED_RHS）：None 时 solve_step 走已有的 rhs + flux 分开路径
        self.rhs_flux = ([rhs_flux_kernel(block, built, vis_order, flux_scale, scheme, theta,
                                          mu_t_fn=fn, prt=prt)
                          for block, fn in zip(built.blocks, self.mu_t_fns)]
                         if vis_order is not None and _FUSED_RHS else None)
        self.divergence = ([divergence_kernel(block, vis_order, built) for block in built.blocks]
                           if vis_order is not None else [])
        # 正式推进（solve_step 的 lean=True）：散度并上无粘右端项，黏性分项不落地
        self.divergence_sum = ([divergence_sum_kernel(block, vis_order, built)
                                for block in built.blocks] if vis_order is not None else [])
        # 湍流输运方程的右端项（SA 的 rho*nu_tilde）：独立一段，与无粘/粘性并列
        # tur_rhs 可以是**单个**回调（内置网格：一块，几何只和网格有关，可跨块共用），
        # 也可以是**逐块**的列表（CGNS 多块：每块的几何/度量不同，回调各造一份）。
        # 列表时长度必须与块数一致，按顺序配对：原来只当单个回调，
        # 多块 CGNS 用 SA/SST 时会把 list 当 callable 调，直接崩。
        self.tur_fns = []
        if tur_rhs is None:
            self.tur_rhs = []
        elif isinstance(tur_rhs, (list, tuple)):
            if len(tur_rhs) != len(built.blocks):
                raise SetupError(
                    f"tur_rhs gives {len(tur_rhs)} callbacks for {len(built.blocks)} blocks; "
                    "one per block is required when a list is passed")
            self.tur_fns = list(tur_rhs)
            self.tur_rhs = [tur_rhs_kernel(block, fn)
                            for block, fn in zip(built.blocks, tur_rhs)]
        else:
            self.tur_fns = [tur_rhs] * len(built.blocks)
            self.tur_rhs = [tur_rhs_kernel(block, tur_rhs) for block in built.blocks]
        self.sources = tuple(block.sources for block in built.blocks)
        self.has_source = any(self.sources)
        # 数字滤波入口：块集里那一个 execution.digital 不是 None 的块的
        # Inlet，没有就是 None。solve_step 只给这一块传各阶段的入口历史。
        self.digital = next((block.execution.digital for block in built.blocks
                             if block.execution.digital is not None), None)
        self.has_callback = any(getattr(block.execution, "callback", None) is not None
                                for block in built.blocks)
        pure_local_mu_t = (
            all(fn is None for fn in self.mu_t_fns)
            or all(getattr(block.grid, "turbulence", None) in ("bl", "les-sm")
                   for block in built.blocks))
        self.reads_corner_ghosts = bool(self.tur_rhs) or (
            vis_order is not None and not pure_local_mu_t)
        self.refresh_corner = tuple(
            bool(block.prepare)
            and len(block.faces) < len(SIDES)
            and any(face_halo_mode(face) in (HALO_PERIODIC, HALO_COPY) for face in block.faces)
            for block in built.blocks)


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


def tur_rhs_kernel(block, tur_rhs):
    # turbulence transport RHS (SA rho*nu_tilde): one more segment beside
    # inviscid and viscous. tur_rhs(q, block) is the model callback.
    return jax.jit(lambda q, dt: tur_rhs(q, block, dt))


def flux_kernel(block, order, built=None, mu_t_fn=None, prt=None):
    """一块“由状态算 Ev”的 jit 函数，实参见 :class:`BlockKernels` 说明里的第二张表。

    测试里只要换粘性这两段时直接用它，不必为了改动粘性把无粘的部分整套重编。

    ``built`` 是块集：给出时（正式装配）度量和面积系数用块集里共享的设备上那份，当内层
    jit 的参数传；没给时 metrics 用主机上的 ``block.metrics``、area 在
    函数里现乘，和以前完全一样。

    ``mu_t_fn`` / ``prt``：湍流涡黏的回调与湍流 Prandtl 数（见
    ``turbulentModel.bl_callback`）。缺省 ``None` 时是纯层流，``viscous_fluxes`` 里那段
    在 trace 时被裁掉，数值与加湍流之前逐位相同。回调按块闭包（几何只和网格有关），
    不进 jit 实参——它内部的壁面距离、步长、坐标都是常量。
    """
    execution = block.execution
    extra = {"mu_t_fn": mu_t_fn, "prt": prt}
    if built is not None and block.metrics is not None:
        m, a = _device_metrics(built, block), _device_area(built, block)
        inner = jax.jit(lambda q, m, a: viscous_fluxes(
            q[:5], block.grid, execution.phys, bcs=execution.bcs, axes=block.axes,
            dx=block.dxs, order=order, metrics=m,
            dif_bound=execution.band, zero_state_ghosts=False,
            dif_axis_map=block.dif_axis_map,
            farfield=execution.farfield, faces=block.faces, fill_state_halos=False,
            area=a, tur_state=q, **extra))
        return lambda q: inner(q, m, a)
    return jax.jit(lambda q: viscous_fluxes(
        q[:5], block.grid, execution.phys, bcs=execution.bcs, axes=block.axes,
        dx=block.dxs, order=order, metrics=block.metrics,
        dif_bound=execution.band, zero_state_ghosts=False,
        dif_axis_map=block.dif_axis_map,
        farfield=execution.farfield, faces=block.faces, fill_state_halos=False,
        tur_state=q, **extra))


def flux_mu_t_kernel(block, order, built=None, mu_t_fn=None, prt=None):
    """一块“由状态算 Ev 和内区涡黏 μ_t”的 jit（DPLUR 对角预条件用）。

    与 :func:`flux_kernel` 调用同一段 :func:`viscous.viscous_fluxes`，只是多返回内区 μ_t
    （供 :func:`solver.dplur_pack` 把 μ_t 并入谱半径）；只有带涡黏回调的块才编它。
    """
    execution = block.execution
    spatial = block.grid.inner()[1:]
    extra = {"mu_t_fn": mu_t_fn, "prt": prt, "return_mu_t": True}
    if built is not None and block.metrics is not None:
        m, a = _device_metrics(built, block), _device_area(built, block)

        def both(q, m, a):
            ev, mu_t = viscous_fluxes(
                q[:5], block.grid, execution.phys, bcs=execution.bcs, axes=block.axes,
                dx=block.dxs, order=order, metrics=m,
                dif_bound=execution.band, zero_state_ghosts=False,
                dif_axis_map=block.dif_axis_map,
                farfield=execution.farfield, faces=block.faces, fill_state_halos=False,
                area=a, tur_state=q, **extra)
            return ev, mu_t[spatial]

        jitted = jax.jit(both)
        return lambda q: jitted(q, m, a)

    def both(q):
        ev, mu_t = viscous_fluxes(
            q[:5], block.grid, execution.phys, bcs=execution.bcs, axes=block.axes,
            dx=block.dxs, order=order, metrics=block.metrics,
            dif_bound=execution.band, zero_state_ghosts=False,
            dif_axis_map=block.dif_axis_map,
            farfield=execution.farfield, faces=block.faces, fill_state_halos=False,
            tur_state=q, **extra)
        return ev, mu_t[spatial]

    return jax.jit(both)


def rhs_flux_kernel(block, built, order, flux_scale, scheme, theta, mu_t_fn=None, prt=None):
    """一块“同一阶段状态同时算无粘右端项和粘性通量 Ev”的融合 jit。

    把 :func:`inviscid_rhs` 和 :func:`viscous_fluxes` 放进同一个函数、同一个 jit：逐元素
    算术与分开调用相同（各自仍是同一份调用），少一次宿主调度，同一个函数里 XLA 也能
    复用 ``q`` 和度量的读取。几何量（``m``、``a``）和 :func:`flux_kernel` 一样当内层 jit
    的实参传，不当闭包常量。返回调用签名和 ``rhs``/``flux`` 各自的一样：混合格式
    ``(q, nodes) -> (du, ev)``，其他格式 ``q -> (du, ev)``。
    """
    gamma = built.gamma
    hybrid = scheme == HYBRID_SCHEME
    execution = block.execution
    extra = {"mu_t_fn": mu_t_fn, "prt": prt}
    if built is not None and block.metrics is not None:
        m, a = _device_metrics(built, block), _device_area(built, block)

        def both(q, metrics, area, nodes):
            du = inviscid_rhs(
                q[:5], block.grid, gamma=gamma, bcs=execution.bcs,
                axes=block.axes, dx=block.dxs, scheme=scheme,
                metrics=metrics, dif_bound=execution.band,
                zero_state_ghosts=False, dif_axis_map=block.dif_axis_map,
                farfield=execution.farfield, faces=block.faces,
                fill_state_halos=False, flux_scale=flux_scale, theta=theta,
                theta_field=nodes)
            ev = viscous_fluxes(
                q[:5], block.grid, execution.phys, bcs=execution.bcs, axes=block.axes,
                dx=block.dxs, order=order, metrics=metrics,
                dif_bound=execution.band, zero_state_ghosts=False,
                dif_axis_map=block.dif_axis_map,
                farfield=execution.farfield, faces=block.faces, fill_state_halos=False,
                area=area, tur_state=q, **extra)
            return du, ev

        if hybrid:
            inner = jax.jit(lambda q, metrics, area, nodes: both(q, metrics, area, nodes))
            return lambda q, nodes: inner(q, m, a, nodes)
        inner = jax.jit(lambda q, metrics, area: both(q, metrics, area, None))
        return lambda q: inner(q, m, a)

    def both(q, nodes):
        du = inviscid_rhs(
            q[:5], block.grid, gamma=gamma, bcs=execution.bcs,
            axes=block.axes, dx=block.dxs, scheme=scheme,
            metrics=block.metrics, dif_bound=execution.band,
            zero_state_ghosts=False, dif_axis_map=block.dif_axis_map,
            farfield=execution.farfield, faces=block.faces,
            fill_state_halos=False, flux_scale=flux_scale, theta=theta,
            theta_field=nodes)
        ev = viscous_fluxes(
            q[:5], block.grid, execution.phys, bcs=execution.bcs, axes=block.axes,
            dx=block.dxs, order=order, metrics=block.metrics,
            dif_bound=execution.band, zero_state_ghosts=False,
            dif_axis_map=block.dif_axis_map,
            farfield=execution.farfield, faces=block.faces, fill_state_halos=False,
            tur_state=q, **extra)
        return du, ev

    if hybrid:
        inner = jax.jit(lambda q, nodes: both(q, nodes))
        return lambda q, nodes: inner(q, nodes)
    inner = jax.jit(lambda q: both(q, None))
    return lambda q: inner(q)


def divergence_kernel(block, order, built=None):
    """一块“对 Ev 求导”的 jit 函数，实参见 :class:`BlockKernels` 的说明。

    ``built`` 是块集：给出时度量用块集里共享的设备上那份，当内层 jit 的参数传；没给时用
    主机上的 ``block.metrics``，和以前完全一样。
    """
    execution = block.execution
    if built is not None and block.metrics is not None:
        m = _device_metrics(built, block)
        inner = jax.jit(lambda ev, m: viscous_divergence(
            ev, block.grid, axes=block.axes, dx=block.dxs, order=order,
            metrics=m, dif_bound=execution.band,
            dif_axis_map=block.dif_axis_map, dtype=block.viscous_dtype))
        return lambda ev: inner(ev, m)
    return jax.jit(lambda ev: viscous_divergence(
        ev, block.grid, axes=block.axes, dx=block.dxs, order=order,
        metrics=block.metrics, dif_bound=execution.band,
        dif_axis_map=block.dif_axis_map, dtype=block.viscous_dtype))


def divergence_sum_kernel(block, order, built=None):
    """一块“对 Ev 求导并加到无粘右端项上”的 jit 函数，实参见 :class:`BlockKernels` 的说明。

    正式的多块推进用：多一个实参 ``du``（无粘右端项），返回
    ``du + 黏性分项``，黏性分项不落地，也不在 jit 外面逐 op 分发一次加法。加法的 dtype
    和舍入与在 jit 外面做 ``a + b`` 相同（同一个逐元素加）。要审计或要分项的调用
    （:func:`solve_step` 的 ``lean=False``）照旧用 :func:`divergence_kernel`。
    """
    execution = block.execution
    if built is not None and block.metrics is not None:
        m = _device_metrics(built, block)
        # lean 路径的 du 在调用后不再被读：捐出它（形状与输出相同，XLA 能直接
        # 复用这块缓冲）。ev 是 12 分量、输出是 5 分量，形状对不上，捐了也用不了。
        inner = jax.jit(lambda ev, du, m: du + viscous_divergence(
            ev, block.grid, axes=block.axes, dx=block.dxs, order=order,
            metrics=m, dif_bound=execution.band,
            dif_axis_map=block.dif_axis_map, dtype=block.viscous_dtype),
            donate_argnums=(1,))
        return lambda ev, du: inner(ev, du, m)
    return jax.jit(lambda ev, du: du + viscous_divergence(
        ev, block.grid, axes=block.axes, dx=block.dxs, order=order,
        metrics=block.metrics, dif_bound=execution.band,
        dif_axis_map=block.dif_axis_map, dtype=block.viscous_dtype),
        donate_argnums=(1,))


def _pad_theta(theta, periodic):
    """内区 θ (nk, nj, ni) → 节点 θ (nk+2, nj+2, ni+2)：六侧各补一层。

    ``periodic`` 是块内周期面的集合（如 {"k-", "k+"}），那些面取对侧内点，其余取最近的内点。
    接口面在这里先按最近内点补，随后被沿接口换来的邻块 θ 覆盖；棱和角上的 θ 没人读。
    """
    for axis, name in ((0, "k"), (1, "j"), (2, "i")):
        theta = theta_with_ghost_layer(
            theta, axis, f"{name}-" in periodic and f"{name}+" in periodic)
    return theta


def _plain_kernels(built: BlockSet, flux_scale, scheme="WENO7", theta=HYBRID_THETAS):
    """与粘性无关的那部分求解函数：各块的物理准备、无粘 RHS、RK 组合和整轮的守恒量交换。"""
    gamma = built.gamma
    hybrid = scheme == HYBRID_SCHEME

    def rhs_of(block):
        m = _device_metrics(built, block) if block.metrics is not None else None
        if hybrid:
            # 混合格式：阶段层算好的节点 θ（内区 + 沿接口换来的一层）当实参传进来
            inner = jax.jit(lambda q, m, nodes: inviscid_rhs(
                q[:5], block.grid, gamma=gamma, bcs=block.execution.bcs,
                axes=block.axes, dx=block.dxs, scheme=scheme,
                metrics=m, dif_bound=block.execution.band,
                zero_state_ghosts=False, dif_axis_map=block.dif_axis_map,
                farfield=block.execution.farfield, faces=block.faces,
                fill_state_halos=False, flux_scale=flux_scale, theta=theta,
                theta_field=nodes))
            return lambda q, nodes: inner(q, m, nodes)
        # inviscid_rhs only understands the 5 Euler components; a transport model
        # keeps its extra rows out of the inviscid flux entirely.
        inner = jax.jit(lambda q, m: inviscid_rhs(
            q[:5], block.grid, gamma=gamma, bcs=block.execution.bcs,
            axes=block.axes, dx=block.dxs, scheme=scheme,
            metrics=m, dif_bound=block.execution.band,
            zero_state_ghosts=False, dif_axis_map=block.dif_axis_map,
            farfield=block.execution.farfield, faces=block.faces,
            fill_state_halos=False, flux_scale=flux_scale, theta=theta))
        return lambda q: inner(q, m)

    prepare = [jax.jit(block.execution.prepare) if block.prepare else None
               for block in built.blocks]
    rhs = [rhs_of(block) for block in built.blocks]
    q1, q2, q3 = jax.jit(rk3_q1), jax.jit(rk3_q2), jax.jit(rk3_q3)
    # 两种 FP32 模式都走增量形式：two-float 用 pair 状态，fp32-exact-coeff 用单 FP32 + 精确系数
    if config.mode() == config.MODE_TWO_FLOAT:
        # 中间阶段态只读高位（q3 才回交 hi/lo），前两段只返回高位，省掉一份低位输出。
        q1d, q2d, q3d = (jax.jit(rk3_q1_pair_hi), jax.jit(rk3_q2_pair_hi),
                         jax.jit(rk3_q3_pair))
    elif config.mode() == config.MODE_EXACT_COEFF:
        q1d, q2d, q3d = (jax.jit(rk3_q1_exact), jax.jit(rk3_q2_exact), jax.jit(rk3_q3_exact))
    else:
        q1d = q2d = q3d = None
    where = {block.name: n for n, block in enumerate(built.blocks)}
    devices = [getattr(block, "device", None) for block in built.blocks]
    # 多块落在不止一张设备上才走逐接口交换；全部在同一个设备（包括显式指定的单张卡）
    # 仍用整轮一个 jit，和原来的单设备路径一致
    multi_device = len({(d.platform, d.id) for d in devices if d is not None}) > 1

    def mover(plan, *, donate=False):
        """把一组 (接收块号, 供体块号, 槽下标, 源下标) 编成一个函数：每条写入从供体的
        快照读、往接收块写，返回新的各块状态。单设备时整轮编成一个 jit：接口多、块小时，
        逐条在 jit 外做会被宿主开销压倒。

        多设备时按设备合并：跨设备的每张源卡用一个 gather jit 一次取齐全部出口（同一对
        源卡→目标卡的多条切口合并成一次连续传输），再在每张目标卡上用一个 apply jit
        一次完成卡内接口与跨卡入口的写入。读的都仍是交换前的快照；一次性临时场（``Ev`` 与
        混合格式 ``θ``）开启 ``donate=True`` 原地复用被写入的接收缓冲。"""
        if not multi_device:
            single_device = next((d for d in devices if d is not None), None)
            if single_device is None:
                plan = [(recv, give, jnp.asarray(slots), jnp.asarray(sources))
                        for recv, give, slots, sources in plan]
            else:
                plan = [(recv, give,
                         jax.device_put(np.ascontiguousarray(slots), single_device),
                         jax.device_put(np.ascontiguousarray(sources), single_device))
                        for recv, give, slots, sources in plan]
            donate_argnums = (tuple(sorted({recv for recv, _, _, _ in plan}))
                              if donate else ())

            def move(*states):                     # 读的都是交换前的快照
                out = list(states)
                for recv, give, slots, sources in plan:
                    out[recv] = out[recv].at[(slice(None),) + tuple(slots)].set(
                        states[give][(slice(None),) + tuple(sources)])
                return tuple(out)
            return jax.jit(move, donate_argnums=donate_argnums)
        if any(device is None for device in devices):
            raise SetupError("a multi-device block set has blocks without a device")
        device_list = []
        device_slot = {}
        for device in devices:
            key = (device.platform, device.id)
            if key not in device_slot:
                device_slot[key] = len(device_list)
                device_list.append(device)
        blocks_on = [[] for _ in device_list]
        for number, device in enumerate(devices):
            blocks_on[device_slot[(device.platform, device.id)]].append(number)

        def rows_on(rows, device):
            return tuple(jax.device_put(np.ascontiguousarray(row), device) for row in rows)

        local_plan = [[] for _ in device_list]
        cross = []                      # (收块号, 供块号, 目标卡, 源卡, 槽行, 源行, 点数)
        for recv, give, slots, sources in plan:
            dst, src = devices[recv], devices[give]
            rdev = device_slot[(dst.platform, dst.id)]
            gdev = device_slot[(src.platform, src.id)]
            slot_rows = rows_on(slots, dst)
            source_rows = rows_on(sources, src)
            if rdev == gdev:
                local_plan[rdev].append((recv, give, slot_rows, source_rows))
            else:
                length = int(np.asarray(sources[0]).shape[0])
                cross.append((recv, give, rdev, gdev, slot_rows, source_rows, length))

        packet_of = {}                  # cross 下标 → ((源卡, 目标卡), start, stop)
        gather_jits = []
        for gdev in range(len(device_list)):
            numbers = [number for number, item in enumerate(cross) if item[3] == gdev]
            if not numbers:
                gather_jits.append(None)
                continue
            members = blocks_on[gdev]
            pos = {block: place for place, block in enumerate(members)}
            by_dst = {}
            for number in numbers:
                by_dst.setdefault(cross[number][2], []).append(number)
            dst_devs = tuple(by_dst)
            groups = []
            for rdev, group in by_dst.items():
                key = (gdev, rdev)
                if len(group) == 1:
                    only = group[0]
                    packet_of[only] = (key, None, None)
                    groups.append(((pos[cross[only][1]], cross[only][5]),))
                else:
                    offset = 0
                    entries = []
                    for number in group:
                        length = cross[number][6]
                        packet_of[number] = (key, offset, offset + length)
                        offset += length
                        entries.append((pos[cross[number][1]], cross[number][5]))
                    groups.append(tuple(entries))
            groups = tuple(groups)

            def gather_fn(*states, _groups=groups):
                out = []
                for group in _groups:
                    if len(group) == 1:
                        place, source_rows = group[0]
                        out.append(states[place][(slice(None),) + source_rows])
                    else:
                        out.append(jnp.concatenate(
                            [states[place][(slice(None),) + source_rows]
                             for place, source_rows in group],
                            axis=-1))
                return tuple(out)
            gather_jits.append((jax.jit(gather_fn), dst_devs))

        apply_jits = []
        for rdev in range(len(device_list)):
            local_entries = local_plan[rdev]
            cross_numbers = [number for number, item in enumerate(cross) if item[2] == rdev]
            if not local_entries and not cross_numbers:
                apply_jits.append(None)
                continue
            members = blocks_on[rdev]
            pos = {block: place for place, block in enumerate(members)}
            local_table = tuple((pos[recv], pos[give], slot_rows, source_rows)
                                for recv, give, slot_rows, source_rows in local_entries)
            in_keys = []
            key_pos = {}
            cross_list = []
            for number in cross_numbers:
                key, start, stop = packet_of[number]
                if key not in key_pos:
                    key_pos[key] = len(in_keys)
                    in_keys.append(key)
                cross_list.append((pos[cross[number][0]], cross[number][4],
                                   key_pos[key], start, stop))
            cross_table = tuple(cross_list)
            donate_argnums = (
                tuple(sorted({recv for recv, _, _, _ in local_table}
                             | {recv for recv, _, _, _, _ in cross_table}))
                if donate else ())

            def apply_fn(*args, _count=len(members), _local=local_table, _cross=cross_table):
                states, incoming = args[:_count], args[_count:]
                out = list(states)
                for recv, give, slot_rows, source_rows in _local:
                    out[recv] = out[recv].at[(slice(None),) + slot_rows].set(
                        states[give][(slice(None),) + source_rows])
                for recv, slot_rows, pkt, start, stop in _cross:
                    value = incoming[pkt] if start is None else incoming[pkt][..., start:stop]
                    out[recv] = out[recv].at[(slice(None),) + slot_rows].set(value)
                return tuple(out)
            apply_jits.append((jax.jit(apply_fn, donate_argnums=donate_argnums),
                               tuple(in_keys)))

        def move(*states):                         # 读的都是交换前的快照
            packets = {}
            for gdev, item in enumerate(gather_jits):
                if item is None:
                    continue
                jit, dst_devs = item
                parts = jit(*[states[block] for block in blocks_on[gdev]])
                for rdev, part in zip(dst_devs, parts):
                    packets[(gdev, rdev)] = jax.device_put(part, device_list[rdev])
            out = list(states)
            for rdev, item in enumerate(apply_jits):
                if item is None:
                    continue
                jit, in_keys = item
                args = ([states[block] for block in blocks_on[rdev]]
                        + [packets[key] for key in in_keys])
                updated = jit(*args)
                for block, value in zip(blocks_on[rdev], updated):
                    out[block] = value
            return tuple(out)
        return move

    swap_plan = [(where[t.interface.zone], where[t.interface.donor_zone],
                  t.slots, t.sources) for t in built.tables]
    # move 的实参顺序是 (接收块, 供体块, 目标下标, 源下标)；同步表的元组是
    # (源块, 目标块, 源下标, 目标下标)，方向反过来
    sync_plan = [(where[dst], where[src], d_idx, s_idx)
                 for src, dst, s_idx, d_idx in built.sync_tables]
    theta_fn = None
    if hybrid:
        # 传感器：每个 RK 阶段在状态 halo 到位以后，各块先在内区节点上算 θ（星形模板只读到
        # 面鬼层），六侧各补一层，再沿接口把邻块内区节点的 θ 换到鬼层——同一个物理面在两块里
        # 选同一档。
        # θ 的内区计算 + 六侧补一层 + 补成单层鬼节点合成一个 jit（原来是 inner/pad 两个）
        theta_of = []
        for block in built.blocks:
            extend = frozenset(face.side for face in block.faces
                               if face.kind not in (PERIODIC, INFLOW))
            periodic = frozenset(face.side for face in block.faces
                                 if face.kind == PERIODIC)
            theta_of.append(jax.jit(lambda q, gamma=gamma, extend=extend, periodic=periodic:
                                    _pad_theta(hybrid_theta_inner(q, gamma, extend),
                                               periodic)[None]))
        # 交换表的下标按 LAP 个鬼胞写；θ 场每轴只有一层鬼节点，整体挪 1 − LAP
        shift = 1 - LAP
        swap_theta = mover([(where[t.interface.zone], where[t.interface.donor_zone],
                             t.slots + shift, t.sources + shift) for t in built.theta_tables],
                           donate=True)

        def theta_fn(states):
            padded = [theta(q) for theta, q in zip(theta_of, states)]
            return [field[0] for field in swap_theta(*padded)]

    # DPLUR 的 δU 只有 1 层鬼胞：接口上只需交换一层。theta_tables 就是 1 层交换表，
    # 槽位和源按 LAP 偏置存，整体挪 1-LAP 变成 1 层布局的坐标。
    delta_plan = [(where[t.interface.zone], where[t.interface.donor_zone],
                   t.slots + (1 - LAP), t.sources + (1 - LAP)) for t in built.theta_tables]
    return SimpleNamespace(prepare=prepare, rhs=rhs, q1=q1, q2=q2, q3=q3,
                           q1d=q1d, q2d=q2d, q3d=q3d, theta_nodes=theta_fn,
                           swap=mover(swap_plan), swap_ev=mover(swap_plan, donate=True),
                           swap_delta=mover(delta_plan, donate=True),
                           sync=mover(sync_plan))


def compile_blocks(built: BlockSet, flux_scale, vis_order=None,
                   scheme="WENO7", theta=HYBRID_THETAS,
                   mu_t_fn=None, prt=None, tur_rhs=None) -> BlockKernels:
    """给一套块编求解函数；同一套块、同一组参考尺度、同一个粘性导数的阶数、同一种格式只编一次。

    ``vis_order`` 是粘性导数的阶数，CD6 是 6、CD8 是 8（表见 ``CD_ORDER``）；
    ``None`` 关闭粘性，编出来的求解函数与无粘时相同。与粘性无关的函数（物理准备、无粘
    RHS、RK 组合、守恒量交换）在同组参考尺度、同格式下只编一次，
    几种粘性阶数共用同一批。``theta`` 是混合格式的两个阈值，只有混合格式才进缓存键
    （其他格式不读它）。
    """
    # 湍流模型进缓存键：同一个回调对象（按 id 认）才算同一套内核；None 是纯层流，
    # 与加湍流之前共用同一批已编好的内核（数值逐位相同，见 viscous_fluxes 的说明）。
    turb_key = (None if mu_t_fn is None
                else tuple(id(fn) for fn in mu_t_fn) if isinstance(mu_t_fn, (list, tuple))
                else id(mu_t_fn))
    tur_key = (None if tur_rhs is None
               else tuple(id(fn) for fn in tur_rhs) if isinstance(tur_rhs, (list, tuple))
               else id(tur_rhs))
    key = (None if flux_scale is None else tuple(float(value) for value in flux_scale),
           vis_order, scheme, tuple(theta) if scheme == HYBRID_SCHEME else None,
           turb_key, prt, tur_key)
    if key not in built.kernels:
        plain = next((kernels for (scale, _, sch, th, tk, _p, _t), kernels in built.kernels.items()
                      if scale == key[0] and sch == scheme and th == key[3]
                      and tk is None), None)
        built.kernels[key] = BlockKernels(built, key[0], key[1], plain, scheme, theta,
                                          mu_t_fn=mu_t_fn, prt=prt,
                                          tur_rhs=tur_rhs)
    return built.kernels[key]


def solve_step(kernels: BlockKernels, cons: dict, dt, order=None,
               audit=False, inlet=None, lean=False, lo=None,
               prepared_input=False) -> StepTrace:
    """推进一个整步，返回这一步各个阶段的量。

    每个阶段按固定顺序：各块从自己的原始阶段态出发完成物理准备；全块都准备好后，
    从这份状态同步交换守恒量鬼胞；各块用它算无粘右端项；最后用原始阶段态和整步
    起点做 RK 组合。整步组合完成后全块再做一次带交换的准备，交给下一步。

    ``cons`` 是 {块名: 状态}。``order`` 是交换表的遍历顺序，缺省按拓扑里的顺序，
    结果与它无关。``audit`` 打开时导出每次准备的共线候选；粘性打开时另外导出
    三个阶段交换过的 ``Ev``。

    粘性打开时（``kernels.vis_order`` 不是 ``None``），算完无粘右端项以后，各块再用
    同一份状态算自己的 ``Ev``，全块同步交换一次 ``Ev``，各块对换过的 ``Ev`` 求导，
    累加进右端项；最后加上各块的源项（只有单块有）。

    这是指令级的唯一一份整步：多块在宿主端逐段调用各块的 jit 函数；单块（一块、没有接口）用
    :func:`whole_step` 把它整个编成一个 jit。

    ``inlet`` 是数字滤波入口在 tₙ 的状态；
    缺省 ``None``，路径与以前完全一样。不是 ``None`` 时按时刻表走：先推进两次、每次 dt/2，
    得到中点（tₙ+dt/2）和终点（tₙ+dt）；三个阶段求右端项以前的入口历史依次是起点（tₙ）、
    终点（q1 在 tₙ+dt）、中点（q2 在 tₙ+dt/2），整步末尾那次用终点；只交给带数字滤波的
    那一块，别的块照旧。随机流只向前走。

    ``lean`` 打开时是正式的多块推进路径（``runner._start_multi`` 交出来的 ``step_once``，
    ）：只交回 ``final``、``inlet`` 和 ``cold``，各阶段的数组在
    最后一个读者读完以后立刻放手，``StepTrace`` 的其余字段是空的；黏性打开时散度的 jit
    直接输出“无粘 + 黏性”的合计（``kernels.divergence_sum``），黏性分项不落地。数值与
    ``lean=False`` 逐位相同，接口交换和切口同步的读序不变。``audit=True`` 的调用照旧
    什么都留，两者不能同时给。

    ``lo`` 是 two-float 模式的 pair 低位 {块名: 数组}（缺省 None，从零起）：整步的起点是
    ``cons + lo``，三个阶段走增量形式（:func:`solver.rk3_q1_pair` 等），交回的 ``StepTrace.lo``
    是整步后的新低位。fp32-exact-coeff 模式下它是 ``None``，用 :func:`solver.rk3_q1_exact` 等。
    """
    if lean and audit:
        # 守卫放在最前面：早于数字滤波入口状态的推进和任何块调度
        raise SetupError("solve_step: lean=True and audit=True cannot be combined: the lean "
                         "path keeps only the final field, the audit needs the prepared states")

    names = kernels.names
    tables = kernels.tables if order is None else [
        kernels.tables[index] for index in order]
    count = len(names)

    # 数字滤波的入口状态按时刻表推进两次；χ 不为 0 时，中点和终点两份入口面上温度非法的标记
    # （逐点，见 digitalfilter.advance）在 jit 里归约成两个标量，推进循环拿去查——不逐点判的话，
    # 一行里的 +inf 会被别的正温度盖住。哪个阶段、哪一行不正写在 :func:`advance.run` 里。
    inlet_end, cold, digital_block, histories = None, None, None, None
    if inlet is not None:
        digital = kernels.digital
        middle, _, bad_mid = digitalfilter.advance_compiled(digital, inlet, dt / 2)
        end, _, bad_end = digitalfilter.advance_compiled(digital, middle, dt / 2)
        inlet_end, histories = end, (inlet.history, end.history, middle.history)
        digital_block = next(n for n, block in enumerate(kernels.blocks)
                             if block.execution.digital is not None)
        if digital.temperature != 0.0:
            cold = digitalfilter.temperature_count(bad_mid, bad_end)

    def swap_all(pieces, *, ev=False):
        """全块同步交换一次，守恒量和 ``Ev`` 都走这里，读的都是交换前的快照。jit
        路径整轮编成一个函数；急切路径按 ``tables`` 的顺序。"""
        if order is None:
            fn = getattr(kernels, "swap_ev", kernels.swap) if ev else kernels.swap
            return list(fn(*pieces))
        swapped = exchange(tables, dict(zip(names, pieces)),
                           devices=dict(zip(names, kernels.devices)))
        return [swapped[name] for name in names]

    def get_ready(stage, history=None):
        """物理准备，然后同步交换；返回 (准备好的各块, 准备并交换过的各块)。

        挂了回调时中间多一步：普通切口层归低侧那块管，把它的值同步给高侧那块
        （``kernels.sync``），两块在切口层上保持一份状态、切口处守恒。没挂回调时
        ``kernels.sync`` 是 None，路径与以前相同。``history`` 是数字滤波这一阶段要用的
        入口四层鬼胞历史，只交给带数字滤波的那一块；``None`` 时所有块的准备和以前完全一样。"""
        if history is None:
            ready = [prepare(state) if prepare is not None else state
                     for prepare, state in zip(kernels.prepare, stage)]
        else:
            ready = [prepare(state, history) if n == digital_block else
                     (prepare(state) if prepare is not None else state)
                     for n, (prepare, state) in enumerate(zip(kernels.prepare, stage))]
        if kernels.sync is not None:
            ready = list(kernels.sync(*ready))
        return ready, swap_all(ready)

    def get_audit(ready, state):
        if not audit:
            return ()
        return audit_collinear(tables, dict(zip(names, ready)), dict(zip(names, state)))

    raw = [cons[name] for name in names]
    paired = config.mode() == config.MODE_TWO_FLOAT
    if kernels.q1d is None:
        raise SetupError("solve_step: these kernels were compiled without the increment-form "
                         "stage functions; build the kernels after init.configure_runtime set "
                         "the precision mode")
    # 两种模式都走增量形式：状态存 FP32；two-float 另带一份 lo（pair 的低位）
    devices = kernels.devices
    raw = [_put_state(q, devices[n]) for n, q in enumerate(raw)]
    carry = ([jnp.zeros_like(q) if lo is None else _put_state(lo[name], devices[n])
              for n, (name, q) in enumerate(zip(names, raw))] if paired else None)
    kept = []                    # 增量形式要用到前两个阶段的右端项：三个都留到整步末尾
    force, viscous, fluxes, prepared, audits = [], [], [], [], []
    stage, first, second = raw, None, None
    for index in range(3):
        if (index == 0 and lean and prepared_input
                and not getattr(kernels, "has_callback", False) and order is None):
            # 上一步末尾已做过完整的 prepare + swap_all：所有面鬼层与邻块内区已完全一致，
            # 跨块/跨卡的 swap_all 在此恒为幂等操作。仅对带跨方向角鬼层读取的模型刷新本地
            # 周期/外推面，把上一步换来的接口鬼层同步到棱角区域。
            if getattr(kernels, "reads_corner_ghosts", True):
                history = histories[0] if inlet is not None else None
                state = [
                    (prepare(q, history) if (n == digital_block and history is not None)
                     else prepare(q))
                    if (refresh and prepare is not None) else q
                    for n, (refresh, prepare, q) in enumerate(
                        zip(kernels.refresh_corner, kernels.prepare, stage))
                ]
            else:
                state = stage
            ready = state
        else:
            ready, state = (get_ready(stage, histories[index]) if inlet is not None
                            else get_ready(stage))
        if lean:
            # 交换后的 state 是后续唯一需要的阶段态：prepare 的副本、本阶段的旧态
            # 在这里放手。多块逐段调度没有整步 jit 的跨段活性分析，Python 局部
            # 引用不放就会让整场缓冲同时占着好几份（逐阶段显存峰值主要来自这里）。
            del ready
            stage = None
            if index == 1:
                first = None
            elif index == 2:
                second = None
        # 混合格式：状态 halo 到位后先算节点 θ（内区 + 沿接口换来的一层），三个方向共用
        nodes = None if kernels.theta_nodes is None else kernels.theta_nodes(state)
        fused = getattr(kernels, "rhs_flux", None)
        if fused is not None:
            # 同一阶段状态一次算出无粘右端项和粘性通量（少一次宿主调度）
            if nodes is None:
                both = [fn(q) for fn, q in zip(fused, state)]
            else:
                both = [fn(q, field) for fn, q, field in zip(fused, state, nodes)]
            du = [item[0] for item in both]
            own = [item[1] for item in both]
        elif nodes is None:
            du = [rhs(q) for rhs, q in zip(kernels.rhs, state)]
        else:
            du = [rhs(q, field) for rhs, q, field in zip(kernels.rhs, state, nodes)]
        if kernels.vis_order is not None and fused is None:
            own = [flux(q) for flux, q in zip(kernels.flux, state)]
        if lean:
            # 状态与 θ 节点场到此已读完（融合核同时给出 du 与 Ev）：后面的
            # 交换/散度只用 du、own，先把这两份放了。有输运方程或源项时还会读
            # state，保持原路径。融合核的 both 列表里还各攥着 (du, ev) 一对，
            # 不清掉的话交换完的 old ev 在散度阶段仍被引用，白占一份 12 分量场。
            nodes = None
            if fused is not None:
                both = None
            if not kernels.tur_rhs and not kernels.has_source:
                state = None
        if kernels.vis_order is not None:
            moved = swap_all(own, ev=True)
            if lean:
                own = None
                # 散度的 jit 直接输出合计的右端项，黏性分项不落地
                du = [total(ev, q) for total, ev, q in zip(kernels.divergence_sum, moved, du)]
                del own, moved
            else:
                part = [divergence(ev) for divergence, ev in zip(kernels.divergence, moved)]
                du = [a + b for a, b in zip(du, part)]
                viscous.append(dict(zip(names, part)))
                if audit:
                    fluxes.append(dict(zip(names, moved)))
        if kernels.tur_rhs:                        # turbulence transport RHS
            # Independent segment beside inviscid and viscous. inviscid_rhs and the
            # viscous segment only understand the 5 Euler components, so their du has
            # 5 rows; widen to the full variable axis (zeros for the transport rows)
            # and let the model own those rows.
            #
            # A model may own more than one row: SA returns one field, SST returns
            # (du_k, du_omega). The callback returns a tuple (or a single field for
            # one transport variable); rows are written starting at index 5.
            for number, fn in enumerate(kernels.tur_rhs):
                full = jnp.zeros_like(state[number], dtype=du[number].dtype)
                full = full.at[:du[number].shape[0]].set(du[number])
                extra = fn(state[number], dt)
                if not isinstance(extra, (tuple, list)):
                    extra = (extra,)
                for offset, field in enumerate(extra):
                    full = full.at[5 + offset].add(field)
                du[number] = full
        if kernels.has_source:                     # 单块的体积力、库的 source=：依次加在无粘和黏性之后
            for number, terms in enumerate(kernels.sources):   # 别用 index：那是 RK 的阶段号
                inner = kernels.blocks[number].grid.inner()
                for term in terms:
                    # 源项只加在内区：鬼胞由边界填充决定，不随源项变。加到鬼胞上会把"保持原值的出口
                    # 鬼层"（零状态）变成 ρ=0 而 ρE≠0，下一阶段通量分裂在那里除以零出 NaN
                    # 。做法是先把鬼胞那份清零再整份相加：内区的数值和
                    # 改前逐位相同，全零的源项也仍然和不传源项逐位相同。
                    added = jnp.zeros_like(state[number]).at[inner].set(term(state[number])[inner])
                    du[number] = du[number] + added
            # 源项加完，RHS 仍明确舍到 FP32
            du = [item.astype(jnp.float32) for item in du]
        if lean:
            state = None              # 这一阶段的准备态：读者都在本阶段，下一阶段开始以前放手
        else:
            force.append(dict(zip(names, du)))
            prepared.append(dict(zip(names, state)))
            audits.append(get_audit(ready, state))
        kept.append(du)               # 增量形式：这一阶段的右端项留到整步末尾（引用在 kept 里）
        if index == 0:
            if paired:
                first = [kernels.q1d(raw[n], carry[n], dt, du[n]) for n in range(count)]
            else:
                first = [kernels.q1d(raw[n], dt, du[n]) for n in range(count)]
            stage = first
            if lean:
                del du                # 第一阶段的右端项：q1 读完就没有读者了
        elif index == 1:
            if paired:
                second = [kernels.q2d(raw[n], carry[n], dt, kept[0][n], du[n]) for n in range(count)]
            else:
                second = [kernels.q2d(raw[n], dt, kept[0][n], du[n]) for n in range(count)]
            stage = second
            if lean:
                del du, first         # q2 读完：第一阶段的右端项和阶段态都没有读者了
    comp_final = None
    if paired:
        third, lo_out = [], []
        for n in range(count):
            q3, l3 = kernels.q3d(raw[n], carry[n], dt, kept[0][n], kept[1][n], kept[2][n])
            third.append(q3)
            lo_out.append(l3)
        comp_final = dict(zip(names, lo_out))
        del kept, carry, lo_out
        if lean:
            del du, second, raw      # q3 读完：整步起点、两个阶段态和第三阶段的右端项都放手
    else:
        third = [kernels.q3d(raw[n], dt, kept[0][n], kept[1][n], kept[2][n]) for n in range(count)]
        if lean:
            del du, second, raw          # q3 读完：整步起点、两个阶段态和第三阶段的右端项都放手
        del kept
    ready, state = get_ready(third, inlet_end.history) if inlet is not None else get_ready(third)
    if lean:
        del third, ready
        return StepTrace(final=dict(zip(names, state)), du=(), prepared=(), q1={}, q2={},
                         audits=(), inlet=inlet_end, cold=cold, lo=comp_final)
    prepared.append(dict(zip(names, state)))
    audits.append(get_audit(ready, state))
    return StepTrace(final=dict(zip(names, state)), du=tuple(force),
                     prepared=tuple(prepared), q1=dict(zip(names, first)),
                     q2=dict(zip(names, second)), audits=tuple(audits),
                     viscous=tuple(viscous), flux=tuple(fluxes),
                     inlet=inlet_end, cold=cold, lo=comp_final)


def whole_step(kernels: BlockKernels):
    """把 :func:`solve_step` 整个编成一个 jit，输入的缓冲捐出去：一块、没有接口的块集用它，一步只调度一次。

    和多块在宿主端逐段调度的是同一个 :func:`solve_step`，同一段指令；两边编法不同，末位可能差一点
    （FP32 下见过 1 个 ulp）。返回的守恒量带鬼胞，到下一步开始以前有效（输入的缓冲已经捐出去了）。

    数字滤波的块集（``kernels.digital`` 不是 ``None``）编出来的函数是 ``step(cons, dt, inlet) ->
    (场, 新入口状态, 各行的最小温度)``：cons 仍然捐出，入口的状态是数据类的不可变值，推进返回
    新的一份，不捐。

    two-float 模式多一个实参、也多交回一项：``step(cons, lo, dt) -> (场, 新低位)``（带数字滤波时
    ``step(cons, lo, dt, inlet) -> (场, 新低位, 新入口状态, 各行的最小温度)``），状态和低位都捐出去。
    """
    name = kernels.names[0]
    if config.mode() == config.MODE_TWO_FLOAT:
        if kernels.digital is not None:
            return jax.jit(
                lambda cons, lo, dt, inlet: (
                    lambda trace: (trace.final[name], trace.lo[name],
                                   trace.inlet, trace.cold))(
                    solve_step(kernels, {name: cons}, dt, inlet=inlet, lo={name: lo})),
                donate_argnums=(0, 1))
        return jax.jit(
            lambda cons, lo, dt: (lambda trace: (trace.final[name], trace.lo[name]))(
                solve_step(kernels, {name: cons}, dt, lo={name: lo})),
            donate_argnums=(0, 1))
    if kernels.digital is not None:
        return jax.jit(
            lambda cons, dt, inlet: (lambda trace: (trace.final[name], trace.inlet, trace.cold))(
                solve_step(kernels, {name: cons}, dt, inlet=inlet)),
            donate_argnums=(0,))
    return jax.jit(
        lambda cons, dt: solve_step(kernels, {name: cons}, dt).final[name], donate_argnums=(0,))


class DplurKernels:
    """DPLUR / DP2M 隐式推进的逐块 jit 内核与参数。

    数学核在 :mod:`solver`（:func:`solver.flux_jacobian_vec`、:func:`solver.dplur_pack`、
    :func:`solver.dplur_residual`、:func:`solver.dplur_relax`），这里只做逐块封装与调度：
    每块有 setup（对角预条件 + 残差 + δU^(0)）、pad（δU 补物理边界鬼胞）、relax（一次松弛）、
    apply（U^p + δU 后重新 prepare）和 rho_mean。带涡黏回调的块另用 :func:`flux_mu_t_kernel`
    （同一次 viscous_fluxes 返回 Ev 和内区 μ_t），把 μ_t 并入对角谱半径 μ_eff = μ + μ_t。
    单块走 :func:`whole_step_dplur` 整步 jit，多块走 :func:`dplur_step` 宿主逐段调度；
    两边调用的是同一批内核，数值逐位一致。
    """

    def __init__(self, built: BlockSet, kernels: BlockKernels, *, variant="dp2",
                 residual="bdf2", m_max=4, p_max=20, eps=1e-5):
        if variant not in ("dp2m", "dp2"):
            raise SetupError(f"unknown DPLUR variant {variant!r}; options: ('dp2m', 'dp2')")
        if residual not in ("bdf2", "cn"):
            raise SetupError(f"unknown DPLUR residual {residual!r}; options: ('bdf2', 'cn')")
        self.kernels = kernels
        self.built = built
        self.variant = variant
        self.residual = residual
        self.m_max = int(m_max)
        self.p_max = int(p_max)
        self.eps = float(eps)
        self.blocks = built.blocks
        self.names = list(kernels.names)
        self.count = len(self.blocks)
        self.gamma = built.gamma
        self.viscous = kernels.vis_order is not None
        self.hybrid = kernels.theta_nodes is not None
        self.metrics = [_device_metrics(built, block) for block in self.blocks]
        self.prepare = kernels.prepare
        self.rhs = kernels.rhs
        self.flux = kernels.flux if self.viscous else []
        # 有涡黏回调的块用 flux_mu_t_kernel：同一段 viscous_fluxes 顺带交回内区 μ_t，
        # 供对角谱半径 μ_eff = μ + μ_t；层流块仍走 kernels.flux（不额外算 μ_t）。
        self.mu_t_fns = list(kernels.mu_t_fns)
        self.flux_mu = [flux_mu_t_kernel(block, kernels.vis_order, built,
                                         mu_t_fn=self.mu_t_fns[number], prt=kernels.prt)
                        if self.viscous and self.mu_t_fns[number] is not None else None
                        for number, block in enumerate(self.blocks)]
        self.divsum = kernels.divergence_sum if self.viscous else []
        self.sources = kernels.sources
        self.has_source = kernels.has_source
        self.theta_nodes = kernels.theta_nodes
        self.swap = kernels.swap
        self.swap_ev = kernels.swap_ev
        self.swap_delta = kernels.swap_delta
        # 湍流输运方程（SA 1 行、SST 2 行）：DPLUR 里各自用标量对角预条件与标量邻点松弛，
        # 不并入 Euler 的 5 行 A·δU 块；回调来自 kernels.tur_fns（带 diag_fields 方法）。
        self.tur_rhs = list(kernels.tur_rhs)
        self.tur_fns = list(kernels.tur_fns)
        self.nvars = [block.grid.nvars for block in self.blocks]
        for number, block in enumerate(self.blocks):
            if block.grid.nvars > 5 and not self.tur_rhs:
                raise SetupError(
                    f"block {block.name!r} has {block.grid.nvars} variables but no turbulence "
                    "transport RHS was compiled; build the kernels with tur_rhs")
            if block.grid.nvars > 5 and not hasattr(self.tur_fns[number], "diag_fields"):
                raise SetupError(
                    f"block {block.name!r} needs a turbulence callback with diag_fields for DPLUR")
        self.setup = [self._setup_kernel(block, number)
                      for number, block in enumerate(self.blocks)]
        self.pad = [self._pad_kernel(block) for block in self.blocks]
        self.relax = [self._relax_kernel(block) for block in self.blocks]
        self.apply = [self._apply_kernel(block, number)
                      for number, block in enumerate(self.blocks)]
        self.rho_mean = [self._rho_mean_kernel(block) for block in self.blocks]

    def _setup_kernel(self, block, number):
        inner = block.grid.inner()
        spatial = inner[1:]
        nvars = block.grid.nvars
        gamma = self.gamma
        metrics = self.metrics[number]
        phys = block.execution.phys
        viscous = self.viscous
        residual = self.residual
        grid = block.grid
        axes = block.axes
        dxs = block.dxs
        tur_fn = self.tur_fns[number] if nvars > 5 else None
        ntrans = max(nvars - 5, 0)

        def setup(rhs_full, state_full, un_inner, uprev_inner, rhs_n_inner, mu_t_inner,
                  dt, first, dt_eff, c0):
            res5 = dplur_residual(rhs_full[:5][inner], state_full[:5][inner], un_inner[:5],
                                  uprev_inner[:5], dt, first, residual, rhs_n_inner[:5])
            inv_D, pack = dplur_pack(state_full[:5], grid, gamma, metrics, dxs, axes,
                                     dt_eff, c0, phys, viscous=viscous, mu_t=mu_t_inner)
            delta5 = res5 * inv_D[None]
            if ntrans == 0:
                return res5, delta5, (inv_D, pack, ())
            res_t = dplur_residual(rhs_full[5:][inner], state_full[5:][inner], un_inner[5:],
                                   uprev_inner[5:], dt, first, residual, rhs_n_inner[5:])
            diag = tur_fn.diag_fields(state_full)
            inv_ds, packs_t, deltas = [], [], []
            for row in range(ntrans):
                D_eff, slope = diag[row]
                inv_Dt, pack_t = dplur_transport_pack(
                    state_full[:5], grid, gamma, metrics, dxs, axes, dt_eff, c0, D_eff, slope)
                inv_ds.append(inv_Dt)
                packs_t.append(pack_t)
                deltas.append(res_t[row] * inv_Dt)
            res = jnp.concatenate([res5, res_t], axis=0)
            delta = jnp.concatenate([delta5, jnp.stack(deltas)], axis=0)
            return res, delta, (inv_D, pack, tuple(zip(inv_ds, packs_t)))

        return jax.jit(setup)

    def _pad_kernel(self, block):
        grid = block.grid
        faces = tuple(block.faces)

        def pad(delta_inner):
            return dplur_pad_delta(delta_inner, faces, grid)

        return jax.jit(pad)

    def _relax_kernel(self, block):
        grid = block.grid
        gamma = self.gamma
        axes = block.axes
        faces = tuple(block.faces)
        nvars = block.grid.nvars

        def relax(delta_full, res_inner, state_full, pack):
            out5 = dplur_relax(delta_full[:5], res_inner[:5], state_full[:5],
                               (pack[0], pack[1]), grid, gamma, axes)
            if nvars == 5:
                return dplur_zero_fixed_inner(out5, faces, grid)
            rows = [out5]
            for index, row in enumerate(range(5, nvars)):
                inv_Dt, pack_t = pack[2][index]
                out_r = dplur_relax_transport(
                    delta_full, row, res_inner[row], inv_Dt, pack_t, grid, axes)
                rows.append(out_r[None])
            out = jnp.concatenate(rows, axis=0)
            return dplur_zero_fixed_inner(out, faces, grid)

        return jax.jit(relax)

    def _apply_kernel(self, block, number):
        inner = block.grid.inner()
        prepare = self.prepare[number]

        def apply(state_full, delta_inner):
            updated = state_full.at[inner].add(delta_inner)
            if prepare is not None:
                updated = prepare(updated)
            return updated

        return jax.jit(apply)

    def _rho_mean_kernel(self, block):
        inner = block.grid.inner()

        def mean_rho(state_full):
            return jnp.mean(state_full[inner][0])

        return jax.jit(mean_rho)

    def _rhs_full(self, states):
        """一次空间残差 L(U)（无粘 + 粘性 + 源项），states 是已准备并交换过的各块状态。

        返回 ``(du, mu_ts)``：``du`` 是各块含鬼胞的右端项；``mu_ts`` 是各块内区 μ_t
        （层流或粘性关闭时该块为 ``None``），供对角谱半径把 μ_t 并入 μ_eff。
        """
        if self.hybrid:
            nodes = self.theta_nodes(states)
            du = [rhs(q, field) for rhs, q, field in zip(self.rhs, states, nodes)]
        else:
            du = [rhs(q) for rhs, q in zip(self.rhs, states)]
        mu_ts = [None] * self.count
        if self.viscous:
            ev = []
            for number, (flux, flux_mu, q) in enumerate(
                    zip(self.flux, self.flux_mu, states)):
                if flux_mu is not None:
                    ev_n, mu_ts[number] = flux_mu(q)
                else:
                    ev_n = flux(q)
                ev.append(ev_n)
            moved = self.swap_ev(*ev)
            du = [total(ev_b, du_b)
                  for total, ev_b, du_b in zip(self.divsum, moved, du)]
        if self.has_source:
            for number, terms in enumerate(self.sources):
                inner = self.blocks[number].grid.inner()
                for term in terms:
                    added = jnp.zeros_like(states[number]).at[inner].set(
                        term(states[number])[inner])
                    du[number] = du[number] + added
            du = [item.astype(jnp.float32) for item in du]
        if self.tur_rhs:
            # 湍流输运行（SA 第 5 行、SST 第 5/6 行）：真实半离散 RHS（dt=None，不用 RK3 的
            # 显式点隐式缩放）；破坏项的刚性由输运行对角里的 Patankar 斜率吸收。
            for number, fn in enumerate(self.tur_rhs):
                state = states[number]
                if state.shape[0] <= 5:
                    continue
                extra = fn(state, None)
                if not isinstance(extra, (tuple, list)):
                    extra = (extra,)
                full = jnp.zeros_like(state, dtype=du[number].dtype)
                full = full.at[:5].set(du[number][:5])
                for offset, field in enumerate(extra):
                    full = full.at[5 + offset].add(field)
                du[number] = full
        return du, mu_ts


def dplur_step(dplur: DplurKernels, cons: dict, hist: dict, dt, first):
    """多块 DPLUR 一个物理步（宿主逐段调度，与单块 :func:`whole_step_dplur` 同一批内核）。

    ``cons`` 是 {块名: U^n}（带鬼胞），``hist`` 是 {块名: U^{n-1}}（内区守恒量）。
    返回 ``(final, hist_new, converged, iters)``：``final`` 是收敛后的 U^{n+1}（已 prepare +
    跨块交换），``hist_new`` 是下一步要用的 U^{n-1}（即本步起点的内区 U^n），
    ``converged`` 是内迭代是否在 p_max 内收敛，``iters`` 是实际内迭代次数。
    """
    names = list(dplur.names)
    blocks = dplur.blocks
    inners = [block.grid.inner() for block in blocks]
    sizes = [block.grid.nk * block.grid.nj * block.grid.ni for block in blocks]
    states = [cons[name] for name in names]
    states = [prepare(q) if prepare is not None else q
              for prepare, q in zip(dplur.prepare, states)]
    states = list(dplur.swap(*states))
    un = [q[inner] for q, inner in zip(states, inners)]
    means = [float(fn(q)) for fn, q in zip(dplur.rho_mean, states)]
    rho0 = jnp.asarray(sum(m * n for m, n in zip(means, sizes)) / sum(sizes),
                       dtype=jnp.float32)
    dt_f = jnp.asarray(dt, dtype=jnp.float32)
    first_flag = jnp.asarray(first, dtype=jnp.int32)
    c0 = jnp.where(first_flag > 0, jnp.float32(1.0), jnp.float32(1.5))
    half = 0.5 if dplur.variant == "dp2m" else 1.0
    dt_eff = jnp.where(first_flag > 0, dt_f, dt_f * jnp.float32(half))
    rhs_n = None
    converged = False
    iters = 0
    for p in range(dplur.p_max):
        rhs, mu_ts = dplur._rhs_full(states)
        if dplur.residual == "cn":
            if p == 0:
                rhs_n = [jnp.array(item[inner]) for item, inner in zip(rhs, inners)]
            rhs_n_arg = rhs_n
        else:
            rhs_n_arg = un
        setup_out = [fn(rhs[i], states[i], un[i], hist[names[i]], rhs_n_arg[i], mu_ts[i],
                        dt_f, first_flag, dt_eff, c0)
                     for i, fn in enumerate(dplur.setup)]
        del mu_ts                      # 内区 μ_t 已并入 pack，松弛阶段不再需要
        res = [item[0] for item in setup_out]
        delta = [item[1] for item in setup_out]
        packs = [item[2] for item in setup_out]
        for _m in range(dplur.m_max):
            filled = [pad(d) for pad, d in zip(dplur.pad, delta)]
            moved = list(dplur.swap_delta(*filled))
            delta = [relax(mv, res[i], states[i], packs[i])
                     for i, (relax, mv) in enumerate(zip(dplur.relax, moved))]
        err = (sum(float(dplur_error(d, rho0, (d[5:], un[i][5:]) if d.shape[0] > 5 else None))
                   * n for i, (d, n) in enumerate(zip(delta, sizes))) / sum(sizes))
        states = [apply(q, d) for apply, q, d in zip(dplur.apply, states, delta)]
        states = list(dplur.swap(*states))
        iters = p + 1
        if err <= dplur.eps:
            converged = True
            break
    final = dict(zip(names, states))
    hist_new = dict(zip(names, un))
    return final, hist_new, converged, iters


def whole_step_dplur(dplur: DplurKernels):
    """单块 DPLUR 整步 jit：``step(cons, hist, dt, first) -> (cons_new, hist_new, converged, iters)``。

    整步在设备上一次调度：p 循环用 ``lax.while_loop``（收敛即停），每次内迭代的
    m_max 次松弛用 ``lax.fori_loop``，不重算通量。输入 ``cons`` 的缓冲捐出。
    ``hist`` 是内区 U^{n-1}（5, nk, nj, ni）；``first`` 非零表示首步 BDF1。
    """
    if dplur.count != 1:
        raise SetupError("whole_step_dplur needs a single-block block set")
    block = dplur.blocks[0]
    inner = block.grid.inner()
    prepare = dplur.prepare[0]
    setup = dplur.setup[0]
    pad = dplur.pad[0]
    relax = dplur.relax[0]
    apply = dplur.apply[0]
    m_max = int(dplur.m_max)
    p_max = int(dplur.p_max)
    eps = jnp.asarray(dplur.eps, dtype=jnp.float32)
    half = jnp.asarray(0.5 if dplur.variant == "dp2m" else 1.0, dtype=jnp.float32)
    cn = dplur.residual == "cn"

    def step(cons, hist, dt, first):
        un_inner = cons[inner]
        dt32 = jnp.asarray(dt, dtype=jnp.float32)
        first_flag = jnp.asarray(first, dtype=jnp.int32)
        c0 = jnp.where(first_flag > 0, jnp.float32(1.0), jnp.float32(1.5))
        dt_eff = jnp.where(first_flag > 0, dt32, dt32 * half)
        rho0 = jnp.mean(un_inner[0])
        state0 = prepare(cons) if prepare is not None else cons
        if cn:
            carry = (state0, jnp.int32(0), jnp.bool_(False), jnp.int32(0),
                     jnp.zeros_like(hist))
        else:
            carry = (state0, jnp.int32(0), jnp.bool_(False), jnp.int32(0))

        def cond(carry):
            return jnp.logical_not(carry[2]) & (carry[1] < p_max)

        def body(carry):
            state, p, _done, iters = carry[:4]
            rhs_n = carry[4] if cn else None
            rhs_list, mu_ts = dplur._rhs_full([state])
            rhs_full = rhs_list[0]
            mu_t_inner = mu_ts[0]
            if cn:
                rhs_n = jnp.where(p == 0, rhs_full[inner], rhs_n)
            res, delta, pack = setup(rhs_full, state, un_inner, hist,
                                     rhs_n if cn else un_inner, mu_t_inner,
                                     dt32, first_flag, dt_eff, c0)

            def relax_body(_i, delta_inner):
                filled = pad(delta_inner)
                return relax(filled, res, state, pack)

            delta = jax.lax.fori_loop(0, m_max, relax_body, delta)
            err = dplur_error(delta, rho0,
                              (delta[5:], un_inner[5:]) if delta.shape[0] > 5 else None)
            state_new = apply(state, delta)
            out = (state_new, p + 1, err <= eps, iters + 1)
            if cn:
                out = out + (rhs_n,)
            return out

        carry = jax.lax.while_loop(cond, body, carry)
        state_f, _p, done_f, iters_f = carry[:4]
        return state_f, un_inner, done_f, iters_f

    return jax.jit(step, donate_argnums=(0,))


def solve(kernels: BlockKernels, dt, steps: int, initial=None, order=None,
          audit=False, inlet=None, lo=None) -> list:
    """串行推进 ``steps`` 个整步，返回每一步的量。``initial`` 缺省是各块的默认初场。

    ``inlet`` 是数字滤波入口在 t₀ 的状态：
    ``kernels.digital`` 不是 ``None`` 时必须给，每一步把上一步交回的 ``trace.inlet`` 接下去；
    没开数字滤波时必须是 ``None``，路径与以前完全一样。

    ``comp`` 是「FP32 状态 + 补偿阶段更新」的起始补偿项 {块名: 数组}（缺省从零起）；这个策略下
    每一步把上一步交回的 ``trace.comp`` 接下去，别的策略下它一直是 ``None``。"""
    if kernels.digital is not None and inlet is None:
        raise SetupError("a digital-filter inlet must be carried through the steps: pass the "
                         "inlet state (for example started.inlet) to solve()")
    cons = initial if initial is not None else {
        block.name: block.cons0 for block in kernels.blocks}
    traces = []
    for _ in range(steps):
        trace = solve_step(kernels, cons, dt, order=order, audit=audit, inlet=inlet, lo=lo)
        traces.append(trace)
        cons = trace.final
        inlet = trace.inlet
        lo = trace.lo
    return traces


def _sidecar(mesh):
    """网格旁边的旁记 JSON。没有旁记文件时返回 None；内容不是对象时返回空字典。

    旁记文件在而内容读不出来是 ``SetupError``：悄悄当作没有，各块就按自己的轴长选
    坐标鬼层的规则，短块物理面旁的坐标会变。
    """
    path = Path(mesh).with_suffix(".json")
    try:
        note = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except Exception as exc:      # 语法坏了、读不了、嵌套太深：一律算旁记读不出来
        raise SetupError(f"the sidecar {path} of the multi-block mesh cannot be read: "
                         f"{exc}") from exc
    return note if isinstance(note, dict) else {}


def _block_list(blocks, note) -> dict:
    """检查点的块清单：每块的名字和尺寸。旁记记着等价单块的全局顶点数和各块的起止
    下标、并且与网格对得上时，把它们也记进去。

    对得上是指块名按顺序与网格的 zone 一致，每一块 ``stop − start`` 等于该块的尺寸。
    旁记里没有这些项，或者尺寸对不上时，只记名字和尺寸，不提示；旁记在、块名却对
    不上时另外打印一句提示。
    """
    sizes = [[block.grid.ni, block.grid.nj, block.grid.nk] for block in blocks]
    plain = [{"name": block.name, "size": size} for block, size in zip(blocks, sizes)]
    entries = note.get("blocks") if note else None
    names = ([entry.get("name") for entry in entries]
             if isinstance(entries, list) and all(isinstance(entry, dict) for entry in entries)
             else [])
    if names != [block.name for block in blocks]:
        if note:
            print("note: the block names in the sidecar of the multi-block mesh do not match the "
                  "zone order of the mesh; the checkpoint does not record the block positions")
        return {"blocks": plain}
    if ("global_vertices" in note and len(entries) == len(blocks)
            and all(_window(entry, size) for entry, size in zip(entries, sizes))):
        return {"global_vertices": list(note["global_vertices"]),
                "blocks": [dict(entry, size=size) for entry, size in zip(entries, sizes)]}
    return {"blocks": plain}


def _window(entry, size) -> bool:
    """旁记里这一块的起止下标是三个数，并且 ``stop − start`` 等于 ``size``。"""
    start, stop = entry.get("start"), entry.get("stop")
    if not (isinstance(start, list) and isinstance(stop, list)
            and len(start) == len(stop) == 3):
        return False
    return [b - a for a, b in zip(start, stop)] == size


def _global_sizes(mesh):
    """网格旁边的旁记 JSON 记着等价单块的全局顶点数时取它；没有旁记文件、或旁记里
    没记这一项时返回 None。

    旁记文件在而内容读不出来是 ``SetupError``，见 :func:`_sidecar`。
    """
    note = _sidecar(mesh)
    if note is None or "global_vertices" not in note:
        return None                               # 旁记里没记这一项
    whole = note["global_vertices"]
    reason = _why_not_sizes(whole)
    if reason is not None:
        raise SetupError(
            f"global_vertices={whole!r} in the sidecar {Path(mesh).with_suffix('.json')} of the "
            f"multi-block mesh is wrong: {reason}")
    return tuple(int(value) for value in whole)


def _why_not_sizes(whole) -> str | None:
    """``global_vertices`` 不是等价单块的全局顶点数 (Ni, Nj, Nk) 时返回原因，合格
    返回 None。合格的写法是三个 1 到 2³¹−1 的整数（CGNS 的下标范围是 32 位整数）；
    整数值的小数可以，字符串、布尔值都不算数字。"""
    if isinstance(whole, (str, bytes)) or not isinstance(whole, (list, tuple)):
        return "it must be a list of three positive integers"
    if len(whole) != 3:
        return f"it must have three numbers, got {len(whole)}"
    for value in whole:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            return f"{value!r} is not a number"
        if isinstance(value, numbers.Integral):    # 整数单独判：超大的转不成浮点数
            integral = value
        elif np.isfinite(value) and value == int(value):
            integral = int(value)
        else:
            return f"{value!r} is not an integer"
        if not 1 <= integral <= MAX_VERTICES:
            return f"{value!r} is not between 1 and {MAX_VERTICES}"
    return None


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
