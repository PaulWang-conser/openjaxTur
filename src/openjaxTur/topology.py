"""Multi-block CGNS topology validation and mesh sidecar helpers.

Pure-move split from :mod:`multiblock`; the names are re-exported there.
"""

from __future__ import annotations

import json
import numbers
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import mesh
from .axes import AXIS_NAMES, SIDES, side_axis
from .boundary import PERIODIC
from .errors import SetupError
from .mesh import (COORD_KEYS, CgnsError, CgnsZone, bc_kind, check_extent, face_axes,
                   side_of_face)


CUT, SELF = "cut", "self"             # 接口的类别：块间的普通切口、块内自连接（周期）
PHYSICAL, INTERFACE, PERIODIC_FACE = "physical", "interface", "periodic"   # 面的归类
GEOMETRY_RTOL = 1e-6        # 几何容差：两侧坐标最大绝对值（不小于 1）的相对值
GEOMETRY_ATOL = 1e-12       # 几何容差的下限
MIN_FACE_VERTICES = 7       # 物理面、块内周期面所在的轴：度量的单侧带
MIN_DONOR_VERTICES = 5      # 普通切口的供体在法向
MAX_VERTICES = 2**31 - 1    # 旁记里全局顶点数的上限：CGNS 的下标范围是 32 位整数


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
