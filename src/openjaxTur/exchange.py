"""Multi-block exchange tables, collinear audit helpers and the device-aware mover.

Pure-move split from :mod:`multiblock`; the names are re-exported there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .axes import side_axis
from .boundary import LAP
from .errors import SetupError
from .mesh import CgnsError
from .topology import Interface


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


def _mover(devices, multi_device, plan, *, donate=False):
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
