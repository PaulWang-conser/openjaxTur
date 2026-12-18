"""块到设备的分配：拓扑邻接 + 负载均衡（自动），或显式指定（手动）。

只做主机端的规划，不碰 JAX 数组：:func:`assign_blocks` 返回每块用哪张可见设备（可见设备列表里
的下标），:func:`multiblock.build_blocks` 再按它把每块的数组放到对应设备上。

自动分配按设计笔记（``src/MULTIGPU/README.md`` §4.2）：先让邻近块尽量同卡（最小化跨卡接口
权重之和），再让各卡负载尽量均匀（最大/平均负载比不超过 :data:`BALANCE_LIMIT`，可行时）。
接口权重取接口段的顶点数；块负载取内区单元数 ``(ni-1)(nj-1)(nk-1)``。算法是确定性的：
块按邻接顺序（度最小的块起步做 BFS，邻块按接口权重降序、块号升序）排好，先用 DP 求最大段
负载最小的连续切分，再做块移动/交换的局部优化，按 ``(均衡违约, 跨卡权重, 最大-最小负载差)``
的字典序比较。
"""

from __future__ import annotations

from collections import deque

from .errors import SetupError

#: 自动分配允许的最大负载/平均负载比；块数少、怎么分都会超时取最小的违约。
BALANCE_LIMIT = 1.2


def block_loads(sizes):
    """每块的负载：内区单元数 ``(ni-1)(nj-1)(nk-1)``，至少 1。"""
    return [max(1, (int(ni) - 1) * (int(nj) - 1) * (int(nk) - 1))
            for ni, nj, nk in sizes]


def _edges(names, interfaces):
    """把接口列表收成无向边 ``[(a, b, weight)]``，块内自连接（周期）不算。

    ``interfaces`` 的每项是 ``(zone, donor_zone, points, kind)``；同一对块的多段接口
    权重累加。
    """
    index = {name: number for number, name in enumerate(names)}
    weights = {}
    for zone, donor, points, kind in interfaces:
        if kind == "self" or zone == donor:
            continue
        a, b = index[zone], index[donor]
        if a > b:
            a, b = b, a
        weights[(a, b)] = weights.get((a, b), 0) + max(1, int(points))
    return [(a, b, weight) for (a, b), weight in sorted(weights.items())]


def _order_blocks(n, edges):
    """块的邻接顺序：度最小的块起步做 BFS（邻块按权重降序、块号升序），不连通分量接后面。"""
    neighbours = [[] for _ in range(n)]
    for a, b, weight in edges:
        neighbours[a].append((b, weight))
        neighbours[b].append((a, weight))
    for items in neighbours:
        items.sort(key=lambda item: (-item[1], item[0]))
    degree = [len(items) for items in neighbours]
    first = min(range(n), key=lambda i: (degree[i], i))
    seen = [False] * n
    order = []
    for root in [first] + [i for i in range(n) if i != first]:
        if seen[root]:
            continue
        queue = deque([root])
        seen[root] = True
        while queue:
            node = queue.popleft()
            order.append(node)
            for nxt, _weight in neighbours[node]:
                if not seen[nxt]:
                    seen[nxt] = True
                    queue.append(nxt)
    return order


def _contiguous_split(order, loads, groups):
    """把 ``order`` 切成 ``groups`` 个非空连续段，最小化最大段负载；返回 ``[(lo, hi)]``。"""
    n = len(order)
    prefix = [0]
    for index in order:
        prefix.append(prefix[-1] + loads[index])
    inf = float("inf")
    best = [[inf] * (n + 1) for _ in range(groups + 1)]
    back = [[0] * (n + 1) for _ in range(groups + 1)]
    best[0][0] = 0.0
    for k in range(1, groups + 1):
        for i in range(k, n + 1):
            for j in range(k - 1, i):
                candidate = max(best[k - 1][j], prefix[i] - prefix[j])
                if candidate < best[k][i]:
                    best[k][i] = candidate
                    back[k][i] = j
    bounds = []
    i = n
    for k in range(groups, 0, -1):
        j = back[k][i]
        bounds.append((j, i))
        i = j
    return list(reversed(bounds))


def _auto_assign(n, loads, edges, groups):
    """自动分配：返回每块在 ``groups`` 张卡里的相对下标（0..groups-1）。"""
    total = sum(loads)
    order = _order_blocks(n, edges)
    assign = [0] * n
    for k, (lo, hi) in enumerate(_contiguous_split(order, loads, groups)):
        for position in range(lo, hi):
            assign[order[position]] = k

    def totals(values):
        out = [0] * groups
        for index, device in enumerate(values):
            out[device] += loads[index]
        return out

    def objective(values):
        sums = totals(values)
        mean = total / groups
        ratio = max(sums) / mean if mean > 0 else 1.0
        violation = max(0.0, ratio - BALANCE_LIMIT)
        cut = sum(weight for a, b, weight in edges if values[a] != values[b])
        return (round(violation, 12), cut, max(sums) - min(sums))

    counts = [0] * groups
    for device in assign:
        counts[device] += 1
    current = objective(assign)
    improved = True
    while improved:
        improved = False
        for index in range(n):
            source = assign[index]
            if counts[source] <= 1:          # 每张卡至少留一块
                continue
            for device in range(groups):
                if device == source:
                    continue
                assign[index] = device
                candidate = objective(assign)
                if candidate < current:
                    counts[source] -= 1
                    counts[device] += 1
                    current = candidate
                    improved = True
                    break
                assign[index] = source
            if improved:
                break
        if improved:
            continue
        for i in range(n):
            for j in range(i + 1, n):
                if assign[i] == assign[j]:
                    continue
                assign[i], assign[j] = assign[j], assign[i]
                candidate = objective(assign)
                if candidate < current:
                    current = candidate
                    improved = True
                    break
                assign[i], assign[j] = assign[j], assign[i]
            if improved:
                break
    return assign


def assign_blocks(names, sizes, interfaces, visible_count, gpus=None, assign=None):
    """校验并求每块的可见设备下标，返回 ``(chosen, info)``。

    ``names`` / ``sizes``：块名（按 CGNS zone 顺序）与顶点数 (ni, nj, nk)。
    ``interfaces``：``(zone, donor_zone, points, kind)`` 列表，只有 ``kind == "cut"`` 的
    块间接口算邻接。``visible_count``：JAX 看到的可见设备数
    （``len(jax.local_devices())``）。``gpus``：可用设备下标（可见设备列表的位置），
    None 表示全部可见设备。``assign``：None 或 ``"auto"`` 自动；序列按 zone 顺序给每块
    的设备下标；字典按块名给。手动给的设备下标必须落在 ``gpus``（或全部可见设备）里。
    """
    n = len(names)
    if n == 0:
        raise SetupError("parallel: the mesh has no blocks")
    if visible_count <= 0:
        raise SetupError("parallel: JAX reports no visible devices")
    usable = list(range(visible_count)) if gpus is None else [int(value) for value in gpus]
    if not usable:
        raise SetupError("parallel.gpus needs at least one device index")
    for value in usable:
        if value < 0 or value >= visible_count:
            raise SetupError(
                f"parallel.gpus lists device {value}, but JAX sees {visible_count} visible "
                f"device(s) (indices 0..{visible_count - 1})")
    if len(set(usable)) != len(usable):
        raise SetupError(f"parallel.gpus lists a device more than once: {usable}")
    if assign is None:
        assign = "auto"
    if isinstance(assign, str):
        if assign != "auto":
            raise SetupError(
                f"parallel.assign needs \"auto\", a list or an object, got {assign!r}")
        mode = "auto"
        if len(usable) == 1:
            chosen = [usable[0]] * n
        elif n <= len(usable):
            chosen = [usable[index] for index in range(n)]
        else:
            loads = block_loads(sizes)
            edges = _edges(names, interfaces)
            relative = _auto_assign(n, loads, edges, len(usable))
            chosen = [usable[index] for index in relative]
    else:
        mode = "manual"
        if isinstance(assign, dict):
            keys, expected = set(assign), set(names)
            missing = sorted(expected - keys)
            extra = sorted(keys - expected)
            if missing or extra:
                raise SetupError(
                    "parallel.assign must give exactly one device per block; "
                    f"missing {missing}, unknown {extra} (blocks: {names})")
            chosen = [int(assign[name]) for name in names]
        elif isinstance(assign, (list, tuple)):
            if len(assign) != n:
                raise SetupError(
                    f"parallel.assign has {len(assign)} entry(ies) but the mesh has {n} "
                    "block(s); give one device per block in zone order")
            chosen = [int(value) for value in assign]
        else:
            raise SetupError(
                f"parallel.assign needs \"auto\", a list or an object, got {type(assign).__name__}")
        allowed = set(usable)
        for name, value in zip(names, chosen):
            if value not in allowed:
                raise SetupError(
                    f"parallel.assign gives block {name!r} device {value}, which is not in "
                    f"parallel.gpus {usable}")
    loads = block_loads(sizes)
    edges = _edges(names, interfaces)
    totals = {}
    for value, load in zip(chosen, loads):
        totals[value] = totals.get(value, 0) + load
    index = {name: number for number, name in enumerate(names)}
    cut_points = sum(weight for a, b, weight in edges if chosen[a] != chosen[b])
    cut_interfaces = sum(
        1 for zone, donor, _points, kind in interfaces
        if kind == "cut" and chosen[index[zone]] != chosen[index[donor]])
    info = {"mode": mode, "usable": usable, "chosen": chosen, "loads": loads,
            "totals": totals, "cut_points": cut_points, "cut_interfaces": cut_interfaces}
    return chosen, info
