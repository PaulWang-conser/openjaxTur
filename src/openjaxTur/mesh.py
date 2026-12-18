"""CGNS mesh layer: CGNS reading, per-face boundary description and curvilinear metrics.

- CGNS/HDF5 structured mesh reader: :func:`read_cgns_zones` turns each zone into a
  :class:`CgnsZone` (coordinates, boundary conditions, 1-to-1 connections) with structural
  validation only; :func:`zone_metadata` reads zone names/types/sizes without coordinates;
  :func:`one_zone` reads a single-block mesh. Only 3D Structured zones, vertex coordinates
  (``GridLocation=Vertex``) and ``GridConnectivity1to1_t`` are supported; ``Periodic_t``,
  ``CellCenter``, ``Rind``, ``PointList`` and general ``GridConnectivity_t`` are rejected.
- :class:`FaceBoundary`: read-only description of one face side (kind, execution source,
  one-sided difference-band flag), built by the reader and carried on every block.
- Curvilinear metrics: precompute Jacobian metrics from node coordinates:

    J = xi*yj*zk + yi*zj*xk + zi*xj*yk - zi*yj*xk - yi*xj*zk - xi*zj*yk
    Ajac = 1/J
    Akx = yj*zk - zj*yk,  Aky = zj*xk - xj*zk,  Akz = xj*yk - yj*xk
    Aix = yk*zi - zk*yi,  Aiy = zk*xi - xk*zi,  Aiz = xk*yi - yk*xi
    Asx = yi*zj - zi*yj,  Asy = zi*xj - xi*zj,  Asz = xi*yj - yi*xj

  where xi = d(x)/dxi, xj = d(x)/deta, xk = d(x)/dzeta; computational directions
  (i, j, k) map to (xi, eta, zeta), physical coordinates are (x, y, z). For a unit
  Cartesian metric Akx = Aiy = Asz = 1. Derivatives use CD6/CD8
  (``viscous.cd_along_axis``); ghost cells copy the nearest interior point.

Metric keys: Akx/Aky/Akz belong to computational i (xi), Aix/Aiy/Aiz to j (eta),
Asx/Asy/Asz to k (zeta); the trailing x/y/z is the physical component.
"""

from __future__ import annotations

from collections.abc import Mapping as MappingABC
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, Optional

import numpy as np
import jax.numpy as jnp

from .axes import AXIS_NAMES, normalize_side, side_axis
from .boundary import (FARFIELD, INFLOW, LAP, NONREFLECTING, OUTFLOW, PERIODIC, WALL,
                       dif_band)
from .viscous import cd_along_axis

METRIC_KEYS = ("Akx", "Aky", "Akz", "Aix", "Aiy", "Aiz",
               "Asx", "Asy", "Asz", "Ajac")
COORD_KEYS = ("Axx", "Ayy", "Azz")     # 坐标场的三个键，形状 (nk, nj, ni)
# 度量鬼层填法的版本：周期轴改成“取对侧内区”以后，旧的缓存（复制最近内点）作废；
# 第二阶段坐标鬼层做节点式周期延拓、周期面改中心差分，再升一版。
_METRIC_GHOST_MODE = "periodic-shift-v2"


# 度量场由 cd_along_axis 输出（与坐标场同形），鬼胞由 _edge_ghosts 统一填：周期轴取
# 对侧内区、非周期轴复制最近内点。周期轴的鬼层度量会被全场分裂通量读到（七点模板跨缝），
# 所以那里必须是**对侧**的值，不能按本侧边界点复制。


class DegenerateMeshError(ValueError):
    """网格退化或折叠：内区的坐标或 J 不是有限数、J 为 0、1/J 在度量的精度下不是有限数、J 在这一块里
    变号，或内区相邻的点重合、单元零体积、单元局部翻转。"""


def _mean_edges(a, axis):
    """每个内区单元沿 ``axis`` 方向的平均棱向量：四个平行棱的差的平均（等于单元两个面心之差）。
    单元的八个顶点都是内区的点（起点 ``LAP..-LAP-2``，终点 ``LAP+1..-LAP-1``），不碰鬼胞。"""
    others = [other for other in range(3) if other != axis]
    total = 0.0
    for first in (0, 1):
        for second in (0, 1):
            low, high = [None, None, None], [None, None, None]
            low[axis], high[axis] = slice(LAP, -LAP - 1), slice(LAP + 1, -LAP)
            for other, offset in zip(others, (first, second)):
                low[other] = high[other] = slice(LAP + offset, -LAP - 1 + offset)
            total = total + (a[tuple(high)] - a[tuple(low)])
    return 0.25 * total


def _local_geometry(whole, reference):
    """单元局部几何的检查：内区相邻的两个点不能重合；每个单元中心处三个方向的
    平均棱向量的混合积不能是 0（零体积），也不能和这一块的方向（``reference``：节点 J 的符号）相反
    （局部翻转）。高阶的节点差分会平滑掉局部的坐标异常，这两样查得出。

    返回 (坏点的掩码或 None, 取原因的函数或 None)。掩码按内区下标 (k, j, i) 标出单元的起点（或重合
    两点里靠前的那个点）。只用"是不是有限数、是不是 0、符号"判断，没有绝对阈值。"""
    x, y, z = whole
    for axis in range(3):
        low, high = [slice(LAP, -LAP)] * 3, [slice(LAP, -LAP)] * 3
        low[axis], high[axis] = slice(LAP, -LAP - 1), slice(LAP + 1, -LAP)
        low, high = tuple(low), tuple(high)
        same = (x[high] == x[low]) & (y[high] == y[low]) & (z[high] == z[low])
        if same.any():
            return same, lambda k, j, i: "two adjacent interior grid points coincide"
    xi, eta, zeta = (tuple(_mean_edges(a, axis) for axis in (2, 1, 0)) for a in whole)
    jac = (xi[0] * (eta[1] * zeta[2] - eta[2] * zeta[1])
           - eta[0] * (xi[1] * zeta[2] - xi[2] * zeta[1])
           + zeta[0] * (xi[1] * eta[2] - xi[2] * eta[1]))
    broken = ~np.isfinite(jac)
    zero = ~broken & (jac == 0)
    flipped = ~broken & (jac != 0) & ((jac > 0) != reference)
    if not (broken | zero | flipped).any():
        return None, None

    def reason(k, j, i):
        if broken[k, j, i]:
            return "the geometry of a cell is not finite"
        if zero[k, j, i]:
            return "a cell has zero volume"
        return "a cell is flipped (its local orientation is opposite to the block's)"

    return broken | zero | flipped, reason


def _check_jacobian(coords, shape, J, where):
    """启动时的网格检查：内区的坐标和 J 必须是有限数、J 不能为 0、1/J 在度量的精度下
    要有限，一块里 J 不能变号（折叠）。只用"是不是有限数、是不是 0、符号"判断，没有绝对阈值，薄而
    有效的拉伸网格照样通过。节点差分的 J 查不出局部的重合和翻转，再查单元局部几何（:func:`_local_geometry`）。
    有问题时报出第一个坏点。坐标用主机上的输入场（按 ``shape`` 广播），J 取回主机算，不占显卡。"""
    inner = (slice(LAP, -LAP),) * 3
    whole = [np.broadcast_to(np.asarray(coords[key], dtype=np.float64), shape) for key in COORD_KEYS]
    x, y, z = (field[inner] for field in whole)
    jac = np.asarray(J)[inner]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        reciprocal = np.isfinite(1.0 / jac)          # Ajac = 1/J 就是这样存下来的
    finite = (np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
              & np.isfinite(jac) & (jac != 0) & reciprocal)
    positive = jac > 0
    if finite.all() and (positive.all() or (~positive).all()):
        bad, reason_of = _local_geometry(whole, bool(positive.flat[0]))
        if bad is None:
            return
        k, j, i = (int(value) for value in np.argwhere(bad)[0])
        reason = reason_of(k, j, i)
    else:
        reference = positive.flat[int(np.argmax(finite.flat))] if finite.any() else True
        bad = ~finite | (positive != reference)
        k, j, i = (int(value) for value in np.argwhere(bad)[0])
        if (not (np.isfinite(x[k, j, i]) and np.isfinite(y[k, j, i]) and np.isfinite(z[k, j, i]))
                or not np.isfinite(jac[k, j, i]) or jac[k, j, i] == 0):
            reason = "the coordinates or J are not finite, or J is zero"
        elif not reciprocal[k, j, i]:
            reason = "1/J is not finite in the precision of the metrics"
        else:
            reason = "J changes sign inside the block (folded mesh)"
    raise DegenerateMeshError(
        f"degenerate or folded mesh{(' in ' + where) if where else ''}: the first bad interior "
        f"point is at (k, j, i) = ({k}, {j}, {i}): {reason}; x = {float(x[k, j, i])!r}, "
        f"y = {float(y[k, j, i])!r}, z = {float(z[k, j, i])!r}, J = {float(jac[k, j, i])!r}")


def compute_metrics_from_coords(coords: dict, dxs, order=6,
                                jac_bound=(1, 1, 1),
                                periodic=(True, False, True),
                                side_flags=None, where="", check=True,
                                periodic_central=False):
    """由坐标场（含鬼胞）计算度量。coords: {"Axx","Ayy","Azz"}，计算轴序 (k,j,i)。

    dxs: 三轴参考步长 (hx, hy, hz)——注意是计算空间步长（均匀网格索引间距），
    不是物理 x 方向步长。返回 METRIC_KEYS 的度量场 dict（含鬼胞）。

    jac_bound: 计算 i/j/k 三标志（默认 (1, 1, 1)）。为 1 的轴，每侧 LAP 层
    坐标导数覆盖成单侧公式（见 viscous.band_one_sided）。只有全 0 时才
    与全场中心 CD6 逐位相同。

    periodic: 各计算轴 (i, j, k) 的周期标志，**按计算方向 (i, j, k) 给出**，与
    :func:`pad_coords` 同一约定（数组轴是 (k, j, i)）。周期轴的度量鬼胞取对侧内区
    （见 :func:`_edge_ghosts`），非周期轴复制最近内点。周期轴的坐标鬼胞另由
    :func:`pad_coords` 填。

    periodic_central: 给出时周期轴的边界带**不走单侧公式、改用中心差分**。只在坐标鬼层已经做过节点式周期延拓（:func:`shift_periodic_coords`）时
    才能开：单侧公式只用内点，缝旁 4 层是 1/2/4/6 阶（实测二阶）；坐标延拓以后跨缝连续，
    中心差分让缝旁 4 层也达到六阶（实测收敛比 63.6–63.9×）。坐标鬼层**没有**延拓时开它，
    跨缝的中心模板读到跳一个周期的坐标，误差 O(1) 且不随加密下降——所以默认关闭，由
    调用方在做过延拓之后显式打开。

    side_flags: 每个计算轴一对 (低侧, 高侧) 的 0/1 标志，给出时优先于
    jac_bound，逐侧决定边界带用不用单侧公式。多块路径用它：切口一侧是 0
    （两侧都是内点，走中心模板），物理面和块内周期面一侧是 1。不给出时行为不变。
    where: 报错时点明是哪一块（块名）；check=False 时不做退化/折叠检查（只给故意造坏场的测试用）。
    """
    # 坐标场可能只在一个轴上有变化（如 y=y(j) 给成 (1,ny+2L,1)），先广播成同形
    shape = np.broadcast_shapes(*(np.shape(v) for v in coords.values()))
    Axx, Ayy, Azz = (jnp.broadcast_to(jnp.asarray(coords[k]), shape)
                     for k in ("Axx", "Ayy", "Azz"))
    # 标量数组轴 (k,j,i)=(0,1,2)；计算方向 (i,j,k) 对应 dxs[0..2]
    # 每项 (array_axis, dxs_index, jac_bound_index)
    combos = ((2, 0, 0), (1, 1, 1), (0, 2, 2))

    def deriv(f, axis, hidx, jbidx):
        """计算一个坐标导数，并按对应方向两侧的标志切换边界带公式。"""
        # 周期轴两侧都不是物理边界：坐标鬼层已延拓，中心模板直接跨缝。内区不足 LAP+1 个点的
        # 周期轴没有做节点式延拓（shift_periodic_coords 回退环绕），中心模板会读到跳一个周期的
        # 坐标，所以那一轴仍按下面的标志走单侧带——和 _edge_ghosts 的短轴回退同一个条件。
        if (periodic_central and periodic[jbidx]
                and (shape[axis] - 2 * LAP) >= LAP + 1):
            bound = (0, 0)
        elif side_flags is not None:
            bound = (int(side_flags[jbidx][0]), int(side_flags[jbidx][1]))
        else:
            b = int(jac_bound[jbidx]) if jac_bound else 0
            bound = (b, b)
        return cd_along_axis(f, axis, dxs[hidx], order, bound=bound)

    xi, xj, xk = (deriv(Axx, *c) for c in combos)
    yi, yj, yk = (deriv(Ayy, *c) for c in combos)
    zi, zj, zk = (deriv(Azz, *c) for c in combos)
    del Axx, Ayy, Azz               # 广播出的坐标场只有导数这一个读者，放掉

    # 算一个、取回一个、放掉一个：九个导数互相都要用，先都算出来；
    # 十个度量照现在的式子逐个算，算完立刻 _edge_ghosts、np.array 取回主机、放掉显卡上的
    # 引用，再算下一个——显卡上任何时刻只有一份度量的中间量活着，装配的瞬时峰值不再随
    # 十个度量和它们的中间量一起涨。运算和顺序都不动：每个度量用的还是同一批导数、同一
    # 个式子（各是一次乘、一次减），取回主机是精确拷贝，逐位不变。J 要九个导数都在，放
    # 最后算；Ajac 跟着。
    cofactors = (
        ("Akx", lambda: yj * zk - zj * yk),
        ("Aky", lambda: zj * xk - xj * zk),
        ("Akz", lambda: xj * yk - yj * xk),
        ("Aix", lambda: yk * zi - zk * yi),
        ("Aiy", lambda: zk * xi - xk * zi),
        ("Aiz", lambda: xk * yi - yk * xi),
        ("Asx", lambda: yi * zj - zi * yj),
        ("Asy", lambda: zi * xj - xi * zj),
        ("Asz", lambda: xi * yj - yi * xj),
    )
    host = {key: np.array(_edge_ghosts(formula(), periodic=periodic,
                                          node_periodic=periodic_central))
            for key, formula in cofactors}
    J = (xi * yj * zk + yi * zj * xk + zi * xj * yk
         - zi * yj * xk - yi * xj * zk - xi * zj * yk)
    if check:
        _check_jacobian(coords, shape, J, where)
    host["Ajac"] = np.array(_edge_ghosts(1.0 / J, periodic=periodic,
                                            node_periodic=periodic_central))
    return {key: host[key] for key in ("Ajac", "Akx", "Aky", "Akz",
                                       "Aix", "Aiy", "Aiz", "Asx", "Asy", "Asz")}


def _edge_ghosts(a, lap=None, periodic=(False, False, False), node_periodic=False):
    """填含鬼胞的度量场：周期轴取对侧内区，其余轴复制最近内点。

    ``periodic`` 按计算方向 (i, j, k) 给出，与 :func:`pad_coords` 同一约定
    （数组轴是 (k, j, i)，所以数组轴 ``ax`` 对应 ``periodic[2 - ax]``）。

    **周期轴取对侧内区、并跳过首末那个重复点**（节点式）：无粘的分裂通量是在
    含鬼胞的整个数组上逐点算的（``solver._rhs_along_axis`` 把整场度量交给 ``steger_warming``），
    面重构的七点模板会读到缝外 LAP 层。那里状态鬼胞是**对侧**的、度量若复制**本侧**边界点，
    两者就不是同一物理点的量；横向网格尺度沿周期方向变化时，这个错配不随网格加密消失
    。

    节点式（``node_periodic=True``，CGNS 网格）下周期轴的首点与末点是**同一个物理点**，
    所以鬼层必须跳过它：低侧 ← ``[n-2·lap-1, n-lap-1)``（内区倒数第 lap+1 .. 2 层），
    高侧 ← ``[lap+1, 2·lap+1)``（内区第 2 .. lap+1 层）。不跳点会把重复的末点当成 ξ=1−h
    处的值，缝上错一格：实测延拓一个周期函数再沿周期轴做 CD6，缝上误差 3.87（O(1)、不随
    加密下降），跳点后 4.0e-08（与内区同阶、六阶）。坐标鬼层用 :func:`shift_periodic_coords`
    同一条规则，状态鬼层在 ``boundary._fill_face_halos`` 里也按它填。

    格心口径（``node_periodic=False``，内置算例的均匀直角网格）首末点不重合、周期长度是
    n·h，环绕全部内区层才对：低侧 ← ``[n-2·lap, n-lap)``、高侧 ← ``[lap, 2·lap)``。两种
    约定从坐标本身分不出来（间距模式相同、首末差都是 (n−1)·h），所以由调用方声明：
    ``compute_metrics_from_coords`` 用 ``periodic_central`` 一起传下来——节点式路径两个都开，
    内置算例两个都不开。

    内区不足 ``lap+1`` 个点时即使声明了节点式也回退环绕：跳点要跳过首末重复点，至少要有
    lap+1 个内点。短周期轴只出现在内置算例里（CGNS 多块路径的拓扑校验要求每个面的法向
    至少 7 个点），它们本来就是格心口径。

    非周期轴复制最近内点：非周期面的内区导数由边界单侧带覆盖、不读鬼胞，这里
    留一个有限值只为 ``0 * Ajac`` 不产生 nan。各轴按 ax=0,1,2 递进地读**已经填过的**数组，不回到原始输入：
    后一个轴取的那一层里，前一个轴的鬼层部分必须是已修好的值，否则未填的
    ``1/J = inf`` 会从棱柱区漏进鬼层（``stair`` 的短块上就是这样）。
    """
    lap = LAP if lap is None else lap
    for ax in range(3):
        n = a.shape[ax]
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[ax] = slice(0, lap)
        hi[ax] = slice(n - lap, n)
        if periodic[2 - ax]:
            # 节点式（node_periodic）：首末内点是同一个物理点，鬼层跳过它。
            # 内区不足 lap+1 个点、或没声明节点式时环绕全部内区层（内置算例的均匀直角网格
            # 是格心口径、首末点不重合，环绕才对；CGNS 多块路径的拓扑校验要求每个面法向
            # 至少 7 个点，所以短周期轴只会出现在内置算例里）。
            skip = node_periodic and (n - 2 * lap) >= lap + 1
            low_src = [slice(None)] * 3
            high_src = [slice(None)] * 3
            if skip:
                low_src[ax] = slice(n - 2 * lap - 1, n - lap - 1)
                high_src[ax] = slice(lap + 1, 2 * lap + 1)
            else:
                low_src[ax] = slice(n - 2 * lap, n - lap)
                high_src[ax] = slice(lap, 2 * lap)
            src_lo = a[tuple(low_src)]
            src_hi = a[tuple(high_src)]
        else:
            src_lo = jnp.expand_dims(jnp.take(a, lap, axis=ax), ax)
            src_hi = jnp.expand_dims(jnp.take(a, n - lap - 1, axis=ax), ax)
        a = a.at[tuple(lo)].set(src_lo)
        a = a.at[tuple(hi)].set(src_hi)
    return a


def periodic_vector(coords, axis):
    """从**含鬼胞**的坐标场读一条周期轴的周期向量 `T`（节点式：`T = X(末内点) − X(首内点)`）。

    ``coords`` 是 ``{"Axx","Ayy","Azz"}``（三个分量会先广播成同形），``axis`` 是数组轴
    （0=k、1=j、2=i）。有限差分程序的坐标就是网格节点：周期轴的首点与末点相差恰好一个
    周期向量、是**同一个物理点**，所以 ``T`` 直接由末点减首点给出，不需要任何配置。

    返回按分量给的 dict：每个横向位置一个向量（周期轴那一维长度为 1）。**逐点读、不要求
    整张面上是同一个向量**——纯平移周期的网格逐点相同；弯入口这类横向坐标随周期方向偏移的
    网格逐点不同。两种都是合法的周期网格，都按各自的 ``T`` 延拓。

    三个分量按 ``np.broadcast_to`` 广播成同形（分量可以只在一个轴上有变化，如 y=y(j) 给成
    ``(1, ny+2LAP, 1)``）。内区一个点都没有时报错（``T`` 无从读起）；内区不足 ``LAP+1``
    个点时 ``T`` 仍读得出，但 :func:`shift_periodic_coords` 不给那一轴做延拓（回退环绕）。
    """
    shape = np.broadcast_shapes(*(np.shape(v) for v in coords.values()))
    size = shape[axis]
    if size < 2 * LAP + 1:
        raise ValueError(f"periodic axis {axis} has no interior point (size {size} including the "
                         f"{LAP} ghost layers on each side), the periodic vector cannot be read")
    first, last = [slice(None)] * 3, [slice(None)] * 3
    first[axis], last[axis] = slice(LAP, LAP + 1), slice(size - LAP - 1, size - LAP)
    whole = {key: np.broadcast_to(np.asarray(coords[key], dtype=np.float64), shape)
             for key in COORD_KEYS}
    return {key: whole[key][tuple(last)] - whole[key][tuple(first)] for key in COORD_KEYS}


def shift_periodic_coords(coords, periodic=(True, False, True)):
    """把周期轴的坐标鬼层改成**节点式周期延拓**。

    ``coords`` 是 :func:`pad_coords` 出来的含鬼胞坐标场。``pad_coords`` 的周期环绕只拷原值、
    不平移，缝上坐标直接跳一个周期；跨缝的中心差分读到这样的坐标，误差 O(1) 且不随加密
    下降。本函数把周期轴的鬼层重写成**跳过重复点**的延拓：

    * 低侧鬼层 = 内区倒数第 ``LAP+1 .. 2`` 层 − ``T``（最外层用最靠里的那层）；
    * 高侧鬼层 = 内区第 ``2 .. LAP+1`` 层 + ``T``；
    * ``T`` 逐点从坐标读（:func:`periodic_vector`）：每个横向位置用它自己的周期向量，不要求
      整张面上是同一个向量——纯平移周期逐点相同，弯入口这类横向坐标随周期方向偏移的网格
      逐点不同，两种都按各自的 ``T`` 延拓。

    节点式下首末内点是同一个物理点，所以鬼层必须跳过它；平移之后跨缝的坐标连续，周期面
    才能改用中心差分（实测：缝旁 4 层由单侧带的二阶升到六阶，收敛比 63.6–63.9×）。

    非周期轴不动；周期向量为零的轴（退化坐标维度）也照常写，等价于原来的环绕。

    **内区不足 ``LAP+1`` 个点的周期轴不做延拓**（保持 ``pad_coords`` 的环绕，不报错）：跳点要
    跳过首末重复点，至少要有 ``LAP+1`` 个内点。短周期轴只出现在内置算例里（CGNS 多块路径的
    拓扑校验要求每个面的法向至少 7 个点），它们本来就是格心口径、环绕才对。
    """
    shape = np.broadcast_shapes(*(np.shape(v) for v in coords.values()))
    out = {key: np.array(np.broadcast_to(np.asarray(value, dtype=np.float64), shape))
           for key, value in coords.items()}
    for axis, per in zip((2, 1, 0), periodic):
        if not per or shape[axis] - 2 * LAP < LAP + 1:
            continue
        size = shape[axis]
        T = periodic_vector(out, axis)
        # 各轴从**已经改写过的**数组读（和 _edge_ghosts 同一个顺序约定）：后一个轴的源层里
        # 前一个轴的鬼层部分必须已经是延拓好的值。
        lo_src, hi_src = [slice(None)] * 3, [slice(None)] * 3
        lo_src[axis] = slice(size - 2 * LAP - 1, size - LAP - 1)
        hi_src[axis] = slice(LAP + 1, 2 * LAP + 1)
        lo_dst, hi_dst = [slice(None)] * 3, [slice(None)] * 3
        lo_dst[axis], hi_dst[axis] = slice(0, LAP), slice(size - LAP, size)
        for key in COORD_KEYS:
            shift = T[key]
            out[key] = out[key].copy()
            out[key][tuple(lo_dst)] = out[key][tuple(lo_src)] - shift
            out[key][tuple(hi_dst)] = out[key][tuple(hi_src)] + shift
    return out


def pad_coords(arr, periodic=(True, False, True), lengths=None):
    """按 IPERIODIC 给坐标场补 LAP 层鬼胞（与 `pad_to_lap` 的边缘复制不同）。

    periodic 按计算方向 (i, j, k) 给出，数组轴是 (k, j, i)；周期轴取**对侧内区**
    ，
    非周期轴做**奇镜像外推**：从壁向外第 r 层
    ghost = 2·p0 − p_r（p0 为首个物理点，r=1..LAP）。

    非周期轴不用边缘复制——鬼胞坐标恒定会使近壁 ∂y/∂j=0、
    度量在壁面带崩坏（sin(y) 检验：内区精确 1.0000、近壁带比值
    偏至 15.7）。线性外推对线性/缓变坐标精确。

    周期轴在这里只环绕原值、**不平移**（缝上坐标跳一个周期）；要让跨缝坐标连续，
    pad 之后再调 :func:`shift_periodic_coords` 做节点式周期延拓。

    lengths: 每个计算轴 (i, j, k) 给一个轴长，非周期轴按它选规则：不短于
    2·LAP 用奇镜像，否则边缘复制。缺省用数组自己的轴长。多块路径把等价单块
    的轴长传进来，物理面旁的坐标鬼层就与单块相同。
    """
    out = arr
    for index, (axis, per) in enumerate(zip((2, 1, 0), periodic)):
        n = out.shape[axis]
        if per and LAP >= n:
            raise ValueError(f"periodic axis {axis} has length {n} < LAP={LAP}, cannot wrap around "
                             f"to fill ghost cells")
        if per:
            lo = np.take(out, np.arange(n - LAP, n), axis=axis)
            hi = np.take(out, np.arange(0, LAP), axis=axis)
        elif (n if lengths is None else lengths[index]) < 2 * LAP:
            # 短轴（退化坐标维度）：无足够内点做外推，回退边缘复制
            lo = np.take(out, np.zeros(LAP, dtype=int), axis=axis)
            hi = np.take(out, np.full(LAP, n - 1), axis=axis)
        else:
            # 奇镜像外推：ghost[i] = 2·p0 − p_in[i+1]
            # （i=0 最外→用第 LAP 个内点；i=LAP−1 最内→用次内点）。
            # 均匀网格给出真·等差延拓 [p0−LAP·h … p0−h]。
            head = np.take(out, np.arange(0, LAP + 1), axis=axis)
            tail = np.take(out, np.arange(n - LAP - 1, n), axis=axis)
            lo = 2.0 * np.take(head, [0], axis=axis) - np.flip(
                np.take(head, np.arange(1, LAP + 1), axis=axis), axis=axis)
            hi = 2.0 * np.take(tail, [LAP], axis=axis) - np.flip(
                np.take(tail, np.arange(0, LAP), axis=axis), axis=axis)
        out = np.concatenate([lo, out, hi], axis=axis)
    return out



_VALID_KINDS = (PERIODIC, OUTFLOW, NONREFLECTING, WALL, INFLOW, FARFIELD)
_VALID_THERMAL = (None, "isothermal", "adiabatic")
_EXEC_HALO = "halo"
_EXEC_CALLBACK = "callback"
_EXEC_CALLBACK_HALO = "callback+halo"


@dataclass(frozen=True)
class FaceBoundary:
    """One face side of a block.

    side: canonical six-side name ``"i-"``/``"i+"``/``"j-"``/``"j+"``/``"k-"``/``"k+"``.
    axis: computational direction 0/1/2, i.e. i/j/k (xi/eta/zeta).
    kind: boundary kind (periodic/outflow/wall/inflow/farfield/nonreflecting).
    executor: execution source, ``halo`` = ghost-layer fill, ``callback`` =
        user callback, ``callback+halo`` = both.
    dif_band: whether the one-sided DIF_BOUND face-flux/derivative band is on.
    detail: human-readable note, not used in execution.
    node_periodic: whether the grid on a periodic face is node-based (first and
        last points coincide); only then do state/Ev ghost layers skip the
        duplicated end point. Default False wraps the full interior layer.
    """

    side: str
    axis: int
    kind: str
    executor: str
    dif_band: bool
    detail: str = ""
    thermal: Optional[str] = None
    node_periodic: bool = False
    params: Mapping = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self):
        side = normalize_side(self.side)
        if self.axis not in (0, 1, 2):
            raise ValueError(f"axis must be 0/1/2, got {self.axis!r}")
        if side[0] != AXIS_NAMES[self.axis]:
            raise ValueError(f"side={side} does not match axis={self.axis}")
        object.__setattr__(self, "side", side)
        if self.kind not in _VALID_KINDS:
            raise ValueError(f"kind must be one of {_VALID_KINDS}, got {self.kind!r}")
        if self.executor not in (_EXEC_HALO, _EXEC_CALLBACK, _EXEC_CALLBACK_HALO):
            raise ValueError(f"unknown executor: {self.executor!r}")
        if self.thermal not in _VALID_THERMAL:
            raise ValueError(f"unknown thermal: {self.thermal!r}")
        if not isinstance(self.params, MappingABC):
            raise ValueError(f"params must be a mapping, got {self.params!r}")
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))


_BC_OUTFLOW = ("BCExtrapolate", "BCOutflow", "BCOutflowSubsonic")
# 项目约定：BCOutflowSupersonic 表示无反射出口（SIDS 字面是"全部外推"，与此不同）。
_BC_NONREFLECTING = ("BCOutflowSupersonic",)
_BC_WALL = ("BCWall",)
_BC_SYMMETRY = ("BCSymmetryPolar",)
_BC_INFLOW = ("BCInflow",)
_BC_FARFIELD = ("BCFarfield",)

class CgnsError(ValueError):
    """CGNS 结构、索引或执行子集错误；消息带 zone/patch 名。"""


@dataclass(frozen=True)
class CgnsBC:
    """一个 ``ZoneBC_t`` 下的 ``BC_t`` 原始 patch。"""

    name: str
    bc_type: str
    point_range: tuple[tuple[int, int, int], tuple[int, int, int]]
    family: str | None = None
    original_type: str | None = None


@dataclass(frozen=True)
class CgnsZoneMeta:
    """``Zone_t`` 节点的名字、类型和尺寸；不读坐标。

    入口判定用 ``problem``：zone 不是 ``Structured``、或尺寸读不出来时，它记着原因，
    与读取器的报错是同一句话；这时读不出的那几项是 None。
    """

    name: str
    zone_type: str | None
    vertex_size: tuple[int, int, int] | None
    cell_size: tuple[int, int, int] | None
    problem: str | None = None


@dataclass(frozen=True)
class CgnsConnection:
    """一个 ``GridConnectivity1to1_t``；索引已转为 0-based 闭区间。"""

    name: str
    donor_zone: str
    point_range: tuple[tuple[int, int, int], tuple[int, int, int]]
    point_range_donor: tuple[tuple[int, int, int], tuple[int, int, int]]
    transform: tuple[int, int, int]


@dataclass(frozen=True)
class CgnsZone:
    """一个结构化 CGNS zone 的原始读取结果。

    ``vertex_size`` 保持 CGNS 的 ``(ni,nj,nk)`` 顺序；``coords`` 的数组按
    ``(nk,nj,ni)`` 存放，与仓库现有计算轴序一致。
    """

    name: str
    vertex_size: tuple[int, int, int]
    cell_size: tuple[int, int, int]
    coords: Mapping[str, np.ndarray]
    bcs: tuple[CgnsBC, ...]
    connections: tuple[CgnsConnection, ...]

    @property
    def ni(self) -> int:
        """计算 i 方向离散点数。"""
        return self.vertex_size[0]

    @property
    def nj(self) -> int:
        """计算 j 方向离散点数。"""
        return self.vertex_size[1]

    @property
    def nk(self) -> int:
        """计算 k 方向离散点数。"""
        return self.vertex_size[2]


def _label(obj) -> str:
    """读 h5py 节点的 ``label`` 属性并统一成字符串。"""
    raw = obj.attrs.get("label")
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def _text(group) -> str:
    """读 CGNS 字符串节点（``data`` 可能是 int8/bytes/str）。"""
    data = group[" data"][()]
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace").strip()
    arr = np.asarray(data)
    if arr.dtype.kind in ("S", "U"):
        return str(arr.item() if arr.size == 1 else arr.tobytes()).strip()
    if arr.dtype.kind in ("i", "u"):
        return bytes(arr.astype(np.int8).ravel()).decode(
            "utf-8", errors="replace").strip()
    raise CgnsError(f"cannot decode the data of {group.name} into a string: {data!r}")


def _data(group) -> np.ndarray:
    """读节点下的 `` data`` dataset。"""
    if " data" not in group:
        raise CgnsError(f"{group.name} is missing the ' data' dataset")
    return np.asarray(group[" data"][()])


def _range(value, name: str, positive: bool = True
           ) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """把 SIDS 的 1-based ``IndexRange_t`` 转成 0-based 闭区间。

    ``positive=False`` 时不查下标非正，留给拓扑校验按范围越界报（它要先报
    ``Transform``）；形状不对仍然在这里报。
    """
    arr = np.asarray(value, dtype=np.int64)
    if arr.shape != (2, 3):
        raise CgnsError(f"{name} needs a (2,3) PointRange, got {arr.shape}")
    if positive and np.any(arr < 1):
        raise CgnsError(f"{name}: PointRange contains non-positive indices: {arr.tolist()}")
    lo = tuple(int(v) - 1 for v in arr[0])
    hi = tuple(int(v) - 1 for v in arr[1])
    return lo, hi


def check_extent(lo, hi, vertex, name: str) -> None:
    """确认 PointRange 落在 ``VertexSize`` 内；允许 donor 范围倒序。"""
    for axis, (a, b, n) in enumerate(zip(lo, hi, vertex)):
        amin, amax = min(a, b), max(a, b)
        if amax >= n or amin < 0:
            raise CgnsError(
                f"{name}: PointRange {lo}..{hi} exceeds the {AXIS_NAMES[axis]} vertex count {n}")


def face_axes(lo, hi):
    """有向范围是一个面片时返回 (法向轴, 切向轴, 切向轴)，否则返回 None。

    点状、线状、体型的范围都不是面片。面片可以是整面，也可以是整面的一部分。
    """
    flat = [axis for axis in range(3) if lo[axis] == hi[axis]]
    if len(flat) != 1:
        return None
    tangential = [axis for axis in range(3) if axis != flat[0]]
    return flat[0], tangential[0], tangential[1]


def side_of_face(axis, lo, vertex) -> str | None:
    """面片落在块的哪个侧面（``i-`` 等）；落在内部时返回 None。"""
    if lo[axis] == 0:
        return AXIS_NAMES[axis] + "-"
    if lo[axis] == vertex[axis] - 1:
        return AXIS_NAMES[axis] + "+"
    return None


def face_boundary(side: str, kind: str, detail: str) -> FaceBoundary:
    """按 CGNS 的边界种类造一个整面描述。

    通用边界都由鬼层填充执行，边界带按 kind 派生（壁面和远场开带，其余不开）。

    CGNS 网格的坐标是**节点**（``GridLocation=Vertex``）：周期轴首末点是同一个物理点，
    所以周期面声明 ``node_periodic=True``，状态/Ev 鬼层跳过首末那个重复点（与度量侧的
    ``compute_metrics_from_coords(periodic_central=True)`` 同一口径）。
    """
    return FaceBoundary(side=side, axis=side_axis(side), kind=kind,
                        executor="halo", dif_band=dif_band(kind, "halo"),
                        detail=detail, node_periodic=True)


def _check_location(group, name: str) -> None:
    """拒绝网格/BC 上的 ``CellCenter``、``Rind>0`` 和 ``PointList``。"""
    if "GridLocation" in group:
        loc = _text(group["GridLocation"])
        if loc != "Vertex":
            raise CgnsError(
                f"{name}: GridLocation={loc!r}; only Vertex is accepted")
    if "Rind" in group:
        rind = np.asarray(group["Rind"][" data"][()], dtype=np.int64)
        if np.any(rind > 0):
            raise CgnsError(f"{name}: Rind={rind.tolist()}; ghost cell data is not accepted")
    if "PointList" in group:
        raise CgnsError(f"{name} uses PointList; only PointRange is accepted")


def _check_periodic(node, name: str, same_zone: bool) -> None:
    """拒绝带 ``Periodic_t`` 的 1to1 连接。

    两个对应的周期面分属两块（跨块的周期接缝）求解器不支持，全局拒绝。同块自连接也不带它：块内周期直接写 1to1 自连接。节点按 label
    认：标准位置是 GridConnectivity1to1_t → GridConnectivityProperty_t → Periodic_t，
    直接挂在连接下的同样拒绝；只查直接子节点会漏检。
    """
    under = [*node.values(), *(v for prop in node.values()
                               if _label(prop) == "GridConnectivityProperty_t"
                               for v in prop.values())]
    if not any(_label(v) == "Periodic_t" for v in under):
        return
    if same_zone:
        raise CgnsError(
            f"{name} is a same-block self-connection but carries Periodic_t; write the in-block "
            "periodic directly as a 1to1 self-connection, without Periodic_t")
    raise CgnsError(
        f"{name} carries Periodic_t, a periodic seam across blocks; not supported, periodicity "
        f"must stay "
        "in the same block (BCSymmetryPolar with its + and - faces paired on the same axis, or a "
        "same-block 1to1 self-connection)")


def _decode_zone_data(arr: np.ndarray, zone_name: str):
    """解析 ``Zone_t`` 的 ``[VertexSize, CellSize, VertexSizeBoundary]``。"""
    arr = np.asarray(arr, dtype=np.int64)
    if arr.shape != (3, 3):
        raise CgnsError(
            f"{zone_name}: the Zone_t data needs shape (3,3), got {arr.shape}")
    vertex = tuple(int(v) for v in arr[0])
    cell = tuple(int(v) for v in arr[1])
    if any(v <= 1 for v in vertex):
        raise CgnsError(f"{zone_name}: VertexSize={vertex}; only 3D zones are supported")
    if tuple(c + 1 for c in cell) != vertex:
        raise CgnsError(
            f"{zone_name}: CellSize={cell} and VertexSize={vertex} do not differ by +1")
    return vertex, cell


def _under(zone, label: str) -> list:
    """``zone`` 下所有类型为 ``label`` 的容器里的子节点，合在一起。

    容器按节点类型找，不看名字：CGNS 允许 ``ZoneGridConnectivity_t`` 不止一个、名字不固定
    （SIDS 的 Zone_t 把它列为可多个的列表），按名字找会漏掉改了名的容器，里面的连接连
    带着周期标记也查不到。
    """
    return [node for container in zone.values() if _label(container) == label
            for node in container.values()]


def _read_bcs(zone, vertex, zone_name: str) -> tuple[CgnsBC, ...]:
    """读取 ``ZoneBC_t`` 下所有 BC 原始 patch。"""
    bcs = []
    for node in _under(zone, "ZoneBC_t"):
        if _label(node) != "BC_t":
            continue
        name = node.name.rsplit("/", 1)[-1]
        _check_location(node, f"{zone_name}/{name}")
        if "PointRange" not in node:
            raise CgnsError(f"{zone_name}/{name} is missing PointRange")
        bc_type = _text(node)
        original_type = bc_type
        family = None
        if bc_type == "FamilySpecified":
            family_nodes = [v for v in node.values() if _label(v) == "FamilyName_t"]
            if len(family_nodes) != 1:
                raise CgnsError(f"{zone_name}/{name}: FamilySpecified needs a unique FamilyName")
            family = _text(family_nodes[0])
            base = zone.parent
            if family not in base or _label(base[family]) != "Family_t":
                raise CgnsError(f"{zone_name}/{name}: Family {family!r} not found")
            family_bcs = [v for v in base[family].values() if _label(v) == "FamilyBC_t"]
            if len(family_bcs) != 1:
                raise CgnsError(f"{zone_name}/{name}: Family {family!r} needs a unique FamilyBC")
            bc_type = _text(family_bcs[0])
        lo, hi = _range(_data(node["PointRange"]), f"{zone_name}/{name}")
        check_extent(lo, hi, vertex, f"{zone_name}/{name}")
        bcs.append(CgnsBC(name=name, bc_type=bc_type, point_range=(lo, hi),
                          family=family, original_type=original_type))
    return tuple(bcs)


def _read_connections(zone, zone_name: str) -> tuple[CgnsConnection, ...]:
    """读取 ``ZoneGridConnectivity_t`` 下所有 1to1 连接。

    范围不在这里验界：供体可以是别的块，它的尺寸这里不知道；接收范围的下标非正、
    越界也留给拓扑校验，让它排在 ``Transform`` 之后报（方案 KTD3）。
    """
    out = []
    for node in _under(zone, "ZoneGridConnectivity_t"):
        if _label(node) == "GridConnectivity_t":
            raise CgnsError(
                f"{zone_name}/{node.name.rsplit('/', 1)[-1]} is a general connection; "
                "only GridConnectivity1to1_t is supported")
        if _label(node) != "GridConnectivity1to1_t":
            continue
        name = node.name.rsplit("/", 1)[-1]
        _check_location(node, f"{zone_name}/{name}")
        if "PointRange" not in node or "PointRangeDonor" not in node:
            raise CgnsError(f"{zone_name}/{name} is missing PointRange/PointRangeDonor")
        donor = _text(node)
        _check_periodic(node, f"{zone_name}/{name}", donor.strip() == zone_name)
        lo, hi = _range(_data(node["PointRange"]), f"{zone_name}/{name}", positive=False)
        dlo, dhi = _range(_data(node["PointRangeDonor"]),
                          f"{zone_name}/{name}/PointRangeDonor", positive=False)
        transform = (1, 2, 3)
        if "Transform" in node:
            raw = np.asarray(node["Transform"][" data"][()], dtype=np.int64)
            if raw.shape != (3,):
                raise CgnsError(
                    f"{zone_name}/{name}: Transform needs 3 integers, got {raw.shape}")
            transform = tuple(int(v) for v in raw)
        out.append(CgnsConnection(
            name=name, donor_zone=donor.strip(), point_range=(lo, hi),
            point_range_donor=(dlo, dhi), transform=transform))
    return tuple(out)


def _read_coords(zone, vertex, zone_name: str) -> Mapping[str, np.ndarray]:
    """读取 ``CoordinateX/Y/Z`` 并转成 ``(nk,nj,ni)``。"""
    if "GridCoordinates" not in zone:
        raise CgnsError(f"{zone_name} is missing GridCoordinates")
    coord = zone["GridCoordinates"]
    _check_location(coord, f"{zone_name}/GridCoordinates")
    arrays = {}
    for key, name in (("Axx", "CoordinateX"), ("Ayy", "CoordinateY"),
                      ("Azz", "CoordinateZ")):
        if name not in coord:
            raise CgnsError(f"{zone_name}/GridCoordinates is missing {name}")
        arr = _data(coord[name])
        expect = (vertex[2], vertex[1], vertex[0])
        if arr.shape != expect:
            raise CgnsError(
                f"{zone_name}/{name} shape={arr.shape}, expected (nk,nj,ni)={expect}")
        arrays[key] = np.asarray(arr, dtype=np.float64)
        arrays[key].setflags(write=False)
    return MappingProxyType(arrays)


def _open(path):
    """以只读方式打开 CGNS/HDF5 文件，由调用方关闭；打不开转成 ``CgnsError``。"""
    import h5py

    try:
        return h5py.File(str(path), "r")
    except (OSError, ValueError) as exc:
        raise CgnsError(f"cannot open the HDF5/CGNS file {path}: {exc}") from exc


def _check_base(base) -> None:
    """确认 ``CGNSBase_t`` 是三维的。"""
    dims = np.asarray(base[" data"][()], dtype=np.int64)
    if dims.shape != (2,) or tuple(int(v) for v in dims) != (3, 3):
        raise CgnsError(
            f"{base.name}: CellDimension/PhysicalDimension={dims.tolist()}; "
            "only 3D is supported")


def _bases(handle, path) -> list:
    """列出 ``CGNSBase_t``，并确认都是三维。"""
    bases = [obj for obj in handle.values() if _label(obj) == "CGNSBase_t"]
    if not bases:
        raise CgnsError(f"{path} is missing CGNSBase_t")
    for base in bases:
        _check_base(base)
    return bases


def _structured_problem(zone_name: str, zone_type: str) -> str:
    """zone 不是 ``Structured`` 时的报错句子；读取器和入口判定共用。"""
    return f"{zone_name}: ZoneType={zone_type!r}; only Structured is supported"


def _zone_header(node) -> CgnsZoneMeta:
    """读 ``Zone_t`` 的名字、尺寸和类型。"""
    name = _zone_name(node)
    vertex, cell = _decode_zone_data(_data(node), name)
    if "ZoneType" not in node:
        raise CgnsError(f"{name} is missing ZoneType")
    return CgnsZoneMeta(name=name, zone_type=_text(node["ZoneType"]),
                        vertex_size=vertex, cell_size=cell)


def _zone_header_or_problem(node) -> CgnsZoneMeta:
    """入口用的宽松版：读不出尺寸或类型、不是 ``Structured`` 时不在这里报错，
    把原因记进 ``problem``，由入口在放行校验以后报。

    节点残缺的方式很多（数据集被删、写成了组、引用了不存在的外部文件），逐种枚举
    异常类型堵不住，所以这里一律接住。严格读取走 :func:`_zone_header`。
    """
    name = _zone_name(node)
    try:
        zone_type = _text(node["ZoneType"]) if "ZoneType" in node else None
        if zone_type is not None and zone_type != "Structured":
            return CgnsZoneMeta(name=name, zone_type=zone_type, vertex_size=None,
                                cell_size=None,
                                problem=_structured_problem(name, zone_type))
        return _zone_header(node)
    except CgnsError as exc:
        reason = str(exc)                        # 读取器的消息里已经带着 zone 名
    except Exception as exc:                     # 其余残缺：带上 zone 名和原异常
        reason = f"{name}: the Zone_t cannot be read: {type(exc).__name__}: {exc}"
    return CgnsZoneMeta(name=name, zone_type=None, vertex_size=None,
                        cell_size=None, problem=reason)


def _read_zone(node) -> CgnsZone:
    """读一个 ``Zone_t``：尺寸、类型、坐标、边条和 1to1 连接；只做结构校验。"""
    header = _zone_header(node)
    if header.zone_type != "Structured":
        raise CgnsError(_structured_problem(header.name, header.zone_type))
    return CgnsZone(
        name=header.name, vertex_size=header.vertex_size,
        cell_size=header.cell_size,
        coords=_read_coords(node, header.vertex_size, header.name),
        bcs=_read_bcs(node, header.vertex_size, header.name),
        connections=_read_connections(node, header.name))


def read_cgns_zones(path, zone: str | None = None) -> tuple[CgnsZone, ...]:
    """读取一个 CGNS 文件的 zone，按文件顺序返回。

    文件只能有一个 ``CGNSBase_t``，所有 zone 都必须是 Structured。只做结构校验：
    供体范围不在这里验界；连接是否配对、范围和坐标是否对得上，由入口的拓扑校验
    （:func:`multiblock.build_topology`）负责。带 ``Periodic_t`` 的连接在这里就拒绝。

    ``zone`` 给出时只读那一个：名字按归一化以后的原名匹配——两头的
    空白、名字里的连续空格不算——必须恰好一个；空名、找不到、归一化以后重名的都报错。
    挑 zone 只看 ``Base`` 下的节点名，别的 zone 坏不坏不影响选中的。选中 zone 的连接照读，
    供体在不在由拓扑校验负责。

    只抛 ``CgnsError``。节点残缺的方式枚举不完，所以这里出的其他异常都转成
    ``CgnsError``，带上 zone 名（能知道是哪个 zone 时）和原始异常。Base 下打不开的
    链接（悬空的软链接、缺失的外部文件）点名报错，不跳过：一个 zone 自己就是打不开
    的链接时，跳过等于悄悄少算一块。
    """
    try:
        with _open(path) as handle:
            return _zones_under(handle, path, zone)
    except CgnsError:
        raise
    except Exception as exc:       # 列 Base 这一步出的其他异常：Base 不是组、根下有悬空链接
        raise CgnsError(f"{path} cannot be read: {type(exc).__name__}: {exc}") from exc


def _open_node(base, name, path):
    """打开 ``Base`` 下名叫 ``name`` 的节点；打不开就点名报错。"""
    try:
        return base[name]
    except Exception as exc:
        # 悬空的软链接、指向缺失文件的外部链接。不跳过：少读一个 zone 会悄悄
        # 算错，宁可点名让它修文件。
        raise CgnsError(
            f"{path}: link {name!r} under the Base cannot be opened: {type(exc).__name__}: "
            f"{exc}"
        ) from exc


def _select_zone(base, path, zone):
    """按名字在 ``Base`` 下挑 zone，返回它的节点：名字归一化以后必须恰好一个。只看节点名，
    不打开别的 zone。"""
    wanted = _norm_name(zone)
    if not wanted:
        raise CgnsError(f"{path}: the zone name {zone!r} is empty; give the name of one zone of the file")
    hits = [name for name in base if _norm_name(name) == wanted]
    if len(hits) == 1:
        node = _open_node(base, hits[0], path)
        if _label(node) == "Zone_t":
            return node
    names = []
    for name in base:                          # 报错里列出文件里读得出名字的 zone
        try:
            node = base[name]
        except Exception:
            continue
        if _label(node) == "Zone_t":
            names.append(_zone_name(node))
    raise CgnsError(f"{path}: no unique zone {zone!r}; the zones are {names}")


def _zones_under(handle, path, zone=None) -> tuple[CgnsZone, ...]:
    """文件只能有一个 Base；逐个 zone 读取。``zone`` 给出时只读选中的那一个。"""
    bases = _bases(handle, path)
    if len(bases) != 1:
        names = [base.name.rsplit("/", 1)[-1] for base in bases]
        raise CgnsError(
            f"{path} has {len(bases)} CGNSBase_t nodes: {names}; only a single Base is supported")
    nodes = []
    if zone is not None:
        nodes.append(_select_zone(bases[0], path, zone))
    else:
        for name in bases[0]:
            node = _open_node(bases[0], name, path)
            if _label(node) == "Zone_t":
                nodes.append(node)
    zones = []
    for node in nodes:
        try:
            zones.append(_read_zone(node))
        except CgnsError:
            raise                              # 读取器自己的消息里已经带着 zone 名
        except Exception as exc:               # 节点残缺的其余情形：在这里补上 zone 名
            raise CgnsError(
                f"{_zone_name(node)} cannot be read: {type(exc).__name__}: {exc}") from exc
    if not zones:
        raise CgnsError(f"{path} has no Zone_t")
    return tuple(zones)


def _openable(group):
    """``group`` 里能打开的子节点；悬空的链接（指向不存在的节点或文件）跳过。"""
    for name in group:
        try:
            yield group[name]
        except Exception:            # h5py 对悬空的软链接、缺失的外部链接抛 KeyError 或 OSError
            continue


def one_zone(path, zone: str | None = None) -> CgnsZone:
    """读只有一块的网格，交回那一个 zone：文件里恰好一个 zone 时读它；给了 ``zone`` 就只读那一个。

    不止一个 zone 又没给名字时报错，不悄悄拿第一个。以单块网格为输入的工具和测试走这里；
    读取的规矩（单个 Base、只做结构校验、名字归一化）同 :func:`read_cgns_zones`，网格能不能算
    另由拓扑校验（:func:`multiblock.build_topology`）说了算。
    """
    zones = read_cgns_zones(path, zone)
    if zone is None and len(zones) != 1:
        names = [item.name for item in zones]
        raise CgnsError(f"{path} has {len(zones)} zones: {names}; give the zone name explicitly")
    return zones[0]


def zone_metadata(path) -> tuple[CgnsZoneMeta, ...]:
    """只读每个 zone 的原名、类型和尺寸，按文件顺序返回；不读坐标。

    只抛 ``CgnsError``，而且只在打不开文件、没有 Base 或 Zone 时抛。zone 的内容有问题
    （类型不是 ``Structured``、节点残缺、尺寸读不出来）时不在这里报错，原因记在
    :attr:`CgnsZoneMeta.problem` 里，由入口在放行校验以后报。悬空的链接当作不存在。不检查 Base 的个数
    和维数。
    """
    try:
        with _open(path) as handle:
            bases = [obj for obj in _openable(handle) if _label(obj) == "CGNSBase_t"]
            if not bases:
                raise CgnsError(f"{path} is missing CGNSBase_t")
            nodes = [node for base in bases for node in _openable(base)
                     if _label(node) == "Zone_t"]
            if not nodes:
                raise CgnsError(f"{path} has no Zone_t")
            return tuple(_zone_header_or_problem(node) for node in nodes)
    except CgnsError:
        raise
    except Exception as exc:       # 其余残缺：标成 Base 的节点不是组、zone 名不是 UTF-8 等
        raise CgnsError(
            f"{path}: the metadata cannot be read: {type(exc).__name__}: {exc}") from exc


def _norm_name(name: str) -> str:
    """把 CGNS 名字中的连续空格归一化，便于用户输入 ``Zone 1`` 匹配。"""
    return " ".join(str(name).split())


def pick_zone(names, zone, path) -> int:
    """在一串 zone 名字里挑名字对得上 ``zone`` 的，返回它的下标：名字归一化以后必须恰好一个。

    空名、找不到、重名抛 ``CgnsError``。入口只用 zone 元数据选 zone 时走这里；读取器里选节点
    （:func:`read_cgns_zones` 的 ``zone``）是同一套规矩。
    """
    wanted = _norm_name(zone)
    if not wanted:
        raise CgnsError(f"{path}: the zone name {zone!r} is empty; give the name of one zone of the file")
    hits = [index for index, name in enumerate(names) if _norm_name(name) == wanted]
    if len(hits) == 1:
        return hits[0]
    raise CgnsError(f"{path}: no unique zone {zone!r}; the zones are {list(names)}")


def _zone_name(node) -> str:
    """去掉 h5py 路径，只保留 zone 名。"""
    return node.name.rsplit("/", 1)[-1].strip()


def bc_kind(bc_type: str) -> str | None:
    """把 SIDS BCType 映射到执行 kind；不支持的返回 None。"""
    if bc_type in _BC_OUTFLOW:
        return OUTFLOW
    if bc_type in _BC_NONREFLECTING:
        return NONREFLECTING
    if bc_type in _BC_WALL:
        return WALL
    if bc_type in _BC_SYMMETRY:
        return PERIODIC
    if bc_type in _BC_FARFIELD:
        return FARFIELD
    if bc_type in _BC_INFLOW:
        return INFLOW
    return None
