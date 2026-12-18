"""Boundary conditions: halo filling, wall mirroring, viscous Ev rules and execution config.

Generic boundaries implemented here:

- periodic / outflow halo filling along computational i/j/k;
- non-reflecting outflow: same ghost layers as outflow, but the boundary interior
  point keeps only half of the split-flux difference (see ``schemes._nonref_or_sum``);
- no-slip wall state mirroring (``fill_wall_j``);
- viscous flux Ev wall mirroring (``fill_ev_wall_j``);
- zeroing of non-periodic ghost layers (``zero_nonperiodic_ghosts``).

The module only uses computational directions i/j/k and ``ni/nj/nk``; physical
coordinates come from the CGNS mesh and are converted to metric keys by
``mesh.compute_metrics_from_coords``.

Boundary band (DIF_BOUND face flux / one-sided viscous derivative) design notes
live in ``docs/``.

Extension points:

- New generic boundary: register the three i/j/k fillers in ``_GENERIC_AXIS_FILLERS``
  and add the kind to ``GENERIC_KINDS``; the six-sided ``FaceBoundary`` derives the
  kind per face. Both sides of an axis can differ; axis-level ``bcs`` keeps a
  representative value only.
- Library boundary function and special boundary scripts attach to the generic
  executor's ``callback`` and run after the regular treatment
  (``multiblock.attach_boundaries``, ``multiblock.attach_script_boundaries``).
"""

from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

import jax.numpy as jnp
import numpy as np

from .axes import SIDES, grid_extent, side_axis
from .errors import SetupError

LAP = 4
NVARS = 5

# 边界类型。FARFIELD 是通用单面边界：只写被标记的那个面，不把同轴对侧也当成远场。
PERIODIC = "periodic"
OUTFLOW = "outflow"
INFLOW = "inflow"
WALL = "wall"
FARFIELD = "farfield"
# 无反射出流：鬼层、黏性通量鬼层、边界带都与
# 出流相同；区别只在无粘 RHS——边界内点沿该轴只保留一半分裂通量差
# （低侧丢正分裂、高侧丢负分裂，见 schemes._nonref_or_sum）。
NONREFLECTING = "nonreflecting"

GENERIC_KINDS = (PERIODIC, OUTFLOW, NONREFLECTING, WALL, FARFIELD, INFLOW)
SIX_SIDES = SIDES

# 守恒量 var 轴符号：(rho, rho*u, rho*v, rho*w, rho*E, rho*nu_tilde, rho*omega)
#
# 前 5 项是 Euler 分量：rho/rhoE 偶、三个动量奇（无滑移壁的镜像）。
# 第 6 项（SA 的 rho*nu_tilde）：镜像取负让壁面上的插值 0.5*(内点+鬼点) 落在 0，
#   与"壁面 nu_tilde=0"等价。
# 第 7 项（SST 的 rho*omega）：镜像取负对应"壁面 omega 取 60*mu/(rho*beta1*dw^2)"
#   的壁面值，主导项是 -U1(7)；精确的壁面 omega 由 SST 源项与
#   sst_mu_t_callback 里的 f2 混合承担，这一项只给鬼层正确的量级和符号。
_WALL_SIGN = (1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0)
WALL_SIGN = _WALL_SIGN


def wall_sign_for(nvars):
    return _WALL_SIGN[:int(nvars)]

# 粘性通量 Ev 的镜像符号。x/y 是不同物理分量，不能共用一套。
EV_WALL_SIGNS = {
    0: (+1.0, -1.0, +1.0, -1.0),   # x 方向 Ev=(s11,s12,s13,E1)
    1: (-1.0, +1.0, -1.0, -1.0),   # y 方向 Ev=(s12,s22,s23,E2)
}
_EV_WALL_SIGNS = EV_WALL_SIGNS

# 周期面复制对侧；入口由边界赋值；出口保留已有状态鬼层。
# 壁面和远场鬼层清零，边界点另行赋值。
HALO_PERIODIC = "periodic"
HALO_COPY = "copy"
HALO_KEEP = "keep"
HALO_ZERO = "zero"

# 壁面执行来源里，会把“壁面点”写掉的那些：这类壁面的鬼层没有物理意义，
# 差分必须走边界带（否则中心模板读到 0）。
WALL_BAND_EXECUTORS = ("callback", "callback+halo")


class MeshInfo:
    """边界函数拿到的网格信息，由网格部件算出来，不另存一份。

    下标都按 (k, j, i) 给，和数组一致。``inner``、``ghosts(side)``、``edge(side)`` 返回三根空间轴
    上的切片，用在 ``q`` 的一个分量上，比如 ``q[0, *info.ghosts("i-")]``。

    ni, nj, nk     内区的点数
    lap            鬼胞的层数
    coords         {"x", "y", "z"}：内区各点的物理坐标，形状 (nk, nj, ni)；内置网格没有
                   坐标，是 None
    faces          {面: 边条的类别}，面是 "i-"、"i+"、"j-"、"j+"、"k-"、"k+"；多块的接口
                   面记作 "interface"，它旁边的鬼胞由交换写，边界函数改了不生效
    inner          内区
    ghosts(side)   side 外面的 lap 层鬼胞
    edge(side)     紧挨着 side 的那一层内点
    position       本块在等价整块里的窗口 ((k0,k1),(j0,j1),(i0,i1))，左闭右开；单块是整块
                   的窗口，多块的网格旁记没有记位置时是 None
    """

    def __init__(self, grid, coords, faces, position=None):
        self.ni, self.nj, self.nk = grid.ni, grid.nj, grid.nk
        self.lap = LAP
        self.coords = (None if coords is None else
                       {name: np.asarray(value) for name, value in zip("xyz", coords.values())})
        self.faces = {face.side: face.kind for face in faces}
        self.inner = tuple(slice(LAP, LAP + n) for n in (self.nk, self.nj, self.ni))
        self.position = position

    def _face(self, side, low, high):
        """``side`` 的法向取 ``low``（低侧）或 ``high``（高侧）给的切片，另外两轴取内区。"""
        axis = side_axis(side)
        index = list(self.inner)
        index[2 - axis] = low if side.endswith("-") else high
        return tuple(index)

    def ghosts(self, side):
        """side 外面的 lap 层鬼胞。"""
        n = (self.ni, self.nj, self.nk)[side_axis(side)]
        return self._face(side, slice(0, LAP), slice(LAP + n, LAP + n + LAP))

    def edge(self, side):
        """紧挨着 side 的那一层内点（边界点）。"""
        n = (self.ni, self.nj, self.nk)[side_axis(side)]
        return self._face(side, slice(LAP, LAP + 1), slice(LAP + n - 1, LAP + n))


def halo_mode(kind):
    """状态鬼层：周期复制，出口零梯度外推，入口保持，壁面与远场清零。

    出口用 ``HALO_COPY``（零梯度外推）。出口现在**开单侧差分带**
    （``dif_band(OUTFLOW)`` 是 True），边界带的导数只用内点、不读鬼层，所以这个
    鬼层值对结果没有影响；填 ``copy`` 是为了别处若读到它（例如 DSM 的 test_filter）
    时拿到的是边界值而不是初场那个未初始化的 0。
    """
    if kind == PERIODIC:
        return HALO_PERIODIC
    if kind in (OUTFLOW, NONREFLECTING):
        return HALO_COPY
    if kind == INFLOW:
        return HALO_KEEP
    # 壁面与远场：鬼层清零，边界点单独赋值，该侧开单侧差分带。
    return HALO_ZERO


def face_halo_mode(face):
    """状态鬼层模式：``face.params["halo"]`` 显式给出时优先，否则按 kind 派生。

    目前只用于把出口从"保持原值"切成零梯度延拓
    （``copy``）。黏性通量 Ev 的鬼层走 :func:`_fill_ev_face`，出口恒清零，
    不受这个开关影响。
    """
    mode = face.params.get("halo") or halo_mode(face.kind)
    if mode not in (HALO_PERIODIC, HALO_COPY, HALO_KEEP, HALO_ZERO):
        raise ValueError(
            f"{face.side}: halo={mode!r}; allowed values are periodic/copy/keep/zero")
    return mode


def dif_band(kind, executor="halo"):
    """该面是否开边界单侧带。

    壁面、远场、**出口**开带；周期和入口不开。

    出口默认开带：``DIF_BOUND = 1 1 1 1 0 0``（按 x-,x+,y-,y+,z-,z+），**x+ 是 1**。开带以后
    边界带的导数用单侧公式（:func:`viscous.band_one_sided`）、只用内点、不读鬼层，
    于是出口鬼层填什么都不再影响结果。不开带时用中心差分、会读到鬼层，而出口鬼层在
    ``fill_halos_*`` 里是 ``pass``（HALO_KEEP 时永远是初场的 0），内区最后几层会得到
    虚假梯度（实测：均匀来流 u=1 时 du/dx 在出口附近错成 0.617，DSM 的 test_filter
    再把它放大成 NaN）。

    **入口不加带**：数字滤波入口每步把湍流脉动写进入口鬼层，靠 WENO 的边界带重构
    出脉动结构；``band`` 同时控制 WENO 的边界带（``solver._rhs_along_axis`` 的
    ``bound`` 参数），入口开带会让 WENO 改用只读内点的单侧模板，DF 写入的脉动就进不了
    通量。剖面入口的鬼层由剖面静态填充、中心差分读到的是正确值，也不需要带。
    """
    del executor
    return kind in (WALL, FARFIELD, OUTFLOW, NONREFLECTING)



def dif_bound_from_faces(faces, dif_axis_map=(0, 1, 2)):
    """把六侧 ``dif_band`` 汇总成 ``(x-,x+,y-,y+,z-,z+)`` 次序的六标志。"""
    flags = [0] * 6
    for face in tuple(faces):
        original = dif_axis_map[int(face.axis)]
        flags[2 * original + (1 if face.side.endswith("+") else 0)] = (
            1 if face.dif_band else 0)
    return tuple(flags)


def _freestream_transport(nvars, dtype, rho=1.0, phys=None):
    """来流状态里超出 5 个 Euler 分量的那几行（SA 的 ρν̃、SST 的 ρk/ρω）。

    远场按模型分支给值：

    - **SST（7 行）**：来流的 rho*k、rho*omega；有 phys 时取初场同一套值
      （k = 1.5*Tu^2、omega = k/(nu_inf*R)），没有 phys 的旧路径退回
      :data:turbulentModel.SST_WT_INF；
    - **SA（6 行）**：超声速/出流时直接**复制内点**（``U(6)=内点值``），
      在亚声速入流时给 ``5.0``（Re 缩放单位）。这两者都要内点或 ``Re``，
      :func:`_farfield_layer` 手上没有，所以这里补 0——SA 的来流 ``ν̃`` 由初场
      （``cases._pad_transport`` 的 ``5*mu``）和方程自己推进，远场补 0 等价于
      "来流无湍流"，SA 对此不敏感（它的生成项在内区）。

    ``rho`` 是来流密度，用于把 ``k``、``omega`` 换成守恒量 ``ρk``、``ρω``。
    """
    pad = [jnp.zeros((), dtype=dtype)] * max(0, nvars - NVARS)
    if nvars >= 7:
        from . import turbulentModel
        if phys is not None:
            # 与初场同一套平衡反推值：k 初场 = 1.5*Tu^2，omega 由
            # mu_t/mu = R 反推。原来这里用的是旧的固定 Wt_Inf=1e-2，mu_t = k/omega
            # 会比初场大 ~800 倍，顶面附近烘出高温带（实测 T=1.09、mu_t=6e-4）。
            k_inf = turbulentModel.sst_initial_k_field()
            om_inf = turbulentModel.sst_initial_omega(phys)
        else:
            k_inf = turbulentModel.sst_initial_k_field()
            om_inf = turbulentModel.SST_WT_INF
        pad[0] = jnp.asarray(rho * k_inf, dtype=dtype)
        pad[1] = jnp.asarray(rho * om_inf, dtype=dtype)
    return jnp.stack(pad) if pad else jnp.zeros((0,), dtype=dtype)


def _farfield_layer(f, farfield, phys=None):
    """把 5 分量来流状态扩成可写入 f 的广播形状。

    只在通用 FARFIELD 分支使用；``farfield`` 的形状和数值由
    ``build_execution`` 在 JIT 之前校验，这里不把 Python 校验带进 trace。
    """
    if farfield is None:
        raise ValueError("FARFIELD boundary needs the case['farfield'] free stream state")
    value = jnp.asarray(farfield, dtype=f.dtype)
    # 状态可能带输运行（SA 第 6 行 ρν̃、SST 第 6/7 行 ρk/ρω），而来流向量只描述
    # 5 个 Euler 分量，多出来的行按**模型**补：SA 在远场直接复制内点
    # （U(6)=内点值），SST 用来流的 ρk、ρω（d_inf*Kt_Inf、d_inf*Wt_Inf）。
    # 补 0 会让远场的 ρk、ρω 恒为 0，SST 的 mu_t 在远场退化成 0（虽不崩，但来流
    # 湍流强度被悄悄抹掉）。
    nvars = f.shape[0]
    if value.shape == (NVARS,) and nvars > NVARS:
        pad = _freestream_transport(nvars, value.dtype, phys=phys)
        value = jnp.concatenate([value, pad])
    if value.shape != (nvars,):
        raise ValueError(
            f"farfield shape must be ({nvars},), got {value.shape}")
    return value.reshape((nvars,) + (1,) * (f.ndim - 1))


def fill_halos_i(f, bc, ni, farfield=None, phys=None):
    """沿计算 i（ξ，数组 axis=-1）填充四层鬼胞。f: (..., ni+2*LAP)。

    FARFIELD 在旧的轴级入口会把同轴两侧都写成同一个来流状态；新的按面
    入口 ``fill_faces`` 只写被标记的那一面。两者不混用：主链走按面入口。
    """
    if bc == PERIODIC:
        # 内置算例的周期轴是均匀直角网格的格心口径（首末点不重合），环绕全部内区层才是对的；
        # 节点式跳点只走按面入口 ``_fill_face_halos``，且要面自己声明 ``node_periodic``
        # （CGNS 网格与槽道，首末点重合）。
        f = f.at[..., :LAP].set(f[..., ni:ni + LAP])
        f = f.at[..., LAP + ni:].set(f[..., LAP:LAP + LAP])
    elif bc in (OUTFLOW, NONREFLECTING):
        pass
    elif bc == FARFIELD:
        layer = _farfield_layer(f, farfield, phys=phys)
        f = f.at[..., :LAP + 1].set(layer)
        f = f.at[..., LAP + ni - 1:].set(layer)
    elif bc == INFLOW:
        pass   # 入口剖面由按面入口写入；单轴填充只保留原值
    else:
        raise ValueError(f"unknown bc: {bc}")
    return f


def fill_halos_j(f, bc, nj, farfield=None, phys=None):
    """沿计算 j（η，数组 axis=-2）填充四层鬼胞。"""
    if bc == PERIODIC:
        f = f.at[..., :LAP, :].set(f[..., nj:nj + LAP, :])
        f = f.at[..., LAP + nj:, :].set(f[..., LAP:LAP + LAP, :])
    elif bc in (OUTFLOW, NONREFLECTING):
        pass
    elif bc == FARFIELD:
        layer = _farfield_layer(f, farfield, phys=phys)
        f = f.at[..., :LAP + 1, :].set(layer)
        f = f.at[..., LAP + nj - 1:, :].set(layer)
    elif bc == INFLOW:
        pass   # 入口剖面由按面入口写入；单轴填充只保留原值
    else:
        raise ValueError(f"unknown bc: {bc}")
    return f


def fill_halos_k(f, bc, nk, farfield=None, phys=None):
    """沿计算 k（ζ，数组 axis=-3）填充四层鬼胞。"""
    if bc == PERIODIC:
        f = f.at[:, :LAP, :, :].set(f[:, nk:nk + LAP, :, :])
        f = f.at[:, LAP + nk:, :, :].set(f[:, LAP:LAP + LAP, :, :])
    elif bc in (OUTFLOW, NONREFLECTING):
        pass
    elif bc == FARFIELD:
        layer = _farfield_layer(f, farfield, phys=phys)
        f = f.at[:, :LAP + 1, :, :].set(layer)
        f = f.at[:, LAP + nk - 1:, :, :].set(layer)
    elif bc == INFLOW:
        pass   # 入口剖面由按面入口写入；单轴填充只保留原值
    else:
        raise ValueError(f"unknown bc: {bc}")
    return f


_GENERIC_AXIS_FILLERS = {
    0: fill_halos_i,
    1: fill_halos_j,
    2: fill_halos_k,
}


def fill_halos_axis(f, axis, bc, n, farfield=None):
    """按计算方向调用单轴通用填充（f 的最后三轴为 (k,j,i)）。"""
    return _GENERIC_AXIS_FILLERS[axis](f, bc, n, farfield=farfield)


def fill_wall_j(f, nj):
    """沿计算 j 的无滑移壁面状态镜像：rho/rhoE 偶、三个动量奇。

    下壁 ``ghost[p] = f[2*LAP-p] * sign``；上壁
    ``ghost[nj+LAP+q] = f[nj+LAP-2-q] * sign``。
    """
    # sign 按 f.dtype 建：x64 开着时 FP64 的 ±1 会把乘积提升成 FP64，再写回 FP32 的
    # 状态数组会触发 JAX 的 scatter 告警；乘 ±1 在两种精度下都精确，数值不变。
    sign = jnp.asarray(wall_sign_for(f.shape[0]), dtype=f.dtype).reshape(f.shape[0], 1, 1, 1)
    mir_lo = f[:, :, 2 * LAP:LAP:-1, :]
    f = f.at[:, :, :LAP, :].set(mir_lo * sign)
    mir_hi = f[:, :, nj + LAP - 2:nj + LAP - 6:-1, :]
    f = f.at[:, :, nj + LAP:nj + 2 * LAP, :].set(mir_hi * sign)
    return f


def primitive(cons, phys):
    """守恒量 → 原始变量 (rho, u(3), T)。

    除法用 `rho>0` 保护：新 alloc 的场鬼胞是 0，直接除会出 NaN/inf。
    真实计算里调用前 i/k 鬼胞已由周期填充（见 apply_wall_bc 说明）。
    """
    rho = cons[0]
    rho_safe = jnp.where(rho > 0, rho, 1.0)
    u = cons[1:4] / rho_safe
    T = (cons[4] - 0.5 * rho_safe * jnp.sum(u * u, axis=0)) / (rho_safe * phys.Cv)
    return rho, u, T


def fill_halos(f, bcs, ni, nj, nk, farfield=None, phys=None):
    """依次填充计算 i/j/k 鬼胞；j 的 WALL 走状态镜像。"""
    f = fill_halos_i(f, bcs[0], ni, farfield=farfield, phys=phys)
    if bcs[1] == WALL:
        f = fill_wall_j(f, nj)
    else:
        f = fill_halos_j(f, bcs[1], nj, farfield=farfield, phys=phys)
    f = fill_halos_k(f, bcs[2], nk, farfield=farfield, phys=phys)
    return f


def _face_extent(face, grid):
    """取该面沿计算轴的内点数。"""
    return (grid_extent(grid, 0), grid_extent(grid, 1),
            grid_extent(grid, 2))[face.axis]


def _fill_face_halos(f, face, grid):
    """按面的规则填状态鬼层；出口缺省保持已有值（face.params["halo"] 可覆盖）。"""
    mode = face_halo_mode(face)
    if mode == HALO_KEEP:
        return f
    axis = int(face.axis)
    n = _face_extent(face, grid)
    moved = jnp.moveaxis(f, 3 - axis, -1)
    low = face.side.endswith("-")
    if mode == HALO_PERIODIC:
        # 节点式（face.node_periodic，CGNS 网格与槽道）：跳过与对侧首/末点重合的那个重复点。
        # 格心口径（缺省，内置算例的均匀直角网格首末点不重合、周期长度是 n·h）或内区不足
        # LAP+1 个点时环绕全部内区层。两种约定从坐标本身分不出来，由面自己声明。
        skip = face.node_periodic and n >= LAP + 1
        if skip:
            src = moved[..., n - 1:n - 1 + LAP] if low else moved[..., LAP + 1:2 * LAP + 1]
        else:
            src = moved[..., n:n + LAP] if low else moved[..., LAP:LAP + LAP]
        if low:
            moved = moved.at[..., :LAP].set(src)
        else:
            moved = moved.at[..., LAP + n:].set(src)
    elif mode == HALO_COPY:
        # 零梯度 / 常数延拓：四层鬼层 = 边界点那一层。
        node = 0 if low else n - 1
        src = moved[..., LAP + node:LAP + node + 1]
        if low:
            moved = moved.at[..., :LAP].set(src)
        else:
            moved = moved.at[..., LAP + n:].set(src)
    else:
        if low:
            moved = moved.at[..., :LAP].set(0.0)
        else:
            moved = moved.at[..., LAP + n:].set(0.0)
    return jnp.moveaxis(moved, -1, 3 - axis)


def fill_faces(f, faces, grid):
    """按面填状态鬼层：先清零，再周期复制；入口保持，出口缺省保持。

    入口剖面由 :func:`write_faces` 写入。其他面的操作可能作用于交界鬼层。
    出口显式设 ``params["halo"]="copy"`` 时按零梯度延拓。
    """
    faces = tuple(faces)
    if not faces:
        return f
    order = (HALO_ZERO, HALO_PERIODIC, HALO_COPY, HALO_KEEP)
    for mode in order:
        for face in faces:
            if face_halo_mode(face) == mode:
                f = _fill_face_halos(f, face, grid)
    return f


def _interior_window(grid):
    """返回内区在 (k, j, i) 三轴上的开区间。"""
    return (slice(LAP, LAP + grid_extent(grid, 2)),
            slice(LAP, LAP + grid_extent(grid, 1)),
            slice(LAP, LAP + grid_extent(grid, 0)))


def _write_inflow_face(cons, face, grid, layer):
    """写 INFLOW：边界点 + 沿法向的四层鬼层（剖面在内区横向范围内广播）。

    只写**前 5 行**（Euler 分量）：入口剖面描述的是 rho/u/v/w/T，带输运方程的
    模型那几行（SA 的 ρν̃、SST 的 ρk/ρω）由初场和方程自己决定，不由入口剖面给。
    原来写的是 ``cons.at[:, ...]``（全部行），``nvars > 5`` 时 ``layer`` 只有 5 行，
    广播失败——plate 算例开湍流时必崩。
    """
    kz, jy, ix = _interior_window(grid)
    rows = slice(0, min(NVARS, cons.shape[0]))
    if face.side == "i-":
        return cons.at[rows, kz, jy, :LAP + 1].set(layer[:, :, :, None])
    if face.side == "i+":
        return cons.at[rows, kz, jy, LAP + grid_extent(grid, 0) - 1:].set(
            layer[:, :, :, None])
    if face.side == "j-":
        return cons.at[rows, kz, :LAP + 1, ix].set(layer[:, :, None, :])
    if face.side == "j+":
        return cons.at[rows, kz, LAP + grid_extent(grid, 1) - 1:, ix].set(
            layer[:, :, None, :])
    if face.side == "k-":
        return cons.at[rows, :LAP + 1, jy, ix].set(layer[:, None, :, :])
    if face.side == "k+":
        return cons.at[rows, LAP + grid_extent(grid, 2) - 1:, jy, ix].set(
            layer[:, None, :, :])
    raise ValueError(f"unknown inflow side: {face.side}")


def _write_wall_point(cons, face, grid, phys):
    """通用 WALL 的壁面点：无滑移 + 等温/绝热，ρ 由 ρT 两点外推（IBC=124）。

    ``face.thermal == "isothermal"`` 用 ``params["Tw"]`` 作壁温；``"adiabatic"``
    把 T 也两点外推（Tw<=0 的写法与 ``_wall_layer`` 一致）。鬼层不在这里处理，
    由 :func:`fill_faces` 的镜像/清零负责。
    """
    if face.axis != 1:
        raise ValueError("generic WALL only supports the computational j direction (axis=1)")
    tw = _as_float(face.params.get("Tw", 1.0), "wall.Tw")
    nj = grid_extent(grid, 1)
    full_k, _, full_i = _face_lateral(face, grid)
    step = 1 if face.side.endswith("-") else -1
    j = LAP if step > 0 else LAP + nj - 1
    j1, j2 = j + step, j + 2 * step
    rho, _, T = primitive(cons, phys)
    pt1 = rho[:, j1, :] * T[:, j1, :]
    pt2 = rho[:, j2, :] * T[:, j2, :]
    if tw > 0.0:
        Tw = jnp.full_like(pt1, tw)
        denom = Tw
    else:
        Tw = 2.0 * T[:, j1, :] - T[:, j2, :]
        denom = jnp.where(Tw > 0, Tw, 1.0)
    rho_w = (4.0 * pt1 - pt2) / (3.0 * denom)
    cons = cons.at[0, full_k, j, full_i].set(rho_w[full_k, full_i])
    cons = cons.at[1:4, full_k, j, full_i].set(0.0)
    cons = cons.at[4, full_k, j, full_i].set(
        rho_w[full_k, full_i] * phys.Cv * Tw[full_k, full_i])
    # SA 的壁面条件 ν̃ = 0：第 6 行是 ρν̃，壁面点也置 0。
    # sa_rhs 在壁面层（dw <= 0）整层不推进，所以壁面点只在这里写；不写的话它会停在
    # 初场来流值（ρ*ν̃∞），sa_mu_t 在壁面给出 μ_t≈1.2μ，把壁面剪应力放大 2.19 倍
    # 。
    if getattr(grid, "turbulence", None) == "sa" and cons.shape[0] > 5:
        cons = cons.at[5, full_k, j, full_i].set(0.0)
    return cons


def _face_lateral(face, grid):
    """边界点仅写横向内区，交界鬼层由相邻面处理。"""
    del face
    return _interior_window(grid)


def write_faces(cons, faces, grid, inflow=None, farfield=None, phys=None):
    """写边界点：INFLOW（含鬼层）、FARFIELD 与声明了热条件的通用 WALL。

    出口/周期面不赋值；没有回调的 WALL 若没声明 ``thermal`` 就只镜像鬼层，声明了才写壁面点（``phys`` 必须给出）。
    """
    for face in tuple(faces):
        kz, jy, ix = _interior_window(grid)
        full_k, full_j, full_i = _face_lateral(face, grid)
        if face.kind == INFLOW:
            if inflow is not None:
                layer = jnp.asarray(inflow, dtype=cons.dtype)
                cons = _write_inflow_face(cons, face, grid, layer)
            elif farfield is not None:
                # 没有剖面文件时按自由来流常数给入口
                layer = jnp.asarray(_farfield_state({"farfield": farfield}),
                                    dtype=cons.dtype).reshape(NVARS, 1, 1)
                cons = _write_inflow_face(cons, face, grid, layer)
            # 两者都缺席的旧式特殊入口：不写，交给算例回调
        elif face.kind == FARFIELD:
            layer = _farfield_layer(cons, farfield, phys=phys)
            if face.side == "i-":
                cons = cons.at[:, kz, jy, LAP:LAP + 1].set(layer)
            elif face.side == "i+":
                cons = cons.at[:, kz, jy,
                                LAP + grid_extent(grid, 0) - 1:
                                LAP + grid_extent(grid, 0)].set(layer)
            elif face.side == "j-":
                cons = cons.at[:, full_k, LAP:LAP + 1, full_i].set(layer)
            elif face.side == "j+":
                cons = cons.at[:, full_k, LAP + grid_extent(grid, 1) - 1:
                                LAP + grid_extent(grid, 1), full_i].set(layer)
            elif face.side == "k-":
                cons = cons.at[:, LAP:LAP + 1, full_j, full_i].set(layer)
            elif face.side == "k+":
                cons = cons.at[:, LAP + grid_extent(grid, 2) - 1:
                                LAP + grid_extent(grid, 2), full_j, full_i].set(layer)
            else:
                raise ValueError(f"unknown farfield side: {face.side}")
        elif (face.kind == WALL and face.executor == "halo"
              and face.thermal is not None and phys is not None):
            cons = _write_wall_point(cons, face, grid, phys)
    return cons


def inlet_ghosts(cons, grid):
    """从带鬼胞的守恒量里取出 i− 侧的四层鬼胞，返回 ``(5, LAP, nj, nk)``。

    是数字滤波的 ``prepare`` 里那个转置的逆：历史的最外层在前面（:class:`digitalfilter.State`
    的 ``history[:, 0]`` 是最外面一层），和检查点里的 ``_df_history`` 一个布局。"""
    kz, jy, _ = _interior_window(grid)
    return cons[:, kz, jy, :LAP].transpose(0, 3, 2, 1)


def zero_nonperiodic_ghosts(f, bcs, preserve_inflow=False):
    """清除非周期方向的鬼层，周期方向保留交换值。

    ``preserve_inflow=True`` 时保留 INFLOW 低端鬼层（平板入口状态）。
    f 的最后三轴为计算 (k, j, i)，bcs 按计算 (i, j, k) 排列。
    """
    for axis, bc in enumerate(bcs):
        if bc == PERIODIC:
            continue
        ax = f.ndim - 1 - axis
        f = jnp.moveaxis(f, ax, -1)
        if not (preserve_inflow and bc == INFLOW):
            f = f.at[..., :LAP].set(0.0)
        f = f.at[..., -LAP:].set(0.0)
        f = jnp.moveaxis(f, -1, ax)
    return f


def fill_ev_wall_j(f, nj, signs):
    """粘性通量 Ev（4 分量堆叠，(4,k,j,i)）的计算 j 双壁镜像。"""
    sign = jnp.array(signs).reshape(4, 1, 1, 1)
    mir_lo = f[:, :, 2 * LAP:LAP:-1, :]
    f = f.at[:, :, :LAP, :].set(mir_lo * sign)
    mir_hi = f[:, :, nj + LAP - 2:nj + LAP - 6:-1, :]
    f = f.at[:, :, nj + LAP:nj + 2 * LAP, :].set(mir_hi * sign)
    return f


def _mirror_ev_wall_halos(f, side, n, signs):
    """只镜像被标记那一侧的 Ev 鬼层（与状态镜像共用 ``_EV_WALL_SIGNS``）。"""
    sign = jnp.array(signs).reshape(4, 1, 1, 1)
    if side == "j-":
        mir = f[:, :, 2 * LAP:LAP:-1, :]
        return f.at[:, :, :LAP, :].set(mir * sign)
    if side == "j+":
        mir = f[:, :, n + LAP - 2:n + LAP - 6:-1, :]
        return f.at[:, :, n + LAP:n + 2 * LAP, :].set(mir * sign)
    raise ValueError(f"generic WALL Ev does not support {side} (only j-/j+)")


def _fill_ev_face(f, face, grid, signs=None):
    """填 Ev 鬼层：与状态鬼层同源。

    原来入口和出口的 Ev 鬼层被硬编码成 ``HALO_ZERO``，而这两个面**不开单侧差分带**
    （``dif_band`` 只对 WALL/FARFIELD 为真），散度用的是中心差分模板、会读到鬼层。
    置 0 会让 ``∂Ev/∂x`` 在内区最后几层出现虚假梯度，与状态鬼层的处理也不一致。

    现在直接沿用 :func:`halo_mode`：周期面周期复制、出口零梯度外推、入口保持、
    壁面与远场清零（后两者开单侧带、鬼层无人读，清 0 安全）。
    """
    mode = halo_mode(face.kind)
    if mode == HALO_KEEP:
        return f
    axis = int(face.axis)
    n = _face_extent(face, grid)
    moved = jnp.moveaxis(f, 3 - axis, -1)
    low = face.side.endswith("-")
    if mode == HALO_PERIODIC:
        # 与状态鬼层同一规则：面声明了节点式（face.node_periodic）才跳过首末那个重复点，
        # 格心口径或内区不足 LAP+1 个点时环绕全部内区层
        skip = face.node_periodic and n >= LAP + 1
        if skip:
            src = moved[..., n - 1:n - 1 + LAP] if low else moved[..., LAP + 1:2 * LAP + 1]
        else:
            src = moved[..., n:n + LAP] if low else moved[..., LAP:LAP + LAP]
        if low:
            moved = moved.at[..., :LAP].set(src)
        else:
            moved = moved.at[..., LAP + n:].set(src)
    elif mode == HALO_COPY:
        node = 0 if low else n - 1
        src = moved[..., LAP + node:LAP + node + 1]
        if low:
            moved = moved.at[..., :LAP].set(src)
        else:
            moved = moved.at[..., LAP + n:].set(src)
    else:
        if low:
            moved = moved.at[..., :LAP].set(0.0)
        else:
            moved = moved.at[..., LAP + n:].set(0.0)
    return jnp.moveaxis(moved, -1, 3 - axis)


def fill_ev_axis(f, axis, bc, nxi, is_ev=False):
    """Ev 场的单轴填充；壁面/平板规则与守恒量状态规则显式分开。

    **只服务单元测试**：正式运行（runner / multiblock）总是给 ``Block.faces``，
    ``viscous_fluxes`` 走 :func:`fill_ev_faces`（有 side，低/高侧分别复制不同的内点）。
    这里没有 side 参数，两侧按同一个 ``bc`` 填——内置网格的轴级 bc 本来就是两侧同一边界，
    所以对测试场景是对的；真实算例不走这一支。

    wall 目前只在计算 j 方向支持；i/k 的 WALL 走通用填充会按未知边界报错，
    避免把槽道镜像误用于其他方向。FARFIELD 的粘性通量按零梯度处理：远场
    状态是 Dirichlet 常量，Ev 的鬼层直接复制边界内层。
    """
    if bc in (OUTFLOW, NONREFLECTING):
        # 出口零梯度外推，与状态鬼层同一口径
        moved = jnp.moveaxis(f, 3 - axis, -1)
        node = 0 if axis == 0 else nxi - 1
        src = moved[..., LAP + node:LAP + node + 1]
        moved = moved.at[..., :LAP].set(src)
        moved = moved.at[..., LAP + nxi:].set(src)
        return jnp.moveaxis(moved, -1, 3 - axis)
    if bc == INFLOW:
        # 入口保持（与状态鬼层的 HALO_KEEP 一致）
        return f
    if bc == FARFIELD:
        if axis == 0:
            f = f.at[..., :LAP].set(f[..., LAP:LAP + 1])
            f = f.at[..., LAP + nxi:].set(f[..., LAP + nxi - 1:LAP + nxi])
        else:
            raise ValueError(f"Ev FARFIELD is only supported on the i axis, got axis {axis}")
        return f
    del is_ev
    if bc == WALL:
        if axis == 1:
            return fill_ev_wall_j(f, nxi, EV_WALL_SIGNS[axis])
        raise ValueError(f"Ev WALL is only supported on the j axis, got axis {axis}")
    if axis == 0:
        return fill_halos_i(f, bc, nxi)
    if axis == 1:
        return fill_halos_j(f, bc, nxi)
    return fill_halos_k(f, bc, nxi)


def fill_ev_faces(f, faces, grid):
    """按六侧描述填 Ev 鬼层：先清零，再周期复制。"""
    faces = tuple(faces)
    if not faces:
        return f
    for mode in (HALO_ZERO, HALO_PERIODIC, HALO_COPY):
        for face in faces:
            if halo_mode(face.kind) == mode:
                f = _fill_ev_face(f, face, grid)
    return f


@dataclass(frozen=True)
class BoundaryExecution:
    """Boundary execution config frozen before JIT (faces and optional callback).

    mode: always ``"generic"`` for CGNS meshes.
    callback: last step of ``prepare``: the library boundary function or special
    boundary script attached by ``multiblock.attach_boundaries`` /
    ``attach_script_boundaries`` (takes ``q`` only); ``None`` when absent.
    faces: six-sided read-only face descriptions used for validation.
    """

    mode: str
    bcs: Tuple[str, str, str]
    callback: Optional[Callable]
    faces: Tuple[Any, ...] = ()
    grid: Any = None
    farfield: Any = None
    inflow: Any = None
    band: Optional[Tuple[int, ...]] = None
    phys: Any = None
    # 数字滤波入口：那一块的 digitalfilter.Inlet；"profile"（缺省）是 None，
    # 这时 prepare 的行为和以前逐位相同。
    digital: Any = None

    def apply(self, q):
        """兼容入口：执行一次 ``prepare``，不再单独应用特殊回调。

        数字滤波的执行器不走这里：入口每个阶段需要各自的鬼胞历史，走
        ``prepare(q, inlet_history)``。"""
        if self.digital is not None:
            raise SetupError("apply() only handles steady boundary executors; a digital-filter "
                             "inlet goes through prepare(q, inlet_history)")
        return self.prepare(q)

    def prepare(self, q, inlet_history=None, zero_state_ghosts=False):
        """Prepare one state: boundary values -> ghost layers -> special callback.

        ``write_faces`` writes boundary values first, ``fill_faces`` then handles
        periodic and zeroed faces; outflow ghosts keep their values. The special
        callback runs last and overrides the region it owns.

        A digital-filter block (``digital`` is not ``None``) skips the steady
        inflow write on the i- face and loads ``inlet_history`` ``(5, LAP, nj, nk)``
        (the four ghost layers used by this stage, outermost first) into the i-
        ghost layers; the first interior point is left to evolve. Other faces and
        callbacks are unchanged. Without a digital inlet, ``inlet_history`` must
        be ``None``.
        """
        del zero_state_ghosts
        if self.digital is None:
            if inlet_history is not None:
                raise SetupError("inlet_history is only accepted on a digital-filter inlet block")
            if self.faces:
                q = write_faces(q, self.faces, self.grid,
                                inflow=self.inflow, farfield=self.farfield,
                                phys=self.phys)
                q = fill_faces(q, self.faces, self.grid)
            elif self.grid is not None:
                q = fill_halos(q, self.bcs, grid_extent(self.grid, 0),
                               grid_extent(self.grid, 1), grid_extent(self.grid, 2),
                               farfield=self.farfield, phys=self.phys)
            return q if self.callback is None else self.callback(q)
        if inlet_history is None:
            raise SetupError("the digital-filter inlet needs the inlet history of this stage; "
                             "pass the state's history from digitalfilter.advance")
        faces = tuple(face for face in self.faces
                      if not (face.kind == INFLOW and face.side == "i-"))
        if faces:
            q = write_faces(q, faces, self.grid,
                            inflow=self.inflow, farfield=self.farfield, phys=self.phys)
        kz, jy, _ = _interior_window(self.grid)
        # 历史按状态的精度写进去（缺省策略下状态是 FP32）：不显式转的话 JAX 会警告 scatter 的两边
        # dtype 不能安全转换。历史对象自己留着原来的精度。
        q = q.at[:, kz, jy, :LAP].set(inlet_history.transpose(0, 3, 2, 1).astype(q.dtype))
        q = fill_faces(q, self.faces, self.grid)
        return q if self.callback is None else self.callback(q)


def _as_float(value, name):
    """把边界参数读成有限浮点，拒绝 NaN/inf。"""
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc
    if not (out == out and abs(out) != float("inf")):
        raise ValueError(f"{name} contains a non-finite value: {out}")
    return out


def _farfield_state(case):
    """从 case 取出通用远场的 5 分量守恒状态，交给 :func:`_check_farfield` 校验。"""
    raw = case.get("farfield")
    if raw is None:
        raise ValueError(
            "generic FARFIELD needs case['farfield'] (5-component conservative variables)")
    return _check_farfield(raw)


def _check_farfield(raw):
    """校验通用远场的 5 分量守恒状态，返回转成数组的值。

    远场状态必须在 JIT 之前固定；这里做形状、有限值和密度检查，
    避免把非法状态带进编译后的边界填充。
    """
    state = jnp.asarray(raw)
    if state.shape != (NVARS,):
        raise ValueError(f"case['farfield'] shape must be ({NVARS},), got {state.shape}")
    if not bool(jnp.all(jnp.isfinite(state))):
        raise ValueError(f"case['farfield'] contains NaN/inf: {state}")
    if float(state[0]) <= 0.0:
        raise ValueError(f"case['farfield'] density must be positive, got {float(state[0])}")
    return state


def _check_generic_faces(faces) -> None:
    """逐面核对通用边界：都由鬼层填充执行，kind 在通用集合里，WALL 只在计算 j 方向。"""
    for face in faces:
        if face.executor != "halo":
            raise ValueError(
                f"generic boundary {face.side} must have executor halo, "
                f"got {face.executor!r}")
        if face.kind not in GENERIC_KINDS:
            raise ValueError(
                f"generic boundary does not support {face.side}={face.kind!r}")
        if face.kind == WALL and face.axis != 1:
            raise ValueError(
                f"generic WALL only supports the computational j direction (axis=1), got "
                f"axis={face.axis}")


def build_block_execution(grid, faces, inflow, farfield, phys, digital=None) -> BoundaryExecution:
    """Boundary executor for one block of a CGNS mesh (single-zone meshes use it too).

    ``faces`` holds only physical faces and in-block periodic faces, as a subset in
    canonical six-side order; interface faces are not listed and are handled by the
    multi-block orchestration module. A block with no physical face passes an empty
    tuple; the caller then skips ``prepare`` explicitly instead of using its empty-
    faces fallback.

    Per-face checks are shared with :func:`_check_generic_faces`. Axis-level
    ``bcs`` is filled with placeholders: the kind of the low-side face when present,
    otherwise outflow; ``prepare`` does not read it when ``faces`` is non-empty.
    """
    faces = tuple(faces)
    sides = [face.side for face in faces]
    if sides != [side for side in SIX_SIDES if side in sides]:
        raise ValueError(f"the block's faces must give a subset in the order of {SIX_SIDES}, got "
                         f"{sides}")
    _check_generic_faces(faces)
    if any(face.kind == FARFIELD for face in faces):
        _check_farfield(farfield)
    if inflow is None and farfield is None and any(
            face.kind == INFLOW for face in faces):
        raise ValueError("the block's INFLOW face needs an inflow state or a farfield state")
    bcs = tuple(next((face.kind for face in faces if face.side == SIDES[2 * axis]),
                     OUTFLOW) for axis in range(3))
    return BoundaryExecution("generic", bcs, None, faces, grid=grid,
                             farfield=farfield, band=dif_bound_from_faces(faces),
                             inflow=inflow, phys=phys, digital=digital)
