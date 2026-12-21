"""Kernels and orchestration for the explicit RK3 step.

Pure-move split from :mod:`multiblock`; the names are re-exported there.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import config, digitalfilter
from .axes import SIDES
from .blocks import BlockSet, _device_area, _device_metrics, _put_state
from .boundary import HALO_COPY, HALO_PERIODIC, LAP, PERIODIC, face_halo_mode
from .errors import SetupError
from .exchange import audit_collinear, exchange
from .fields import INFLOW
from .schemes import HYBRID_SCHEME, HYBRID_THETAS, theta_with_ghost_layer
from .solver import (hybrid_theta_inner, inviscid_rhs, rk3_q1, rk3_q1_exact,
                     rk3_q1_pair_hi, rk3_q2, rk3_q2_exact, rk3_q2_pair_hi, rk3_q3,
                     rk3_q3_exact, rk3_q3_pair)
from .viscous import viscous_divergence, viscous_fluxes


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
        # 默认关闭（见 multiblock._FUSED_RHS）：None 时 solve_step 走已有的 rhs + flux 分开路径。
        # 开关留在 multiblock（README 写的位置），运行期从那里读，不在这儿另存一份。
        from . import multiblock as _multiblock
        self.rhs_flux = ([rhs_flux_kernel(block, built, vis_order, flux_scale, scheme, theta,
                                          mu_t_fn=fn, prt=prt)
                          for block, fn in zip(built.blocks, self.mu_t_fns)]
                         if vis_order is not None and _multiblock._FUSED_RHS else None)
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
