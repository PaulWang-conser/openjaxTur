"""求解器：无粘右端项、CFL 时间步长、三阶 Runge–Kutta 与 DPLUR/DP2M 隐式推进数学核。

无粘部分基于守恒量、Steger–Warming 通量分裂和可选重构格式，支持直角网格
以及由 ``mesh.py`` 提供的曲线坐标度量；粘性项由 ``viscous.py`` 单独组装。

du 的符号约定：
    du[c] = -Ajac * (F_{c+1/2} - F_{c-1/2}) / h
直角均匀网格 Ajac=1，h 为该轴物理步长（参考空间 == 物理空间）。

实现说明：借 moveaxis 把求解方向统一挪到 axis=-1，stencil 代码只写一份；
每个方向先算出 moved 视图下的内区 du，铺回带鬼胞全场后 moveaxis 还原，
与总 du 相加。分裂是逐点运算，鬼胞只在"填充之后被 UP7 读到"这一路径上
有意义——每轴只需填该轴鬼胞（每轴 stencil 只沿该轴）。
"""

import math

import jax
import jax.numpy as jnp
import numpy as np

from . import config, twofloat
from .boundary import (FARFIELD, HALO_COPY, HALO_PERIODIC, HALO_ZERO, INFLOW, LAP, NONREFLECTING,
                       NVARS, OUTFLOW, PERIODIC, WALL, face_halo_mode, fill_faces,
                       fill_halos_i, fill_halos_j, fill_halos_k, fill_wall_j,
                       zero_nonperiodic_ghosts)
from .fields import array_axis
from .schemes import (_BAND_EP, _WENO5_EPS, _WENO7_EPS, HYBRID_SCHEME, HYBRID_THETAS,
                     SOLVE_SCHEMES, UD7L_DISS, extend_face_pressure, hybrid_rhs_along_last_axis,
                     jameson_theta, split_thermo, steger_warming, theta_with_ghost_layer,
                     ud7l_rhs_along_last_axis, up7_rhs_along_last_axis)
from .viscous import dif_bound_for_axis


def sound_speed(cons, gamma):
    """全场声速（逐点，鬼胞区按当前值计算）。"""
    d, rhou, rhov, rhow, rhoE = cons
    vv2 = (rhou ** 2 + rhov ** 2 + rhow ** 2) / d ** 2
    p = (gamma - 1.0) * (rhoE - 0.5 * d * vv2)
    return jnp.sqrt(gamma * p / d)


def _inner_slice_moved(axis, grid):
    """moved 视图（求解方向在末轴）下的内区 slice，含变量轴。"""
    dims_inner = (grid.nk, grid.nj, grid.ni)
    # moved 计算轴序：axis=0 -> (k,j,i)；axis=1 -> (k,i,j)；axis=2 -> (j,i,k)
    if axis == 0:
        order = (0, 1, 2)
    elif axis == 1:
        order = (0, 2, 1)
    else:
        order = (1, 2, 0)
    slices = tuple(slice(LAP, LAP + dims_inner[i]) for i in order)
    return (slice(None),) + slices


def scales_from_sizes(dims) -> tuple:
    """由等价单块的全局顶点数 (Ni, Nj, Nk) 算各方向的分裂通量尺度
    s_axis = ∏_{m≠axis}(N_m - 1)。

    CGNS 网格在启动时由 :func:`multiblock._flux_scale` 调用：单 zone 用自身尺寸，
    多 zone 用旁记的 global_vertices；直角网格见 :func:`flux_scales_for`。
    """
    return tuple(int(np.prod([dims[m] - 1 for m in range(3) if m != axis]))
                 for axis in range(3))


def flux_scales_for(grid, dxs, metrics):
    """按度量口径推断各方向的分裂通量尺度 s_axis（不换算时返回 None）。

    CGNS 单块（dxs=(1,1,1) 且带度量）下，JAX 的计算坐标就是物理坐标本身，
    而按归一化坐标 [0,1] 计算的步长是 hx=1/(N-1)；两端分裂通量差
    s_axis = ∏_{m≠axis}(N_m - 1)。直角算例（无度量）与 channel
    （dxs=1/(N-1)，与归一化步长同单位）通量单位一致，不换算。
    """
    if metrics is None or tuple(float(d) for d in dxs) != (1.0, 1.0, 1.0):
        return None
    return scales_from_sizes((grid.ni, grid.nj, grid.nk))


# 各计算方向的余子式向量在 metrics 里的键，顺序 (i, j, k)；inviscid_rhs 取的也是这三组
_COFACTORS = (("Akx", "Aky", "Akz"), ("Aix", "Aiy", "Aiz"), ("Asx", "Asy", "Asz"))


def convective_cfl(cons, grid, phys, metrics, dx, dt, axes=(0, 1, 2)):
    """三个计算方向上的对流 CFL 数，在内区上取最大；没求解的方向记 NaN。

    和右端项用同一套度量。方向 α 上是 dt × |Ajac| × (|u·Aα| + c·‖Aα‖) ÷ hα：Aα 是这个
    方向的余子式向量，hα 是计算步长 ``dx``，c 是声速。直角网格上就是 dt·(|u|+c)/Δx。
    没有度量的内置算例，Aα 取单位向量、Ajac 取 1。``metrics`` 各项与 ``cons`` 同形状
    （含鬼胞）。
    """
    q = np.asarray(cons)[grid.inner()]
    spatial = grid.inner()[1:]                # 度量没有变量轴，形状是 (nk, nj, ni)
    rho = q[0]
    u, v, w = q[1] / rho, q[2] / rho, q[3] / rho
    c = np.sqrt(phys.gamma * (phys.gamma - 1.0) * (q[4] / rho - 0.5 * (u * u + v * v + w * w)))
    dxs = (dx, dx, dx) if isinstance(dx, (int, float)) else dx
    cfl = [math.nan] * 3
    for axis in axes:
        if metrics is None:
            vector = [1.0 if n == axis else 0.0 for n in range(3)]
            jac = 1.0
        else:
            vector = [np.asarray(metrics[key])[spatial] for key in _COFACTORS[axis]]
            jac = np.asarray(metrics["Ajac"])[spatial]
        area = np.sqrt(sum(component * component for component in vector))
        normal = vector[0] * u + vector[1] * v + vector[2] * w
        cfl[axis] = dt * float(np.max(np.abs(jac) * (np.abs(normal) + c * area))) / dxs[axis]
    return tuple(cfl)


def largest_cfl(parts):
    """几个块各自的对流 CFL 数，每个方向取其中最大的。"""
    return tuple(np.nanmax(np.asarray(parts), axis=0))


def cfl_report(cfl) -> str:
    """启动信息里报告对流 CFL 数的一行；没求解的方向记 ``-``。"""
    known = [value for value in cfl if not math.isnan(value)]
    shown = ["-" if math.isnan(value) else f"{value:.6g}" for value in cfl]
    return (f"cfl_convective: i={shown[0]} j={shown[1]} k={shown[2]} max="
            f"{'-' if not known else format(max(known), '.6g')}")


def _rhs_along_axis(cons, axis, grid, gamma, epsl_sw, bcs, dxs,
                    scheme="UP7", bound=None, metric=None,
                    zero_flux_ghosts=False, zero_state_ghosts=False,
                    farfield=None, faces=None, fill_state_halos=True,
                    flux_scale=1.0, nonref=(False, False), theta=HYBRID_THETAS,
                    theta_field=None, ud7l_diss=UD7L_DISS):
    """单方向无粘 RHS：分裂 → 鬼胞填充 → 面通量 → 差分 → 铺回全场。

    scheme: "UP7"、"UD7L"、SOLVE_SCHEMES 里登记的名字（NND2、WENO5、WENO7、MPWENO5、MPWENO7），
            或三段式混合差分 HYBRID_SCHEME（"hybrid-up7w7w5JAM"）。
    bound: None 或 (lo,hi)，该方向两侧是否走面通量边界带（DIF_BOUND）。
    metric: None 或 (A1,A2,A3)，该方向的余子式场（随 cons 同形状）；
            给出时按 `Stager_Warming` 把面面积 ss=|A| 装进分裂通量。
    zero_flux_ghosts: 调试开关，强制清除非周期方向的分裂通量鬼层；
    默认关闭（False），保持通量分裂流程。
    faces: 可选的六侧描述；给出时按面填常规鬼层，支持同轴两侧不同 kind。
    fill_state_halos: False 表示调用方已经在 prepare 中填好状态，跳过状态填充。
    flux_scale: 该方向 JAX 分裂通量的单位比 s（见 flux_scales_for）。
            β 是通量二次式，WENO5/WENO7 主模板和所有边界带 epsilon 都除以 s²，
            使权重与归一化坐标口径一致。
            UP7 无 epsilon、只换算边界带；混合格式的 WENO5 档、WENO7 档和边界带各换算各的。
    nonref: (低侧, 高侧) 是否为无反射面。由 inviscid_rhs
            按六侧描述算好传入。
    theta: 混合格式的两个阈值 (θ1, θ2)（``numerics.theta``）；其他格式不读。
    theta_field: 混合格式用的节点 θ 场 (nk+2, nj+2, ni+2)，轴序同 cons（多块由阶段层
            给：内区节点 + 沿接口换来的鬼层一层）；None 时调 ``hybrid_theta_inner`` 按同一规则
            在这里现算（和阶段层同一条运算，求和顺序也相同）。
    ud7l_diss: UD7L 的耗散系数（0=8 阶中心，1=7 阶迎风；``numerics.ud7l_diss``），
            其他格式不读。
    """
    # 声速和分裂内核覆盖含鬼层区域，先准备状态，再逐点计算分裂通量。
    if fill_state_halos:
        if faces is not None:
            cons = fill_faces(cons, faces, grid)
        else:
            cons = fill_halos_i(cons, bcs[0], grid.ni, farfield=farfield)
            if bcs[1] == WALL:
                cons = fill_wall_j(cons, grid.nj)
            else:
                cons = fill_halos_j(cons, bcs[1], grid.nj, farfield=farfield)
            cons = fill_halos_k(cons, bcs[2], grid.nk, farfield=farfield)
        if zero_state_ghosts:
            # 当前单块平板口径：保留入口状态，清零其余非周期状态鬼层。
            cons = zero_nonperiodic_ghosts(cons, bcs, preserve_inflow=True)
    # 通量链一律 FP32：状态鬼胞填好后整段转 FP32，stable 权重公式自动打开
    # （fp.dtype == float32），度量和面积也一起降到 FP32。
    cons = cons.astype(jnp.float32)
    if metric is not None:
        metric = tuple(m.astype(jnp.float32) for m in metric)
    moved = jnp.moveaxis(cons, 1 + array_axis(axis), -1)
    nxi = (grid.ni, grid.nj, grid.nk)[axis]

    moved_metric = None
    if metric is not None:
        # metric 是 3 维标量场（计算轴序 (k,j,i)，无变量轴）；2-axis 是数组轴
        moved_metric = tuple(jnp.moveaxis(m, array_axis(axis), -1) for m in metric)
    fp, fm = steger_warming(moved, gamma, epsl_sw, axis, metric=moved_metric)

    # 仅供诊断：默认不在分裂后统一清零非周期方向的通量鬼层。
    if zero_flux_ghosts and bcs[axis] != PERIODIC:
        fp = fp.at[..., :LAP].set(0.0).at[..., -LAP:].set(0.0)
        fm = fm.at[..., :LAP].set(0.0).at[..., -LAP:].set(0.0)

    du_vars = []
    # epsilon 尺度换算：WENO5/WENO7 主模板与所有边界带按 s² 换算。FP32 额外传 stable=True：
    # 权重分子分母同除 min(ε+S)^k（代数等价）——曾实测真实 plate 出口
    # 模板的未归一化权重 ~1e88 超 FP32 上限、平坦模板 ε⁶ 下溢。
    eps_kwargs = {}
    if flux_scale != 1.0:
        s2 = float(flux_scale) ** 2
        eps_kwargs = {"band_eps": _BAND_EP / s2}
        if scheme in ("WENO7", "MPWENO7"):
            eps_kwargs["eps"] = _WENO7_EPS / s2
        elif scheme in ("WENO5", "MPWENO5"):
            eps_kwargs["eps"] = _WENO5_EPS / s2
        elif scheme == HYBRID_SCHEME:
            # 混合分支：WENO5 档、WENO7 档各用自己的 epsilon，不能按单个格式名派发
            eps_kwargs["eps5"] = _WENO5_EPS / s2
            eps_kwargs["eps7"] = _WENO7_EPS / s2
    stable = fp.dtype == jnp.float32
    if scheme == HYBRID_SCHEME:
        # 面两侧节点的 θ：阶段层给了 θ 场就用它；没有就按同一规则现算——和阶段层走同一个函数
        # （hybrid_theta_inner，按原数组轴序加 φ_i + φ_j + φ_k），再把求解轴挪到末轴，两端的鬼节点
        # 取最近内点、周期面取对侧。不能先转轴再算：那样沿 k 方向的加法顺序变成 φ_k + φ_i + φ_j，
        # θ 差一个最低位，阈值附近会和阶段层选出不同的档位。
        if theta_field is None:
            inner_theta = hybrid_theta_inner(cons, gamma, _physical_sides(bcs, faces))
            theta_nodes = theta_with_ghost_layer(
                jnp.moveaxis(inner_theta, array_axis(axis), -1), -1,
                _periodic_axis(bcs, faces, axis))
        else:
            # θ 场每轴只多一层鬼节点：横向两轴取内区（按 LAP 个鬼层写的切片要挪回一层）
            transverse = _inner_slice_moved(axis, grid)[1:-1]
            theta_nodes = jnp.moveaxis(theta_field, array_axis(axis), -1)[
                tuple(slice(item.start - LAP + 1, item.stop - LAP + 1) for item in transverse)]
    # wu-nian flux only has the first 5 Euler components; component 6/7
    # (SA rho*nu_tilde, SST rho*k/rho*omega) go through tur_rhs instead.
    for var in range(min(NVARS, fp.shape[0])):
        if scheme == "UP7":
            du_var = up7_rhs_along_last_axis(fp[var], fm[var], dxs[axis], bound=bound,
                                             band_eps=eps_kwargs.get("band_eps"),
                                             stable=stable, nonref=nonref)
        elif scheme == "UD7L":
            du_var = ud7l_rhs_along_last_axis(
                fp[var], fm[var], dxs[axis], diss=ud7l_diss, bound=bound,
                band_eps=eps_kwargs.get("band_eps"), stable=stable, nonref=nonref)
        elif scheme == HYBRID_SCHEME:
            du_var = hybrid_rhs_along_last_axis(
                fp[var], fm[var], theta_nodes, dxs[axis], bound=bound,
                eps5=eps_kwargs.get("eps5"), eps7=eps_kwargs.get("eps7"),
                band_eps=eps_kwargs.get("band_eps"), stable=stable, nonref=nonref,
                theta1=theta[0], theta2=theta[1])
        elif scheme in SOLVE_SCHEMES:
            du_var = SOLVE_SCHEMES[scheme](fp[var], fm[var], dxs[axis], bound=bound,
                                           stable=stable, nonref=nonref, **eps_kwargs)
        else:
            raise ValueError(f"unknown scheme: {scheme}")
        du_vars.append(du_var)
    du_moved = jnp.stack(du_vars)                # (5, 非求解轴全长, 求解轴内区)
    # 非求解轴切到内区；求解轴在 up7 输出中已是内区，保持不动
    inner_spatial = _inner_slice_moved(axis, grid)[1:-1]
    du_moved_inner = du_moved[(slice(None),) + inner_spatial + (slice(None),)]

    # 只返回内区（轴序已还原），由调用方 .at[inner].add 累加：
    # 原先每轴"zeros(全场)+set+add"要 3 次全场写，现在只写内区 3 次。
    return jnp.moveaxis(du_moved_inner, -1, 1 + array_axis(axis))


def _nonref_per_axis(bcs, faces):
    """各轴 (低侧, 高侧) 是否为无反射面。给出六侧描述时按面判断，否则按轴级 bcs。"""
    out = []
    for axis in range(3):
        if faces:
            lo = any(f.axis == axis and f.kind == NONREFLECTING and f.side.endswith("-")
                     for f in faces)
            hi = any(f.axis == axis and f.kind == NONREFLECTING and f.side.endswith("+")
                     for f in faces)
        else:
            lo = hi = bcs[axis] == NONREFLECTING
        out.append((bool(lo), bool(hi)))
    return tuple(out)


def hybrid_theta_inner(cons, gamma, extend=()):
    """混合格式的传感器：内区节点上的 θ（每个 RK 阶段算一次，给三个方向共用）。

    压力的精度和通量链一致：通量链走 FP32 时 θ 也是 FP32（和 ``_rhs_along_axis`` 里
    同一份状态、同一条运算）。``extend`` 是鬼层压力要按边界点延拓的面（物理面里除入口
    面以外的那些）。``cons`` 可以带输运行（SA 6 行、SST 7 行）：压力只由前 5 个 Euler
    分量决定，``split_thermo`` 按 5 行解包，这里先取前 5 行（零拷贝切片，5 行状态与
    原来逐位相同）。
    """
    cons = cons[:5].astype(jnp.float32)
    return jameson_theta(extend_face_pressure(split_thermo(cons, gamma)[6], extend))


def _physical_sides(bcs, faces):
    """鬼层压力要按边界点延拓的面：物理面里除周期面、入口面以外的。

    给出六侧描述时按面判断（接口面不在其中），否则按轴级 bcs，该轴两侧都算。
    """
    if faces:
        return frozenset(face.side for face in faces if face.kind not in (PERIODIC, INFLOW))
    return frozenset(f"{name}{sign}" for axis, name in enumerate("ijk") for sign in "-+"
                     if bcs[axis] not in (PERIODIC, INFLOW))


def _periodic_axis(bcs, faces, axis):
    """该轴两侧是否都是周期面（面外侧节点的 θ 取对侧内点）。"""
    kinds = [face.kind for face in faces if face.axis == axis] if faces else []
    return all(kind == PERIODIC for kind in kinds) if kinds else bcs[axis] == PERIODIC


def inviscid_rhs(cons, grid, gamma=1.4, epsl_sw=0.0, bcs=None, axes=(0,), dx=None,
                scheme="UP7", metrics=None, dif_bound=None,
                zero_flux_ghosts=False, zero_state_ghosts=False,
                dif_axis_map=(0, 1, 2), farfield=None, faces=None,
                fill_state_halos=True, flux_scale=None, theta=HYBRID_THETAS,
                theta_field=None, ud7l_diss=UD7L_DISS):
    """无粘 RHS。bcs 与 axes 均按计算方向 (i,j,k) 排列；
    dx: 该方向的计算空间步长（直角算例可与物理步长一致；标量或三元组，
    与 axes 中的方向对应取用；
    非求解方向填 0 占位即可）。

    metrics: 可选，`mesh.compute_metrics_from_coords` 的输出。
    差分口径：
        du = -Ajac * (F̂_{i+1/2} - F̂_{i-1/2}) / h
    其中 **F̂ 是面积加权通量**：用该方向的余子式 (A1,A2,A3) 当"法向量"，
    `E1 = A1u+A2v+A3w`、`ss=|A|` 进 E1/E2/E3，于是分裂通量自带面面积 ss。
    JAX 侧把 (A1,A2,A3) 传进 `steger_warming` 复现这一点；**漏掉 ss 会让 du
    小 ss 倍**（槽道上 ss≈30）。给 Ajac=1、A=单位向量的直角度量时与
    metrics=None 逐位相同。

    dif_bound: DIF_BOUND 六标志（i-/i+/j-/j+/k-/k+）；
    某侧为 1 时该侧边界按边界带重构（只读内点）。

    farfield: 通用 FARFIELD 的 5 分量来流状态；按面填充时只写远场那一侧。
    faces: 可选六侧描述；给出时按面填状态鬼层，避免轴级 bcs 把对侧也当成远场。
    fill_state_halos: False 表示状态已在 ``BoundaryExecution.prepare`` 中准备好。
    flux_scale: 各方向 JAX 分裂通量的单位比（标量或三元组，按 axes
    中的方向取用；None 或 1 表示不换算）。见 flux_scales_for 与
    ``_rhs_along_axis`` 的 docstring。
    theta: 混合格式（scheme=HYBRID_SCHEME）的两个阈值 (θ1, θ2)，来自 ``numerics.theta``；
    其他格式不读。
    theta_field: 混合格式用的节点 θ 场 (nk+2, nj+2, ni+2)，轴序同 cons（多块由阶段层
    在状态 halo 交换之后算好、沿接口换过一层再传进来）；None 时各方向按同一规则现算。
    ud7l_diss: UD7L 的耗散系数（0=8 阶中心，1=7 阶迎风；``numerics.ud7l_diss``）。

    1D 算例用 axes=(0,)；3D 用 (0,1,2)。返回与 cons 同 shape 的 du，
    鬼胞区为 0。
    """
    if bcs is None:
        bcs = (OUTFLOW,) * 3
    if dx is None:
        raise ValueError("inviscid_rhs requires dx (physical step size)")
    dxs = (dx, dx, dx) if isinstance(dx, (int, float)) else dx
    if flux_scale is None:
        flux_scale = 1.0
    scales = (flux_scale, flux_scale, flux_scale) if isinstance(
        flux_scale, (int, float)) else tuple(flux_scale)
    if fill_state_halos and faces is not None:
        cons = fill_faces(cons, faces, grid)
        if zero_state_ghosts:
            cons = zero_nonperiodic_ghosts(cons, bcs, preserve_inflow=True)
        fill_state_halos = False
    nonref_axes = _nonref_per_axis(bcs, faces)
    # du follows the state's own variable axis (5 Euler rows even when the block
    # carries extra transport rows that inviscid flux must not touch)
    du = jnp.zeros(cons.shape, dtype=cons.dtype)
    sl = grid.inner()
    for axis in axes:
        bound = dif_bound_for_axis(dif_bound, axis, dif_axis_map) if dif_bound else None
        # 该方向的余子式
        metric = None
        if metrics is not None:
            keys = (("Akx", "Aky", "Akz"), ("Aix", "Aiy", "Aiz"),
                    ("Asx", "Asy", "Asz"))[axis]
            metric = tuple(metrics[k] for k in keys)
        du = du.at[sl].add(_rhs_along_axis(cons, axis, grid, gamma, epsl_sw, bcs, dxs,
                                           scheme, bound, metric=metric,
                                           zero_flux_ghosts=zero_flux_ghosts,
                                           zero_state_ghosts=zero_state_ghosts,
                                           farfield=farfield, faces=faces,
                                           fill_state_halos=fill_state_halos,
                                           flux_scale=scales[axis],
                                           nonref=nonref_axes[axis], theta=theta,
                                           theta_field=theta_field,
                                           ud7l_diss=ud7l_diss))
    if metrics is not None:
        # 只看内区；鬼胞区 du 恒为 0，乘任何有限 Ajac 仍是 0
        du = du * metrics["Ajac"]
    du = du.astype(jnp.float32)      # RHS 明确舍到 FP32
    return du


def rk3_q1(cons, dt, du1):
    """RK3 第一阶段的组合：整步起点 ``cons`` 加上 ``dt`` 乘第一阶段的右端项。"""
    return cons + dt * du1


def rk3_q2(cons, dt, q1, du2):
    """RK3 第二阶段的组合；``q1`` 是准备之前的第一阶段态。"""
    return 0.75 * cons + 0.25 * (q1 + dt * du2)


def rk3_q3(cons, dt, q2, du3):
    """RK3 第三阶段的组合；``q2`` 是准备之前的第二阶段态。"""
    return cons / 3.0 + (2.0 / 3.0) * (q2 + dt * du3)


def _dt32(dt):
    """dt 转 float32：Python float 在 x64 开启时是 float64，fma 要求两边 dtype 一致。"""
    return jnp.asarray(dt, dtype=jnp.float32)


def _pair(x):
    """单 FP32 数组升成 pair（lo 为零）。"""
    return (x, jnp.zeros_like(x))


def _rk3_inc1(dt, du1):
    """第一阶段增量 dt*du1（系数 1，精确）。返回 pair。"""
    return twofloat.pair_mul_scalar(_dt32(dt), _pair(du1))


def _rk3_inc2(dt, du1, du2):
    """第二阶段增量 (1/4)*dt*(du1+du2)。返回 pair。

    1/4 在二进制里精确（lo=0），这里仍走 pair 系数保持形式统一。
    """
    s = twofloat.pair_add(_pair(du1), _pair(du2))
    scaled = twofloat.pair_mul_coeff(twofloat.COEFFS["one_quarter"], s)
    return twofloat.pair_mul_scalar(_dt32(dt), scaled)


def _rk3_inc3(dt, du1, du2, du3):
    """第三阶段增量 dt*((du1+du2)/6 + (2/3)*du3)。返回 pair。

    1/6 与 2/3 的 pair 常量把行和缺陷从 2^-25 压到 2^-49（见 twofloat.COEFFS）。
    """
    s = twofloat.pair_add(_pair(du1), _pair(du2))
    a = twofloat.pair_mul_coeff(twofloat.COEFFS["one_sixth"], s)
    b = twofloat.pair_mul_coeff(twofloat.COEFFS["two_thirds"], _pair(du3))
    return twofloat.pair_mul_scalar(_dt32(dt), twofloat.pair_add(a, b))


def rk3_q1_exact(cons, dt, du1):
    """精确系数档第一阶段：q1 = fl(cons + dt*du1)，单 FP32 状态。

    增量在 pair 里算完，与状态相加后只保留 hi——store 舍入仍然存在（这是本档与
    two-float 的唯一区别），但系数的舍入缺陷被消除。
    """
    total = twofloat.pair_add(_pair(cons), _rk3_inc1(dt, du1))
    return total[0]


def rk3_q2_exact(cons, dt, du1, du2):
    """精确系数档第二阶段：q2 = fl(cons + (1/4)*dt*(du1+du2))，单 FP32 状态。"""
    total = twofloat.pair_add(_pair(cons), _rk3_inc2(dt, du1, du2))
    return total[0]


def rk3_q3_exact(cons, dt, du1, du2, du3):
    """精确系数档第三阶段：q3 = fl(cons + dt*((du1+du2)/6 + (2/3)*du3))，单 FP32 状态。"""
    total = twofloat.pair_add(_pair(cons), _rk3_inc3(dt, du1, du2, du3))
    return total[0]


def rk3_q1_pair(cons, lo, dt, du1):
    """two-float 档第一阶段：状态是 (hi, lo) pair，返回新的 (hi, lo)。"""
    return twofloat.pair_add((cons, lo), _rk3_inc1(dt, du1))


def rk3_q2_pair(cons, lo, dt, du1, du2):
    """two-float 档第二阶段：状态是 (hi, lo) pair，返回新的 (hi, lo)。"""
    return twofloat.pair_add((cons, lo), _rk3_inc2(dt, du1, du2))


def rk3_q1_pair_hi(cons, lo, dt, du1):
    """two-float 档第一阶段的高位（中间阶段态只读高位）：与 rk3_q1_pair(...)[0] 逐位相同。"""
    return twofloat.pair_add((cons, lo), _rk3_inc1(dt, du1))[0]


def rk3_q2_pair_hi(cons, lo, dt, du1, du2):
    """two-float 档第二阶段的高位（中间阶段态只读高位）：与 rk3_q2_pair(...)[0] 逐位相同。"""
    return twofloat.pair_add((cons, lo), _rk3_inc2(dt, du1, du2))[0]


def rk3_q3_pair(cons, lo, dt, du1, du2, du3):
    """two-float 档第三阶段：状态是 (hi, lo) pair，返回新的 (hi, lo)。"""
    return twofloat.pair_add((cons, lo), _rk3_inc3(dt, du1, du2, du3))


def rk3_step_stages(cons, dt, rhs_fn):
    """SSP-RK3 一步，同时返回三个子步的 RHS。

    返回 (q_new, (du1, du2, du3))，其中 du1 = L(Q^n)、du2 = L(Q*)、
    du3 = L(Q**)（SSP-RK3 的系数 1、3/4+1/4、1/3+2/3）。
    测试用它逐子步取 du；rk3_step 只是丢掉了 du。正式运行（单块和多块）走
    ``kernels.solve_step``，在那里分阶段逐块求右端项，不经过这两个函数。

    三个阶段的组合是 :func:`rk3_q1`、:func:`rk3_q2`、:func:`rk3_q3`；``solve_step`` 也是
    直接调用这三个函数。
    边界在每个子步的 ``rhs_fn`` 里由物理准备走一遍，这里不收边界回调。
    """
    # stage1: Q*  = Q^n + dt*L(Q^n)
    du1 = rhs_fn(cons)
    q1 = rk3_q1(cons, dt, du1)
    # stage2: Q** = 3/4*Q^n + 1/4*(Q* + dt*L(Q*))
    du2 = rhs_fn(q1)
    q2 = rk3_q2(cons, dt, q1, du2)
    # stage3: Q^{n+1} = 1/3*Q^n + 2/3*(Q** + dt*L(Q**))
    du3 = rhs_fn(q2)
    q3 = rk3_q3(cons, dt, q2, du3)
    return q3, (du1, du2, du3)


def rk3_step(cons, dt, rhs_fn):
    """SSP-RK3 一步（只返回推进后的状态；子步 RHS 见 rk3_step_stages）。测试在用，正式运行走
    ``kernels.solve_step``。"""
    q3, _ = rk3_step_stages(cons, dt, rhs_fn)
    return q3


# ==================== DPLUR / DP2M 隐式时间推进 ====================

def flux_jacobian_vec(cons, delta, normal, gamma):
    """法向无粘通量雅可比作用在增量上：``A(n)·δU``（解析式，不组装 5×5 矩阵）。

    ``cons``、``delta`` 形状 (5, ...)（末尾几轴任意）；``normal`` 是法向向量三分量
    ``(nx, ny, nz)``，可以是标量或与 ``cons`` 的末尾几轴同形的数组。曲线网格上法向取该
    计算方向的余子式向量 ``(A1, A2, A3)``（已含面面积 ss），此时就是面积加权法向通量
    ``F_n = (ρu_n, ρu·u_n + p n_x, ..., (ρE+p) u_n)`` 对守恒量的雅可比。热力学与
    :func:`split_thermo` 同口径：``p = (γ-1)(ρE - ½ρ|u|²)``。
    """
    d, rhou, rhov, rhow, rhoE = cons
    dd, dmx, dmy, dmz, dE = delta
    nx, ny, nz = normal
    safe_d = jnp.where(d > 0.0, d, 1.0)
    u = rhou / safe_d
    v = rhov / safe_d
    w = rhow / safe_d
    un = u * nx + v * ny + w * nz
    du = (dmx - u * dd) / safe_d
    dv = (dmy - v * dd) / safe_d
    dw = (dmz - w * dd) / safe_d
    dun = nx * du + ny * dv + nz * dw
    vv2 = u * u + v * v + w * w
    dp = (gamma - 1.0) * (dE - (u * dmx + v * dmy + w * dmz) + 0.5 * vv2 * dd)
    p = (gamma - 1.0) * (rhoE - 0.5 * d * vv2)
    return jnp.stack((
        un * dd + d * dun,
        un * dmx + rhou * dun + nx * dp,
        un * dmy + rhov * dun + ny * dp,
        un * dmz + rhow * dun + nz * dp,
        un * (dE + dp) + (rhoE + p) * dun,
    ))


def _spatial_inner(grid):
    """内区的空间切片（无变量轴），轴序 (k, j, i)。"""
    return grid.inner()[1:]


def _shifted_spatial_slice(grid, axis, step):
    """只有 1 层鬼胞的数组 (..., nk+2, nj+2, ni+2) 上，内区沿计算方向偏移 step 的空间切片。"""
    extents = (grid.ni, grid.nj, grid.nk)          # 计算方向 (i, j, k) 的内点数
    spatial = [slice(1, 1 + extents[2 - d]) for d in range(3)]
    a = 2 - axis
    spatial[a] = slice(1 + step, 1 + extents[axis] + step)
    return tuple(spatial)


def _shifted_delta_slice(grid, axis, step):
    """只有 1 层鬼胞的 δU 数组 (rows, nk+2, nj+2, ni+2) 上，内区沿计算方向偏移 step 的切片。"""
    return (slice(None),) + _shifted_spatial_slice(grid, axis, step)


def dplur_pad_delta(delta_inner, faces, grid, callback=False):
    """内区 δU (rows, nk, nj, ni) → 只有 1 层鬼胞的 δU 数组，并填物理边界鬼层。

    固定边界（壁面、远场、入口）的内区边界点和鬼层置 0（这些点的状态由 ``prepare`` 每次按
    边界条件写入，扰动恒为 0）；周期面按节点/格心口径复制对侧内点；出口/无反射面按零梯度
    复制边界点；入口保持 0。跨块接口的那一层由 1 层交换表（调用方）写入。
    回调块（callback=True）：回调可写所有物理面/块内周期面的边界点与鬼层，这些面的内区
    边界点 δU 一并置零（近似 Dirichlet），鬼层按周期/复制/零规则随之得到 0。
    """
    delta_inner = dplur_zero_fixed_inner(delta_inner, faces, grid, callback=callback)
    rows = delta_inner.shape[0]
    full = jnp.zeros((rows, grid.nk + 2, grid.nj + 2, grid.ni + 2), dtype=jnp.float32)
    full = full.at[(slice(None), slice(1, 1 + grid.nk), slice(1, 1 + grid.nj),
                    slice(1, 1 + grid.ni))].set(delta_inner)
    for face in tuple(faces):
        mode = face_halo_mode(face)
        axis = int(face.axis)
        n = (grid.ni, grid.nj, grid.nk)[axis]
        low = face.side.endswith("-")
        moved = jnp.moveaxis(full, 3 - axis, -1)
        if mode == HALO_PERIODIC:
            skip = bool(face.node_periodic) and n >= 2
            if low:
                moved = moved.at[..., 0].set(moved[..., 1 + (n - 2 if skip else n - 1)])
            else:
                moved = moved.at[..., n + 1].set(moved[..., 1 + (1 if skip else 0)])
        elif mode == HALO_COPY:
            if low:
                moved = moved.at[..., 0].set(moved[..., 1])
            else:
                moved = moved.at[..., n + 1].set(moved[..., n])
        elif mode == HALO_ZERO:
            if low:
                moved = moved.at[..., 0].set(0.0)
            else:
                moved = moved.at[..., n + 1].set(0.0)
        full = jnp.moveaxis(moved, -1, 3 - axis)
    return full


def _face_inner_layer_compact(side, grid):
    """一个面的内区边界点切片（无鬼胞的内区数组 (rows, nk, nj, ni)）。"""
    kz = slice(0, grid.nk)
    jy = slice(0, grid.nj)
    ix = slice(0, grid.ni)
    if side == "i-":
        return (slice(None), kz, jy, slice(0, 1))
    if side == "i+":
        return (slice(None), kz, jy, slice(grid.ni - 1, grid.ni))
    if side == "j-":
        return (slice(None), kz, slice(0, 1), ix)
    if side == "j+":
        return (slice(None), kz, slice(grid.nj - 1, grid.nj), ix)
    if side == "k-":
        return (slice(None), slice(0, 1), jy, ix)
    if side == "k+":
        return (slice(None), slice(grid.nk - 1, grid.nk), jy, ix)
    raise ValueError(f"unknown face side: {side}")


def dplur_zero_fixed_inner(delta, faces, grid, callback=False):
    """把固定边界（壁面、远场、入口）内区边界点上的 δU 置零。

    松弛输出、收敛判据和 ``U^p + δU`` 都要求这些点的边界扰动严格为 0（边界值由
    ``prepare`` 每次按边界条件写入）；补鬼胞前也先过一遍这个函数。
    回调块（callback=True）把回调可写的全部物理面/块内周期面边界点都置零。
    """
    for face in tuple(faces):
        if not callback and getattr(face, "kind", None) not in (WALL, FARFIELD, INFLOW):
            continue
        delta = delta.at[_face_inner_layer_compact(face.side, grid)].set(0.0)
    return delta


def dplur_pack(state, grid, gamma, metrics, dxs, axes, dt_eff, c0, phys, viscous=True,
               mu_t=None):
    """DPLUR 一次内迭代的对角预条件数据（内区切片，FP32）。

    对角 ``D = c0 + Σ_α w_α Γ_{αv}``，``w_α = dt_eff |Ajac| / h_α``，
    谱半径 ``Γ_{αv} = |u·A_α| + c|A_α| + (2γμ_eff/(Pr ρ)) |Ajac| |A_α|² / h_α``
    （``viscous=False`` 时不含粘性项）。``mu_t`` 给出内区涡黏场时
    ``μ_eff = μ + μ_t``（层流为 ``μ``）；Pr 用层流普朗特数（对含 μ_t 的热扩散仍是保守上界）。
    ``dt_eff`` 在 DP2/首步 BDF1 取 dt、DP2M 取 dt/2；
    ``c0`` 在 BDF2/DP2/DP2M 取 3/2、首步 BDF1 取 1。

    返回 ``(inv_D, pack)``：``inv_D = 1/D``；``pack`` 是每个求解方向的
    ``(A1, A2, A3, ½w_αΓ_{αv}, ½w_α)``，供 :func:`dplur_relax` 的邻点项使用。全部为内区数组。
    """
    spatial = _spatial_inner(grid)
    q = state[(slice(None),) + spatial].astype(jnp.float32)
    d, rhou, rhov, rhow, rhoE = q
    safe_d = jnp.where(d > 0.0, d, 1.0)
    u = rhou / safe_d
    v = rhov / safe_d
    w = rhow / safe_d
    vv2 = u * u + v * v + w * w
    p = (gamma - 1.0) * (rhoE - 0.5 * d * vv2)
    c = jnp.sqrt(jnp.maximum(gamma * p / safe_d, 0.0))
    if viscous:
        temp = (rhoE - 0.5 * d * vv2) / (safe_d * phys.Cv)
        temp_safe = jnp.where(temp > 0.0, temp, 0.0)
        mu = phys.amu_C0 * temp_safe ** 1.5 / (phys.Tsb + temp_safe)
        if mu_t is not None:
            mu = mu + mu_t.astype(jnp.float32)
    dt_eff = jnp.asarray(dt_eff, dtype=jnp.float32)
    c0 = jnp.asarray(c0, dtype=jnp.float32)
    jac = jnp.abs(metrics["Ajac"][spatial].astype(jnp.float32))
    diag = c0 + jnp.zeros_like(d)
    pack = []
    for axis in axes:
        keys = _COFACTORS[axis]
        A1 = metrics[keys[0]][spatial].astype(jnp.float32)
        A2 = metrics[keys[1]][spatial].astype(jnp.float32)
        A3 = metrics[keys[2]][spatial].astype(jnp.float32)
        ss2 = A1 * A1 + A2 * A2 + A3 * A3
        ss = jnp.sqrt(ss2)
        un = A1 * u + A2 * v + A3 * w
        h = float(dxs[axis])
        w_alpha = dt_eff * jac / h
        gamma_v = jnp.abs(un) + c * ss
        if viscous:
            gamma_v = gamma_v + (2.0 * gamma * mu / (phys.Pr * safe_d)) * jac * ss2 / h
        diag = diag + w_alpha * gamma_v
        pack.append((A1, A2, A3, 0.5 * w_alpha * gamma_v, 0.5 * w_alpha))
    return 1.0 / diag, tuple(pack)


def dplur_residual(rhs, up, un, uprev, dt, first, residual="bdf2", rhs_n=None):
    """DPLUR 内迭代残差（内区数组）。

    ``rhs`` 是当前迭代状态 Up 的空间残差 ``L(Up)``（内区）；``up``/``un``/``uprev`` 是
    Up、U^n、U^{n-1} 的内区守恒量。``first`` 非零表示首个物理步（BDF1）：
    ``res = Δt L(Up) - (Up - U^n)``。否则为 BDF2/DP2M（论文式 (25)）：
    ``res = Δt L(Up) - (3/2 Up - 2 U^n + 1/2 U^{n-1})``；``residual="cn"`` 时把
    ``Δt L(Up)`` 换成 ``½Δt (L(U^n) + L(Up))``（论文式 (24) 的严格残差，``rhs_n=L(U^n)``）。
    """
    dt = jnp.asarray(dt, dtype=jnp.float32)
    flux_term = dt * rhs
    if residual == "cn":
        flux_term = jnp.where(first > 0, flux_term, 0.5 * dt * (rhs_n + rhs))
    bdf2 = 1.5 * up - 2.0 * un + 0.5 * uprev
    bdf1 = up - un
    return flux_term - jnp.where(first > 0, bdf1, bdf2)


def dplur_relax(delta, res, state, pack, grid, gamma, axes):
    """DPLUR 一次数据并行松弛（论文式 (22)/(25)）：返回内区新的 δU。

    ``delta`` 是只有 1 层鬼胞的 δU 数组 (5, nk+2, nj+2, ni+2)，已填好物理边界与跨块鬼胞；
    ``res`` 是残差（内区）；``state`` 是已准备的守恒量（含鬼胞，只取内区热力学）；
    ``pack`` 是 :func:`dplur_pack` 的邻点系数包。

    每个方向 α 的邻点项为 ``½ w_α [Γ_{αv}(δU_+ + δU_-) - (A_αδU_+ - A_αδU_-)]``
    （``A_α^± = ½(A_α ± Γ_{αv} I)``），对角为 ``D``。
    """
    spatial = _spatial_inner(grid)
    state_inner = state[(slice(None),) + spatial]
    inv_D, axes_pack = pack
    acc = res
    for axis, (A1, A2, A3, half_wg, half_w) in zip(axes, axes_pack):
        plus = delta[_shifted_delta_slice(grid, axis, 1)]
        minus = delta[_shifted_delta_slice(grid, axis, -1)]
        jac_plus = flux_jacobian_vec(state_inner, plus, (A1, A2, A3), gamma)
        jac_minus = flux_jacobian_vec(state_inner, minus, (A1, A2, A3), gamma)
        acc = acc + half_wg[None] * (plus + minus) - half_w[None] * (jac_plus - jac_minus)
    return acc * inv_D[None]


def dplur_transport_pack(state, grid, gamma, metrics, dxs, axes, dt_eff, c0, D_eff, slope):
    """DPLUR 输运方程（SA 的 ρν̃、SST 的 ρk/ρω）的标量对角预条件数据（内区，FP32）。

    输运行是标量输运方程，线性化后法向雅可比只有对角项 ``u·A_α``（不是 5×5 块）。
    ``D_eff`` 是运动扩散系数（SA: ``(μ+ρν̃)/(σρ)``；SST: ``(μ+σ μ_t)/ρ``），``slope`` 是
    破坏项对守恒量的负斜率（Patankar 线性化，正数），对角
    ``D_t = c0 + Σ_α w_α Γ_{αt} + dt_eff·slope``，``Γ_{αt} = |u·A_α| + D_eff |Ajac| |A_α|² / h_α``。
    返回 ``(inv_D, pack)``：``inv_D = 1/D_t``；``pack`` 每方向 ``(c_plus, c_minus)``，
    ``c_± = ½ w_α (Γ_{αt} ∓ u·A_α)``（均为非负，和等于该方向的对角贡献）。
    """
    spatial = _spatial_inner(grid)
    q = state[(slice(None),) + spatial].astype(jnp.float32)
    d, rhou, rhov, rhow, _rhoE = q[:5]
    safe_d = jnp.where(d > 0.0, d, 1.0)
    u = rhou / safe_d
    v = rhov / safe_d
    w = rhow / safe_d
    dt_eff = jnp.asarray(dt_eff, dtype=jnp.float32)
    c0 = jnp.asarray(c0, dtype=jnp.float32)
    jac = jnp.abs(metrics["Ajac"][spatial].astype(jnp.float32))
    diag = c0 + dt_eff * slope.astype(jnp.float32)
    pack = []
    for axis in axes:
        keys = _COFACTORS[axis]
        A1 = metrics[keys[0]][spatial].astype(jnp.float32)
        A2 = metrics[keys[1]][spatial].astype(jnp.float32)
        A3 = metrics[keys[2]][spatial].astype(jnp.float32)
        ss2 = A1 * A1 + A2 * A2 + A3 * A3
        un = A1 * u + A2 * v + A3 * w
        h = float(dxs[axis])
        w_alpha = dt_eff * jac / h
        gamma_t = jnp.abs(un) + D_eff.astype(jnp.float32) * jac * ss2 / h
        diag = diag + w_alpha * gamma_t
        pack.append((0.5 * w_alpha * (gamma_t - un), 0.5 * w_alpha * (gamma_t + un)))
    return 1.0 / diag, tuple(pack)


def dplur_relax_transport(delta_full, row, res_t, inv_D, pack, grid, axes):
    """DPLUR 输运方程一次数据并行松弛（标量）：返回内区该行的新 δq。

    ``delta_full`` 是含 1 层鬼胞的完整 δU 数组 (nvars, nk+2, nj+2, ni+2)，``row`` 是
    该输运行的行号（SA 第 5 行、SST 第 5/6 行）；``res_t`` 是残差（内区）；``pack`` 是
    :func:`dplur_transport_pack` 的邻点系数。
    """
    acc = res_t
    for axis, (c_plus, c_minus) in zip(axes, pack):
        plus = delta_full[(row,) + _shifted_spatial_slice(grid, axis, 1)]
        minus = delta_full[(row,) + _shifted_spatial_slice(grid, axis, -1)]
        acc = acc + c_plus * plus + c_minus * minus
    return acc * inv_D


def dplur_error(delta_inner, rho0, transport=None):
    """DPLUR 收敛判据（论文式 (26)）：内区平均 ``|δρ| / ρ0``。

    ``transport`` 给出 ``(δq_t, q_t)``（输运行的内区增量与当前守恒量）时，再取各输运行
    ``mean(|δq|) / max(mean(|q|), 1e-12)`` 的最大值，避免输运未收敛就提前接受 U^{n+1}。
    """
    err = jnp.mean(jnp.abs(delta_inner[0])) / rho0
    if transport is not None:
        delta_t, q_t = transport
        for index in range(delta_t.shape[0]):
            scale = jnp.maximum(jnp.mean(jnp.abs(q_t[index])), 1e-12)
            err = jnp.maximum(err, jnp.mean(jnp.abs(delta_t[index])) / scale)
    return err
