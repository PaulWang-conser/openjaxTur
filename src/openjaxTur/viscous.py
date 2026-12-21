"""粘性项：CD6/CD8 导数场 → 应力/能量通量 → 通量散度 → du[1..4]。

支持直角网格和曲线坐标度量；本构关系与导数格式：

- 导数（CD6 / CD8）：
    CD6: (45(f1-f-1) - 9(f2-f-2) + (f3-f-3)) / 60h
    CD8: (672(f1-f-1) - 168(f2-f-2) + 32(f3-f-3) - 3(f4-f-4)) / 840h
  阶数已数值验证（Σc*k^3 = Σc*k^5 = Σc*k^7 = 0）。

- 应力与能量通量：
    s11 = (2*ux - 2/3*div)*mu, s22 = (2*vy - 2/3*div)*mu,
    s33 = (2*wz - 2/3*div)*mu
    s12 = (uy+vx)*mu, s13 = (uz+wx)*mu, s23 = (vz+wy)*mu
    E1 = u*s11 + v*s12 + w*s13 + mu*(Cp/Pr)*Tx   （Tx = dT/dx）
    E2 = u*s12 + v*s22 + w*s23 + mu*(Cp/Pr)*Ty
    E3 = u*s13 + v*s23 + w*s33 + mu*(Cp/Pr)*Tz
  x 方向粘性通量 Ev = Ajac*(s11, s12, s13, E1)（直角坐标 Ajac=1），
  对 Ev 沿该方向再求导后正号累加进 du[1..4]（du += Ajac*vis）。

- 无量纲关系：
    T = (rhoE - 0.5*rho*V^2) / (rho*Cv),  Cv = 1/(gamma*(gamma-1)*Ama^2)
    p = T*rho/(gamma*Ama^2),  cc = sqrt(T)/Ama
    mu = amu_C0 * T^1.5 / (Tsb + T)   （Sutherland）
    amu_C0 = (1 + 110.4/Ref_T)/Re,  Tsb = 110.4/Ref_T
"""

import jax.numpy as jnp

from . import config
from .boundary import (LAP, WALL, _EV_WALL_SIGNS,
                       fill_ev_axis, fill_ev_faces, fill_ev_wall_j,
                       fill_faces, fill_halos_i, fill_halos_j, fill_halos_k, fill_wall_j,
                       zero_nonperiodic_ghosts)
from .fields import array_axis

_CD6_A = (45.0, -9.0, 1.0)
_CD6_DEN = 60.0
_CD8_A = (672.0, -168.0, 32.0, -3.0)
_CD8_DEN = 840.0


class PhysParams:
    """无量纲物理参数与派生量。"""

    def __init__(self, gamma=1.4, Ama=1.0, Re=1.0e3, Ref_T=1.0, Pr=0.7, Prt=0.9):
        """保存基本物性，并预计算 Cv、Cp 和 Sutherland 粘性公式所需系数。

        Prt 是湍流 Prandtl 数，只在有涡黏时进热传导项：
        ``muc = Cp*(mu/Pr + mu_t/Prt)``。没有涡黏时严格走 ``mu*cp_over_pr``，
        运算路径与加湍流之前逐位相同。
        """
        self.gamma = gamma
        self.Ama = Ama
        self.Re = Re
        self.Ref_T = Ref_T
        self.Pr = Pr
        self.Prt = Prt
        self.Cv = 1.0 / (gamma * (gamma - 1.0) * Ama * Ama)
        self.Cp = 1.0 / ((gamma - 1.0) * Ama * Ama)
        self.Tsb = 110.4 / Ref_T
        self.amu_C0 = (1.0 / Re) * (1.0 + 110.4 / Ref_T)
        self.cp_over_pr = self.Cp / Pr   # vis_flux_init_c


def band_one_sided(d, f, axis, h, lo=True, hi=True):
    """把 d 沿 axis 的**边界带**（每侧 LAP 层）覆盖成单侧差商。

    公式：

        i=0 : (f1 - f0) / h                                    （1 阶）
        i=1 : (f2 - f0) / (2h)                                 （2 阶）
        i=2 : (f0 - 8f1 + 8f3 - f4) / (12h)                    （4 阶单侧）
        i=3 : (f6 - f0 - 9(f5 - f1) + 45(f4 - f2)) / (60h)     （6 阶单侧）

    顶部（末 4 层）按 tmp = n+LAP-1 对称取。f 与 d 都含 LAP 层鬼胞，
    内区索引为 LAP..LAP+n-1；只覆盖内区，鬼胞不管。

    **物理边界带不用鬼胞，换单侧公式**；`JAC_BOUND`（度量）与
    `DIF_BOUND`（导数/面通量）控制哪一侧启用。
    """
    d = jnp.moveaxis(d, axis, -1)
    f = jnp.moveaxis(f, axis, -1)
    n = f.shape[-1] - 2 * LAP
    if n < 7:
        raise ValueError(f"boundary band width {n} < 7, the one-sided formula for the small side "
                         f"cannot be used")

    st = LAP
    if lo:
        f0, f1, f2, f3, f4, f5, f6 = (f[..., st + k] for k in range(7))
        d = d.at[..., st + 0].set((f1 - f0) / h)
        d = d.at[..., st + 1].set((f2 - f0) / (2.0 * h))
        d = d.at[..., st + 2].set((f0 - 8.0 * f1 + 8.0 * f3 - f4) / (12.0 * h))
        d = d.at[..., st + 3].set(
            (f6 - f0 - 9.0 * (f5 - f1) + 45.0 * (f4 - f2)) / (60.0 * h))
    if hi:
        e = st + n - 1
        g0, g1, g2, g3, g4, g5, g6 = (f[..., e - k] for k in range(7))
        d = d.at[..., e - 0].set((g0 - g1) / h)
        d = d.at[..., e - 1].set((g0 - g2) / (2.0 * h))
        d = d.at[..., e - 2].set((g4 - 8.0 * g3 + 8.0 * g1 - g0) / (12.0 * h))
        d = d.at[..., e - 3].set(
            (g0 - g6 - 9.0 * (g1 - g5) + 45.0 * (g2 - g4)) / (60.0 * h))
    return jnp.moveaxis(d, -1, axis)


def cd_along_axis(g, axis, h, order=6, bound=(0, 0)):
    """沿 shape 轴 axis 的 CD6/CD8 中心差分，输出与输入同形。

    内区结果按中心差分；鬼胞位置的值用边界复制 pad 生成。

    bound=(lo, hi)：任一为 1 时，把该侧 LAP 层覆盖成单侧公式
    （`band_one_sided`）。
    """
    if order == 6:
        coeffs, den, m = _CD6_A, _CD6_DEN, 3
    else:
        coeffs, den, m = _CD8_A, _CD8_DEN, 4
    # 用切片 + 端点复制拼出 g[i+k] / g[i-k]，不做 moveaxis + pad：pad 会为
    # 每个导数各分配一份整场临时数组（12 个导数就是 12 份）。结果与原写法逐位一致
    # （同一组加减顺序，边界仍是端点复制），单变量实测临时量 6.8 MiB -> 0。
    n = g.shape[axis]

    def shifted(k):
        idx = [slice(None)] * g.ndim
        if k > 0:
            idx[axis] = slice(k, n)
            edge = list(idx)
            edge[axis] = slice(n - 1, n)
            return jnp.concatenate([g[tuple(idx)], jnp.repeat(g[tuple(edge)], k, axis=axis)],
                                   axis=axis)
        idx[axis] = slice(0, n + k)
        edge = list(idx)
        edge[axis] = slice(0, 1)
        return jnp.concatenate([jnp.repeat(g[tuple(edge)], -k, axis=axis), g[tuple(idx)]],
                               axis=axis)

    acc = 0.0
    for k, c in enumerate(coeffs, start=1):
        acc = acc + c * (shifted(k) - shifted(-k))
    d = acc / (den * h)
    if bound[0] or bound[1]:
        # band_one_sided 的输入/输出都在原始轴序，不能再搬一次
        d = band_one_sided(d, g, axis, h, lo=bool(bound[0]), hi=bool(bound[1]))
    return d


def dif_bound_for_axis(dif_bound, axis, dif_axis_map=(0, 1, 2)):
    """按 JAX 计算方向及其在 dif_axis_map 中的对应方向取 DIF_BOUND 两侧标志。"""
    if not dif_bound:
        return (0, 0)
    i = 2 * dif_axis_map[axis]
    j = i + 1
    return (int(dif_bound[i]), int(dif_bound[j]))


# Ev 与状态壁面的实现都在 boundary.py；本模块仅保留旧测试使用的别名导入。


def viscous_fluxes(cons, grid, params, bcs, axes=(0,), dx=None, order=6, metrics=None,
                   dif_bound=None, zero_state_ghosts=False, dif_axis_map=(0, 1, 2),
                   farfield=None, faces=None, fill_state_halos=True, area=None,
                   mu_t_fn=None, prt=None, tur_state=None, return_mu_t=False):
    """粘性通量 Ev，是 viscous_rhs 的前半段。cons 为含鬼胞尺寸但鬼胞未填的守恒量；
    内部先填鬼胞（``fill_state_halos=False`` 表示调用方已在 prepare 中准备好状态）。

    dx: 按计算 i/j/k 排列的三元组（代码名为 dx/dy/dz）。
    metrics: 可选，`mesh.compute_metrics_from_coords` 的输出。给出时导数换成协变形式
    ∂f/∂x_l = f_ξ·Ak_l + f_η·Ai_l + f_ζ·As_l，Ev 乘 Ajac 和面积分量。直角度量时与 metrics=None 逐位相同。
    dif_bound: 计算方向的六标志 (i-,i+,j-,j+,k-,k+)。为 1 的一侧，LAP 层导数改走
    单侧公式（`band_one_sided`）；None 等价全 0。
    farfield: 通用 FARFIELD 的 5 分量来流状态，供状态鬼层使用。
    faces: 可选六侧描述；给出时按面填状态和 Ev，支持单侧远场。
    area: 可选，九个面积系数 ``Ajac × 余子式``。按三个计算方向分成三组
    ``((Ajac·Akx, Ajac·Aky, Ajac·Akz), (…Aix…), (…Asx…))``，组的顺序是下面 ``ak`` 表的
    k/i/s（计算 i/j/k 方向），每组依次是 x、y、z 三个分量；**必须和 ``metrics`` 是同一批
    数乘出来的**（同样的乘法、dtype 和舍入），乘错了不报错、只算错。不给（``None``，缺省）
    照旧在函数里用 ``Ajac × metrics`` 现乘，数值与给的时候逐位相同。

    返回堆叠数组 (4·len(axes), nk+8, nj+8, ni+8)：``axes`` 里每个计算方向占四个平面，
    依次是三个动量方向的粘性通量和能量通量，按 ``axes`` 的顺序排列。不求解的方向
    （``dx[axis] <= 0``）也算出平面，只是 viscous_divergence 不对它求导。
    ``return_mu_t=True`` 时返回 ``(fluxes, mu_t)``，``mu_t`` 是与 ``fluxes`` 同空间形状的
    涡黏场（``mu_t_fn is None`` 时为全零场）；DPLUR 对角预条件用它把 μ_t 并入谱半径。

    物理面和块内周期面上的 Ev 鬼胞在这里按单块的规则填好；其余面上的鬼胞是按本块
    本地的守恒量算出来的值。多块路径在交换守恒量以后调用本函数，再用接口上的交换
    覆盖那些鬼胞，然后交给 viscous_divergence。
    """
    if dx is None:
        raise ValueError("viscous_fluxes requires dx")
    axes = tuple(axes)                 # 调用方给迭代器时，下面也只遍历这一次
    dxs = (dx, dx, dx) if isinstance(dx, (int, float)) else dx
    # 计算方向统一为 (i,j,k)；标量数组的空间轴为 (k,j,i)。

    # 0. cons 填计算 i/j/k 三轴鬼胞；状态准备与否由 fill_state_halos 决定。
    f = cons
    if fill_state_halos:
        if faces is not None:
            f = fill_faces(f, faces, grid)
        else:
            f = fill_halos_i(f, bcs[0], grid.ni, farfield=farfield, phys=params)
            if bcs[1] == WALL:
                f = fill_wall_j(f, grid.nj)
            else:
                f = fill_halos_j(f, bcs[1], grid.nj, farfield=farfield, phys=params)
            f = fill_halos_k(f, bcs[2], grid.nk, farfield=farfield, phys=params)
        if zero_state_ghosts:
            # 非周期物理边界的鬼层是 0（没人给它赋值）
            f = zero_nonperiodic_ghosts(f, bcs, preserve_inflow=True)
    # 黏性通量链整段 FP32（含温度和黏性系数的求值）
    f = f.astype(jnp.float32)
    if metrics is not None:
        metrics = {key: value.astype(jnp.float32) for key, value in metrics.items()}
    if area is not None:
        area = tuple(tuple(value.astype(jnp.float32) for value in group) for group in area)

    d, rhou, rhov, rhow, rhoE = f
    # 鬼层被清 0 时（zero_state_ghosts），这里会出现 0/0；只在鬼层取值，
    # 随后 Ev 鬼层也会被清 0，所以不受影响的用保护值兜住即可。
    dsafe = jnp.where(d > 0.0, d, 1.0)
    u = rhou / dsafe
    v = rhov / dsafe
    w = rhow / dsafe
    E_int = rhoE / dsafe - 0.5 * (u * u + v * v + w * w)
    T = E_int / params.Cv
    T = jnp.where(T > 0.0, T, 1.0)
    ghost = jnp.ones_like(d, dtype=bool).at[grid.inner()[1:]].set(False)
    empty = (d == 0) & (rhou == 0) & (rhov == 0) & (rhow == 0) & (rhoE == 0)
    T = jnp.where(ghost & empty, 0.0, T)
    if zero_state_ghosts and fill_state_halos:
        # 派生温度的物理鬼层为零，导数必须读取这个值。
        T = zero_nonperiodic_ghosts(T, bcs, preserve_inflow=True)
    mu = params.amu_C0 * T ** 1.5 / (params.Tsb + T)

    # 1. 导数场（12 个）：cd 沿各轴输出全长。
    # 与求解方向约定一致：dxs[axis] <= 0 表示该方向不求解（如 2D 算例
    # 的 z），该轴导数置 0（场沿该轴均匀时物理导数本为 0）。
    def cd_or_zero(g, axis):
        """计算指定计算方向的中心差分；非求解方向直接返回零导数场。"""
        h = dxs[axis]
        if h <= 0.0:
            return jnp.zeros_like(g)
        return cd_along_axis(g, array_axis(axis), h, order,
                             bound=dif_bound_for_axis(dif_bound, axis, dif_axis_map))

    if metrics is None:
        ux = cd_or_zero(u, 0)
        uy = cd_or_zero(u, 1)
        uz = cd_or_zero(u, 2)
        vx = cd_or_zero(v, 0)
        vy = cd_or_zero(v, 1)
        vz = cd_or_zero(v, 2)
        wx = cd_or_zero(w, 0)
        wy = cd_or_zero(w, 1)
        wz = cd_or_zero(w, 2)
        Tx = cd_or_zero(T, 0)
        Ty = cd_or_zero(T, 1)
        Tz = cd_or_zero(T, 2)
    else:
        # 协变导数：
        #   ∂f/∂x_l = f_ξ * Ak_l + f_η * Ai_l + f_ζ * As_l
        # f_ξ/f_η/f_ζ 是参考空间（ξ∈[0,1]，步长 dxs）上的导数；
        # 键 Ak/Ai/As 分别对应计算 i/j/k（ξ/η/ζ）方向的余子式向量。
        # 直角度量（A*k=1, A*i=A*s=0）时逐位退化为上面的物理导数。
        def cov(f):
            """由三个参考方向导数和网格度量合成物理坐标导数 ``(f_x,f_y,f_z)``。"""
            fk = cd_or_zero(f, 0)
            fi = cd_or_zero(f, 1)
            fs = cd_or_zero(f, 2)
            return tuple(
                fk * metrics[ck] + fi * metrics[ci] + fs * metrics[cs]
                for (ck, ci, cs) in (("Akx", "Aix", "Asx"),
                                     ("Aky", "Aiy", "Asy"),
                                     ("Akz", "Aiz", "Asz")))
        ux, uy, uz = cov(u)
        vx, vy, vz = cov(v)
        wx, wy, wz = cov(w)
        Tx, Ty, Tz = cov(T)

    # 1.5 湍流涡黏（可选）：把 9 个速度导数交给模型回调，复用已算好的导数。
    #     回调为 None 时整段不执行（trace 时裁掉），mu_eff is mu、muc 走原式，
    #     数值与加湍流之前逐位相同。
    if mu_t_fn is None:
        mu_eff = mu
        muc = mu * params.cp_over_pr
        mu_t = jnp.zeros_like(mu) if return_mu_t else None
    else:
        derivs = (ux, uy, uz, vx, vy, vz, wx, wy, wz)
        # 曲线网格：cov() 给的是 J 缩放梯度（少一次 Ajac）。粘性通量那边靠
        # evv() 里的 Ajac 抵消，但**模型回调要的是物理导数**：不还原的话
        # 涡量/应变率小 ~1/Ajac（实测比值 2.916e-08 正好是 1/J），SST 的
        # f2*|Omega| 分支永远选不上，mu_t 被高估（中位 48 倍、最大 1.5e4 倍）。
        # 只乘在传给回调的这份副本上，sxx/Ev 那一路不动。
        if metrics is not None:
            _aj = metrics["Ajac"]
            derivs = tuple(g * _aj for g in derivs)
        # 传给模型的**状态**：带输运方程的模型要从第 5 行起取 rho*nu_tilde /
        # rho*k / rho*omega。cons 只含 5 个 Euler 分量（调用方传 q[:5]），
        # 直接用 f 会让 state[5] 越界——JAX 的索引不报错而是 clamp 到末行，
        # 于是 SA 读到 rho*E 当 nu_tilde，mu_t 被放大几十万倍。
        # 所以完整状态由调用方经 tur_state 显式传进来；没给时退回 f（层流/
        # 零方程/LES 都不读第 5 行以后的量，行为不变）。
        mu_t = mu_t_fn(d, u, v, w, mu, derivs, f if tur_state is None else tur_state)
        mu_eff = mu + mu_t
        # 湍流热扩散：mu/Pr + mu_t/Prt。Prt 缺省取 params.Prt。
        prt_value = params.Prt if prt is None else prt
        muc = params.Cp * (mu / params.Pr + mu_t / prt_value)

    # 2. 应力（vis_flux_s_ker）
    div = ux + vy + wz
    s11 = (2.0 * ux - 2.0 / 3.0 * div) * mu_eff
    s22 = (2.0 * vy - 2.0 / 3.0 * div) * mu_eff
    s33 = (2.0 * wz - 2.0 / 3.0 * div) * mu_eff
    s12 = (uy + vx) * mu_eff
    s13 = (uz + wx) * mu_eff
    s23 = (vz + wy) * mu_eff

    # 3. 能量通量（vis_flux_e_ker）
    E1 = u * s11 + v * s12 + w * s13 + muc * Tx
    E2 = u * s12 + v * s22 + w * s23 + muc * Ty
    E3 = u * s13 + v * s23 + w * s33 + muc * Tz

    # 4. 每个方向：Ev 组装 → 填鬼胞
    # 直角（metrics=None）：Ev 分量就是应力本身（Ajac=1）。
    # 曲线（metrics）：Ev 分量带面积度量：
    #   akx = Ajac*Akx（对应方向那一组面积分量），Ev1 = akx*s11+aky*s12+akz*s13
    # 即 Ev = J⁻¹(Ak·S)，与讲义 `V̂1 = J⁻¹(ξ_x V1 + ξ_y V2)` 完全一致。
    if metrics is None:
        ev_by_axis = {
            0: (s11, s12, s13, E1),
            1: (s12, s22, s23, E2),
            2: (s13, s23, s33, E3),
        }
    else:
        ak = {0: ("Akx", "Aky", "Akz"), 1: ("Aix", "Aiy", "Aiz"),
              2: ("Asx", "Asy", "Asz")}

        def evv(axis):
            """把一个计算方向的应力/能量通量投影到曲线坐标的面积加权通量。"""
            if area is None:
                aj = metrics["Ajac"]
                ax, ay, az = (aj * metrics[c] for c in ak[axis])
            else:
                ax, ay, az = area[axis]
            return (ax * s11 + ay * s12 + az * s13,
                    ax * s12 + ay * s22 + az * s23,
                    ax * s13 + ay * s23 + az * s33,
                    ax * E1 + ay * E2 + az * E3)
        ev_by_axis = {0: evv(0), 1: evv(1), 2: evv(2)}
    nxi_by_axis = {0: grid.ni, 1: grid.nj, 2: grid.nk}
    fluxes = []
    for axis in axes:
        Ev_stack = jnp.stack(ev_by_axis[axis])      # (4, z, y, x)
        if faces is not None:
            Ev_stack = fill_ev_faces(Ev_stack, faces, grid)
        else:
            # 单元测试直接调 viscous_fluxes(faces=None)：按轴级 bc 填（没有六侧描述时的兜底）。
            # 正式运行（runner/multiblock）总是给 Block.faces，走上面那一支。
            Ev_stack = fill_ev_axis(Ev_stack, axis, bcs[axis], nxi_by_axis[axis],
                                    is_ev=True)
        if zero_state_ghosts:
            # 粘性通量 kernel 同样只跑内区，Ev 鬼层没被算过（是 0）；
            # 顶部（z+ 未打开 DIF_BOUND）那个中心差分会读到它。
            Ev_stack = zero_nonperiodic_ghosts(Ev_stack, bcs)
        fluxes.append(Ev_stack)
    if not fluxes:                     # 没有计算方向：给一个空的堆叠数组，求导那一段自然得零
        ev = jnp.zeros((0, *grid.shape[1:]), dtype=s11.dtype)
    else:
        ev = jnp.concatenate(fluxes, axis=0)
    return (ev, mu_t) if return_mu_t else ev


def viscous_divergence(fluxes, grid, axes=(0,), dx=None, order=6, metrics=None,
                       dif_bound=None, dif_axis_map=(0, 1, 2), dtype=None):
    """粘性右端项，是 viscous_rhs 的后半段：对每个计算方向的 Ev 求导，正号累加进
    du[1..4]（内区）。

    ``fluxes`` 是 viscous_fluxes 的输出，形状 (4·len(axes), nk+8, nj+8, ni+8)。返回与
    守恒量同 shape 的 du（鬼胞区为 0）。axes、dx、order、metrics、dif_bound、dif_axis_map
    要与算这份 ``fluxes`` 时传的相同：平面的排法由 ``axes`` 定。

    ``dtype`` 是累加右端项用的精度，缺省与 ``fluxes`` 相同。单块传守恒量的精度（正式路径由
    ``Block.viscous_dtype`` 带着经 :func:`multiblock.build_single` 传进来，测试里的 ``viscous_rhs``
    自己传），与拆分以前一致：守恒量是 FP32 而度量是 FP64 时，原函数按 FP32 累加，
    最后乘 Ajac 才升到 FP64。
    """
    if dx is None:
        raise ValueError("viscous_divergence requires dx")
    axes = tuple(axes)
    # Ev 和累加都用 FP32
    fluxes = fluxes.astype(jnp.float32)
    dtype = jnp.float32
    if metrics is not None:
        metrics = {key: value.astype(jnp.float32) for key, value in metrics.items()}
    dxs = (dx, dx, dx) if isinstance(dx, (int, float)) else dx
    # du follows the incoming flux row count (5 Euler rows), not grid.shape
    # Ev carries 4 components per solved axis; the right-hand side has 5 Euler rows
    du = jnp.zeros((fluxes.shape[0] // (4 * max(len(axes), 1)) * 5,) + tuple(grid.shape[1:]),
                   dtype=fluxes.dtype if dtype is None else dtype)
    sl_inner = grid.inner()
    for position, axis in enumerate(axes):
        for i, var in enumerate((1, 2, 3, 4)):
            if dxs[axis] <= 0.0:
                continue                           # 该方向不求解
            # Ev 求导同样带 D0_bound[2i]/[2i+1]：边界带换单侧
            dEv = cd_along_axis(fluxes[4 * position + i], array_axis(axis), dxs[axis],
                                order, bound=dif_bound_for_axis(dif_bound, axis, dif_axis_map))
            add = dEv[sl_inner[1:]]                # 内区（3 维）
            # 累加按 du 的精度：守恒量是 FP32 而度量是 FP64 时 dEv 是 FP64，写回 FP32 的 du 要转回它的
            # 精度。直接 .add() 会触发 JAX 的 scatter 告警（以后会报错），但它的口径是先提升到共同精度、
            # 相加完才转回累加器精度——先把加数舍入再相加会改变结果：两方向的贡献 16777216.0 和
            # −16777215.5 原本相消得 0.5，先舍加数得 0.0。所以异 dtype 时显式按同一个
            # 口径写：先算 du + add，再把和转回 du.dtype 写回；同 dtype 照旧 .add()。
            if add.dtype != du.dtype:
                window = (var,) + sl_inner[1:]
                du = du.at[window].set((du[window] + add).astype(du.dtype))
            else:
                du = du.at[(var,) + sl_inner[1:]].add(add)
    if metrics is not None:
        # 散度同样只带 Ajac（与无粘同口径）
        du = du * metrics["Ajac"]
    du = du.astype(jnp.float32)
    return du


def viscous_rhs(cons, grid, params, bcs, axes=(0,), dx=None, order=6, metrics=None,
                dif_bound=None, zero_state_ghosts=False, dif_axis_map=(0, 1, 2),
                farfield=None, faces=None, fill_state_halos=True):
    """粘性 RHS。cons 为含鬼胞尺寸但鬼胞未填的守恒量；内部先填鬼胞。

    dx: 按计算 i/j/k 排列的三元组（代码名为 dx/dy/dz）。返回与 cons 同 shape 的 du（鬼胞区为 0）。
    metrics: 可选，`mesh.compute_metrics_from_coords` 的输出。给出时
    导数换成协变形式 ∂f/∂x_l = f_ξ·Ak_l + f_η·Ai_l + f_ζ·As_l，散度
    乘 Ajac。直角度量时与
    metrics=None **逐位相同**。
    dif_bound: 计算方向的六标志 (i-,i+,j-,j+,k-,k+)。为 1 的一侧，
    LAP 层导数改走单侧公式（`band_one_sided`）；None 等价全 0。
    farfield: 通用 FARFIELD 的 5 分量来流状态，供状态鬼层和 Ev 零梯度使用。
    faces: 可选六侧描述；给出时按面填状态和 Ev，支持单侧远场。
    fill_state_halos: False 表示调用方已在 prepare 中准备好状态。

    它是 viscous_fluxes 和 viscous_divergence 的顺序组合，两段之间只多传一个堆叠
    数组。正式运行（单块和多块）在 ``multiblock.solve_step`` 里分两段调用，不经过它；
    测试用它一次算完。
    """
    if dx is None:                              # 报自己的名字，与拆分之前相同
        raise ValueError("viscous_rhs requires dx")
    axes = tuple(axes)           # 拆分以前只遍历一次 axes；两段拿到的要是同一组方向
    return viscous_divergence(
        viscous_fluxes(cons, grid, params, bcs, axes=axes, dx=dx, order=order,
                       metrics=metrics, dif_bound=dif_bound,
                       zero_state_ghosts=zero_state_ghosts, dif_axis_map=dif_axis_map,
                       farfield=farfield,
                       faces=faces, fill_state_halos=fill_state_halos),
        grid, axes=axes, dx=dx, order=order, metrics=metrics, dif_bound=dif_bound,
        dif_axis_map=dif_axis_map, dtype=cons.dtype)
