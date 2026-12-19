"""零方程湍流模型（BL，Baldy–Lo 型；Wilcox《Turbulence Modeling for CFD》第 2 版 p77）。

本模块只算**涡黏系数** ``mu_t``，不碰求解器：输入当前守恒量（含鬼胞）和几何，输出
``mu_t``（同形状，含鬼胞）。接进求解器由 ``viscous.viscous_fluxes`` 的 ``mu_t``
参数完成。

模型定义采用 Baldy–Lo 型零方程模型（Wilcox《Turbulence Modeling for CFD》第 2 版 p77），
按有限差分节点实现：

1. **全程向量化**：沿法向线用 ``jnp.argmax``（取第一个最大值，与严格不等号等价）
   和 ``lax.associative_scan`` 的累积逻辑或，所有法向线一次算完，GPU 上不留
   Python 循环。
2. **壁面距离按格点算**：壁面那层节点 ``yy = 0``，往外依次 ``h, 2h, …``，
   不做半格修正。
3. **壁面层直接置 0**：壁面就是节点，壁面层 ``mu_t = 0``。

只支持法向沿 j 的壁面；i/k 向壁面遇到就报错，不静默算错。
"""

from contextlib import nullcontext

import jax
import jax.numpy as jnp
import numpy as np

from .boundary import LAP, WALL

# ---- 模型常数----
# 模型常数。
BL_AP = 26.0          # 壁面阻尼指数 AP
BL_CCP = 1.6          # 外层常数 Ccp
BL_CKLEB = 0.3        # Klebanoff 间歇因子常数 Ckleb
BL_CWK = 0.25         # 尾迹函数常数 Cwk
BL_AKT = 0.4          # von Kármán 常数 κ
BL_AK = 0.0168        # 外层常数 AK

#: 湍流模型的注册表：名字 -> (守恒量个数, 类别)。``physics.turbulence`` 从这里的键里选。
#:
#: - ``laminar`` / ``dns``：``mu_t ≡ 0``，5 个守恒量；``laminar`` 按 ``dns`` 处理；
#: - ``bl``：零方程 Baldocchi–Lo 模型，5 个守恒量；
#: - ``les-*``：亚格子模型族，5 个守恒量。**每种 LES 模型一个名字**，以后加新的只往这里
#:   注册一项，求解器和配置不用改。
MODEL_TABLE = {
    "laminar": (5, "none"),
    "dns": (5, "none"),
    "bl": (5, "rans"),
    # Smagorinsky（静态）：文献模型，不是 QKM。保留作对照和退化基准。
    "les-sm": (5, "les"),
    "les-dsm": (5, "les"),
    # SA（Spalart-Allmaras）：第 6 分量是 rho*nu_tilde（守恒形式）。
    "sa": (6, "rans"),
    # SST（Menter k-omega）：第 6、7 分量是 rho*k、rho*omega。
    "sst": (7, "rans"),
    # QKM（齐涵的准动态亚格子动能一方程）：第 6 分量是 rho*k_sgs。
    "les-qkm": (6, "les"),
}

#: ``physics.turbulence`` 的合法取值（``MODEL_TABLE`` 的键，按插入顺序）。
MODEL_NAMES = tuple(MODEL_TABLE)

#: 带输运方程的模型（SA/SST）在 ``MODEL_TABLE`` 里会标成 ``(6, "rans")`` / ``(7, "rans")``；
#: 零方程和 LES 都是 5 个守恒量。
def n_vars(model):
    """该模型的守恒量个数。"""
    try:
        return MODEL_TABLE[model][0]
    except KeyError:
        raise ValueError(f"unknown turbulence model: {model!r}; "
                         f"options: {MODEL_NAMES}") from None


def _cumany(x, axis=-1):
    """沿 ``axis`` 的累积逻辑或：``out[..., i] = any(x[..., :i+1])``。

    用 ``lax.associative_scan``（结合律成立，log 深度并行），不展开成 Python 循环。
    jax 0.12 的 ``jnp`` 没有 ``cummax``/``cumany``，这是它们的等价实现。
    """
    return jax.lax.associative_scan(jnp.logical_or, x, axis=axis)


def _cummax(x, axis=-1):
    """沿 ``axis`` 的累积最大：``out[..., i] = max(x[..., :i+1])``。"""
    return jax.lax.associative_scan(jnp.maximum, x, axis=axis)


def bl_model_1d(yy, mu, d, u, omiga):
    """一维 BL 模型。

    yy, mu, d, u, omiga: 沿**末轴** ``n`` 是一条法向线，索引 0 是壁面第一点。前面可以有任意批维，一次算完全部线。
    返回 ``mu_t``，同形状。

    四个步骤：

    1. ``TW = max_j |mu(j)*omiga(j)|``（壁面剪切，取全线上最大）；``Ret = sqrt(d(1)*TW)/mu(1)``
    2. ``Udif = max_j u(j)``；``F(y) = y*|omiga|*(1-exp(-y*Ret/AP))``，``Fmax`` 取**第一个**
       峰值，``etamax`` 是对应的 ``y``
    3. ``Fwak = min(etamax*Fmax, Cwk*etamax*Udif^2/Fmax)``
    4. 内层 ``visti = d*(AKT*y*(1-exp(-y*Ret/AP)))^2*|omiga|``；
       外层 ``visto = AK*Ccp*d*Fwak*Fkleb``，``Fkleb = 1/(1+5.5*(Ckleb*y/etamax)^6)``；
       **一旦** ``|visto| < |visti|``，从该点起全部改用 ``visto``

    数值保护：``Fmax``、``etamax``、``d(1)``、``mu(1)`` 都可能为 0（静止场、全零鬼层），
    除法和开方先抬底数再算，``where`` 挑回；不会产生 NaN/Inf。
    """
    tiny = 1e-30

    # yy 是长度 n 的向量；批量调用时前面有批维，先广播到与状态同形，
    # 后面的 take_along_axis / where 才能逐元素对齐。
    yy = jnp.broadcast_to(yy, jnp.shape(mu))

    # 1. 壁面剪切与摩擦雷诺数
    shear = jnp.abs(mu * omiga)
    TW = jnp.max(shear, axis=-1, keepdims=True)
    d_wall = d[..., 0:1]
    mu_wall = mu[..., 0:1]
    Ret = jnp.sqrt(jnp.maximum(d_wall * TW, 0.0)) / jnp.maximum(mu_wall, tiny)

    # 2. 最大速度与 F 峰。argmax 返回第一个最大值的下标，
    #    严格不等号保证并列时留第一个。
    Udif = jnp.max(u, axis=-1, keepdims=True)
    etap = yy * Ret
    damp = 1.0 - jnp.exp(-etap / BL_AP)
    FF = yy * jnp.abs(omiga) * damp
    idx = jnp.argmax(FF, axis=-1)[..., None]
    Fmax = jnp.max(FF, axis=-1, keepdims=True)
    etamax = jnp.take_along_axis(yy, idx, axis=-1)

    # 3. 尾迹参数
    Fwak = jnp.minimum(etamax * Fmax,
                       BL_CWK * etamax * Udif * Udif / jnp.maximum(Fmax, tiny))

    # 4. 内层 / 外层黏性
    bl = BL_AKT * yy * damp
    visti = d * bl * bl * jnp.abs(omiga)
    Fkleb = 1.0 / (1.0 + 5.5 * (BL_CKLEB * yy / jnp.maximum(etamax, tiny)) ** 6)
    visto = BL_AK * BL_CCP * d * Fwak * Fkleb

    # 切换：一旦置 1 就不再回退，等价于"从该点起累积为真"
    switched = _cumany(jnp.abs(visto) < jnp.abs(visti), axis=-1)
    return jnp.where(switched, visto, visti)


# ======================= 三维部分：涡量与壁面线 ======================

def vorticity_magnitude(cons, params, dxs, metrics=None, dif_bound=None,
                       order=6, dif_axis_map=(0, 1, 2)):
    """节点上的涡量模 ``Omega = sqrt((wy-vz)^2 + (uz-wx)^2 + (vx-uy)^2)``。

    cons: ``(5, nk+2L, nj+2L, ni+2L)`` 守恒量（已填好鬼胞）。
    dxs: 计算方向 (i,j,k) 的步长；``dxs[axis] <= 0`` 表示该方向不求解，导数置 0
         （与 ``viscous.cd_or_zero`` 同一口径）。
    metrics: ``mesh.compute_metrics_from_coords`` 的输出；给出时走协变导数
        ``df/dx_l = f_xi*Ak_l + f_eta*Ai_l + f_zeta*As_l``。
    dif_bound: DIF_BOUND 六标志；为 1 的一侧边界带改走单侧公式。
    order: 差分阶数（6 或 8），**必须和应力用的那一遍相同**（``viscous_fluxes`` 的
        ``order``），否则涡量与应力来自两套精度。
    dif_axis_map: 六标志到计算方向的映射，同样必须和 ``viscous_fluxes`` 传的一致；
        漏传会让 ``dif_bound`` 的六个开关错位。

    返回 ``(nk+2L, nj+2L, ni+2L)``。边界按 ``dif_bound`` 与单侧带处理，
    内区全部有值——壁面是节点，壁面层需要 ``|mu*Omega|`` 来定 ``TW``。

    **优先走 ``viscous_fluxes`` 里复用导数的那条路**（``mu_t_fn`` 回调）：那个函数
    已经算好同样的 9 个速度导数，再调本函数等于把 CD6/CD8 算两遍。本函数留给独立
    测试和诊断用。
    """
    from .viscous import cd_along_axis, dif_bound_for_axis

    d = cons[0]
    dsafe = jnp.where(d > 0.0, d, 1.0)
    u = cons[1] / dsafe
    v = cons[2] / dsafe
    w = cons[3] / dsafe

    def cd(g, axis):
        """该计算方向的中心差分；不求解的方向给零场。"""
        h = dxs[axis]
        if h <= 0.0:
            return jnp.zeros_like(g)
        # 数组轴：计算 (i,j,k) -> 数组 (k,j,i) 的 2/1/0
        return cd_along_axis(g, 2 - axis, h, order,
                             bound=dif_bound_for_axis(dif_bound, axis, dif_axis_map))

    ui, uj, uk = cd(u, 0), cd(u, 1), cd(u, 2)
    vi, vj, vk = cd(v, 0), cd(v, 1), cd(v, 2)
    wi, wj, wk = cd(w, 0), cd(w, 1), cd(w, 2)

    if metrics is None:
        # 直角坐标：df/dx = f_i, df/dy = f_j, df/dz = f_k
        ux, uy, uz = ui, uj, uk
        vx, vy, vz = vi, vj, vk
        wx, wy, wz = wi, wj, wk
    else:
        # 协变导数
        # **必须乘 Ajac**。余子式口径下真实导数是
        #     df/dx_l = Ajac * (f_xi*Ak_l + f_eta*Ai_l + f_zeta*As_l)
        # 因为 Ajac = 1/J，而 A_k 是余子式（= J * dxi_k/dx_l）。
        # 原来漏了这个 Ajac，涡量被少算 ~1e7 倍（Ajac 内区 3.4e5..3.8e7），
        # 于是 SST 的生成项 Pk = mu_t*Omega^2 少算 ~1e14 倍，湍流永远长不起来
        # 。
        # 判据（解析流场 u = y，真实涡量 = 1）：
        #   不乘 Ajac -> mean = 3.09e-07
        #   乘 Ajac   -> mean = 1.0001
        aj = metrics["Ajac"]
        akx, aky, akz = aj * metrics["Akx"], aj * metrics["Aky"], aj * metrics["Akz"]
        aix, aiy, aiz = aj * metrics["Aix"], aj * metrics["Aiy"], aj * metrics["Aiz"]
        asx, asy, asz = aj * metrics["Asx"], aj * metrics["Asy"], aj * metrics["Asz"]
        ux = ui * akx + uj * aix + uk * asx
        uy = ui * aky + uj * aiy + uk * asy
        uz = ui * akz + uj * aiz + uk * asz
        vx = vi * akx + vj * aix + vk * asx
        vy = vi * aky + vj * aiy + vk * asy
        vz = vi * akz + vj * aiz + vk * asz
        wx = wi * akx + wj * aix + wk * asx
        wy = wi * aky + wj * aiy + wk * asy
        wz = wi * akz + wj * aiz + wk * asz

    return jnp.sqrt((wy - vz) ** 2 + (uz - wx) ** 2 + (vx - uy) ** 2)


def wall_normal_axis(faces):
    """块里壁面所在的计算方向；没有壁面返回 None。

    第一版只支持法向沿 j（计算方向 1）的壁面。有壁面但方向不是 j 时报错，不静默
    算错（方案 5.5）。多个壁面方向不一致也报错。
    """
    axes = {face.axis for face in (faces or ()) if face.kind == WALL}
    if not axes:
        return None
    if len(axes) > 1:
        raise ValueError(f"wall faces on more than one direction {sorted(axes)}; "
                         f"the zero-equation model supports one normal direction")
    axis = axes.pop()
    if axis != 1:
        raise ValueError(f"wall normal is direction {axis}; the zero-equation model "
                         f"only supports walls with normal along j (direction 1)")
    return axis


# ========================= 三维主入口 =============================

class ZeroEquationBL:
    """零方程 BL 模型：输入当前状态，输出湍流黏性系数 ``mu_t``（含鬼胞）。

    几何（哪些面是壁面、法向是哪条轴、网格步长）只和网格有关，在 ``__init__`` 里
    算好；``__call__`` 只随状态变。JIT 追踪时几何是常量。

    faces: 六侧描述（``boundary.FaceBoundary`` 的序列）。没有壁面时 ``mu_t`` 恒为 0，
            不报错。
    dxs: 计算方向 (i,j,k) 的步长。
    metrics: 可选，``mesh.compute_metrics_from_coords`` 的输出（曲线网格的涡量与壁面
             距离用它）；None 表示直角坐标。
    dif_bound: 可选，DIF_BOUND 六标志。
    """

    def __init__(self, grid, params, faces=None, dxs=None, metrics=None, dif_bound=None,
                 coords=None, order=6, dif_axis_map=(0, 1, 2)):
        self.grid = grid
        self.params = params
        self.faces = tuple(faces or ())
        self.dxs = dxs
        self.metrics = metrics
        self.dif_bound = dif_bound
        # 差分阶数与六标志映射：必须和 viscous_fluxes 传的同一套，否则涡量和应力来自
        # 两套精度/两套边界带。
        self.order = order
        self.dif_axis_map = dif_axis_map
        # 曲线网格的坐标场（Axx/Ayy/Azz，形状 (nk, nj, ni)）。给出时壁面距离按坐标的
        # 欧氏距离算；不给时按均匀步长 dxs[axis] 累加（直角网格）。
        self.coords = coords
        self.axis = wall_normal_axis(self.faces)
        # 壁面线的方向：法向沿 j，线沿数组轴 1（数组轴序 (k, j, i)）
        self.line_axis = 1

    def _wall_lines(self, n):
        """每条壁面的法向线参数：``(side, ys)``，``ys`` 是节点到壁面的距离（沿法向）。

        ``side`` 是 "-" 或 "+"：壁面在低侧（j 最小）还是高侧（j 最大）。
        **以格点算**：壁面那层节点 ``ys = 0``，往外递增。

        壁面距离的两种口径：

        - ``coords is None``（直角网格、内置算例）：``ys = 0, h, 2h, …``，``h = dxs[axis]``；
        - 给了 ``coords``（CGNS 曲线网格）：按**坐标的欧氏距离**沿法向累加相邻节点的线段
          长度。拉伸网格上 `Ret = sqrt(d*TW)/mu` 和 `F(y)` 才正确。

        返回的 ``ys`` 形状：直角时 ``(n,)``；曲线时 ``(nk, n, ni)``——每条法向线一套
        距离，因为网格线长度随位置变。``bl_model_1d`` 按末轴广播，两种都能吃。
        """
        walls = [f for f in self.faces if f.kind == WALL]
        if not walls:
            return []
        if self.coords is None:
            h = self.dxs[self.axis] if self.dxs else 1.0
            # ys 恒为"从壁面往外的距离"：索引 0 是壁面（0），往外递增。
            # 高侧壁面的数据在 __call__ 里翻过之后再交给 bl_model_1d，所以这里两侧同一条 ys。
            ys = jnp.arange(n, dtype=jnp.float64) * h
            return [(face.side[-1], ys) for face in walls]

        # 曲线网格：沿法向（j，数组轴 1）累加相邻节点的欧氏距离。
        #
        # **coords 可能是含鬼层的全场，也可能是内区**：``multiblock`` 装配
        # 时把坐标补成和状态一样的 (nk+2L, nj+2L, ni+2L) 传进来（``Block.coords``），而
        # ``eddy_viscosity`` 那条独立入口可能给内区。原来这里按注释「coords 是内区」直接用，
        # 全场时会多算 2L 层、``ys`` 的末轴变成 n+2L，和线数据（内区 n）对不上，
        # ``broadcast_to`` 报 Incompatible types for broadcasting: float64[49,417,99] 和
        # float64[41,409,91]（CGNS 平板 + bl 实测）。按形状判断，全场就切内区。
        x = jnp.asarray(self.coords["Axx"])
        y = jnp.asarray(self.coords["Ayy"])
        z = jnp.asarray(self.coords["Azz"])
        if tuple(jnp.shape(x)) == tuple(self.grid.shape[1:]):
            inner = self.grid.inner()[1:]
            x, y, z = x[inner], y[inner], z[inner]
        # 相邻节点线段长度，形状 (nk, nj-1, ni)
        seg = jnp.sqrt((x[:, 1:, :] - x[:, :-1, :]) ** 2
                       + (y[:, 1:, :] - y[:, :-1, :]) ** 2
                       + (z[:, 1:, :] - z[:, :-1, :]) ** 2)
        zero = jnp.zeros((seg.shape[0], 1, seg.shape[2]), dtype=seg.dtype)
        out = []
        for face in walls:
            if face.side[-1] == "-":
                # 低侧壁面：从 j=0 起算
                cum = jnp.concatenate([zero, jnp.cumsum(seg, axis=1)], axis=1)
            else:
                # 高侧壁面：从 j=nj-1 起算，往回累加
                cum = jnp.concatenate([zero, jnp.cumsum(seg[:, ::-1, :], axis=1)], axis=1)
            out.append((face.side[-1], cum))
        return out

    def __call__(self, cons):
        """算 ``mu_t``，返回 ``(nk+2L, nj+2L, ni+2L)``（与 ``cons[0]`` 同形）。"""
        grid = self.grid
        params = self.params
        shape = cons.shape[1:]
        if self.axis is None:
            # 块里没有壁面：mu_t 恒为 0
            return jnp.zeros_like(cons[0])

        # 1. 原始量与物性
        d = cons[0]
        dsafe = jnp.where(d > 0.0, d, 1.0)
        u = cons[1] / dsafe
        v = cons[2] / dsafe
        w = cons[3] / dsafe
        E_int = cons[4] / dsafe - 0.5 * (u * u + v * v + w * w)
        T = E_int / params.Cv
        T = jnp.where(T > 0.0, T, 1.0)
        mu = params.amu_C0 * T ** 1.5 / (params.Tsb + T)

        # 2. 涡量与速度模
        omiga = vorticity_magnitude(cons, params, self.dxs or (1.0, 1.0, 1.0),
                                    metrics=self.metrics, dif_bound=self.dif_bound,
                                    order=self.order, dif_axis_map=self.dif_axis_map)
        speed = jnp.sqrt(u * u + v * v + w * w)
        return self.mu_t_from_fields(d, speed, mu, omiga)

    def mu_t_from_fields(self, d, speed, mu, omiga):
        """由**已经算好的**密度、速度模、分子黏性和涡量算 ``mu_t``（含鬼层）。

        这是 :meth:`__call__` 的后半段，也是 :func:`bl_callback` 直接调用的入口：
        ``viscous_fluxes`` 里已经算过 9 个速度导数，涡量由它们合成，不必再走一遍
        CD6/CD8。

        d/speed/mu/omiga: 都是 ``(nk+2L, nj+2L, ni+2L)``。
        返回同形状的 ``mu_t``。
        """
        if self.axis is None:
            return jnp.zeros_like(d)

        shape = jnp.shape(d)
        n = shape[self.line_axis] - 2 * LAP
        acc = None
        for side, ys in self._wall_lines(n):
            sl = [slice(None)] * 3
            sl[self.line_axis] = slice(LAP, LAP + n)
            sl = tuple(sl)
            line_mu = jnp.moveaxis(mu[sl], self.line_axis, -1)
            line_d = jnp.moveaxis(d[sl], self.line_axis, -1)
            line_u = jnp.moveaxis(speed[sl], self.line_axis, -1)
            line_om = jnp.moveaxis(omiga[sl], self.line_axis, -1)
            # 曲线网格的 ys 是内区形状 (nk, n, ni)；线数据是全场切片后 moveaxis 的形状
            # (nk+2L, ni+2L, n)，横向带鬼胞。这里把 ys 的法向挪到末轴、横向各补 LAP 层
            # （边缘复制），再按需广播到线数据的形状。
            if ys.ndim == 3:
                ys = jnp.moveaxis(ys, self.line_axis, -1)          # (nk, ni, n)
                ys = jnp.pad(ys, [(LAP, LAP), (LAP, LAP), (0, 0)], mode="edge")
            if side == "+":
                # 高侧壁面：把线翻过来，让索引 0 是壁面
                line_mu = jnp.flip(line_mu, axis=-1)
                line_d = jnp.flip(line_d, axis=-1)
                line_u = jnp.flip(line_u, axis=-1)
                line_om = jnp.flip(line_om, axis=-1)
            mt = bl_model_1d(ys, line_mu, line_d, line_u, line_om)
            # bl_model_1d 的索引 0 恒是壁面第一点（高侧壁面已在上面翻过），所以
            # 先在这一维把壁面层置 0，再翻回、再转轴——顺序反了会把 0 置到另一侧。
            mt = mt.at[..., 0].set(0.0)
            if side == "+":
                mt = jnp.flip(mt, axis=-1)
            mt = jnp.moveaxis(mt, -1, self.line_axis)
            acc = mt if acc is None else jnp.minimum(acc, mt)

        # 铺回全场：内区用 acc，鬼层保持 0（由 fill_mu_t_ghosts 按面填）
        full = jnp.zeros_like(d)
        inner = [slice(None)] * 3
        inner[self.line_axis] = slice(LAP, LAP + n)
        return full.at[tuple(inner)].set(acc)


def fill_mu_t_ghosts(mu_t, faces, grid):
    """按面的 kind 填 ``mu_t`` 的鬼层（方案 3.4）。

    我们的黏性项在壁面侧走单侧带（``dif_band(kind)`` 对 WALL 返回 True），壁面那
    ``LAP`` 层的导数不读鬼层，所以壁面侧 ``mu_t`` 鬼层取什么都行；这里统一按"复制
    最近内点"处理，避免 ``0*inf`` 和中间数组上的无意义值。周期面按对侧环绕（与状态
    /Ev 鬼层同一口径）。

    faces: 六侧描述。给出时按面填；None 时不动鬼层（全零）。
    """
    if not faces:
        return mu_t
    from .boundary import PERIODIC

    for face in faces:
        axis = face.axis
        arr_axis = 2 - axis          # 计算 (i,j,k) -> 数组 (k,j,i)
        n = grid.n_inner[arr_axis]
        moved = jnp.moveaxis(mu_t, arr_axis, -1)
        if face.kind == PERIODIC:
            # 周期面：低侧鬼层取高侧内点，反之亦然
            low = moved[..., LAP + n - LAP: LAP + n]
            high = moved[..., LAP: LAP + LAP]
            moved = moved.at[..., :LAP].set(low)
            moved = moved.at[..., LAP + n:].set(high)
        elif face.side[-1] == "-":
            moved = moved.at[..., :LAP].set(moved[..., LAP:LAP + 1])
        else:
            moved = moved.at[..., LAP + n:].set(moved[..., LAP + n - 1:LAP + n])
        mu_t = jnp.moveaxis(moved, -1, arr_axis)
    return mu_t


def eddy_viscosity(model, cons, grid, params, faces=None, dxs=None, metrics=None,
                   dif_bound=None, order=6, dif_axis_map=(0, 1, 2), coords=None):
    """统一入口：按 model 返回涡黏系数。

    model: MODEL_TABLE 的键。laminar/dns 返回全零；bl 走 ZeroEquationBL；les-* 走
    LES_MODELS 里注册的亚格子模型。返回含鬼层的空间场。
    """
    if model not in MODEL_TABLE:
        raise ValueError(f"unknown turbulence model: {model!r}; options: {MODEL_NAMES}")
    if MODEL_TABLE[model][1] == "none":
        return jnp.zeros(cons.shape[1:], dtype=cons.dtype)
    if model == "bl":
        bl = ZeroEquationBL(grid, params, faces=faces, dxs=dxs, metrics=metrics,
                            dif_bound=dif_bound, coords=coords, order=order,
                            dif_axis_map=dif_axis_map)
        mu_t = bl(cons)
        return fill_mu_t_ghosts(mu_t, faces, grid)
    dxs = dxs or (1.0, 1.0, 1.0)
    d, u, v, w, mu, derivs = velocity_derivs(
        cons, grid, params, dxs, metrics=metrics, dif_bound=dif_bound,
        order=order, dif_axis_map=dif_axis_map)
    mu_t_fn = les_callback(dxs, cons.shape[1:], model=model, grid=grid, params=params,
                           faces=faces, metrics=metrics, dif_bound=dif_bound,
                           order=order, dif_axis_map=dif_axis_map, coords=coords)
    return mu_t_fn(d, u, v, w, mu, derivs, cons)


# =============== 存盘与续算：运输量、涡黏场 ===============
#
# 检查点里除了 5 个 Euler 原始量，还要记下湍流模型的运输量（SA 的 ρν̃、SST 的 ρk/ρω）
# 和这一刻实际用的涡黏 mu_t。层流没有这两样，只记模型名。
# 运输量进状态的第 5 行起，续算要写回；mu_t 是诊断量，续算只读回、不回填。

#: 各模型的运输量名字（守恒形式，与状态变量轴从第 5 行起一一对应）。
#: 检查点按这些名字存 ``_tur{块号}``，读回时按模型名核对，不把一种模型的运输量
#: 当成另一种的（SA 的 ρν̃ 和 QKM 的 ρk_sgs 都是 6 行，混了不报错只算错）。
TRANSPORT_NAMES = {
    "laminar": (),
    "dns": (),
    "bl": (),
    "les-sm": (),
    "les-dsm": (),
    "sa": ("rho_nu_tilde",),
    "sst": ("rho_k", "rho_omega"),
    "les-qkm": ("rho_k_sgs",),
}


def transport_names(model):
    """该模型的运输量名字（层流和零方程/LES 是空元组）。名字不在注册表里报错。"""
    try:
        return TRANSPORT_NAMES[model]
    except KeyError:
        raise ValueError(f"unknown turbulence model: {model!r}; "
                         f"options: {MODEL_NAMES}") from None


def velocity_derivs(cons, grid, params, dxs, metrics=None, dif_bound=None,
                    order=6, dif_axis_map=(0, 1, 2)):
    """一块状态的原始量、分子黏性和 9 个速度导数（物理坐标）。

    口径与 ``viscous.viscous_fluxes`` 里那一段逐项相同：直角走 ``cd_along_axis``，
    曲线走 ``f_ξ·Ak + f_η·Ai + f_ζ·As`` 的协变合成，非求解方向（``dxs[axis] <= 0``）
    的导数置 0。返回 ``(d, u, v, w, mu, derivs)``，``derivs`` 按 :data:`DERIV_NAMES`
    的顺序（ux, uy, uz, vx, vy, vz, wx, wy, wz）。

    **只在存盘和诊断时用。** 推进时涡黏由 ``viscous_fluxes`` 内部算，导数已经算过一遍，
    不走这里（否则每步多算 9 次 CD6/CD8，GPU 上最贵的一项）。
    """
    from .viscous import cd_along_axis, dif_bound_for_axis
    dxs = (dxs, dxs, dxs) if isinstance(dxs, (int, float)) else tuple(dxs)
    d = cons[0]
    dsafe = jnp.where(d > 0.0, d, 1.0)
    u, v, w = cons[1] / dsafe, cons[2] / dsafe, cons[3] / dsafe
    E_int = cons[4] / dsafe - 0.5 * (u * u + v * v + w * w)
    T = E_int / params.Cv
    T = jnp.where(T > 0.0, T, 1.0)
    mu = params.amu_C0 * T ** 1.5 / (params.Tsb + T)

    def cd(g, axis):
        h = dxs[axis]
        if h <= 0.0:
            return jnp.zeros_like(g)
        return cd_along_axis(g, 2 - axis, h, order,
                             bound=dif_bound_for_axis(dif_bound, axis, dif_axis_map))

    if metrics is None:
        derivs = tuple(cd(f, axis) for f in (u, v, w) for axis in (0, 1, 2))
    else:
        def cov(f):
            """由三个参考方向导数和网格度量合成物理坐标导数 (f_x, f_y, f_z)。"""
            fk, fi, fs = cd(f, 0), cd(f, 1), cd(f, 2)
            return tuple(fk * metrics[ck] + fi * metrics[ci] + fs * metrics[cs]
                         for (ck, ci, cs) in (("Akx", "Aix", "Asx"),
                                              ("Aky", "Aiy", "Asy"),
                                              ("Akz", "Aiz", "Asz")))
        # cov() 给的是 J 缩放梯度（少一次 Ajac），模型回调要的是物理导数；
        # 与 viscous_fluxes 里传给 mu_t_fn 的那份同一口径。
        _aj = metrics["Ajac"]
        derivs = tuple(item * _aj for f in (u, v, w) for item in cov(f))
    return d, u, v, w, mu, derivs


def mu_t_field(model, cons, grid, params, mu_t_fn=None, faces=None, dxs=None,
               metrics=None, dif_bound=None, order=6, dif_axis_map=(0, 1, 2),
               coords=None):
    """一块状态在该模型下的 ``mu_t`` 全场（含鬼层）。存盘和诊断用。

    层流（``laminar``/``dns``）恒为 0。别的模型走各自的 ``mu_t_fn``：导数由
    :func:`velocity_derivs` 现算，口径与求解器一致。``mu_t_fn`` 给出时直接用它
    （``runner`` 造好的那一份，保证存下来的就是求解器实际用的），不给就按模型现造。
    """
    if model not in MODEL_TABLE:
        raise ValueError(f"unknown turbulence model: {model!r}; options: {MODEL_NAMES}")
    shape = tuple(jnp.shape(cons)[1:])
    if MODEL_TABLE[model][1] == "none":
        return jnp.zeros_like(cons[0])
    dxs = dxs if dxs is not None else (1.0, 1.0, 1.0)
    d, u, v, w, mu, derivs = velocity_derivs(
        cons, grid, params, dxs, metrics=metrics, dif_bound=dif_bound,
        order=order, dif_axis_map=dif_axis_map)
    if mu_t_fn is None:
        mu_t_fn = _model_mu_t_fn(model, grid, params, shape=shape, faces=faces, dxs=dxs,
                                 metrics=metrics, dif_bound=dif_bound, order=order,
                                 dif_axis_map=dif_axis_map, coords=coords)
    return mu_t_fn(d, u, v, w, mu, derivs, cons)


def _model_mu_t_fn(model, grid, params, shape=None, faces=None, dxs=None, metrics=None,
                   dif_bound=None, order=6, dif_axis_map=(0, 1, 2), coords=None):
    """按模型名造一个 ``mu_t_fn``（:func:`mu_t_field` 在没拿到现成回调时用）。

    造的必须是**求解器那一条**：BL 直接返回 ``mu_t_from_fields`` 的结果、鬼层留 0
    （``bl_callback`` 就是这么做的），这里不另做 ``fill_mu_t_ghosts``——存盘只取内区，
    鬼层取什么都不影响，但口径要和推进时一致，才敢说存下来的就是用的那一份。
    """
    shape = tuple(grid.shape[1:]) if shape is None else tuple(shape)
    dxs = dxs if dxs is not None else (1.0, 1.0, 1.0)
    if model == "bl":
        bl = ZeroEquationBL(grid, params, faces=faces, dxs=dxs, metrics=metrics,
                            dif_bound=dif_bound, coords=coords, order=order,
                            dif_axis_map=dif_axis_map)

        def bl_fn(rho, u, v, w, mu, derivs, state):
            ux, uy, uz, vx, vy, vz, wx, wy, wz = derivs
            omiga = jnp.sqrt((wy - vz) ** 2 + (uz - wx) ** 2 + (vx - uy) ** 2)
            speed = jnp.sqrt(u * u + v * v + w * w)
            return bl.mu_t_from_fields(rho, speed, mu, omiga)

        return bl_fn
    if model == "sa":
        return sa_mu_t_callback()
    if model == "sst":
        return sst_mu_t_callback(grid, params, faces=faces, dxs=dxs, metrics=metrics,
                                 dif_bound=dif_bound, order=order,
                                 dif_axis_map=dif_axis_map, coords=coords)
    if model == "les-qkm":
        return qkm_mu_t_callback(dxs)
    return les_callback(dxs, shape, model=model, grid=grid, params=params,
                        faces=faces, metrics=metrics, dif_bound=dif_bound,
                        order=order, dif_axis_map=dif_axis_map, coords=coords)


def checkpoint_fields(index, model, cons, block, params, mu_t_fn=None, order=6):
    """一块在检查点里的湍流字段：``{"_tur{index}": …, "_mu_t{index}": …}``。

    层流（``laminar``/``dns``）返回空字典：没有湍流就没有 ``mu_t`` 可存，``_meta.turbulence``
    只记模型名。别的模型**都写 mu_t**（BL 和代数 LES 没有运输量，
    但涡黏不为零）；运输量取**状态里那几行**（守恒形式、内区，续算原样写回），只有带输运
    方程的模型才有。涡黏是这一刻求解器实际用的那一份（内区）。

    ``cons`` 是含鬼层的整块状态（``(nvars, nk+2L, nj+2L, ni+2L)``）；``block`` 是
    ``multiblock.Block``，几何、度量和边界带都从它取。
    """
    if MODEL_TABLE.get(model, (5, "none"))[1] == "none":
        # 层流/DNS：没有湍流，两个数组都不写（_meta 只记模型名）
        return {}
    inner = block.grid.inner()
    out = {}
    names = transport_names(model)
    if names:
        out[f"_tur{index}"] = np.asarray(cons[(slice(5, 5 + len(names)),) + inner[1:]])
    # mu_t 对所有非层流模型都存：BL 和代数 LES 没有运输量，但涡黏不为零，
    # 正是要看的东西（原来 `if not names: return {}` 把它们一起跳过了）。
    device = getattr(block, "device", None)
    with nullcontext() if device is None else jax.default_device(device):
        full = mu_t_field(model, cons, block.grid, params, mu_t_fn=mu_t_fn,
                          faces=block.faces, dxs=block.dxs, metrics=block.metrics,
                          dif_bound=block.execution.band, order=order,
                          dif_axis_map=block.dif_axis_map,
                          coords=getattr(block, "coords", None))
    out[f"_mu_t{index}"] = np.asarray(full[inner[1:]])
    return out


# ==================== 接入 viscous_fluxes 的回调 =====================

#: 速度导数元组的分量顺序。``viscous_fluxes`` 算出的 9 个速度导数按这个顺序传给
#: 模型回调；温度导数 ``Tx/Ty/Tz`` 不进回调（BL 和 LES 都不用，SA/SST 也不用）。
DERIV_NAMES = ("ux", "uy", "uz", "vx", "vy", "vz", "wx", "wy", "wz")


def bl_callback(grid, params, faces, dxs=None, metrics=None, dif_bound=None,
                 coords=None, order=6, dif_axis_map=(0, 1, 2)):
    """造一个 BL 的 ``mu_t_fn`` 回调，交给 :func:`viscous.viscous_fluxes`。

    回调签名::

        mu_t_fn(rho, u, v, w, mu, derivs, state) -> mu_t

    ``derivs`` 是 :data:`DERIV_NAMES` 顺序的 9 个速度导数（**物理坐标**导数，曲线
    网格已在 ``viscous_fluxes`` 里做过协变合成），``state`` 是 ``(5, ...)`` 守恒量。
    几何（壁面位置、步长、度量、坐标、阶数）全部闭包进来，只和网格有关——换网格时
    重建这个回调即可。

    回调内部**不重新算导数**：涡量直接从传进来的 9 个导数合成
    ``Omega = sqrt((wy-vz)^2 + (uz-wx)^2 + (vx-uy)^2)``，省掉 ``viscous_fluxes``
    已经算过的 9 次 CD6/CD8（GPU 上这一项最贵）。
    """
    if dxs is None:
        raise ValueError("bl_callback needs dxs (the step sizes of the three directions)")
    model = ZeroEquationBL(grid, params, faces=faces, dxs=dxs, metrics=metrics,
                           dif_bound=dif_bound, coords=coords, order=order,
                           dif_axis_map=dif_axis_map)

    def mu_t_fn(rho, u, v, w, mu, derivs, state):
        """由已有导数算 ``mu_t``（含鬼层）。"""
        ux, uy, uz, vx, vy, vz, wx, wy, wz = derivs
        omiga = jnp.sqrt((wy - vz) ** 2 + (uz - wx) ** 2 + (vx - uy) ** 2)
        speed = jnp.sqrt(u * u + v * v + w * w)
        return model.mu_t_from_fields(rho, speed, mu, omiga)

    return mu_t_fn


# ====================== LES：亚格子涡黏（SGS） =======================
#
# 按文献实现的亚格子涡黏模型。
#
# 走的是和 BL 一样的 mu_t_fn 回调：viscous_fluxes 内部已经算好 9 个速度导数，
# LES 的应变率张量直接由它们合成，一个导数都不用重算。

#: Smagorinsky 常数（Lilly 1967 的常用取值 0.17；经典范围 0.1~0.2）
LES_CS = 0.17

#: van Driest 壁面阻尼常数 A+（经典值 26）
LES_A_PLUS = 26.0


def strain_rate_magnitude(derivs):
    """应变率张量模 ``|S| = sqrt(2*S_ij*S_ij)``，由 9 个速度导数合成。

    derivs 是 :data:`DERIV_NAMES` 顺序的 ``(ux, uy, uz, vx, vy, vz, wx, wy, wz)``，
    **物理坐标**导数（曲线网格已在 ``viscous_fluxes`` 里做过协变合成）。

    ``S_ij = 0.5*(du_i/dx_j + du_j/dx_i)``，所以:

        |S|^2 = 2*(S11^2 + S22^2 + S33^2 + 2*S12^2 + 2*S13^2 + 2*S23^2)

    散度项 ``S_ii = ux+vy+wz`` 这里**不减掉**：不可压时它本来就该是 0，可压 LES 的
    Smagorinsky 一般也不做迹消除。
    """
    ux, uy, uz, vx, vy, vz, wx, wy, wz = derivs
    s11 = ux
    s22 = vy
    s33 = wz
    s12 = 0.5 * (uy + vx)
    s13 = 0.5 * (uz + wx)
    s23 = 0.5 * (vz + wy)
    return jnp.sqrt(2.0 * (s11 * s11 + s22 * s22 + s33 * s33
                             + 2.0 * (s12 * s12 + s13 * s13 + s23 * s23)))


def filter_width(dxs, shape, metrics=None):
    """网格滤波宽度 Delta=(hx*hy*hz)^(1/3)，返回与状态同形的场。

    直角网格（metrics is None）：dxs[axis]<=0（不求解方向）按 1 处理。
    曲线/CGNS 网格（metrics 给出）：CGNS 的 dxs 是参考坐标步长 (1,1,1)，不是物理
    间距，不能当滤波尺度；用局部单元体积 J=1/Ajac 的立方根 Delta=(1/Ajac)^(1/3)
    （Ajac=1/J）。拉伸平板网格近壁 Delta~3e-3、顶面~1.4e-2；用 dxs=1 会把 Delta
    放大 1e2~1e3 倍、mu_sgs 放大 1e4~1e5 倍。
    """
    if metrics is not None:
        aj = jnp.maximum(jnp.asarray(metrics["Ajac"], dtype=jnp.float64), 1e-300)
        delta = jnp.cbrt(1.0 / aj)
        if tuple(delta.shape) != tuple(shape):
            delta = jnp.broadcast_to(delta, shape)
        return delta
    h = [float(dx) if dx > 0.0 else 1.0 for dx in dxs]
    delta = (h[0] * h[1] * h[2]) ** (1.0 / 3.0)
    return jnp.full(shape, delta, dtype=jnp.float64)

def smagorinsky_mu_t(d, mu, derivs, delta, cs=LES_CS):
    """经典 Smagorinsky 亚格子涡黏 mu_sgs=rho*(Cs*Delta)^2*|S|。

    这里是不带阻尼的 Smagorinsky 项；壁面 van Driest 阻尼由 les_callback 在拿到
    grid/faces 时统一乘（见 _van_driest_damping_sq）。
    """
    delta = jnp.asarray(delta, dtype=d.dtype)
    s = strain_rate_magnitude(derivs)
    return d * (cs * delta) ** 2 * s

def _van_driest_damping_sq(rho, mu, derivs, dw, walls, grid, a_plus=LES_A_PLUS):
    """van Driest 壁面阻尼 f_D^2，f_D = 1 - exp(-y+/A+)。

    y+ = dw * u_tau / nu_w，u_tau 用壁面层分子剪应力估计
    sqrt(mu_w*|du_t/dn|_w/rho_w)（壁面法向 j，切向 u、w）。dw 是 wall_distance 的
    全场距离；没有壁面时返回全 1。壁面层 dw=0 -> y+=0 -> f_D=0，mu_sgs 在壁面严格为 0。
    """
    # dw 来自曲线坐标/壁面距离，可能是 FP64；阻尼按 rho/mu 的精度算，不能把整条
    # 黏性通量链（mu_t -> Ev）抬成 FP64。
    dtype = jnp.result_type(rho, mu)
    dw = jnp.asarray(dw, dtype=dtype)
    out = jnp.ones_like(rho, dtype=dtype)
    if grid is None or not walls:
        return out
    rho_s = jnp.where(rho > 0.0, rho, 1.0)
    mu_s = jnp.maximum(mu, 1e-30)
    uy, wy = derivs[1], derivs[8]
    for face in walls:
        jw = LAP if face.side.endswith("-") else LAP + grid.nj - 1
        uy_w = jnp.take(uy, jw, axis=1)
        wy_w = jnp.take(wy, jw, axis=1)
        rho_w = jnp.take(rho_s, jw, axis=1)
        mu_w = jnp.take(mu_s, jw, axis=1)
        shear = jnp.sqrt(uy_w * uy_w + wy_w * wy_w)
        u_tau = jnp.sqrt(jnp.maximum(mu_w * shear / rho_w, 0.0))
        nu_w = mu_w / rho_w
        yplus = dw * jnp.expand_dims(u_tau, 1) / jnp.maximum(
            jnp.expand_dims(nu_w, 1), 1e-30)
        fd = 1.0 - jnp.exp(-jnp.maximum(yplus, 0.0) / float(a_plus))
        out = out * fd * fd
    return out


def les_callback(dxs, shape, model="les-sm", grid=None, params=None, faces=None,
                 metrics=None, dif_bound=None, order=6, dif_axis_map=(0, 1, 2),
                 coords=None, **options):
    """按名字造一个 LES 亚格子模型的 mu_t_fn 回调。

    签名与 bl_callback 一致：mu_t_fn(rho,u,v,w,mu,derivs,state) -> mu_t。
    model 是 LES_MODELS 的键（les-sm / les-dsm）。options 透传给模型工厂。
    grid/faces/coords 给出且存在 j 法向 WALL 面时，按 wall_damping 处理壁面
    （缺省 les-sm 用 van Driest 阻尼、les-dsm 只在壁面层置 0；不给出时保持纯模型，
    单元测试用）。metrics 给出时滤波宽度和 DSM 的 test-filter 梯度都走曲线度量
    （CGNS 网格 dxs=(1,1,1)）。
    """
    try:
        factory = LES_MODELS[model]
    except KeyError:
        raise ValueError(f"unknown LES model: {model!r}; options: {tuple(LES_MODELS)}") from None
    # 壁面处理：静态 Smagorinsky 用 van Driest 阻尼（经典做法）；DSM 标准做法不加
    # van Driest（靠动态系数），默认只在壁面层把 mu_sgs 置 0。可显式覆盖。
    default_damp = "van_driest" if model == "les-sm" else "wall_zero"
    damp = options.pop("wall_damping", default_damp)
    # DSM 的 test_filter 要跳过鬼层：viscous_fluxes 的 u = rhou/dsafe 在空鬼层处给出 0，
    # 1-2-1 滤波会把内区边缘污染。
    base = factory(dxs, shape, metrics=metrics, dif_bound=dif_bound, order=order,
                   dif_axis_map=dif_axis_map, **options)
    walls = tuple(f for f in (faces or ())
                  if getattr(f, "kind", None) == WALL and getattr(f, "axis", None) == 1)
    if grid is None or not walls or damp in (None, "none"):
        return base
    dw = wall_distance(grid.shape[1:], faces, grid, dxs, coords=coords)
    if damp == "wall_zero":
        # 布尔掩码（1 字节/点），乘的时候再转成 mu_t 的精度，避免 FP64 常量/输出。
        wall_mask = dw > 0.0

        def mu_t_fn(rho, u, v, w, mu, derivs, state):
            mu_t = base(rho, u, v, w, mu, derivs, state)
            return mu_t * wall_mask.astype(mu_t.dtype)

        return mu_t_fn
    if damp == "van_driest":
        def mu_t_fn(rho, u, v, w, mu, derivs, state):
            mu_t = base(rho, u, v, w, mu, derivs, state)
            damping = _van_driest_damping_sq(rho, mu, derivs, dw, walls, grid)
            return mu_t * damping.astype(mu_t.dtype)

        return mu_t_fn
    raise ValueError(f"unknown wall_damping: {damp!r}; options: van_driest/wall_zero/none")

def _les_smagorinsky_callback(dxs, shape, cs=LES_CS, metrics=None, **_):
    """静态 Smagorinsky 的回调（les-sm）。滤波宽度由网格定；壁面阻尼在 les_callback。"""
    delta = filter_width(dxs, shape, metrics=metrics)

    def mu_t_fn(rho, u, v, w, mu, derivs, state):
        return smagorinsky_mu_t(rho, mu, derivs, delta, cs)

    return mu_t_fn

DSM_ALPHA = 2.0
DSM_CS_MIN = 0.0


def test_filter(g, alpha=DSM_ALPHA):
    # Symmetric 3-point box filter along each direction (width ~ 2*Delta).
    # Edge padding keeps the interior untouched.
    out = g
    for axis in range(3):
        m = jnp.moveaxis(out, axis, -1)
        m = jnp.pad(m, [(0, 0)] * (m.ndim - 1) + [(1, 1)], mode="edge")
        m = 0.25 * (m[..., :-2] + 2.0 * m[..., 1:-1] + m[..., 2:])
        out = jnp.moveaxis(m, -1, axis)
    return out


def _strain_components(d):
    # Return the 6 independent strain components and |S| from 9 velocity derivatives.
    ux, uy, uz, vx, vy, vz, wx, wy, wz = d
    s11, s22, s33 = ux, vy, wz
    s12, s13, s23 = 0.5 * (uy + vx), 0.5 * (uz + wx), 0.5 * (vz + wy)
    mag = jnp.sqrt(2.0 * (s11 * s11 + s22 * s22 + s33 * s33
                          + 2.0 * (s12 * s12 + s13 * s13 + s23 * s23)))
    return (s11, s22, s33, s12, s13, s23), mag


def dsm_cs2(u, v, w, derivs, delta, dxs, order=6, alpha=DSM_ALPHA,
            cs_min=DSM_CS_MIN, metrics=None, dif_bound=None,
            dif_axis_map=(0, 1, 2)):
    # Dynamic Smagorinsky coefficient from the Germano identity (Lilly least squares).
    #
    #   L_ij = filter(u_i u_j) - filter(u_i) filter(u_j)
    #   M_ij = alpha^2 |S~| S~_ij - filter(|S| S_ij)
    #   Cs^2 = -<L_ij M_ij> / (2 Delta^2 <M_ij M_ij>)
    #
    # Point-wise evaluation (no homogeneous-direction averaging), clipped at cs_min.
    from .viscous import cd_along_axis, dif_bound_for_axis

    S, Smag = _strain_components(derivs)

    # 注：出口开单侧差分带（boundary.dif_band），边界带的导数只用内点、不读鬼层；
    # 不开带时中心差分读到出口鬼层的初场零值，会把内区最后几层污染成虚假梯度，
    # DSM 的 test_filter 再放大成 NaN。

    uf, vf, wf = test_filter(u, alpha), test_filter(v, alpha), test_filter(w, alpha)

    if metrics is None:
        def grads(f):
            return tuple(
                jnp.zeros_like(f) if dxs[a] <= 0.0 else
                cd_along_axis(f, 2 - a, dxs[a], order,
                              bound=dif_bound_for_axis(dif_bound, a, dif_axis_map))
                for a in (0, 1, 2))
    else:
        def grads(f):
            return _physical_gradient(f, dxs, (0, 1, 2), order, dif_bound,
                                      dif_axis_map, metrics)

    guf, gvf, gwf = grads(uf), grads(vf), grads(wf)
    df = guf + gvf + gwf
    Sf, Smagf = _strain_components(df)

    uu = test_filter(u * u, alpha) - uf * uf
    vv = test_filter(v * v, alpha) - vf * vf
    ww = test_filter(w * w, alpha) - wf * wf
    uv = test_filter(u * v, alpha) - uf * vf
    uw = test_filter(u * w, alpha) - uf * wf
    vw = test_filter(v * w, alpha) - vf * wf
    L = (uu, vv, ww, uv, uw, vw)

    a2 = alpha * alpha
    M = (a2 * Smagf * Sf[0] - test_filter(Smag * S[0], alpha),
         a2 * Smagf * Sf[1] - test_filter(Smag * S[1], alpha),
         a2 * Smagf * Sf[2] - test_filter(Smag * S[2], alpha),
         a2 * Smagf * Sf[3] - test_filter(Smag * S[3], alpha),
         a2 * Smagf * Sf[4] - test_filter(Smag * S[4], alpha),
         a2 * Smagf * Sf[5] - test_filter(Smag * S[5], alpha))

    LM = L[0] * M[0] + L[1] * M[1] + L[2] * M[2] + 2.0 * (L[3] * M[3] + L[4] * M[4] + L[5] * M[5])
    MM = M[0] * M[0] + M[1] * M[1] + M[2] * M[2] + 2.0 * (M[3] * M[3] + M[4] * M[4] + M[5] * M[5])
    den = jnp.maximum(2.0 * delta * delta * MM, 1e-30)
    return jnp.maximum(-LM / den, cs_min)

def dsm_mu_t(rho, u, v, w, derivs, delta, dxs, order=6, alpha=DSM_ALPHA,
             metrics=None, dif_bound=None, dif_axis_map=(0, 1, 2)):
    # Dynamic Smagorinsky eddy viscosity: mu_sgs = rho * Cs^2 * Delta^2 * |S|
    dtype = jnp.result_type(rho, derivs[0])
    delta = jnp.asarray(delta, dtype=dtype)
    # 度量（来自曲线网格）可能是 FP64 的主机常量；test-filter 的物理梯度必须和
    # 黏性通量链同精度，否则 CS^2 与 mu_t 被抬成 FP64、Ev 翻倍占显存。
    if metrics is not None:
        metrics = {key: jnp.asarray(value, dtype=dtype) for key, value in metrics.items()}
    Smag = strain_rate_magnitude(derivs)
    cs2 = dsm_cs2(u, v, w, derivs, delta, dxs, order=order, alpha=alpha,
                  metrics=metrics, dif_bound=dif_bound, dif_axis_map=dif_axis_map)
    return (rho * cs2 * delta * delta * Smag).astype(dtype)

def _les_dsm_callback(dxs, shape, order=6, alpha=DSM_ALPHA, metrics=None,
                      dif_bound=None, dif_axis_map=(0, 1, 2), **_):
    # Dynamic Smagorinsky callback (les-dsm). Filter width from grid; test filter
    # runs on the current velocity each call (physical gradients on curved grids).
    delta = filter_width(dxs, shape, metrics=metrics)

    def mu_t_fn(rho, u, v, w, mu, derivs, state):
        return dsm_mu_t(rho, u, v, w, derivs, delta, dxs, order=order, alpha=alpha,
                        metrics=metrics, dif_bound=dif_bound,
                        dif_axis_map=dif_axis_map)

    return mu_t_fn


#: LES 模型注册表：``physics.turbulence`` 的名字 -> 回调工厂。
#:
#: 加新模型只往这里注册一项（比如齐涵的 QKM），求解器、配置、``viscous_fluxes`` 都不用改。
#: 工厂签名统一为 ``factory(dxs, shape, **options) -> mu_t_fn``。
LES_MODELS = {
    "les-sm": _les_smagorinsky_callback,
    "les-dsm": _les_dsm_callback,
}


# ========================= 运输行的初场填充 ======================

def edge_padded_row(values, grid, dtype=None):
    """把一个**内区形状**的场写成 ``(1, nk+2L, nj+2L, ni+2L)`` 的一行，鬼层按 edge 延拓。

    为什么鬼层不能留 0：入口面 ``i-`` 是 ``INFLOW``，它的状态鬼层模式是
    ``HALO_KEEP``（保持初场给的值）。初场鬼层若是 0、内区是来流值，``sst_rhs`` 的
    ``grad()`` 对全场做 CD6 时会跨这个落差差分，入口内区第一列给出
    ``du_w = 2.33e7``，比第二列大 7 个量级，要求 ``dt < 4.3e-8``。
    按 edge 延拓（等价零梯度）以后入口两侧的值一致，差分不再放大。

    ``WALL`` 侧的鬼层会被 ``sst_callback``/``sa_callback`` 的壁面条件覆写，
    ``PERIODIC`` 侧随后由 ``boundary.fill_faces`` 环绕覆盖，两处口径都不受影响。
    """
    out = jnp.asarray(values)
    if dtype is not None:
        out = out.astype(dtype)
    for axis in range(out.ndim):
        lo = [slice(None)] * out.ndim
        hi = [slice(None)] * out.ndim
        lo[axis] = slice(0, 1)
        hi[axis] = slice(out.shape[axis] - 1, out.shape[axis])
        out = jnp.concatenate([jnp.repeat(out[tuple(lo)], LAP, axis=axis),
                               out,
                               jnp.repeat(out[tuple(hi)], LAP, axis=axis)], axis=axis)
    return out.reshape((1,) + tuple(out.shape))


# ========================= 壁面距离场（SA/SST 用） =====================

def wall_distance(cons_shape, faces, grid, dxs, coords=None, strict=False, batch=4096):
    """内点到最近壁面的距离 ``dw``（全场，含鬼层时鬼层填最近内点的值）。

    SA 和 SST 的源项里 ``dw`` 是**逐点**用的（``S1``、``r``、``Q3`` 三处），所以必须是
    全场距离场，不是 BL 那个沿法向线的一维 ``yy``。

    算法：

    - **壁面法向沿 j**：每一列 ``(i,k)`` 沿 j 累加相邻节点的线段长度。显存 ``O(n_vol)``。
    - **壁面法向不是 j**：回退到分块暴力搜索（壁面点分批，每批求一次最小值再合并）。

    **几何前提（重要）**：沿 j 累加得到的是「沿网格线的弧长」，只有当**网格线垂直于
    壁面**时它才等于「到壁面的最短距离」。真正的欧氏最短距离搜索不依赖这个前提。所以：

    - 平板、槽道、零攻角外流（壁面与 j 网格线垂直）：逐列累加**等于**最短距离；
    - 斜壁面、有攻角的翼型（``boundary.aoa != 0``）：逐列累加**大于**最短距离，
      ``dw`` 偏大，SA/SST 的源项会低估耗散。这种情形要用 ``strict=True`` 走真正的
      欧氏搜索（见下）。

    ``strict=False``（缺省）按上表选算法；``strict=True`` 一律走欧氏最短距离搜索，
    不受几何前提限制，代价是显存和时间。

    coords 给出时（CGNS 曲线网格）按坐标的欧氏距离；否则按 ``dxs`` 均匀步长。
    返回与 ``cons_shape``（不含变量轴的 ``(nk+2L, nj+2L, ni+2L)``）同形的数组。
    """
    shape = tuple(cons_shape)
    # coords 可能是含鬼层的全场（Block.coords），也可能是内区（独立入口）。
    # 按形状判断：全场就切内区，否则 _wall_distance_along_j 的线段长度会多算
    # 2L 层、与 inner_shape 对不上（BL 那边同一处理，见 ZeroEquationBL._wall_lines）。
    if coords is not None:
        coords = _inner_coords(coords, grid, shape)
    walls = [f for f in (faces or ()) if f.kind == WALL]
    if not walls:
        # 没有壁面：dw 取一个很大的有限值，源项里的 1/dw 项自然趋于 0，不留 inf
        return jnp.full(shape, 1e30, dtype=jnp.float64)

    axes = {f.axis for f in walls}
    if len(axes) > 1:
        raise ValueError(f"wall faces on more than one direction {sorted(axes)}; "
                         f"wall_distance needs one normal direction per block")
    axis = axes.pop()

    inner_shape = (grid.nk, grid.nj, grid.ni)
    if axis == 1 and not strict:
        # 结构化逐列：沿 j（数组轴 1）累加线段长度（前提：网格线垂直于壁面）
        inner = _wall_distance_along_j(inner_shape, walls, dxs, coords)
    else:
        # 非 j 法向，或 strict=True：真正的欧氏最短距离，壁面点分批
        inner = _wall_distance_search(inner_shape, walls, axis, dxs, coords, batch=batch)

    # 铺回全场：内区用算出来的值，鬼层按面填。
    full = jnp.zeros(shape, dtype=inner.dtype)
    full = full.at[LAP:LAP + grid.nk, LAP:LAP + grid.nj, LAP:LAP + grid.ni].set(inner)
    return _fill_distance_ghosts(full, faces, grid, walls)


def _inner_coords(coords, grid, full_shape):
    """把坐标场规整成**内区**形状 ``(nk, nj, ni)``。

    ``multiblock`` 装配时把坐标补成和状态一样的 ``(nk+2L, nj+2L, ni+2L)`` 传进来
    （``Block.coords``），而 ``eddy_viscosity`` 那条独立入口给的是内区。两种都接受：
    形状等于全场就切内区，否则原样返回。
    """
    x = jnp.asarray(coords["Axx"])
    if tuple(jnp.shape(x)) != tuple(full_shape):
        return coords
    inner = grid.inner()[1:]
    return {key: jnp.asarray(coords[key])[inner] for key in ("Axx", "Ayy", "Azz")}


def _fill_distance_ghosts(full, faces, grid, walls):
    """给壁面距离场的鬼层填值。

    - **壁面侧**：填 0（壁面上 dw 本来就是 0，鬼层延续这个值；SA 的源项里 1/dw²
      在壁面层由内区那一层主导，鬼层的 0 不会单独制造 inf——因为边界带用单侧公式，
      不读鬼层）；
    - **周期面**：按对侧环绕（与状态鬼层同一口径）；
    - **其余面**：复制最近内点。
    """
    from .boundary import PERIODIC

    wall_sides = {f.side for f in walls}
    arr_axis_of = {0: 2, 1: 1, 2: 0}
    covered = {f.side for f in (faces or ())}
    # faces 只描述实际存在的面（单壁面算例里另一侧可能不在 faces 里），
    # 没描述的那几侧鬼层也要填，否则留在 0 会让 SA 的 1/dw² 发散。
    for axis, name in ((0, "i"), (1, "j"), (2, "k")):
        for sign in "-+":
            side = f"{name}{sign}"
            if side in covered:
                continue
            arr_axis = arr_axis_of[axis]
            n = grid.n_inner[arr_axis]
            moved = jnp.moveaxis(full, arr_axis, -1)
            if sign == "-":
                moved = moved.at[..., :LAP].set(moved[..., LAP:LAP + 1])
            else:
                moved = moved.at[..., LAP + n:].set(moved[..., LAP + n - 1:LAP + n])
            full = jnp.moveaxis(moved, -1, arr_axis)
    for face in (faces or ()):
        arr_axis = arr_axis_of[face.axis]
        n = grid.n_inner[arr_axis]
        moved = jnp.moveaxis(full, arr_axis, -1)
        if face.side in wall_sides:
            # 壁面侧鬼层填 0
            if face.side[-1] == "-":
                moved = moved.at[..., :LAP].set(0.0)
            else:
                moved = moved.at[..., LAP + n:].set(0.0)
        elif face.kind == PERIODIC:
            # 周期面：低侧鬼层取高侧内点，反之亦然
            low = moved[..., LAP + n - LAP:LAP + n]
            high = moved[..., LAP:LAP + LAP]
            moved = moved.at[..., :LAP].set(low)
            moved = moved.at[..., LAP + n:].set(high)
        elif face.side[-1] == "-":
            moved = moved.at[..., :LAP].set(moved[..., LAP:LAP + 1])
        else:
            moved = moved.at[..., LAP + n:].set(moved[..., LAP + n - 1:LAP + n])
        full = jnp.moveaxis(moved, -1, arr_axis)
    return full


def _wall_distance_along_j(inner_shape, walls, dxs, coords):
    """壁面法向沿 j：每条壁面沿 j 累加线段长度，多壁面取最小。"""
    nk, nj, ni = inner_shape
    if coords is not None:
        x = jnp.asarray(coords["Axx"]); y = jnp.asarray(coords["Ayy"]); z = jnp.asarray(coords["Azz"])
        seg = jnp.sqrt((x[:, 1:, :] - x[:, :-1, :]) ** 2
                       + (y[:, 1:, :] - y[:, :-1, :]) ** 2
                       + (z[:, 1:, :] - z[:, :-1, :]) ** 2)
        zero = jnp.zeros((nk, 1, ni), dtype=seg.dtype)
    else:
        h = float(dxs[1])
        seg = jnp.full((nk, nj - 1, ni), h, dtype=jnp.float64)
        zero = jnp.zeros((nk, 1, ni), dtype=jnp.float64)

    out = None
    for face in walls:
        if face.side[-1] == "-":
            # 低侧壁面：从 j=0 起算，往外累加
            cum = jnp.concatenate([zero, jnp.cumsum(seg, axis=1)], axis=1)
        else:
            # 高侧壁面：从 j=nj-1 起算，往回累加
            cum = jnp.concatenate([zero, jnp.cumsum(seg[:, ::-1, :], axis=1)], axis=1)
            cum = jnp.flip(cum, axis=1)
        out = cum if out is None else jnp.minimum(out, cum)
    return out


def _wall_distance_search(inner_shape, walls, axis, dxs, coords, batch=4096):
    """壁面法向不是 j（或 ``strict=True``）：到最近壁面点的欧氏距离，壁面点分批。

    显存控制：壁面点按 ``batch`` 个一批，每批算 ``batch x n_vol`` 的距离平方取最小值，
    再和已累积的最小值合并。峰值显存是 ``batch x n_vol`` 而不是 ``n_wall x n_vol``
    。

    分批用 Python 循环——壁面点数是网格规模量级，循环次数 = ``n_wall/batch``，
    JIT 追踪时展开成静态序列，不需要动态控制流。
    """
    nk, nj, ni = inner_shape
    if coords is None:
        # 均匀步长：数组轴序是 (k, j, i)，坐标按广播构造成 (nk, nj, ni)
        xs = jnp.arange(ni, dtype=jnp.float64) * float(dxs[0])
        ys = jnp.arange(nj, dtype=jnp.float64) * float(dxs[1])
        zs = jnp.arange(nk, dtype=jnp.float64) * float(dxs[2])
        X = jnp.broadcast_to(xs.reshape(1, 1, ni), (nk, nj, ni))
        Y = jnp.broadcast_to(ys.reshape(1, nj, 1), (nk, nj, ni))
        Z = jnp.broadcast_to(zs.reshape(nk, 1, 1), (nk, nj, ni))
    else:
        X = jnp.asarray(coords["Axx"]); Y = jnp.asarray(coords["Ayy"])
        Z = jnp.asarray(coords["Azz"])

    # 收集所有壁面点（每侧取法向最外层那一层）
    arr_axis_of = {0: 2, 1: 1, 2: 0}          # 计算方向 -> 数组轴
    pts = []
    for face in walls:
        arr_axis = arr_axis_of[face.axis]
        n_axis = inner_shape[arr_axis]
        idx = 0 if face.side[-1] == "-" else n_axis - 1
        sl = [slice(None)] * 3
        sl[arr_axis] = idx
        xw = X[tuple(sl)].reshape(-1)
        yw = Y[tuple(sl)].reshape(-1)
        zw = Z[tuple(sl)].reshape(-1)
        pts.append(jnp.stack([xw, yw, zw], axis=-1))
    wall_pts = jnp.concatenate(pts, axis=0)          # (n_wall, 3)

    # 内点坐标摊平，便于和壁面点做外积
    flat_x = X.reshape(-1)
    flat_y = Y.reshape(-1)
    flat_z = Z.reshape(-1)

    out = jnp.full((flat_x.shape[0],), jnp.inf, dtype=jnp.float64)
    n_wall = int(wall_pts.shape[0])
    for start in range(0, n_wall, batch):
        chunk = wall_pts[start:start + batch]        # (m, 3)
        d2 = ((flat_x[None, :] - chunk[:, 0:1]) ** 2
              + (flat_y[None, :] - chunk[:, 1:2]) ** 2
              + (flat_z[None, :] - chunk[:, 2:3]) ** 2)
        out = jnp.minimum(out, jnp.min(d2, axis=0))
    return jnp.sqrt(out).reshape(inner_shape)


# ========================= SA（Spalart–Allmaras） =====================
#
# 参考：Blazek 书 p240-243 + NASA TMR 的标准 SA 模型。
#
#: SA 模型常数。
SA_SIGMA = 2.0 / 3.0
SA_CV1 = 7.1
SA_CV2 = 5.0
SA_CB1 = 0.1355
SA_CB2 = 0.622
SA_K = 0.41
SA_CW2 = 0.3
SA_CW3 = 2.0
SA_CT3 = 1.2        # NASA TMR 用 1.2（另有 1.3 的变体）
SA_CT4 = 0.5
#: ``Cw1 = Cb1/k² + (1+Cb2)/σ``
SA_CW1 = SA_CB1 / (SA_K * SA_K) + (1.0 + SA_CB2) / SA_SIGMA


def sa_mu_t(rho, nu_tilde, mu):
    """SA 的涡黏 ``mu_t = fv1 * rho * ν̃``。

    ``X = rho*ν̃/mu``，``fv1 = X³/(X³+Cv1³)``。``X`` 很大时 ``fv1 -> 1``（充分湍流），
    很小时 ``fv1 -> 0``（近壁，保证 ``mu_t`` 自然趋于 0）。
    """
    safe_mu = jnp.maximum(mu, 1e-300)
    X = jnp.maximum(rho * nu_tilde, 0.0) / safe_mu
    X3 = X ** 3
    fv1 = X3 / (X3 + SA_CV1 ** 3)
    return fv1 * rho * nu_tilde


def sa_source(nu_tilde, dw, mu, rho, S):
    """SA 源项 ``Q_SA``。

    nu_tilde: ν̃ 场；dw: 壁面距离场（:func:`wall_distance`）；
    mu: 分子黏性；rho: 密度；S: 涡量模 ``sqrt((wy-vz)²+(uz-wx)²+(vx-uy)²)``。

    **量纲**：``mu`` 是 ``1/Re`` 量纲（``amu_C0 = (1+110.4/Ref_T)/Re``），
    ``ν̃`` 与 ``mu`` 同一量纲，所以 ``X = rho*ν̃/mu``、``S1``、``r``、``Q_SA`` 都直接用
    无量纲量计算，不带额外的 ``Re`` 因子。
    """
    safe_nu, safe_dw, fv2, ft2, S1, fw = _sa_terms(nu_tilde, dw, mu, rho, S)

    Q3 = SA_CB1 * ((1.0 - ft2) * fv2 + ft2) / (SA_K * SA_K) - SA_CW1 * fw
    # Q_SA：Cb1*(1-ft2)*S1*ν̃ + Q3*(ν̃/dw)²
    q_sa = SA_CB1 * (1.0 - ft2) * S1 * safe_nu + Q3 * (safe_nu / safe_dw) ** 2
    # 壁面上 ν̃ = 0，方程在这一层没有意义：dw → 0 时 (ν̃/dw)² 是 0/0，数值上会炸到
    # 1e50 量级。壁面层的源项置 0——ν̃ 在壁面本来就被边界
    # 条件钉成 0，源项不起作用。这一层是 grid 的内区第一层（wall_distance 给出 dw=0）。
    return jnp.where(dw > 0.0, q_sa, 0.0)


def _sa_terms(nu_tilde, dw, mu, rho, S):
    """SA 源项 / 点隐式共用的中间量。

    返回 ``(safe_nu, safe_dw, fv2, ft2, S1, fw)``。抽出来是为了让
    :func:`sa_implicit_factor` 用的 ``fw`` 与 :func:`sa_source` 里的**同一个**
    （不重复算一遍公式、也不会有两份不一致的拷贝）。
    """
    safe_mu = jnp.maximum(mu, 1e-300)
    safe_dw = jnp.maximum(dw, 1e-30)
    safe_nu = jnp.maximum(nu_tilde, 0.0)

    X = safe_nu * rho / safe_mu
    X3 = X ** 3
    fv1 = X3 / (X3 + SA_CV1 ** 3)
    fv2 = 1.0 - X / (1.0 + X * fv1)
    ft2 = SA_CT3 * jnp.exp(-SA_CT4 * X * X)

    # S1：max(S + fv2*ν̃/(k*dw)², 0)
    S1 = jnp.maximum(S + fv2 * safe_nu / (SA_K * safe_dw) ** 2, 0.0)
    # r：min(ν̃/(S1*k²*dw²), 10)
    r = jnp.minimum(safe_nu / (jnp.maximum(S1, 1e-30) * SA_K * SA_K * safe_dw * safe_dw),
                    10.0)
    g = r + SA_CW2 * (r ** 6 - r)
    fw = g * ((1.0 + SA_CW3 ** 6) / (g ** 6 + SA_CW3 ** 6)) ** (1.0 / 6.0)
    return safe_nu, safe_dw, fv2, ft2, S1, fw


def sa_implicit_factor(nu_tilde, dw, mu, rho, S, dt):
    """SA 破坏项点隐式的分母 ``1 + 2*dt*Cw1*fw*nu/dw^2``。

    破坏项 ``-Cw1*fw*(nu/dw)^2`` 对 ``nu`` 的导数是 ``-2*Cw1*fw*nu/dw^2``
    （Newton 线性化的斜率）。点隐式把**整条右端项**除以这个因子：
    这样 ``P == D`` 的平衡态仍然是 ``du == 0``（只缩破坏项会在平衡态留
    O(dt) 残差，实测约 1e-08）。
    """
    safe_nu, safe_dw, _fv2, _ft2, _S1, fw = _sa_terms(nu_tilde, dw, mu, rho, S)
    c_dest = SA_CW1 * fw / (safe_dw * safe_dw)
    return 1.0 + 2.0 * dt * c_dest * safe_nu


def sa_face_flux(q, rho, mu, vel, normal, dxs, axis, sigma=SA_SIGMA, area=None):
    """SA 的 ``ρν̃`` 方程沿 ``axis`` 的**面通量**（标准 SA 守恒形式）。

    方程（NASA TMR / Spalart–Allmaras 1992，守恒型）::

        ∂(ρν̃)/∂t + ∇·(ρν̃ u) = (1/σ)∇·[(μ + ρν̃)∇ν̃]
                                + (Cb2/σ)·ρ·|∇ν̃|²
                                + ρ·(生成 − 破坏)

    本函数只给前两项的通量部分::

        F = ρν̃·u_n  −  (1/σ)(μ + ρν̃)·(∂ν̃/∂n)

    第三项 ``(Cb2/σ)·ρ·|∇ν̃|²`` 不含散度结构，在 :func:`sa_rhs` 里当源项加，
    原因见那里的说明。

    q: ``ρν̃`` 场（含鬼胞，**守恒量**，不是原始变量 ν̃）；
    rho: 密度；mu: 分子黏性（动力黏性，与 ``ρν̃`` 同量纲）；
    vel: ``(u, v, w)`` 三元组（含鬼胞）；
    normal: ``(s1, s2, s3)`` 该面的**单位**法向；
    dxs: 三个方向的步长；axis: 计算方向 0/1/2；
    area: 可选面面积（标量）；曲线网格由调用方按 ``|A|`` 传，直角网格不传。

    返回沿 ``axis`` 的面数组，该轴长度 ``n-1``（``n`` 是输入的该轴全长）；第 ``i`` 个元素
    是节点 ``i`` 与 ``i+1`` 之间的面，与 ``schemes.py`` 的面约定一致。其余轴长度不变。

    **为什么扩散系数是 ``μ + ρν̃`` 而不是 ``ν + ν̃``**：存的是 ``ρν̃``，方程整体带密度
    权重，扩散系数必须与 ``ρν̃`` 同量纲（动力黏性）。用运动黏性口径会让扩散项差一个
    ``ρ``，在可压缩算例（平板 ``Ma=2.25`` 跨边界层密度变 47%）上是 O(1) 的错误。

    **扩散项的写法**：这里按标准 SA 形式实现，不采用
    ``(1+Cb2)/σ·∇·(φ∇ν̃) − Cb2/σ·φ∇²ν̃``（``φ = ν + ν̃``）；两者展开后相差
    ``(Cb2/σ)∇ν·∇ν̃``（``ν`` 为常数时恒等，解析核对 maxrel 8.7e-10）。
    """
    s1, s2, s3 = normal
    ax = 2 - axis                      # 计算方向 -> 数组轴（(i,j,k) -> (2,1,0)）

    def moved(g):
        """把该计算方向挪到末轴，便于用 ``[..., :-1]`` 取面左右节点。"""
        return jnp.moveaxis(g, ax, -1)

    q_m = moved(q)
    rho_m = moved(rho)
    mu_m = moved(mu)
    vn = moved(vel[0]) * s1 + moved(vel[1]) * s2 + moved(vel[2]) * s3

    # 面 j 的左右节点是 j-1 与 j
    q_l, q_r = q_m[..., :-1], q_m[..., 1:]
    rho_l, rho_r = rho_m[..., :-1], rho_m[..., 1:]
    mu_l, mu_r = mu_m[..., :-1], mu_m[..., 1:]
    vn_l, vn_r = vn[..., :-1], vn[..., 1:]

    # 1. 对流：一阶迎风
    conv = 0.5 * ((vn_l + jnp.abs(vn_l)) * q_l + (vn_r - jnp.abs(vn_r)) * q_r)

    # 2. 扩散：面平均扩散系数 × ν̃ 的法向梯度
    #    ν̃ = q/ρ；密度用保护分母，鬼胞未填时 q=0 给出 ν̃=0，不会产生 NaN
    nu_l = q_l / jnp.where(rho_l > 0.0, rho_l, 1.0)
    nu_r = q_r / jnp.where(rho_r > 0.0, rho_r, 1.0)
    dnu_dn = (nu_r - nu_l) / float(dxs[axis])
    coef = 0.5 * ((mu_l + q_l) + (mu_r + q_r))
    diff = -(1.0 / sigma) * coef * dnu_dn

    flux = conv + diff
    if area is not None:
        flux = flux * area
    # 还原成输入轴序：求解轴长度减 1，位置仍在 ax 上
    return jnp.moveaxis(flux, -1, ax)


def _grad_sq(nu, dxs, axes, order, dif_bound, dif_axis_map, metrics=None):
    """``|∇ν̃|²``（格心/节点值）。不求解的方向不参与（``dxs[axis] <= 0`` 跳过）。

    ``metrics`` 给出时按协变合成（曲线网格），否则按直角逐方向平方和——后者
    是原来的式子，一个字符没动，逐位不变。
    """
    from .viscous import cd_along_axis, dif_bound_for_axis

    if metrics is not None:
        gx, gy, gz = _physical_gradient(nu, dxs, axes, order, dif_bound,
                                        dif_axis_map, metrics)
        return gx * gx + gy * gy + gz * gz

    total = jnp.zeros_like(nu)
    for axis in axes:
        if dxs[axis] <= 0.0:
            continue
        d = cd_along_axis(nu, 2 - axis, dxs[axis], order,
                          bound=dif_bound_for_axis(dif_bound, axis, dif_axis_map))
        total = total + d * d
    return total

# ============ 曲线网格：输运方程的面积矢量口径 ============
#
# 无粘和粘性两段早就支持曲线网格（viscous.py 的 evv()：Ev = Ajac*(A_k·S)）。
# 三个输运方程（sa/sst/qkm）原来只按单位法向 + 直角步长写，传 metrics 直接报
# NotImplementedError。下面是它们的曲线口径，与 viscous.py 同一套约定：
#
#     flux_axis = A_k · F_vec                 A_k = (Akx,Aky,Akz) 等余子式
#     div       = Ajac * (flux[i] - flux[i-1]) / dxs[axis]
#
# A_k 是**余子式**（= J·dxi_k/dx_l），不是单位法向：A_k·F 已经是面积加权通量，
# 1/J 的散度因子统一在差商求完之后乘一次 Ajac（与 viscous_divergence:405-407 同口径）。
#
# 直角网格（metrics is None）**不走这里**：那条路一个字符都没动，数值逐位不变
# 。两条路的差别只在法向导数的取法：直角用面差
# (f_r - f_l)/h，曲线用节点协变梯度平均到面——后者是曲线网格的标准做法。


def _physical_gradient(f, dxs, axes, order, dif_bound, dif_axis_map, metrics):
    """标量场的物理梯度 ``(df/dx, df/dy, df/dz)``，曲线网格走协变合成。

    ``df/dx_l = Ajac * (f_xi*Ak_l + f_eta*Ai_l + f_zeta*As_l)``，与
    :func:`vorticity_magnitude` 的曲线分支同一口径。注意 ``Ajac*Ak_l = dxi_k/dx_l``
    （``Ajac = 1/J``、``A_k`` 是余子式），所以这里返回的是**真实物理梯度**，
    调用方不要再乘 Ajac。
    不求解的方向（``dxs[axis] <= 0``）该参考导数置 0，不参与合成。
    """
    from .viscous import cd_along_axis, dif_bound_for_axis

    d = []
    for axis in (0, 1, 2):
        if dxs[axis] <= 0.0:
            d.append(jnp.zeros_like(f))
        else:
            d.append(cd_along_axis(
                f, 2 - axis, dxs[axis], order,
                bound=dif_bound_for_axis(dif_bound, axis, dif_axis_map)))
    # **必须乘 Ajac**：
    # 余子式口径下 df/dx_l = Ajac * (f_xi*Ak_l + f_eta*Ai_l + f_zeta*As_l)。
    # 漏掉它时物理梯度被少算 ~1e7 倍：扩散项几乎不起作用、交叉输运项 CD_kw
    # 被少算同样倍数，f1 的混合判据随之失真。
    dxi, deta, dzeta = d
    aj = metrics["Ajac"]
    return (aj * (dxi * metrics["Akx"] + deta * metrics["Aix"] + dzeta * metrics["Asx"]),
            aj * (dxi * metrics["Aky"] + deta * metrics["Aiy"] + dzeta * metrics["Asy"]),
            aj * (dxi * metrics["Akz"] + deta * metrics["Aiz"] + dzeta * metrics["Asz"]))


def _area_vector(axis, metrics):
    """该计算方向的面积矢量 ``A_k``（余子式）。直角网格是单位向量。"""
    names = {0: ("Akx", "Aky", "Akz"),
             1: ("Aix", "Aiy", "Aiz"),
             2: ("Asx", "Asy", "Asz")}[axis]
    return metrics[names[0]], metrics[names[1]], metrics[names[2]]


def _covariant_face_flux(phi, coef, grad_phi, vel, axis, dxs, metrics):
    """沿 ``axis`` 的面积加权面通量 ``A_k·F``，用于输运方程的对流 + 扩散。

    ``F_vec = phi_upwind * u - coef * grad(phi)``，其中 ``phi`` 是守恒量
    （``ρν̃`` / ``ρk`` / ``ρω``），``coef`` 是该方程的扩散系数，``grad_phi`` 是
    **原始变量**的物理梯度（:func:`_physical_gradient` 的结果）。

    面取左右节点的平均：``A_k``、``coef``、``grad`` 都在节点上，
    面值取算术平均；对流量按法向速度符号取上游（与直角路径的一阶迎风一致）。
    返回沿 ``axis`` 长度 ``n-1`` 的面数组。
    """
    ax_c, ay_c, az_c = _area_vector(axis, metrics)
    ax = 2 - axis

    def to_face(g):
        """挪到末轴并取面左右节点。"""
        m = jnp.moveaxis(g, ax, -1)
        return m[..., :-1], m[..., 1:]

    # A_k · u（对流的法向速度）与 A_k · grad(phi)（扩散的法向导数）
    vn = vel[0] * ax_c + vel[1] * ay_c + vel[2] * az_c
    gn = (grad_phi[0] * ax_c + grad_phi[1] * ay_c
          + grad_phi[2] * az_c)

    phi_l, phi_r = to_face(phi)
    vn_l, vn_r = to_face(vn)
    gn_l, gn_r = to_face(gn)
    c_l, c_r = to_face(coef)

    # 面通量就是 A_k·F，**这里不乘 Ajac**。
    #
    # 推导：曲线坐标下 div(F) = (1/J) * d(A_k·F)/dxi_k，A_k 是余子式、J = 1/Ajac。
    # 所以离散是「面通量 = A_k·F，差商求完再乘一次 Ajac」。那一次 1/J 由调用方
    # （sa_rhs / sst_rhs 末尾的 du = du * metrics[Ajac]，同
    # viscous_divergence:405-407）统一乘；这里再乘就是 Ajac 的平方，对流和扩散
    # 会一起被放大 1e5..1e7 倍。
    #
    # 扩散项原来还要单独乘一次 Ajac，那是补偿 `_physical_gradient` 当时返回的
    # J 缩放梯度（g = J*grad(phi)，A_k·grad = (A_k·g)*Ajac）。现在
    # `_physical_gradient` 自带 Ajac、返回真实物理梯度，这层补偿必须去掉，
    # 否则扩散项被多乘一次 Ajac（判据：解析 phi = 0.5x^2 时面通量
    # got/want = 1.000e+03，正好等于 Ajac = 1/h^3）。
    #
    # 判据（均匀流 + 均匀 phi，对流散度必须为 0）：
    #   对流乘 Ajac   -> max|div| = 1.66e+08
    #   对流不乘 Ajac -> max|div| = 2.37e-13（机器零）
    conv = 0.5 * ((vn_l + jnp.abs(vn_l)) * phi_l
                  + (vn_r - jnp.abs(vn_r)) * phi_r)
    diff = -0.5 * (c_l + c_r) * 0.5 * (gn_l + gn_r)
    flux = conv + diff
    return jnp.moveaxis(flux, -1, ax)




def _wall_ghost_mask(grid, faces):
    """壁面鬼层的布尔掩码（全场形状，``True`` 处是壁面外侧的鬼胞）。

    SST 的壁面 ``omega`` 只写在鬼层上：内点层照常由方程推进，壁面条件通过
    「鬼层与内点插值 = 2*omega_wall」体现。没有壁面时返回全 ``False``，
    后续的 ``jnp.where`` 就等于恒等，不额外花代价。

    目前只支持法向沿 j 的壁面（``boundary`` 对通用 WALL 也有同样的限制，
    见 ``boundary.build_block_execution`` 的检查）。
    """
    shape = tuple(grid.shape[1:])
    mask = jnp.zeros(shape, dtype=bool)
    for face in (faces or ()):
        if face.kind != WALL or face.axis != 1:
            continue
        # 只标记**鬼层**。壁面内点层（dw = 0 的那一层）不由这里覆写：
        # sst_rhs 仍在那里推进 omega 方程，源项 -rho*beta*omega^2 会把
        # 覆写进去的 omega_wall（~1e4）推成负无穷。壁面层的处理见
        # sst_rhs 的第 4 步：整层不推进，与 sa_rhs 同一口径。
        if face.side == "j-":
            mask = mask.at[:, :LAP, :].set(True)
        elif face.side == "j+":
            mask = mask.at[:, LAP + grid.nj:, :].set(True)
    return mask




def _wall_reference_distance(dw, mask):
    """壁面参考距离 ``dw1``：每一列 ``(k, i)`` 上第一个**正的** ``dw``。

    壁面鬼层的 ``omega`` 用「第一个有效内点的壁面距离」。不能用壁面层的 0：
    `omega_w = 60*mu/(rho*beta1*dw^2)` 在 ``dw -> 0`` 时发散，代真 0 会得到
    1e59 量级，一步就把 ``mu_t`` 压成 0。

    plate / poiseuille 把壁面放在内区第一层，那一层 ``dw = 0``；往外的第一层
    （``j = LAP + 1``）才是 ``dw = dy``。所以这里取**第一个 ``dw > 0``** 的值。

    没有壁面（``mask`` 全 False）时原样返回，后续 ``where`` 是恒等。
    退化情形（整列都是 0）用一个格距量级的兜底，保证结果有限。
    """
    # 注意：这里**不能**写 `if not bool(jnp.any(mask))`。mask 由 geometry 在
    # trace 时构造，但 wall_mask 若是从状态/网格推出的 tracer，bool() 会在
    # jit 追踪时抛 TracerBoolConversionError。没有壁面时下面的 where 本来就是恒等，不需要分支。
    # 沿 j（轴 1）找第一个正值：把非正值换成一个极大值，取逐列最小即为首个正值。
    positive = jnp.where(dw > 0.0, dw, jnp.inf)
    first = jnp.min(positive, axis=1, keepdims=True)
    # 整列都非正（纯退化场）：用全场的正 dw 均值兜底，没有就 1.0
    fallback = jnp.where(jnp.isfinite(first), first,
                         jnp.maximum(jnp.max(dw), 1.0))
    # 掩码内换成这个参考值，掩码外保持原样
    return jnp.where(mask, jnp.broadcast_to(fallback, dw.shape), dw)


def sst_wall_omega(rho_w, mu_w, dw_w, beta=None):
    """SST 的壁面比耗散率 ``omega_w = 60*mu/(rho*beta1*dw^2)``。

    这是 Menter SST 的标准壁面条件：``dw -> 0`` 时 ``omega_w -> inf``，把壁面
    附近的 ``mu_t = rho*k/omega`` 压到 0，正是无滑移壁需要的。公式用无量纲黏性，
    不含 Re。

    除法都有保护：``dw = 0``（壁面格心正好落在壁上）时用一个极小值兜底，
    返回有限的大数而不是 inf。
    """
    # beta 在函数体里取：SST_BETA1 定义在本文件后面，不能当默认参数（会在
    # import 时求值，NameError）。
    b = SST_BETA1 if beta is None else beta
    dw_safe = jnp.maximum(dw_w, 1e-30)
    rho_safe = jnp.where(rho_w > 0.0, rho_w, 1.0)
    return 60.0 * mu_w / (rho_safe * b * dw_safe * dw_safe)


def sst_mu_t_callback(grid=None, params=None, faces=None, dxs=None, metrics=None,
                      dif_bound=None, order=6, dif_axis_map=(0, 1, 2), coords=None):
    # SST mu_t_fn callback: eddy viscosity from rows 5, 6 (rho*k, rho*omega).
    # Complete form: mu_t = a1*rho*k / max(a1*omega, f2*Omega).
    # With grid/faces/dxs the wall distance is precomputed (a constant at trace
    # time, only one extra dw field in memory) and f2 blending is applied;
    # with minimal arguments it degrades to rho*k/omega for tests.
    dw = None
    if grid is not None and faces is not None and dxs is not None:
        dw = wall_distance(grid.shape[1:], faces, grid, dxs, coords=coords)

    def mu_t_fn(rho, u, v, w, mu, derivs, state):
        dsafe = jnp.where(rho > 0.0, rho, 1.0)
        k = state[5] / dsafe
        om = jnp.maximum(state[6] / dsafe, 1e-20)
        if dw is None:
            return dsafe * k / om
        ux, uy, uz, vx, vy, vz, wx, wy, wz = derivs
        vort = jnp.sqrt((wy - vz) ** 2 + (uz - wx) ** 2 + (vx - uy) ** 2)
        dw_safe = jnp.maximum(dw, 1e-30)
        arg2 = jnp.maximum(
            2.0 * jnp.sqrt(jnp.abs(k)) / (SST_BETAS * om * dw_safe),
            500.0 * (mu / dsafe) / (om * dw_safe ** 2))
        f2 = jnp.tanh(arg2 ** 2)
        return SST_A1 * dsafe * k / jnp.maximum(SST_A1 * om, f2 * jnp.abs(vort))

    return mu_t_fn


def sst_callback(grid, params, faces=None, dxs=None, metrics=None,
                 dif_bound=None, dif_axis_map=(0, 1, 2), order=6, axes=(0, 1, 2),
                 strict=False, coords=None):
    """Wrap sst_rhs into the solve_step callback f(cons, block) -> (du_k, du_w).

    Same wiring as sa_callback. cons is (7, ...): 5 Euler rows, row 5 is rho*k,
    row 6 is rho*omega. Returns two spatial-shaped right-hand sides (no variable
    axis), ghosts zero; solve_step writes them to rows 5 and 6.
    """
    class _SST:
        def __init__(self):
            self.dxs = dxs
            self.metrics = metrics
            self.dif_bound = dif_bound
            self.dif_axis_map = dif_axis_map
            self.order = order
            self.axes = axes
            self.params = params
            self.grid = grid
            self.dw = wall_distance(grid.shape[1:], faces, grid, dxs,
                                    coords=coords, strict=strict)
            # 壁面鬼层的掩码（几何量，trace 时定死；没有壁面时全 False）
            self._wall_mask = _wall_ghost_mask(grid, faces)

        def _wall_omega(self, rho, mu):
            """壁面鬼层上的 rho*omega。

            **dw 用第一层有效内点的值，不是壁面层的 0。** 壁面 omega 的物理
            定义是 dw -> 0 的渐近（omega_w -> inf），但数值上不能真代 dw = 0：
            `sst_wall_omega` 会把 dw 抬到 1e-30，`omega_w` 变成 1e300 量级，
            一步就把 mu_t 压成 0、k 方程失去生成项。

            Menter 的原始做法是用**最近壁面节点的 y+ 和半格距**：CFL3D 取
            `omega_w = 60*mu/(rho*beta1*(dw1)^2)`，`dw1` 是第一个内点的
            壁面距离。这里 `self.dw` 在壁面内点层就是 0，所以取**掩码外第一层**
            的 dw（`j=LAP` 处约为半个格距的 2 倍，即一个格距）。
            """
            dw_ref = _wall_reference_distance(self.dw, self._wall_mask)
            # rho 与 mu 也取**参考层**的值：壁面鬼层在 write_faces 之后被清零，
            # 那里的 rho = 0，直接乘会得到 0。参考层的 rho/mu 与壁面同一量级。
            rho_ref = _wall_reference_distance(
                jnp.where(rho > 0.0, rho, jnp.inf), self._wall_mask)
            rho_ref = jnp.where(jnp.isfinite(rho_ref), rho_ref, 1.0)
            mu_ref = _wall_reference_distance(
                jnp.where(mu > 0.0, mu, jnp.inf), self._wall_mask)
            mu_ref = jnp.where(jnp.isfinite(mu_ref), mu_ref, 1e-30)
            om_w = sst_wall_omega(rho_ref, mu_ref, dw_ref)
            return rho_ref * om_w

        def __call__(self, cons, block=None, dt=None):
            d = cons[0]
            dsafe = jnp.where(d > 0.0, d, 1.0)
            u = cons[1] / dsafe
            v = cons[2] / dsafe
            w = cons[3] / dsafe
            E_int = cons[4] / dsafe - 0.5 * (u * u + v * v + w * w)
            T = jnp.where(E_int / self.params.Cv > 0.0,
                          E_int / self.params.Cv, 1.0)
            mu = self.params.amu_C0 * T ** 1.5 / (self.params.Tsb + T)
            vort = vorticity_magnitude(cons[:5], self.params, self.dxs,
                                       metrics=self.metrics,
                                       dif_bound=self.dif_bound,
                                       order=self.order,
                                       dif_axis_map=self.dif_axis_map)
            g = self.grid if block is None else block.grid
            # 壁面鬼层的 rho*omega 按 Menter 壁面条件重写。
            # boundary.fill_wall_j 只有状态、拿不到 dw 和 mu，只能给"镜像取负"；
            # 这里在 SST 自己的回调里覆写，不动 boundary.py 那份共用代码。
            #
            # 为什么在 tur_rhs 里改而不是改状态鬼层：tur_rhs 拿到的 cons 已经过边界
            # 填充，这里改的只是本次 SST 计算用的副本——只影响 omega 方程的扩散与
            # 源项读到的壁面值，不改推进状态，也不影响无粘/粘性两段。
            rho_w = self._wall_omega(d, mu)
            rho_k = cons[5]
            rho_om = jnp.where(self._wall_mask, rho_w, cons[6])
            return sst_rhs(rho_k, rho_om, d, mu, (u, v, w), self.dw, vort,
                           g, self.dxs, axes=self.axes, order=self.order,
                           metrics=self.metrics, dif_bound=self.dif_bound,
                           dif_axis_map=self.dif_axis_map, params=self.params,
                           dt=dt)

    return _SST()


def qkm_callback(grid, faces=None, dxs=None, metrics=None,
                 dif_bound=None, dif_axis_map=(0, 1, 2), order=6, axes=(0, 1, 2)):
    # Wrap qkm_rhs into the solve_step callback f(cons, block) -> du_k.
    # Same wiring as sa_callback. cons is (6, ...): 5 Euler rows plus rho*k_sgs.
    class _QKM:
        def __init__(self):
            self.dxs = dxs
            self.metrics = metrics
            self.dif_bound = dif_bound
            self.dif_axis_map = dif_axis_map
            self.order = order
            self.axes = axes
            self.grid = grid

        def __call__(self, cons, block=None, dt=None):
            d = cons[0]
            dsafe = jnp.where(d > 0.0, d, 1.0)
            u = cons[1] / dsafe
            v = cons[2] / dsafe
            w = cons[3] / dsafe
            g = self.grid if block is None else block.grid
            return qkm_rhs(cons[5], d, jnp.zeros_like(d), (u, v, w), g,
                           self.dxs, axes=self.axes, order=self.order,
                           metrics=self.metrics, dif_bound=self.dif_bound,
                           dif_axis_map=self.dif_axis_map)

    return _QKM()


def qkm_rhs(rho_k, rho, mu, vel, grid, dxs, axes=(0, 1, 2), order=6,
            metrics=None, dif_bound=None, dif_axis_map=(0, 1, 2)):
    # QKM rho*k_sgs right-hand side, a segment beside inviscid/viscous/sa_rhs.
    #
    # NOTE: the main k_sgs transport equation (convection, diffusion, main
    # dissipation) is NOT given in the paper section 4.2.1 - only the three
    # small right-hand terms (4.28-4.30). It is completed here from the
    from .viscous import cd_along_axis, dif_bound_for_axis

    if metrics is not None:
        # QKM 已冻结：物理口径（纯剪切下 C_sm=0）本身未决，
        # 曲线网格支持等它解冻时一起做，这里保持报错，不静默算错。
        # SA/SST 的曲线口径见 _covariant_face_flux，解冻时照抄即可。
        raise NotImplementedError(
            "qkm_rhs currently supports orthogonal metrics only (metrics=None); "
            "the QKM physics is frozen ")

    axes = tuple(axes)
    spatial = grid.shape[1:]
    sl = grid.inner()[1:]
    dsafe = jnp.where(rho > 0.0, rho, 1.0)
    k_sgs = rho_k / dsafe
    delta = qkm_filter_width(dxs)

    def cd(f, axis):
        if dxs[axis] <= 0.0:
            return jnp.zeros_like(f)
        return cd_along_axis(f, 2 - axis, dxs[axis], order,
                             bound=dif_bound_for_axis(dif_bound, axis, dif_axis_map))

    u, v, w = vel
    du = (cd(u, 0), cd(u, 1), cd(u, 2),
          cd(v, 0), cd(v, 1), cd(v, 2),
          cd(w, 0), cd(w, 1), cd(w, 2))
    ux, uy, uz, vx, vy, vz, wx, wy, wz = du
    S11, S22, S33 = ux, vy, wz
    S12, S13, S23 = 0.5 * (uy + vx), 0.5 * (uz + wx), 0.5 * (vz + wy)
    SijSij = (S11 ** 2 + S22 ** 2 + S33 ** 2
              + 2.0 * (S12 ** 2 + S13 ** 2 + S23 ** 2))
    Smag = jnp.sqrt(jnp.maximum(2.0 * SijSij, 0.0))
    S = (S11, S22, S33, S12, S13, S23)

    mu_sgs = qkm_mu_t(du, S, Smag, dsafe, k_sgs, delta)
    src = qkm_source(k_sgs, du, S, Smag, dsafe, delta)

    normals = {0: (1.0, 0.0, 0.0), 1: (0.0, 1.0, 0.0), 2: (0.0, 0.0, 1.0)}
    out = jnp.zeros(spatial, dtype=rho_k.dtype)
    for axis in axes:
        if dxs[axis] <= 0.0:
            continue
        s1, s2, s3 = normals[axis]
        ax = 2 - axis
        vn = u * s1 + v * s2 + w * s3
        f_m = jnp.moveaxis(rho_k, ax, -1)
        v_m = jnp.moveaxis(vn, ax, -1)
        c_m = jnp.moveaxis(mu + mu_sgs / QKM_SIGMA_K, ax, -1)
        f_l, f_r = f_m[..., :-1], f_m[..., 1:]
        v_l, v_r = v_m[..., :-1], v_m[..., 1:]
        c_l, c_r = c_m[..., :-1], c_m[..., 1:]
        conv = 0.5 * ((v_l + jnp.abs(v_l)) * f_l + (v_r - jnp.abs(v_r)) * f_r)
        diff = -0.5 * (c_l + c_r) * ((f_r - f_l) / float(dxs[axis]))
        flux = jnp.moveaxis(conv + diff, -1, ax)
        zero = jnp.take(flux, jnp.array([0]), axis=ax) * 0.0
        dflux = (jnp.concatenate([flux, zero], axis=ax)
                 - jnp.concatenate([zero, flux], axis=ax)) / float(dxs[axis])
        out = out.at[sl].add(-dflux[sl])

    out = out.at[sl].add(src[sl])
    return out

def qkm_mu_t_callback(dxs, prt=None):
    """QKM mu_t_fn callback: eddy viscosity from component 6 (rho*k_sgs).

    QKM mu_sgs depends only on the strain rate, the filter width and k_sgs,
    so no wall distance is needed.
    """
    delta = qkm_filter_width(dxs)

    def mu_t_fn(rho, u, v, w, mu, derivs, state):
        dsafe = jnp.where(rho > 0.0, rho, 1.0)
        k_sgs = state[5] / dsafe
        ux, uy, uz, vx, vy, vz, wx, wy, wz = derivs
        S11, S22, S33 = ux, vy, wz
        S12, S13, S23 = 0.5 * (uy + vx), 0.5 * (uz + wx), 0.5 * (vz + wy)
        SijSij = (S11 ** 2 + S22 ** 2 + S33 ** 2
                  + 2.0 * (S12 ** 2 + S13 ** 2 + S23 ** 2))
        Smag = jnp.sqrt(jnp.maximum(2.0 * SijSij, 0.0))
        return qkm_mu_t(derivs, (S11, S22, S33, S12, S13, S23), Smag,
                        dsafe, k_sgs, delta)

    return mu_t_fn


# ===================== QKM: quasi-dynamic SGS kinetic energy =====================
#
# Qi Han (2023) chapter 4.2.
#
# Difference from static Smagorinsky: no empirical constant. The Smagorinsky
# coefficient C_sm comes from the SGS kinetic energy k_sgs (4.17 -> 4.23), and
# k_sgs itself obeys a transport equation. Component 6 is rho*k_sgs.

#: C_I of formula (4.20), the isotropic part. The paper gives no explicit value;
#: 2/3 is the isotropic tensor coefficient.
QKM_CI = 2.0 / 3.0

#: Dissipation constant of the k_sgs transport equation (one-equation SGS: 1.05).
QKM_CEPS = 1.05

#: Diffusion constant (Prandtl number sigma_k = 1.0).
QKM_SIGMA_K = 1.0


def qkm_filter_width(dxs):
    """QKM 的滤波宽度 ``Delta = (hx*hy*hz)^(1/3)``（标量）。

    ``dxs[axis] <= 0``（该方向不求解，如 2D 算例的 z）时按 1 处理——和
    :func:`filter_width` 同一口径。**不能直接连乘**：2D 算例的 ``dxs[2]`` 是 0，
    连乘得 0，``delta`` 进了分母就是 inf/NaN。
    """
    h = [float(dx) if dx > 0.0 else 1.0 for dx in dxs]
    return (h[0] * h[1] * h[2]) ** (1.0 / 3.0)


def qkm_alpha_denom(dudx, delta):
    # Denominator of (4.17): delta^2 * (du_k/dx_l)(du_k/dx_l).
    # Returned separately so C_alpha = 2*k_sgs / denom avoids 0/0 at k_sgs=0.
    ux, uy, uz, vx, vy, vz, wx, wy, wz = dudx
    grad_sq = (ux * ux + uy * uy + uz * uz
               + vx * vx + vy * vy + vz * vz
               + wx * wx + wy * wy + wz * wz)
    return jnp.maximum(delta * delta * grad_sq, 1e-300)


def qkm_csm(dudx, S, Smag, rho, k_sgs, delta, alpha_denom):
    # Dynamic Smagorinsky coefficient (4.23).
    ux, uy, uz, vx, vy, vz, wx, wy, wz = dudx
    S11, S22, S33, S12, S13, S23 = S
    C_alpha = 2.0 * k_sgs / alpha_denom            # (4.17)
    d2 = delta * delta
    G11 = ux * ux + uy * uy + uz * uz
    G22 = vx * vx + vy * vy + vz * vz
    G33 = wx * wx + wy * wy + wz * wz
    G12 = ux * vx + uy * vy + uz * vz
    G13 = ux * wx + uy * wy + uz * wz
    G23 = vx * wx + vy * wy + vz * wz
    third = (2.0 / 3.0) * rho * k_sgs
    A11 = C_alpha * d2 * G11 - third
    A22 = C_alpha * d2 * G22 - third
    A33 = C_alpha * d2 * G33 - third
    A12 = C_alpha * d2 * G12
    A13 = C_alpha * d2 * G13
    A23 = C_alpha * d2 * G23
    numer = (A11 * S11 + A22 * S22 + A33 * S33
             + 2.0 * (A12 * S12 + A13 * S13 + A23 * S23))
    SijSij = (S11 * S11 + S22 * S22 + S33 * S33
              + 2.0 * (S12 * S12 + S13 * S13 + S23 * S23))
    denom = jnp.maximum(2.0 * rho * d2 * Smag * SijSij, 1e-300)
    return -numer / denom                         # leading minus in (4.23)


def qkm_mu_t(dudx, S, Smag, rho, k_sgs, delta):
    # tau_ij = -2 C_sm rho delta^2 |S| S_ij + (2/3) delta_ij rho k_sgs
    # gives mu_sgs = C_sm rho delta^2 |S|. Negative C_sm (backscatter) is
    # clipped to 0 so mu_sgs stays non-negative (see QKM公式摘录.md point 4).
    alpha_denom = qkm_alpha_denom(dudx, delta)
    csm = qkm_csm(dudx, S, Smag, rho, k_sgs, delta, alpha_denom)
    # C_sm 的符号**保留**：负值是能量反传（backscatter），是 QKM 的物理内容，
    # 不是数值错误。截断到 0 会让 mu_sgs 恒为 0。非负性由调用方在 mu_eff
    # 层面保证（viscous_fluxes 用 mu + mu_t，mu_t 为负时靠 mu 兜底）。
    return csm * rho * delta * delta * Smag


def qkm_source(k_sgs, dudx, S, Smag, rho, delta, eps_coef=QKM_CEPS):
    # Source of the k_sgs equation: SGS production minus dissipation.
    # Production = -tau_ij S_ij; the isotropic part drops out (S_kk = 0), so
    # Pi = 2 C_sm rho delta^2 |S| S_ij S_ij.
    # Dissipation uses the standard one-equation SGS form
    # eps = C_eps rho k_sgs^(3/2) / delta.
    alpha_denom = qkm_alpha_denom(dudx, delta)
    csm = qkm_csm(dudx, S, Smag, rho, k_sgs, delta, alpha_denom)
    S11, S22, S33, S12, S13, S23 = S
    SijSij = (S11 * S11 + S22 * S22 + S33 * S33
              + 2.0 * (S12 * S12 + S13 * S13 + S23 * S23))
    production = 2.0 * csm * rho * delta * delta * Smag * SijSij
    safe_k = jnp.maximum(k_sgs, 0.0)
    dissipation = eps_coef * rho * safe_k ** 1.5 / jnp.maximum(delta, 1e-30)
    return production - dissipation

# ========================= SST (k-omega) ==============================
#
# Blazek 7.2.3 / CFL3D 5.0 口径的 Menter SST 模型。两个输运量是
# 湍动能 k 和比耗散率 omega，存成守恒形式 rho*k、rho*omega（第 6、7 分量）。

SST_SIGMA_K1 = 0.85
SST_SIGMA_W1 = 0.5
SST_BETA1 = 0.075
SST_CW1 = 0.533
SST_SIGMA_K2 = 1.0
SST_SIGMA_W2 = 0.856
SST_BETA2 = 0.0828
SST_CW2 = 0.440
SST_A1 = 0.31
SST_BETAS = 0.09

#: 来流的湍流强度 Tu = u'/U_inf（无量纲小数）。湍动能由它换算：
#: k = 1.5 * Tu^2（U_inf = 1），见 :func:sst_tu_to_k。
#: 缺省取 sqrt(1e-4/1.5) = 0.00816497（Tu = 0.8165%），对应初场 k=1e-4。
SST_TU_INF = (1.0e-4 / 1.5) ** 0.5


def sst_tu_to_k(tu):
    """湍流强度 Tu = u'/U_inf 换成湍动能 k = 1.5*Tu^2*U_inf^2（U_inf=1）。"""
    return 1.5 * float(tu) ** 2

#: 远场涡黏比 ``R = (mu_t/mu)_inf``。**这才是 omega 初场的控制参数**，
#: ``omega_inf = k_inf/(nu_inf*R)`` 由它反推（见 :func:`sst_freestream_omega`）。
#:
#: 为什么不用固定的 ``omega_inf``：``Wt_Inf = 1e-2`` 在 ``nu`` 带 ``1/Re`` 的
#: 口径下会让
#: ``mu_t/mu = k/(omega*nu) = 1e-5/(1e-2*4e-7) = 2500``，比文献要求的上限
#: （TMR/SU2 的 0.1~10）大 250 倍。后果是 ``Pk = mu_t*Omega^2`` 直接偏大 250 倍，
#: 这是 ``dt=2e-6`` 下 SST 刚性的直接来源。
#:
#: 取 3.0 与 SU2 的 ``FREESTREAM_NU_FACTOR=3.0`` 同一量级，对应
#: ``omega_inf = 8.33``、湍流长度 ``l = 6.9e-4``（边界层厚的 3.9%），物理合理。
SST_NU_RATIO_INF = 3.0


def sst_freestream_omega(params, k_inf=None, ratio=None):
    """远场比耗散率 ``omega_inf``，按当地平衡 ``mu_t = R*mu`` 反推。

    由 ``mu_t = rho*k/omega``（``omega >> Omega`` 时）要求 ``mu_t/mu = R``：

        omega_inf = k_inf/(nu_inf*R) = k_inf*rho_inf/(mu_inf*R)

    ``mu_inf`` 取 ``T = 1``（无量纲来流温度）处的 Sutherland 值，
    它精确等于 ``1/Re``。
    """
    k = sst_tu_to_k(SST_TU_INF) if k_inf is None else float(k_inf)
    r = SST_NU_RATIO_INF if ratio is None else float(ratio)
    r = r if r > 0.0 else 1.0
    mu_inf = params.amu_C0 * 1.0 ** 1.5 / (params.Tsb + 1.0)
    nu_inf = mu_inf / 1.0                       # rho_inf = 1（无量纲）
    nu_inf = nu_inf if nu_inf > 0.0 else 1.0e-30
    return k / (nu_inf * r)


#: ``Wt_Inf`` 的字面值，**只作为兜底**保留：没有 ``params`` 可用来反推时
#: （个别测试/诊断直接调用）取它。正常运行路径一律走 :func:`sst_freestream_omega`。
SST_WT_INF = 1.0e-2


# ============ 初场配置（JSON 的 physics.sst_tu / sst_nu_ratio / sa_nu_ratio）====
#
# 这三个量只影响初场和远场/入口鬼层，不影响方程本身，所以走模块级注册表而不是一路
# 加函数参数：初场装配发生在 cases._pad_transport 和 multiblock._pad_block_transport
# 两处，它们拿不到 args。runner 在装配以前调 set_initial_config()。
#
# 值为 None 表示"没配置"，各处退回模块常量（SST_TU_INF / SST_NU_RATIO_INF /
# SA_NU_RATIO_INF）。SST 用物理量 Tu 和 R=(mu_t/mu)_inf 给来流：
#   k_inf = 1.5*Tu^2,   omega_inf = k_inf/(nu_inf*R)
_INITIAL_CONFIG = {"sst_tu": None, "sst_nu_ratio": None, "sa_nu_ratio": None}


def set_initial_config(sst_tu=None, sst_nu_ratio=None, sa_nu_ratio=None):
    """设置湍流初场的三个可配置量；None 表示用模块缺省。

    由 runner 在装配块集以前调用（与 multiblock.set_turbulence_model 同一时机）。
    只接受正数：sst_nu_ratio 是 omega_inf 的分母，取 0 会让初场发散。
    """
    for key, value in (("sst_tu", sst_tu),
                       ("sst_nu_ratio", sst_nu_ratio),
                       ("sa_nu_ratio", sa_nu_ratio)):
        if value is None:
            _INITIAL_CONFIG[key] = None
            continue
        v = float(value)
        if not (v > 0.0):
            raise ValueError(f"{key} must be a positive number, got {value!r}")
        _INITIAL_CONFIG[key] = v


def initial_config():
    """当前初场配置的副本（值为 None 表示用模块缺省）。"""
    return dict(_INITIAL_CONFIG)


def sst_initial_tu():
    """来流湍流强度 Tu = u'/U_inf：配置优先，否则 SST_TU_INF。"""
    v = _INITIAL_CONFIG["sst_tu"]
    return SST_TU_INF if v is None else v


def sst_initial_k_field():
    """初场第 5 行与远场鬼层用的 k：1.5*Tu^2（U_inf = 1）。

    omega 的反推用同一个值，保证 mu_t/mu = k/(omega*nu) 正好等于 R。
    """
    return sst_tu_to_k(sst_initial_tu())


def sst_initial_omega(params):
    """SST 初场/远场用的 omega_inf：按 R = SST_NU_RATIO_INF 由初场 k 反推。"""
    return sst_freestream_omega(params,
                                k_inf=sst_initial_k_field(),
                                ratio=_INITIAL_CONFIG["sst_nu_ratio"])


def sa_initial_ratio():
    """SA 初场用的 nu_tilde/nu 比值：配置优先，否则 SA_NU_RATIO_INF。"""
    v = _INITIAL_CONFIG["sa_nu_ratio"]
    return SA_NU_RATIO_INF if v is None else v


def sst_blend(rho_k, rho_w, mu, rho, dw, vort, dk, dw_om, params, re=1.0):
    """SST 的混合函数 f1、f2 与涡黏 mu_t，按 Menter (1994) 的标准形式实现。

    rho_k / rho_w: 守恒形式 rho*k、rho*omega；dk/dw_om: k、omega 的梯度三元组。
    """
    dsafe = jnp.where(rho > 0.0, rho, 1.0)
    k = rho_k / dsafe
    om = rho_w / dsafe
    om_safe = jnp.maximum(om, 1e-20)
    dw_safe = jnp.maximum(dw, 1e-30)

    # 标准 SST（Menter）：arg2 = max(2*sqrt(k)/(0.09*w*d), 500*nu/(d^2*w))
    # 其中 nu = mu/rho。
    arg2 = jnp.maximum(2.0 * jnp.sqrt(jnp.abs(k)) / (SST_BETAS * om_safe * dw_safe),
                       500.0 * (mu / dsafe) / (om_safe * dw_safe ** 2))
    f2 = jnp.tanh(arg2 ** 2)

    # :66  标准 SST：mu_t = a1*rho*k / max(a1*omega, f2*Omega)
    mu_t = SST_A1 * dsafe * k / jnp.maximum(SST_A1 * om_safe, f2 * jnp.abs(vort))

    # :71  交叉输运项 CD_kw = max(2*rho*sigma_w2*(grad k . grad w)/omega, 1e-20)
    ktx, kty, ktz = dk
    wtx, wty, wtz = dw_om
    kws = 2.0 * dsafe * SST_SIGMA_W2 * (ktx * wtx + kty * wty + ktz * wtz) / om_safe
    cd_kw = jnp.maximum(kws, 1e-20)

    # :76  arg1 = min(arg2, 4*rho*sigma_w2*k/(CD_kw*dw^2))
    arg1 = jnp.minimum(
        arg2, 4.0 * dsafe * SST_SIGMA_W2 * k / (cd_kw * dw_safe ** 2))
    f1 = jnp.tanh(arg1 ** 4)

    return mu_t, f1, f2, kws


#: SST 生成项 limiter（Menter 2003）：``Pk <= 10*beta* * rho*omega*k``。
#: 不加 limiter 时近壁 ``Pk = mu_t*Omega^2`` 可以比耗散大 1e12 倍
#: ，是起步刚性的来源。
SST_PK_LIMIT = 10.0


def sst_source(rho_k, rho_w, mu, rho, dw, vort, kws, f1, mu_t):
    """SST 的 k 与 omega 方程源项。

    返回 (Qk, Qw)，都是**守恒形式**（rho*k、rho*omega 的时间变化率）。

    两处数值保护：

    1. **生成项 limiter**（Menter 2003）：``Pk = min(Pk, 10*beta* * rho*omega*k)``。
       omega 方程的产生项按**同一个比例**缩放（``pk/pk_raw``），否则两个方程的
       生成项不一致。
    2. **破坏项点隐式**（``dt`` 给出时）：Patankar 分解，把负的源项写成
       ``S_p*Q`` 的形式后隐式处理——omega 方程 ``-beta*rho*omega^2`` 写成
       ``-(beta*omega)*(rho*omega)``，于是除以 ``1 + dt*beta*omega``；k 方程
       的破坏项对 ``rho*k`` 的导数是 ``-beta* * omega``，同理除以
       ``1 + dt*beta* * omega``。只有破坏项在场时前向一步正好给出
       ``omega^{n+1} = omega^n/(1 + beta*omega*dt)``。
       ``dt=0/None`` 时这些因子都是 1，逐位回到显式口径。
    """
    dsafe = jnp.where(rho > 0.0, rho, 1.0)
    k = rho_k / dsafe
    om = rho_w / dsafe
    om_safe = jnp.maximum(om, 1e-20)

    # :136  湍能生成 Pk = mu_t * Omega^2
    pk_raw = mu_t * vort * vort
    # Menter 2003 生成项 limiter：Pk <= 10*beta* * rho*omega*k
    pk_cap = SST_PK_LIMIT * SST_BETAS * dsafe * om_safe * k
    pk = jnp.minimum(pk_raw, pk_cap)
    # omega 方程的产生项按同一个比例缩放（Pk_lim/Pk_raw）
    pk_ratio = jnp.where(pk_raw > 0.0, pk / jnp.maximum(pk_raw, 1e-300), 1.0)
    # :147  系数按 f1 切换
    cw = f1 * SST_CW1 + (1.0 - f1) * SST_CW2
    beta = f1 * SST_BETA1 + (1.0 - f1) * SST_BETA2

    # :141  k 方程：生成 - 耗散
    qk = pk - dsafe * SST_BETAS * om_safe * k

    # :152  omega 方程：生成 - 耗散 + 交叉输运
    qw = (cw * dsafe * vort * vort * pk_ratio
          - dsafe * beta * om_safe ** 2
          + (1.0 - f1) * kws)
    return qk, qw


def sst_rhs(rho_k, rho_w, rho, mu, vel, dw, vort, grid, dxs, axes=(0, 1, 2),
            order=6, metrics=None, dif_bound=None, dif_axis_map=(0, 1, 2),
            params=None, dt=None):
    """SST 的 rho*k、rho*omega 方程右端项（与无粘、粘性、sa_rhs 并列）。

    方程::

        d(rho*k)/dt   + div(rho*k*u)   = div[(mu + sigma_k*mu_t) grad k]   + Qk
        d(rho*w)/dt   + div(rho*w*u)   = div[(mu + sigma_w*mu_t) grad w]   + Qw

    返回 (du_k, du_w)，各为空间形状（无变量轴），鬼胞区为 0。

    对流用一阶迎风，扩散用中心差分的面平均系数。
    """
    from .viscous import cd_along_axis, dif_bound_for_axis

    axes = tuple(axes)
    spatial = grid.shape[1:]
    sl = grid.inner()[1:]
    dsafe = jnp.where(rho > 0.0, rho, 1.0)
    k = rho_k / dsafe
    om = rho_w / dsafe

    def grad(f):
        """三个方向的梯度（不求解的方向给零）。"""
        out = []
        for axis in axes:
            if dxs[axis] <= 0.0:
                out.append(jnp.zeros_like(f))
            else:
                out.append(cd_along_axis(f, 2 - axis, dxs[axis], order,
                                         bound=dif_bound_for_axis(
                                             dif_bound, axis, dif_axis_map)))
        return tuple(out)

    # k、omega 的梯度：曲线网格必须用 _physical_gradient（带 Ajac 的真实物理
    # 梯度）。原来的 grad() 是纯参考导数（dxs=(1,1,1) 时只是 index 差商），
    # 实测比真实梯度小 60 倍；CD_kw = ∇k·∇ω 与 f1 的 cd_kw 都吃这份梯度。
    # 直角网格（metrics=None）保留 cd_along_axis，物理导数。
    if metrics is None:
        grad_k = grad(k)
        grad_w = grad(om)
    else:
        grad_k = _physical_gradient(k, dxs, axes, order, dif_bound,
                                    dif_axis_map, metrics)
        grad_w = _physical_gradient(om, dxs, axes, order, dif_bound,
                                    dif_axis_map, metrics)

    mu_t, f1, f2, kws = sst_blend(rho_k, rho_w, mu, rho, dw, vort,
                                  grad_k, grad_w, params)
    qk, qw = sst_source(rho_k, rho_w, mu, rho, dw, vort, kws, f1, mu_t)

    # 面平均扩散系数：mu + sigma*mu_t，sigma 按 f1 切换
    sig_k = f1 * SST_SIGMA_K1 + (1.0 - f1) * SST_SIGMA_K2
    sig_w = f1 * SST_SIGMA_W1 + (1.0 - f1) * SST_SIGMA_W2

    normals = {0: (1.0, 0.0, 0.0), 1: (0.0, 1.0, 0.0), 2: (0.0, 0.0, 1.0)}
    du_k = jnp.zeros(spatial, dtype=rho_k.dtype)
    du_w = jnp.zeros(spatial, dtype=rho_w.dtype)

    def face_flux(field, coef):
        """一阶迎风对流 + 面平均系数的中心扩散。"""
        vn = (vel[0] * normal[0] + vel[1] * normal[1] + vel[2] * normal[2])
        ax = 2 - axis
        f_m = jnp.moveaxis(field, ax, -1)
        c_m = jnp.moveaxis(coef, ax, -1)
        v_m = jnp.moveaxis(vn, ax, -1)
        f_l, f_r = f_m[..., :-1], f_m[..., 1:]
        c_l, c_r = c_m[..., :-1], c_m[..., 1:]
        v_l, v_r = v_m[..., :-1], v_m[..., 1:]
        conv = 0.5 * ((v_l + jnp.abs(v_l)) * f_l + (v_r - jnp.abs(v_r)) * f_r)
        d = (f_r - f_l) / float(dxs[axis])
        cf = 0.5 * (c_l + c_r)
        flux = conv - cf * d
        return jnp.moveaxis(flux, -1, ax)

    # k、omega 的梯度已经在上面的 sst_blend 前算好（grad_k / grad_w），这里直接复用
    for axis in axes:
        if dxs[axis] <= 0.0:
            continue
        normal = normals[axis]
        ax = 2 - axis
        if metrics is None:
            fk = face_flux(rho_k, mu + sig_k * mu_t)
            fw = face_flux(rho_w, mu + sig_w * mu_t)
        else:
            # 曲线：A_k·F，扩散系数 μ + σ*μ_t 与直角路径一致
            fk = _covariant_face_flux(rho_k, mu + sig_k * mu_t, grad_k, vel,
                                      axis, dxs, metrics)
            fw = _covariant_face_flux(rho_w, mu + sig_w * mu_t, grad_w, vel,
                                      axis, dxs, metrics)
        zero = jnp.take(fk, jnp.array([0]), axis=ax) * 0.0
        dk = (jnp.concatenate([fk, zero], axis=ax)
              - jnp.concatenate([zero, fk], axis=ax)) / float(dxs[axis])
        dwf = (jnp.concatenate([fw, zero], axis=ax)
               - jnp.concatenate([zero, fw], axis=ax)) / float(dxs[axis])
        du_k = du_k.at[sl].add(-dk[sl])
        du_w = du_w.at[sl].add(-dwf[sl])
    if metrics is not None:
        # 1/J 的散度因子（链路上唯一一次 Ajac），口径同 sa_rhs 与 viscous_divergence
        aj = metrics["Ajac"]
        du_k = du_k * aj
        du_w = du_w * aj

    du_k = du_k.at[sl].add(qk[sl])
    du_w = du_w.at[sl].add(qw[sl])

    # 3. 破坏项点隐式（dt 给出时）：**整条右端项**除以因子的标准形式。
    #    破坏项对守恒量的斜率：k 方程 -SST_BETAS*omega，omega 方程 -beta*omega；
    #    与 Patankar 线化一致：du = (R + S)/(1 - dt*S_q)。只缩破坏项会在
    #    P == D 的平衡态留 O(dt) 残差。
    if dt is not None:
        om_s = jnp.maximum(rho_w / dsafe, 1e-20)
        beta = f1 * SST_BETA1 + (1.0 - f1) * SST_BETA2
        du_k = du_k / (1.0 + dt * SST_BETAS * om_s)
        du_w = du_w / (1.0 + dt * beta * om_s)

    # 4. 壁面内点层整层不推进（dw <= 0 的那一层），与 sa_rhs 同一口径。
    #
    # 格心算例（plate/poiseuille/CGNS 平板）的壁面就在内区第一层，dw = 0：
    #   - k：壁面 k = 0，本来就该是 0；
    #   - omega：壁面 omega 是 dw -> 0 的渐近（60*mu/(rho*beta1*dw^2)），
    #     由 sst_callback 写在**鬼层**上（2*omega_wall - 内点），内点这一层
    #     不能交给方程：源项 -rho*beta*omega^2 在大 omega 下把 omega 推成
    #     负无穷，mu_t = a1*rho*k/max(a1*omega, f2*Omega) 随之爆掉
    #     。
    wall_layer = dw <= 0.0
    return jnp.where(wall_layer, 0.0, du_k), jnp.where(wall_layer, 0.0, du_w)


#: SA 远场 ``nu_tilde/nu`` 的缺省比值，取 5.0（5 倍层流黏性系数）；
#: SU2 的 ``FREESTREAM_NU_FACTOR`` 缺省 3.0。
#: 取 5.0 时 ``X = nu_tilde/nu = 8.26``、``fv1 = 0.611``、``mu_t/mu = 5.05``，
#: 落在文献推荐的 0.1~10 内。
SA_NU_RATIO_INF = 5.0


def sa_freestream_nu_tilde(params, ratio=None):
    """Freestream nu_tilde: ratio times the laminar viscosity.

    ratio 缺省取 :data:`SA_NU_RATIO_INF`（5.0），可由 ``physics.sa_nu_ratio`` 覆盖。
    """
    r = SA_NU_RATIO_INF if ratio is None else float(ratio)
    r = r if r > 0.0 else 1.0
    return r * params.amu_C0


def sa_initial_field(grid, params, nu_tilde_inf=None):
    """Initial field of component 6 (rho * nu_tilde), spatial shape only.

    Uniform freestream value; the wall layer is pinned to zero by the BCs.
    """
    if nu_tilde_inf is None:
        nu_tilde_inf = sa_freestream_nu_tilde(params)
    return jnp.full(grid.shape[1:], nu_tilde_inf)


def sa_mu_t_callback():
    """SA mu_t_fn callback: eddy viscosity from component 6 (rho*nu_tilde).

    Same signature as bl_callback / les_callback:
        mu_t_fn(rho, u, v, w, mu, derivs, state) -> mu_t
    SA mu_t needs only rho, nu_tilde and mu, so derivs is ignored.
    """
    def mu_t_fn(rho, u, v, w, mu, derivs, state):
        nu_tilde = state[5] / jnp.where(rho > 0.0, rho, 1.0)
        return sa_mu_t(rho, nu_tilde, mu)

    return mu_t_fn


def sa_callback(grid, params, faces=None, dxs=None, metrics=None,
                dif_bound=None, dif_axis_map=(0, 1, 2), order=6, axes=(0, 1, 2),
                strict=False, coords=None):
    # Wrap sa_rhs into the solve_step callback f(cons, block) -> du.
    # Same wiring as bl_callback / les_callback: geometry is constant.
    # cons is (6, ...) with component 5 = rho*nu_tilde. Returns the same
    # shape, only component 5 is written, ghosts stay 0.
    class _SA:
        def __init__(self):
            self.dxs = dxs
            self.metrics = metrics
            self.dif_bound = dif_bound
            self.dif_axis_map = dif_axis_map
            self.order = order
            self.axes = axes
            self.params = params
            self.grid = grid
            self.dw = wall_distance(grid.shape[1:], faces, grid, dxs,
                                    coords=coords, strict=strict)

        def __call__(self, cons, block=None, dt=None):
            d = cons[0]
            dsafe = jnp.where(d > 0.0, d, 1.0)
            u = cons[1] / dsafe
            v = cons[2] / dsafe
            w = cons[3] / dsafe
            E_int = cons[4] / dsafe - 0.5 * (u * u + v * v + w * w)
            T = jnp.where(E_int / self.params.Cv > 0.0,
                          E_int / self.params.Cv, 1.0)
            mu = self.params.amu_C0 * T ** 1.5 / (self.params.Tsb + T)
            vort = vorticity_magnitude(cons[:5], self.params, self.dxs,
                                      metrics=self.metrics,
                                      dif_bound=self.dif_bound,
                                      order=self.order,
                                      dif_axis_map=self.dif_axis_map)
            g = self.grid if block is None else block.grid
            return sa_rhs(cons[5], d, mu, (u, v, w), self.dw, vort, g,
                          self.dxs, axes=self.axes, order=self.order,
                          metrics=self.metrics, dif_bound=self.dif_bound,
                          dif_axis_map=self.dif_axis_map, dt=dt)

    return _SA()


def sa_rhs(q, rho, mu, vel, dw, vort, grid, dxs, axes=(0, 1, 2), order=6,
           metrics=None, dif_bound=None, dif_axis_map=(0, 1, 2),
           sigma=SA_SIGMA, cb2=SA_CB2, dt=None):
    """SA 的 ``ρν̃`` 方程右端项。

    这是"需要湍流模型就新增 ``tur_rhs``"的实现：``viscous.py`` 一行不动，层流/DNS
    路径零风险。

    方程::

        ∂(ρν̃)/∂t = −∇·F + (Cb2/σ)·ρ·|∇ν̃|² + ρ·(生成 − 破坏)

    返回与 ``q`` 同 shape 的右端项，**鬼胞区为 0**（与 ``inviscid_rhs`` 同口径）。

    q: ``ρν̃``（守恒量，含鬼胞）；rho: 密度；mu: 分子黏性；
    vel: ``(u,v,w)``；dw: 壁面距离；vort: 涡量模（:func:`vorticity_magnitude`）；
    dxs: 三个方向步长；axes: 求解方向；
    metrics: 曲线网格的度量（``mesh.compute_metrics_from_coords`` 的输出）。
             ``None`` 是直角，走原来的单位法向 + 面差路径（逐位不变）；
             给出时走协变口径 ``Ajac*(A_k·F)``，见 :func:`_covariant_face_flux`。

    离散口径与 ``inviscid_rhs`` 一致：``du = −(F_{j+1/2} − F_{j-1/2})/h``。

    源项的 ``(Cb2/σ)·ρ·|∇ν̃|²`` 当源项而不是并进通量：它不含 ``∇·`` 结构（是梯度的
    平方），并进通量需要一个额外的守恒量或把 ``Fluxv2`` 拆成两项。当源项加与标准 SA 定义一致。
    """
    axes = tuple(axes)
    dsafe = jnp.where(rho > 0.0, rho, 1.0)
    nu = q / dsafe
    # 返回的是**单标量场**的右端项，不是 5 通道：grid.shape 带变量轴，去掉它
    spatial = grid.shape[1:]
    sl = grid.inner()[1:]

    # 1. 对流 + 扩散：各方向面通量求散度
    #    曲线网格：_physical_gradient 给真实物理梯度、_covariant_face_flux 给
    #    A_k·F，两者都不含 Ajac；差商求完再乘一次 Ajac 作为 1/J 的散度因子
    #    （与 viscous_divergence:405-407 同口径）。漏掉最后那一次，右端项会
    #    整体差一个 J 的因子；多乘一次则会放大 1e5..1e7 倍。
    #    面约定与 schemes.py 一致：sa_face_flux 的第 i 个元素是节点 i 与 i+1 之间的面，
    #    长 n-1（n 是该轴含鬼胞的全长）。节点 i 的散度为
    #        du[i] = -(F[i] - F[i-1]) / h
    #    两端各补一个零面，只为让形状对齐；内区索引 LAP..n-LAP-1 永远碰不到这两个补位
    #    （LAP = 4 >= 1），所以补零不影响内区数值。
    du = jnp.zeros(spatial, dtype=q.dtype)
    normals = {0: (1.0, 0.0, 0.0), 1: (0.0, 1.0, 0.0), 2: (0.0, 0.0, 1.0)}
    # 曲线网格的 ν̃ 物理梯度（扩散项用），只在有 metrics 时算一次
    grad_nu = (_physical_gradient(nu, dxs, axes, order, dif_bound,
                                  dif_axis_map, metrics)
               if metrics is not None else None)
    for axis in axes:
        if dxs[axis] <= 0.0:
            continue
        if metrics is None:
            f = sa_face_flux(q, rho, mu, vel, normals[axis], dxs, axis, sigma=sigma)
        else:
            # 曲线：Ajac*(A_k·F)，F = ρν̃*u − (1/σ)(μ+ρν̃)∇ν̃。
            # 扩散系数 (μ+ρν̃)/σ 一并放进 coef，与直角路径的 (1/σ)*coef 等价。
            f = _covariant_face_flux(q, (mu + q) / sigma, grad_nu, vel,
                                     axis, dxs, metrics)
        # 已还原到输入轴序，求解轴 ax 上长度减 1
        ax = 2 - axis
        zero = jnp.take(f, jnp.array([0]), axis=ax) * 0.0
        f_hi = jnp.concatenate([f, zero], axis=ax)          # f_hi[i] = F[i]
        f_lo = jnp.concatenate([zero, f], axis=ax)          # f_lo[i] = F[i-1]
        dflux = (f_hi - f_lo) / float(dxs[axis])
        du = du.at[sl].add(-dflux[sl])
    if metrics is not None:
        # 1/J 的散度因子，与 viscous_divergence:405-407 同口径。
        # 这是整条链路上**唯一**一次 Ajac：梯度与面通量都已经是物理量。
        du = du * metrics["Ajac"]

    # 2. 源项：(Cb2/σ)·ρ·|∇ν̃|² + ρ·Q_SA
    gsq = _grad_sq(nu, dxs, axes, order, dif_bound, dif_axis_map, metrics)
    src = (cb2 / sigma) * rho * gsq + rho * sa_source(nu, dw, mu, rho, vort)
    du = du.at[sl].add(src[sl])

    # 3. 破坏项点隐式（dt 给出时）：**整条右端项**除以 1 + 2*dt*Cw1*fw*nu/dw^2。
    #    不能只缩破坏项——那样 P == D 的平衡态会留下 O(dt) 的残差
    #    。
    if dt is not None:
        du = du / sa_implicit_factor(nu, dw, mu, rho, vort, dt)

    # 4. 壁面内点层整层不推进（dw == 0 的那一层）。
    #
    # plate / poiseuille 这类格心算例把**壁面放在内区第一层**，wall_distance
    # 在那里给出 dw = 0。SA 的 S1 = max(S + fv2*nu/(k*dw)^2, 0) 在 dw -> 0
    # 时退化：fv2 是 O(1) 的负数，nu/dw^2 极大，S1 被压成 0；于是
    # r = min(nu/(S1*k^2*dw^2), 10) 顶到上限 10、fw = 2.0，破坏项变成
    # Q3*(nu/dw)^2 的大负数——一步就把 nu 推成负值并发散
    # 。
    #
    # 这里直接排除壁面层（dw <= 0）。
    # 物理上也没损失：壁面 nu 本来就被边界条件钉成 0。
    return jnp.where(dw <= 0.0, 0.0, du)
