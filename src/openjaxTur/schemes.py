"""对流通量分裂与界面重构格式。

包含 UP7、UD7L、NND2、WENO5、WENO7、MP-WENO、MUSCL3 等界面重构格式。各格式先把格点分裂通量重构到单元界面，再由
``solver.py`` 对相邻界面通量作差，形成守恒形式的无粘右端项。

面通量约定：面 j 位于 cell j-1 与 cell j 之间（cell 为含鬼胞的全局索引，
cell c 对应数组索引 c）。重构以面左邻 cell j-1 为基准，模板偏移 k=-3..3：
    F[j] = sum_k coeff[k] * f[(j-1)+k]
UP7 正/负通量共用该约定，权重互为镜像（推导见 experiment/test_up7.py）。
"""

import jax.numpy as jnp

from .fields import LAP
from .fluxsplit import split_thermo as _split_thermo
from .fluxsplit import steger_warming as _steger_warming

# 模板 f[i-3..i+3]（相对面 i+1/2 左邻 cell i 的偏移 k=-3..3），重构 F+_{i+1/2}
UP7_P_COEFFS = (-3.0, 25.0, -101.0, 319.0, 214.0, -38.0, 4.0)   # /420
UP7_P_OFF_LO = -3

# 权重作用于 stencil[1..7] 即 f[i-3..i+3]：从左到右 (4,-38,214,319,-101,25,-3)/420，
# 相对面 j-1/2 左邻 cell j-1 的偏移 k=-2..4，重构 F-_{j-1/2}
UP7_M_COEFFS = (4.0, -38.0, 214.0, 319.0, -101.0, 25.0, -3.0)   # /420
UP7_M_OFF_LO = -2

_UP7_DENOM = 420.0


def _face_flux_along_last_axis(g, coeffs, off_lo=-3, denom=_UP7_DENOM):
    """沿 axis=-1 的线性面通量重构。

    g: (..., nx+2*LAP)，含鬼胞。coeffs 从左到右对应模板偏移
    off_lo..off_lo+len(coeffs)-1（相对面左邻 cell）。
    返回 (..., nx+1)：紧凑面数组，索引 j 对应物理面 j（cell j-1|j 之间），
    j=0..nx 覆盖内区全部左右面。模板 cell j-1+k 的数组索引为
    j-1+k+LAP；UP7（k=-3..3 / -2..4）和 UD7L（k=-3..4）都落在 LAP=4 鬼胞内。
    """
    nx = g.shape[-1] - 2 * LAP
    lo, hi = 0, nx + 1                  # 输出面窗口（长 nx+1，紧凑索引）
    acc = 0.0
    for k, c in enumerate(coeffs):
        off = off_lo + k
        acc = acc + c * g[..., lo - 1 + off + LAP: hi - 1 + off + LAP]
    return acc / denom


def _du_from_faces(F):
    """由面通量做内区差分。

    F 是紧凑面数组（长 nx+1，索引 0 对应全局面 LAP，即内区第一个 cell 的
    左面）。du[c] = -(F[c+1] - F[c])，c=0..nx-1 对应内区 cell。
    """
    return -(F[..., 1:] - F[..., :-1])


def _nonref_or_sum(Fp, Fm, h, nonref):
    """面通量差分；``nonref=(低侧, 高侧)`` 为 True 时，该侧边界内点只留另一半分裂通量差。

    低侧开关打开时，第一个内点的正分裂通量差不累加；高侧打开时，最后一个内点的
    负分裂通量差不累加。这里分别形成 P/M 面差再相加；实数下与合并后差分等价，
    浮点舍入略有不同。未开无反射时走 (Fp+Fm) 合并后的差分，运算路径逐位不变。
    """
    if not (nonref[0] or nonref[1]):
        return _du_from_faces(Fp + Fm) / h
    du_p = _du_from_faces(Fp) / h
    du_m = _du_from_faces(Fm) / h
    if nonref[0]:
        du_p = du_p.at[..., 0].set(0.0)
    if nonref[1]:
        du_m = du_m.at[..., -1].set(0.0)
    return du_p + du_m


def up7_rhs_along_last_axis(fp, fm, h=1.0, bound=None, band_eps=None,
                            stable=False, nonref=(False, False)):
    """单方向 UP7 通量差分。

    fp/fm: (..., nx+2*LAP) 已填好鬼胞的正/负分裂通量场。
    F_{j-1/2} = P 重构(fp)[j] + M 重构(fm)[j]；du = -(F_{j+1/2}-F_{j-1/2})/h
    （直角均匀网格 Ajac=1）。
    bound: None 或 (lo, hi)，两侧是否按 DIF_BOUND 走边界带。
    band_eps: 通量单位下的边界带 epsilon（CGNS 口径按方向除以 s²，见
    ``_weno7_face_P``）；None 时用模块常量。
    返回 (..., nx)。
    """
    Fp = _face_flux_along_last_axis(fp, UP7_P_COEFFS, UP7_P_OFF_LO)
    Fm = _face_flux_along_last_axis(fm, UP7_M_COEFFS, UP7_M_OFF_LO)
    if bound is not None and (bound[0] or bound[1]):
        Fp, Fm = flux_band_faces(Fp, Fm, fp, fm, lo=bool(bound[0]), hi=bool(bound[1]),
                                 band_eps=band_eps, stable=stable)
    return _nonref_or_sum(Fp, Fm, h, nonref)


# ---- UD7L：7 阶迎风与 8 阶中心面重构的线性混合 ----
#: 缺省耗散系数（0 = 8 阶中心 CD8，1 = 7 阶迎风 UD7/UP7）
UD7L_DISS = 0.5
_UD7L_UD7_COEFFS = (-3.0, 25.0, -101.0, 319.0, 214.0, -38.0, 4.0, 0.0)
_UD7L_CD8_COEFFS = (-3.0, 29.0, -139.0, 533.0, 533.0, -139.0, 29.0, -3.0)
_UD7L_OFF_LO = -3
_UD7L_DENOM = 840.0


def ud7l_coefficients(diss=None):
    """UD7L 的 8 点 P/M 面重构系数（分母 840）。

    混合 diss*UD7/420 + (1-diss)*CD8/840：diss=1 退化为 UP7 的 7 阶迎风重构，
    diss=0 为 8 阶中心重构；M 是 P 的 8 点反序镜像。
    """
    d = UD7L_DISS if diss is None else float(diss)
    if not 0.0 <= d <= 1.0:
        raise ValueError(f"UD7L dissipation coefficient must lie in [0, 1], got {diss!r}")
    p = tuple((2.0 * d) * u + (1.0 - d) * c
              for u, c in zip(_UD7L_UD7_COEFFS, _UD7L_CD8_COEFFS))
    return p, p[::-1]


def ud7l_rhs_along_last_axis(fp, fm, h=1.0, diss=None, bound=None, band_eps=None,
                             stable=False, nonref=(False, False)):
    """单方向 UD7L 通量差分（7 阶迎风 / 8 阶中心面重构的线性混合）。

    fp/fm: (..., nx+2*LAP) 已填好鬼胞的正/负分裂通量场；h 网格步长。
    diss: 耗散系数（0=8 阶中心，1=7 阶迎风；None 用 UD7L_DISS）。
    bound/band_eps/stable/nonref 同 up7_rhs_along_last_axis；边界带用通用
    WENO5 宏，与 UP7 相同。返回 (..., nx)。
    """
    coeff_p, coeff_m = ud7l_coefficients(diss)
    Fp = _face_flux_along_last_axis(fp, coeff_p, _UD7L_OFF_LO, denom=_UD7L_DENOM)
    Fm = _face_flux_along_last_axis(fm, coeff_m, _UD7L_OFF_LO, denom=_UD7L_DENOM)
    if bound is not None and (bound[0] or bound[1]):
        Fp, Fm = flux_band_faces(Fp, Fm, fp, fm, lo=bool(bound[0]), hi=bool(bound[1]),
                                 band_eps=band_eps, stable=stable)
    return _nonref_or_sum(Fp, Fm, h, nonref)


# Steger–Warming 分裂与热力学恢复已移到 ``fluxsplit.py``。这里保留同名转发，外部引用（solver、ana、experiment 的测试）
# 不需要改；新代码请直接从 fluxsplit 导入。
split_thermo = _split_thermo
steger_warming = _steger_warming


# ============================ 格式族扩展（P2） ==============================
# NND2 / WENO5 / WENO7 的重构系数。
# 统一模式：每个格式实现 face_P（沿末轴，紧凑面数组），face_M 用轴翻转复用。minmod 系列 jnp 向量化。

def minmod2(x1, x2):
    """minmod 限制器：0.5(sign(x1)+sign(x2))*min(|x1|,|x2|)。"""
    return 0.5 * (jnp.sign(x1) + jnp.sign(x2)) * jnp.minimum(jnp.abs(x1), jnp.abs(x2))


def _slice8(g, off_lo):
    """返回 s0..s7：g[(j-1)+off_lo+i+LAP]，j = 0..nx（紧凑面窗口）。"""
    nx = g.shape[-1] - 2 * LAP
    lo, hi = 0, nx + 1
    return tuple(g[..., lo - 1 + off_lo + i + LAP: hi - 1 + off_lo + i + LAP]
                 for i in range(8))


# ---- NND2（P off -1..1，M 镜像 off 0..2）----
def _nnd2_face_P(g):
    """用三点 NND2/minmod 限制器重构正通量的末轴界面值。"""
    fm1, f0, fp1 = _slice8(g, -1)[:3]
    return f0 + 0.5 * minmod2(fp1 - f0, f0 - fm1)


# ---- MUSCL3----
# 三阶 MUSCL + Van Albada 限制器。光滑区 s -> 1，正/负两支都退化成三阶迎风 UD3：
#   P: u(0)+0.25*s*((1-k3*s)*um+(1+k3*s)*up) --(s=1)--> (-u(-1)+5u(0)+2u(1))/6
#   M: u(1)-0.25*s*((1-k3*s)*up+(1+k3*s)*um) --(s=1)--> (2u(0)+5u(1)-u(2))/6
# 这里只有乘加和带保护的除法，全程可向量化。
_MUSCL3_K3 = 1.0 / 3.0
_MUSCL3_EP = 1e-6


def _van_albada(up, um, ep=_MUSCL3_EP):
    """Van Albada 限制器 ``s = (2*up*um + ep)/(up*up + um*um + ep)``。

    光滑区 ``up ≈ um`` 时 ``s -> 1``；极值点 ``up``、``um`` 异号时 ``s -> 负``，
    面值被拉回单元内。分母恒 >= ep > 0（常值场 up=um=0 时取 ep），不会 0/0。
    """
    return (2.0 * up * um + ep) / (up * up + um * um + ep)


def _muscl3_face_P(g):
    """MUSCL3 正通量的末轴界面值。"""
    um1, u0, up1 = _slice8(g, -1)[:3]
    up = up1 - u0
    um = u0 - um1
    s = _van_albada(up, um)
    return u0 + 0.25 * s * ((1.0 - _MUSCL3_K3 * s) * um + (1.0 + _MUSCL3_K3 * s) * up)


def _muscl3_face_M(g):
    """MUSCL3 负通量的末轴界面值。

    以面右侧 cell 为基准：``up = u(2)-u(1)``、``um = u(1)-u(0)``。
    这里取 ``_slice8(g, 0)`` 即 cell j-1、j、j+1，对应 u(0)、u(1)、u(2)。
    显式写出来（不用 ``_face_M_from_P`` 翻转）是为了让"光滑区退化成 UD3"这条性质
    在代码里直接可读；两者实测逐位相等（maxdiff = 0）。
    """
    u0, u1, u2 = _slice8(g, 0)[:3]
    up = u2 - u1
    um = u1 - u0
    s = _van_albada(up, um)
    return u1 - 0.25 * s * ((1.0 - _MUSCL3_K3 * s) * up + (1.0 + _MUSCL3_K3 * s) * um)


def muscl3_primitive(q):
    """MUSCL3 的**原始量版**：把界面左右原始量重构出来（配 ``fluxsplit.py`` 的黎曼解）。

    q: ``(5, ...)`` 原始量，最后一轴是求解方向，含 ``LAP`` 层鬼胞。
    返回 ``(QL, QR)``，各 ``(5, ...)``，最后一轴长 ``n+1``（紧凑面数组，索引 j 对应
    cell j-1 与 cell j 之间的面）。

    与分裂通量版共用同一份 ``_muscl3_face_P`` / ``_muscl3_face_M``——逐变量重构，
    运算路径与 ``SOLVE_SCHEMES["MUSCL3"]`` 完全一致（同一函数、同一模板）。
    """
    return _muscl3_face_P(q), _muscl3_face_M(q)


# ---- WENO5（P off -2..2，Jiang–Shu 权 αₖ = dₖ/(ε+βₖ)²）----
_WENO5_EPS = 1e-6


def _weno5_face_P(g, eps=None, stable=False):
    """用五点和 Jiang–Shu 非线性权重构正通量的末轴界面值。

    eps: 通量单位下的 epsilon 底数（None 时读模块常量）；CGNS 口径按方向
    除以 s²（见 ``_weno7_face_P`` 的说明）。
    stable: FP32 用——分子分母同除 min(e12+S)^4（代数等价），防
    (ε/s²)⁴ 在平坦模板下溢、大通量模板溢出。
    """
    s0, s1, s2, s3, s4 = _slice8(g, -2)[:5]
    S0 = 13.0 * (s2 - 2.0 * s3 + s4) ** 2 + 3.0 * (3.0 * s2 - 4.0 * s3 + s4) ** 2
    S1 = 13.0 * (s1 - 2.0 * s2 + s3) ** 2 + 3.0 * (s1 - s3) ** 2
    S2 = 13.0 * (s0 - 2.0 * s1 + s2) ** 2 + 3.0 * (s0 - 4.0 * s1 + 3.0 * s2) ** 2
    q03 = 2.0 * s2 + 5.0 * s3 - s4
    q13 = -s1 + 5.0 * s2 + 2.0 * s3
    q23 = 2.0 * s0 - 7.0 * s1 + 11.0 * s2
    e12 = 12.0 * (_WENO5_EPS if eps is None else eps)
    if stable:
        # 同 WENO7：d_i·(m/b_i)²（FP32 安全，见 _weno7_face_P）
        m = jnp.minimum(jnp.minimum(e12 + S0, e12 + S1), e12 + S2)
        a0 = 3.0 * (m / (e12 + S0)) ** 2
        a1 = 6.0 * (m / (e12 + S1)) ** 2
        a2 = (m / (e12 + S2)) ** 2
    else:
        # FP64 保持旧运算树（(e12+S)**2 原式；改写乘法结合会移舍入位置）
        a0 = 3.0 * (e12 + S1) ** 2 * (e12 + S2) ** 2
        a1 = 6.0 * (e12 + S0) ** 2 * (e12 + S2) ** 2
        a2 = (e12 + S0) ** 2 * (e12 + S1) ** 2
    return (a0 * q03 + a1 * q13 + a2 * q23) / (6.0 * (a0 + a1 + a2))


# ---- WENO7（P off -3..3，4 候选 Jiang–Shu 权 αₖ = dₖ/(ε+βₖ)²）----
_WENO7_EPS = 3.456e-4


def _weno7_face_P(g, eps=None, stable=False):
    """用七点、四候选模板和 Jiang–Shu 权重构正通量的末轴界面值。

    eps: 该方向的 epsilon（通量单位下的值），None 时读模块常量
    （运行时读取，兼容诊断脚本改写 ``schemes._WENO7_EPS``）。
    CGNS 单块口径下 JAX 分裂通量 = 归一化通量 / s（s 为另两轴 (N-1)
    乘积），β 是通量二次式，故需传 eps = _WENO7_EPS / s²
    （solver._rhs_along_axis 的 flux_scale）。
    stable: FP32 用——权重分子分母同除 min(ε+S)^6（代数等价），
    避免大通量模板权重乘积溢出（真实 plate 出口模板曾达 1e88）
    与平坦模板 ε⁶ 下溢。FP64 缺省 False，运算路径逐位不变。
    """
    if eps is None:
        eps = _WENO7_EPS
    s0, s1, s2, s3, s4, s5, s6 = _slice8(g, -3)[:7]
    t0 = -2.0 * s0 + 9.0 * s1 - 18.0 * s2 + 11.0 * s3
    t1 = -6.0 * s0 + 24.0 * s1 - 30.0 * s2 + 12.0 * s3
    t2 = -6.0 * s0 + 18.0 * (s1 - s2) + 6.0 * s3
    S0 = 960.0 * t0 ** 2 + 1040.0 * t1 ** 2 + 1043.0 * t2 ** 2 + 80.0 * t0 * t2
    t0 = s1 - 6.0 * s2 + 3.0 * s3 + 2.0 * s4
    t1 = 6.0 * s2 - 12.0 * s3 + 6.0 * s4
    t2 = -6.0 * s1 + 18.0 * (s2 - s3) + 6.0 * s4
    S1 = 960.0 * t0 ** 2 + 1040.0 * t1 ** 2 + 1043.0 * t2 ** 2 + 80.0 * t0 * t2
    t0 = -2.0 * s2 - 3.0 * s3 + 6.0 * s4 - s5
    t1 = 6.0 * s3 - 12.0 * s4 + 6.0 * s5
    t2 = -6.0 * s2 + 18.0 * (s3 - s4) + 6.0 * s5
    S2 = 960.0 * t0 ** 2 + 1040.0 * t1 ** 2 + 1043.0 * t2 ** 2 + 80.0 * t0 * t2
    t0 = -11.0 * s3 + 18.0 * s4 - 9.0 * s5 + 2.0 * s6
    t1 = 12.0 * s3 - 30.0 * s4 + 24.0 * s5 - 6.0 * s6
    t2 = -6.0 * s3 + 18.0 * (s4 - s5) + 6.0 * s6
    S3 = 960.0 * t0 ** 2 + 1040.0 * t1 ** 2 + 1043.0 * t2 ** 2 + 80.0 * t0 * t2
    # 加性项就是 epsilon 本身 (3.456e-4 + S)，不能再平方（平方后 1.19e-7
    # 会在通量很小的贴壁带放大成 1e-4 量级）。
    e = eps
    b0, b1, b2, b3 = e + S0, e + S1, e + S2, e + S3
    if stable:
        # FP32 数值安全：分子分母同乘 m²（代数恒等）⇒ a_i → d_i·(m/b_i)²，
        # m = min(b)。小量除大量：m/b_i ≤ 1 恒不上溢（1/b_i² 形式在 s 巨大
        # 时 1/e² 可超 FP32 上限）；b_i 悬殊时该项趋零是良性（该候选权重
        # 本应≈0）；分母 Σ ≥ min(d) 恒正——argmin(b) 的候选贡献
        # d·(m/b_min)² = d·1（最小 b 可落在权重系数最小的候选上）。
        m = jnp.minimum(jnp.minimum(b0, b1), jnp.minimum(b2, b3))
        a0 = (m / b0) ** 2
        a1 = 12.0 * (m / b1) ** 2
        a2 = 18.0 * (m / b2) ** 2
        a3 = 4.0 * (m / b3) ** 2
    else:
        a0 = b1 * b1 * b2 * b2 * b3 * b3
        a1 = 12.0 * b0 * b0 * b2 * b2 * b3 * b3
        a2 = 18.0 * b0 * b0 * b1 * b1 * b3 * b3
        a3 = 4.0 * b0 * b0 * b1 * b1 * b2 * b2
    am = a0 + a1 + a2 + a3
    p = ((-3.0 * s0 + 13.0 * s1 - 23.0 * s2 + 25.0 * s3) * a0
         + (s1 - 5.0 * s2 + 13.0 * s3 + 3.0 * s4) * a1
         + (-s2 + 7.0 * s3 + 7.0 * s4 - s5) * a2
         + (3.0 * s3 + 13.0 * s4 - 5.0 * s5 + s6) * a3)
    out = p / (12.0 * am)
    return out


# ---- 面通量带（boundp1/boundp2 + boundm1/boundm2）----
_BAND_EP = 1e-6


def _band_S_right(f0, f1, f2):
    """P_right/M_lift 型（q23 候选）光顺因子：13(f0-2f1+f2)^2 + 3(f0-4f1+3f2)^2。"""
    return 13.0 * (f0 - 2.0 * f1 + f2) ** 2 + 3.0 * (f0 - 4.0 * f1 + 3.0 * f2) ** 2


def _band_S_sym(f0, f1, f2):
    """q13 候选光顺因子：13(f0-2f1+f2)^2 + 3(f0-f2)^2。"""
    return 13.0 * (f0 - 2.0 * f1 + f2) ** 2 + 3.0 * (f0 - f2) ** 2


def _band_S_lift(f0, f1, f2):
    """q03 候选光顺因子：13(f0-2f1+f2)^2 + 3(3f0-4f1+f2)^2。"""
    return 13.0 * (f0 - 2.0 * f1 + f2) ** 2 + 3.0 * (3.0 * f0 - 4.0 * f1 + f2) ** 2


def flux_band_faces(Fp, Fm, fp, fm, lo=True, hi=True,
                    p_template=(-3, 4), m_template=(-4, 3),
                    m_boundary="m", band_eps=None, stable=False):
    """按模板范围和边界宏覆盖 P/M 面值。

    模板 (ka1, kb1) 相对节点给出；P 节点为面左侧，M 节点为面右侧。
    边界带内统一取 "m" 宏，"p" 保留给需要 P 宏的场合。
    新增格式应声明自己的两个模板和宏类型。
    当前边界宏只定义到 P 的 coords=3、M 的 coords=3 及相应上界。

    band_eps: 通量单位下的 epsilon 底数（内部乘 12），None 时读模块
    常量；与主模板同理，CGNS 单块口径下需按方向除以 s²
    （见 _weno7_face_P 的说明）。
    """
    if m_boundary not in ("p", "m"):
        raise ValueError("m_boundary must be p or m")
    for template, kind in ((p_template, "p"), (m_template, m_boundary)):
        ka, kb = template
        if not (-3 <= ka <= -2 if kind == "p" else -4 <= ka <= -2):
            raise ValueError("stencil left boundary is outside the range supported by the "
                             "boundary macros")
        if not (2 <= kb <= 4 if kind == "p" else 2 <= kb <= 3):
            raise ValueError("stencil right boundary is outside the range supported by the "
                             "boundary macros")

    n = fp.shape[-1] - 2 * LAP
    if n < 6:
        raise ValueError("enabling the face-flux boundary band requires at least 6 nodes")
    e = 12.0 * (_BAND_EP if band_eps is None else band_eps)

    def reconstruct(g, base, kind, branch):
        # stencil[-ka-2] 指向 base-2；实际只取各分支用到的值。
        # 带内模板不许读鬼胞：壁面/远场的鬼层是 0（边界点由 write_faces 赋值），
        # 所以越界索引一律夹到最近的**内点**，等价于“边界点延拓”。
        def at(offset):
            idx = min(max(LAP + base + offset, LAP), LAP + n - 1)
            return g[..., idx]

        if kind == "p" and branch == "lo0":
            return at(1)
        if kind == "m" and branch == "hi1":
            return at(-1)
        if kind == "p" and branch == "hi1":
            return at(0) + 0.5 * (at(0) - at(-1))
        if kind == "m" and branch == "hi2":
            return at(0) - 0.5 * (at(0) - at(-1))

        a, b, c = at(-2), at(-1), at(0)
        d, f = at(1), at(2)
        if kind == "m":
            a, b, d, f = f, d, b, a
        s0 = _band_S_lift(c, d, f)
        s1 = _band_S_sym(b, c, d)
        s2 = _band_S_right(a, b, c)
        q0 = 2.0*c + 5.0*d - f
        q1 = -b + 5.0*c + 2.0*d
        q2 = 2.0*a - 7.0*b + 11.0*c
        if (kind == "p" and branch == "lo1"):
            return q0 / 6.0
        if kind == "m" and branch == "lo0":
            return q2 / 6.0
        if (kind == "p" and branch == "lo2") or (kind == "m" and branch == "hi3"):
            # 双候选：FP32 下 1/(e+s)² 在平坦+大 s 时溢出（1/e² 可超上限，
            # 终审 P1 实测 P 面 2/15 非有限）——stable 时同样 d_i·(m/b_i)²
            b0, b1 = e + s0, e + s1
            if stable:
                m = jnp.minimum(b0, b1)
                w0, w1 = 3.0 * (m / b0) ** 2, 6.0 * (m / b1) ** 2
            else:
                w0, w1 = 3.0 / b0**2, 6.0 / b1**2
            return (w0*q0 + w1*q1) / (6.0*(w0 + w1))
        if (kind == "p" and branch == "hi2") or (kind == "m" and branch == "lo1"):
            b1, b2 = e + s1, e + s2
            if stable:
                m = jnp.minimum(b1, b2)
                w1, w2 = 6.0 * (m / b1) ** 2, (m / b2) ** 2
            else:
                w1, w2 = 6.0 / b1**2, 1.0 / b2**2
            return (w1*q1 + w2*q2) / (6.0*(w1 + w2))
        # 完整三候选：FP32 下 (e+s)^4 在大通量模板溢出（~1e42 > 上限）、
        # 平坦模板下溢——分子分母同除 min(e+s)^4（代数等价，stable 时）。
        if stable:
            # 同 WENO7：d_i·(m/b_i)²（FP32 安全，见 _weno7_face_P）
            m = jnp.minimum(jnp.minimum(e + s0, e + s1), e + s2)
            w0 = 3.0 * (m / (e + s0)) ** 2
            w1 = 6.0 * (m / (e + s1)) ** 2
            w2 = (m / (e + s2)) ** 2
        else:
            # FP64 保持旧运算树（(e+s)**2 原式）
            w0 = 3.0 * (e + s1) ** 2 * (e + s2) ** 2
            w1 = 6.0 * (e + s0) ** 2 * (e + s2) ** 2
            w2 = (e + s0) ** 2 * (e + s1) ** 2
        return (w0*q0 + w1*q1 + w2*q2) / (6.0*(w0 + w1 + w2))

    def apply(faces, g, template, kind, node_shift):
        ka, kb = template
        for face in range(n + 1):
            upper = face - n - 1
            branch = None
            if lo and (face <= -ka if kind == "p" else face < -ka):
                branch = "lo" + str(min(face, 2 if kind == "m" else 3))
            elif hi and (upper > -kb if kind == "p" else upper >= -kb - 1):
                branch = "hi" + str(min(-upper, 3 if kind == "p" else 4))
            if branch is not None:
                faces = faces.at[..., face].set(reconstruct(g, face + node_shift, kind, branch))
        return faces

    return (apply(Fp, fp, p_template, "p", -1),
            apply(Fm, fm, m_template, m_boundary, 0))


def _face_M_from_P(face_P_fn):
    """由正通量界面函数生成镜像的负通量界面函数。"""
    def face_M(g, *args, **kwargs):
        """翻转末轴后调用 P 重构，再把界面结果翻回原方向。"""
        return jnp.flip(face_P_fn(jnp.flip(g, axis=-1), *args, **kwargs), axis=-1)
    return face_M


# WENO7 登记用的两个模板和负通量用的边界宏（make_flux_rhs 的三个参数）。
_WENO7_TEMPLATES = ((-3, 3), (-3, 3), "m")


def _rhs_from_faces(face):
    """把已求和的界面通量转换为未除网格步长的内区通量差分。"""
    return _du_from_faces(face)


# ---- 格式注册表：scheme 名 → (face_P, face_M) ----
def make_flux_rhs(face_P, face_M, p_template, m_template, m_boundary="m"):
    """注册自定义面重构时，声明 P/M 模板及 M 所用边界宏。"""
    def rhs_along_last_axis(fp, fm, h=1.0, bound=None, eps=None, band_eps=None,
                            thr=None, stable=False, nonref=(False, False)):
        """重构 P/M 面通量，按需覆盖边界带，并返回除以步长后的通量散度。

        eps/band_eps/thr: 通量单位下的主模板 epsilon、边界带 epsilon 和
        限制器阈值（已含 s² 换算）；各 face 只声明自己认识的形参
        （WENO5/WENO7 收 eps/stable；thr 现在没有登记的格式在用，留给自定义格式），
        不传即维持原常量。
        stable: FP32 用（权重归一化，见 _weno7_face_P）。
        """
        face_kwargs = {} if eps is None else {"eps": eps}
        if thr is not None:
            face_kwargs["thr"] = thr
        if stable:
            face_kwargs["stable"] = True
        Fp = face_P(fp, **face_kwargs)
        Fm = face_M(fm, **face_kwargs)
        if bound is not None and (bound[0] or bound[1]):
            band_kwargs = {} if band_eps is None else {"band_eps": band_eps}
            Fp, Fm = flux_band_faces(Fp, Fm, fp, fm,
                                     lo=bool(bound[0]), hi=bool(bound[1]),
                                     p_template=p_template, m_template=m_template,
                                     m_boundary=m_boundary, stable=stable,
                                     **band_kwargs)
        return _nonref_or_sum(Fp, Fm, h, nonref)
    return rhs_along_last_axis


# NND2 不接受分发参数（eps/stable 等）：包装成吞参函数再 flip，
# 否则 FP32 下 stable=True 经翻转包装传回原函数会 TypeError（终审 P1）
_nnd2_face_P_kw = lambda g, **_: _nnd2_face_P(g)  # noqa: E731
_nnd2_face_M = _face_M_from_P(_nnd2_face_P_kw)
# MUSCL3 同理：make_flux_rhs 在 FP32 下会传 stable=True，裸函数不收会 TypeError
_muscl3_face_P_kw = lambda g, **_: _muscl3_face_P(g)  # noqa: E731
_muscl3_face_M_kw = lambda g, **_: _muscl3_face_M(g)  # noqa: E731
_weno5_face_M = _face_M_from_P(_weno5_face_P)
_weno7_face_M = _face_M_from_P(_weno7_face_P)


# ---- MP-WENO（Balsara & Shu 2000；MP 限制器是 Suresh & Huynh 1997 的） ----
# 限制器把 WENO 重构值夹进 [v^min, v^max]：v^min = max[min(v_j, v_{j+1}, v^MD), min(v_j, v^UL, v^LC)]，
# v^max 取对应的 max/min（Balsara–Shu 式 3.10–3.12；Suresh–Huynh 式 2.24–2.26）。
# 参数取 Suresh–Huynh 附录清单里配三阶 RK 的那一组：α = 4、β = 4（v^LC 的系数是 β/3 = 4/3），
# 曲率量取 d^M4（d_{j+1}/d_j 超出 [1/4, 4] 时不放大区间）。
_MP_ALPHA = 4.0
_MP_BETA = 4.0


def minmod4(w, x, y, z):
    """四参数 minmod（Suresh–Huynh 式 2.6b、附录的 DM4）：
    ½(sgn w + sgn x)·½(sgn w + sgn y)·½(sgn w + sgn z)·min(|w|, |x|, |y|, |z|)。

    四个同号时取绝对值最小的那个，任意两个异号时为 0；有一个是 0 时结果也是 0（min 里含 0）。
    """
    sign = (0.125 * (jnp.sign(w) + jnp.sign(x)) * (jnp.sign(w) + jnp.sign(y))
            * (jnp.sign(w) + jnp.sign(z)))
    return sign * jnp.minimum(jnp.minimum(jnp.abs(w), jnp.abs(x)),
                              jnp.minimum(jnp.abs(y), jnp.abs(z)))


def _mp_limit(value, vm2, vm1, v0, vp1, vp2):
    """MP 限制器：把 ``value`` 夹进 [v^min, v^max]（Balsara–Shu 式 3.5–3.12）。

    vm2..vp2 是 v_{j−2}..v_{j+2}，j 是面左邻 cell；``value`` 是未限制的重构值（WENO）。
    光滑区里 ``value`` 落在区间内，限制器不改它，极值不被削平；单调数据下区间退到
    相邻两点之间，面值不产生新极值。全程只有 minmod 和 median，没有除法。
    """
    dm1 = vm2 - 2.0 * vm1 + v0                      # d_{j−1}
    dj = vm1 - 2.0 * v0 + vp1                       # d_j
    djp1 = v0 - 2.0 * vp1 + vp2                     # d_{j+1}
    d_ph = minmod4(4.0 * dj - djp1, 4.0 * djp1 - dj, dj, djp1)     # d^M4_{j+1/2}
    d_mh = minmod4(4.0 * dj - dm1, 4.0 * dm1 - dj, dj, dm1)        # d^M4_{j−1/2}
    vul = v0 + _MP_ALPHA * (v0 - vm1)
    vmd = 0.5 * (v0 + vp1) - 0.5 * d_ph
    vlc = v0 + 0.5 * (v0 - vm1) + (_MP_BETA / 3.0) * d_mh
    vmin = jnp.maximum(jnp.minimum(jnp.minimum(v0, vp1), vmd),
                       jnp.minimum(jnp.minimum(v0, vul), vlc))
    vmax = jnp.minimum(jnp.maximum(jnp.maximum(v0, vp1), vmd),
                       jnp.maximum(jnp.maximum(v0, vul), vlc))
    # median(面值, v^min, v^max)：直接按上下界夹取。实数下与
    # ``value + minmod2(vmin − value, vmax − value)`` 相同，但那个写法在 FP32 下对有限的大候选
    # 会抵消成区间外的值。非有限的
    # 候选照原样露出，不被夹掉。
    return jnp.where(jnp.isfinite(value), jnp.clip(value, vmin, vmax), value)


def _mpweno5_face_P(g, eps=None, stable=False):
    """MP-WENO5：五点 WENO5 的重构值再过 MP 限制器。"""
    value = _weno5_face_P(g, eps=eps, stable=stable)
    vm2, vm1, v0, vp1, vp2 = _slice8(g, -2)[:5]
    return _mp_limit(value, vm2, vm1, v0, vp1, vp2)


def _mpweno7_face_P(g, eps=None, stable=False):
    """MP-WENO7：七点 WENO7 的重构值再过 MP 限制器（限制器只用到中间五点）。"""
    value = _weno7_face_P(g, eps=eps, stable=stable)
    vm2, vm1, v0, vp1, vp2 = _slice8(g, -2)[:5]
    return _mp_limit(value, vm2, vm1, v0, vp1, vp2)


_mpweno5_face_M = _face_M_from_P(_mpweno5_face_P)
_mpweno7_face_M = _face_M_from_P(_mpweno7_face_P)

SOLVE_SCHEMES = {
    "NND2": make_flux_rhs(_nnd2_face_P_kw,
                          _nnd2_face_M, (-2, 2), (-2, 2)),
    # MUSCL3 是三阶格式（模板实际用到 off -1..1 / 0..2），边界带声明用 (-2, 2)，
    # 带内公式按 NND2 同一档取。
    "MUSCL3": make_flux_rhs(_muscl3_face_P_kw, _muscl3_face_M_kw, (-2, 2), (-2, 2)),
    "WENO5": make_flux_rhs(_weno5_face_P, _weno5_face_M, (-2, 2), (-2, 2)),
    "WENO7": make_flux_rhs(_weno7_face_P, _weno7_face_M, *_WENO7_TEMPLATES),
    "MPWENO5": make_flux_rhs(_mpweno5_face_P, _mpweno5_face_M, (-2, 2), (-2, 2)),
    "MPWENO7": make_flux_rhs(_mpweno7_face_P, _mpweno7_face_M, *_WENO7_TEMPLATES),
}


# ============================ 三段式混合差分（V1.1 第 1 步） ==============================
# Dang, Liu, Guo, Duan, Li, Phys. Fluids 34, 126106 (2022) 式 (41)–(43)：面按改进 Jameson
# 压力梯度传感器在 UP7 / WENO7 / WENO5 三档间逐面切换。由 ``solver._rhs_along_axis`` 的混合
# 分支调用（格式名见 HYBRID_SCHEME），阈值来自 ``numerics.theta``。
# 传感器只在内区节点上算（星形模板只读到面鬼层）；面外侧那个节点的 θ 由 ``theta_with_ghost_layer``
# 延拓，或在多块里由阶段层沿接口换邻块内区节点的 θ（``kernels._plain_kernels``）。
#: 混合格式在 input.json（``numerics.scheme``）和命令行（``--scheme``）里的名字
HYBRID_SCHEME = "hybrid-up7w7w5JAM"
HYBRID_THETA1 = 0.02
HYBRID_THETA2 = 0.1
#: 没给 ``numerics.theta`` 时用的两个阈值（论文给的 0.02 / 0.1）
HYBRID_THETAS = (HYBRID_THETA1, HYBRID_THETA2)


def _jameson_phi(p, axis, start, stop):
    """p 的 axis 轴上、全局索引 start..stop-1 处的 φ（式 42）：三点归一化压力二阶差。

    分母非正（无效模板）时记 0。
    """
    index = axis % p.ndim

    def window(a, b):
        return p[(slice(None),) * index + (slice(a, b),)]

    pm, p0, pp = window(start - 1, stop - 1), window(start, stop), window(start + 1, stop + 1)
    num = jnp.abs(-pm + 2.0 * p0 - pp)
    den = pm + 2.0 * p0 + pp
    valid = den > 0.0
    return jnp.where(valid, num / jnp.where(valid, den, 1.0), 0.0)


_SIDE_AXIS = {"k": 0, "j": 1, "i": 2}      # 面名（"i-"、"j+" …）→ 数组轴


def extend_face_pressure(p, sides):
    """把 ``sides`` 里那些面外侧的第一层鬼层压力换成该面最近内点层的压力（边界点延拓）。

    壁面、远场和保持型出口的鬼层是全零状态（压力为 0），直接读会让紧挨边界的那一层内点
    算出虚假的压力跳变；这里按边界类型延拓，不看数值。周期面、接口面和入口面（剖面写进鬼层）不在 ``sides`` 里。
    """
    for side in sides:
        axis = _SIDE_AXIS[side[0]]
        n = p.shape[axis] - 2 * LAP
        moved = jnp.moveaxis(p, axis, -1)
        if side.endswith("-"):
            moved = moved.at[..., LAP - 1].set(moved[..., LAP])
        else:
            moved = moved.at[..., LAP + n].set(moved[..., LAP + n - 1])
        p = jnp.moveaxis(moved, -1, axis)
    return p


def jameson_theta(p):
    """内区节点上的改进 Jameson 传感器 θ = φ_i + φ_j + φ_k（式 42–43）。

    p: (nk+2*LAP, nj+2*LAP, ni+2*LAP) 物理压力。返回 (nk, nj, ni)。

    只读星形邻域（各轴 ±1）：内区节点的邻居是内区或**面**鬼层，不会读到棱和角
    。面外侧的鬼节点不在这里算：
    由 :func:`theta_with_ghost_layer` 延拓，或由阶段层沿接口换邻块内区节点的 θ。
    """
    nk, nj, ni = (size - 2 * LAP for size in p.shape)
    k_inner, j_inner, i_inner = (slice(LAP, LAP + n) for n in (nk, nj, ni))
    return (_jameson_phi(p, -1, LAP, LAP + ni)[k_inner, j_inner, :]
            + _jameson_phi(p, -2, LAP, LAP + nj)[k_inner, :, i_inner]
            + _jameson_phi(p, -3, LAP, LAP + nk)[:, j_inner, i_inner])


def theta_with_ghost_layer(theta, axis, periodic=False):
    """沿 axis 在内区 θ 的两侧各补一层节点，返回该轴长度 n+2 的数组。

    物理边界面取最近的内点（边界点延拓），周期面取对侧的内点。面外侧节点的 θ 不读
    鬼层压力，所以壁面、远场和保持型出口的零鬼层不会制造虚假的压力跳变。
    """
    moved = jnp.moveaxis(theta, axis, -1)
    low, high = ((moved[..., -1:], moved[..., :1]) if periodic
                 else (moved[..., :1], moved[..., -1:]))
    return jnp.moveaxis(jnp.concatenate([low, moved, high], axis=-1), -1, axis)


def hybrid_face_tiers(theta, theta1=HYBRID_THETA1, theta2=HYBRID_THETA2):
    """面档位：0 = UP7、1 = WENO7、2 = WENO5。

    theta: (..., n+2) 面两侧节点的 θ，第 m 个是面 m-1 与面 m 之间的那个节点。
    取面两侧节点 θ 的较大者（一个面只选一次档位，P/M 面值和两侧差分共用这一份）；
    按论文字面的不等号：θ ≤ θ1 → 0，θ1 < θ < θ2 → 1，θ ≥ θ2 → 2。
    θ1 = θ2 时等号归 UP7：θ ≤ θ1 用 UP7，θ > θ1 用 WENO5。
    """
    t = jnp.maximum(theta[..., :-1], theta[..., 1:])
    return jnp.where(t <= theta1, 0, jnp.where(t < theta2, 1, 2))


def hybrid_rhs_along_last_axis(fp, fm, theta_nodes, h=1.0, bound=None, eps5=None, eps7=None,
                               band_eps=None, stable=False, nonref=(False, False),
                               theta1=HYBRID_THETA1, theta2=HYBRID_THETA2):
    """三段式混合差分的面核：按面档位在 UP7 / WENO7 / WENO5 之间硬切换。

    fp/fm: (nk+2*LAP, nj+2*LAP, n+2*LAP) 已填好鬼胞的正/负分裂通量；
    theta_nodes: (nk, nj, n+2) 面两侧节点的 θ，横向取内区（见 :func:`jameson_theta`、
    :func:`theta_with_ghost_layer`；多块里由阶段层沿接口换邻块的 θ）。
    eps5/eps7: 通量单位下 WENO5、WENO7 主模板的 epsilon（None 读模块常量；各自按
    s² 换算，见 ``solver._rhs_along_axis``）；band_eps 同 :func:`flux_band_faces`。
    bound: 沿用现有的单侧边界带，模板取 WENO7 的 (-3, 3)。
    返回 (nk+2*LAP, nj+2*LAP, n)：内区的通量散度（已除以 h）。
    """
    tiers = hybrid_face_tiers(theta_nodes, theta1, theta2)
    # 横向只在内区取档位；鬼行不参与差分（内区 du 由调用方切出），补 0 只为与面数组广播
    tiers = jnp.pad(tiers, [(LAP, LAP), (LAP, LAP), (0, 0)])
    w5 = {} if eps5 is None else {"eps": eps5}
    w7 = {} if eps7 is None else {"eps": eps7}
    if stable:
        w5["stable"] = w7["stable"] = True
    Fp = jnp.where(tiers == 0, _face_flux_along_last_axis(fp, UP7_P_COEFFS, UP7_P_OFF_LO),
                   jnp.where(tiers == 1, _weno7_face_P(fp, **w7), _weno5_face_P(fp, **w5)))
    Fm = jnp.where(tiers == 0, _face_flux_along_last_axis(fm, UP7_M_COEFFS, UP7_M_OFF_LO),
                   jnp.where(tiers == 1, _weno7_face_M(fm, **w7), _weno5_face_M(fm, **w5)))
    if bound is not None and (bound[0] or bound[1]):
        p_template, m_template, m_boundary = _WENO7_TEMPLATES
        Fp, Fm = flux_band_faces(Fp, Fm, fp, fm, lo=bool(bound[0]), hi=bool(bound[1]),
                                 p_template=p_template, m_template=m_template,
                                 m_boundary=m_boundary, band_eps=band_eps, stable=stable)
    return _nonref_or_sum(Fp, Fm, h, nonref)
