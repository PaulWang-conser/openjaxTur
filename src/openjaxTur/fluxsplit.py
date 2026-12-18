"""一维黎曼解与通量分裂：Steger–Warming 分裂 + 六个近似黎曼解。

本模块只做**逐点**运算：所有函数收界面左右两侧的原始量，返回界面通量，不读沿数组轴
的模板，所以整条链在 GPU 上向量化（条件分支一律 ``jnp.where``，不出现 Python ``if``；
除法和开方都先把底数抬起来，不产生 NaN/Inf）。

原始量约定::

    Q = (rho, u_n, u_t1, u_t2, p)

``u_n`` 是**面法向**速度，``u_t1``/``u_t2`` 是两个切向速度。数组形状 ``(5, ...)``，
求解方向是最后一轴；返回的通量同样是 ``(5, ...)``::

    F = (rho*u_n, rho*u_n^2+p, rho*u_n*u_t1, rho*u_n*u_t2, u_n*(rho*E+p))

投影到面法向坐标系、算完再旋回物理坐标由调用方做，本模块只认一维的
``(u_n, u_t1, u_t2)``。

**三处实现细节**：

1. **Roe 的波强度按标准式**：``d(rho*v) - v~*d(rho)``（乘不是除）；按 Toro 的标准特征分解写，
   ``v~ = 0`` 时仍是有限值。
2. **HLLC 右星区第 4 分量用 ``u_t2``**（即 ``w``），与左星区的切向分量一致。
3. **AUSMPW 的两个压力函数** ``plpl`` 与 ``plpr`` 都取 ``min(pl/pr, pr/pl)``，
   两者相同；AUSMPW 论文里那两个压力权重函数是不同的。
"""

import jax.numpy as jnp

# 分母/开方底数的最小值。FP32 的最小正规数是 1.2e-38，1e-30 在两种精度下都可用。
_TINY = 1e-30


# ============================ 数值保护 ==============================

def _guard(den, floor=_TINY):
    """把 ``|den|`` 抬到 ``floor`` 以上（保持符号），保证它当分母时不为零。

    只用来做分母：返回值恒非零，所以 ``num / _guard(den)`` 不会产生 Inf/NaN。
    """
    mag = jnp.maximum(jnp.abs(den), floor)
    return jnp.where(den < 0.0, -mag, mag)


def _safe_div(num, den, floor=_TINY, fallback=0.0):
    """``|den| < floor`` 时返回 ``fallback``，其余走普通除法。

    与 ``jnp.where(ok, num/den, fallback)`` 的区别是这里连 ``num/den`` 那一支都不产生
    Inf：分母先过 :func:`_guard`。用在波速差、激波速度这类可能退化的地方。
    """
    ok = jnp.abs(den) >= floor
    return jnp.where(ok, num / _guard(den, floor), fallback)


def _safe_sqrt(x, floor=0.0):
    """``sqrt(max(x, floor))``：负底数（舍入误差造成的）按 ``floor`` 处理，不出 NaN。

    ``floor`` 缺省 0（纯保护负底数）；传正数时兼作下界，避免 ``sqrt(0)`` 参与后面的除法。
    """
    return jnp.sqrt(jnp.maximum(x, floor))


def _sound_speed(d, p, gamma):
    """声速 ``sqrt(gamma*p/rho)``；密度抬底数、压力截到非负。"""
    return jnp.sqrt(gamma * jnp.maximum(p, 0.0) / jnp.maximum(d, _TINY))


def _cons_flux(Q, gamma):
    """原始量 ``Q`` -> ``(守恒量 U, 物理通量 F)``。

    ``U = (rho, rho*u_n, rho*u_t1, rho*u_t2, rho*E)``，
    ``rho*E = p/(gamma-1) + 0.5*rho*|V|^2``；``F`` 见模块说明。
    """
    d, un, ut1, ut2, p = Q
    vv2 = un * un + ut1 * ut1 + ut2 * ut2
    E = p / (gamma - 1.0) + 0.5 * d * vv2
    U = jnp.stack([d, d * un, d * ut1, d * ut2, E])
    F = jnp.stack([d * un, d * un * un + p, d * un * ut1, d * un * ut2,
                   un * (E + p)])
    return U, F


# ==================== Steger–Warming 通量分裂 =======================

def split_thermo(cons, gamma):
    """从守恒量恢复速度、总能、动能和、压力和声速（通量分裂与状态检查共用）。

    返回 ``(d, u, v, w, E, vv2, p, cc)``：密度、三个速度、总能、动能和
    ``u*u + v*v + w*w``、压力 ``(gamma-1)*d*(E - 0.5*vv2)``、声速。

    状态检查（``ana.invalid_point``）也用它：检查核的就是求解器实际要算的那一份，
    求值顺序必须一样——FP32 下归约平方和与 ``u*u + v*v + w*w`` 的舍入差足以改变
    压力的符号。全零状态（平板物理边界的鬼层）：
    除以 1，通量为零。
    """
    d, rhou, rhov, rhow, rhoE = cons
    empty = (d == 0.0) & (rhou == 0.0) & (rhov == 0.0) & (rhow == 0.0) & (rhoE == 0.0)
    safe_d = jnp.where(empty, 1.0, d)
    u = rhou / safe_d
    v = rhov / safe_d
    w = rhow / safe_d
    E = rhoE / safe_d
    vv2 = u * u + v * v + w * w
    p = (gamma - 1.0) * d * (E - 0.5 * vv2)
    cc = jnp.sqrt(gamma * p / safe_d)
    return d, u, v, w, E, vv2, p, cc


def steger_warming(cons, gamma, epsl_sw=0.0, axis=0, metric=None):
    """Steger–Warming 通量分裂。

    cons: (5, nz+2L, ny+2L, nx+2L) 守恒量，空间数组轴为 (k,j,i)；
    axis: 0=i(xi), 1=j(eta), 2=k(zeta)，x/y/z 是物理速度和度量分量。
    返回 (fp, fm)，各 (5, ...)，格心处的分裂通量（鬼胞为任意值，调用方负责
    分裂后的鬼胞填充）。

    metric: None -> 直角坐标下沿 axis 的单位向量（ss=1）；
            或 (A1, A2, A3) 三元组（该方向的**余子式场**）。此时 ``ss = |A|`` 进入
            E1/E2/E3，等于把**面面积**装进分裂通量：``E1 = A1u+A2v+A3w``、
            ``fp = tmp0(C1*E1P + E2P + E3P)`` 都带 ss，所以面通量是
            "面积 x 单位法向通量"。漏这一步则 du 会小 ss 倍。

    ``metric`` 三元组必须非零向量（``ss > 0``）：分裂里的 ``1/ss`` 没有另加保护。
    直角坐标的 ``metric=None`` 分支不受影响。
    """
    d, u, v, w, E, vv2, p, cc = split_thermo(cons, gamma)

    if metric is None:
        if axis == 0:
            A1, A2, A3 = 1.0, 0.0, 0.0
        elif axis == 1:
            A1, A2, A3 = 0.0, 1.0, 0.0
        else:
            A1, A2, A3 = 0.0, 0.0, 1.0
    else:
        A1, A2, A3 = metric

    ss = jnp.sqrt(A1 * A1 + A2 * A2 + A3 * A3)
    E1 = A1 * u + A2 * v + A3 * w
    E2 = E1 - cc * ss
    E3 = E1 + cc * ss
    ss_inv = 1.0 / ss
    A1m, A2m, A3m = A1 * ss_inv, A2 * ss_inv, A3 * ss_inv

    eps2 = epsl_sw * epsl_sw
    E1P = 0.5 * (E1 + jnp.sqrt(E1 * E1 + eps2))
    E2P = 0.5 * (E2 + jnp.sqrt(E2 * E2 + eps2))
    E3P = 0.5 * (E3 + jnp.sqrt(E3 * E3 + eps2))
    E1M = E1 - E1P
    E2M = E2 - E2P
    E3M = E3 - E3P

    uc1 = u - cc * A1m
    uc2 = u + cc * A1m
    vc1 = v - cc * A2m
    vc2 = v + cc * A2m
    wc1 = w - cc * A3m
    wc2 = w + cc * A3m
    vvc1 = 0.5 * (uc1 * uc1 + vc1 * vc1 + wc1 * wc1)
    vvc2 = 0.5 * (uc2 * uc2 + vc2 * vc2 + wc2 * wc2)
    vvm = (gamma - 1.0) * vv2
    W2 = (3.0 - gamma) / (2.0 * (gamma - 1.0)) * cc * cc
    C1 = 2.0 * (gamma - 1.0)
    tmp0 = 1.0 / (2.0 * gamma)
    tmp0 = d * tmp0

    fp = jnp.stack([
        tmp0 * (C1 * E1P + E2P + E3P),
        tmp0 * (C1 * E1P * u + E2P * uc1 + E3P * uc2),
        tmp0 * (C1 * E1P * v + E2P * vc1 + E3P * vc2),
        tmp0 * (C1 * E1P * w + E2P * wc1 + E3P * wc2),
        tmp0 * (E1P * vvm + E2P * vvc1 + E3P * vvc2 + W2 * (E2P + E3P)),
    ])
    fm = jnp.stack([
        tmp0 * (C1 * E1M + E2M + E3M),
        tmp0 * (C1 * E1M * u + E2M * uc1 + E3M * uc2),
        tmp0 * (C1 * E1M * v + E2M * vc1 + E3M * vc2),
        tmp0 * (C1 * E1M * w + E2M * wc1 + E3M * wc2),
        tmp0 * (E1M * vvm + E2M * vvc1 + E3M * vvc2 + W2 * (E2M + E3M)),
    ])
    return fp, fm


# ====================== 近似黎曼解（六个） ==========================
#
# 接口统一：``f(QL, QR, gamma) -> F``，QL/QR/F 都是 ``(5, ...)``，最后一轴是求解方向。
# 全部逐点运算，没有沿数组轴的模板；分支一律 jnp.where。

#: Harten 熵修正的阈值
ROE_DELTA = 0.1


def _hll_waves(QL, QR, gamma):
    """HLL/HLLC 共用的波速估计：PVRS 压力 + Einfeldt 型声速修正。

    返回 ``(Sl, Sr, Fl, Fr)``。p* 的估计用 PVRS 式，负值截到 0；
    Sl/Sr 用 q 因子版本。
    """
    dl, ul, vl, wl, pl = QL
    dr, ur, vr, wr, pr = QR
    al = _sound_speed(dl, pl, gamma)
    ar = _sound_speed(dr, pr, gamma)
    _, Fl = _cons_flux(QL, gamma)
    _, Fr = _cons_flux(QR, gamma)
    p_pvrs = 0.5 * (pl + pr) - (ur - ul) * (dl + dr) * (al + ar) * 0.125
    p_star = jnp.maximum(p_pvrs, 0.0)
    c = (gamma + 1.0) / (2.0 * gamma)
    qql = jnp.where(p_star <= pl, 1.0, _safe_sqrt(1.0 + c * (p_star / _guard(pl) - 1.0), 1.0))
    qqr = jnp.where(p_star <= pr, 1.0, _safe_sqrt(1.0 + c * (p_star / _guard(pr) - 1.0), 1.0))
    Sl = ul - al * qql
    Sr = ur + ar * qqr
    return Sl, Sr, Fl, Fr


def hll(QL, QR, gamma=1.4):
    """HLL 近似黎曼解。

    ``Sl >= 0`` 取左通量，``Sr <= 0`` 取右通量，中间用两波平均。
    """
    Sl, Sr, Fl, Fr = _hll_waves(QL, QR, gamma)
    UL, _ = _cons_flux(QL, gamma)
    UR, _ = _cons_flux(QR, gamma)
    F_hll = ((Sr * Fl - Sl * Fr + Sl * Sr * (UR - UL))
             / _guard(Sr - Sl))
    return jnp.where(Sl >= 0.0, Fl, jnp.where(Sr <= 0.0, Fr, F_hll))


def hllc(QL, QR, gamma=1.4):
    """HLLC（Toro 书第二类写法）。

    ``S*`` 由质量和动量守恒解出；星区能量用 Toro 式 (10.39)
    ``E*_K = E_K + (S*-u_K)(S* + p_K/(rho_K(S_K-u_K)))``。
    """
    Sl, Sr, Fl, Fr = _hll_waves(QL, QR, gamma)
    UL, _ = _cons_flux(QL, gamma)
    UR, _ = _cons_flux(QR, gamma)
    dl, ul, vl, wl, pl = QL
    dr, ur, vr, wr, pr = QR

    # S*：质量与动量守恒。分母在两侧状态相同时为 -rho*a*(qql+qqr)，不为 0。
    num = pr - pl + dl * ul * (Sl - ul) - dr * ur * (Sr - ur)
    den = dl * (Sl - ul) - dr * (Sr - ur)
    S_star = _safe_div(num, den, fallback=0.5 * (ul + ur))

    def star_state(d, u, v, w, p, U, F, S):
        """一侧的星区状态与星区通量 ``F* = F + S(U* - U)``。"""
        rho_star = d * (S - u) / _guard(S - S_star)
        E_star = U[4] / _guard(d) + (S_star - u) * (S_star + p / _guard(d * (S - u)))
        U_star = jnp.stack([rho_star, rho_star * S_star, rho_star * v,
                            rho_star * w, rho_star * E_star])
        return F + S * (U_star - U)

    F_starl = star_state(dl, ul, vl, wl, pl, UL, Fl, Sl)
    F_starr = star_state(dr, ur, vr, wr, pr, UR, Fr, Sr)
    return jnp.where(Sl >= 0.0, Fl,
                     jnp.where(Sr <= 0.0, Fr,
                               jnp.where(S_star >= 0.0, F_starl, F_starr)))


def roe(QL, QR, gamma=1.4):
    """Roe 近似黎曼解（**五波**标准特征分解 + Harten 熵修正）。

    Roe 分解是 5 个波：``lam1 = u~-a~``、``lam2 = lam3 = lam4 = u~``、``lam5 = u~+a~``，
    其中 ``lam2`` 是熵波、``lam3``/``lam4`` 是**两个切向剪切波**。少写剪切波等于
    把横向速度跳变的耗散整个丢掉，有剪切的流动会算错。

    **波强度按 Toro 的标准式写**：``d(rho*v) - v~*d(rho)``（乘而不是除），
    ``v~ = 0`` 时仍然是有限值。

    波强度（``dQ = Q_R - Q_L``，``a~ = Roe 平均声速``）::

        a1 = (dp - rho~*a~*du) / (2*a~^2)
        a2 = drho - dp/a~^2
        a3 = d(rho*v) - v~*drho
        a4 = d(rho*w) - w~*drho
        a5 = (dp + rho~*a~*du) / (2*a~^2)

    特征向量::

        K1 = (1, u~-a~, v~, w~, H~-u~*a~)
        K2 = (1, u~,    v~, w~, (u~^2+v~^2+w~^2)/2)
        K3 = (0, 0,     1,  0,  v~)
        K4 = (0, 0,     0,  1,  w~)
        K5 = (1, u~+a~, v~, w~, H~+u~*a~)

    通量 ``F = 0.5*(FL+FR) - 0.5*sum_k lam_k*a_k*K_k``。
    """
    dl, ul, vl, wl, pl = QL
    dr, ur, vr, wr, pr = QR
    _, Fl = _cons_flux(QL, gamma)
    _, Fr = _cons_flux(QR, gamma)

    # 总焓 H = gamma*p/((gamma-1)*rho) + |V|^2/2
    hl = gamma * pl / ((gamma - 1.0) * _guard(dl)) + 0.5 * (ul * ul + vl * vl + wl * wl)
    hr = gamma * pr / ((gamma - 1.0) * _guard(dr)) + 0.5 * (ur * ur + vr * vr + wr * wr)

    # Roe 平均：sq = sqrt(rho_R/rho_L)，权重 (1, sq)/(1+sq)
    sq = _safe_sqrt(dr / _guard(dl), _TINY)
    wsum = 1.0 + sq
    au = (ul + sq * ur) / wsum
    av = (vl + sq * vr) / wsum
    aw = (wl + sq * wr) / wsum
    ah = (hl + sq * hr) / wsum
    aa = _safe_sqrt((gamma - 1.0) * (ah - 0.5 * (au * au + av * av + aw * aw)), _TINY)
    # 密度平均 rho~ = sqrt(rho_L*rho_R)（与上式的 sq 权重等价）
    ad = _safe_sqrt(dl * dr, _TINY)

    # 特征值 + Harten 熵修正
    d2 = 2.0 * ROE_DELTA

    def harten(lam):
        """``lam < delt`` 时换成 ``(lam^2+delt^2)/(2*delt)``（Harten 熵修正）。"""
        return jnp.where(lam < ROE_DELTA, (lam * lam + ROE_DELTA * ROE_DELTA) / d2, lam)

    lam1 = harten(jnp.abs(au - aa))
    lam234 = harten(jnp.abs(au))
    lam5 = harten(jnp.abs(au + aa))

    # 波强度（五个）
    dp = pr - pl
    drho = dr - dl
    du = ur - ul
    a2sq = _guard(2.0 * aa * aa)
    a1 = (dp - ad * aa * du) / a2sq
    a2 = drho - dp / _guard(aa * aa)
    a3 = (dr * vr - dl * vl) - av * drho
    a4 = (dr * wr - dl * wl) - aw * drho
    a5 = (dp + ad * aa * du) / a2sq

    ke = 0.5 * (au * au + av * av + aw * aw)
    one = jnp.ones_like(a1)
    zero = jnp.zeros_like(a1)
    K1 = jnp.stack([one, au - aa, av, aw, ah - au * aa])
    K2 = jnp.stack([one, au, av, aw, ke])
    K3 = jnp.stack([zero, zero, one, zero, av])
    K4 = jnp.stack([zero, zero, zero, one, aw])
    K5 = jnp.stack([one, au + aa, av, aw, ah + au * aa])

    diss = ((lam1 * a1) * K1 + (lam234 * a2) * K2 + (lam234 * a3) * K3
            + (lam234 * a4) * K4 + (lam5 * a5) * K5)
    return 0.5 * (Fl + Fr) - 0.5 * diss


def van_leer(QL, QR, gamma=1.4):
    """Van Leer 通量矢量分裂。

    按当地马赫数 ``M = u/a`` 分三段：``M >= 1`` 全通量、``|M| < 1`` 多项式、
    ``M <= -1`` 零；条件分支一律 ``jnp.where``。

    ``split_flux`` 里的 ``if positive`` 是**编译期常量**（调用处写死 True/False），
    JAX trace 时展开，不产生运行期分支。
    """
    dl, ul, vl, wl, pl = QL
    dr, ur, vr, wr, pr = QR
    al = _sound_speed(dl, pl, gamma)
    ar = _sound_speed(dr, pr, gamma)
    Ml = ul / _guard(al)
    Mr = ur / _guard(ar)

    def full_flux(d, u, v, w, p):
        """``M >= 1`` 时的完整物理通量。"""
        E = p / (gamma - 1.0) + 0.5 * d * (u * u + v * v + w * w)
        return jnp.stack([d * u, d * u * u + p, d * u * v, d * u * w, u * (E + p)])

    def split_flux(d, u, v, w, a, M, positive):
        """``|M| < 1`` 的 Van Leer 多项式分裂（``positive`` 选正/负支）。"""
        if positive:
            mp = 0.25 * (1.0 + M) * (1.0 + M)
            tmp0 = d * a * mp
            um = (gamma - 1.0) * u + 2.0 * a
        else:
            mp = -0.25 * (M - 1.0) * (M - 1.0)
            tmp0 = d * a * mp
            um = (gamma - 1.0) * u - 2.0 * a
        return jnp.stack([tmp0,
                          tmp0 * um / gamma,
                          tmp0 * v,
                          tmp0 * w,
                          tmp0 * (um * um * 0.5 / (gamma * gamma - 1.0)
                                  + 0.5 * (v * v + w * w))])

    zero = jnp.zeros_like(jnp.stack([dl, ul, vl, wl, pl]))
    fp = jnp.where(Ml >= 1.0, full_flux(dl, ul, vl, wl, pl),
                   jnp.where(Ml <= -1.0, zero,
                             split_flux(dl, ul, vl, wl, al, Ml, True)))
    fm = jnp.where(Mr >= 1.0, zero,
                   jnp.where(Mr <= -1.0, full_flux(dr, ur, vr, wr, pr),
                             split_flux(dr, ur, vr, wr, ar, Mr, False)))
    return fp + fm


def _ausm_split(M):
    """AUSM 族的两个多项式：四阶质量分裂 ``M+-`` 与五阶压力分裂 ``P+-``。

    返回 ``(Mp4, Mm4, Pp5, Pm5)``。超音速段为 ``0.5*(M+|M|)/M``，``|M| >= 1``
    时不会 0/0（``M != 0``），这里用 ``_guard`` 兜底。
    """
    sub = jnp.abs(M) < 1.0
    mp4_sub = 0.25 * (M + 1.0) * (M + 1.0) + 0.125 * (M * M - 1.0) * (M * M - 1.0)
    mm4_sub = -0.25 * (M - 1.0) * (M - 1.0) - 0.125 * (M * M - 1.0) * (M * M - 1.0)
    pp5_sub = (0.25 * (M + 1.0) * (M + 1.0) * (2.0 - M)
               + 3.0 * M * (M * M - 1.0) * (M * M - 1.0) / 16.0)
    pm5_sub = (0.25 * (M - 1.0) * (M - 1.0) * (2.0 + M)
               - 3.0 * M * (M * M - 1.0) * (M * M - 1.0) / 16.0)
    Ms = _guard(M)
    Mp4 = jnp.where(sub, mp4_sub, 0.5 * (M + jnp.abs(M)))
    Mm4 = jnp.where(sub, mm4_sub, 0.5 * (M - jnp.abs(M)))
    Pp5 = jnp.where(sub, pp5_sub, 0.5 * (M + jnp.abs(M)) / Ms)
    Pm5 = jnp.where(sub, pm5_sub, 0.5 * (M - jnp.abs(M)) / Ms)
    return Mp4, Mm4, Pp5, Pm5


def ausm(QL, QR, gamma=1.4):
    """AUSM+。

    界面马赫数 ``M = M+_4(M_L) + M-_4(M_R)``，质量通量 ``m = rho_up*a*M``，
    压力 ``p = p_L*P+_5(M_L) + p_R*P-_5(M_R)``；对流项按 ``M`` 的符号迎风。
    """
    dl, ul, vl, wl, pl = QL
    dr, ur, vr, wr, pr = QR
    al = _sound_speed(dl, pl, gamma)
    ar = _sound_speed(dr, pr, gamma)
    hl = gamma * pl / ((gamma - 1.0) * _guard(dl)) + 0.5 * (ul * ul + vl * vl + wl * wl)
    hr = gamma * pr / ((gamma - 1.0) * _guard(dr)) + 0.5 * (ur * ur + vr * vr + wr * wr)
    a = 0.5 * (al + ar)
    Ml = ul / _guard(a)
    Mr = ur / _guard(a)
    Mp4, _, Pp5, _ = _ausm_split(Ml)
    _, Mm4, _, Pm5 = _ausm_split(Mr)
    M = Mp4 + Mm4
    p = pl * Pp5 + pr * Pm5
    # 迎风：M >= 0 取左侧 (rho, u, v, w, H)，否则取右侧
    up = M >= 0.0
    mflux = a * M * jnp.where(up, dl, dr)
    psi = jnp.stack([jnp.ones_like(M),
                     jnp.where(up, ul, ur),
                     jnp.where(up, vl, vr),
                     jnp.where(up, wl, wr),
                     jnp.where(up, hl, hr)])
    F = mflux * psi
    return F.at[1].add(p)


def ausmpw(QL, QR, gamma=1.4):
    """AUSMPW。

    ``plpl`` 与 ``plpr`` 都取 ``min(pl/pr, pr/pl)``，两者相同；AUSMPW 原文的
    两个压力权重函数是不同的，这里保持两者相同的写法。
    """
    dl, ul, vl, wl, pl = QL
    dr, ur, vr, wr, pr = QR
    al = _sound_speed(dl, pl, gamma)
    ar = _sound_speed(dr, pr, gamma)
    hl = gamma * pl / ((gamma - 1.0) * _guard(dl)) + 0.5 * (ul * ul + vl * vl + wl * wl)
    hr = gamma * pr / ((gamma - 1.0) * _guard(dr)) + 0.5 * (ur * ur + vr * vr + wr * wr)
    a = 0.5 * (al + ar)
    Ml = ul / _guard(a)
    Mr = ur / _guard(a)

    ratio = jnp.minimum(pl / _guard(pr), pr / _guard(pl))
    wpl = 1.0 - ratio ** 3
    plpl = jnp.where((ratio >= 0.75) & (ratio < 1.0), 4.0 * ratio - 3.0, 0.0)

    Mp4l, Mm4l, Pp5, _ = _ausm_split(Ml)
    Mp4r, Mm4r, _, Pm5 = _ausm_split(Mr)
    p = pl * Pp5 + pr * Pm5

    # 压力耗散项 fL/fR；|M| >= 1 时置 0
    sub_l = jnp.abs(Ml) < 1.0
    sub_r = jnp.abs(Mr) < 1.0
    vel_l = _safe_sqrt(ul * ul + vl * vl + wl * wl)
    vel_r = _safe_sqrt(ur * ur + vr * vr + wr * wr)
    fL = jnp.where(sub_l,
                   (pl / _guard(p) - 1.0) * plpl * jnp.abs(0.25 * (Ml + 1.0) * (Ml + 1.0))
                   * jnp.minimum(1.0, (vel_l / _guard(a)) ** 0.25),
                   0.0)
    fR = jnp.where(sub_r,
                   (pr / _guard(p) - 1.0) * plpl * jnp.abs(-0.25 * (Mr - 1.0) * (Mr - 1.0))
                   * jnp.minimum(1.0, (vel_r / _guard(a)) ** 0.25),
                   0.0)

    Mp4 = Mp4l + Mm4r
    M = Mp4
    MLp = jnp.where(M >= 0.0,
                    M - Mm4r * wpl * (1.0 + fR) + (fL * Mp4l + fR * Mm4r),
                    Mp4l * wpl * (1.0 + fL))
    MRm = jnp.where(M < 0.0,
                    M - Mp4l * wpl * (1.0 + fL) + (fL * Mp4l + fR * Mm4r),
                    Mm4r * wpl * (1.0 + fR))

    fp = jnp.stack([dl, dl * ul, dl * vl, dl * wl, dl * hl])
    fm = jnp.stack([dr, dr * ur, dr * vr, dr * wr, dr * hr])
    F = MLp * a * fp + MRm * a * fm
    return F.at[1].add(p)


#: 名字 -> 函数。``fluxsplit.py`` 里登记的六个近似黎曼解。
RIEMANN_SOLVERS = {
    "HLL": hll,
    "HLLC": hllc,
    "Roe": roe,
    "VanLeer": van_leer,
    "AUSM": ausm,
    "AUSMPW": ausmpw,
}


def riemann_flux(name, QL, QR, gamma=1.4):
    """按名字调用一个近似黎曼解；名字不在 :data:`RIEMANN_SOLVERS` 里时报错。"""
    try:
        solver = RIEMANN_SOLVERS[name]
    except KeyError:
        raise ValueError(f"unknown Riemann solver: {name!r}; "
                         f"options: {tuple(RIEMANN_SOLVERS)}") from None
    return solver(QL, QR, gamma)

