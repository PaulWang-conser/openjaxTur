"""诊断分析：能量、残差与 NaN 检查。

- total_energy / residual：ρE 内区平均，规约后除全局
  cell 数；主循环里 E0_d 直接指向 pf 的第 5 分量，即 rho*E）。
- check_nan：NaN 检查。
"""

import numpy as np


def total_energy(cons, grid):
    """平均总能量 = mean(rho*E)（内区）。在显卡上归约，只取回一个数；
    归约的顺序和主机上不一样，末位可能差，逐位的输出用 :func:`total_energy_host`。

    「FP32 状态 + 补偿阶段更新」下状态是 FP32，这里先升到 FP64 再归约（全域诊断留 FP64）；
    别的策略下不升精度，行为不变。"""
    import jax.numpy as jnp

    from . import config
    field = jnp.asarray(cons[grid.inner()])
    field = field.astype(jnp.float64)        # 状态是 FP32，诊断归约升 FP64
    return float(field[4].mean())


def total_energy_host(cons, grid):
    """平均总能量的主机算法（原来的写法）：内区取回主机再求平均，作逐位输出的退路。"""
    return float(np.asarray(cons[grid.inner()])[4].mean())


def check_nan(cons):
    """全场（含鬼胞）非有限值检查：NaN 或 Inf 都算。返回 True 表示出现 NaN 或 Inf。
    在显卡上算，只取回一个布尔值。"""
    import jax.numpy as jnp
    return bool((~jnp.isfinite(jnp.asarray(cons))).any())


def invalid_point(field, *, conservative=False, gamma=1.4, wide=None, device=None):
    """内区的一块场里第一个非法点；都合法返回 None。

    非法 = 不是有限数，或密度不大于 0，或温度不大于 0。``field`` 是 (5, nk, nj, ni)：
    原始变量 ρ、u、v、w、T（``conservative=False``），或守恒量 ρ、ρu、ρv、ρw、ρE
    （``conservative=True``）。``gamma`` 是这次运行的比热比（守恒量那一遍要用）。

    原始变量在主机上查（存盘写出去的就是这一份）；守恒量那一遍在显卡上、按实际推进的精度查，核的
    就是通量分裂要算的那一份热力学（``schemes.split_thermo``）：压力和声速必须有限、压力必须为正。
    x64 关着的运行整条链本来就是 FP32；混合精度的两个策略下通量链走 FP32
    （求解链一律 FP32），那份精度下恢复不出正压力的状态交给求解器
    只会算出 NaN，要在这里拦住。检查的求值顺序必须和通量分裂一样、并且在显卡上算：主机上归约平方
    和与显卡上 ``u*u + v*v + w*w`` 的舍入差足以改变压力的符号。x64 开着时另在 FP64
    下查一遍（状态本身合不合法），不对动量直接平方，FP32 下才不会溢出。

    都只取回一个布尔值；有问题才把场取回主机找第一个坏点。返回的文字带下标和值：原始变量是
    ``rho = …, T = …``，守恒量是 ``rho = …, rho*e = …``（FP32 的通量链拦下的另带 ``in float32: …``）。
    """
    from . import config

    if not conservative:
        if isinstance(field, np.ndarray):
            xp = np
        else:
            import jax.numpy as jnp
            xp = jnp
        values = xp.asarray(field)
        # x64 关着时 JAX 收不了 FP64（要了也会截成 FP32 并告警）：那种运行整条链本来就是 FP32，按原精度查
        use_wide = (xp is np or config.wide_enabled()) if wide is None else bool(wide)
        values_wide = values.astype(xp.float64) if use_wide else values
        rho = values_wide[0]
        bad = ~(xp.isfinite(values_wide).all(axis=0) & (rho > 0) & (values_wide[4] > 0))
        if not bool(bad.any()):
            return None
        host, mask = np.asarray(values_wide, dtype=np.float64), np.asarray(bad)
        k, j, i = (int(value) for value in np.argwhere(mask)[0])
        return (f"at (k, j, i) = ({k}, {j}, {i}): rho = {float(host[0, k, j, i])!r}, "
                f"T = {float(host[4, k, j, i])!r}")

    from contextlib import nullcontext
    import jax
    import jax.numpy as jnp

    from .schemes import split_thermo

    def unusable(q):
        """通量分裂在 ``q`` 这份精度下恢复不出可用的压力：压力或声速不是有限数，或压力不为正。
        交回 (坏点的掩码, 内能密度)，后者只用来在报错里写这份精度下的值。"""
        d, _, _, _, E, vv2, p, cc = split_thermo(q, gamma)
        return ~(jnp.isfinite(p) & (p > 0) & jnp.isfinite(cc)), d * (E - 0.5 * vv2)

    if device is not None and isinstance(field, np.ndarray):
        values = jax.device_put(np.ascontiguousarray(field), device)
    else:
        with nullcontext() if device is None else jax.default_device(device):
            values = jnp.asarray(field)       # 守恒量这一遍在显卡上算：求解器拿到的就是这一份
    wide = values.astype(jnp.float64) if config.wide_enabled() else values
    bad, hot = unusable(wide)
    bad = bad | ~(jnp.isfinite(wide).all(axis=0) & (wide[0] > 0))
    narrow_hot = None
    # 通量链实际用的 dtype 是不是 FP32：混合精度的两个策略把它降到 FP32，x64 关着时整条链本来就是
    # FP32，状态本身是 FP32 时求解器也按 FP32 算
    narrow = values.astype(jnp.float32)      # 求解链一律 FP32，窄精度这一遍必须查
    if narrow.dtype != wide.dtype:
        more, narrow_hot = unusable(narrow)
        bad = bad | more
    if not bool(bad.any()):
        return None
    # 报错里的值按查出问题的那份精度写（显卡上算的那一份），不在主机上用别的方式重算
    mask = np.asarray(bad)
    k, j, i = (int(value) for value in np.argwhere(mask)[0])
    text = (f"at (k, j, i) = ({k}, {j}, {i}): rho = {float(np.asarray(wide[0, k, j, i]))!r}, "
            f"rho*e = {float(np.asarray(hot)[k, j, i])!r}")
    if narrow_hot is not None:
        text += f" (in float32: {float(np.asarray(narrow_hot)[k, j, i])!r})"
    return text


def diagnostic_line(cons, grid, t, step, seconds_per_step):
    """主循环打印的一行诊断（t、步数、平均能量）。``seconds_per_step`` 是到这一条显示行为止
    平均每步走的时间，打成单步时间 ``istep_time``，单位毫秒。"""
    e0 = total_energy(cons, grid)
    return (f"{t:.6f} of ( step {step} ), istep_time {seconds_per_step * 1e3:.1f}ms, "
            f"avg(rho*E) = {e0:.10e}, nan = {check_nan(cons)}")


# ---------------------------------------------------------------------------
# 壁面诊断
# ---------------------------------------------------------------------------
# 壁面点在 cons 里的位置：下壁（``side="j-"``）是内区第一行 ``j = LAP``，上壁（``side="j+"``）是
# 内区最后一行 ``j = LAP + nj - 1``（顶点即离散点，见 ``boundary._write_wall_point`` 与
# ``apply_plate_bc``：动量清零、``ρE = ρ·Cv·Tw``）。所以壁压不必外推，直接读壁面点那一行。

def _wall_rows(grid, side):
    """返回 ``(壁面点的 j 下标, 第一个离壁点的 j 下标, k 向内区 slice, i 向内区 slice)``。

    ``cons`` 的空间轴顺序是 ``(k, j, i)``，取一行壁面要用 ``field[:, j, :]`` 再收横向内区。
    """
    from .boundary import LAP
    if side == "j-":
        j_wall, j_next = LAP, LAP + 1
    elif side == "j+":
        j_wall, j_next = LAP + grid.nj - 1, LAP + grid.nj - 2
    else:
        raise ValueError(f"wall side must be 'j-' or 'j+', got {side!r}")
    return j_wall, j_next, slice(LAP, LAP + grid.nk), slice(LAP, LAP + grid.ni)


def wall_pressure(cons, grid, params, side="j-"):
    """壁压 ``p_w = ρ_w·T_w/(γ·Ama²)``，形状 ``(nk, ni)``。

    壁面点处动量已被边界写成零，所以 ``T_w = ρE/(ρ·Cv)`` 就是壁温；压力按生产的恢复式
    （``p = ρ·T/(γ·Ama²)``，``src/advance.py``、``src/channel.py``）算，不另立口径。
    """
    import jax.numpy as jnp

    from . import config
    j_wall, _, k_slice, i_slice = _wall_rows(grid, side)
    field = jnp.asarray(cons)
    field = field.astype(jnp.float64)        # 压力、温度的恢复留 FP64
    rho = field[0][k_slice, j_wall, i_slice]
    rho_e = field[4][k_slice, j_wall, i_slice]
    temp = rho_e / (rho * params.Cv)
    return rho * temp / (params.gamma * params.Ama ** 2)


def skin_friction(cons, grid, params, spacing, side="j-", q_inf=0.5):
    """壁面摩擦系数 ``Cf = τ_w / q_inf``，返回 ``(Cf_x, Cf_z)``，形状都是 ``(nk, ni)``。

    ``τ_w = μ_w·(∂u_t/∂n)``：``u_t`` 是壁面切向速度（壁面沿计算 j，所以切向是 i、k 两个方向），
    ``μ_w`` 用壁温按 Sutherland 算（``μ = amu_C0·T^1.5/(Tsb + T)``，同 ``src/viscous.py``）。
    壁面点速度为零，法向梯度取一阶差分 ``(u_1 − 0)/spacing``。

    ``spacing`` 是**壁面点到第一个离壁点的法向距离**：直角网格给 ``dy``（标量），拉伸网格给
    ``(nk, ni)`` 的数组（按壁面法向的实际坐标差算）。``q_inf`` 缺省 ``½``（无量纲口径
    ρ∞ = U∞ = 1）。网格拉伸时一阶差分的误差随间距比增大，长跑阈值要按这个口径一起看。
    """
    import jax.numpy as jnp

    j_wall, j_next, k_slice, i_slice = _wall_rows(grid, side)
    field = jnp.asarray(cons)
    rho_w = field[0][k_slice, j_wall, i_slice]
    rho_e = field[4][k_slice, j_wall, i_slice]
    temp_w = rho_e / (rho_w * params.Cv)
    mu_w = params.amu_C0 * temp_w ** 1.5 / (params.Tsb + temp_w)

    rho_1 = field[0][k_slice, j_next, i_slice]
    u_1 = field[1][k_slice, j_next, i_slice] / rho_1
    w_1 = field[3][k_slice, j_next, i_slice] / rho_1
    spacing = jnp.asarray(spacing, dtype=u_1.dtype)
    return mu_w * (u_1 / spacing) / q_inf, mu_w * (w_1 / spacing) / q_inf
