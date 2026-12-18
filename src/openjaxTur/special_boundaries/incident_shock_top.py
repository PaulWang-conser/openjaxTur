"""顶边入射斜激波特殊边界（SWTBLI 算例）。

在 FARFIELD 顶边 j+ 上，x >= X_IN 的区段覆盖为入射斜激波的波后 Rankine-Hugoniot
守恒量；x < X_IN 保持常规远场来流（由普通边界先写好，这里不动）。边界点一层和
外侧 4 层鬼胞一并覆盖成同一个波后状态，边界带和 WENO 模板读到的鬼胞与边界点一致。
x < X_IN 的鬼胞仍是远场清零，跟原来一样。

入射激波从顶边 x = X_IN = 82.2 mm 进入，与壁面（x 轴）夹角 BETA_DEG = 33.2 deg
（几何：顶边入口 x_in=82.2 mm、壁面入射点 x_s=101.6 mm、高度 12.7 mm，
atan(12.7 / 19.4) = 33.2 deg）。Ma 与 gamma 取 case["params"]（Ama=2.25, gamma=1.4）。

波前为量纲一自由来流 rho=1, u=1, v=0, w=0, T=1，p = rho*T/(gamma*Ama^2)。
斜激波关系（Mn = M*sin(beta)）：
  p2/p1   = 1 + 2*gamma/(gamma+1) * (Mn^2 - 1)
  rho2/r1 = (gamma+1)*Mn^2 / ((gamma-1)*Mn^2 + 2)
  T2/T1   = (p2/p1) / (rho2/rho1)
  u2 = cos^2(beta) + sin^2(beta) / (rho2/rho1)
  v2 = -sin(beta)*cos(beta) * (1 - 1/(rho2/rho1))
坐标按 CGNS 网格的单位 mm（Re = 25000 mm^-1），X_IN 直接与 info.coords["x"] 比较。
"""
import math
from types import SimpleNamespace

import jax.numpy as jnp

X_IN = 82.2          # mm，入射激波在顶边的入口位置
BETA_DEG = 33.2      # deg，入射激波与壁面（x 轴）的夹角


def post_shock_state(params):
    """斜激波波后守恒量 (rho, rho*u, rho*v, rho*w, rho*E)，返回 5 个 Python 浮点数。"""
    gamma = float(params.gamma)
    ma = float(params.Ama)
    beta = math.radians(BETA_DEG)
    sin_b, cos_b = math.sin(beta), math.cos(beta)
    mn2 = (ma * sin_b) ** 2
    p_ratio = 1.0 + 2.0 * gamma / (gamma + 1.0) * (mn2 - 1.0)
    rho_ratio = (gamma + 1.0) * mn2 / ((gamma - 1.0) * mn2 + 2.0)
    t_ratio = p_ratio / rho_ratio
    u = cos_b * cos_b + sin_b * sin_b / rho_ratio
    v = -sin_b * cos_b * (1.0 - 1.0 / rho_ratio)
    rho = rho_ratio
    cv = 1.0 / (gamma * (gamma - 1.0) * ma * ma)
    energy = rho * (cv * t_ratio + 0.5 * (u * u + v * v))
    return (rho, rho * u, rho * v, 0.0, energy)


def build_special_boundary(case):
    post = post_shock_state(case["params"])

    def bc_apply(q, info):
        # 只处理顶边为远场的块；其余块/面原样返回（回调在 traced 代码里，不能按数组值分支）
        if info.coords is None or info.faces.get("j+") != "farfield":
            return q
        x = jnp.asarray(info.coords["x"])            # 内区 (nk, nj, ni)，单位 mm
        top = x[:, -1, :] >= X_IN                    # 顶边内点列 (nk, ni)
        state = jnp.asarray(post, dtype=q.dtype)     # (5,)
        state = state[:, None, None, None]           # (5, 1, 1, 1)，只按变量维广播
        mask = top[None, :, None, :]                 # (1, nk, 1, ni)
        kz, jy, ix = info.edge("j+")                 # (nk, 1, ni)
        q = q.at[:, kz, jy, ix].set(jnp.where(mask, state, q[:, kz, jy, ix]))
        hz, hj, hi = info.ghosts("j+")               # (nk, 4, ni)
        q = q.at[:, hz, hj, hi].set(jnp.where(mask, state, q[:, hz, hj, hi]))
        return q

    return SimpleNamespace(name="incident_shock_top", bc_apply=bc_apply)
