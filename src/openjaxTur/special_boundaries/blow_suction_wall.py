"""壁面吹吸扰动特殊边界（blow/suction wall）。

默认参数（平板转捩算例）：
  xb=0.5, xe=1.0, zb=0.0, ze=0.175, wx=1.0, wz=2.0, Aw=0.02
壁面法向（j- 壁面，y 正方向）速度：
  Vn = Aw * sin(2*pi*wx*(x-xb)/(xe-xb)) * sin(2*pi*wz*(z-zb)/(ze-zb))
在 x∈[xb,xe], z∈[zb,ze] 内生效，区域外为 0。稳态空间正弦分布，用来触发转捩。

回调在每个 RK 子步的常规边界处理之后调用：常规处理已把壁面点写成无滑移等温壁
（rho_w、T=Tw、u=v=w=0），这里只把壁面点的法向动量改成 rho_w*Vn，并把动能项
0.5*rho_w*Vn^2 加进总能量；切向速度保持 0。壁面侧是单侧差分带（dif_band=True），
鬼层清零不影响。
"""
from types import SimpleNamespace

import jax.numpy as jnp

XB, XE = 0.5, 1.0
ZB, ZE = 0.0, 0.175
WX, WZ = 1.0, 2.0
AW = 0.02


def build_special_boundary(case):
    del case

    def bc_apply(q, info):
        if info.faces.get("j-") != "wall" or info.coords is None:
            return q
        x = jnp.asarray(info.coords["x"])      # 内区 (nk, nj, ni)
        z = jnp.asarray(info.coords["z"])
        xw = x[:, 0, :]
        zw = z[:, 0, :]
        inside = (xw >= XB) & (xw <= XE) & (zw >= ZB) & (zw <= ZE)
        vn = (AW
              * jnp.sin(2.0 * jnp.pi * WX * (xw - XB) / (XE - XB))
              * jnp.sin(2.0 * jnp.pi * WZ * (zw - ZB) / (ZE - ZB)))
        vn = jnp.where(inside, vn, 0.0)
        kz, jy, ix = info.edge("j-")
        rho_w = q[0, kz, jy, ix]
        v = vn[:, None, :].astype(q.dtype)
        q = q.at[1, kz, jy, ix].set(0.0)
        q = q.at[2, kz, jy, ix].set(rho_w * v)
        q = q.at[3, kz, jy, ix].set(0.0)
        q = q.at[4, kz, jy, ix].add(0.5 * rho_w * v * v)
        return q

    return SimpleNamespace(name="blow_suction_wall", bc_apply=bc_apply)
