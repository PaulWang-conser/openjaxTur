"""壁面射流：在壁面（j- 面）上指定的区域里吹气的边界函数，交给库的 ``oj.run(case, boundary=…)``、``oj.steps``。

两种射流：

速度入口   ``sine_jet(case, a, xb, xe, zb, ze, kx, kz)``：矩形区 x ∈ [xb, xe)、z ∈ [zb, ze) 里
           v = a·u∞·sin(kx·(x−xb)/(xe−xb))·sin(kz·(z−zb)/(ze−zb))，切向速度 0，温度取 ``temperature``
           （缺省来流温度），静压取来流静压。kx、kz 是弧度：π 是半个正弦（边上归零、中间最大），
           2π 是一整个正弦（后半段往里吸）。定常，旁路转捩用。
压力入口   ``pressure_jet(case, region, p0_ratio, mach, direction)``：``region`` 规定的区域里，状态由射流
           总压比、马赫数和方向决定，静温、静压、速度按等熵关系算；``t0_ratio`` 是总温比，缺省 1。
           流动控制用的射流，现在做定常的；以后要非定常，等边界函数拿到时间（``info.t``）再加。
区域       用函数规定位置：``circle(xc, zc, diameter)`` 是圆心 (xc, zc)、直径 ``diameter`` 的圆孔，
           ``rectangle(xb, xe, zb, ze)`` 是矩形；自己写 ``region(x, z)`` 也行，返回和 x、z 同形状的布尔
           数组。坐标是壁面上的物理坐标：x 流向、z 展向。
几个射流  ``jets(*functions)`` 把几个边界函数合成一个交给库。区域重叠时，后面的盖前面的。

``case`` 是 ``oj.load`` 交回来的对象，射流状态用它里面算例的 γ 和来流马赫数换算。区域按物理坐标给，函数按
块调用时只看本块的坐标，不用知道自己在哪一块。多块上，普通切口两侧共有的那一层由低侧的块写、再同步给
高侧的块（``multiblock._rights``）。射流区别压到块内的周期缝上：周期那边的鬼胞在回调之前就复制好了，
拿到的是射流之前的值。只认 j- 面的平壁：射流速度沿全局 y，圆孔定义在 x–z 上。

写法：常规壁面处理之后，把区域里的壁面点和它外面四层鬼胞一起写成这个状态的守恒量。

无量纲：ρ∞ = u∞ = T∞ = 1，p∞ = 1/(γ·M∞²)，声速 a = √T / M∞。总压比、总温比都是对来流总压、总温的比。
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .. import io

WALL_FACE = "j-"


def rectangle(xb, xe, zb, ze):
    """矩形区：x ∈ [xb, xe)、z ∈ [zb, ze)。"""
    return lambda x, z: (x >= xb) & (x < xe) & (z >= zb) & (z < ze)


def circle(xc, zc, diameter):
    """圆孔：圆心 (xc, zc)、直径 ``diameter``（正数）。"""
    if not diameter > 0.0:
        raise ValueError(f"the hole needs a positive diameter, got {diameter!r}")
    radius = 0.5 * diameter
    return lambda x, z: (x - xc) ** 2 + (z - zc) ** 2 <= radius ** 2


def total_state(params, p0_ratio, mach, direction, t0_ratio=1.0):
    """射流出口的原始变量 (ρ, u, v, w, T)：总压比 ``p0_ratio``、总温比 ``t0_ratio``、马赫数 ``mach``、
    方向 ``direction``（一个矢量，按壁面的法向吹就是 (0, 1, 0)），按等熵关系算。"""
    gamma, mach_inf = params.gamma, params.Ama
    normal = np.asarray(direction, dtype=float)
    if normal.shape != (3,) or not np.all(np.isfinite(normal)) or np.linalg.norm(normal) == 0.0:
        raise ValueError(f"direction must be a non-zero 3-vector such as (0, 1, 0), got {direction!r}")
    if not (p0_ratio > 0.0 and t0_ratio > 0.0 and mach > 0.0):
        raise ValueError(f"p0_ratio, t0_ratio and mach must be positive, got "
                         f"{p0_ratio!r}, {t0_ratio!r}, {mach!r}")
    normal = normal / np.linalg.norm(normal)
    heat_inf = 1.0 + 0.5 * (gamma - 1.0) * mach_inf * mach_inf     # 来流的 T0/T
    heat = 1.0 + 0.5 * (gamma - 1.0) * mach * mach                # 射流的 T0/T
    total_t = t0_ratio * heat_inf                                  # 无量纲总温（T∞ = 1）
    total_p = (p0_ratio / (gamma * mach_inf * mach_inf)            # 无量纲总压
               * heat_inf ** (gamma / (gamma - 1.0)))
    temp = total_t / heat
    press = total_p * heat ** (-gamma / (gamma - 1.0))
    rho = gamma * mach_inf * mach_inf * press / temp
    speed = mach * np.sqrt(temp) / mach_inf
    return np.array([rho, *(speed * normal), temp])


def _params_of(case):
    from ..cases import physical_params
    return physical_params(case.args)


def _wall_xz(info):
    """壁面那层边界点的 x、z，形状 (nk, ni)。"""
    return (np.asarray(info.coords[name])[:, 0, :] for name in "xz")


def _write(q, info, params, on, primitive):
    """区域里的壁面点和它外面四层鬼胞写成 ``primitive``（(5, nk, 1, ni) 的原始变量）的守恒量。"""
    state = jnp.asarray(io.conservative_of(primitive, params), dtype=q.dtype)
    mask = on[None, :, None, :]                        # (1, nk, 1, ni)：壁面那层的形状
    for where in (info.edge(WALL_FACE), info.ghosts(WALL_FACE)):
        index = (slice(None),) + where
        q = q.at[index].set(jnp.where(mask, state, q[index]))
    return q


def sine_jet(case, a, xb, xe, zb, ze, kx, kz, temperature=1.0):
    """速度入口：矩形区 x ∈ [xb, xe)、z ∈ [zb, ze) 里的法向速度
    v = a·u∞·sin(kx·(x−xb)/(xe−xb))·sin(kz·(z−zb)/(ze−zb))。返回边界函数 ``boundary(q, info)``。"""
    if not xb < xe or not zb < ze:
        raise ValueError(f"the jet needs xb < xe and zb < ze, got xb={xb!r}, xe={xe!r}, zb={zb!r}, ze={ze!r}")
    if not temperature > 0.0:
        raise ValueError(f"temperature must be positive, got {temperature!r}")
    params = _params_of(case)
    rho = 1.0 / temperature                              # p∞ = 1/(γ·M∞²) 下的密度

    def boundary(q, info):
        if info.faces.get(WALL_FACE) != "wall":          # 这一块没有壁面：原样交回
            return q
        x, z = _wall_xz(info)
        on = rectangle(xb, xe, zb, ze)(x, z)
        v = a * np.sin(kx * (x - xb) / (xe - xb)) * np.sin(kz * (z - zb) / (ze - zb))
        nk, ni = on.shape
        zeros, full = np.zeros((nk, ni)), np.full((nk, ni), temperature)
        primitive = np.stack([np.full((nk, ni), rho), zeros, v, zeros, full])[:, :, None, :]
        return _write(q, info, params, on, primitive)

    return boundary


def pressure_jet(case, region, p0_ratio, mach, direction, t0_ratio=1.0):
    """压力入口：``region(x, z)`` 规定的区域里，状态由射流总压比、马赫数、方向（和总温比）决定。
    返回边界函数 ``boundary(q, info)``。"""
    params = _params_of(case)
    state = total_state(params, p0_ratio, mach, direction, t0_ratio)

    def boundary(q, info):
        if info.faces.get(WALL_FACE) != "wall":          # 这一块没有壁面：原样交回
            return q
        x, z = _wall_xz(info)
        on = np.asarray(region(x, z), dtype=bool)
        if on.shape != x.shape:
            raise ValueError(
                f"region(x, z) must return a boolean array with the shape of x, {x.shape}; got {on.shape}. "
                "Write it with array operations, e.g. (x - xc) ** 2 + (z - zc) ** 2 <= radius ** 2")
        nk, ni = on.shape
        return _write(q, info, params, on,
                      np.broadcast_to(state[:, None, None, None], (5, nk, 1, ni)))

    return boundary


def jets(*functions):
    """把几个射流的边界函数合成一个交给库。区域重叠时，后面的盖前面的。"""
    functions = tuple(functions)

    def boundary(q, info):
        for function in functions:
            q = function(q, info)
        return q

    return boundary
