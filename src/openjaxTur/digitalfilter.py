"""数字滤波湍流入口的生成器。

可压 NS 求解器要在入口面上叠加随时间变化的湍流脉动：做法照 STREAmS 的数字滤波（``bcdf.F90``，
只看方法，代码自己写）。每个时刻在入口面上生成一份新的正态随机场，先沿法向（j，非周期，域外
当随机延拓）、再沿展向（k，周期 ``nk`` 个点）各卷积一次，然后做时间上的一阶自回归递推，最后乘
每一行一个的 Cholesky 矩阵，得到满足给定雷诺应力的速度脉动。本模块只负责"生成"一份入口面
（:func:`advance` 一次做完全部五步），怎么接进求解器是下一步的事。

* 几何逐点取：法向间距 ``dn[j, k]``、沿展向的累计
  弧长 ``arc[j, k]``、展向周期 ``period[j]``、鬼胞间距 ``gap[g][j, k]`` 都从补了鬼胞的坐标里
  逐点算——曲线入口、间距沿展向变化的入口都照实际的几何走。核在 jit 里按点现算，不存大的数组。
* 法向（j，非周期）的核是 ``b_n = exp(-pi*dist_n/ly)/sqrt(S)``，``dist_n`` 是到抽头 ``n`` 的
  实际距离（沿 j 的累计弧长；抽头落在域外时按首、末行的间距往外延拓），归一化到平方和为 1，
  所以空间滤波不改变方差；半宽 ``half`` 只由法向定：同样按实际距离算，截掉的核尾
  （``|n| > half``）的平方和占比不超过 ``tail``（默认 1e-6），所有点里取最大的，到 5000 还
  达不到就报 ``SetupError``。
* 展向（k，周期）的核把所有周期镜像用闭式加满：行 ``j`` 上 ``k`` 和 ``k'`` 的圆弧距离取短的
  一段 ``d``，权重 ``exp(-pi*d/lz)*(1+q)/(1-q)``（``q = exp(-pi*period/lz)``——等价于把
  ``exp(-pi*|n|*dz/Lz)`` 按 ``n mod nk`` 合并、半宽取到无穷），再按 ``k`` 归一化到平方和为 1。
  不截断就没有“半宽小于周期时方差不是 1”的问题。
* 时间上的递推是 ``vf_new = a * vf_old + c * f``，``a = exp(-pi*dt/(2*tau))``、
  ``c = sqrt(-expm1(-pi*dt/tau))``、``tau = Lx/u0``。``a**2 + c**2 == 1``，所以单位方差的场经过
  递推还是单位方差，平稳分布就是单位方差（起步直接从一份空间滤波的结果开始，不从零长大）。
  ``c`` 必须用 :func:`jax.numpy.expm1` 算：``c**2 = 1 - exp(-pi*dt/tau)``，``dt/tau`` 小的时候
  两个数几乎相等，直接相减在 FP32 下会丢成 0，``c`` 是 0 的话脉动就不随时间更新了；
  ``expm1`` 保住低位。
* 应力矩阵 ``R`` 半正定即可（允许整行全 0，壁面那一行），逐列做 Cholesky 得下三角 ``A``，
  ``A @ A.T == R``；单位方差、互不相干的三个分量乘完 ``A`` 以后，协方差就是 ``R``。

鬼胞历史的搬运（``advance`` 的第五步）：入口外侧四层鬼胞沿法向往**里**挪一层，信息从外往里
传：本次的入口面写到最外面一层，里面各层从它外面那一层取一部分——速度和温度在原始量之间按
``frac[g][j,k] = u0*dt/gap[g][j,k]`` 逐点线性插值，密度不插值、由这一行的均值压力反算
（``rho = rho_mean*T_mean/T``），
所以每一层的行压力 ``rho*T`` 都不变（新的入口面本来也是 ``rho*T == rho_mean*T_mean``）。
``frac <= 1`` 由调用方在启动时核，这里不查。``history[:, 0]`` 是最外面一层，``[:, 3]`` 是最里面
一层。

初场扰动：从头算起的时候在整个流域上生成
一份三维随机场，法向、流向、展向各卷积一遍（顺序照 STREAmS 的 ``initurb``），沿展向减均值、
归一化，乘每一行的 Cholesky 矩阵，再按入口面同一套公式叠到算例原有的初场上（只动内区）。
流向不按周期绕回，两头用随机延拓；续算不叠。流向的几何和半宽在 :class:`Stream` 里，
只决定初场：不进 :class:`Plan`、不进 ``identity`` 指纹。

精度口径：计划（核、Cholesky 矩阵、时间常数）在主机上是 numpy float64；:func:`advance` 里用
``jnp.asarray(..., dtype=state.vf.dtype)`` 换成算例的精度再进显卡，FP32 的算例就按 FP32 跑。
"""

from __future__ import annotations

import functools
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .boundary import LAP
from .errors import SetupError


@dataclass(frozen=True)
class Target:
    """入口的目标剖面（主机上，numpy float64）：每一行一个 y、雷诺应力、长度尺度和 Cholesky 矩阵。"""

    y: Any            # (nj,) 每一行的高度
    stress: Any       # (3, 3, nj) 雷诺应力张量 R（速度单位的平方）
    length: Any       # (3, nj) 积分长度尺度，依次是 Lx、Ly、Lz
    amat: Any         # (3, 3, nj) R 的 Cholesky 下三角，A @ A.T == R


@dataclass(frozen=True)
class Plan:
    """滤波计划（主机上，numpy float64）：逐点的入口几何、Cholesky 矩阵、时间常数。

    核在 jit 里按点现算，计划里只存逐点的几何：
    ``dn (nj, nk)`` 法向（j 方向）的当地间距、``ly (nj,)`` 法向积分长度尺度（目标文件的 Ly）、
    ``arc (nj, nk)`` 沿展向的累计弧长、``period (nj,)`` 展向周期、``lz (nj,)`` 展向积分长度
    尺度（目标文件的 Lz）、``gap (3, nj, nk)`` 鬼胞间距（gap[g] 是第 g 层到第 g+1 层）。
    """

    dn: Any           # (nj, nk) 法向（j 方向）的当地间距
    s: Any            # (nj, nk) 沿 j 的累计弧长（s[0,k]=0，用来逐点算到抽头的实际距离）
    ly: Any           # (nj,) 法向积分长度尺度（目标文件的 Ly）
    arc: Any          # (nj, nk) 沿展向的累计弧长
    period: Any       # (nj,) 展向周期
    lz: Any           # (nj,) 展向积分长度尺度（目标文件的 Lz）
    gap: Any          # (3, nj, nk) 鬼胞间距，gap[g] 是第 g 层到第 g+1 层
    amat: Any         # (3, 3, nj) Cholesky 下三角
    tau: Any          # (nj,) 时间常数 Lx/u0
    half: int         # 法向卷积的半宽（展向不截断）
    nj: int
    nk: int
    u0: float


@dataclass(frozen=True)
class Stream:
    """初场扰动用的流向几何：内区每条网格线
    ``(j, k)`` 沿 i 的累计弧长、首末面的当地间距和流向卷积的半宽。

    只在“从头算而且 ``digitalfilter.initial > 0``”的时候由装配（``multiblock._digital_inlet``）
    算出来挂在 :class:`Inlet` 上；续算和 ``initial=0``（缺省）都是 ``None``。它只决定初场：
    不进 :class:`Plan`、不进 ``identity`` 指纹，也不进检查点。
    """

    s_x: Any          # (ni, nj, nk) 每条网格线沿 i 的累计弧长（s_x[0]=0）
    dx0: Any          # (nj, nk) 第一个面的当地间距
    dx1: Any          # (nj, nk) 最后一个面的当地间距
    half_x: int       # 流向卷积的半宽


@functools.partial(jax.tree_util.register_dataclass,
                   data_fields=("vf", "key", "history"), meta_fields=())
@dataclass(frozen=True)
class State:
    """入口在一个时刻上的状态：上一次的滤波结果、随机器的 key 和四层鬼胞的历史。

    注册成 pytree（vf、key、history 是叶子）：整步的 jit（``multiblock.whole_step``）把它
    直接当参数传，推进返回新的一份。
    """

    vf: Any           # (3, nj, nk) 上一次的滤波结果（乘 Cholesky 矩阵以前的），在显卡上
    key: Any          # jax.random 的 key
    history: Any      # (5, LAP, nj, nk) 入口外侧四层鬼胞的守恒量；[:, 0] 最外、[:, 3] 最内


@dataclass(frozen=True)
class Inlet:
    """入口的固定参数：滤波计划、均值剖面和温度脉动的系数。"""

    plan: Plan
    mean: Any             # (5, nj) 每一行的均值原始量 rho、u、v、w、T（在显卡上）
    gamma: float
    ama: float
    temperature: float    # chi，温度脉动的系数
    # 三段指纹（kernel/mean/params，sha256 的十六进制字符串）：续算时核对均值剖面、目标文件、
    # 网格、u0、温度系数和物性没换。
    identity: Any = None
    # 初场扰动用的流向几何：只在从头算而且 initial > 0 的时候不是
    # None。别处构造 Inlet 都用关键字，加在最后不影响。
    stream: Any = None

    @property
    def cv(self) -> float:
        """无量纲比热：``1 / (gamma * (gamma - 1) * ama**2)``，同 ``viscous.PhysParams.Cv``。"""
        return 1.0 / (self.gamma * (self.gamma - 1.0) * self.ama ** 2)


def _cholesky_column(stress, where):
    """一个 (3, 3) 雷诺应力矩阵的 Cholesky：下三角 ``A`` 满足 ``A @ A.T == R``。

    半正定即可，允许整行全是 0（壁面那一行）和秩亏的合法行（比如 ww=0 且 uw=vw=0）；
    主元为 0 的那一列不允许再剩交叉分量——剩下的次对角元必须是舍入级的小量，否则说明
    矩阵不是半正定（比如 uu=0、uv=1，有负特征值），报 ``SetupError``（``where`` 里带
    文件名和行号）。容差按这一行自己的量级定：``scale`` 是这一行所有应力分量的最大绝对值，
    不垫下限——同一个非法矩阵整体缩小多少倍，都照样报错。全零行没有要核的量，直接放行。
    """
    scale = float(np.max(np.abs(stress)))
    a = np.zeros((3, 3))
    for i in range(3):
        d = float(stress[i, i] - a[i, :i] @ a[i, :i])
        if d < -1e-10 * scale:
            raise SetupError(f"{where}: the Reynolds stress matrix is not positive semidefinite "
                             f"(pivot {d:.6g} is negative)")
        a[i, i] = math.sqrt(max(d, 0.0))
        for j in range(i + 1, 3):
            residual = float(stress[j, i] - a[j, :i] @ a[i, :i])
            if d <= 0.0:
                if scale > 0.0 and abs(residual) > 1e-10 * scale:
                    raise SetupError(
                        f"{where}: the Reynolds stress matrix is not positive semidefinite "
                        f"(the pivot of column {i} is zero but the cross term "
                        f"stress[{j},{i}] = {stress[j, i]:.6g} remains)")
                a[j, i] = 0.0
            else:
                a[j, i] = residual / a[i, i]
    return a


def read_target(path, nj) -> Target:
    """读入口湍流目标文件，返回 :class:`Target`；行数必须等于 ``nj``，不插值。

    第一行无条件当表头跳过，其后每个非空行 10 个数（逗号当空格）：
    ``y uu uv uw vv vw ww Lx Ly Lz``。六个应力是雷诺应力张量的六个分量（速度单位的平方），
    ``Lx Ly Lz`` 是流向、法向、展向的积分长度尺度；每一行对应入口 j 方向的一个格点。
    """
    p = Path(path)
    if not p.is_file():
        raise SetupError(f"turbulence target file does not exist: {p}")
    rows, linenos = [], []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, start=1):
            if lineno == 1:
                continue                    # 第一行无条件当表头跳过
            text = line.strip()
            if not text:
                continue
            parts = text.replace(",", " ").split()
            if len(parts) != 10:
                raise SetupError(
                    f"turbulence target {p} line {lineno} needs 10 columns "
                    f"(y uu uv uw vv vw ww Lx Ly Lz), got {len(parts)}")
            try:
                rows.append([float(t) for t in parts])
                linenos.append(lineno)
            except ValueError as exc:
                raise SetupError(
                    f"turbulence target {p} line {lineno} cannot be parsed as floating point "
                    f"numbers: {text}") from exc
    if not rows:
        raise SetupError(f"turbulence target {p} has no data rows (the first line is the header)")
    data = np.asarray(rows, dtype=np.float64)
    if data.shape[0] != int(nj):
        raise SetupError(
            f"turbulence target {p} has {data.shape[0]} points, the mesh has {int(nj)} points "
            "along j; the profile must match the grid points one for one "
            "(the program does not interpolate)")
    if not np.all(np.isfinite(data)):
        raise SetupError(f"turbulence target {p} contains non-finite values")
    if np.any(data[:, 7:10] <= 0.0):
        raise SetupError(
            f"the length scales Lx Ly Lz in the turbulence target {p} must be positive")
    stress = np.empty((3, 3, data.shape[0]))
    amat = np.empty((3, 3, data.shape[0]))
    for col in range(data.shape[0]):
        uu, uv, uw, vv, vw, ww = data[col, 1:7]
        stress[:, :, col] = [[uu, uv, uw], [uv, vv, vw], [uw, vw, ww]]
        amat[:, :, col] = _cholesky_column(
            np.ascontiguousarray(stress[:, :, col]),
            f"turbulence target {p} line {linenos[col]}")
    return Target(y=data[:, 0].copy(), stress=stress, length=data[:, 7:10].T.copy(), amat=amat)


def _normal_distance(s, dn, n):
    """法向核里每个 ``(j, k)`` 点到抽头 ``j+n`` 的实际距离（主机上，numpy）：抽头在域内取
    ``|s[j+n,k] - s[j,k]|``；落在首行以外时按首行的间距 ``dn[0]`` 往外线性延拓，落在末行以外时按
    末行的间距 ``dn[nj-1]``。和 :func:`_spatial_filter` 里的是同一个式子。实现并到
    :func:`_line_distance`（同一段式子），这里是二维 ``(nj, nk)`` 用法的薄壳，签名、结果不变
    （experiment/test_digitalfilter.py 直接调用）。"""
    return _line_distance(s, dn[0], dn[-1], n)


def _half_width(s, dn, ly, tail, limit=5000):
    """法向核的半宽：权重按实际距离算（:func:`_normal_distance`），截掉的核尾（``|n| > half``）
    的平方和占整个核的平方和不超过 ``tail``，所有点里取最大的。

    整个核的平方和里，域内的抽头逐个加，域外两侧各是一条几何级数（每往外走一步，权重的平方按
    ``exp(-2·pi·dn/ly)`` 缩小）。拉伸的网格上，粗格子那一头的点到域外细格子的延拓段衰减得很慢，
    按每个点自己的局部间距当等距核估会截早了（相邻两步之比 1.3 的 16 行网格上差到 5% 的核
    平方和），所以这里按实际距离逐个抽头算。至少是 1；到 ``limit`` 还有哪个点没达标，抛
    ``SetupError``。（实现并到 :func:`_half_width_lines`：这里是法向二维用法的薄壳，签名、
    结果和超限的报错原文都不变，experiment/test_digitalfilter.py 直接调用。）
    """
    return _half_width_lines(s, dn[0], dn[-1], ly[:, None], tail, limit, direction="normal")


def _line_distance(s, step_lo, step_hi, n):
    """沿轴 0 的核里每个点到抽头 ``idx+n`` 的实际距离（主机上，numpy）：抽头在域内取
    ``|s[idx+n] - s[idx]|``；落在首点以外按 ``step_lo`` 往外线性延拓，落在末点以外按
    ``step_hi``。``s`` 是 ``(n0, ...)``，``step_lo``、``step_hi`` 能广播到 ``s`` 的形状——
    流向的核用：``s`` 是每条网格线 ``(j, k)`` 沿 i 的累计弧长 ``(ni, nj, nk)``，间距
    ``dx0``、``dx1`` 随 ``(j, k)`` 变。:func:`_normal_distance` 是它在二维 ``(nj, nk)`` 上的
    特例，两个结果一致（布尔掩码的写法在空的域外段上广播不了，这里按“域内距离加上
    域外多隔的几步”写，结果相同）。"""
    n0 = s.shape[0]
    tap = np.arange(n0) + n
    head = np.maximum(-tap, 0)                                   # 首点以外隔了几个抽头（域内为 0）
    tail = np.maximum(tap - (n0 - 1), 0)                         # 末点以外隔了几个抽头（域内为 0）
    shape = (n0,) + (1,) * (s.ndim - 1)                          # 好和 step_lo、step_hi 广播相乘
    return (np.abs(s[np.clip(tap, 0, n0 - 1)] - s)
            + head.reshape(shape) * step_lo + tail.reshape(shape) * step_hi)


def _half_width_lines(s, step_lo, step_hi, ly, tail, limit=5000, direction="streamwise"):
    """沿轴 0 的核的半宽（:func:`_half_width` 的推广）：权重按实际距离算
    （:func:`_line_distance`），截掉的核尾（``|n| > half``）的平方和占整个核的平方和不超过
    ``tail``，所有点里取最大的；至少是 1，到 ``limit`` 还有哪个点没达标，抛 ``SetupError``。

    ``s`` 是 ``(n0, ...)``，``step_lo``、``step_hi``、``ly`` 都能广播到 ``s`` 的形状。原来的
    :func:`_half_width` 把“滤波的轴（轴 0）”和“长度尺度的下标（``ly[:, None]``）”绑在一起，
    只适合 ``(nj, nk)`` 的入口面；流向的卷积沿 i 滤波、``Lx`` 随 j 变，用这一个。等距的二维
    用法和 :func:`_half_width` 的结果一致。``direction``（"normal"/"streamwise"）只进超限
    的报错：法向的那句话要保持原文。"""
    n0 = s.shape[0]
    ratio_down = np.exp(-2.0 * np.pi * step_lo / ly)               # 域外两侧几何级数的公比
    ratio_up = np.exp(-2.0 * np.pi * step_hi / ly)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        below = s - s[0] + step_lo                                 # 首点以外的第一个抽头
        above = s[n0 - 1] - s + step_hi                            # 末点以外的第一个抽头
        total = (np.exp(-2.0 * np.pi * below / ly) / (1.0 - ratio_down)
                 + np.exp(-2.0 * np.pi * above / ly) / (1.0 - ratio_up))
        for n in range(-(n0 - 1), n0):                             # 域内的抽头
            weights = np.exp(-2.0 * np.pi * _line_distance(s, step_lo, step_hi, n) / ly)
            tap = np.arange(n0) + n
            weights[((tap < 0) | (tap > n0 - 1)), ...] = 0.0
            total += weights
        kept = np.ones(s.shape)
        done = np.zeros(s.shape, dtype=bool)
        width = np.zeros(s.shape, dtype=np.int64)
        for half in range(1, limit + 1):
            if done.all():
                break
            fresh = ~done & (1.0 - kept / total <= tail)
            width[fresh] = half - 1
            done |= fresh
            kept += np.exp(-2.0 * np.pi * _line_distance(s, step_lo, step_hi, half) / ly)
            kept += np.exp(-2.0 * np.pi * _line_distance(s, step_lo, step_hi, -half) / ly)
        # 上面每一轮判的都是“加上这一圈以前”：恰好要 ``limit`` 的核到这里才达标，出来再判一次
        fresh = ~done & (1.0 - kept / total <= tail)
        width[fresh] = limit
        done |= fresh
    if not done.all():
        scales = ("length scales in the target file are too large for the grid spacing"
                  if direction == "normal" else
                  "streamwise length scales in the target file are too large for the grid spacing")
        raise SetupError(
            f"the digital filter's {direction} kernel needs a half width of {limit} or more on this "
            f"grid: the {scales}; reduce the length scales or coarsen the grid")
    return max(1, int(width.max()))


def build_plan(target: Target, dn, s, arc, period, gap, nk, u0, tail=1e-6) -> Plan:
    """由目标剖面和逐点的入口几何组装滤波计划 :class:`Plan`。

    ``dn (nj, nk)``、``s (nj, nk)``（沿 j 的累计弧长）、``arc (nj, nk)``、
    ``period (nj,)``、``gap (3, nj, nk)`` 是从补了鬼胞的坐标里逐点取的入口几何；
    ``ly = target.length[1]``、``lz = target.length[2]``。半宽只由法向定：按实际距离算出来的核尾
    平方和占比不超过 ``tail``（:func:`_half_width`），所有点里取最大的；要 5000 以上说明目标文件里
    的长度尺度相对网格间距太大，抛 ``SetupError``。展向的核不截断。
    """
    nj = int(target.amat.shape[2])
    nk = int(nk)
    dn = np.asarray(dn, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    arc = np.asarray(arc, dtype=np.float64)
    period = np.asarray(period, dtype=np.float64)
    gap = np.asarray(gap, dtype=np.float64)
    for name, arr in (("dn", dn), ("s", s), ("arc", arc), ("period", period), ("gap", gap)):
        if not np.all(np.isfinite(arr)):
            raise SetupError(f"the inlet geometry ({name}) contains non-finite values")
    ly = target.length[1]
    lz = target.length[2]
    half = _half_width(s, dn, ly, tail)
    tau = target.length[0] / u0
    return Plan(dn=dn, s=s, ly=ly, arc=arc, period=period, lz=lz, gap=gap,
                amat=target.amat, tau=tau, half=int(half), nj=nj, nk=nk, u0=float(u0))


def _normal_weights(s, dn, ly, n):
    """法向核的权重 ``(nj, nk)``（jit 里按点现算）：从点 ``(j, k)`` 到抽头 ``j+n`` 的实际
    距离取 ``|s[j+n,k] - s[j,k]|``（``s`` 是沿 j 的累计弧长），抽头落在首行以外按首行的间距
    ``dn[0]``、末行以外按末行的间距 ``dn[-1]`` 往外线性延拓；权重 ``exp(-pi*dist/ly[j])``。
    :func:`_spatial_filter` 和 :func:`_initial_filter` 的法向一遍共用这一段，入口的结果不变。
    """
    nj = s.shape[0]
    tap_j = jnp.arange(nj) + n
    tap_clamped = jnp.clip(tap_j, 0, nj - 1)
    dist_in = jnp.abs(s[tap_clamped] - s)                        # (nj, nk) 抽头在域内
    dist_below = s - s[0:1] + (-tap_j[:, None]) * dn[0:1]        # 抽头在首行以外，按首行间距延拓
    dist_above = s[nj - 1:nj] - s + (tap_j[:, None] - (nj - 1)) * dn[nj - 1:nj]
    dist = jnp.where(tap_j[:, None] < 0, dist_below,
                     jnp.where(tap_j[:, None] > nj - 1, dist_above, dist_in))
    return jnp.exp(-jnp.pi * dist / ly[:, None])                 # (nj, nk)，ly 是每一行的


def _span_kernel(arc, period, lz, j):
    """行 ``j`` 的展向核 ``(nk, nk)``（jit 里按点现算）：``k`` 和 ``k'`` 的圆弧距离取短的
    一段 ``d``，分子的两项就是所有周期镜像的和（常数因子在按 k 归一化时被吃掉），按 ``k``
    归一化到平方和为 1。:func:`_spatial_filter` 和 :func:`_initial_filter` 的展向一遍共用。

    CGNS 网格的展向周期是节点式（首末点重合，``arc[j, -1] == period[j]``）：末点就是首点，
    核按前 ``nk-1`` 个唯一点算——末列权重置 0（末点的随机数不重复用）、归一化以后末行复制
    首行，滤波结果在首末两点上逐位相同，和求解器的节点式周期口径一致。
    """
    row = arc[j]
    d = jnp.abs(row[None, :] - row[:, None])
    d = jnp.minimum(d, period[j] - d)
    w = jnp.exp(-jnp.pi * d / lz[j]) + jnp.exp(-jnp.pi * (period[j] - d) / lz[j])
    duplicate = jnp.abs(row[-1] - period[j]) <= 1.0e-6 * period[j]
    w = jnp.where(duplicate, w.at[:, -1].set(0.0), w)
    w = w / jnp.sqrt(jnp.sum(w ** 2, axis=1, keepdims=True))
    w = jnp.where(duplicate, w.at[-1, :].set(w[0, :]), w)
    return w


def _spatial_filter(rf, s, dn, ly, arc, period, lz, half):
    """空间滤波：法向和展向的核都在 jit 里按点现算，不存大的数组。

    法向（j，非周期）：到抽头 ``n`` 的权重按**实际距离**算，不再把每个点周围当局部等距。
    距离取沿 j 的累计弧长 ``s``：抽头在域内是 ``|s[j+n,k] - s[j,k]|``；抽头落在域外
    （随机延拓的那 ``half`` 行）时，按首行（往下）或末行（往上）的间距 ``dn`` 往外线性延拓。
    权重 ``exp(-pi*dist/ly[j])``，逐点归一化到平方和为 1：一遍 :func:`jax.lax.scan` 对 ``n``
    循环，同时累加 ``Σ w_n·行`` 和 ``Σ w_n²``，最后相除。

    展向（k，周期）：行 ``j`` 上 ``k`` 和 ``k'`` 的圆弧距离取短的那一段 ``d``；所有周期镜像
    加满的核是 ``(exp(-pi*d/lz) + exp(-pi*(period-d)/lz)) / (1 - q)``，常数因子在归一化时
    被吃掉，所以只留分子两项。按 ``k`` 归一化到平方和为 1，再和这一行的场做矩阵乘；对 ``j``
    用 :func:`jax.lax.scan` 循环，每行现算一个 ``(nk, nk)`` 的矩阵，不存 ``(nj, nk, nk)``
    整份。
    """
    nj = rf.shape[1] - 2 * half
    j_idx = jnp.arange(nj)

    def normal_body(acc, n):
        # n 是抽头的偏移（整数，-half..half）；权重按到抽头的实际距离算
        weight = _normal_weights(s, dn, ly, n)                       # (nj, nk)，ly 是每一行的
        rows = jnp.take(rf, j_idx + half + n, axis=1)                # rf 的第 j+half+n 行
        return (acc[0] + weight * rows, acc[1] + weight ** 2), None

    zeros = jnp.zeros((rf.shape[0], nj, rf.shape[2]))
    (sum_wr, sum_wsq), _ = jax.lax.scan(normal_body, (zeros, zeros), jnp.arange(-half, half + 1))
    rfy = sum_wr / jnp.sqrt(sum_wsq)

    def span_body(_, j):
        return None, rfy[:, j, :] @ _span_kernel(arc, period, lz, j).T

    _, rows = jax.lax.scan(span_body, None, jnp.arange(nj))
    return jnp.swapaxes(rows, 0, 1)                                # (m, nj, nk)


def _initial_filter(rf, s, dn, ly, arc, period, lz, half, s_x, dx0, dx1, lx, half_x, amat):
    """初场扰动的三遍卷积，
    每一遍都按点归一化到平方和为 1，然后沿展向减均值、除以中心化以后的均方根。

    法向（j）的核和入口完全一样（:func:`_spatial_filter` 里 ``normal_body`` 那一段的式子）：
    对所有 i 面用入口面的权重（``s``、``dn``、``ly``），随机场在 j 的两头各多 ``half`` 行，
    就是延拓用的随机数。流向（i）的核是 ``exp(-pi*dist_x/lx[j])``，``dist_x`` 是沿 i 的实际
    距离（``s_x`` 累计弧长；抽头落在第一个面以外按 ``dx0``、最后一个面以外按 ``dx1`` 往外
    延），随机场在 i 的两头各多 ``half_x`` 个面。展向（k）和入口一样：每一行 ``j`` 一个
    ``(nk, nk)`` 的矩阵（周期镜像两项和，按 k 归一化），对所有 ``(i, j)`` 做矩阵乘。

    应力全 0 的行（壁面那一行）和整列没有贡献的分量（``amat`` 的列 l 在这一行对所有 m 都是
    0，比如 ``ww=0`` 的合法目标：Cholesky 的第 3 列整列是 0）豁免：不查退化，``ran`` 在这
    些上面置 0（不然 ``NaN × 0 = NaN`` 会漏进乘 Cholesky 的结果）。交回乘 Cholesky 以前的
    随机场 ``(3, ni, nj, nk)``、退化列的标记 ``(3, ni, nj)`` 和退化观察到的种类：一列算
    退化，是它的均方根不是有限数、不大于 0（全 0 的一列两个均方根都是 0，只比 ``64·eps``
    的比值拦不住），还是小于减均值以前均方根的 ``64·eps`` 倍（展向点少、``Lz`` 比周期大
    很多时卷积沿展向几乎是常数，减完均值一除就是 NaN）——kind 取 1、2、3，没标的列无意义。
    全是 jnp 运算，能在 jit 里编。
    """
    nj, nk = s.shape[0], s.shape[1]
    ni = s_x.shape[0]
    j_idx = jnp.arange(nj)
    i_idx = jnp.arange(ni)
    # 豁免的一类列：整列没有贡献——amat 的列 l 在这一行对所有 m 都是 0。全零应力的行
    # （壁面那一行）三个分量都是死列，天然包含在内；``ww=0`` 的合法目标也是（Cholesky 的
    # 第 3 列整列是 0，这个分量的随机场乘不出任何输出分量）：它的退化不该报，ran 也要
    # 置 0（不然 NaN × 0 = NaN 会漏进乘 Cholesky 的结果）。
    dead = jnp.all(amat == 0.0, axis=0)                              # (3, nj) 列 l 对所有 m 都是 0

    # 法向（j，非周期）：权重和入口同一套（_normal_weights），对所有 i 面共用。
    def normal_body(acc, n):
        weight = _normal_weights(s, dn, ly, n)                       # (nj, nk)
        rows = rf[:, :, j_idx + half + n, :]                         # (3, ni_x, nj, nk)，第 j 行取第 j+half+n 行
        return (acc[0] + weight * rows, acc[1] + weight ** 2), None

    zeros = (jnp.zeros((rf.shape[0], rf.shape[1], nj, nk), dtype=rf.dtype),
             jnp.zeros((nj, nk), dtype=rf.dtype))
    (sum_wr, sum_wsq), _ = jax.lax.scan(normal_body, zeros, jnp.arange(-half, half + 1))
    rfy = sum_wr / jnp.sqrt(sum_wsq)[None, None]                     # (3, ni_x, nj, nk)

    # 流向（i，非周期）：到抽头 n 的距离沿每条网格线自己的累计弧长算，域外按端头的间距延拓。
    def stream_body(acc, n):
        tap_i = i_idx + n
        tap_clamped = jnp.clip(tap_i, 0, ni - 1)
        dist_in = jnp.abs(s_x[tap_clamped] - s_x)                    # (ni, nj, nk) 抽头在域内
        dist_below = s_x - s_x[0:1] + (-tap_i[:, None, None]) * dx0[None]   # 首面以外按 dx0
        dist_above = s_x[ni - 1:ni] - s_x + (tap_i[:, None, None] - (ni - 1)) * dx1[None]
        dist = jnp.where(tap_i[:, None, None] < 0, dist_below,
                         jnp.where(tap_i[:, None, None] > ni - 1, dist_above, dist_in))
        weight = jnp.exp(-jnp.pi * dist / lx[None, :, None])         # (ni, nj, nk)，lx 每行一个
        rows = rfy[:, i_idx + half_x + n]                            # (3, ni, nj, nk)，第 i 面取第 i+half_x+n 面
        return (acc[0] + weight * rows, acc[1] + weight ** 2), None

    zeros_i = (jnp.zeros((rfy.shape[0], ni, nj, nk), dtype=rf.dtype),
               jnp.zeros((ni, nj, nk), dtype=rf.dtype))
    (sum_ir, sum_iw), _ = jax.lax.scan(stream_body, zeros_i, jnp.arange(-half_x, half_x + 1))
    fx = sum_ir / jnp.sqrt(sum_iw)[None]                             # (3, ni, nj, nk)

    def span_body(_, j):
        return None, fx[:, :, j, :] @ _span_kernel(arc, period, lz, j).T

    _, rows = jax.lax.scan(span_body, None, jnp.arange(nj))
    f = jnp.swapaxes(jnp.swapaxes(rows, 0, 1), 1, 2)                 # (3, ni, nj, nk)

    # 沿展向减均值、归一化：对每一个 (分量, i, j) 列，均方根对中心化以后的平方求平均开方
    # （不用 STREAmS 的 E[x²]−E[x]²，会丢有效位）。退化按观察到的种类记（1 不是有限数、
    # 2 不大于 0、3 落到舍入量级），报错时先说观察到的是什么。
    centered = f - jnp.mean(f, axis=-1, keepdims=True)
    rms_raw = jnp.sqrt(jnp.mean(f ** 2, axis=-1))                    # (3, ni, nj) 减均值以前
    rms = jnp.sqrt(jnp.mean(centered ** 2, axis=-1))
    finite, zero = ~jnp.isfinite(rms), rms <= 0.0
    degenerate = finite | zero | (rms < 64.0 * float(jnp.finfo(rf.dtype).eps) * rms_raw)
    kind = jnp.where(finite, 1, jnp.where(zero, 2, 3)).astype(jnp.int32)
    ran = centered / jnp.where(rms > 0.0, rms, 1.0)[..., None]
    ran = jnp.where(dead[:, None, :, None], 0.0, ran)                # 没有贡献的分量置 0
    return ran, degenerate & ~dead[:, None, :], kind


def _time_coeffs(dt, tau):
    """时间递推的系数：``a = exp(-pi*dt/(2*tau))``、``c = sqrt(-expm1(-pi*dt/tau))``。

    ``c`` 用 ``expm1`` 算，FP32 下 ``dt/tau`` 很小时也不会丢成 0；``a**2 + c**2 == 1``。
    """
    return jnp.exp(-jnp.pi * dt / (2.0 * tau)), jnp.sqrt(-jnp.expm1(-jnp.pi * dt / tau))


def history_primitives(history, cv):
    """四层鬼胞的历史（守恒量 ``(5, LAP, nj, nk)``）换回原始量里的速度和温度——搬历史时插值的
    就是这两样（:func:`advance` 第五步）。读回的检查（:func:`restore`）和推进共用这一段，
    在设备上算，两边换算的口径不会走样。"""
    velocity = history[1:4] / history[0]
    temperature = (history[4] / history[0] - 0.5 * jnp.sum(velocity ** 2, axis=0)) / cv
    return velocity, temperature


def initial_state(inlet: Inlet, seed) -> State:
    """起步的 :class:`State`：``vf`` 取一份空间滤波的结果（单位方差，不从零起步），四层鬼胞历史
    都用均值剖面填满；数组精度跟着 ``inlet.mean`` 的 dtype。"""
    plan = inlet.plan
    mean = jnp.asarray(inlet.mean)
    dtype = mean.dtype
    rho, u, v, w, t = (mean[index] for index in range(5))
    cv = inlet.cv
    # history 存的是守恒量：均值剖面先换成守恒量再沿 k 铺开。
    cons = jnp.stack([rho, rho * u, rho * v, rho * w,
                      rho * (cv * t + 0.5 * (u * u + v * v + w * w))])
    key, subkey = jax.random.split(jax.random.key(seed, impl="threefry2x32"))
    rf = jax.random.normal(subkey, (3, plan.nj + 2 * plan.half, plan.nk), dtype)
    vf = _spatial_filter(rf, jnp.asarray(plan.s, dtype), jnp.asarray(plan.dn, dtype),
                         jnp.asarray(plan.ly, dtype), jnp.asarray(plan.arc, dtype),
                         jnp.asarray(plan.period, dtype), jnp.asarray(plan.lz, dtype),
                         plan.half)
    history = jnp.broadcast_to(cons[:, None, :, None], (5, LAP, plan.nj, plan.nk))
    return State(vf=vf, key=key, history=history)


#: 初场扰动随机器的标签（ASCII "INIT"）：fold_in 进种子的 key。不能用 fold_in(key, 1)：
#: 在现在的 JAX（缺省的 threefry 分裂模式）里它就是入口第一次抽样用的那把 key，会和入口撞车。
INITIAL_TAG = 0x494E4954


def _returned_field_problems(cons, cv):
    """实际交出去的场的最后一道检查（traced 函数，包在 :data:`_RETURNED_FIELD_CHECK` 的 jit
    里）：取内区，照 :func:`boundary.primitive` 的换算口径（rho_safe 那一套）把温度恢复出来，
    查五个守恒量有限、密度为正、恢复的温度为正且有限。交回（坏点个数，第一个坏点在
    ``(8, nk, nj, ni)`` 里展平的位置）。"""
    inner = cons[:, LAP:-LAP, LAP:-LAP, LAP:-LAP]
    rho_safe = jnp.where(inner[0] > 0.0, inner[0], 1.0)
    vel = inner[1:4] / rho_safe
    t_back = (inner[4] - 0.5 * rho_safe * jnp.sum(vel ** 2, axis=0)) / (rho_safe * cv)
    bad = jnp.concatenate([(~jnp.isfinite(inner)).reshape(5, -1),
                           (inner[0] <= 0.0).reshape(1, -1),
                           (t_back <= 0.0).reshape(1, -1),
                           (~jnp.isfinite(t_back)).reshape(1, -1)],
                          axis=0).astype(jnp.int32).ravel()
    return jnp.sum(bad), jnp.argmax(bad)


_RETURNED_FIELD_CHECK = jax.jit(_returned_field_problems)


def initial_fluctuation(inlet: Inlet, cons, seed, amplitude, where="", case=None):
    """初场扰动：把一组三维滤波的脉动按入口面同一套公式叠到算例原有的
    初场上，交回叠好的守恒量。``cons`` 是带鬼胞的守恒量 ``(5, nk+2·LAP, nj+2·LAP, ni+2·LAP)``
    （轴是 5、k、j、i），只动内区，鬼胞不动；精度跟 ``cons`` 的 dtype。``inlet.stream`` 必须
    不是 ``None``——调用方（:mod:`runner`）只在从头算而且 ``digitalfilter.initial > 0`` 的时候
    调。生成（随机数、三遍卷积、归一化、乘 Cholesky、换原始量叠加）包进一个 jit，只跑一次；
    场能不能交出去由另一个小 jit 对**实际交出去的场**单独查（不要并进生成的那个：jit 里融合
    着算，检查读到的内能还没按算例的精度落盘，FP32 下信息还在，拦不住交出去以后的坏点）。

    随机器的 key 是 ``fold_in(key(seed), :data:`INITIAL_TAG`)``——不能用 ``fold_in(key, 1)``：在现在的
    JAX 里它就是入口第一次抽样用的那把 key（:func:`initial_state` 里 ``split`` 的第二个），
    会和入口撞车。``amplitude`` 是速度脉动的幅度系数（1 是目标雷诺应力的全幅）；
    ``where``、``case`` 只进报错消息。

    两处在主机上判、报 ``ConfigError``：展向归一化退化（生成的那遍交回标记、第一个坏点的
    展平位置和观察到的种类——见 :func:`_initial_filter`，说得出是哪个分量、哪个 ``(i, j)``、
    均方根是不是有限数/是 0/落到舍入量级），和交出去的场不可用（五个守恒量不是有限数、
    密度不正，或恢复出来的温度不正/不是有限数——说得出是哪一块的哪个 ``(i, j, k)``、哪个量）。
    """
    from . import runtime_config
    plan = inlet.plan
    stream = inlet.stream
    if stream is None:
        raise SetupError("initial_fluctuation needs the inlet's streamwise geometry "
                         "(digitalfilter.Inlet.stream); it is only built for a fresh start "
                         "with digitalfilter.initial > 0")
    cons = jnp.asarray(cons)
    dtype = cons.dtype
    ni = int(cons.shape[3]) - 2 * LAP
    key = jax.random.fold_in(jax.random.key(int(seed), impl="threefry2x32"), INITIAL_TAG)
    lx = np.asarray(plan.tau, dtype=np.float64) * plan.u0            # (nj,) 每行的 Lx

    @jax.jit
    def body(cons, key):
        s = jnp.asarray(plan.s, dtype)
        dn = jnp.asarray(plan.dn, dtype)
        ly = jnp.asarray(plan.ly, dtype)
        arc = jnp.asarray(plan.arc, dtype)
        period = jnp.asarray(plan.period, dtype)
        lz = jnp.asarray(plan.lz, dtype)
        amat = jnp.asarray(plan.amat, dtype)
        s_x = jnp.asarray(stream.s_x, dtype)
        dx0 = jnp.asarray(stream.dx0, dtype)
        dx1 = jnp.asarray(stream.dx1, dtype)
        # 1. 随机场：法向、流向两头各留延拓用的随机数。
        rf = jax.random.normal(key, (3, ni + 2 * stream.half_x,
                                     plan.nj + 2 * plan.half, plan.nk), dtype)
        # 2. 三遍卷积（法向 → 流向 → 展向），沿展向减均值、归一化。
        ran, degenerate, kind = _initial_filter(rf, s, dn, ly, arc, period, lz, plan.half,
                                                s_x, dx0, dx1, jnp.asarray(lx, dtype),
                                                stream.half_x, amat)
        # 3. 乘每一行的 Cholesky 矩阵，得速度脉动 (3, ni, nj, nk)，换到 (3, nk, nj, ni)。
        uf = jnp.transpose(jnp.einsum("mlj,lijk->mijk", amat, ran), (0, 3, 2, 1))
        # 4. 叠加：只动内区，鬼胞不动。原始量由 history_primitives 换（和推进同一套式子）。
        inner = cons[:, LAP:-LAP, LAP:-LAP, LAP:-LAP]                # (5, nk, nj, ni)
        rho = inner[0]
        vel, t_bar = history_primitives(inner, inlet.cv)
        ufl = amplitude * uf                                         # a·u′：幅度系数乘在脉动上
        u = vel[0] + ufl[0]
        v = vel[1] + ufl[1]
        w = vel[2] + ufl[2]
        if inlet.temperature == 0.0:
            # χ = 0：密度、温度原样不动（ρ̄·T̄/T̄ 会多出一位舍入），只更新动量和能量。
            t_new, rho_new = t_bar, rho
        else:
            t_new = t_bar - inlet.temperature * (inlet.gamma - 1.0) * inlet.ama ** 2 \
                * vel[0] * ufl[0]
            rho_new = rho * t_bar / t_new                            # 压力不变
        new_inner = jnp.stack([rho_new, rho_new * u, rho_new * v, rho_new * w,
                               rho_new * (inlet.cv * t_new + 0.5 * (u * u + v * v + w * w))])
        new_cons = cons.at[:, LAP:-LAP, LAP:-LAP, LAP:-LAP].set(new_inner)
        # 5. 生成这一遍只把退化列带出去（退化是核的事，和场的精度无关）；场能不能交出去
        #    由 _RETURNED_FIELD_CHECK 对实际交出去的场单独查（见函数 docstring）。
        deg = degenerate.astype(jnp.int32).ravel()
        deg_first = jnp.argmax(deg)
        return new_cons, jnp.sum(deg), deg_first, jnp.take(kind.ravel(), deg_first)

    new_cons, deg_count, deg_first, deg_kind = body(cons, key)
    if int(deg_count):
        m, i, j = np.unravel_index(int(deg_first), (3, ni, plan.nj))
        observed = {1: "its root-mean-square is not finite",
                    2: "its root-mean-square is zero",
                    3: "its root-mean-square is at the rounding level of the uncentered one",
                    }[int(deg_kind)]
        raise runtime_config.ConfigError(runtime_config.blame(
            None, "digitalfilter_initial",
            "the initial fluctuation is degenerate at component " + "uvw"[m]
            + f" and (i, j) = ({i}, {j}): {observed}; an all-zero random field, few spanwise "
            "points, or the target's Lz much longer than the spanwise period (which makes the "
            "spanwise kernel almost constant) can do this; reduce Lz or refine the spanwise mesh",
            case=case))
    bad_count, bad_first = _RETURNED_FIELD_CHECK(new_cons, inlet.cv)
    if int(bad_count):
        plane, rest = np.divmod(int(bad_first), plan.nk * plan.nj * ni)
        k, j, i = np.unravel_index(rest, (plan.nk, plan.nj, ni))
        if plane < 5:
            quantity, trouble = ("rho", "rho*u", "rho*v", "rho*w", "rhoE")[plane], "is not finite"
        else:
            quantity = ("rho", "T", "T")[plane - 5]
            trouble = ("is not positive", "is not positive", "is not finite")[plane - 5]
        prefix = f"{where}: " if where else ""
        raise runtime_config.ConfigError(runtime_config.blame(
            None, "digitalfilter_initial",
            f"{prefix}the field after adding the initial fluctuation is not usable at "
            f"(i, j, k) = ({i}, {j}, {k}): {quantity} {trouble}", case=case))
    return new_cons


def advance(inlet: Inlet, state: State, dt):
    """推进一个时刻，返回 ``(新的 State, plane, bad)``。

    一次做完五件事：新随机场、空间滤波（法向 + 展向）、时间递推、速度脉动和新的入口面、
    搬鬼胞历史。``plane (5, nj, nk)`` 是新的入口面的守恒量（依次 rho、rho*u、rho*v、rho*w、
    rhoE）。``bad (nj, nk)`` 是新入口面上温度非法（不大于 0 或不是有限数）的点的标记，给调用
    方在 χ 不为 0 时逐点判、再归约用。全是 jnp 运算，能被 ``jax.jit`` 整个编起来。
    """
    plan = inlet.plan
    dtype = state.vf.dtype
    s = jnp.asarray(plan.s, dtype)
    dn = jnp.asarray(plan.dn, dtype)
    ly = jnp.asarray(plan.ly, dtype)
    arc = jnp.asarray(plan.arc, dtype)
    period = jnp.asarray(plan.period, dtype)
    lz = jnp.asarray(plan.lz, dtype)
    amat = jnp.asarray(plan.amat, dtype)
    tau = jnp.asarray(plan.tau, dtype)
    gap = jnp.asarray(plan.gap, dtype)
    mean = jnp.asarray(inlet.mean)
    # 均值剖面每一行沿 k 广播成 (nj, 1)，和入口面的 (nj, nk) 对齐。
    rho_m, u_m, v_m, w_m, t_m = (mean[index][:, None] for index in range(5))
    cv = inlet.cv
    # 1. 新随机场。
    key, subkey = jax.random.split(state.key)
    rf = jax.random.normal(subkey, (3, plan.nj + 2 * plan.half, plan.nk), dtype)
    # 2. 空间滤波。
    f = _spatial_filter(rf, s, dn, ly, arc, period, lz, plan.half)
    # 3. 时间上的递推（在 vf 上做，和 Cholesky 矩阵无关）。
    a, c = _time_coeffs(dt, tau)
    vf = a[None, :, None] * state.vf + c[None, :, None] * f
    # 4. 速度脉动和新的入口面。
    uf = jnp.einsum("mlj,ljk->mjk", amat, vf)
    u = u_m + uf[0]
    v = v_m + uf[1]
    w = w_m + uf[2]
    t = t_m - inlet.temperature * (inlet.gamma - 1.0) * inlet.ama ** 2 * u_m * uf[0]
    rho = rho_m * t_m / t
    plane = jnp.stack([rho, rho * u, rho * v, rho * w,
                       rho * (cv * t + 0.5 * (u * u + v * v + w * w))])
    # 温度逐点判：不大于 0 或不是有限数都算非法（NaN 和 ±inf 的比较不牢靠，先判有限）
    bad = (~jnp.isfinite(t)) | (t <= 0.0)
    # 5. 搬鬼胞历史：往里挪一层，速度和温度线性插值，密度由行压力反算（每一层的 rho*T 都不变），
    #    插值完第 1..3 层换回守恒量。
    old_vel, old_t = history_primitives(state.history, cv)
    fracs = jnp.asarray(plan.u0, dtype) * dt / gap      # (3, nj, nk) 逐点的搬运比例
    layers = [jnp.stack([rho, u, v, w, t])]
    for g in (1, 2, 3):
        frac = fracs[g - 1]
        vel_g = old_vel[:, g] + frac * (old_vel[:, g - 1] - old_vel[:, g])
        t_layer = old_t[g] + frac * (old_t[g - 1] - old_t[g])
        layers.append(jnp.stack([rho_m * t_m / t_layer,
                                 vel_g[0], vel_g[1], vel_g[2], t_layer]))
    new_pr = jnp.stack(layers[1:], axis=1)                  # (5, LAP - 1, nj, nk) 第 1..3 层
    vel = new_pr[1:4]
    shifted = jnp.stack([new_pr[0], new_pr[0] * vel[0], new_pr[0] * vel[1], new_pr[0] * vel[2],
                         new_pr[0] * (cv * new_pr[4] + 0.5 * jnp.sum(vel ** 2, axis=0))])
    history = jnp.concatenate([plane[:, None], shifted], axis=1)
    return State(vf=vf, key=key, history=history), plane, bad


_ADVANCE_JIT = {}


def advance_compiled(inlet: Inlet, state: State, dt):
    """:func:`advance` 的 jit 包装：多块网格的宿主端逐段调度在 jit 外面调用 advance，
    每步两次的卷积扫描逐条派发很慢；同一份 Inlet 只编一次（缓存按对象身份记，连同 Inlet
    一起存着防止 id 复用）。单块整步 jit 里调用它就是普通的子函数调用。"""
    entry = _ADVANCE_JIT.get(id(inlet))
    if entry is None or entry[0] is not inlet:
        fn = jax.jit(lambda st, d: advance(inlet, st, d))
        entry = (inlet, fn)
        _ADVANCE_JIT[id(inlet)] = entry
    return entry[1](state, dt)


def key_data(key) -> np.ndarray:
    """:func:`jax.random.key_data`：key 的原始数据（uint32 数组），比较两个 key 或存盘用。"""
    return np.asarray(jax.random.key_data(key))


def key_from(data, impl):
    """:func:`jax.random.wrap_key_data`：从原始数据复原一个 key（``impl`` 取 ``key.impl``）。"""
    return jax.random.wrap_key_data(data, impl=impl)


def fingerprint(*pieces) -> str:
    """把数组、整数和标量哈希成十六进制指纹（sha256），续算时核对入口的参数没换。

    数组先转成 float64 的连续数组再取字节：FP32 和 FP64 的运行算出同一个指纹；
    整数按 int64、其余标量按 float64 取字节。"""
    hasher = hashlib.sha256()
    for piece in pieces:
        if isinstance(piece, (int, np.integer)):
            hasher.update(np.asarray(piece, dtype=np.int64).tobytes())
        elif isinstance(piece, (float, np.floating)):
            hasher.update(np.asarray(piece, dtype=np.float64).tobytes())
        else:
            hasher.update(np.ascontiguousarray(np.asarray(piece, dtype=np.float64)).tobytes())
    return hasher.hexdigest()


#: 检查点里数字滤波状态的三个附加数组（``src/io.py`` 也认 ``_df_`` 开头的名字）
DF_ARRAYS = ("_df_vf", "_df_history", "_df_key")


def to_checkpoint(state: State, inlet: Inlet):
    """给检查点的两样：附加数组 {``_df_vf``、``_df_history``、``_df_key``}（取回主机的 numpy）和
    ``_meta`` 的 ``digitalfilter`` 一节（版本号、三段参数指纹、布局、精度和决定滤波行为的
    参数；PRNG 实现记名字，读回用 :func:`key_from` 复原）。"""
    return ({"_df_vf": np.asarray(state.vf), "_df_history": np.asarray(state.history),
             "_df_key": key_data(state.key)},
            {"version": 1, **(inlet.identity or {}),
             "nj": int(inlet.plan.nj), "nk": int(inlet.plan.nk), "half": int(inlet.plan.half),
             "u0": float(inlet.plan.u0), "temperature": float(inlet.temperature),
             "dtype": str(np.asarray(state.vf).dtype), "impl": jax.random.key_impl(state.key)})


def _is_integer(value) -> bool:
    """``value`` 是不是真正的整数：Python 或 NumPy 的整数类型。``True`` 不算（``True == 1``），
    ``1.0`` 也不算——程序写进检查点的本来就是整数，出来别的类型说明文件被改过。"""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


@jax.jit
def temperature_count(bad_mid, bad_end):
    """把中点和终点两份入口面上的温度标记 ``(2, nj, nk)`` 归成两个标量：非法点的个数、第一个
    非法点在这两份里展平的位置（个数为 0 时位置没有意义）。在 jit 里做，推进循环拿到以后
    由 ``advance.temperature_violation`` 解出阶段和行。用 int32：个数最多 ``2·nj·nk``，
    展平位置也是这个量级，关着 x64 跑 FP32 的算例时不用把 int64 降精度。"""
    flat = jnp.stack([bad_mid, bad_end]).astype(jnp.int32).ravel()
    return jnp.sum(flat), jnp.argmax(flat)


def restore(arrays, info, inlet: Inlet) -> State:
    """从检查点读回入口的状态；和这一次的 :class:`Inlet` 对不上、或者状态本身坏了，
    报 ``ConfigError``。

    核对三段指纹（kernel/mean/params：均值剖面、目标文件、网格、u0、温度系数和物性换了
    任何一样都对不上）、这一节的版本号和半宽是整数（半宽还要等于这一次的）、
    ``_df_vf``/``_df_history`` 的形状和精度（是浮点数组才查有限值）、key 的形状和类型；
    历史里不许有次正规数，换回原始量（:func:`history_primitives`，和推进共用、在设备上按
    运行精度算）以后速度和温度要是有限数、密度和温度要是正的。对不上就报：原因里写
    restart，提示用 ``time.restart`` 换一张检查点或者从头算。key 用 ``info["impl"]`` 记的
    PRNG 实现的名字复原（名字不认识也报同样的错）。"""
    from . import runtime_config
    plan = inlet.plan
    dtype = np.asarray(inlet.mean).dtype
    identity = inlet.identity or {}
    mismatched = [section for section in ("kernel", "mean", "params")
                  if info.get(section) != identity.get(section)]
    if mismatched:
        raise runtime_config.ConfigError(runtime_config.blame(
            None, "boundary_inflow",
            "the digital-filter inlet state in the restart checkpoint was computed with another "
            "set of parameters; these fingerprints differ: " + ", ".join(mismatched)
            + "; a restart needs the same mean profile, target file, mesh, u0, temperature "
            "coefficient and physics as the run that wrote the checkpoint, or drop time.restart "
            "to start the inlet anew"))
    problems = []
    version = info.get("version")
    if not _is_integer(version) or version != 1:
        problems.append(f"the checkpoint's digitalfilter section has version {version!r}, "
                        "this program expects version 1")
    impl = info.get("impl")
    if impl != "threefry2x32":
        problems.append(f"the checkpoint's PRNG implementation is {impl!r}, this program "
                        "expects 'threefry2x32'")
    for name, shape in (("_df_vf", (3, plan.nj, plan.nk)),
                        ("_df_history", (5, LAP, plan.nj, plan.nk))):
        array = np.asarray(arrays[name])
        if array.shape != shape:
            problems.append(f"{name} has shape {array.shape}, this run needs {shape}")
        if array.dtype != dtype:
            problems.append(f"{name} holds {array.dtype} arrays, this run is {dtype}")
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            problems.append(f"{name} holds NaN or infinity")
    key_array = np.asarray(arrays["_df_key"])
    if key_array.shape != (2,) or key_array.dtype != np.uint32:
        problems.append(f"_df_key has shape {key_array.shape} and dtype {key_array.dtype}, "
                        "this run needs shape (2,) with dtype uint32")
    half_raw = info.get("half")
    if not _is_integer(half_raw) or half_raw != int(plan.half):
        problems.append(f"the checkpoint was written with half={half_raw!r}, "
                        f"this run has half={plan.half}")
    history = np.asarray(arrays["_df_history"])
    if not problems:
        # 次正规数（非零、绝对值小于这个精度最小的正规数）直接拒。正常的历史是 O(1) 的量，只可能来自坏
        # 文件；而各后端对它们的处理不一致——有的运算把它当零，推进时 rho*u/rho 成了 0/0，这里不管
        # 怎么算都看不出来。
        smallest = np.finfo(dtype).tiny
        if np.any((history != 0.0) & (np.abs(history) < smallest)):
            problems.append(f"_df_history holds subnormal numbers (non-zero with a magnitude below "
                            f"{smallest:.6g}, the smallest normal number of {dtype}), which some "
                            "devices treat as zero")
    if not problems:
        # 历史换回原始量：和推进共用 history_primitives，在设备上、按运行精度算（FP64 下过得去、FP32
        # 推进却溢出的历史在这里露馅）。
        velocity, temperature = history_primitives(jnp.asarray(history, dtype=dtype), inlet.cv)
        velocity, temperature = np.asarray(velocity), np.asarray(temperature)
        rho = history[0]
        if np.any(rho <= 0.0) or np.any(temperature <= 0.0):
            problems.append("the saved history converts to non-positive density or temperature")
        if not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(temperature)):
            problems.append("the saved history converts to non-finite velocity or temperature")
    if problems:
        raise runtime_config.ConfigError(runtime_config.blame(
            None, "boundary_inflow",
            "the digital-filter inlet state in the restart checkpoint does not match this run: "
            + "; ".join(problems)
            + "; use time.restart to pick another checkpoint, or start the run anew"))
    try:
        key = key_from(arrays["_df_key"], impl)
    except (ValueError, TypeError) as exc:
        raise runtime_config.ConfigError(runtime_config.blame(
            None, "boundary_inflow",
            "the digital-filter inlet state in the restart checkpoint cannot be restored: the "
            f"PRNG implementation recorded in the checkpoint ({impl!r}) is not known "
            f"to this jax ({exc}); use time.restart to pick another checkpoint, or start the "
            "run anew")) from exc
    return State(vf=jnp.asarray(arrays["_df_vf"], dtype=dtype),
                 key=key,
                 history=jnp.asarray(arrays["_df_history"], dtype=dtype))
