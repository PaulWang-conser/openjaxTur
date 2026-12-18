"""Two-float（双字）状态表示：把每个状态变量存成两个 FP32 的无求值和。

背景（Barad 2026, arXiv:2611.05365）：显式时间推进里，唯一随步长加密而增长的舍入误差是
**状态存储**的舍入。它表现为一个 1/Δt 的强迫项，量级由存储值的 ulp 决定、与信号大小无关，
且符号被"增量大小"或"格式系数的舍入"固定住，于是按步数线性累积而不是随机游走。

补救办法是只把**状态**存宽，算术不宽：每个状态量存成 u = hi + lo，其中
hi = fl(hi + lo)、|lo| <= 0.5*ulp(hi)。hi 就是原来那个 FP32 数组——通量核、
边界条件、交换、I/O 全都读它，一行不改；lo 存单次 FP32 store 会丢掉的那部分。
两者合计约 48 位有效数字（FP32 是 24 位，FP64 是 53 位）。

全部更新用无误差变换（error-free transformation）完成，**没有一条 FP64 指令**：

    TwoSum(a, b)  -> (s, e):  s = fl(a+b), e = (a-(s-(s-a))) + (b-(s-a))     s+e = a+b 精确
    TwoProd(a, b) -> (p, e):  p = fl(a*b), e = fma(a, b, -p)                 p+e = a*b 精确

TwoSum 不要求 |a| >= |b|（动量分量会穿过零，这一点必须有）；Fast2Sum 要求
|a| >= |b|，只在算法证明允许的地方用。

成本（论文实测口径）：一次 pair 加法 20 个 FP32 操作；系数 pair 乘状态 pair 7 个
（1 次 TwoProd + 2 个 fma 处理交叉项 + 1 次 Fast2Sum 重整化）。

**系数必须是编译期常量 pair**：(np.float32(1/3), np.float32(1/3 - float(np.float32(1/3))))。
对已经舍入过的 FP32 标量现做 split 只能得到 lo = 0，精确化就白做了——见 COEFFS。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

#: Dekker 分裂常数：FP32 尾数 24 位，取 2^ceil(24/2)+1 = 2^12+1。
#: 只在没有 fma 的平台上用（见 two_prod）。
SPLITTER = np.float32(4097.0)

#: 当前 JAX 是否提供融合乘加原语。部分 JAX 版本没有 jax.lax.fma，
#: 此时 two_prod 走 Dekker 分裂，交叉项用无误差乘法累加，保持 two-float 精度。
_LAX_FMA = getattr(jax.lax, "fma", None)


def _mul_add_exact(acc, a, b):
    """计算 acc + a * b，乘积的舍入误差也保留下来。

    没有 jax.lax.fma 时的回退：用 :func:`two_prod_dekker` 把乘积分成
    p + e，再把 p、e 依次加进 acc。只在一次 pair 乘法里调用，成本高于
    单条 fma，但精度只差最后一次加法舍入。
    """
    p, pe = two_prod_dekker(a, b)
    s, se = two_sum(acc, p)
    return s + (se + pe)


def two_sum(a, b):
    """无误差加法：返回 (s, e)，满足 s + e == a + b 精确成立。

    不要求 |a| >= |b|。s 是正确舍入的和，e 是舍掉的那部分（可正可负）。
    6 个 FP32 操作。
    """
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def fast_two_sum(a, b):
    """|a| >= |b| 时的无误差加法，3 个操作。前提不满足时结果不精确。

    只在 Joldes 等人的 pair 算法内部、其证明允许的地方用。
    """
    s = a + b
    e = b - (s - a)
    return s, e


def two_prod(a, b):
    """无误差乘法：返回 (p, e)，满足 p + e == a * b 精确成立。

    有 jax.lax.fma 时用 e = fma(a, b, -p) 一步给出乘积的舍入残差；
    没有时退回 Dekker 分裂的 :func:`two_prod_dekker`。
    """
    if _LAX_FMA is not None:
        p = a * b
        e = _LAX_FMA(a, b, -p)
        return p, e
    return two_prod_dekker(a, b)


def split(a):
    """Dekker 分裂：a = hi + lo，两者各占 12 位尾数，hi 的低 12 位为零。

    没有 fma 时的 TwoProd 备选路径；本包有 fma，一般不用。
    """
    c = a * SPLITTER
    hi = c - (c - a)
    lo = a - hi
    return hi, lo


def two_prod_dekker(a, b):
    """不用 fma 的 TwoProd（Dekker 分裂 + 6 次乘加）。给没有 fma 的平台兜底。"""
    p = a * b
    ah, al = split(a)
    bh, bl = split(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def split_value(value):
    """把一个（宽精度算出的）值归一化拆成 pair：hi = fl(v)、lo = fl(v - hi)。

    这个拆分是**精确的**：hi + lo 还原 v 到 hi 的精度以上。但注意
    v 本身如果已经是 FP32，lo 恒为零——所以系数不能用这个函数现拆，
    要用 COEFFS 里的编译期常量。
    """
    hi = value.astype(jnp.float32)
    lo = (value - hi).astype(jnp.float32)
    return hi, lo


def pair_add(a, b):
    """两个 pair 相加：(ah, al) + (bh, bl)，返回归一化的 (hi, lo)。

    20 个 FP32 操作（论文口径）。先对高位做 TwoSum，再对低位求和，
    最后把低位折回并重整化。
    """
    ah, al = a
    bh, bl = b
    s, e = two_sum(ah, bh)
    t, f = two_sum(al, bl)
    e = e + t
    s, e = fast_two_sum(s, e)
    e = e + f
    return fast_two_sum(s, e)


def pair_mul_coeff(coeff, value):
    """系数 pair × 状态 pair：(ch, cl) * (vh, vl)，返回 (hi, lo)。

    7 个 FP32 操作：高位 TwoProd，两个 fma 处理交叉项，一次 Fast2Sum 重整化。
    """
    ch, cl = coeff
    vh, vl = value
    p, e = two_prod(ch, vh)
    if _LAX_FMA is not None:
        e = _LAX_FMA(ch, vl, e)
        e = _LAX_FMA(cl, vh, e)
    else:
        e = _mul_add_exact(e, ch, vl)
        e = _mul_add_exact(e, cl, vh)
    return fast_two_sum(p, e)


def pair_mul_scalar(scalar, value):
    """FP32 标量 × pair：scalar * (vh, vl)，返回 (hi, lo)。

    dt * L 这种用：dt 是单个 float，L 是 pair 时走这里。
    """
    vh, vl = value
    p, e = two_prod(scalar, vh)
    if _LAX_FMA is not None:
        e = _LAX_FMA(scalar, vl, e)
    else:
        e = _mul_add_exact(e, scalar, vl)
    return fast_two_sum(p, e)


def pair_from_f32(value):
    """单 FP32 值升成 pair（lo = 0）。给"从旧检查点读回"这类路径用。"""
    return value, jnp.zeros_like(value)


def _const_pair(numerator, denominator):
    """编译期算出一个有理系数的 pair：hi = fl32(q)、lo = fl32(q - hi)。

    用 Python 的 float64 算 q 再拆，这样 lo 拿得到真实的低位；
    若先转 FP32 再拆，lo 必然是 0。用主机 np.float32 保存，避免导入时在默认设备 0 上分配缓冲。
    """
    q = float(numerator) / float(denominator)
    hi = np.float32(q)
    lo = np.float32(q - float(hi))
    return (hi, lo)


#: SSPRK(3,3) 的 Shu-Osher 系数，以编译期 pair 保存。
#: 论文 2.6 节：FP32 的 1/3 与 2/3 之和是 1 + 2^-25，这个缺陷在增量形式里
#: 乘的是增量、在 Shu-Osher 形式里乘的是状态本身；存成 pair 后缺陷降到 2^-49。
COEFFS = {
    "three_quarters": _const_pair(3, 4),      # 0.75
    "one_quarter": _const_pair(1, 4),         # 0.25
    "one_third": _const_pair(1, 3),           # 1/3
    "two_thirds": _const_pair(2, 3),          # 2/3
    "one_sixth": _const_pair(1, 6),           # 1/6
}
