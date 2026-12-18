"""时间平均。

配置组 ``statistics``：``istride``（几步采一个样本）、``time_mean``（从什么时候开始采）。全局步号能被
``istride`` 整除、且时间过了 ``time_mean`` 的那一步采一个样本。只做时间平均，不做空间平均，也不做 RMS
：结果是每块一个平均场 ρ、u、v、w、T，内区，形状同检查点。

存检查点的步写一次 ``<前缀>_FILEm.npz``：就是那张
检查点里的和除以样本数；没采过样本的存盘步不写。``b0``、``b1``… 是各块的平均，精度跟着算例；``_meta`` 记检查点的
步号、样本数、首末样本的时间、``istride``、``time_mean``；带块清单。先写临时文件、写完才替换。

累加状态跟着检查点走：开了统计的运行写检查点时多写每个块一个和（``_mean0``、``_mean1``…）和 ``_meta`` 里的
``statistics`` 一节。续算默认读回来接着累加，从任何一张检查点续算都接得上；检查点里没有这一项就从零开始；
``time.resetmean`` 为 ``true`` 时不读旧的（:func:`restore`）。启用统计的续算里，这一节和全套数组必须成对
出现，累加和是有限的 float32 或 float64，首末样本的时间落在 0 和检查点自己的时间之间。

和在显卡上累加、不出显卡，精度跟着算例：FP64 的算例用 float64，FP32 的算例直接用 float32，不转 float64
。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from . import io


@dataclass(frozen=True)
class Plan:
    """这一次运行的采样计划：每 ``stride`` 步一个样本，从过了 ``start`` 的第一个这样的步开始。"""

    stride: int
    start: float


@dataclass
class Accumulator:
    """各块原始量的和（在显卡上，精度跟着算例）、样本数和首末样本的时间。"""

    sums: dict = field(default_factory=dict)      # {块号: (5, nk, nj, ni)}
    samples: int = 0
    first_t: float | None = None
    last_t: float | None = None


@dataclass(frozen=True)
class Running:
    """挂在那一次运行上的采样计划和累加器。"""

    plan: Plan
    acc: Accumulator


def plan_for(args) -> Plan | None:
    """从参数里读出采样计划；没配 ``statistics`` 就是 ``None``。"""
    if getattr(args, "statistics_stride", None) is None:
        return None
    return Plan(stride=args.statistics_stride, start=args.statistics_start)


def due(plan, step, t) -> bool:
    """第 ``step`` 步（已经算完、到达 ``t``）采不采样。"""
    slack = 1e-9 * (abs(t) + plan.start)        # 累加步长的舍入不该让正好到点的那一步晚一步
    return step % plan.stride == 0 and t >= plan.start - slack


def update(acc: Accumulator, fields: dict, t, count=True) -> Accumulator:
    """采一个样本：``fields`` 是 {块号: 这一块内区的原始变量 (5, nk, nj, ni)}，原样加到和上。

    推进循环传进来的是它在显卡上换算好的设备数组（``jnp.asarray`` 对设备数组原样返回），和
    也留在显卡上，每采一个样本不出显卡；精度固定 float32。

    ``count=False`` 时只累加、不记样本数和时间——按块转换的调用方逐块累加，全部块做完以后
    用 :func:`finish_sample` 记一次，这样样本数不会按块数重复计。"""
    for index, primitive in fields.items():
        value = jnp.asarray(primitive, dtype=jnp.float32)     # 统计固定单精度
        acc.sums[index] = value if index not in acc.sums else acc.sums[index] + value
    if count:
        finish_sample(acc, t)
    return acc


def finish_sample(acc: Accumulator, t) -> Accumulator:
    """一个样本的全部块都累加完以后调一次：记样本数和首末时间。"""
    acc.samples += 1
    acc.last_t = t
    if acc.first_t is None:
        acc.first_t = t
    return acc


def mean(acc: Accumulator) -> dict:
    """各块的平均 {块号: 数组，精度跟着算例}，在主机上：显卡上的和先除再传回；一个样本都没采过是空的。"""
    return {index: np.asarray(total / acc.samples, dtype=np.float32)
            for index, total in acc.sums.items()}


def save(out_dir, prefix, step, acc: Accumulator, listing, plan: Plan) -> str:
    """写 ``<前缀>_FILEm.npz``：第 ``step`` 步的检查点里的和除以样本数。布局同检查点，读回也用
    ``io.load_checkpoint``。"""
    path = f"{out_dir}/{prefix}_FILEm.npz"
    fields = {f"b{index}": field for index, field in mean(acc).items()}
    io.save_checkpoint(path, fields, {
        "step": step, "samples": acc.samples, "first_t": acc.first_t, "last_t": acc.last_t,
        "istride": plan.stride, "time_mean": plan.start}, blocks=listing, atomic=True)
    return path


def to_checkpoint(acc: Accumulator) -> tuple[dict | None, dict | None]:
    """给检查点的两样：多写的数组 {``_mean块号``: 和} 和 ``_meta`` 里的 ``statistics`` 一节；没采过样本
    的累加器两样都是 ``None``，检查点和没开统计时一样。"""
    if not acc.samples:
        return None, None
    extra = {f"_mean{index}": np.asarray(total, dtype=np.float32)
             for index, total in acc.sums.items()}
    return extra, {"samples": acc.samples, "first_t": acc.first_t, "last_t": acc.last_t}


def restore(path, blocks, acc: Accumulator, sources=None) -> Accumulator:
    """续算时从检查点读回累加状态。没有这一项（没开统计的运行写的、Step 6 以前写的）就用给的新累加器，
    从零开始。

    启用统计的续算不许悄悄丢历史、也不许读错时钟：``_meta`` 里的 ``statistics`` 一节
    和全套 ``_meanN`` 数组必须成对出现（显式写 ``null`` 也算有这一节，写入口从不写 null），累加和是有限的
    float32 或 float64，首末样本的时间落在 ``0`` 和检查点自己的时间 ``t`` 之间。给了 ``time.resetmean`` 的
    续算不走这里，坏的一律允许丢弃。
    """
    from . import runtime_config

    def refuse(what):
        raise runtime_config.ConfigError(runtime_config.blame(
            sources, "statistics_stride", f"{what}; start the averages anew with time.resetmean"))

    def is_number(value):
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and np.isfinite(value))

    try:
        meta = io.load_meta(path)
        loaded = io.load_mean(path)
    except io.CheckpointError as exc:
        refuse(f"the restart checkpoint's time averages cannot be read ({exc})")
    if loaded is None:
        if "statistics" in meta:
            # 一节在（哪怕显式写 null，写入口从不写 null）、数组不在：接着平均会把历史悄悄丢掉，当坏文件拒
            refuse("the restart checkpoint records time averages in _meta but holds none of the "
                   "_meanN arrays")
        return acc
    sums, info = loaded
    if len(sums) != len(blocks):
        refuse(f"the restart checkpoint holds the time averages of {len(sums)} block(s) but this "
               f"run has {len(blocks)}")
    # 样本数是正整数、首末时间是有限数、累加和全部有限：缺一项或坏了都不能悄悄接着平均
    if (not isinstance(info, dict)
            or not (isinstance(info.get("samples"), int) and not isinstance(info["samples"], bool)
                    and info["samples"] > 0)
            or not is_number(info.get("first_t")) or not is_number(info.get("last_t"))):
        refuse("the restart checkpoint's time-average section is missing or damaged (samples, "
               "first_t, last_t)")
    # 首末样本的时间必须落在 0 和检查点自己的时间之间：倒挂、负的、超出检查点时间的都不能接着平均
    clock = meta.get("t")
    if not is_number(clock):
        refuse("the restart checkpoint records no finite time t; its time averages cannot be "
               "checked against it")
    if not (0 <= info["first_t"] <= info["last_t"] <= clock):
        refuse(f"the restart checkpoint's time averages span {info['first_t']!r} to "
               f"{info['last_t']!r}, which is not within 0 and the checkpoint's time {clock!r}")
    for index, total in enumerate(sums):
        grid = blocks[index].grid
        if total.shape != (5, grid.nk, grid.nj, grid.ni):
            refuse(f"the time average of block {index} in the restart checkpoint has shape "
                   f"{total.shape}, but this block's interior is {(5, grid.nk, grid.nj, grid.ni)}")
        if not np.isfinite(total).all():
            refuse(f"the time average of block {index} in the restart checkpoint holds non-finite "
                   "values")
    placed = {}
    for index, total in enumerate(sums):
        array = np.asarray(total, dtype=np.float32)
        device = getattr(blocks[index], "device", None)
        # 多卡：读回的累加和直接放到这一块自己的设备上，第一次累加不用跨设备
        placed[index] = array if device is None else jax.device_put(array, device)
    return Accumulator(sums=placed, samples=info["samples"],
                       first_t=info["first_t"], last_t=info["last_t"])
