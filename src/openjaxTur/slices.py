"""切片保存。

配置组 ``collection``：``N_coll`` 种切片，每种一份块号和区间（``slices`` 列表，每项 ``iblk``、
``ib``、``ie``、``jb``、``je``、``kb``、``ke``）。取片的目标时刻是 ``time_coll``、
``time_coll + stridecoll·dt``……每一步算完，看这一步实际到达的时间越过了下一个目标没有，越过的
那一步把每种各取一片，一直取到算完，没有总片数的上限。按实际到达的时间判，不按步号。
块号从 0 起（块的顺序），下标从 1 起的闭区间，只数内区。

**每种切片一个文件，逐步累加**：``<前缀>-slice-<种类号>.bin`` 装该种类的
所有时间步（每帧是内区原始变量 (5, kj, ji, ii) 的 float32，按步顺序首尾相接），
``<前缀>-slice-<种类号>.json`` 是索引：形状、帧数、每帧的步号/时间/偏移。不同种类仍分开存。
读取用 :func:`load`（按偏移 memmap，不整份读进内存）。

配置本身的校验在 :mod:`runtime_config`；块号和区间在 :func:`check`，启动时做。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

from . import io, runtime_config


@dataclass(frozen=True)
class Window:
    """一种切片：``kind`` 是种类号（从 0 起），``block`` 是块号（从 0 起），其余是内区的下标，
    从 1 起的闭区间。"""

    kind: int
    block: int
    ib: int
    ie: int
    jb: int
    je: int
    kb: int
    ke: int


@dataclass(frozen=True)
class Plan:
    """这一次运行的取片计划：目标时刻是 ``start + k·stride·dt``（k = 0, 1, 2…）。"""

    start: float
    stride: int
    dt: float
    windows: tuple[Window, ...]


def plan_for(args) -> Plan | None:
    """从参数里读出取片计划；没配 ``collection`` 就是 ``None``。"""
    listed = getattr(args, "collection_slices", None)
    if listed is None:
        return None
    return Plan(start=args.collection_time, stride=args.collection_stride, dt=args.dt,
                windows=tuple(Window(kind=index, block=item["iblk"],
                                    **{key: item[key] for key in ("ib", "ie", "jb", "je", "kb", "ke")})
                             for index, item in enumerate(listed)))


def _reached(plan, t) -> int:
    """到时刻 ``t`` 为止已经越过的目标时刻的个数；0 就还没开始取片。"""
    period = plan.stride * plan.dt
    slack = 1e-8 * (abs(t) + period)
    if t < plan.start - slack:
        return 0
    count = (t + slack - plan.start) / period + 1
    return 2 ** 53 if count > 2 ** 53 else int(count)


def due(plan, t, previous) -> bool:
    """这一步算完到达 ``t``（上一步到达的是 ``previous``）取不取片：越过了一个新的目标时刻就取。"""
    return _reached(plan, t) > _reached(plan, previous)


def check(plan, blocks, sources=None) -> None:
    """块号和区间对着这一次的块核一遍。"""
    for window in plan.windows:
        tag = f"collection.slices[{window.kind}]"
        if window.block >= len(blocks):
            raise runtime_config.ConfigError(runtime_config.blame(
                sources, "collection_slices",
                f"{tag}.iblk = {window.block} but this run has only {len(blocks)} block(s), "
                "numbered from 0"))
        grid = blocks[window.block].grid
        for name, low, high, size in (("i", window.ib, window.ie, grid.ni),
                                      ("j", window.jb, window.je, grid.nj),
                                      ("k", window.kb, window.ke, grid.nk)):
            if not 1 <= low <= high <= size:
                raise runtime_config.ConfigError(runtime_config.blame(
                    sources, "collection_slices",
                    f"{tag}: the {name} range {low}..{high} must lie within the interior 1..{size} "
                    f"of block {window.block} (indices start at 1, closed interval)"))


def window_field(cons, grid, window, params):
    """一块上这一片窗口的原始变量 (5, kj, ji, ii)：只把含鬼胞的守恒量里窗口那一块换成原始量，
    不换算整块；窗口在设备上就切好、换算好，一次取回这一片。"""
    inner = grid.inner()
    window_slice = tuple(slice(base.start + low - 1, base.start + high)
                         for base, low, high in zip(inner[1:], (window.kb, window.jb, window.ib),
                                                     (window.ke, window.je, window.ie)))
    return np.array(io.primitive_array(cons[(slice(None),) + window_slice], params))


def index_path(out_dir, prefix, kind) -> str:
    return f"{out_dir}/{prefix}-slice-{kind}.json"


def data_path(out_dir, prefix, kind) -> str:
    return f"{out_dir}/{prefix}-slice-{kind}.bin"


def load(out_dir, prefix, kind):
    """读回一种切片的全部帧：返回 ``(frames, frames_meta)``。

    ``frames`` 是 (n, 5, kj, ji, ii) 的 memmap（float32），``frames_meta`` 是索引里每帧的
    {step, t, dt, offset} 列表。文件不存在或索引为空返回 ``(None, [])``。
    """
    jpath = index_path(out_dir, prefix, kind)
    if not os.path.exists(jpath):
        return None, []
    with open(jpath, encoding="utf-8") as fh:
        index = json.load(fh)
    frames_meta = index.get("frames", [])
    if not frames_meta:
        return None, []
    shape = tuple(index["shape"])
    dpath = data_path(out_dir, prefix, kind)
    frames = np.memmap(dpath, dtype=np.float32, mode="r", offset=0,
                       shape=(len(frames_meta),) + shape)
    return frames, frames_meta


def save(out_dir, prefix, step, t, dt, cons, blocks, params, plan, converted=None) -> list[str]:
    """到了取片的步：每种切片各往自己那个文件里追加一帧，返回写了的索引路径。"""
    written = []
    for window in plan.windows:
        block = blocks[window.block]
        piece = (converted[window.block][:, window.kb - 1:window.ke, window.jb - 1:window.je,
                                        window.ib - 1:window.ie] if converted is not None else
                 window_field(cons[block.name], block.grid, window, params))
        piece = np.ascontiguousarray(piece, dtype=np.float32)
        jpath = index_path(out_dir, prefix, window.kind)
        dpath = data_path(out_dir, prefix, window.kind)
        if os.path.exists(jpath):
            with open(jpath, encoding="utf-8") as fh:
                index = json.load(fh)
        else:
            index = {"kind": window.kind, "block": block.name, "shape": list(piece.shape),
                     "dtype": "float32", "ib": window.ib, "ie": window.ie,
                     "jb": window.jb, "je": window.je, "kb": window.kb, "ke": window.ke,
                     "frames": []}
        offset = len(index["frames"]) * piece.nbytes
        # 写数据：定位到 offset 写一帧（若上次中断留下多余字节，truncate 掉）
        mode = "r+b" if os.path.exists(dpath) else "wb"
        with open(dpath, mode) as fh:
            fh.seek(offset)
            fh.write(piece.tobytes(order="C"))
            fh.truncate(offset + piece.nbytes)
        index["frames"].append({"step": int(step), "t": float(t), "dt": float(dt),
                                "offset": int(offset)})
        tmp = jpath + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(index, fh)
        os.replace(tmp, jpath)
        written.append(jpath)
    return written
