"""Tecplot 二进制 .plt（v112）的写出和读回。

不依赖 Tecplot 程序（不用 preplot / tecplot.exe），只依赖 NumPy 和标准库。写法原来在
运行中的滚动输出
（``output.rolling_plt``，:mod:`advance` 在每个保存步存完 npz 以后写）和那个离线转换脚本共用这一份编码器。

二进制结构（Tecplot Data 格式说明文档第 2 章，v112）：
    HEADER: "#!TDV112" | INT32 1 | INT32 FileType | TITLE | INT32 NumVars | 变量名
            | 每个 zone: FLOAT32 299.0 + 名字 + ParentZone(-1) + StrandID + SolutionTime
              + 颜色(-1) + ZoneType(0=ORDERED) + SpecifyVarLocation(0) + 2 个邻接标志
              + IMax/JMax/KMax + AUXDATA 对 ... + INT32 0
            | FLOAT32 357.0 (EOHMARKER)
    DATA  : 每个 zone: FLOAT32 299.0 + INT32*NV 数据类型 + passive 标志 + sharing 标志
            + 共享 connectivity(-1) + FLOAT64*2*NV min/max + 数据（BLOCK，i 最快）
字符串是「UTF-8 的字节逐个 INT32 + 0 结尾」，不写长度计数字段；ORDERED zone 不写 NumElements。
"""

from __future__ import annotations

import os
import struct
import tempfile
import time

import numpy as np

VERSION = 112
ZONE_MARKER = 299.0
EOH_MARKER = 357.0
#: 一块流场的变量，依次是三个坐标、五个原始量和两个派生量
VARIABLES = ("x", "y", "z", "rho", "u", "v", "w", "T", "p", "Ma")


# ------------------------------------------------------------------ 写 v112

def _w_i32(buf, v):
    buf.extend(struct.pack("<i", int(v)))


def _w_f32(buf, v):
    buf.extend(struct.pack("<f", float(v)))


def _w_f64(buf, v):
    buf.extend(struct.pack("<d", float(v)))


def _w_str(buf, s):
    """字符串按 UTF-8 的字节逐个写成 INT32，0 结尾。

    Tecplot 读字符串时把每个 INT32 截成一个字节；按码点写（``ord(c)``）的话非 ASCII 字符的低字节
    可能是 0（「开」U+5F00 就是），会被当成提前的字符串结尾，后面的头段整段错位。
    """
    buf.extend(np.frombuffer(str(s).encode("utf-8"), dtype=np.uint8).astype("<i4").tobytes())
    _w_i32(buf, 0)


def write_plt(title, variables, zones, path, precision="float32"):
    """写一个 .plt。先在目标目录里独占建一个临时文件，写完、关掉以后才替换 ``path``：写到
    一半出错时原来的文件原样不动。临时文件每次现建、名字不重复，几个运行同时往同一个
    ``path`` 写也不会共用一个临时文件。出错时只清自己建的那一个；清理也
    失败时不盖住原来的异常，把清不掉的事作为附注带上（``__notes__``）。

    ``zones`` 是 [{name, i, j, k, solution_time, strand, aux[(name, value)], data}]，``data`` 为
    (nvar, i*j*k) 的 i-最快展平数组（或可 reshape 的等长一维数组）。
    """
    nvar = len(variables)
    fmt = 1 if precision == "float32" else 2
    np_dt = np.dtype("<f4" if fmt == 1 else "<f8")

    buf = bytearray()
    t0 = time.time()

    # HEADER
    buf.extend(("#!TDV%03d" % VERSION).encode("ascii"))
    _w_i32(buf, 1)                  # 字节序标志
    _w_i32(buf, 0)                  # FileType = FULL
    _w_str(buf, title)
    _w_i32(buf, nvar)
    for v in variables:
        _w_str(buf, v)

    for z in zones:
        _w_f32(buf, ZONE_MARKER)
        _w_str(buf, z["name"])
        _w_i32(buf, -1)                      # ParentZone（已废弃）
        _w_i32(buf, z.get("strand", -1))      # StrandID，-1 = static
        _w_f64(buf, z.get("solution_time", 0.0))
        _w_i32(buf, -1)                      # 默认颜色（已废弃）
        _w_i32(buf, 0)                       # ZoneType = ORDERED
        _w_i32(buf, 0)                       # SpecifyVarLocation = 0（全 NODAL）
        _w_i32(buf, 0)                       # raw 1-to-1 face neighbors
        _w_i32(buf, 0)                       # 额外 user-defined 邻接条数
        _w_i32(buf, z["i"])
        _w_i32(buf, z["j"])
        _w_i32(buf, z["k"])
        for nm, val in z.get("aux", []):
            _w_i32(buf, 1)
            _w_str(buf, nm)
            _w_i32(buf, 0)                   # 值格式：0 = 字符串
            _w_str(buf, val)
        _w_i32(buf, 0)                       # aux 结束

    _w_f32(buf, EOH_MARKER)

    # DATA
    for z in zones:
        npts = z["i"] * z["j"] * z["k"]
        a = np.array(z["data"], dtype=np_dt, order="C", copy=True).reshape(nvar, npts)
        _w_f32(buf, ZONE_MARKER)
        for _ in range(nvar):
            _w_i32(buf, fmt)
        _w_i32(buf, 0)                       # 无 passive 变量
        _w_i32(buf, 0)                       # 无变量共享
        _w_i32(buf, -1)                      # 不共享 connectivity
        for k in range(nvar):
            col = a[k].astype(np.float64)
            _w_f64(buf, col.min())
            _w_f64(buf, col.max())
        buf.extend(a.tobytes(order="C"))

    handle, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)),
                                   prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as fh:
            fh.write(buf)
        os.replace(tmp, path)
    except BaseException as exc:
        try:
            os.remove(tmp)
        except OSError as cleanup:           # 清不掉：留下它在哪，不盖住真正的原因
            exc.add_note(f"the temporary file {tmp} could not be removed: {cleanup}")
        raise
    return {"bytes": len(buf), "precision": precision, "seconds": time.time() - t0}


# ------------------------------------------------------------------ 读回自检

class _Reader:
    def __init__(self, data):
        self.d, self.p = data, 8

    def i32(self):
        v = struct.unpack_from("<i", self.d, self.p)[0]
        self.p += 4
        return v

    def f32(self):
        v = struct.unpack_from("<f", self.d, self.p)[0]
        self.p += 4
        return v

    def f64(self):
        v = struct.unpack_from("<d", self.d, self.p)[0]
        self.p += 8
        return v

    def s(self):
        out = []
        while True:
            c = self.i32()
            if c == 0:
                break
            out.append(c)
        if all(0 <= c < 256 for c in out):
            try:
                return bytes(out).decode("utf-8")
            except UnicodeDecodeError:
                pass
        return "".join(chr(c) for c in out)      # 旧文件：按码点写的

    def peek(self):
        return struct.unpack_from("<f", self.d, self.p)[0]


def read_plt(path):
    """读回 :func:`write_plt` 写出的那种结构（ORDERED、无共享、无 geometry/text）。"""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:8] != b"#!TDV112":
        raise ValueError("魔数不是 #!TDV112：%r" % data[:8])
    r = _Reader(data)
    if r.i32() != 1:
        raise ValueError("字节序标志不是 1")
    filetype = r.i32()
    title = r.s()
    nvar = r.i32()
    variables = [r.s() for _ in range(nvar)]

    zones = []
    while r.peek() == ZONE_MARKER:
        r.f32()
        z = {"name": r.s(), "parent": r.i32(), "strand": r.i32(),
             "solution_time": r.f64(), "color": r.i32(), "zonetype": r.i32(),
             "specify_loc": r.i32()}
        if z["specify_loc"] == 1:
            z["varloc"] = [r.i32() for _ in range(nvar)]
        z["raw_neighbors"] = r.i32()
        if r.i32() != 0:                      # 额外邻接条数
            raise NotImplementedError("未实现 misc face neighbor")
        if z["zonetype"] != 0:
            raise NotImplementedError("只实现了 ORDERED zone")
        z["i"], z["j"], z["k"] = r.i32(), r.i32(), r.i32()
        z["aux"] = []
        while r.i32() == 1:
            nm = r.s()
            assert r.i32() == 0
            z["aux"].append((nm, r.s()))
        zones.append(z)

    if r.peek() == 799.0:                     # dataset aux（不写，容错跳过）
        r.f32()
        raise NotImplementedError("dataset aux 未实现")
    if abs(r.peek() - EOH_MARKER) < 1e-6:
        r.f32()
    else:
        raise ValueError("头段末尾没有 EOHMARKER(357.0)，读到 %.3f" % r.peek())

    for z in zones:
        if abs(r.f32() - ZONE_MARKER) > 1e-6:
            raise ValueError("data 段 zone marker 不对")
        fmts = [r.i32() for _ in range(nvar)]
        if r.i32() != 0:
            raise NotImplementedError("passive 变量未实现")
        if r.i32() != 0:
            raise NotImplementedError("变量共享未实现")
        z["connectivity_shared"] = r.i32()
        z["minmax"] = [(r.f64(), r.f64()) for _ in range(nvar)]
        npts = z["i"] * z["j"] * z["k"]
        dt = np.dtype("<f4" if fmts[0] == 1 else "<f8")
        arr = np.empty((nvar, npts), dtype=dt)
        for v in range(nvar):
            arr[v] = np.frombuffer(data, dtype=dt, count=npts, offset=r.p)
            r.p += npts * dt.itemsize
        z["data"] = arr
        z["formats"] = fmts

    return {"magic": data[:8], "filetype": filetype, "title": title,
            "variables": variables, "zones": zones,
            "file_bytes": len(data), "trailing": len(data) - r.p}
