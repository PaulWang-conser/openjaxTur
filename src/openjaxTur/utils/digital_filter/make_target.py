#!/usr/bin/env python3
"""从 Fluent 的入口平均剖面生成数字滤波（DF）入口的 target 文件。

这条工具链对应 ``input.json`` 里的 ``digitalfilter.target`` 和
``boundary.inflow_profile`` 两个文件，流程是：

1. Fluent 在入口站位导出一条壁法向剖面（ASCII，至少含壁法向坐标、u、T、rho）；
2. 从 CGNS 网格第一块 ``i=1, k=1`` 的 j 线取入口 y 坐标（程序用的无量纲坐标）；
3. 把 Fluent 剖面用六阶 Lagrange 插值到这条 j 线上；
4. 由壁面速度梯度（或用户给的 Cf）算 ``u_tau``、``Re_tau``，由 ``0.99 U_e`` 算 ``delta99``；
5. 按 STREAmS 的 ``database_bl.dat`` 在该 ``Re_tau`` 上插值出雷诺应力，做密度修正，
   并把剪切峰值标定到 ``u_tau^2``；
6. 按 STREAmS ``df_par.F90`` 的公式给 ``Lx/Ly/Lz``；
7. 写 target（``y uu uv uw vv vw ww Lx Ly Lz``）和可选的
   ``inflow_profile``（``y rho u v T``）。

无量纲口径
----------
openjaxTur 的来流是 ``rho=1, u=1, T=1``，即速度单位是 ``U_inf``、长度单位是
CGNS 的坐标单位。Fluent 给的是有量纲量，所以脚本要把

    y   : Fluent 的 m（或 mm） -> CGNS 坐标，乘 ``--y-factor``
    u   : m/s                 -> ``U_inf``，除 ``--u-ref``
    rho : kg/m^3              -> ``rho_inf``，除 ``--rho-ref``
    T   : K                   -> ``T_inf``，除 ``--t-ref``
    R_ij: m^2/s^2             -> ``U_inf^2``，除 ``u_ref^2``

``--u-ref/--rho-ref/--t-ref`` 不给时由 ``--mach/--t-inf/--p-inf`` 按理想气体算出来。
``--l-ref`` 只用于“由壁面梯度算 tau_w”和打印 Re，默认 1 m / 每个 CGNS 长度单位。

用法见同目录的 README.md。
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# 空气的常数；和 src/input.json 的 gamma 保持一致
GAMMA = 1.4
R_AIR = 287.05
SUTHERLAND_S = 110.4          # K
SUTHERLAND_T0 = 273.15        # K
SUTHERLAND_MU0 = 1.716e-5     # Pa.s

# 数据库默认放在脚本旁边（本地保留，已被 .gitignore 忽略；来源与下载地址见 README 1.1）
DEFAULT_DATABASE = Path(__file__).with_name("database_bl.dat")
DATABASE_URL = ("https://raw.githubusercontent.com/matteobernardini/STREAmS/"
                "b604ecaa033457accd7d1739476fb2c407411ffe/examples/supersonic_sbli/database_bl.dat")
DATABASE_SHA256 = "61cff1cb9e1a982a2d97b4b7e31f54d1f143f14c91117c05efa6fa8397c6aa3d"


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def air_mu(temp_k: float) -> float:
    """Sutherland 公式给空气的动力黏度（Pa.s），``temp_k`` 是 K。"""
    return SUTHERLAND_MU0 * (temp_k / SUTHERLAND_T0) ** 1.5 * (
        SUTHERLAND_T0 + SUTHERLAND_S) / (temp_k + SUTHERLAND_S)


def _norm_name(name: str) -> str:
    """把 Fluent 的变量名归一化：去引号、去括号里的单位、小写、统一空格。"""
    text = name.strip().strip('"').strip("'")
    text = re.sub(r"\([^)]*\)", "", text)          # "X Velocity (m/s)" -> "X Velocity "
    text = text.lower().replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


_CANON = {
    "x": "x", "x coordinate": "x", "coordinate x": "x", "x coord": "x",
    "y": "y", "y coordinate": "y", "coordinate y": "y", "y coord": "y",
    "z": "z", "z coordinate": "z", "coordinate z": "z", "z coord": "z",
    "u": "u", "x velocity": "u", "velocity x": "u", "x velocity m s": "u",
    "v": "v", "y velocity": "v", "velocity y": "v",
    "w": "w", "z velocity": "w", "velocity z": "w",
    "t": "T", "temperature": "T", "static temperature": "T",
    "static temp": "T", "temp": "T",
    "rho": "rho", "density": "rho",
    "p": "p", "pressure": "p", "static pressure": "p",
}


def _canonical(name: str) -> str:
    return _CANON.get(_norm_name(name), _norm_name(name))


def _parse_variables(line: str) -> list[str]:
    """解析 Fluent ASCII 的 ``Variables: "X" "Y" ...`` 头。"""
    text = re.sub(r"(?i)^\s*variables\s*:?\s*", "", line).strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    names = re.findall(r'"([^"]*)"|\'([^\']*)\'|([^\s,]+)', text)
    return [a or b or c for a, b, c in names if (a or b or c)]


# ---------------------------------------------------------------------------
# Fluent 剖面
# ---------------------------------------------------------------------------

@dataclass
class Profile:
    """一条壁法向剖面；所有量都还是 Fluent 的有量纲值。"""

    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    T: np.ndarray
    rho: np.ndarray


def read_fluent_profile(path: str | Path, coord: str = "y",
                        r_gas: float = R_AIR) -> Profile:
    """读 Fluent 导出的 ASCII 剖面。

    支持三种写法：

    1. Fluent ``File -> Export -> Solution Data -> ASCII`` 的格式，首行是
       ``Variables: "Y" "X Velocity" "Static Temperature" "Density"``，后面是数字列；
    2. 自己整理的、首行是列名的 CSV/空白分隔文件（列名可用 ``y u v w T rho``）；
    3. 完全没有表头、每行 ``y u v w T rho`` 六列的纯数字文件。

    没有 ``rho`` 但有 ``p`` 和 ``T`` 时按 ``rho = p/(R T)`` 补；没有 ``T`` 但有
    ``p`` 和 ``rho`` 时按 ``T = p/(rho R)`` 补。``v``、``w`` 缺省为 0。
    """
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"Fluent profile does not exist: {path}")

    names: list[str] | None = None
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            low = text.lower()
            if low.startswith("variables"):
                names = _parse_variables(text)
                continue
            if text.startswith("#") or text.startswith("(") or text.startswith(")"):
                continue
            parts = [token for token in re.split(r"[,\s;]+", text) if token]
            try:
                values = [float(token) for token in parts]
            except ValueError:
                continue                       # 表头/说明行
            if values:
                rows.append(values)
    if not rows:
        raise SystemExit(f"no numeric rows in the Fluent profile {path}")

    width = len(rows[0])
    rows = [row for row in rows if len(row) == width]
    data = np.asarray(rows, dtype=float)

    if names is None:
        if width < 6:
            raise SystemExit(
                f"{path}: no 'Variables:' header and only {width} columns; "
                "give a header or the plain six columns y u v w T rho")
        y, u, v, w, temp, rho = (data[:, i] for i in range(6))
    else:
        canon = [_canonical(name) for name in names]
        if width != len(canon):
            raise SystemExit(
                f"{path}: header has {len(canon)} names but the rows have {width} columns")
        index = {}
        for key in ("x", "y", "z", "u", "v", "w", "T", "rho", "p"):
            if key in canon:
                index[key] = canon.index(key)
        if coord not in index:
            raise SystemExit(
                f"{path}: no '{coord}' coordinate column; header is {names}")
        if "u" not in index:
            raise SystemExit(f"{path}: no velocity column (X Velocity / u); header is {names}")
        y = data[:, index[coord]]
        u = data[:, index["u"]]
        v = data[:, index["v"]] if "v" in index else np.zeros_like(y)
        w = data[:, index["w"]] if "w" in index else np.zeros_like(y)
        if "T" in index:
            temp = data[:, index["T"]]
        elif "p" in index and "rho" in index:
            temp = data[:, index["p"]] / (data[:, index["rho"]] * r_gas)
        else:
            raise SystemExit(f"{path}: need Temperature, or Pressure + Density; header is {names}")
        if "rho" in index:
            rho = data[:, index["rho"]]
        elif "p" in index:
            rho = data[:, index["p"]] / (r_gas * temp)
        else:
            raise SystemExit(f"{path}: need Density, or Pressure + Temperature; header is {names}")

    order = np.argsort(y, kind="stable")
    y, u, v, w, temp, rho = (np.asarray(a, dtype=float)[order]
                             for a in (y, u, v, w, temp, rho))
    if np.any(np.diff(y) <= 0.0):
        raise SystemExit(f"{path}: the wall-normal coordinate is not strictly increasing")
    if np.any(rho <= 0.0) or np.any(temp <= 0.0):
        raise SystemExit(f"{path}: density and temperature must be positive")
    return Profile(y=y, u=u, v=v, w=w, T=temp, rho=rho)


# ---------------------------------------------------------------------------
# 插值
# ---------------------------------------------------------------------------

def lagrange_interp(x_new, x, f, order: int = 6) -> np.ndarray:
    """六阶（默认）Lagrange 插值；区间外按端点值常数外推。

    ``x`` 必须严格递增。每个新点取最近的 ``order+1`` 个旧点做重心 Lagrange，
    边界处自动改成单侧模板，避免用区间外的点外推。

    网格拉伸很厉害时（壁面第一层和上一层差几个量级），固定七点多项式会在节点
    之间过冲。这里把模板平移到 ``[-1, 1]`` 再算权重，并检查插值结果有没有跑出
    模板值的范围；跑出去就依次降到四阶、线性，保证不会插出 1e5 这种值。
    """
    x = np.asarray(x, dtype=float)
    f = np.asarray(f, dtype=float)
    x_new = np.atleast_1d(np.asarray(x_new, dtype=float))
    if x.size != f.size:
        raise ValueError("x and f must have the same length")
    if x.size < 2:
        raise ValueError("need at least two points to interpolate")
    if np.any(np.diff(x) <= 0.0):
        raise ValueError("x must be strictly increasing")

    full = min(int(order) + 1, x.size)
    out = np.empty(x_new.size, dtype=float)
    for idx, xi in enumerate(x_new):
        if xi <= x[0]:
            out[idx] = f[0]
            continue
        if xi >= x[-1]:
            out[idx] = f[-1]
            continue
        value = None
        for m in (full, min(4, full), 2):
            if m < 2:
                break
            j = int(np.searchsorted(x, xi)) - 1
            start = max(0, min(j - (m // 2), x.size - m))
            xs = x[start:start + m]
            fs = f[start:start + m]
            hit = np.nonzero(xs == xi)[0]
            if hit.size:
                value = float(fs[hit[0]])
                break
            # 平移到 [-1, 1]，减小权重的动态范围
            center = 0.5 * (xs[0] + xs[-1])
            half = 0.5 * (xs[-1] - xs[0])
            ts = (xs - center) / half
            ti = (xi - center) / half
            weight = np.ones(m, dtype=float)
            for a in range(m):
                for b in range(m):
                    if a != b:
                        weight[a] /= (ts[a] - ts[b])
            candidate = float(np.sum(weight / (ti - ts) * fs) / np.sum(weight / (ti - ts)))
            lo, hi = float(fs.min()), float(fs.max())
            span = hi - lo
            tol = 0.25 * span if span > 0.0 else 1.0e-12 * max(1.0, abs(hi))
            if lo - tol <= candidate <= hi + tol:
                value = candidate
                break
        if value is None:
            value = float(fs[int(np.argmin(np.abs(xs - xi)))])
        out[idx] = value
    return out


def interp_wall_normal(y_grid: np.ndarray, y_profile: np.ndarray,
                       values: np.ndarray, order: int = 6) -> np.ndarray:
    """把壁法向剖面插到网格 y 上；正 y 用 ``ln y`` 坐标做 Lagrange。

    边界层的近壁点按几何级数加密，``y`` 差几个量级、``u`` 却是 ``y^{1/7}`` 这种
    幂次，直接在 ``y`` 上做高阶多项式很容易振荡；换成 ``ln y`` 以后几何网格近似
    均匀，六阶模板就稳了。``y=0`` 直接用壁面值。
    """
    y_grid = np.asarray(y_grid, dtype=float)
    y_profile = np.asarray(y_profile, dtype=float)
    values = np.asarray(values, dtype=float)
    out = np.empty(y_grid.size, dtype=float)
    wall = y_grid <= 0.0
    out[wall] = values[0]
    mask = ~wall
    if np.any(mask):
        positive = y_profile > 0.0
        if not np.any(positive):
            raise SystemExit("the profile has no positive y points")
        out[mask] = lagrange_interp(np.log(y_grid[mask]), np.log(y_profile[positive]),
                                    values[positive], order)
    return out


# ---------------------------------------------------------------------------
# CGNS 入口 j 线
# ---------------------------------------------------------------------------

def inlet_y(mesh: str | Path, zone: str | None = None,
            i: int = 0, k: int = 0) -> np.ndarray:
    """从 CGNS 第一块（或 ``zone`` 指定块）取 ``i``、``k`` 位置的 j 线 y 坐标。

    和 ``clbl.mesh_ys`` 一样用 ``openjaxTur.mesh`` 的读取器；``coords`` 按
    ``(nk, nj, ni)`` 存放，所以 ``[k, :, i]`` 就是一条 j 线。这里的 ``i``、``k``
    是 0 基下标，对应网格文件里的 ``i=1``、``k=1``。
    """
    from ... import mesh

    zones = mesh.read_cgns_zones(mesh)
    if zone is not None:
        chosen = [item for item in zones if item.name == zone]
        if not chosen:
            names = ", ".join(item.name for item in zones)
            raise SystemExit(f"zone {zone!r} not found in {mesh}; zones are: {names}")
        zone_obj = chosen[0]
    elif len(zones) == 1:
        zone_obj = zones[0]
    else:
        names = ", ".join(item.name for item in zones)
        raise SystemExit(f"{mesh} has several zones ({names}); give --zone")

    ni, nj, nk = zone_obj.vertex_size
    if not (0 <= i < ni and 0 <= k < nk):
        raise SystemExit(f"i={i}, k={k} is outside the zone ({ni}, {nj}, {nk})")
    y = np.asarray(zone_obj.coords["Ayy"][k, :, i], dtype=float)
    if y.size != nj:
        raise SystemExit(f"expected {nj} points along j, got {y.size}")
    if abs(y[0]) < 1.0e-12 * max(1.0, float(np.max(np.abs(y)))):
        y = y.copy()
        y[0] = 0.0
    if y[0] != 0.0 or np.any(np.diff(y) <= 0.0):
        raise SystemExit(
            f"the inlet j line must start at y=0 and increase; got y[0]={y[0]:g}, "
            f"y[-1]={y[-1]:g}")
    return y


# ---------------------------------------------------------------------------
# 物理量
# ---------------------------------------------------------------------------

def delta99(y: np.ndarray, u: np.ndarray) -> float:
    """``u = 0.99 U_e`` 的位置；``U_e`` 取最后 10% 点的中位数。"""
    tail = u[-max(3, u.size // 10):]
    u_edge = float(np.median(tail))
    target = 0.99 * u_edge
    above = np.nonzero(u >= target)[0]
    if above.size == 0:
        return float(y[-1])
    i = int(above[0])
    if i == 0:
        return float(y[0])
    y0, y1 = float(y[i - 1]), float(y[i])
    u0, u1 = float(u[i - 1]), float(u[i])
    if u1 == u0:
        return y1
    return y0 + (target - u0) * (y1 - y0) / (u1 - u0)


def wall_gradient(y: np.ndarray, u: np.ndarray) -> float:
    """壁面 ``du/dy``（用壁面点和前两个内点做二次拟合，二阶精度）。"""
    if y.size < 2:
        raise SystemExit("need at least two points to estimate the wall gradient")
    u0 = float(u[0])
    if y.size >= 3 and y[1] > 0.0 and y[2] > y[1]:
        y1, y2 = float(y[1]), float(y[2])
        u1, u2 = float(u[1]), float(u[2])
        b = ((u2 - u0) / y2 - (u1 - u0) / y1) / (y2 - y1)
        return (u1 - u0) / y1 - b * y1
    return float((u[1] - u0) / y[1])


# ---------------------------------------------------------------------------
# STREAmS 数据库
# ---------------------------------------------------------------------------

@dataclass
class Database:
    """``database_bl.dat``：每个 Re_tau 一组 ``y uu vv ww uv``。"""

    retau: np.ndarray
    y: list[np.ndarray]
    uu: list[np.ndarray]
    vv: list[np.ndarray]
    ww: list[np.ndarray]
    uv: list[np.ndarray]


def read_database(path: str | Path) -> Database:
    """读 STREAmS 的 ``database_bl.dat``（文本、空白分隔、CRLF 也行）。"""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(
            f"DNS database does not exist: {path}\n"
            f"download it (SHA256 {DATABASE_SHA256}):\n"
            f"  curl -L -o {path} {DATABASE_URL}")
    lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
             if line.strip()]
    if not lines:
        raise SystemExit(f"empty database: {path}")
    first = lines[0].split()
    if len(first) < 2:
        raise SystemExit(f"{path}: the first line must be 'nset nymax'")
    nset = int(float(first[0]))

    retau, ys, uus, vvs, wws, uvs = [], [], [], [], [], []
    pos = 1
    for _ in range(nset):
        if pos >= len(lines):
            raise SystemExit(f"{path}: truncated header block")
        head = lines[pos].split()
        pos += 1
        if len(head) < 2:
            raise SystemExit(f"{path}: bad block header {lines[pos - 1]!r}")
        ny = int(float(head[0]))
        rt = float(head[1])
        block = np.asarray([[float(token) for token in lines[pos + j].split()[:5]]
                            for j in range(ny)], dtype=float)
        pos += ny
        retau.append(rt)
        ys.append(block[:, 0])
        uus.append(block[:, 1])
        vvs.append(block[:, 2])
        wws.append(block[:, 3])
        uvs.append(block[:, 4])
    order = np.argsort(retau)
    return Database(
        retau=np.asarray(retau, dtype=float)[order],
        y=[ys[i] for i in order], uu=[uus[i] for i in order],
        vv=[vvs[i] for i in order], ww=[wws[i] for i in order],
        uv=[uvs[i] for i in order])


def stress_from_database(db: Database, retau: float, y_grid: np.ndarray,
                         delta: float, rho_ratio: np.ndarray,
                         order: int = 6,
                         density_correct: bool = True,
                         stress_scale: str = "auto",
                         target_shear: float | None = None) -> np.ndarray:
    """在 ``retau`` 上插值数据库，返回 ``(3,3,nj)`` 的雷诺应力（代码单位）。

    ``y_grid`` 是网格 y，``delta`` 是同一单位的 ``delta99``；数据库的 y 是
    ``y/delta``，所以先乘 ``delta`` 再插值。``Re_tau`` 超出范围时夹到端点并告警。

    ``rho_ratio`` 是 ``rho(y)/rho_w``。STREAmS 的 ``target_reystress.F90`` 会把
    数据库应力除以它（数据库存的是密度加权量），这里默认照做。

    ``stress_scale``：

    * ``auto``  —— 把 ``max(-uv)`` 标定到 ``target_shear``（即 ``(u_tau/U_inf)^2``）；
    * ``none``  —— 原样使用数据库（认为它已经是代码单位）；
    * 数值       —— 再乘这个系数。
    """
    retau = float(retau)
    lo, hi = float(db.retau[0]), float(db.retau[-1])
    clamped = False
    if retau <= lo:
        retau, clamped = lo, retau < lo
    elif retau >= hi:
        retau, clamped = hi, retau > hi
    if clamped:
        print(f"warning: Re_tau={retau:g} is outside the database [{lo:g}, {hi:g}]; "
              f"clamped to the nearest endpoint", file=sys.stderr)

    upper = int(np.searchsorted(db.retau, retau))
    if upper <= 0:
        lower = upper = 0
    elif upper >= db.retau.size:
        lower = upper = db.retau.size - 1
    else:
        lower = upper - 1

    nj = y_grid.size
    fields = np.empty((db.retau.size, nj, 4), dtype=float)
    for block in range(db.retau.size):
        y_phys = db.y[block] * delta
        for col, values in enumerate((db.uu[block], db.vv[block],
                                      db.ww[block], db.uv[block])):
            fields[block, :, col] = lagrange_interp(y_grid, y_phys, values, order)

    if lower == upper:
        q = fields[lower]
    else:
        r0, r1 = float(db.retau[lower]), float(db.retau[upper])
        weight = (retau - r0) / (r1 - r0) if r1 != r0 else 0.0
        q = (1.0 - weight) * fields[lower] + weight * fields[upper]

    stress = np.zeros((3, 3, nj), dtype=float)
    stress[0, 0] = q[:, 0]          # uu
    stress[1, 1] = q[:, 1]          # vv
    stress[2, 2] = q[:, 2]          # ww
    stress[0, 1] = stress[1, 0] = q[:, 3]   # uv
    # uw、vw 数据库没有，留 0

    if density_correct:
        stress /= rho_ratio[None, None, :]

    if stress_scale == "auto":
        if target_shear is None:
            raise SystemExit("stress_scale='auto' needs target_shear")
        shear = -stress[0, 1]
        peak = float(np.max(shear)) if shear.size else 0.0
        if peak <= 0.0:
            raise SystemExit("the database shear stress is not negative; cannot calibrate")
        stress *= float(target_shear) / peak
    elif stress_scale == "none":
        pass
    else:
        stress *= float(stress_scale)

    # 壁面行全 0；再把每行投影到半正定，避免 read_target 的 Cholesky 失败
    stress[:, :, 0] = 0.0
    for j in range(nj):
        block = stress[:, :, j]
        block[0, 0] = max(block[0, 0], 0.0)
        block[1, 1] = max(block[1, 1], 0.0)
        block[2, 2] = max(block[2, 2], 0.0)
        limit = math.sqrt(block[0, 0] * block[1, 1])
        if limit > 0.0:
            block[0, 1] = block[1, 0] = float(np.clip(block[0, 1], -0.999 * limit, 0.999 * limit))
        else:
            block[0, 1] = block[1, 0] = 0.0
    return stress


def length_scales(y: np.ndarray, delta: float, retau: float) -> tuple[np.ndarray, ...]:
    """STREAmS ``df_par.F90`` 的 ``Lx/Ly/Lz``（u 分量），单位与 ``y`` 相同。

    本仓库的 ``Target`` 只有一套长度尺度，而 STREAmS 按 u/v/w 分别给；这里取
    u 分量：外区 ``zlen_u=0.40``，内区 ``min(150/Re_tau, 0.40)``，``ylen=0.7 zlen``，
    ``xlen=0.80``。壁面附近用 ``tanh((y/delta-0.2)/0.03)`` 在内外区之间过渡。
    """
    d = np.asarray(y, dtype=float) / delta
    blend = 0.5 * (1.0 + np.tanh((d - 0.2) / 0.03))
    z_inner = min(150.0 / retau, 0.40)
    z_outer = 0.40
    lz = (z_inner + blend * (z_outer - z_inner)) * delta
    ly = 0.7 * lz
    lx = 0.80 * delta * np.ones_like(lz)
    return lx, ly, lz


# ---------------------------------------------------------------------------
# 写文件
# ---------------------------------------------------------------------------

def write_target(path: str | Path, y: np.ndarray, stress: np.ndarray,
                 lengths: tuple[np.ndarray, ...]) -> None:
    lx, ly, lz = lengths
    with Path(path).open("w", encoding="utf-8") as handle:
        handle.write("# y uu uv uw vv vw ww Lx Ly Lz\n")
        for j in range(y.size):
            values = (y[j], stress[0, 0, j], stress[0, 1, j], stress[0, 2, j],
                      stress[1, 1, j], stress[1, 2, j], stress[2, 2, j],
                      lx[j], ly[j], lz[j])
            handle.write(" ".join(f"{value:.10e}" for value in values) + "\n")


def write_mean(path: str | Path, y: np.ndarray, rho: np.ndarray,
               u: np.ndarray, v: np.ndarray, temp: np.ndarray) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        handle.write("# y rho u v T\n")
        for values in zip(y, rho, u, v, temp):
            handle.write(" ".join(f"{value:.10g}" for value in values) + "\n")


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="build the digital-filter target (and inflow_profile) from a Fluent "
                    "wall-normal profile and a CGNS inlet line")
    parser.add_argument("--mesh", required=True, help="CGNS mesh; its first zone's j line at "
                                                      "i=1, k=1 gives the inlet y stations")
    parser.add_argument("--zone", default=None, help="zone name (default: the only zone)")
    parser.add_argument("--i", type=int, default=0, help="0-based i index (default 0 = i=1)")
    parser.add_argument("--k", type=int, default=0, help="0-based k index (default 0 = k=1)")
    parser.add_argument("--fluent", required=True, help="Fluent ASCII profile (y, u, v, w, T, rho)")
    parser.add_argument("--coord", default="y", choices=("x", "y", "z"),
                        help="which Fluent coordinate is wall-normal (default y)")
    parser.add_argument("--database", default=str(DEFAULT_DATABASE),
                        help="STREAmS database_bl.dat with the DNS profiles "
                             "(default: database_bl.dat next to this script; "
                             "source and download URL in README 1.1)")
    parser.add_argument("--out", default="target.dat", help="target file to write")
    parser.add_argument("--mean-out", default=None,
                        help="also write the mean profile y rho u v T here (for inflow_profile)")

    parser.add_argument("--mach", type=float, default=None, help="free-stream Mach number")
    parser.add_argument("--t-inf", type=float, default=288.15, help="free-stream temperature [K]")
    parser.add_argument("--p-inf", type=float, default=101325.0, help="free-stream pressure [Pa]")
    parser.add_argument("--gamma", type=float, default=GAMMA, help="ratio of specific heats")
    parser.add_argument("--r-gas", type=float, default=R_AIR, help="gas constant [J/(kg K)]")
    parser.add_argument("--u-ref", type=float, default=None,
                        help="velocity unit [m/s] (default: M sqrt(gamma R T_inf))")
    parser.add_argument("--rho-ref", type=float, default=None,
                        help="density unit [kg/m^3] (default: p_inf/(R T_inf))")
    parser.add_argument("--t-ref", type=float, default=None,
                        help="temperature unit [K] (default: t_inf)")
    parser.add_argument("--l-ref", type=float, default=1.0,
                        help="metres per CGNS length unit, only used for the wall-gradient "
                             "tau_w and the printed Re (default 1)")
    parser.add_argument("--y-factor", type=float, default=1.0,
                        help="multiply Fluent y by this to get the CGNS y (default 1)")

    parser.add_argument("--tw", type=float, default=None,
                        help="wall temperature / T_inf; default: first profile point")
    parser.add_argument("--cf", type=float, default=None,
                        help="skin-friction coefficient from Fluent; default: wall gradient")
    parser.add_argument("--retau", default="auto",
                        help="'auto' (from Cf or the wall gradient) or a number")
    parser.add_argument("--order", type=int, default=6, help="Lagrange order (default 6)")

    parser.add_argument("--stress-scale", default="auto",
                        help="'auto' (peak -uv -> u_tau^2), 'none', or a number")
    parser.add_argument("--no-density-correct", action="store_true",
                        help="do not divide the database stresses by rho/rho_w")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    # 1) 入口 j 线
    y_grid = inlet_y(args.mesh, args.zone, args.i, args.k)
    nj = y_grid.size

    # 2) Fluent 剖面
    profile = read_fluent_profile(args.fluent, args.coord, args.r_gas)
    if profile.y[0] > 1.0e-12:
        # Fluent 的线/rake 只采到单元中心，壁面点常常没有；补一个 y=0、u=0 的点
        t_wall = (args.tw * args.t_inf) if args.tw is not None else float(profile.T[0])
        rho_wall = (args.p_inf / (args.r_gas * t_wall)
                    if args.p_inf is not None else float(profile.rho[0]))
        profile.y = np.insert(profile.y, 0, 0.0)
        profile.u = np.insert(profile.u, 0, 0.0)
        profile.v = np.insert(profile.v, 0, 0.0)
        profile.w = np.insert(profile.w, 0, 0.0)
        profile.T = np.insert(profile.T, 0, t_wall)
        profile.rho = np.insert(profile.rho, 0, rho_wall)
        print("note: added the wall point (y=0, u=0) to the Fluent profile")

    # 3) 参考量
    t_ref = args.t_ref if args.t_ref is not None else args.t_inf
    if args.u_ref is not None:
        u_ref = args.u_ref
    elif args.mach is not None:
        u_ref = args.mach * math.sqrt(args.gamma * args.r_gas * t_ref)
    else:
        raise SystemExit("give --u-ref or --mach")
    rho_ref = args.rho_ref if args.rho_ref is not None else args.p_inf / (args.r_gas * t_ref)
    mu_ref = air_mu(t_ref)
    print(f"reference: U_inf={u_ref:.6g} m/s, T_inf={t_ref:.6g} K, "
          f"rho_inf={rho_ref:.6g} kg/m^3, Re/L={rho_ref * u_ref / mu_ref:.6g} 1/m")

    # 4) 换到代码单位并插到网格
    y_f = profile.y * args.y_factor
    u_f = profile.u / u_ref
    v_f = profile.v / u_ref
    t_f = profile.T / t_ref
    rho_f = profile.rho / rho_ref

    u_g = interp_wall_normal(y_grid, y_f, u_f, args.order)
    v_g = interp_wall_normal(y_grid, y_f, v_f, args.order)
    t_g = interp_wall_normal(y_grid, y_f, t_f, args.order)
    rho_g = interp_wall_normal(y_grid, y_f, rho_f, args.order)
    rho_g = np.maximum(rho_g, 1.0e-12)

    # 5) delta99、Ue、壁面量
    delta = delta99(y_grid, u_g)
    if not (0.0 < delta <= y_grid[-1]):
        raise SystemExit(f"delta99={delta:g} is outside the inlet line [0, {y_grid[-1]:g}]")
    u_edge = float(np.median(u_g[-max(3, nj // 10):]))
    rho_edge = float(np.median(rho_g[-max(3, nj // 10):]))
    rho_wall = float(rho_g[0])
    t_wall_k = float(t_g[0]) * t_ref
    mu_wall = air_mu(t_wall_k)

    # 6) Cf / u_tau / Re_tau
    if args.cf is not None:
        cf = float(args.cf)
        tau_wall = 0.5 * cf * rho_edge * u_edge ** 2 * rho_ref * u_ref ** 2
    else:
        du_dy_code = wall_gradient(y_grid, u_g)          # (u/U)/(y/L)
        du_dy_phys = du_dy_code * u_ref / args.l_ref      # 1/s
        tau_wall = mu_wall * du_dy_phys
        cf = tau_wall / (0.5 * rho_edge * rho_ref * (u_edge * u_ref) ** 2)
    if tau_wall <= 0.0:
        raise SystemExit("tau_w <= 0; check the wall point, --tw, or give --cf")
    u_tau = math.sqrt(tau_wall / (rho_wall * rho_ref))
    if args.retau == "auto":
        re_tau = delta * args.l_ref * rho_wall * rho_ref * u_tau / mu_wall
    else:
        re_tau = float(args.retau)
    print(f"boundary layer: delta99={delta:.6g} (code), U_e={u_edge:.6g}, "
          f"Cf={cf:.6g}, u_tau={u_tau:.6g} m/s, u_tau/U_inf={u_tau / u_ref:.6g}, "
          f"Re_tau={re_tau:.6g}")

    # 7) 数据库应力
    database = read_database(args.database)
    stress = stress_from_database(
        database, re_tau, y_grid, delta, rho_g / rho_wall, order=args.order,
        density_correct=not args.no_density_correct,
        stress_scale=args.stress_scale,
        target_shear=(u_tau / u_ref) ** 2 if args.stress_scale == "auto" else None)

    # 8) 长度尺度
    lengths = length_scales(y_grid, delta, re_tau)

    # 9) 写
    write_target(args.out, y_grid, stress, lengths)
    print(f"wrote {args.out}: {nj} rows, y 0 .. {y_grid[-1]:.6g}, "
          f"peak -uv={-stress[0, 1].min():.6g}")
    if args.mean_out:
        write_mean(args.mean_out, y_grid, rho_g, u_g, v_g, t_g)
        print(f"wrote {args.mean_out}: {nj} rows (y rho u v T)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
