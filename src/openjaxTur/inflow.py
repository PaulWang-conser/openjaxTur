"""一维入口剖面（``flow1d-inlet.dat`` 格式）读取。

文件格式：首行表头，其后每行

    y  rho  u  v  T

``w`` 不在文件里，固定为 0。
这里的口径：

* 剖面沿壁法向（计算 j）给出，与格点**逐点对应**，不做插值；
* 点数和网格 ``nj`` 必须一致，否则报 ``SetupError``（用户已明确不插值）；
* 返回守恒量 ``(5, nj)``，``w`` 分量为 0，``rhoE = rho*Cv*T + 0.5*rho*(u^2+v^2)``；
* 值按壁法向逐行给出，沿展向（k）和入口鬼层方向复用同一剖面。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .errors import SetupError

__all__ = ["read_inflow_profile", "profile_to_cons"]


def profile_to_cons(y: np.ndarray, rho: np.ndarray, u: np.ndarray,
                    v: np.ndarray, T: np.ndarray, cv: float) -> np.ndarray:
    """把剖面原始量装配成 5 分量守恒量 ``(5, n)``（``w`` 取 0）。"""
    rho = np.asarray(rho, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    kinetic = 0.5 * rho * (u * u + v * v)
    return np.stack([rho, rho * u, rho * v, np.zeros_like(rho),
                     rho * cv * T + kinetic], axis=0)


def read_inflow_profile(path, nj: Optional[int], cv: float, heights: bool = False):
    """读取 1D 入口剖面，返回守恒量 ``(5, nj)``；``heights`` 为真时返回
    ``(守恒量, 第一列的高度)``。

    ``nj`` 给出时要求剖面行数与网格 j 点数严格相同（不插值、不外推）。
    """
    p = Path(path)
    if not p.is_file():
        raise SetupError(f"inflow profile file does not exist: {p}")
    rows = []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, start=1):
            if lineno == 1:
                continue                    # 跳过表头
            text = line.strip()
            if not text:
                continue
            parts = text.replace(",", " ").split()
            if len(parts) < 5:
                raise SetupError(
                    f"inflow profile {p} line {lineno} needs 5 columns (y rho u v T), "
                    f"got {len(parts)}")
            try:
                rows.append([float(t) for t in parts[:5]])
            except ValueError as exc:
                raise SetupError(
                    f"inflow profile {p} line {lineno} cannot be parsed as floating point numbers: "
                    f"{text}") from exc
    if not rows:
        raise SetupError(f"inflow profile {p} has no data rows (the first line should be a header)")
    data = np.asarray(rows, dtype=np.float64)
    if nj is not None and data.shape[0] != int(nj):
        raise SetupError(
            f"inflow profile {p} has {data.shape[0]} points, the mesh has {int(nj)} points "
            f"along j; the profile must match the grid points one for one "
            "(the program does not interpolate)")
    y, rho, u, v, T = (data[:, 0], data[:, 1], data[:, 2], data[:, 3], data[:, 4])
    if not np.all(np.isfinite(data)):
        raise SetupError(f"inflow profile {p} contains non-finite values")
    if np.any(rho <= 0.0) or np.any(T <= 0.0):
        raise SetupError(f"rho/T in the inflow profile {p} must be positive")
    if heights:
        return profile_to_cons(y, rho, u, v, T, cv), y.copy()
    return profile_to_cons(y, rho, u, v, T, cv)
