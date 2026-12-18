#!/usr/bin/env python3
"""可压层流平板边界层的逐站推进（CLBL 的 Python 实现），输出程序的入口剖面文件。

CLBL 是一个 Fortran 程序（2-D laminar compressible air boundary layer，一阶隐式、
滞后系数）。这里用 Python 实现，网格、系数和推进顺序保持一致，改为双精度、向量化。

有一处与 CLBL 程序不同：RHOUB 取上一站速度 U0(M-1) 而不是本站速度 U(M-1)。
按 U0(M-1) 算与 Fortran 程序的输出一致，也是自洽的写法（本站和上一站的
半点质量通量之差），见 station() 里的说明。

模型和 CLBL 一样：γ=1.4 常数，Pr 常数，Sutherland 黏性 μ/μ∞=(1+S)T^{3/2}/(T+S)，
S=Suth/T∞；等温壁；零压强梯度（Ue=1，dUe/dx=0）。长度一律用网格单位：``--re`` 是每个
网格单位的雷诺数，也就是 input.json 里的 ``physics.Re``。来流 ρ、u、T 都取 1，p=1/(γM²)，
和程序的无量纲口径一致。

推进从 x=0（前缘）走到 ``--xf``。缺省按 Re_δ1 选站：在可压位移厚度雷诺数第一次达到 ``--re-d1``
的那一站停下来输出（算例 A 取 1e4，就是文章"转捩开始时 Re=10⁴ 的层流边界层"）；``--re-d1 0``
表示一直走到 ``--xf``。

入口剖面文件 ``flow1d-inlet.dat`` 的格式：第一行表头，其后每行
``y rho u v T``，点数等于网格沿 j 的点数，逐点对应，程序不插值。所以 y 取网格自己的
布点：从 CGNS 文件里读（``--mesh``；取 i、k 都是第一个点的那条 j 线，一般每条都一样），或者按
``--y-file`` 读一列数。读网格用的是 ``openjaxTur.mesh`` 里的 CGNS 读取器。

用法（仓库根目录下；``--mesh`` 和 ``--y-file`` 要给一个，定出剖面的 y 在哪些点上。缺省的物性是 Maeder
算例 A：M∞=3，壁温 2.5T∞，Re=1e4，Re_δ1=1e4，Pr=0.7，S=110.4K）：

    python -m openjaxTur.utils.clbl --mesh case/les-dsm-df-hybrid/plate_df_4blk.cgns --out flow1d-inlet.dat
    python -m openjaxTur.utils.clbl --y-file y.dat --out flow1d-inlet.dat
    python -m openjaxTur.utils.clbl --mach 2 --tw 1 --re 1 --pr 0.72 --suth 110.33 --xf 10000 --dx 1 --dy 1 \
        --re-d1 0 --profile-out uprofile.dat --cf-out CF_BL.dat
        # 复现 CLBL 当时的工况（Ma=2、Re=1e6/m、板长 0.01 m），长度单位取 1 µm，所以每个
        # 单位的 Re 是 1

用它生成算例的入口剖面文件。
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

GAMMA = 1.4


def entrainment(fluxes, dx, y, rho):
    """由连续方程从相邻几站的质量通量算壁法向速度：v(y) = (1/ρ̄)·∫₀^y −∂(ρ̄ū)/∂x dy。

    CLBL 递推出的 v 在边界层里是对的，但 Fortran 里有一句"相邻两点速度逐位相等就把 v 置零"，
    单精度下自由来流整片都是零（那里 v 本该是常数，即挟带速度）。输出的剖面改用这里的积分：
    ``fluxes`` 是最近两到三站的 ρ̄ū（从旧到新），x 导数用二阶后向差分（只有两站时一阶）。
    """
    fluxes = [np.asarray(f, dtype=float) for f in fluxes]
    if len(fluxes) >= 3:
        derivative = (3.0 * fluxes[-1] - 4.0 * fluxes[-2] + fluxes[-3]) / (2.0 * dx)
    elif len(fluxes) == 2:
        derivative = (fluxes[-1] - fluxes[-2]) / dx
    else:                                               # 只有前缘一站：还没法求导，v 取 0
        derivative = np.zeros_like(fluxes[0])
    integral = np.concatenate(([0.0], np.cumsum(0.5 * (derivative[1:] + derivative[:-1]) * np.diff(y))))
    return -integral / np.asarray(rho, dtype=float)


def tridiagonal(lower, diag, upper, right):
    """三对角方程组（CLBL 的 TRID）。``lower[k]``、``upper[k]`` 是第 k 行两侧的元素，首尾不用。"""
    n = diag.size
    ab = np.zeros((3, n))
    ab[0, 1:] = upper[:-1]
    ab[1] = diag
    ab[2, :-1] = lower[1:]
    return solve_banded((1, 1), ab, right)


class March:
    """CLBL 的推进状态：U、V、H 是本站的解，带 0 的是上一站的，RHO 是半点密度。"""

    def __init__(self, mach, tw, re_unit, pr, suth, t_inf, nx, ny, dx, dy):
        self.mach, self.tw, self.re, self.pr = mach, tw, re_unit, pr
        self.nx, self.ny, self.dx, self.dy = nx, ny, dx, dy
        self.xm1 = (GAMMA - 1.0) * mach ** 2
        self.t1 = suth / t_inf
        self.pe = 1.0 / (GAMMA * mach ** 2)
        self.he = 1.0 / self.xm1                      # TE=1，H=T/((γ-1)M²)
        self.haw = self.he * (1.0 + 0.195 * np.sqrt(pr) * mach ** 2)
        ny = self.ny
        self.u = np.full(ny, 1.0)
        self.u0 = self.u.copy()
        self.v = np.zeros(ny)
        self.v0 = self.v.copy()
        self.h = np.full(ny, self.he)
        self.h0 = self.h.copy()
        self.temp = self.xm1 * self.h                  # T/T∞
        self.cmu = self.viscosity(self.temp)
        self.rho = 1.0 / (self.xm1 * self.h)
        self.rhn = self.rho.copy()
        # 壁面：速度 0，温度取壁温
        self.u[0] = self.u0[0] = 0.0
        self.h[0] = self.h0[0] = tw / self.xm1
        self.temp[0] = tw
        self.cmu[0] = self.viscosity(tw)
        self.rho[0] = self.rhn[0] = 1.0 / (self.xm1 * self.h[0])
        self.mest = 1                                  # 0.99 边缘所在的下标（0 起）
        self.flux_history = deque(maxlen=3)          # 最近三站的 ρ̄ū，给 v_by_continuity 用
        self.flux_history.append(self.rho * self.u)

    def viscosity(self, temp):
        return (1.0 + self.t1) * np.asarray(temp) ** 1.5 / (np.asarray(temp) + self.t1)

    def coefficients(self, deno):
        """动量和能量两个方程共用的三对角系数（CLBL 的 50、60 两个循环），内点是下标 1..ny-2。"""
        rho, cmu, v0, dy = self.rho, self.cmu, self.v0, self.dy
        lower = -0.5 * rho[1:-1] * v0[1:-1] / dy - cmu[:-2] / deno
        diag = rho[1:-1] * self.u0[1:-1] / self.dx + (cmu[:-2] + cmu[1:-1]) / deno
        upper = 0.5 * rho[1:-1] * v0[1:-1] / dy - cmu[1:-1] / deno
        return lower, diag, upper

    def solve(self, lower, diag, upper, right, first, last):
        """解三对角方程组：首点的值是 ``first``，末点的值是 ``last``（CLBL 的两行边界条件）。"""
        return tridiagonal(np.concatenate(([0.0], lower, [0.0])),
                           np.concatenate(([1.0], diag, [1.0])),
                           np.concatenate(([0.0], upper, [0.0])),
                           np.concatenate(([first], right, [last])))

    def station(self):
        """推进一站，更新 U、H、V 和半点密度。"""
        ny, dy, dx, re = self.ny, self.dy, self.dx, self.re
        self.u0[-1], self.h0[-1] = 1.0, self.he
        self.rho[-1] = 1.0 / (self.xm1 * self.h0[-1])
        # 动量方程
        lower, diag, upper = self.coefficients(re * dy * dy)
        right = self.rho[1:-1] * self.u0[1:-1] ** 2 / dx
        self.u = self.solve(lower, diag, upper, right, 0.0, 1.0)
        # 能量方程：黏性耗散用刚算出来的 U
        lower, diag, upper = self.coefficients(self.pr * re * dy * dy)
        dissip = self.cmu[1:-1] * (self.u[2:] - self.u[:-2]) ** 2 / (4.0 * re * dy * dy)
        right = self.rho[1:-1] * self.u0[1:-1] * self.h0[1:-1] / dx + dissip
        self.h = self.solve(lower, diag, upper, right, self.h0[0], self.he)
        # 边界层边缘：从上次的 0.99 位置往前 8 个点起找，找不到就保持原值
        start = max(self.mest - 8, 1)
        hit = np.nonzero(self.u[start:] > 0.99)[0]
        if hit.size:
            self.mest = start + hit[0]
        # 温度和半点黏性、密度。CLBL 的 INTERP 只把温度更新到边缘外 13 个点，再往外的温度留着
        # 初始值，边缘处的黏性因此差了约 4%，解在那一格带 1e-6 量级的毛刺（u、T 的三阶差分大三个
        # 量级）。这里把温度在全部内点更新，和 CLBL 只在这一行不同。
        self.temp[1:-1] = self.xm1 * self.h[1:-1]
        self.cmu[1:-1] = self.viscosity(0.5 * (self.temp[1:-1] + self.temp[:-2]))
        self.rhn[1:-1] = (self.pe * GAMMA
                          / (0.5 * (self.h[:-2] + self.h[1:-1]) * (GAMMA - 1.0)))
        # 连续方程。CLBL 是逐点递推 V(M)=R1·V(M-1)-(dy/2dx)(...)，R1=RHN(M-1)/RHN(M)；
        # 两边乘 RHN(M) 以后 RHN(M)·V(M) 就是累加，结果和递推相同。括号里是本站和上一站
        # 的半点质量通量之差，上一站的通量两个点都用上一站的速度 U0。若用本站速度
        # RHO(M-1)*U(M-1)，结果和 Fortran 程序的输出对不上（前十站差到三成）；
        # 按 U0 算能对上单精度的噪声水平，所以这里按 U0。
        flux = self.rho[1:-1] * self.u0[1:-1] + self.rho[:-2] * self.u0[:-2]
        increment = -0.5 * dy / dx * (
            self.rhn[1:-1] * self.u[1:-1] + self.rhn[:-2] * self.u[:-2] - flux)
        self.v[1:-1] = np.cumsum(increment) / self.rhn[1:-1]
        # CLBL 是单精度：速度剖面在相邻两点逐位相同、v 也逐位相同的地方把 v 置零。双精度下
        # 逐位相等几乎不会出现，按单精度取整以后再比，判断才和 CLBL 的一样。
        single = lambda a: np.asarray(a, dtype=np.float32)   # noqa: E731
        quiet = ((single(self.u[1:-1]) == single(self.u[:-2]))
                 & (single(self.u0[1:-1]) == single(self.u0[:-2]))
                 & (single(self.v[1:-1]) == single(self.v[:-2])))
        self.v[1:-1][quiet] = 0.0
        self.u0[1:], self.v0[1:], self.h0[1:] = self.u[1:], self.v[1:], self.h[1:]
        self.rho[1:] = self.rhn[1:]
        self.flux_history.append(self.rho * self.u0)

    def v_by_continuity(self):
        """本站的壁法向速度，由连续方程从最近几站的质量通量积分（见 entrainment）。"""
        return entrainment(self.flux_history, self.dx, np.arange(self.ny) * self.dy, self.rho)

    def skin_friction(self):
        """壁面摩擦系数和传热的量（CLBL 的 CF、ST）。"""
        scale = self.cmu[0] / (self.dy * self.re)
        cf = (4.0 * self.u0[1] - self.u0[2]) * scale
        st = ((3.0 * self.h0[0] - 4.0 * self.h0[1] + self.h0[2]) * scale
              / (2.0 * self.pr * (self.h[0] - self.haw)))
        return cf, st

    def displacement(self):
        """可压位移厚度 δ1=∫(1-ρu/ρ∞u∞)dy（从壁面积到计算域顶）和它的雷诺数 Re·δ1。"""
        integrand = 1.0 - self.rho * self.u0
        delta1 = np.trapezoid(integrand, dx=self.dy)
        return delta1, self.re * delta1


def march(args) -> tuple[March, float]:
    """从前缘推到 ``xf``，或者推到 Re_δ1 第一次达到 ``re_d1`` 的那一站。返回末态和它的 x。

    给了 ``cf_out`` 时沿途每一站的壁面摩擦系数记下来（只在走到 ``xf`` 的口径下有意义）。"""
    dx = args.xf / (args.nx - 1)
    state = March(args.mach, args.tw, args.re, args.pr, args.suth, args.t_inf,
                  args.nx, args.ny, dx, args.dy)
    cf_along = [(0.0, state.skin_friction()[0])] if args.cf_out else None
    target = args.re_d1 if args.re_d1 and args.re_d1 > 0 else None     # 0：走到 xf
    for n in range(1, args.nx):
        if target is not None and state.displacement()[1] >= target:
            return state, (n - 1) * dx
        state.station()
        if cf_along is not None:
            cf_along.append((n * dx, state.skin_friction()[0]))
    if target is not None:
        raise SystemExit(f"Re_delta1 never reaches {target:g} before x={args.xf:g}; "
                         f"the last station has {state.displacement()[1]:.4g}; give a longer --xf")
    if cf_along is not None:
        with Path(args.cf_out).open("w", encoding="utf-8") as f:
            f.write("variables=x,cf\n")
            for x_station, cf in cf_along:
                f.write(f"{x_station:.10g} {cf:.10g}\n")
        print(f"wrote {args.cf_out}")
    return state, args.xf


def mesh_ys(mesh: str, zone: str | None) -> np.ndarray:
    """CGNS 网格里沿 j 的壁法向坐标（取 i、k 都是第一个点的那条线）。

    用安装好的程序包里的读取器（``openjaxTur.mesh.one_zone``）。
    """
    from .. import mesh as _mesh
    return np.asarray(_mesh.one_zone(mesh, zone).coords["Ayy"])[0, :, 0]


def write_profile(path: Path, ys, rho, u, v, temp):
    """按程序读的格式写剖面：表头一行，其后每行 y rho u v T。"""
    with path.open("w", encoding="utf-8") as f:
        f.write("variables=y,d,u,v,T\n")
        for values in zip(ys, rho, u, v, temp):
            f.write(" ".join(f"{value:.10g}" for value in values) + "\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="compressible laminar flat-plate boundary layer "
                                            "marched station by station (CLBL in Python); writes "
                                            "the inlet profile file flow1d-inlet.dat")
    p.add_argument("--mesh", default=None,
                   help="CGNS mesh whose j line gives the y stations of the profile (all length "
                        "units below are this mesh's units)")
    p.add_argument("--zone", default=None, help="zone of the CGNS mesh to read (default: the only "
                                                "or first zone)")
    p.add_argument("--y-file", default=None,
                   help="text file with one y per line; used instead of --mesh")
    p.add_argument("--out", default="flow1d-inlet.dat",
                   help="inlet profile file to write (y stations of the mesh, one row per j point)")
    p.add_argument("--mach", type=float, default=3.0, help="free-stream Mach number")
    p.add_argument("--tw", type=float, default=2.5,
                   help="wall temperature divided by the free-stream temperature")
    p.add_argument("--re", type=float, default=1.0e4,
                   help="Reynolds number per mesh unit (physics.Re of input.json)")
    p.add_argument("--pr", type=float, default=0.7, help="Prandtl number (CLBL itself uses 0.72)")
    p.add_argument("--suth", type=float, default=110.4,
                   help="Sutherland constant in K (CLBL itself uses 110.33)")
    p.add_argument("--t-inf", type=float, default=288.15,
                   help="free-stream temperature in K, only sets Suth/T_inf")
    p.add_argument("--xf", type=float, default=3000.0, help="plate length in mesh units")
    p.add_argument("--nx", type=int, default=20001, help="number of stations along x")
    p.add_argument("--ny", type=int, default=10001, help="number of points along y")
    p.add_argument("--dy", type=float, default=1.0e-3, help="spacing along y in mesh units")
    p.add_argument("--dx", type=float, default=None,
                   help="station spacing along x (default: xf/(nx-1), as in CLBL)")
    p.add_argument("--re-d1", type=float, default=1.0e4,
                   help="stop at the first station whose Reynolds number based on the "
                        "compressible displacement thickness reaches this value; 0 marches to --xf")
    p.add_argument("--profile-out", default=None,
                   help="also write the whole profile here: y rho u v T on the marching grid")
    p.add_argument("--cf-out", default=None,
                   help="also write the skin friction along x here (x cf, one line per station); "
                        "only when marching to --xf")
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.y_file and not args.mesh:
        parser.error("give --mesh or --y-file: the profile is written on those y stations")
    if args.dx is not None:
        args.nx = int(round(args.xf / args.dx)) + 1
    state, x = march(args)
    delta1, re_d1 = state.displacement()
    cf, st = state.skin_friction()
    print(f"station x={x:.6g} mesh units: Re_delta1={re_d1:.6g} delta1={delta1:.6g} "
          f"Cf={cf:.6g} heat-transfer number={st:.6g} (0 at the adiabatic wall temperature)")
    y_grid = np.arange(args.ny) * args.dy
    if args.y_file:
        ys = np.atleast_1d(np.loadtxt(args.y_file))
    else:
        ys = mesh_ys(args.mesh, args.zone)
    if ys[0] != 0.0 or np.any(np.diff(ys) <= 0):
        raise SystemExit("the y stations must start at 0 (the wall) and increase")
    if ys[-1] > y_grid[-1]:
        raise SystemExit(f"the y stations reach {ys[-1]:.6g}, the march only covers {y_grid[-1]:.6g}; "
                         f"raise --ny or --dy")
    # 输出的温度和 CLBL 的 OUTPUT 一样取 H·(γ-1)M²，不受温度数组的更新范围影响
    temp = state.xm1 * state.h
    profile = [np.interp(ys, y_grid, field) for field in
               (state.rho, state.u, state.v_by_continuity(), temp)]
    write_profile(Path(args.out), ys, *profile)
    print(f"wrote {args.out}: {ys.size} points, y from {ys[0]:.6g} to {ys[-1]:.6g}")
    if args.profile_out:
        write_profile(Path(args.profile_out), y_grid, state.rho, state.u, state.v_by_continuity(), temp)
        print(f"wrote {args.profile_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
