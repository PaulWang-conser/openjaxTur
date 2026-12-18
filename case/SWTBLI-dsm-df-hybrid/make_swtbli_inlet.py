#!/usr/bin/env python3
"""Resample the les-dsm-df-hybrid inlet profile/target to the SWTBLI mm mesh.

The old meshes were in inches (Re=635000 = 25000/mm * 25.4 mm/in); the new
SWTBLI mesh is in mm (Re=25000). Same flow conditions, so:
  * y coordinates are converted inch -> mm (x25.4)
  * Lx, Ly, Lz in the target are converted inch -> mm (x25.4)
  * stresses/velocities/density/T are dimensionless and unchanged
  * both files are resampled onto the new SWTBLI inlet j line (131 nodes)
Above the old profile top (0.3 in = 7.62 mm) the inflow goes to free stream
(rho=1,u=1,v=0,T=1) and target stresses go to zero with constant length scales.

Usage:
  python case/SWTBLI-dsm-df-hybrid/make_swtbli_inlet.py
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "les-dsm-df-hybrid"
IN_PER_MM = 25.4

# New mesh wall-normal grid (keep identical to make_swtbli_df_cgns.py)
LY = 12.7
NY = 131
N_LOW = 105
Y_SPLIT = 4.0
DY1 = 0.002032


def solve_geom(ratio_lo, ratio_hi, fn, target, increasing=True):
    lo, hi = ratio_lo, ratio_hi
    for _ in range(160):
        mid = 0.5 * (lo + hi)
        if (fn(mid) < target) == increasing:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def new_y():
    nl = N_LOW - 1
    def tot_low(r):
        return DY1 * (r ** nl - 1.0) / (r - 1.0)
    r_low = solve_geom(1.0000001, 3.0, tot_low, Y_SPLIT, True)
    j = np.arange(N_LOW, dtype=np.float64)
    yl = DY1 * (r_low ** j - 1.0) / (r_low - 1.0)
    yl[0] = 0.0
    yl[-1] = Y_SPLIT
    s_last = DY1 * r_low ** (nl - 1)
    m = NY - N_LOW
    def tot_up(g):
        return s_last * (g ** m - 1.0) / (g - 1.0)
    g = solve_geom(1.0000001, 3.0, tot_up, LY - Y_SPLIT, True)
    yu = Y_SPLIT + s_last * (g ** np.arange(1, m + 1) - 1.0) / (g - 1.0)
    yu[-1] = LY
    return np.concatenate([yl, yu])


def main():
    y_new = new_y()
    old_in = np.loadtxt(OLD / "plate_inlet.dat", skiprows=1)
    old_y_mm = old_in[:, 0] * IN_PER_MM
    vals = {}
    for col, name in enumerate(("rho", "u", "v", "T"), start=1):
        vi = np.interp(y_new, old_y_mm, old_in[:, col])
        # above old top use free stream
        vi[y_new > old_y_mm[-1] + 1e-12] = (1.0, 1.0, 0.0, 1.0)[col - 1]
        vals[name] = vi
    out = np.column_stack([y_new, vals["rho"], vals["u"], vals["v"], vals["T"]])
    with (HERE / "SWTBLI_inlet.dat").open("w", encoding="utf-8") as fh:
        fh.write("variables=y,rho,u,v,T\n")
        for row in out:
            fh.write(" ".join("%.10e" % v for v in row) + "\n")

    old_t = np.loadtxt(OLD / "plate_target.dat", comments="#")
    old_yt_mm = old_t[:, 0] * IN_PER_MM
    out_t = np.zeros((NY, 10))
    out_t[:, 0] = y_new
    for col in range(1, 10):
        vi = np.interp(y_new, old_yt_mm, old_t[:, col])
        if col in range(1, 7):               # stresses -> 0 above old top
            vi[y_new > old_yt_mm[-1] + 1e-12] = 0.0
        else:                                # length scales -> x25.4 (mm), hold last
            vi = vi * IN_PER_MM
            vi[y_new > old_yt_mm[-1] + 1e-12] = old_t[-1, col] * IN_PER_MM
        out_t[:, col] = vi
    with (HERE / "SWTBLI_target.dat").open("w", encoding="utf-8") as fh:
        fh.write("# y uu uv uw vv vw ww Lx Ly Lz\n")
        for row in out_t:
            fh.write(" ".join("%.10e" % v for v in row) + "\n")

    print("wrote SWTBLI_inlet.dat / SWTBLI_target.dat, rows=%d" % NY)
    print("y: %.6f .. %.6f mm; delta-scale check: y[1]=%.6f, old y[1]=%.6f mm"
          % (y_new[0], y_new[-1], y_new[1], old_y_mm[1]))
    print("target L min (mm):", out_t[:, 7:10].min(axis=0),
          "stress max:", out_t[:, 1:7].max())


if __name__ == "__main__":
    main()
