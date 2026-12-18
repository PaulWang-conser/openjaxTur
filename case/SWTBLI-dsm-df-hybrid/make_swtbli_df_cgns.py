#!/usr/bin/env python3
"""Generate the 4-block SWTBLI-DSM-DF CGNS mesh (mm units, 10.00M nodes).

Reproduces the paper flow domain (Tong et al. 2021, Mach 2.25, shock angle 33.2 deg):
  x: 0 .. 137.6 mm  (inlet ramp 0..76.2: 433 cells stretched; interaction 76.2..127.0:
     480 cells uniform dx=0.105833 mm; outlet buffer 127.0..137.6: 28 cells growing)
  y: 0 .. 12.7 mm   (two-zone geometric: 105 nodes 0..4.0 mm, r=1.043932, dy1=0.002032 mm;
     26 intervals 4.0..12.7 mm, g=1.04997; top spacing 0.576 mm)
  z: 0 .. 4.4 mm    (81 nodes / 80 uniform cells, periodic BCSymmetryPolar)
  4 blocks split along i at global node cuts [0, 235, 471, 706, 942].
  Boundaries: Jlo wall, Jhi farfield (+ incident-shock special boundary script at
  x>=82.2 mm), Zone1 Ilo inflow, Zone4 Ihi supersonic outflow, K periodic,
  1-to-1 interfaces between blocks.

Usage:
    python case/SWTBLI-dsm-df-hybrid/make_swtbli_df_cgns.py --out SWTBLI_4blk.cgns
"""
import argparse
import json
import os

import h5py
import numpy as np

LX = 137.6
LY = 12.7
LZ = 4.4
X_RAMP = 76.2
X_FINE_END = 127.0
N_RAMP = 433
N_INTERACTION = 480
N_BUFFER = 28
NY = 131
N_LOW = 105
Y_SPLIT = 4.0
DY1 = 0.002032
NZ = 81
N_BLOCKS = 4


def _dims(group, value, dtype=np.int32):
    group.create_dataset(" data", data=np.asarray(value, dtype=dtype))


def _node(parent, name, label, value=None, dtype=np.int32):
    g = parent.create_group(name)
    g.attrs.create("label", np.bytes_(label))
    g.attrs.create("name", np.bytes_(name))
    if value is not None:
        _dims(g, value, dtype)
    return g


def _zone(parent, name, x, y, z, bcs, conns):
    ni, nj, nk = x.shape
    znode = _node(parent, name, "Zone_t",
                  np.array([[ni, nj, nk], [ni - 1, nj - 1, nk - 1], [0, 0, 0]], dtype=np.int32))
    _node(znode, "ZoneType", "ZoneType_t",
          np.frombuffer(b"Structured", dtype=np.int8), np.int8)
    gc = _node(znode, "GridCoordinates", "GridCoordinates_t")
    for cname, arr in (("CoordinateX", x), ("CoordinateY", y), ("CoordinateZ", z)):
        c = _node(gc, cname, "DataArray_t")
        _dims(c, np.ascontiguousarray(arr.transpose(2, 1, 0)), np.float64)
    if bcs:
        zbc = _node(znode, "ZoneBC", "ZoneBC_t")
        for side, kind, (lo, hi) in bcs:
            b = _node(zbc, side, "BC_t")
            _dims(b, np.frombuffer(kind.encode("ascii"), dtype=np.int8), np.int8)
            pr = _node(b, "PointRange", "IndexRange_t")
            _dims(pr, np.array([lo, hi], dtype=np.int32), np.int32)
    if conns:
        zgc = _node(znode, "ZoneGridConnectivity", "ZoneGridConnectivity_t")
        for cname, donor, (lo, hi), (dlo, dhi), tr in conns:
            c = _node(zgc, cname, "GridConnectivity1to1_t")
            _dims(c, np.frombuffer(donor.encode("ascii"), dtype=np.int8), np.int8)
            pr = _node(c, "PointRange", "IndexRange_t")
            _dims(pr, np.array([lo, hi], dtype=np.int32), np.int32)
            pd = _node(c, "PointRangeDonor", "IndexRange_t")
            _dims(pd, np.array([dlo, dhi], dtype=np.int32), np.int32)
            t = _node(c, "Transform", '"int[IndexDimension]"')
            _dims(t, np.array(tr, dtype=np.int32), np.int32)


def solve_ramp_start(n, s_end, length):
    """n cells, spacing s_i = s0*r^i, last spacing s_end, total length."""
    def total(s0):
        r = (s_end / s0) ** (1.0 / (n - 1))
        return s0 * (1.0 - r ** n) / (1.0 - r)
    lo, hi = 1e-6, length
    for _ in range(160):
        mid = 0.5 * (lo + hi)
        if total(mid) < length:
            lo = mid
        else:
            hi = mid
    s0 = 0.5 * (lo + hi)
    return s0, (s_end / s0) ** (1.0 / (n - 1))


def solve_growth(first, n, length):
    """n cells, first spacing first, ratio g>1, total length."""
    if first * n >= length * 0.999999:
        return 1.0
    lo, hi = 1.0000001, 3.0
    for _ in range(160):
        mid = 0.5 * (lo + hi)
        tot = first * (mid ** n - 1.0) / (mid - 1.0)
        if tot < length:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dx = (X_FINE_END - X_RAMP) / N_INTERACTION
    s0, r_up = solve_ramp_start(N_RAMP, dx, X_RAMP)
    xr = [0.0]
    s = s0
    for _ in range(N_RAMP):
        xr.append(xr[-1] + s)
        s *= r_up
    xr[-1] = X_RAMP
    xint = [X_RAMP + k * dx for k in range(1, N_INTERACTION + 1)]
    xint[-1] = X_FINE_END
    g_buf = solve_growth(dx, N_BUFFER, LX - X_FINE_END)
    xbuf = [X_FINE_END + dx * (g_buf ** k - 1.0) / (g_buf - 1.0)
            for k in range(1, N_BUFFER + 1)]
    xs = np.array(xr + xint + xbuf, dtype=np.float64)
    xs[-1] = LX

    nl_int = N_LOW - 1
    lo, hi = 1.0000001, 3.0
    for _ in range(160):
        mid = 0.5 * (lo + hi)
        tot = DY1 * (mid ** nl_int - 1.0) / (mid - 1.0)
        if tot < Y_SPLIT:
            lo = mid
        else:
            hi = mid
    r_low = 0.5 * (lo + hi)
    jl = np.arange(N_LOW, dtype=np.float64)
    yl = DY1 * (r_low ** jl - 1.0) / (r_low - 1.0)
    yl[0] = 0.0
    yl[-1] = Y_SPLIT
    s_last = DY1 * r_low ** (nl_int - 1)
    m_up = NY - N_LOW
    g_up = solve_growth(s_last, m_up, LY - Y_SPLIT)
    yu = Y_SPLIT + s_last * (g_up ** np.arange(1, m_up + 1) - 1.0) / (g_up - 1.0)
    yu[-1] = LY
    ys = np.concatenate([yl, yu])
    zs = np.linspace(0.0, LZ, NZ)

    ni, nj, nk = len(xs), NY, NZ
    cuts = np.linspace(0, ni, N_BLOCKS + 1).astype(int)
    print("nodes ni=%d nj=%d nk=%d (%.2fM)" % (ni, nj, nk, ni * nj * nk / 1e6))
    print("  x: 0..%.3f mm  ramp %.4f..%.4f (s0=%.4fmm, r=%.8f)  int %.4f..%.4f (dx=%.5fmm)  buf dx->%.4fmm"
          % (xs[-1], xs[0], xs[N_RAMP], s0, r_up, xs[N_RAMP], xs[N_RAMP + N_INTERACTION],
             dx, xs[-1] - xs[-2]))
    print("  y: 0..%.3f mm  low %d nodes to %.2f (r=%.6f, dy1=%.4f)  up g=%.5f dy_top=%.4f"
          % (ys[-1], N_LOW, Y_SPLIT, r_low, ys[1], g_up, ys[-1] - ys[-2]))
    print("  z: 0..%.3f mm  dz=%.5f" % (zs[-1], zs[1] - zs[0]))
    print("  blocks %d cuts %s" % (N_BLOCKS, cuts.tolist()))

    if os.path.exists(a.out):
        os.remove(a.out)
    with h5py.File(a.out, "w") as f:
        base = _node(f, "Base", "CGNSBase_t", np.array([3, 3], dtype=np.int32))
        names = ["Zone%d" % (b + 1) for b in range(N_BLOCKS)]
        for b in range(N_BLOCKS):
            i0, i1 = cuts[b], cuts[b + 1]
            if b > 0:
                i0 -= 1
            nbi = i1 - i0
            xb = np.ascontiguousarray(np.broadcast_to(xs[i0:i1].reshape(-1, 1, 1), (nbi, nj, nk)), dtype=np.float64)
            yb = np.ascontiguousarray(np.broadcast_to(ys.reshape(1, -1, 1), (nbi, nj, nk)), dtype=np.float64)
            zb = np.ascontiguousarray(np.broadcast_to(zs.reshape(1, 1, -1), (nbi, nj, nk)), dtype=np.float64)
            bcs = [("Jlo", "BCWall", ([1, 1, 1], [nbi, 1, nk])),
                   ("Jhi", "BCFarfield", ([1, nj, 1], [nbi, nj, nk])),
                   ("Klo", "BCSymmetryPolar", ([1, 1, 1], [nbi, nj, 1])),
                   ("Khi", "BCSymmetryPolar", ([1, 1, nk], [nbi, nj, nk]))]
            if b == 0:
                bcs.append(("Ilo", "BCInflow", ([1, 1, 1], [1, nj, nk])))
            if b == N_BLOCKS - 1:
                bcs.append(("Ihi", "BCOutflowSupersonic", ([nbi, 1, 1], [nbi, nj, nk])))
            conns = []
            if b > 0:
                n_prev = cuts[b] - cuts[b - 1] + (1 if b - 1 > 0 else 0)
                conns.append(("%s_Ilo" % names[b], names[b - 1],
                              ([1, 1, 1], [1, nj, nk]),
                              ([n_prev, 1, 1], [n_prev, nj, nk]), [1, 2, 3]))
            if b < N_BLOCKS - 1:
                conns.append(("%s_Ihi" % names[b], names[b + 1],
                              ([nbi, 1, 1], [nbi, nj, nk]),
                              ([1, 1, 1], [1, nj, nk]), [1, 2, 3]))
            _zone(base, names[b], xb, yb, zb, bcs, conns)
            print("  %s: ni=%d x=%.3f..%.3f mm" % (names[b], nbi, xs[i0], xs[i1 - 1]))

    side = {"global_vertices": [ni, nj, nk],
            "blocks": [{"name": names[b],
                        "start": [int(cuts[b] - (1 if b > 0 else 0)), 0, 0],
                        "stop": [int(cuts[b + 1]), nj, nk]}
                       for b in range(N_BLOCKS)]}
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(side, fh, indent=2)
        fh.write("\n")
    print("wrote %s  %.2f MB" % (a.out, os.path.getsize(a.out) / 2 ** 20))
    for xst in (38.1, 61.0, 82.2, 94.0, 101.6):
        ig = int(np.argmin(np.abs(xs - xst)))
        b = int(np.searchsorted(cuts, ig, side="right") - 1)
        local = ig - (cuts[b] - (1 if b > 0 else 0)) + 1
        print("  station x~%.2f -> global i=%d block=%d local=%d x=%.4f mm"
              % (xst, ig, b, local, xs[ig]))


if __name__ == "__main__":
    main()
