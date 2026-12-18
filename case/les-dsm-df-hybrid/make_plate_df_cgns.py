#!/usr/bin/env python3
"""Generate the 4-block LES flat-plate CGNS mesh (three-segment streamwise grid).

Streamwise layout (x from 0):
  inlet ramp   x 0 .. 2.0      stretched from s0 to dx_s (350 cells)
  study region x 2.0 .. 2.5    uniform, dx = 0.5/192 (192 cells)
  outlet buffer x 2.5 .. ~2.72 stretched by 1.02 per cell (50 cells)
Wall-normal: ny = 121 (first cell dy = 2e-4, top y = 0.3, geometric stretching).
Spanwise: nz = 121 over z = 0 .. 0.175, periodic (BCSymmetryPolar).
Streamwise: 4 blocks split along i; Jlo wall, Jhi far field, Ilo inflow,
Ihi outflow. Writes the mesh and its block sidecar <out>.json.

Usage:
    python case/les-dsm-df-hybrid/make_plate_df_cgns.py --out plate_df_4blk.cgns
"""
import argparse
import json
import os

import h5py
import numpy as np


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
    """Write one structured zone: coordinates, BCs and 1-to-1 connections."""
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
    """n cells with spacing s_i = s0 * r^i (i = 0..n-1), last spacing s_end, sum length."""
    def total(s0):
        r = (s_end / s0) ** (1.0 / (n - 1))
        return s0 * (1.0 - r ** n) / (1.0 - r)
    lo, hi = 1e-5, 0.2
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if total(mid) < length:
            lo = mid
        else:
            hi = mid
    s0 = 0.5 * (lo + hi)
    r = (s_end / s0) ** (1.0 / (n - 1))
    return s0, r


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x0", type=float, default=0.0)
    ap.add_argument("--ramp", type=float, default=2.0, help="inlet ramp length (x0..x0+ramp)")
    ap.add_argument("--ramp-n", type=int, default=350)
    ap.add_argument("--study", type=float, default=0.5, help="study region length")
    ap.add_argument("--study-n", type=int, default=192)
    ap.add_argument("--buffer-n", type=int, default=50, help="outlet buffer cells")
    ap.add_argument("--buffer-q", type=float, default=1.02,
                    help="outlet buffer per-cell growth ratio")
    ap.add_argument("--ny", type=int, default=121)
    ap.add_argument("--dy0", type=float, default=2e-4)
    ap.add_argument("--top", type=float, default=0.3)
    ap.add_argument("--nz", type=int, default=121)
    ap.add_argument("--lz", type=float, default=0.175)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dx_s = a.study / a.study_n
    s0, r = solve_ramp_start(a.ramp_n, dx_s, a.ramp)
    xr = [a.x0]
    s = s0
    for _ in range(a.ramp_n):
        xr.append(xr[-1] + s)
        s *= r
    xr[-1] = a.x0 + a.ramp
    xs_study = [xr[-1] + k * dx_s for k in range(1, a.study_n + 1)]
    xs_buf = []
    x = xs_study[-1]
    for k in range(1, a.buffer_n + 1):
        x += dx_s * (a.buffer_q ** k)
        xs_buf.append(x)
    xs = np.array(xr + xs_study + xs_buf, dtype=np.float64)

    n = a.ny - 1
    lo, hi = 1.000001, 3.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if a.dy0 * (mid ** n - 1.0) / (mid - 1.0) < a.top:
            lo = mid
        else:
            hi = mid
    ratio = 0.5 * (lo + hi)
    jj = np.arange(a.ny, dtype=np.float64)
    ys = a.dy0 * (ratio ** jj - 1.0) / (ratio - 1.0)
    ys[0] = 0.0
    ys[-1] = a.top
    zs = np.linspace(0.0, a.lz, a.nz)

    ni, nj, nk = len(xs), len(ys), len(zs)
    print("nodes ni=%d nj=%d nk=%d (%.2fM)" % (ni, nj, nk, ni * nj * nk / 1e6))
    print("  x: %.4f .. %.4f  ramp %.4f..%.4f (dx %.5f->%.5f)  study %.4f..%.4f (dx=%.6f)"
          "  buffer dx->%.5f" % (
              xs[0], xs[-1], xs[0], xs[a.ramp_n], xs[1] - xs[0],
              xs[a.ramp_n] - xs[a.ramp_n - 1], xs[a.ramp_n], xs[a.ramp_n + a.study_n],
              dx_s, xs[-1] - xs[-2]))
    print("  y: 0..%.3f dy0=%.2e ratio=%.6f dy_top=%.5f" % (
        ys[-1], ys[1] - ys[0], ratio, ys[-1] - ys[-2]))
    print("  z: 0..%.4f dz=%.6f" % (zs[-1], zs[1] - zs[0]))

    nblk = a.blocks
    cuts = np.linspace(0, ni, nblk + 1).astype(int)
    print("blocks %d, i cuts %s" % (nblk, cuts.tolist()))

    if os.path.exists(a.out):
        os.remove(a.out)
    f = h5py.File(a.out, "w")
    base = _node(f, "Base", "CGNSBase_t", np.array([3, 3], dtype=np.int32))
    names = ["Zone%d" % (b + 1) for b in range(nblk)]
    for b in range(nblk):
        i0, i1 = cuts[b], cuts[b + 1]
        if b > 0:
            i0 -= 1
        xb = np.ascontiguousarray(
            np.broadcast_to(xs[i0:i1].reshape(-1, 1, 1), (i1 - i0, nj, nk)), dtype=np.float64)
        yb = np.ascontiguousarray(
            np.broadcast_to(ys.reshape(1, -1, 1), (i1 - i0, nj, nk)), dtype=np.float64)
        zb = np.ascontiguousarray(
            np.broadcast_to(zs.reshape(1, 1, -1), (i1 - i0, nj, nk)), dtype=np.float64)
        nb = i1 - i0
        bcs = [("Jlo", "BCWall", ([1, 1, 1], [nb, 1, nk])),
               ("Jhi", "BCFarfield", ([1, nj, 1], [nb, nj, nk])),
               ("Klo", "BCSymmetryPolar", ([1, 1, 1], [nb, nj, 1])),
               ("Khi", "BCSymmetryPolar", ([1, 1, nk], [nb, nj, nk]))]
        if b == 0:
            bcs.append(("Ilo", "BCInflow", ([1, 1, 1], [1, nj, nk])))
        if b == nblk - 1:
            bcs.append(("Ihi", "BCOutflow", ([nb, 1, 1], [nb, nj, nk])))
        conns = []
        if b > 0:
            n_prev = cuts[b] - cuts[b - 1] + (1 if b - 1 > 0 else 0)
            conns.append(("%s_Ilo" % names[b], names[b - 1],
                          ([1, 1, 1], [1, nj, nk]),
                          ([n_prev, 1, 1], [n_prev, nj, nk]), [1, 2, 3]))
        if b < nblk - 1:
            conns.append(("%s_Ihi" % names[b], names[b + 1],
                          ([nb, 1, 1], [nb, nj, nk]),
                          ([1, 1, 1], [1, nj, nk]), [1, 2, 3]))
        _zone(base, names[b], xb, yb, zb, bcs, conns)
        print("  %s: ni=%d x=%.4f..%.4f" % (names[b], nb, xs[i0], xs[i1 - 1]))
    f.close()

    side = {"global_vertices": [ni, nj, nk],
            "blocks": [{"name": names[b],
                        "start": [int(cuts[b] - (1 if b > 0 else 0)), 0, 0],
                        "stop": [int(cuts[b + 1]), nj, nk]}
                       for b in range(nblk)]}
    with open(os.path.splitext(a.out)[0] + ".json", "w") as fh:
        json.dump(side, fh, indent=2)
        fh.write("\n")
    print("wrote %s  %.2f MB" % (a.out, os.path.getsize(a.out) / 2 ** 20))
    for xst in (2.1, 2.25, 2.4):
        ig = int(np.argmin(np.abs(xs - xst)))
        b = int(np.searchsorted(cuts, ig, side="right") - 1)
        local = ig - (cuts[b] - (1 if b > 0 else 0)) + 1
        print("  station x=%.2f -> global i=%d block=%d ib=%d (x=%.4f)"
              % (xst, ig, b, local, xs[ig]))


if __name__ == "__main__":
    main()
