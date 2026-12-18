"""Shared helpers for the slice-based wall-normal profile utilities.

Reads collected slices (prefix-slice-kind.bin/.json) together with the CGNS
mesh, averages in time and along the spanwise direction, and provides the
grid derivatives used by the velocity-transformation and Reynolds-stress
scripts. The slice frames are primitive variables (rho, u, v, w, T).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import mesh as mesh_mod
from .. import slices as slice_store
from ..viscous import PhysParams


def params_from_args(args) -> PhysParams:
    return PhysParams(gamma=1.4, Ama=float(args.ama), Re=float(args.re),
                      Ref_T=float(args.ref_t), Pr=float(getattr(args, "pr", 0.7)))


def mu_of(T, params: PhysParams):
    T = np.asarray(T, dtype=np.float64)
    return params.amu_C0 * T ** 1.5 / (params.Tsb + T)


def deriv5(y, f):
    """5-point Lagrange derivative on a non-uniform grid (one-sided at the edges)."""
    y = np.asarray(y, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    n = len(y)
    d = np.zeros(n)
    for i in range(n):
        if i < 2:
            ids = [0, 1, 2, 3, 4]
        elif i > n - 3:
            ids = [n - 5, n - 4, n - 3, n - 2, n - 1]
        else:
            ids = [i - 2, i - 1, i, i + 1, i + 2]
        s = 0.0
        for a in ids:
            if a == i:
                s += f[i] * sum(1.0 / (y[i] - y[k]) for k in ids if k != i)
                continue
            prod = 1.0 / (y[a] - y[i])
            for b in ids:
                if b == a or b == i:
                    continue
                prod *= (y[i] - y[b]) / (y[a] - y[b])
            s += f[a] * prod
        d[i] = s
    return d


def cumtrapz(x, f):
    x = np.asarray(x, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    out = np.zeros_like(f)
    out[1:] = np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))
    return out


class Station:
    """Time- and spanwise-averaged profiles at one collected slice."""

    def __init__(self, out_dir, prefix, kind, mesh_path, params: PhysParams):
        out_dir = Path(out_dir)
        frames, frames_meta = slice_store.load(str(out_dir), prefix, kind)
        if frames is None:
            raise FileNotFoundError(
                "no slices for %s-slice-%d under %s" % (prefix, kind, out_dir))
        index_path = out_dir / ("%s-slice-%d.json" % (prefix, kind))
        index = json.loads(index_path.read_text(encoding="utf-8"))
        zone_name = index["block"]
        ib = int(index["ib"])
        zones = mesh_mod.read_cgns_zones(str(mesh_path))
        zone = next((z for z in zones if z.name == zone_name), None)
        if zone is None:
            raise KeyError("zone %r not found in %s" % (zone_name, mesh_path))
        coords = zone.coords
        xcol = np.asarray(coords["Axx"])[:, :, ib - 1]
        ycol = np.asarray(coords["Ayy"])[:, :, ib - 1]
        self.x = float(xcol.mean())
        self.y = np.asarray(ycol.mean(axis=0), dtype=np.float64)
        self.nframes = int(frames.shape[0])

        rho_tk = np.asarray(frames[:, 0, :, :, 0], dtype=np.float64)
        u_tk = np.asarray(frames[:, 1, :, :, 0], dtype=np.float64)
        v_tk = np.asarray(frames[:, 2, :, :, 0], dtype=np.float64)
        w_tk = np.asarray(frames[:, 3, :, :, 0], dtype=np.float64)
        T_tk = np.asarray(frames[:, 4, :, :, 0], dtype=np.float64)

        self.rho = rho_tk.mean(axis=(0, 1))
        self.T = T_tk.mean(axis=(0, 1))
        self.u_reynolds = u_tk.mean(axis=(0, 1))
        self.v_reynolds = v_tk.mean(axis=(0, 1))
        self.w_reynolds = w_tk.mean(axis=(0, 1))
        ru = (rho_tk * u_tk).mean(axis=(0, 1))
        rv = (rho_tk * v_tk).mean(axis=(0, 1))
        self.u_favre = ru / self.rho
        self.v_favre = rv / self.rho
        self.ruv_favre = ((rho_tk * u_tk * v_tk).mean(axis=(0, 1))
                          - ru * rv / self.rho)

        up = u_tk - self.u_reynolds
        vp = v_tk - self.v_reynolds
        wp = w_tk - self.w_reynolds
        # Reynolds fluctuations, scaled by the mean density profile
        self.rho_uu = self.rho * (up * up).mean(axis=(0, 1))
        self.rho_vv = self.rho * (vp * vp).mean(axis=(0, 1))
        self.rho_ww = self.rho * (wp * wp).mean(axis=(0, 1))
        self.rho_uv = self.rho * (up * vp).mean(axis=(0, 1))

        self.rho_w = float(self.rho[0])
        self.T_w = float(self.T[0])
        self.mu_w = float(mu_of(self.T_w, params))
        # wall shear from the 5-point one-sided derivative of the Favre mean u
        self.tau_w = self.mu_w * float(deriv5(self.y, self.u_favre)[0])
        self.u_tau = float(np.sqrt(max(self.tau_w / self.rho_w, 1e-30)))
        self.nu_w = self.mu_w / self.rho_w
        self.yplus = self.y * self.u_tau / self.nu_w
        self.rhoplus = self.rho / self.rho_w
        self.muplus = mu_of(self.T, params) / self.mu_w
        self.ystar = self.yplus * np.sqrt(self.rhoplus) / self.muplus
        self.den = self.rho_w * self.u_tau * self.u_tau


def add_common_args(parser):
    parser.add_argument("--mesh", required=True, help="CGNS mesh file")
    parser.add_argument("--out-dir", required=True,
                        help="directory holding <prefix>-slice-<kind>.bin/.json")
    parser.add_argument("--prefix", required=True, help="output prefix of the run")
    parser.add_argument("--re", type=float, required=True, help="physics.Re")
    parser.add_argument("--ama", type=float, required=True, help="physics.Ama")
    parser.add_argument("--ref-t", type=float, default=288.15,
                        help="physics.ref_t (K), default 288.15")
    parser.add_argument("--pr", type=float, default=0.7, help="physics.pr, default 0.7")
    parser.add_argument("--kinds", type=int, nargs="+", default=None,
                        help="slice kinds to process (default: 0, 1, 2, ... until missing)")
    parser.add_argument("--out", default=None, help="output .dat path")
    return parser


def resolve_kinds(out_dir, prefix, kinds):
    if kinds:
        return list(kinds)
    out_dir = Path(out_dir)
    found = []
    k = 0
    while (out_dir / ("%s-slice-%d.json" % (prefix, k))).exists():
        found.append(k)
        k += 1
    if not found:
        raise FileNotFoundError("no %s-slice-*.json under %s" % (prefix, out_dir))
    return found
