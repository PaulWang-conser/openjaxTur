#!/usr/bin/env python3
"""Velocity transformations of the mean profile at collected slice stations.

Implements the Griffin et al. (2021, PNAS) family on the Favre-averaged mean
velocity from the collected slices:

  Van Driest, Trettel-Larsson (Eq. 2), quasi-equilibrium (Eq. 1),
  total-stress (Eq. 4), constant-tau (Eq. 5), Zhang et al. (2012),
  HLPP (Hasan-Larsson-Pirozzoli-Pecnik 2023)

Output: one Tecplot ASCII .dat file with one ordered zone per slice kind
(variables x y yplus ystar rhoplus muplus uplus and each transformed velocity).
"""

from __future__ import annotations

import argparse

import numpy as np

from . import profile_common as pc
from . import tecplot_dat


def transforms(st, params):
    y = st.y
    rp, mp = st.rhoplus, st.muplus
    yp, ystar = st.yplus, st.ystar
    Up = st.u_favre / st.u_tau
    dUp_dyp = pc.deriv5(yp, Up)
    dUp_dystar = pc.deriv5(ystar, Up)
    S_VD = np.sqrt(rp) * dUp_dyp
    S_TL = mp * dUp_dyp
    S_eq = dUp_dystar / mp
    U_VD = pc.cumtrapz(yp, S_VD)
    U_TL = pc.cumtrapz(ystar, S_TL)
    U_eq = pc.cumtrapz(ystar, S_eq)
    tau_plus = S_TL - st.ruv_favre / st.den
    S_t = tau_plus * S_eq / (tau_plus + S_eq - S_TL)
    S_tCT = S_eq / (1.0 + S_eq - S_TL)
    U_Griffin = pc.cumtrapz(ystar, S_t)
    U_GriffinCT = pc.cumtrapz(ystar, S_tCT)

    # Zhang et al. 2012
    S1 = dUp_dyp / mp
    den_z = 1.0 - mp ** 2 * S1
    half = S1 / 2.0
    g = np.where(np.abs(den_z) > 1e-12,
                 (-half + np.sqrt(np.maximum(half ** 2 + den_z, 0.0)))
                 / np.where(np.abs(den_z) > 1e-12, den_z, 1.0), 0.0)
    U_Zhang = pc.cumtrapz(yp, g * S1)

    # HLPP 2023
    kappa, Aplus = 0.41, 17.0
    a_w = np.sqrt(1.9) / params.Ama
    M_tau = st.u_tau / a_w
    f = 19.3 * M_tau
    Di = (1.0 - np.exp(-ystar / Aplus)) ** 2
    Dc = (1.0 - np.exp(-ystar / (Aplus + f))) ** 2
    lndv = np.log(np.maximum(mp, 1e-30) / np.sqrt(np.maximum(rp, 1e-30)))
    factor2 = 1.0 - y * pc.deriv5(y, lndv)
    K = (1.0 + kappa * ystar * Dc) / (1.0 + kappa * ystar * Di) * factor2 * np.sqrt(rp)
    U_HLPP = pc.cumtrapz(Up, K)

    return dict(U_VD=U_VD, U_TL=U_TL, U_eq=U_eq, U_Griffin=U_Griffin,
                U_GriffinCT=U_GriffinCT, U_Zhang=U_Zhang, U_HLPP=U_HLPP, uplus=Up)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    pc.add_common_args(parser)
    args = parser.parse_args(argv)
    params = pc.params_from_args(args)
    kinds = pc.resolve_kinds(args.out_dir, args.prefix, args.kinds)
    variables = ["x", "y", "yplus", "ystar", "rhoplus", "muplus", "uplus",
                 "U_VD", "U_TL", "U_eq", "U_Griffin", "U_GriffinCT",
                 "U_Zhang", "U_HLPP"]
    zones = []
    for kind in kinds:
        st = pc.Station(args.out_dir, args.prefix, kind, args.mesh, params)
        tr = transforms(st, params)
        data = np.vstack([
            np.full_like(st.y, st.x), st.y, st.yplus, st.ystar,
            st.rhoplus, st.muplus, tr["uplus"], tr["U_VD"], tr["U_TL"],
            tr["U_eq"], tr["U_Griffin"], tr["U_GriffinCT"],
            tr["U_Zhang"], tr["U_HLPP"]])
        zones.append({"name": "kind%d_x%.4f" % (kind, st.x), "data": data})
        print("kind %d x=%.4f: u_tau=%.5f y+max=%.1f y*max=%.1f"
              % (kind, st.x, st.u_tau, st.yplus[-1], st.ystar[-1]))
    out = args.out or "velocity_transforms.dat"
    tecplot_dat.write_dat(out, "velocity transformations (Griffin et al. 2021)",
                          variables, zones)
    print("wrote", out)


if __name__ == "__main__":
    main()
