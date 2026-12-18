#!/usr/bin/env python3
"""Density-weighted Reynolds stresses (Reynolds fluctuations) at slice stations.

The fluctuations are Reynolds fluctuations u' = u - u_bar (not Favre u''), and
the stresses are scaled with the mean density profile and the wall density:

    rho_bar <u_i' u_j'> / (rho_w u_tau^2)

Output: one Tecplot ASCII .dat file with one ordered zone per slice kind
(variables x y yplus rho_uu_plus rho_vv_plus rho_ww_plus rho_uv_plus).
"""

from __future__ import annotations

import argparse

import numpy as np

from . import profile_common as pc
from . import tecplot_dat


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    pc.add_common_args(parser)
    args = parser.parse_args(argv)
    params = pc.params_from_args(args)
    kinds = pc.resolve_kinds(args.out_dir, args.prefix, args.kinds)
    variables = ["x", "y", "yplus", "rho_uu_plus", "rho_vv_plus",
                 "rho_ww_plus", "rho_uv_plus"]
    zones = []
    for kind in kinds:
        st = pc.Station(args.out_dir, args.prefix, kind, args.mesh, params)
        data = np.vstack([
            np.full_like(st.y, st.x), st.y, st.yplus,
            st.rho_uu / st.den, st.rho_vv / st.den,
            st.rho_ww / st.den, st.rho_uv / st.den])
        zones.append({"name": "kind%d_x%.4f" % (kind, st.x), "data": data})
        print("kind %d x=%.4f: peak rho_uu_plus=%.3f  rho_uv_plus=%.3f"
              % (kind, st.x, float((st.rho_uu / st.den).max()),
                 float((st.rho_uv / st.den).min())))
    out = args.out or "reynolds_stress.dat"
    tecplot_dat.write_dat(
        out,
        "density-weighted Reynolds stresses, Reynolds fluctuations "
        "(rho_bar<u_i'u_j'>/(rho_w u_tau^2))",
        variables, zones)
    print("wrote", out)


if __name__ == "__main__":
    main()
