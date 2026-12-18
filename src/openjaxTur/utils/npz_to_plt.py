#!/usr/bin/env python3
"""Convert a solver checkpoint (.npz) to a Tecplot binary .plt file.

One ORDERED zone per block, variables x y z rho u v w T p Ma (same layout as
the rolling output). Checkpoints store primitive variables (rho, u, v, w, T);
the pressure and Mach number are derived with the gamma and Ama recorded in the
checkpoint metadata.

Usage:
    python -m openjaxTur.utils.npz_to_plt --mesh plate.cgns \
        --npz output/plate-istep-00006000.npz --out output/plate-field.plt
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .. import io, mesh as mesh_mod, tecplot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mesh", required=True, help="CGNS mesh file")
    parser.add_argument("--npz", required=True, help="checkpoint .npz file")
    parser.add_argument("--out", default=None, help="output .plt path")
    args = parser.parse_args(argv)

    meta, blocks, fields = io.load_checkpoint(args.npz)
    gamma = float(meta["gamma"])
    ama = float(meta["Ama"])
    step = int(meta.get("step", 0))
    t = float(meta.get("t", 0.0))
    zones = mesh_mod.read_cgns_zones(args.mesh)
    if len(zones) != len(fields):
        raise ValueError("checkpoint has %d block(s) but the mesh has %d zone(s)"
                         % (len(fields), len(zones)))
    zones_out = []
    for zone, field in zip(zones, fields):
        rho, u, v, w, temp = (np.asarray(field[i], dtype=np.float64) for i in range(5))
        x = np.asarray(zone.coords["Axx"], dtype=np.float64)
        y = np.asarray(zone.coords["Ayy"], dtype=np.float64)
        z = np.asarray(zone.coords["Azz"], dtype=np.float64)
        p = rho * temp / (gamma * ama * ama)
        c = np.sqrt(temp) / ama
        Ma = np.sqrt(u * u + v * v + w * w) / c
        nk, nj, ni = rho.shape
        data = np.stack([x.ravel(), y.ravel(), z.ravel(), rho.ravel(),
                         u.ravel(), v.ravel(), w.ravel(), temp.ravel(),
                         p.ravel(), Ma.ravel()])
        zones_out.append({"name": zone.name, "i": ni, "j": nj, "k": nk,
                          "solution_time": t, "strand": -1, "aux": [],
                          "data": data})
    out = args.out or (args.npz.rsplit(".", 1)[0] + "-field.plt")
    tecplot.write_plt("step %d t=%g" % (step, t), tecplot.VARIABLES,
                      zones_out, out, precision="float32")
    print("wrote", out)


if __name__ == "__main__":
    main()
