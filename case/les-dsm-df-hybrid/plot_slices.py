#!/usr/bin/env python3
"""Make cross-section contour snapshots of the les-dsm-df-hybrid case.

Reads the final Tecplot binary field plate_df_4blk-field-00060728.plt (local
only, not committed: 349 MB) and writes continuous-colour contour figures:

  figures/slice_xy_mach.png  Mach number on the mid-span x-y plane (z = 0.0875),
                             study region x = 2.0..2.5
  figures/slice_xz_u.png     streamwise velocity near the wall (j = 6, y = 1.3e-3),
                             study region x = 2.0..2.5
  figures/slice_yz_mach.png  Mach number on the y-z plane at x = 2.25

The four blocks are stitched along x across their 1-to-1 interfaces (the
duplicate interface plane is dropped), so the contours are continuous across
blocks. Colour maps are continuous (Gouraud-shaded pcolormesh, no discrete
levels). All axes use equal aspect (no geometric stretching).

Run:
  python case/les-dsm-df-hybrid/plot_slices.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG = HERE / "figures"
FIELD = HERE / "plate_df_4blk-field-00060728.plt"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from openjaxTur import tecplot  # noqa: E402

plt_rc = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.minor.size": 2,
    "ytick.minor.size": 2,
    "font.size": 9,
    "axes.labelsize": 10,
    "savefig.bbox": "tight",
}


def load_stitched(path):
    """Read the .plt and stitch the four blocks along x (drop duplicate plane)."""
    data = tecplot.read_plt(str(path))
    variables = data["variables"]
    nvar = len(variables)
    planes = []
    for zone in data["zones"]:
        planes.append(zone["data"].reshape(nvar, zone["k"], zone["j"], zone["i"]))

    def field(name):
        idx = variables.index(name)
        parts = [planes[0][idx]]
        for arr in planes[1:]:
            parts.append(arr[idx][:, :, 1:])
        return np.concatenate(parts, axis=2)

    x = field("x")[0, 0, :]
    y = field("y")[0, :, 0]
    z = field("z")[:, 0, 0]
    return x, y, z, {name: field(name) for name in variables}


def draw(ax, fig, X, Y, C, *, xlabel, ylabel, title, clabel,
         vmin=None, vmax=None, cmap="turbo"):
    mesh = ax.pcolormesh(X, Y, C, shading="gouraud", cmap=cmap,
                         vmin=vmin, vmax=vmax, rasterized=True)
    cb = fig.colorbar(mesh, ax=ax, pad=0.015, fraction=0.035)
    cb.set_label(clabel)
    cb.ax.tick_params(direction="in", which="both", right=True, top=True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)
    ax.minorticks_on()
    return mesh


def main():
    if not FIELD.is_file():
        raise SystemExit(
            f"final field not found: {FIELD}\n"
            "it is not committed (349 MB); regenerate it with "
            "python -m openjaxTur.utils.npz_to_plt --mesh plate_df_4blk.cgns "
            "--npz <final checkpoint>.npz --out plate_df_4blk-field-00060728.plt")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(plt_rc)
    FIG.mkdir(exist_ok=True)
    x, y, z, f = load_stitched(FIELD)
    nk, nj, ni = f["Ma"].shape
    k_mid = (nk - 1) // 2
    j_wall = 6
    ix = int(np.argmin(np.abs(x - 2.25)))

    study = (2.0, 2.5)
    y_lim = 0.15

    # 1) x-y mid-span Mach number (study region)
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    X, Y = np.meshgrid(x, y, indexing="xy")
    draw(ax, fig, X, Y, f["Ma"][k_mid], xlabel=r"$x$", ylabel=r"$y$",
         title=r"Mach number, $z = %.4f$ (mid-span), study region" % z[k_mid],
         clabel=r"$Ma$", vmin=0.0, vmax=2.4)
    ax.set_xlim(*study)
    ax.set_ylim(0.0, y_lim)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(FIG / "slice_xy_mach.png", dpi=200)
    plt.close(fig)

    # 2) x-z near-wall streamwise velocity (study region)
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    X, Z = np.meshgrid(x, z, indexing="xy")
    U = f["u"][:, j_wall, :]
    draw(ax, fig, X, Z, U, xlabel=r"$x$", ylabel=r"$z$",
         title=r"streamwise velocity $u$, $y = %.4f$ (j = %d), study region" % (y[j_wall], j_wall),
         clabel=r"$u / U_\infty$", vmin=float(U.min()), vmax=float(U.max()))
    ax.set_xlim(*study)
    ax.set_ylim(float(z[0]), float(z[-1]))
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(FIG / "slice_xz_u.png", dpi=200)
    plt.close(fig)

    # 3) y-z cross-stream Mach number at x = 2.25
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    Zg, Yg = np.meshgrid(z, y, indexing="xy")
    draw(ax, fig, Zg, Yg, f["Ma"][:, :, ix].T, xlabel=r"$z$", ylabel=r"$y$",
         title=r"Mach number, $x = %.2f$" % x[ix],
         clabel=r"$Ma$", vmin=0.0, vmax=2.4)
    ax.set_xlim(float(z[0]), float(z[-1]))
    ax.set_ylim(0.0, y_lim)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(FIG / "slice_yz_mach.png", dpi=200)
    plt.close(fig)
    print("wrote figures under", FIG)


if __name__ == "__main__":
    main()
