#!/usr/bin/env python3
"""Make the comparison figures of the les-dsm-df-hybrid case.

Reads:
  profiles/velocity_transforms.dat   (openjaxTur.utils.velocity_transforms)
  profiles/reynolds_stress.dat       (openjaxTur.utils.reynolds_stress)
  profiles/cf.csv                    (time-mean skin friction along the wall)
  reference/plate_cf_ref.dat         (DNS skin friction)
  reference/reference_sst_cf.npz     (SST skin friction)
  reference/Reynolds+-y+/Uvd+-y+/*.dat          van Driest literature data
  reference/Reynolds+-y+/Reynolds+-y+/*.dat     Pirozzoli 2011 (compressible)
  reference/Reynolds+-y+/Reynolds+-y+/不可压/*.dat  Jimenez 2010 (incompressible)

Outputs (figures/): study_cf.png, study_velocity_transforms.png,
                    study_reynolds_stress.png
Run:
  python case/les-dsm-df-hybrid/plot_comparison.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROF = HERE / "profiles"
REF = HERE / "reference"
FIG = HERE / "figures"
KAPPA, B = 0.41, 5.2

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
    "legend.fontsize": 7.2,
    "legend.frameon": False,
    "savefig.bbox": "tight",
}


def read_dat(path):
    """Read the POINT-format .dat written by tecplot_dat.write_dat."""
    zones = {}
    cur = None
    names = None
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("TITLE"):
                continue
            if s.startswith("VARIABLES"):
                names = [v.strip().strip('"') for v in s.split("=", 1)[1].split(",")]
                continue
            if s.startswith("ZONE"):
                if cur is not None:
                    zones[cur] = {n: np.array(col) for n, col in zip(names, zip(*rows))}
                cur = s.split("T", 1)[1].strip().strip('"')
                rows = []
                continue
            if s.startswith("I ="):
                continue
            rows.append([float(x) for x in s.split()])
    if cur is not None:
        zones[cur] = {n: np.array(col) for n, col in zip(names, zip(*rows))}
    return zones


def load_lit(path):
    a = np.loadtxt(path, ndmin=2)
    return a[:, 0], a[:, 1]


def style(ax):
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True)
    ax.minorticks_on()
    ax.grid(alpha=0.22, which="major", lw=0.5)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(plt_rc)
    FIG.mkdir(exist_ok=True)
    vt = read_dat(PROF / "velocity_transforms.dat")
    rs = read_dat(PROF / "reynolds_stress.dat")
    cf = np.genfromtxt(PROF / "cf.csv", delimiter=",", names=True)
    dns = np.genfromtxt(REF / "plate_cf_ref.dat", skip_header=1)
    sst = np.load(REF / "reference_sst_cf.npz")

    # ---- 1. skin friction in the study region ----
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(dns[:, 0], dns[:, 1], "k-", lw=1.2, label="DNS")
    ax.plot(sst["x"], sst["cf"], "b--", lw=1.2, label="SST")
    ax.plot(cf["x"], cf["cf"], "r-", lw=1.4, label="LES-DSM hybrid + DF")
    m = (cf["x"] >= 2.0) & (cf["x"] <= 2.5)
    vals = np.concatenate([cf["cf"][m],
                           dns[(dns[:, 0] >= 2.0) & (dns[:, 0] <= 2.5), 1],
                           sst["cf"][(sst["x"] >= 2.0) & (sst["x"] <= 2.5)]])
    ax.set_xlim(2.0, 2.5)
    ax.set_ylim(float(vals.min()) * 0.98, float(vals.max()) * 1.02)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$c_f$")
    ax.set_title("time-mean skin friction, study region")
    style(ax)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "study_cf.png", dpi=200)
    plt.close(fig)

    # ---- 2. velocity transformations vs literature ----
    uvd_dir = REF / "Reynolds+-y+" / "Uvd+-y+"
    uvd_lit = [
        ("Fang 2020", uvd_dir / "Uvd-Fang J et al Journal of Fluid Mechanics 2020.dat"),
        ("Tong Fulin", uvd_dir / "Uvd-童福林.dat"),
        ("Xiliang Mach", uvd_dir / "xiliang limach.dat"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    ax = axes[0]
    yl = np.logspace(0, 3.4, 400)
    ax.plot(yl[yl <= 11], yl[yl <= 11], "k-", lw=1.0, label=r"linear $U^+=y^+$")
    ym = yl[yl >= 30]
    ax.plot(ym, np.log(ym) / KAPPA + B, "k--", lw=1.0,
            label=r"log $U^+=\ln y^+/0.41+5.2$")
    for color, zone in zip(("C0", "C1", "C2"), vt):
        z = vt[zone]
        sel = z["yplus"] > 0
        ax.plot(z["yplus"][sel], z["U_VD"][sel], color=color, lw=1.4,
                label="LES-DSM x=%.2f" % float(z["x"][0]))
    for marker, (name, path) in zip(("o", "s", "^"), uvd_lit):
        y, u = load_lit(path)
        ax.plot(y, u, marker, ms=4, mfc="none", ls="none", label=name)
    ax.set_xscale("log")
    ax.set_xlim(1, 3000)
    ax.set_ylim(0, 28)
    ax.set_xlabel(r"$y^+$")
    ax.set_ylabel(r"$U_{VD}^+$")
    ax.set_title("(a) van Driest mean velocity vs literature")
    style(ax)
    ax.legend(loc="lower right", ncol=2, handlelength=1.8, columnspacing=1.0)

    ax = axes[1]
    keys = [("U_VD", "-", "Van Driest"), ("U_TL", "--", "Trettel-Larsson"),
            ("U_eq", "-.", "quasi-eq."), ("U_Griffin", "-", "total stress"),
            ("U_GriffinCT", ":", "const-tau"), ("U_Zhang", "--", "Zhang 2012"),
            ("U_HLPP", "-.", "HLPP 2023")]
    zone_mid = list(vt)[1]
    z = vt[zone_mid]
    for color, (key, ls, lab) in zip(("C0", "C1", "C2", "C3", "C4", "C5", "C6"), keys):
        sel = z["ystar"] > 0
        ax.plot(z["ystar"][sel], z[key][sel], color=color, ls=ls, lw=1.3,
                label="x=%.2f %s" % (float(z["x"][0]), lab))
    xx = np.geomspace(1, 4000, 400)
    ax.plot(xx, 1 / KAPPA * np.log(xx) + B, "k--", lw=1.0,
            label=r"$1/\kappa\ln y^*+5.2$")
    ax.set_xscale("log")
    ax.set_xlim(1, 4000)
    ax.set_ylim(0, 30)
    ax.set_xlabel(r"$y^*$")
    ax.set_ylabel(r"$U_{tr}^+$")
    ax.set_title("(b) velocity transformations")
    style(ax)
    ax.legend(loc="upper left", handlelength=2.2)
    fig.tight_layout()
    fig.savefig(FIG / "study_velocity_transforms.png", dpi=200)
    plt.close(fig)

    # ---- 3. density-weighted Reynolds stresses vs literature ----
    comp = REF / "Reynolds+-y+" / "Reynolds+-y+"
    incomp = comp / "不可压"
    file_map = {
        ("Pirozzoli 2011 (comp.)", "urms"): comp / "urms-Pirozzoli,et al.2011-可压.dat",
        ("Pirozzoli 2011 (comp.)", "vrms"): comp / "vrms-Pirozzoli,et al.2011-可压.dat",
        ("Pirozzoli 2011 (comp.)", "wrms"): comp / "wrms-Pirozzoli,et al.2011-可压.dat",
        ("Pirozzoli 2011 (comp.)", "uv"): comp / "uv-Pirozzoli,et al.2011-可压.dat",
        ("Jimenez 2010 (incomp.)", "urms"): incomp / "urms-Jimenez,et al.2010-不可压.dat",
        ("Jimenez 2010 (incomp.)", "vrms"): incomp / "vrms-Jimenez,et al.2010-不可压.dat",
        ("Jimenez 2010 (incomp.)", "wrms"): incomp / "wrms-Jimenez et al.2010-不可压.dat",
        ("Jimenez 2010 (incomp.)", "uv"): incomp / "uv-Jimenez et al.2010-不可压 .dat",
    }
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.0), sharex=True)
    comps = (("rho_uu_plus", "urms", r"$u_{\rm rms}^+$"),
             ("rho_vv_plus", "vrms", r"$v_{\rm rms}^+$"),
             ("rho_ww_plus", "wrms", r"$w_{\rm rms}^+$"),
             ("rho_uv_plus", "uv", r"$\langle u'v'\rangle^+$"))
    for ax, (key, litkey, ylabel) in zip(axes.flat, comps):
        for color, zone in zip(("C0", "C1", "C2"), rs):
            z = rs[zone]
            sel = z["yplus"] > 0
            val = z[key][sel]
            if litkey != "uv":
                val = np.sqrt(np.maximum(val, 0.0))
            ax.plot(z["yplus"][sel], val, color=color, lw=1.4,
                    label="LES-DSM x=%.2f" % float(z["x"][0]))
        for marker, name in zip(("o", "s"), ("Pirozzoli 2011 (comp.)",
                                             "Jimenez 2010 (incomp.)")):
            path = file_map[(name, litkey)]
            if path.exists():
                y, v = load_lit(path)
                ax.plot(y, v, marker, ms=4, mfc="none", ls="none", label=name)
        ax.set_xscale("log")
        ax.set_xlim(1, 3000)
        ax.set_xlabel(r"$y^+$")
        ax.set_ylabel(ylabel)
        style(ax)
        ax.legend(loc="best", handlelength=1.8)
    fig.suptitle(r"Reynolds stresses $\bar{\rho}\langle u_i'u_j'\rangle/(\rho_w u_\tau^2)$ "
                 "(Reynolds fluctuation, wall-density scaled)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG / "study_reynolds_stress.png", dpi=200)
    plt.close(fig)
    print("wrote figures under", FIG)


if __name__ == "__main__":
    main()
