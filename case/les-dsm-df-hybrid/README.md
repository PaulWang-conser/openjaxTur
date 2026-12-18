# les-dsm-df-hybrid

LES of a Mach 2.25 flat-plate turbulent boundary layer on a 4-block CGNS mesh:
three-segment streamwise grid, digital-filter turbulent inflow, hybrid
(UP7/WENO7/WENO5) inviscid scheme, CD6 viscous terms, dynamic Smagorinsky
subgrid model, two-float precision.

Run to t = 12 (step 60728), statistics averaged over t in [6, 12].
Flow parameters: Re = 635000, Ama = 2.25, Ref_T = 169.44 K, Pr = 0.7,
Prt = 0.9, isothermal wall Tw = 1.9.

## Contents

| Path | Description |
|---|---|
| make_plate_df_cgns.py | generates the 4-block CGNS mesh `plate_df_4blk.cgns` and its `plate_df_4blk.json` sidecar |
| plate_df_4blk.cgns, plate_df_4blk.json | 4-zone CGNS mesh and its block sidecar — generated locally, not committed (209 MB) |
| input.json | run configuration (statistics, collection slices) |
| plate_inlet.dat, plate_target.dat | steady inflow profile and digital-filter target |
| plate_df_4blk-field-00060728.plt | final field at t = 12 (Tecplot binary, 4 zones, x y z rho u v w T p Ma) — local only, not committed (349 MB); regenerate with `openjaxTur.utils.npz_to_plt` |
| profiles/cf.csv | time-mean skin friction along the wall |
| profiles/velocity_transforms.dat | Griffin (2021) family velocity transformations at x = 2.10 / 2.25 / 2.40 |
| profiles/reynolds_stress.dat | density-weighted Reynolds stresses (Reynolds fluctuations) at the same stations |
| figures/study_cf.png | skin friction in the study region x in [2.0, 2.5] vs DNS and SST |
| figures/study_velocity_transforms.png | van Driest mean velocity vs literature and law of the wall; all transformations at x = 2.25 |
| figures/study_reynolds_stress.png | Reynolds stresses vs Pirozzoli 2011 (compressible) and Jimenez 2010 (incompressible) |
| figures/slice_xy_mach.png | Mach number on the mid-span x-y plane (z = 0.0875), study region x = 2.0..2.5 |
| figures/slice_xz_u.png | streamwise velocity on the near-wall x-z plane (y = 0.0013, j = 6), study region x = 2.0..2.5 |
| figures/slice_yz_mach.png | Mach number on the y-z plane at x = 2.25 |
| reference/ | DNS skin friction, SST reference slices, literature data |
| plot_comparison.py | regenerates the three comparison figures from profiles/ and reference/ |
| plot_slices.py | regenerates the cross-section snapshots from the local final .plt |

## Snapshots

Instantaneous cross-section contours of the final field at t = 12 (step 60728).
The four blocks are stitched across their 1-to-1 interfaces, the colour maps
are continuous (Gouraud-shaded `pcolormesh`, no discrete contour levels), and
all axes use equal aspect (no geometric stretching). The x-y and x-z snapshots
cover the study region x = 2.0..2.5:

![Mach number on the mid-span x-y plane](figures/slice_xy_mach.png)

![streamwise velocity on the near-wall x-z plane](figures/slice_xz_u.png)

![Mach number on the y-z plane at x = 2.25](figures/slice_yz_mach.png)

`plot_slices.py` regenerates these figures; it reads the local final `.plt`
(not committed, 349 MB).

## Profiles

`profiles/velocity_transforms.dat` and `profiles/reynolds_stress.dat` are
Tecplot ASCII files (POINT format, one ordered zone per slice station) written
by the utilities in `src/openjaxTur/utils/`:

```bash
python -m openjaxTur.utils.velocity_transforms \
    --mesh case/les-dsm-df-hybrid/plate_df_4blk.cgns \
    --out-dir <run output dir> --prefix plate_df_4blk \
    --re 635000 --ama 2.25 --ref-t 169.44 --pr 0.7 \
    --out case/les-dsm-df-hybrid/profiles/velocity_transforms.dat

python -m openjaxTur.utils.reynolds_stress \
    --mesh case/les-dsm-df-hybrid/plate_df_4blk.cgns \
    --out-dir <run output dir> --prefix plate_df_4blk \
    --re 635000 --ama 2.25 --ref-t 169.44 --pr 0.7 \
    --out case/les-dsm-df-hybrid/profiles/reynolds_stress.dat
```

Conventions:

- Mean velocity is Favre averaged; density and temperature are Reynolds
  averaged. Wall shear uses the 5-point one-sided derivative of the Favre
  mean velocity, `u_tau = sqrt(tau_w / rho_w)`, `y+ = y u_tau rho_w / mu_w`.
- Velocity transformations: Van Driest, Trettel-Larsson (Eq. 2),
  quasi-equilibrium (Eq. 1), total-stress (Eq. 4), constant-tau (Eq. 5),
  Zhang et al. (2012) and HLPP (2023); the non-uniform wall-normal grid uses
  5-point Lagrange derivatives.
- Reynolds stresses use Reynolds fluctuations `u' = u - u_bar` (not Favre
  fluctuations), scaled by the mean density profile and wall density:
  `rho_bar <u_i' u_j'> / (rho_w u_tau^2)`. Literature rms data are compared
  with the square root of the normal stresses; `uv` is signed.

## Mesh

The 209 MB `plate_df_4blk.cgns` is not committed; generate it (and its
`plate_df_4blk.json` sidecar) with the default arguments before running the
case:

```bash
python case/les-dsm-df-hybrid/make_plate_df_cgns.py \
    --out case/les-dsm-df-hybrid/plate_df_4blk.cgns
```

The generated mesh is byte-identical to the one used for the results above.

Three-segment streamwise grid: inlet ramp x 0..2.0 (350 cells, stretched),
study region x 2.0..2.5 (192 uniform cells, dx = 0.5/192), outlet buffer
x 2.5..2.72 (50 cells, growth 1.02); ny = 121 (first cell dy = 2e-4, top
y = 0.3), nz = 121 over z 0..0.175 (periodic); 4 blocks split along i.

## Reference data

- `reference/plate_cf_ref.dat` — DNS skin friction along the plate.
- `reference/reference_sst_cf.npz`, `reference/reference_sst_slice.npz` —
  SST skin friction and mean slice at the same stations.
- `reference/Reynolds+-y+/Uvd+-y+/` — van Driest mean velocity: Fang 2020
  (JFM), Tong Fulin, Xiliang Mach.
- `reference/Reynolds+-y+/Reynolds+-y+/` — Pirozzoli 2011 (compressible):
  urms, vrms, wrms, uv.
- `reference/Reynolds+-y+/Reynolds+-y+/不可压/` — Jimenez 2010
  (incompressible): urms, vrms, wrms, uv.

## Reproducing

The case was run from a checkpoint at step 12000 with dt = 0.000165 to
t = 12 (60728 steps, 0 NaN). The `time.restart` entry was removed from
`input.json`, so a fresh run starts from the initial field; on a single GPU
(after generating the mesh above):

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m openjaxTur.main --config case/les-dsm-df-hybrid/input.json
```

The 349 MB final field `plate_df_4blk-field-00060728.plt` is not committed;
recreate it from the final checkpoint with:

```bash
python -m openjaxTur.utils.npz_to_plt \
    --mesh case/les-dsm-df-hybrid/plate_df_4blk.cgns \
    --npz case/les-dsm-df-hybrid/output/<final checkpoint>.npz \
    --out case/les-dsm-df-hybrid/plate_df_4blk-field-00060728.plt
```

The figures are regenerated with:

```bash
python case/les-dsm-df-hybrid/plot_comparison.py
python case/les-dsm-df-hybrid/plot_slices.py
```

`plot_slices.py` needs the local final `.plt`.
