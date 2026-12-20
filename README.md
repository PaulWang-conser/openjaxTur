# openjaxTur

English | [中文](README.zh.md)

``openjaxTur`` is a JAX finite-difference solver for the compressible Navier–Stokes equations on structured CGNS meshes (single-zone or multi-zone). It solves the five conservative variables with explicit SSP-RK3 time stepping, WENO / UP7 / hybrid reconstruction, viscous terms with CD6/CD8 derivatives, several turbulence and subgrid models, and a digital-filter turbulent inflow.

**Version 1.0.0.** Current scope: CGNS meshes only (no built-in meshes; the example case generates its mesh with a script). Multi-block meshes automatically spread their blocks over all visible GPUs; single-zone meshes run on one device.

## Features and advantages

- **Multi-block CGNS meshes**: one or several zones, 1-to-1 interfaces with synchronous ghost-cell exchange every RK stage, in-block periodic axes, and curvilinear metrics computed from the mesh coordinates.
- **Runs on GPU through JAX**: all solver kernels are jitted; single-zone meshes run as one whole-step jit, multi-block meshes are scheduled stage by stage. On machines with several GPUs, blocks are assigned across the visible devices (keeping neighbours together and balancing load) and each block keeps its state and kernels on its own device.
- **Broad scheme set**: inviscid `UP7`, `NND2`, `MUSCL3`, `WENO5`, `WENO7`, `MPWENO5`, `MPWENO7` and the hybrid `hybrid-up7w7w5JAM`; viscous terms with CD6/CD8 derivatives; optional FP64 geometry.
- **Turbulence and SGS models**: `laminar` (and `dns`), `bl`, `les-sm`, `les-dsm`, `sa`, `sst`.
- **Turbulent inflow**: digital-filter inflow with a target profile, plus steady inflow profiles, isothermal walls, far-field and outflow boundaries.
- **Accuracy on a fixed FP32 chain**: two state representations, `two-float` (default, hi/lo pair) and `fp32-exact-coeff`.
- **Complete I/O**: checkpoints (NPZ), restart, time averages, slice collection, rolling Tecplot output.
- **Python library API** (`import openjaxTur.library as oj`) with user boundary and source callbacks, so custom boundary conditions can live in your run script.

## Installation

Requirements: Python 3.10+, JAX 0.4.30 or newer (CPU or CUDA), NumPy, h5py, SciPy. The solver is tested on Linux with Python 3.11 and JAX 0.4.30, 0.4.38 and 0.10.2 (CPU). On standard JAX builds without `jax.lax.fma`, the `two-float` path automatically falls back to Dekker splitting.

```bash
pip install -e .
```

On a GPU machine install the CUDA build of JAX first (see the JAX installation guide), then run the command above.

All commands in this README use bash syntax. On Windows, run them inside WSL (a native Linux shell works the same way).

## Quick start

A run is described by an `input.json` and a CGNS mesh:

```json
{
  "case": {"name": "external_flow"},
  "mesh": {"format": "cgns", "file": "case/les-dsm-df-hybrid/plate_df_4blk.cgns"},
  "boundary": {"wall_temperature": 1.9, "aoa": 0, "aoss": 0},
  "physics": {"Re": 635000, "Ama": 2.25, "ref_t": 169.44, "pr": 0.7, "prt": 0.9, "turbulence": "les-dsm"},
  "numerics": {
    "scheme": "WENO7", "viscous": true, "vis_order": "CD6",
    "precision_plan": "two-float"
  },
  "time": {"dt": 0.00033, "end_time": 12},
  "output": {"dir": "output", "kstep_show": 500, "kstep_save": 6000}
}
```

For the example case, generate the mesh first (the 209 MB mesh is not committed):

```bash
python case/les-dsm-df-hybrid/make_plate_df_cgns.py --out case/les-dsm-df-hybrid/plate_df_4blk.cgns
```

Run it from the command line:

```bash
python -m openjaxTur.main --config input.json
```

The solver prints a startup banner (device, scheme, precision plan, CFL numbers), a diagnostic line every `kstep_show` steps for each block, and writes checkpoints `<mesh-stem>-istep-XXXXXXXX.npz` every `kstep_save` steps. Every `kstep_check` steps (default `1`, and always on show/save/statistics/slice/final steps) it checks the interior state (finite, rho>0, T>0): on T<=0, non-positive density or a non-finite value it stops at once, writes that step to `<prefix>-bad-istep-XXXXXXXX.npz`, and exits with `runtime error (invalid state)`.

On Linux (native or WSL), a GPU job can be started in the background from bash:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
nohup python -u -m openjaxTur.main --config input.json > run.log 2>&1 &
```

### Multi-GPU runs

For a multi-block mesh with more than one visible device, blocks are spread over the visible GPUs automatically: neighbours stay on the same GPU as far as possible and the block loads are balanced across GPUs. The assignment minimises the interface weight crossing devices (interface points) subject to a max/mean load ratio of 1.2 (a chain of blocks is cut into contiguous groups). Each block keeps its state, two-float low part, metrics/area coefficients, digital-filter inlet and statistics sums on its own device; ghost cells are exchanged by per-device gather and fused local+scatter apply jits with coalesced `jax.device_put` transfers between device pairs. Single-block and single-device runs keep the original single-jit path.

- The startup banner prints `device-map=Zone1->gpu:0, ...`, `device-load=gpu:0=50.0%, ...` and `parallel=assign=auto gpus=[0, 1] cut-interfaces=1 cut-points=...`.
- Control the devices with `CUDA_VISIBLE_DEVICES` before starting Python, or with the optional `parallel` group of `input.json`: `parallel.gpus` lists the visible-device indices to use (default: all visible devices) and `parallel.assign` is `"auto"` (default), a list of device indices in zone order such as `[0, 0, 1, 1]`, or an object mapping zone names to indices such as `{"Zone1": 0, "Zone2": 0, "Zone3": 1, "Zone4": 1}`. Manual indices must be listed in `parallel.gpus` when that key is given. A single-zone mesh rejects `parallel.*` and runs on one device; a single device, or one device chosen through `parallel`, keeps the single-jit exchange path.
- Each block must fit on one GPU: there is no domain decomposition inside a single zone.
- Memory env defaults: importing the package sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` (allocate on demand instead of reserving a block up front) and `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95` (raise the BFC pool cap from 75% to 95% of free HBM) unless you already set them; the preallocation default is set together with the fraction because raising the fraction alone makes JAX reserve 95% of the GPU at startup. Set either variable yourself to override (if you set `XLA_CLIENT_MEM_FRACTION`, the deprecated `XLA_PYTHON_CLIENT_MEM_FRACTION` is not filled in, since jaxlib rejects both together).
- Memory notes: the initial field `cons0` is allocated in FP32 (x64 stays on only for optional FP64 geometry and diagnostics), and the warm-up compiles the whole-step jit with `lower().compile()` instead of running a copied state through it, so neither a FP64 initial field nor a warm-up copy of `cons`/`lo` is held on the device. The inviscid RHS and viscous flux are two separate jits by default (see `multiblock._FUSED_RHS`): the fused kernel was measured to raise peak memory (8440 -> 7637 MiB at 10.14M cells) with identical results and step time. Turbulence-model callbacks keep their fields in FP32 (mu_t, delta, metrics, wall distance), so the viscous flux chain is not promoted to FP64, and `test_filter` is written with slices instead of `moveaxis + pad` to cut temporaries.
- Results are bitwise identical to a single-device run of the same mesh and settings for continuous stepping; a run restarted from a checkpoint matches to round-off.

## Configuration reference

All keys are optional unless noted; a command-line flag overrides the JSON value.

| Section | Keys |
|---|---|
| `case` | `name` (`external_flow`, the only case) |
| `mesh` | `format` (`cgns`), `file` (CGNS path, required) |
| `boundary` | `wall_temperature` (required, > 0), `aoa`, `aoss` (degrees), `farfield_band` (bool), `inflow` (`profile` or `digital_filter`), `inflow_profile` (required when the mesh has a BCInflow face) |
| `physics` | `Re`, `Ama`, `ref_t` (default 288.15 K), `pr` (0.7), `prt` (0.9), `turbulence`, `sst_tu`, `sst_nu_ratio`, `sa_nu_ratio` |
| `numerics` | `scheme`, `theta` (`[θ1, θ2]` for the hybrid scheme), `viscous`, `vis_order` (`CD6`/`CD8`), `precision_plan` (`two-float`/`fp32-exact-coeff`), `geometry_fp64`, `compile_cache`, `compile_cache_dir` |
| `time` | `dt` (required), `end_time`, `restart`, `resetmean`, `restart_allow_mismatch` |
| `output` | `dir`, `kstep_show`, `kstep_save`, `kstep_check`, `rolling_plt` |
| `statistics` | `istride`, `time_mean` |
| `collection` | `N_coll`, `time_coll`, `stridecoll`, `slices` |
| `digitalfilter` | `target`, `seed`, `temperature`, `u0`, `period`, `initial` |
| `parallel` | multi-block meshes only: `gpus` (visible-device indices, default all visible), `assign` (`"auto"`, a list of device indices in zone order, or a `{zone: index}` object) |

Useful command-line options: `--config`, `--mesh`, `--cgns-zone`, `--dt`, `--end-time`, `--scheme`, `--Re`, `--Ama`, `--ref-t`, `--turbulence`, `--vis-order`, `--viscous`/`--no-viscous`, `--kstep-show`, `--kstep-save`, `--kstep-check`, `--restart`, `--out-dir`, `--rolling-plt`, `--geometry-fp64`. Run `python -m openjaxTur.main --help` for the full list.

## Mesh and boundary conventions

- A CGNS mesh has one or more zones. Each zone is one block; 1-to-1 connections between zones become interfaces (ghost cells exchanged every RK stage), and in-block periodic axes are supported.
- `flux_scale` is the reference scale for the epsilon of the WENO schemes, computed at startup from the equivalent single-block global vertex count: a single zone uses its own vertex count, a multi-zone mesh uses `global_vertices` from the mesh sidecar `<mesh>.json`, and each axis takes the product of the other two axes' `(N - 1)`.
- `boundary.inflow = "digital_filter"` requires `digitalfilter.target` and `digitalfilter.seed`; the inlet fluctuates around `boundary.inflow_profile`.

### CGNS boundary condition mapping

The face type is derived from the CGNS `BCType` (SIDS name); unsupported types are rejected when the mesh is read.

| CGNS BCType | Solver kind | Treatment |
|---|---|---|
| `BCWall` | `wall` | No-slip isothermal wall at `boundary.wall_temperature`; ghost layers zeroed, one-sided difference band on |
| `BCFarfield` | `farfield` | Far-field state from `boundary.aoa` / `boundary.aoss`; band on unless `boundary.farfield_band` turns it off |
| `BCExtrapolate`, `BCOutflow`, `BCOutflowSubsonic` | `outflow` | Zero-gradient extrapolation; one-sided band on |
| `BCOutflowSupersonic` | `nonreflecting` | Non-reflecting outflow (interior point keeps half the split-flux difference) |
| `BCInflow` | `inflow` | Steady inflow profile from `boundary.inflow_profile`, or digital-filter inflow when `boundary.inflow = "digital_filter"` |
| `BCSymmetryPolar` | `periodic` | In-block periodic axis; must appear as a pair |

Interfaces between zones are not physical boundaries: they are recognised from the CGNS 1-to-1 connections (`GridConnectivity1to1_t`) and exchanged by the solver. A zone may also contain in-block periodic faces (`BCSymmetryPolar` pairs) on any axis.

### Special boundary conditions in the run script

For a boundary that the CGNS `BCType` table cannot express (blowing/suction, moving wall, local heating, etc.) pass a Python callback to the library API. The callback runs after the regular boundary treatment of every RK stage, once per block, and sees the conservative state `q` (with ghost cells, shape `(5, nk+8, nj+8, ni+8)`) and a per-block `info` object:

```python
import jax.numpy as jnp
from openjaxTur import library as oj

XB, XE, ZB, ZE, AW = 0.5, 1.0, 0.0, 0.175, 0.02

def blow_suction(q, info):
    # Only act on the j- wall face of the blocks that have one.
    if info.faces.get("j-") != "wall" or info.coords is None:
        return q
    x = jnp.asarray(info.coords["x"])          # interior (nk, nj, ni)
    z = jnp.asarray(info.coords["z"])
    xw, zw = x[:, 0, :], z[:, 0, :]
    inside = (xw >= XB) & (xw <= XE) & (zw >= ZB) & (zw <= ZE)
    vn = AW * jnp.sin(2.0 * jnp.pi * (xw - XB) / (XE - XB)) \
            * jnp.sin(2.0 * jnp.pi * (zw - ZB) / (ZE - ZB))
    vn = jnp.where(inside, vn, 0.0)
    kz, jy, ix = info.edge("j-")               # wall points
    rho_w = q[0, kz, jy, ix]
    v = vn[:, None, :].astype(q.dtype)
    q = q.at[1, kz, jy, ix].set(0.0)
    q = q.at[2, kz, jy, ix].set(rho_w * v)     # normal momentum
    q = q.at[3, kz, jy, ix].set(0.0)
    q = q.at[4, kz, jy, ix].add(0.5 * rho_w * v * v)
    return q

case = oj.load("input.json")
final = oj.run(case, boundary=blow_suction)
```

Rules of the callback:

- Signature is `boundary(q, info)`; return an array with the same shape as `q` and the same dtype. Only the physical-face window (the boundary-point layer and the ghost layers outside it) is kept; changes elsewhere (interior, interfaces) are discarded.
- `info` is `openjaxTur.boundary.MeshInfo`: `info.faces` maps each of the six sides to its kind (`"wall"`, `"farfield"`, `"outflow"`, `"inflow"`, `"periodic"`, `"interface"`); `info.coords` holds the interior coordinates `x`, `y`, `z` (shape `(nk, nj, ni)`); `info.inner`, `info.ghosts(side)`, `info.edge(side)` give index slices; `info.position` is the block's window in the equivalent single block (`None` when not recorded).
- The function is called once per block per RK stage, in block order. It is traced by JAX, so use only array operations, no Python branching on array values.
- The library call and the CLI produce identical results when no callback is given; with a callback the run uses the library path (`oj.run` / `oj.steps`).

The same mechanism is also available as a named script under `src/openjaxTur/special_boundaries/`: set `"specificboundary": "blow_suction_wall.py"` in `input.json` (or `--specificboundary blow_suction_wall.py`). A script must define `build_special_boundary(case)` returning an object with `bc_apply(q, info)`; the script receives `{"blocks": {"iblk0": info, ...}, "params": params}`. See `src/openjaxTur/special_boundaries/blow_suction_wall.py` for the complete example.

## Output files

- `<prefix>-istep-XXXXXXXX.npz`: checkpoint with primitive variables (rho, u, v, w, T) of every block plus metadata; used by `--restart` / `time.restart`.
- `<prefix>-bad-istep-XXXXXXXX.npz`: snapshot saved when the per-step state check (T<=0 / rho<=0 / non-finite) trips; same layout as a checkpoint (incl. `_loN`, `_mu_tN`), not counted as a normal checkpoint.
- `<prefix>_FILEm.npz`: time-averaged field, written on save steps once statistics have samples.
- `<prefix>-slice-<kind>.bin/.json`: collected slices when `collection` is configured.
- `<prefix>-field.plt`: rolling Tecplot binary when `output.rolling_plt` is on.

## Library usage

```python
from openjaxTur import library as oj

case = oj.load("input.json")
final = oj.run(case)          # {"iblk0": array, "iblk1": array, ...}

for step, t, field in oj.steps(case):
    ...
```

`oj.load` also accepts a dict with the same structure as `input.json`. `oj.run(case, boundary=fn)` attaches a user boundary function `fn(q, info)` called once per block per stage; for single-zone meshes `oj.run(case, source=fn)` adds a source term `fn(q, info)` returning the conservative increment. `info` carries `coords`, `faces`, `inner`, `ghosts(side)`, `edge(side)` and `position`.

## Repository layout

```
src/openjaxTur/        solver package
  runner.py            startup: mesh validation, assembly, restart, CFL report, warm-up
  advance.py           time loop: stepping, display, checkpoints, statistics, slices
  multiblock.py        topology, block assembly, ghost exchange, RK stage orchestration
  device_assign.py     topology-aware block-to-device assignment
  boundary.py          boundary conditions and ghost-layer filling
  solver.py            inviscid RHS, SSP-RK3, CFL report
  viscous.py           viscous fluxes and divergence
  schemes.py           reconstruction schemes, hybrid switching, split thermodynamics
  fluxsplit.py         flux splitting (Steger-Warming, Roe, HLLC, AUSMPW)
  turbulentModel.py    turbulence and subgrid models
  digitalfilter.py     digital-filter turbulent inflow
  mesh.py              CGNS reader, boundary condition mapping, FaceBoundary and curvilinear metrics
  io.py                checkpoint read/write, restart validation
  runtime_config.py    input.json parsing, validation and CLI merge
  main.py              command-line entry point
  library.py           Python library API
  statistics.py        time averaging
  slices.py            slice collection
  tecplot.py           rolling Tecplot output
  twofloat.py          two-float arithmetic helpers
  special_boundaries/  user boundary scripts
  utils/               helpers not on the solver path (see below)
case/                  example case with mesh generator, reference data and figures
docs/                  method and format notes
examples/              minimal example configuration
```

## Utilities (`openjaxTur.utils`)

The scripts under `src/openjaxTur/utils/` are not used by the solver; run them as
modules from the repository root (or after `pip install -e .`):

| Module | Purpose |
|---|---|
| `clbl` | compressible laminar flat-plate boundary layer march (Python port of CLBL); writes the inlet profile `y rho u v T` |
| `wall_jets` | wall-jet boundary callbacks (`sine_jet`, `pressure_jet`, `jets`) for `oj.run(case, boundary=...)` |
| `digital_filter.make_target` | builds the digital-filter target and inlet profile files from a Fluent wall-normal profile (uses the local STREAmS `database_bl.dat` in the same directory, gitignored; source and download URL in `src/openjaxTur/utils/digital_filter/README.md` §1.1) |
| `exact_riemann` | exact Riemann solution of the Sod shock tube (verification) |
| `velocity_transforms` | Griffin et al. (2021) family velocity transformations from collected slices, writes Tecplot ASCII `.dat` |
| `reynolds_stress` | density-weighted Reynolds stresses (Reynolds fluctuations) from collected slices, writes Tecplot ASCII `.dat` |
| `npz_to_plt` | converts a checkpoint `.npz` to a Tecplot binary `.plt` (one zone per block) |
| `profile_common` | shared slice averaging and wall-normal derivatives for the profile utilities |
| `tecplot_dat` | Tecplot ASCII `.dat` writer (POINT format) used by the profile utilities |

The two profile utilities read the collected slices
(`<prefix>-slice-<kind>.bin/.json`) and the CGNS mesh, average in time and along
the spanwise direction, and write one ordered zone per slice station:

```bash
python -m openjaxTur.utils.velocity_transforms --mesh mesh.cgns --out-dir output \
    --prefix <prefix> --re 635000 --ama 2.25 --ref-t 169.44 --pr 0.7 --out velocity_transforms.dat
python -m openjaxTur.utils.reynolds_stress --mesh mesh.cgns --out-dir output \
    --prefix <prefix> --re 635000 --ama 2.25 --ref-t 169.44 --pr 0.7 --out reynolds_stress.dat
python -m openjaxTur.utils.npz_to_plt --mesh mesh.cgns \
    --npz output/<prefix>-istep-00006000.npz --out field.plt
```

`velocity_transforms` computes Van Driest, Trettel-Larsson (Eq. 2),
quasi-equilibrium (Eq. 1), total-stress (Eq. 4), constant-tau (Eq. 5),
Zhang et al. (2012) and HLPP (2023) with the Favre mean velocity and
5-point Lagrange derivatives on the non-uniform wall-normal grid.
`reynolds_stress` uses Reynolds fluctuations `u' = u - u_bar` (not Favre
fluctuations) scaled as `rho_bar <u_i' u_j'> / (rho_w u_tau^2)`.

## Example case

`case/les-dsm-df-hybrid/` holds a complete Mach 2.25 flat-plate LES case:
`input.json`, the mesh generator `make_plate_df_cgns.py`, the velocity
transformation and Reynolds stress `.dat` profiles, the literature and DNS/SST
reference data, and the comparison and cross-section figures. The 209 MB mesh
and the 349 MB final `.plt` are not committed: generate the mesh with
`make_plate_df_cgns.py` and the `.plt` with `openjaxTur.utils.npz_to_plt`. See
its `README.md` for details.

## Validation and tests

```bash
pytest tests/
```

## Development

Version 1.0 was developed over about one month with the help of AI coding agents. The full development consumed roughly 6.8 billion tokens including cache reads (about 224M input, 23M output and 6.57B cache reads across 121 sessions and 181 active hours). Most of the work used free models, so the real out-of-pocket cost was under US$50 (the list-price value of the same usage is far higher).

## Acknowledgements

Thanks to GPT, TRAE, GLM and DeepSeek for the AI coding assistance used to build this solver, and to the following open-source projects:

- [OpenCFD-IMECH](https://github.com/OpenCFD-IMECH) — the OpenCFD high-fidelity CFD codes from the Institute of Mechanics, CAS; the numerical methods, boundary treatment and validation cases of this solver follow them.
- [the-very-pulse-of-that-machine](https://github.com/the-very-pulse-of-that-machine) — thanks, my friend.

Thanks to [ouyangjiahong26](https://github.com/ouyangjiahong26) for the Linux / JAX compatibility fixes and the first block-level multi-GPU runtime (PRs #5 and #6).

Thanks to [zhanghongfeix](https://github.com/zhanghongfeix) for the multi-GPU exchange fusion, redundant boundary-swap removal and device-0 isolation improvements (PR #11).

## License

MIT. See [LICENSE](LICENSE).
