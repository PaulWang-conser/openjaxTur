# openjaxTur

English | [中文](README.zh.md)

``openjaxTur`` is a JAX finite-difference solver for the compressible Navier–Stokes equations on structured CGNS meshes (single-zone or multi-zone). It solves the five conservative variables with explicit SSP-RK3 or optional implicit DPLUR/DP2M time stepping, WENO / UP7 / UD7L / hybrid reconstruction, viscous terms with CD6/CD8 derivatives, several turbulence and subgrid models, and a digital-filter turbulent inflow.

**Version 1.1.5.** Current scope: CGNS meshes only (no built-in meshes; the example case generates its mesh with a script). Multi-block meshes automatically spread their blocks over all visible GPUs; single-zone meshes run on one device. Version 1.1.5 adds implicit DPLUR/DP2M time stepping (with SA/SST transport, digital-filter inflow and boundary callbacks), the UD7L low-dissipation upwind scheme and the WALE subgrid model; see [`docs/dplur-derivation.zh.md`](docs/dplur-derivation.zh.md) and the sections below. The GPU-memory reductions of v1.1.0 are described in the [v1.1.0 release notes](https://github.com/PaulWang-conser/openjaxTur/releases/tag/v1.1.0).

## Features and advantages

- **Multi-block CGNS meshes**: one or several zones, 1-to-1 interfaces with synchronous ghost-cell exchange every RK stage, in-block periodic axes, and curvilinear metrics computed from the mesh coordinates.
- **Runs on GPU through JAX**: all solver kernels are jitted; single-zone meshes run as one whole-step jit, multi-block meshes are scheduled stage by stage. On machines with several GPUs, blocks are assigned across the visible devices (keeping neighbours together and balancing load) and each block keeps its state and kernels on its own device.
- **Broad scheme set**: inviscid `UP7`, `UD7L`, `NND2`, `MUSCL3`, `WENO5`, `WENO7`, `MPWENO5`, `MPWENO7` and the hybrid `hybrid-up7w7w5JAM`; viscous terms with CD6/CD8 derivatives; optional FP64 geometry.
- **Optional implicit time stepping**: `time.scheme="dplur"` enables BDF2/DP2M with data-parallel lower-upper relaxation (DPLUR) for large physical time steps; single-zone meshes run as one whole-step jit, multi-block meshes are scheduled block by block, and checkpoints carry the `U^{n-1}` history for restart.
- **Turbulence and SGS models**: `laminar` (and `dns`), `bl`, `les-sm`, `les-dsm`, `les-wale`, `sa`, `sst`; `les-wale` is the WALE model (Nicoud & Ducros 1999, Cw=0.325, nu_t ~ y^3 near walls and zero in pure shear, wall layer zeroed by default).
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

## Memory and grid-size limits

### Defaults set on import

Importing `openjaxTur` sets two JAX environment variables before any device is created, unless you already set them yourself: `XLA_PYTHON_CLIENT_PREALLOCATE=false` (allocate on demand instead of reserving a block up front) and `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95` (raise the BFC pool cap from 75% to 95% of free HBM). They are set together because raising the fraction while keeping preallocation on makes JAX reserve 95% of the GPU at startup (11.34 GiB requested on a 12 GiB card, which fails with `CUDA_ERROR_NOT_READY`). Set either variable in your shell to override the default; if you set the newer name `XLA_CLIENT_MEM_FRACTION`, the deprecated `XLA_PYTHON_CLIENT_MEM_FRACTION` is not filled in (jaxlib rejects both together).

### What is resident, what is scratch

Per grid point the solver keeps the conserved state (5 FP32 rows), the two-float low part (another 5 FP32 rows in the default `two-float` plan), and the mesh metrics and area coefficients (9 FP32 fields per block, or 9 FP64 fields with `geometry_fp64`). That is roughly 40-80 bytes per point of persistent data. Almost all of the peak is transient: the split fluxes and reconstruction buffers inside one stage jit, the 12-plane viscous flux `Ev`, and the RK stage states.

Measured with the in-process `jax.local_devices()[0].memory_stats()` (`peak_bytes_in_use`), default environment, `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`.

### Reference configuration and measured peaks

Reference machine: one 12 GiB consumer GPU (RTX 5070 Ti Laptop, 12227 MiB, WSL2). Reference config: uniform box DNS (mu_t = 0), `scheme=WENO7`, `vis_order=CD6`, `precision_plan=two-float`, fixed `dt`, 3 steps.

| Grid (nx x ny x nz) | Cells | Blocks | Peak | Result |
|---|---|---|---|---|
| 600x22x768 | 10.14M | 1 | 6058 MiB (WENO7), 5820 MiB (hybrid) | OK |
| 660x26x832 | 14.28M | 4 | 6370 MiB | OK |
| 668x26x840 | 14.59M | 4 | 6258 MiB | OK |
| 680x26x864 | 15.28M | 4 | 6685 MiB | OK |
| 700x28x896 | 17.56M | 4 | 7562 MiB | OK |
| 720x28x912 | 18.39M | 4 | 7953 MiB | OK |
| 740x28x928 | 19.23M | 4 | 8000 MiB | OK |
| 760x30x960 | 21.89M | 4 | 9042 MiB | OK |
| 800x32x1024 | 26.2M | 4 | - | OOM |

Practical ceiling on this card: **about 21.9M cells** (4 blocks, ~5.5M cells per block) with the default BFC allocator. A single-zone mesh is limited by one GPU to about 10-11M cells; a multi-block mesh scales because the peak is per block, not global. The 26.2M case (4 blocks, ~6.5M cells per block) still fails with BFC: the allocator cannot produce the ~9.7 GiB chunk the step jit asks for while earlier buffers are still pooled.

Rule of thumb for the DNS reference config on this card: **about 0.40-0.44 GiB per million cells on the card** (17.56M: 7562 MiB; 21.89M: 9042 MiB) plus a fixed ~1.5-2 GiB per process for geometry, code and pool overhead. In these tests all 4 blocks share one GPU; when blocks are spread one per GPU each card holds one block, so the same figure applies per million cells of that block.

### Turbulence models and multi-block

- `les-dsm` and `sa` at 10.14M single block: about 7.3-7.6 GiB peak, ~0.28-0.29 s/step.
- `sst` at 10.14M single block with the default BFC allocator still OOMs (it asks for ~5.5 GiB at once); `XLA_PYTHON_CLIENT_ALLOCATOR=platform` runs it, at a slower step time.
- Multi-block runs on a 4 x 48 GB workstation (RTX 5880 Ada, hybrid-up7w7w5JAM + les-dsm + digital filter): **250M cells** (~62.5M cells per block, one block per GPU) completed one step cleanly, peak 45-47 GiB per card with the platform allocator (issue #21 and PR #22). With the default BFC pool that configuration was limited to about 160-170M cells at the old 75% cap; the new 95% default raises that cap.

### Choosing the allocator

- **Default BFC** (`XLA_PYTHON_CLIENT_ALLOCATOR` unset): fastest stepping, pool capped by `XLA_PYTHON_CLIENT_MEM_FRACTION` (now 0.95 by default). Good up to the practical ceiling above.
- **Platform** (`XLA_PYTHON_CLIENT_ALLOCATOR=platform`): allocates every buffer directly from CUDA, so the pool cap and chunk fragmentation disappear and the true HBM ceiling is reachable. Measured A/B at 10.14M single block: BFC 266 ms/step vs platform 340 ms/step (~27% slower), peak 9362 vs 8484 MiB (~9% less). Use it when a run needs the last few GiB, not as a default.
- **`XLA_PYTHON_CLIENT_MEM_FRACTION`**: leave room for the display/context. 0.95 is the default here; 0.98-0.99 can reach slightly further but BFC pool growth may fail on a large chunk (issue #21).
- `TF_GPU_ALLOCATOR=cuda_malloc_async` did not help at 26.2M in our tests.

### Per-block sizing and headroom

- Each block must fit on one GPU; there is no domain decomposition inside a single zone (issue #14).
- Measured peaks vary by 1-3 GiB between runs and block boundaries, so leave more than 1 GiB of HBM headroom per card for production runs.
- Block sizes should be balanced: the peak is set by the largest block, and the outflow block is one cell longer than interior blocks in the example meshes.
- Practical advice: keep each block under about 5.5M cells on a 12 GiB card for this DNS config; split the mesh into more blocks (4-8) instead of enlarging one block.

### Memory-related settings and changes

- `multiblock._FUSED_RHS = False` (default): the inviscid RHS and the viscous flux are two separate jits. The fused kernel was measured to allocate more temporaries (10.14M single block: 8440 vs 7637 MiB before the other changes), with identical results and step time.
- Initial field `cons0` is allocated in FP32 (x64 stays on only for optional FP64 geometry and diagnostics); the warm-up compiles the single-block whole-step jit with `lower().compile()` instead of running a copied state through it, and multi-block warm-up no longer copies `cons`/`lo`.
- `viscous.cd_along_axis` (CD6/CD8) uses slices and edge replication instead of `moveaxis + pad` (bitwise identical; one-variable temporary 6.8 -> 0 MiB).
- Turbulence callbacks keep wall distance, metrics, delta and wall mask in FP32 so the viscous flux chain is not promoted to FP64; `test_filter` uses slices instead of `moveaxis + pad`; the FP32 guards use `1e-30` instead of `1e-300` (which underflows to 0 in FP32).
- The multi-block lean path releases dead stage buffers early, RK stages 1-2 return only the high word, and the inviscid RHS is donated into the viscous divergence jit.

## Configuration reference

All keys are optional unless noted; a command-line flag overrides the JSON value.

| Section | Keys |
|---|---|
| `case` | `name` (`external_flow`, the only case) |
| `mesh` | `format` (`cgns`), `file` (CGNS path, required) |
| `boundary` | `wall_temperature` (required, > 0), `aoa`, `aoss` (degrees), `farfield_band` (bool), `inflow` (`profile` or `digital_filter`), `inflow_profile` (required when the mesh has a BCInflow face) |
| `physics` | `Re`, `Ama`, `ref_t` (default 288.15 K), `pr` (0.7), `prt` (0.9), `turbulence`, `sst_tu`, `sst_nu_ratio`, `sa_nu_ratio` |
| `numerics` | `scheme`, `theta` (`[θ1, θ2]` for the hybrid scheme), `ud7l_diss` (UD7L dissipation, 0=8th-order central, 1=7th-order upwind, default 0.5), `viscous`, `vis_order` (`CD6`/`CD8`), `precision_plan` (`two-float`/`fp32-exact-coeff`), `geometry_fp64`, `compile_cache`, `compile_cache_dir` |
| `time` | `dt` (required), `end_time`, `restart`, `resetmean`, `restart_allow_mismatch`, `scheme` (`rk3`/`dplur`), `implicit_variant` (`dp2m`/`dp2`), `implicit_residual` (`bdf2`/`cn`), `m_max`, `p_max`, `eps` |
| `output` | `dir`, `kstep_show`, `kstep_save`, `kstep_check`, `rolling_plt` |
| `statistics` | `istride`, `time_mean` |
| `collection` | `N_coll`, `time_coll`, `stridecoll`, `slices` |
| `digitalfilter` | `target`, `seed`, `temperature`, `u0`, `period`, `initial` |
| `parallel` | multi-block meshes only: `gpus` (visible-device indices, default all visible), `assign` (`"auto"`, a list of device indices in zone order, or a `{zone: index}` object) |

Useful command-line options: `--config`, `--mesh`, `--cgns-zone`, `--dt`, `--end-time`, `--scheme`, `--time-scheme`, `--implicit-variant`, `--implicit-residual`, `--m-max`, `--p-max`, `--eps`, `--Re`, `--Ama`, `--ref-t`, `--turbulence`, `--vis-order`, `--viscous`/`--no-viscous`, `--kstep-show`, `--kstep-save`, `--kstep-check`, `--restart`, `--out-dir`, `--rolling-plt`, `--geometry-fp64`. Run `python -m openjaxTur.main --help` for the full list.

### Time integration: explicit SSP-RK3 and implicit DPLUR / DP2M

The default is `time.scheme = "rk3"` (explicit SSP-RK3). `time.scheme = "dplur"` enables dual-time BDF2/DP2M with diagonal-preconditioned data-parallel lower-upper relaxation (DPLUR), aimed at compressible cases whose explicit step is limited by stiff acoustic or near-wall viscous scales; see [`docs/dplur-derivation.zh.md`](docs/dplur-derivation.zh.md) for the derivation and parameters.

- Time discretization: `time.implicit_variant = "dp2"` (default, Eq. (22), diagonal and residual both use `dt`; the inner iteration is more stable at large steps) or `"dp2m"` (Eq. (25), diagonal `dt/2` with residual `dt*L(U^p)`; suited to small/moderate CFL or to `time.implicit_residual = "cn"`); `time.implicit_residual = "bdf2"` (default, pure-BDF2 fixed point) or `"cn"` (strict Eq. (24) residual). The first physical step, a restart without history, or the first step after a mesh/physics migration uses first-order backward Euler (BDF1). Measured: `dp2m + bdf2` stalls without converging on a coarse viscous grid at CFL about 0.9, while `dp2 + bdf2` and `dp2m + cn` converge; if `runtime error (implicit solver)` appears, switch to the default `dp2` or adjust `eps`.
- Inner iteration: at most `time.p_max` (default 20) inner iterations per physical step; each does one spatial residual plus `time.m_max` (default 4) data-parallel relaxations without recomputing fluxes. Convergence is `mean(|delta rho|)/rho0 <= time.eps` (default `1e-5`; the paper recommends `1e-6`). Reaching `p_max` without convergence raises `runtime error (implicit solver)`.
- Step size: `time.dt` is still a required fixed step; the convective CFL numbers are reported at startup as before, but the explicit stability limit no longer applies.
- State and precision: DPLUR keeps both the state and `delta U` in a single FP32 (`fp32-exact-coeff`); selecting `time.scheme="dplur"` switches to that plan automatically, and an explicit `numerics.precision_plan="two-float"` is rejected.
- Execution: single-zone meshes compile the whole step into one jit (`lax.while_loop` for the inner iteration, `lax.fori_loop` for the relaxations); multi-block meshes are scheduled block by block on the host, and only one ghost layer of `delta U` is exchanged across interfaces (the `delta U` buffer carries a single ghost layer), while the viscous flux `Ev` keeps its full-layer exchange.
- Checkpoints and restart: DPLUR runs store one extra `_hist{block}` array per block (interior conservative state of the previous physical step, float32); a restart restores `U^{n-1}` from it and continues with BDF2. Restarting a DPLUR run from an RK3 checkpoint has no usable history: the run notes it and starts with BDF1.
- Digital-filter inflow: `boundary.inflow="digital_filter"` is supported. At the start of every physical step the inlet state is advanced twice by `dt/2` (as in RK3), and the digital-filter block is prepared with the `t^{n+1}` inlet ghost history throughout the inner iteration; for `implicit_residual="cn"` the `L(U^n)` term uses a state prepared with the `t^n` history (`inlet.history`), so the two time levels are not mixed; the new inlet state and the temperature-violation marker (`chi != 0` check) are returned at the end of the step. Checkpoints store `_df_vf/_df_history/_df_key` together with `_hist{block}`, and a restart resumes the inlet random stream and history.
- Turbulence models: `laminar`/`dns`/`bl`/`les-sm`/`les-dsm`/`les-wale`/`sa`/`sst` all work. The five Euler rows use `mu_eff = mu + mu_t` in the diagonal (the eddy viscosity comes from the same `viscous_fluxes` call). The `sa`/`sst` transport equations (one row rho*nu_tilde for SA, two rows rho*k and rho*omega for SST) are not folded into the coupled five-row Euler block: each transport row gets its own scalar diagonal preconditioner and scalar neighbour relaxation in the same inner iteration (block diagonal). Its residual is the true semi-discrete RHS (`tur_rhs(..., dt=None)`); the diagonal contains the convective spectral radius, the kinematic diffusivity `D_eff` (SA `(mu + rho*nu_tilde)/(sigma*rho)`, SST `(mu + sigma*mu_t)/rho`) and the Patankar slope of the destruction term (SA `2*Cw1*fw*nu_tilde/dw^2`, SST `beta*omega` / `beta*omega`), and wall layers with `dw <= 0` are not advanced. `mu_t` is refreshed from `U^p` every inner iteration; convergence requires both the density and every transport row's relative change to be at most `eps`.
- Boundary callbacks and special boundary scripts: library `boundary(q, info)` callbacks and `specificboundary` scripts are supported. The callback still runs last in every `prepare` under its write mask; delta U is set to zero on all physical/in-block-periodic face boundary points of a callback block (an approximate Dirichlet linearization), and every `apply` re-runs `prepare` so the callback refreshes the boundary values. Multi-block steps sync shared cut layers (`sync`) after `prepare` and before the exchange, in the same order as RK3; without a callback there is no extra cost.
- Current limits: none beyond the explicit `two-float` rejection above. The spatial discretization and viscous terms are identical to RK3, including the hybrid scheme and curvilinear metrics.

### Low-dissipation upwind scheme UD7L

`numerics.scheme = "UD7L"` blends the 7th-order upwind reconstruction (same stencil as `UP7`) with the 8th-order central reconstruction; the dissipation is set by the JSON key `numerics.ud7l_diss` (0 to 1, default 0.5; no CLI flag): `0` is the 8th-order central (CD8) scheme, `1` is the 7th-order upwind scheme (bitwise identical to `UP7`), and intermediate values keep 7th-order accuracy with lower dissipation. Boundary bands use the same generic WENO5 one-sided macros as `UP7`/WENO; other schemes ignore `ud7l_diss`, and the default scheme remains `WENO7`.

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

- `<prefix>-istep-XXXXXXXX.npz`: checkpoint with primitive variables (rho, u, v, w, T) of every block plus metadata; used by `--restart` / `time.restart`; a `time.scheme="dplur"` run also stores the previous-step conservative state `_hist{block}` (interior, float32).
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
  multiblock.py        entry point: release checks and topology flow; compatibility re-exports
  topology.py          CGNS zone topology validation and mesh sidecar
  exchange.py          block exchange tables and collinear audit
  blocks.py            block assembly, boundary hooks and device helpers
  kernels.py           RK3 kernels and stage orchestration
  dplur.py             DPLUR / DP2M implicit stepping kernels
  device_assign.py     topology-aware block-to-device assignment
  boundary.py          boundary conditions and ghost-layer filling
  solver.py            inviscid RHS, SSP-RK3, DPLUR/DP2M math kernels, CFL report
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

Thanks to [ouyangjiahong26](https://github.com/ouyangjiahong26) for the Linux / JAX compatibility fixes and the first block-level multi-GPU runtime (PRs #5 and #6), and for the multi-block stage-memory reductions and the wall-bounded LES FP32 fix (PR #22).

Thanks to [zhanghongfeix](https://github.com/zhanghongfeix) for the multi-GPU exchange fusion, redundant boundary-swap removal and device-0 isolation improvements (PR #11).

## License

MIT. See [LICENSE](LICENSE).
