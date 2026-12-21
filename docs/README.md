# Documentation

The solver is documented in module docstrings and in the main `README.md`.
Numerical conventions (conservative variables, ghost-cell layout, boundary band,
time step, hybrid scheme) are described at the top of the corresponding modules:

- `src/openjaxTur/fields.py` — array layout and ghost cells
- `src/openjaxTur/solver.py` — inviscid RHS, SSP-RK3, CFL
- `src/openjaxTur/viscous.py` — viscous fluxes and divergence
- `src/openjaxTur/schemes.py` — reconstruction schemes and hybrid switching
- `src/openjaxTur/boundary.py` — boundary conditions and ghost layers
- `src/openjaxTur/multiblock.py` — multi-block entry point and compatibility re-exports (`topology.py`, `exchange.py`, `blocks.py`, `kernels.py`, `dplur.py`)
- `src/openjaxTur/io.py` — checkpoint format and restart validation
- `src/openjaxTur/digitalfilter.py` — digital-filter turbulent inflow
- `docs/dplur-derivation.zh.md` — DPLUR/DP2M implicit time stepping: derivation, pseudo-time iteration and comparison with SSP-RK3
