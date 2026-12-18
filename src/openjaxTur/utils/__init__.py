"""Helpers that are not on the solver path.

- exact_riemann: exact Riemann solver for the Sod shock tube (verification)
- clbl: compressible laminar flat-plate boundary layer march (inlet profiles)
- wall_jets: wall-jet boundary callbacks for the library API
- digital_filter.make_target: digital-filter target and inlet profile from a Fluent profile
- profile_common: shared slice averaging / wall-normal derivatives
- velocity_transforms: Griffin (2021) family velocity transformations -> .dat
- reynolds_stress: density-weighted Reynolds stresses -> .dat
- npz_to_plt: checkpoint .npz -> Tecplot binary .plt
- tecplot_dat: Tecplot ASCII .dat writer used by the profile utilities
"""
