---
title: "About UWPlasma and Methods"
subtitle: "Group overview, client-side solver verification, data provenance, and licensing."
updated: "2026-12-29"
---

## UWPlasma Research Group

UWPlasma is a fusion theory and computational plasma physics group in the Department of Physics at the University of Wisconsin-Madison. Our research spans stellarator optimization, differentiable plasma physics in JAX, kinetic turbulence, neoclassical transport, and fusion blanket modeling.

## Solvers, Verification, and Scope

- **Client-Side Near-Axis Solvers:** The Live Builder solves 1st-order and 2nd-order stellarator-symmetric quasisymmetric (`Qsc`) and 1st-order smooth quasi-isodynamic (`Qic`) near-axis equations in `Float64` inside a browser Web Worker. Unit tests check `Qsc` 1st-order and 2nd-order quantities (`iota`, `sigma`, `B20`, `d2V/dpsi2`, `DMerc * r^2`, `r_singularity`, `B_axis`, `grad_B_axis`) and `Qic` quantities (`iota`, `sigma`, `G0`, `L_grad_B`, `B_axis`, `grad_B_axis`) against `NEARAX` golden fixtures to `< 1e-6` (and `< 1e-10` for `Qic` `B_axis`, `grad_B_axis`, and `G0`).
- **Modular Coil Studio:** Filament optimization matches the vacuum on-axis magnetic field and field gradient (`B_0`, `grad B_0`, restricted to vacuum configurations with `I2 = 0` and `p2 = 0`) using analytic reverse-mode gradients and L-BFGS with explicit convergence, curvature, and clearance warnings. Winding-surface current-potential optimization (`REGCOIL`) sets the exact net poloidal current `2 pi G_0 / mu_0` from the Boozer-angle magnetic-axis integral and flags normal-field error, tight gaps, island loops, and fallback cuts.
- **VMEC Boundary Verification:** Live and catalog boundaries are checked against Newton toroidal-angle convergence and pointwise Euclidean surface reconstruction error. VMEC, VMEX, and REGCOIL exports are blocked whenever inversion fails or surface error exceeds 2% of minor radius `r`.
- **Export Verification:** Offline CI checks all generated script formats and catalog round-trips. Full live execution tests against `NEARAX`, `VMEX`, and `ESSOS` (`tests/test_live_exports.py`) are run manually on a host where those JAX packages are installed and skipped in offline CI.

## Licensing and Data Attribution

Portal source code lives at `github.com/uwplasma/Stellarator_Webapp` and is released under the **MIT License** (`LICENSE`). The curated NEARAX 20-configuration database (combining BSD-2-Clause `pyQSC` paper presets and published QI benchmarks with per-entry citations) and the compiled 245,028-row `XGStels` catalog are licensed under **CC-BY-4.0** for public reuse with attribution.
