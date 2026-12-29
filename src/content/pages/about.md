---
title: "About UWPlasma and Methods"
subtitle: "Group overview, client-side solver verification, data provenance, and licensing."
updated: "2026-12-29"
---

## UWPlasma Research Group

UWPlasma is a fusion theory and computational plasma physics group in the Department of Physics at the University of Wisconsin-Madison. Our research spans stellarator optimization, differentiable plasma physics in JAX, kinetic turbulence, neoclassical transport, and fusion blanket modeling.

## Solvers, Verification, and Scope

- **Client-Side Near-Axis Physics Solvers (`src/lib/nearAxisMath.ts`, `src/lib/nearAxisSecondOrder.ts`, `src/lib/nearAxisQi.ts`):** The Live Builder solves 1st-order and 2nd-order quasisymmetric (`Qsc`) and 1st-order smooth quasi-isodynamic (`Qic`) periodic near-axis equations in `Float64` TypeScript inside a Web Worker. Automated unit tests verify `Qsc` 1st-order and 2nd-order outputs (`iota`, `sigma`, `B20`, `d2V/dpsi2`, `DMerc * r^2`, `r_singularity`, `B_axis`, `grad_B_axis`) and `Qic` outputs (`iota`, `sigma`, `L_grad_B`, `B_axis`, `grad_B_axis`) against `NEARAX` reference fixtures to `< 1e-6` (with median agreement `< 1e-12` on tested `r2` benchmarks).
- **Modular Coil Studio (`src/lib/fieldJetCoilSolver.ts`, `src/lib/coilSolver.ts`):** Filament optimization matches the vacuum on-axis magnetic field and field gradient (`B_0`, `grad B_0`, restricted to zero-current vacuum configurations with `I2 = 0`) using analytic reverse-mode gradients and L-BFGS, with explicit convergence and clearance warnings. Winding-surface current-potential optimization (`REGCOIL`) uses the exact axis integral `G = (oint B_0 dl) / mu_0` and dense Cholesky least squares with periodic Marching Squares filament extraction.
- **VMEC Boundary Reconstruction:** Live near-axis boundaries are fitted directly to the evaluated 1st-order or 2nd-order flux surface with periodic cubic interpolation and damped Newton cylindrical-angle inversion. Surface reconstruction error is measured explicitly; exports are blocked when toroidal-angle inversion fails or reconstruction error exceeds 2% of minor radius `r`.
- **XGStels Catalog (`app/backend/XGStels.db`, `public/data/xgstels-v1/`):** All 245,028 quasisymmetric near-axis rows across 1 to 6 field periods (164,168 negative and 80,860 non-negative `iota`) are compiled into columnar typed arrays and 1,000-row binary chunks verified against the pinned source SQLite database (`scripts/build_catalog.py`).

## Licensing and Data Attribution

Portal source code lives at `github.com/uwplasma/Stellarator_Webapp` and is released under the **MIT License** (`LICENSE`). The curated NEARAX 20-configuration database (`public/data/nearax-db-v1/catalog.json`, combining BSD-2-Clause `pyQSC` paper presets and published QI benchmarks with full citations) and compiled `XGStels` catalog data (`public/data/xgstels-v1/`) are licensed under **CC-BY-4.0** for public reuse with attribution. For 3rd-order near-axis optimization, free-boundary MHD, or guiding-center particle tracing, export a runnable Python script for `NEARAX`, `VMEX`, or `ESSOS`.
