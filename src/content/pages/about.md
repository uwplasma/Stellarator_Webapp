---
title: "About UWPlasma and Methods"
subtitle: "Group overview, browser solver verification, coil design methods, data provenance, and open licensing."
updated: "2026-12-30"
---

## UWPlasma Research Group

UWPlasma is a fusion theory and computational plasma physics group in the Department of Physics at the University of Wisconsin-Madison. Our research spans stellarator optimization, differentiable plasma physics in JAX, kinetic turbulence, neoclassical transport, and fusion blanket modeling.

## Interactive Solvers, Verification, and Scope

- **Live Near-Axis Builder:** Solves 1st- and 2nd-order stellarator-symmetric quasisymmetric (`Qsc`) and 1st-order smooth quasi-isodynamic (`Qic`) near-axis equations directly in your browser using double-precision (`Float64`) Web Workers. Automated parity tests verify `Qsc` quantities (`iota`, `sigma`, `B20`, `d2V/dpsi2`, `DMerc * r^2`, `r_singularity`, `B_axis`, `grad_B_axis`) and `Qic` quantities (`iota`, `sigma`, `G0`, `L_grad_B`, `B_axis`, `grad_B_axis`) against `NEARAX` reference fixtures to `< 1e-6` (and `< 1e-10` for `Qic` `B_axis`, `grad_B_axis`, and `G0`).
- **Modular Coil Studio:**
  - *Near-Axis Filament Coils* optimizes smooth 3D modular filaments around the magnetic axis using analytic reverse-mode gradients and L-BFGS with curvature, length, and clearance regularization. When a configuration includes finite on-axis plasma current (`I2 != 0`) or finite plasma pressure (`p2 != 0`), external modular coils model the curl-free vacuum confining field and display a plain-English note explaining that plasma currents are excluded from the coil field.
  - *Winding-Surface Coils (REGCOIL)* solves the regularized surface current-potential problem with exact net poloidal current `2 pi G_0 / mu_0` and flags normal-field error, tight coil spacing, or contour warnings.
  - Both methods export direct `ESSOS` coil JSON (`essos.coils.Coils.from_json`), runnable Python refinement scripts, and standard `MAKEGRID` `coils.*` files.
- **VMEC Boundary Verification:** Live and curated boundaries are checked for toroidal-angle convergence and pointwise Euclidean surface reconstruction error. VMEC, VMEX, and REGCOIL surface exports are disabled whenever inversion fails or surface error exceeds 2% of minor radius `r`.
- **Export Verification:** Automated tests check all generated script formats, Python syntax, security sanitization, ESSOS JSON round-trips, and catalog integrity.

## Licensing and Data Attribution

Portal source code lives at `github.com/uwplasma/Stellarator_Webapp` and is released under the **MIT License** (`LICENSE`). The **UWPlasma Stellarator Database** — unifying the 20-configuration curated NEARAX QA/QH/QI benchmark collection (combining BSD-2-Clause `pyQSC` paper presets and published QI benchmarks with per-entry citations) and the 245,028-row near-axis quasisymmetric survey compiled from the original `XGStels.db` archive — is licensed under **CC-BY-4.0** for public reuse with attribution.
