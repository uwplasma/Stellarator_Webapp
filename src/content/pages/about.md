---
title: "About UWPlasma and Methods"
subtitle: "Group overview, how the browser tools are checked, coil design methods, data sources, and licences."
updated: "2026-12-30"
---

## UWPlasma Research Group

UWPlasma is a fusion theory and computational plasma physics group in the Department of Physics at the University of Wisconsin-Madison. Our research spans stellarator optimization, differentiable plasma physics in JAX, kinetic turbulence, neoclassical transport, and fusion blanket modeling.

## What the browser tools do and how they are checked

- **Live Near-Axis Builder:** Solves 1st- and 2nd-order stellarator-symmetric quasisymmetric (`Qsc`) and 1st-order smooth quasi-isodynamic (`Qic`) near-axis equations directly in your browser using double-precision Web Workers. Automated tests check `Qsc` quantities (`iota`, `sigma`, `B20`, `d2V/dpsi2`, `DMerc * r^2`, `r_singularity`, `B_axis`, `grad_B_axis`) and `Qic` quantities (`iota`, `sigma`, `G0`, `L_grad_B`, `B_axis`, `grad_B_axis`) against reference results from `NEARAX` to `< 1e-6` (and `< 1e-10` for `Qic` `B_axis`, `grad_B_axis`, and `G0`).
- **Coil design:**
  - *Coils for a plasma surface* bends separate coils until the normal field `B·n` on a given plasma surface is small. The surface comes from a near-axis design, which is approximate, or from your own VMEC file.
  - *Coils from the magnetic axis* fits the field, its gradient and its second derivatives on the axis of a near-axis design. No surface is used for the field.
  - Both use exact gradients and L-BFGS, with limits on length, curvature and distances. The field made by currents in the plasma is left out, and the page says so when a design has them.
  - *Winding-Surface Coils (REGCOIL)* solves the regularized surface current-potential problem with exact net poloidal current `2 pi G_0 / mu_0` and flags normal-field error, tight coil spacing, or contour warnings.
  - All methods export direct `ESSOS` coil JSON (`essos.coils.Coils.from_json`), runnable Python refinement scripts, and standard `MAKEGRID` `coils.*` files.
- **Boundary checks:** Boundaries from the Live Builder and from the database are checked for toroidal-angle convergence and pointwise Euclidean surface reconstruction error. VMEC, VMEX, and REGCOIL surface exports are disabled whenever inversion fails or surface error exceeds 2% of minor radius `r`.
- **Download checks:** Automated tests check the format and Python syntax of every script, that text inside scripts is safe, that ESSOS JSON files read back correctly, and that the database files are complete.

## Licensing and Data Attribution

The website source code is at `github.com/uwplasma/Stellarator_Webapp` and is released under the **MIT License** (`LICENSE`). The **UWPlasma Stellarator Database** is licensed under **CC-BY-4.0** for public reuse with attribution. It is made of the 20 NEARAX QA/QH/QI reference designs (BSD-2-Clause `pyQSC` paper cases and published QI designs, each with its citation) and the 245,028 near-axis quasisymmetric designs from the original `XGStels.db` file.
