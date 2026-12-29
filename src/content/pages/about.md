---
title: "About UWPlasma and Methods"
subtitle: "Group overview, verification methodology, data provenance, and citation status."
updated: "2026-12-29"
---

## UWPlasma Research Group

UWPlasma is a fusion theory and computational plasma physics group in the Department of Physics at the University of Wisconsin-Madison. Our research spans stellarator optimization, differentiable plasma physics in JAX, kinetic turbulence, neoclassical transport, and fusion blanket modeling.

## Catalog Data and Solver Verification

- **XGStels Catalog Compilation:** All 245,028 rows of `XGStels.db` across all six field periods (`nfp = 1..6`) and both signs of `iota` (164,168 negative and 80,860 non-negative) are compiled into compact binary columns and 1,000-row blocks. All nine near-axis input parameters and signed `iota` preserve IEEE-754 `Float32` precision (`<= 6e-8` relative error), and all stored diagnostic columns round-trip within `<= 2.5e-4` relative error.
- **Browser 1st-Order Physics Solver:** The interactive browser solver (`src/lib/nearAxisMath.ts`) implements the exact 1st-order Garren-Boozer near-axis equations in `Float64`. Continuous integration verifies 1st-order `iota` (`<= 1e-6` absolute error), `axis_length` (`<= 1e-6` relative error), and `iota` sign agreement across 20 representative `XGStels.db` configurations covering `nfp = 1..6` and both signs of `iota`. Displayed 2nd-order quantities (`r_singularity`, `B20_variation`, `beta`, `DMerc_times_r2`, and `L_grad_grad_B`) are read directly from `XGStels.db` rather than approximated in the browser.
- **NEARAX 100-Row Reconciliation:** A deterministic 100-row stratified and worst-case parity harness (`scripts/verify_nearax_parity.py`) is checked in continuous integration in dry-run mode. Live 100-row CPU execution against `NEARAX` is pending on a host with `NEARAX` installed (see `RECONCILIATION.md`).

## Licensing and Data Citation

Portal source code lives at `github.com/uwplasma/Stellarator_Webapp` and is released under the **MIT License** (`LICENSE`). Curated portal data packs and compiled catalog data are licensed under **CC-BY-4.0** for public reuse with attribution (including curated `XGStels.db` starter configurations and external reference stellarator cases such as QUASR, NCSX, W7-X, and HSX). The canonical paper citation for `XGStels.db` will be added here once finalized. For full 2nd-order and 3rd-order near-axis optimization or guiding-center particle tracing, export a configuration from the catalog and run `NEARAX`, `VMEX`, or `ESSOS` locally in Python.
