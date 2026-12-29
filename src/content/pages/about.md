---
title: "About UWPlasma and Methods"
subtitle: "Group overview, verification methodology, data provenance, and citation policy."
updated: "2026-12-28"
---

## UWPlasma Research Group

UWPlasma is a fusion theory and computational plasma physics group in the Department of Physics at the University of Wisconsin-Madison. Our work focuses on stellarator optimization, differentiable plasma physics in JAX, kinetic turbulence, neoclassical transport, and fusion blanket modeling.

## Static Architecture and Reproducibility

This portal runs as a pure-static site built with Astro, TypeScript, WebGL, and Web Workers. There is no database server and no live compute backend.

- **Catalog Compilation:** `scripts/build_catalog.py` compiles all 245,028 rows of `XGStels.db` into little-endian typed-array binary columns (`public/data/xgstels-v1/`). All 9 near-axis physics inputs and signed `iota` remain exact IEEE-754 `Float32` (`<= 6e-8` relative error), and all 6 field periods (`nfp = 1..6`) plus all 164,168 negative-`iota` rows are preserved.
- **Browser Solver Parity:** The interactive browser near-axis solver (`src/lib/nearAxisMath.ts`) is verified in continuous integration against 20 representative configurations in `tests/fixtures/nearax_golden_v1.json`. Live 100-row reconciliation against `NEARAX` via `scripts/verify_nearax_parity.py` is staged and pending execution on a `NEARAX` CPU host (see `RECONCILIATION.md`).
- **Bounded Browser Tracing:** Live field-line and illustrative drift Poincare tracing in `/explore` runs inside a dedicated Web Worker with strict step limits (`<= 50,000` steps per trajectory), start caps (`<= 16`), and a 3-second main-thread watchdog. The drift mode uses a prescribed illustrative drift coefficient (`0.018` scale) rather than full Lorentz or `ESSOS` guiding-center equations, and counts trajectories that stayed inside for the requested transits rather than claiming physical particle confinement.

## Open-Source Code and Licensing

Portal source code and compilation scripts live at `github.com/uwplasma/Stellarator_Webapp`. For larger JAX optimizations or high-statistics guiding-center runs, use the linked Google Colab notebooks or run `NEARAX`, `VMEX`, and `ESSOS` locally.
