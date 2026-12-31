# UWPlasma Stellarator Portal (`uwplasma/Stellarator_Webapp`)

Static stellarator web portal built with Astro, Markdown, React, TypeScript, and Three.js for the UWPlasma group at the University of Wisconsin-Madison.

## Overview

- **Static architecture:** No backend server, no live database process, and no external API dependency.
- **Compiled XGStels catalog (`public/data/xgstels-v1/`):** `scripts/build_catalog.py` compiles all 245,028 rows of `app/backend/XGStels.db` across 1 to 6 field periods and both signs of `iota` into typed-array columns (`14.46 MB` raw), a `< 200 KB` gzipped stratified preview, and 246 compact 1,000-row binary chunks (`<= 60 KB` each).
- **General NEARAX QA, QH, and smooth QI database (`public/data/nearax-db-v1/catalog.json`):** `scripts/generate_nearax_catalog.py` generates 20 reference designs spanning QA, QH, and smooth QI configurations across 1 to 5 field periods and orders `r1` to `r3` with VMEC boundary modes, reconstruction error metrics, Boozer `|B|` contours, magnetic well (`d2V/dpsi2`), `L_grad_B`, elongation, and 1-click VMEC `input.*` and `VMEX` script exports.
- **VMEX equilibria (`public/data/vmex-db-v1/`):** `scripts/build_vmex_designs.py` solves the inputs listed in `scripts/vmex_designs.json` with VMEX and writes one JSON file and one input file per design. Designs that do not reach their force tolerance are left out.
- **In-browser near-axis solvers (`src/lib/nearAxisMath.ts`, `src/lib/nearAxisSecondOrder.ts`, `src/lib/nearAxisQi.ts`):** Pure `Float64` TypeScript solvers for 1st- and 2nd-order quasisymmetric (`Qsc`) and 1st-order smooth quasi-isodynamic (`Qic`) equilibria (verified against `NEARAX` reference fixtures to `< 1e-6`), with live 3D `|B|` rendering, Boozer contours, poloidal cross-sections, and `VMEC`/`VMEX`/`NEARAX` exports.
- **In-browser modular coil studio (`src/lib/fieldJetCoilSolver.ts`, `src/lib/coilSolver.ts`):** L-BFGS filament coil optimization with user-chosen objectives, weights and limits (weighted sum or augmented Lagrangian) of the vacuum field on the axis (`B_0`, `grad B_0`) and of B.n on the plasma surface, and REGCOIL winding-surface current-potential coils with Biot-Savart verification and `coils.*` + `NEARAX`/`ESSOS` script exports.
- **VMEC boundary fitting & worker state (`src/lib/vmecSurface.ts`, `src/lib/builderWorkerState.ts`, `src/lib/exportFormats.ts`, `src/lib/wave2Exports.ts`):** Periodic cubic `r1`/`r2` surface reconstruction with 2% pointwise error gating, unrounded request-key reconciliation, full-input JSON/CSV export, and `NEARAX`/`VMEX`/`ESSOS` Python script generators.
- **GitHub Pages preview:** Configured by default for `https://uwplasma.github.io/Stellarator_Webapp`. Deployment in `.github/workflows/deploy-pages.yml` is manual (`workflow_dispatch`) only. For custom domain cutover (`stellarator.physics.wisc.edu`), build with `SITE_URL=https://stellarator.physics.wisc.edu BASE_PATH=/ npm run build`.

## Local Development and Verification

```bash
# 1. Compile binary columns, preview, and 1,000-row chunks from app/backend/XGStels.db
python3 scripts/build_catalog.py

# 2. Run offline Python catalog round-trip and parity dry-run tests
python3 -m unittest discover -s tests -v

# 2b. Optional: run live NEARAX/VMEX/ESSOS export round-trip tests (requires those JAX packages)
pytest -v tests/test_live_exports.py

# 3. Install frontend dependencies, typecheck, and run JS unit, NEARAX parity, and REGCOIL tests
npm install
npm run check
npm test

# 4. Build static site and verify byte budgets (< 100 MB dist)
npm run build
python3 scripts/check_budgets.py
```

## Licensing and Citation

- **Source code:** MIT License (see `LICENSE`).
- **Data:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`) for public reuse with attribution (`public/data/curated-v1/manifest.json`, `public/data/nearax-db-v1/catalog.json`, and the database files built from them).
- **Citation:** The paper for each reference design is in its `reference` field in `public/data/nearax-db-v1/catalog.json`.
