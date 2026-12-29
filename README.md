# UWPlasma Stellarator Portal (`uwplasma/Stellarator_Webapp`)

Static stellarator web portal built with Astro, Markdown, React, TypeScript, and Three.js for the UWPlasma group at the University of Wisconsin-Madison.

## Overview

- **Static architecture:** No backend server, no live database process, and no external API dependency.
- **Compiled XGStels catalog (`public/data/xgstels-v1/`):** `scripts/build_catalog.py` compiles all 245,028 rows of `app/backend/XGStels.db` across all six field periods (`nfp = 1..6`) and both signs of `iota` into typed-array columns (`14.46 MB` raw), a `< 200 KB` gzipped stratified preview, and 246 compact 1,000-row binary chunks (`<= 60 KB` each).
- **General NEARAX QA, QH, and smooth QI database (`public/data/nearax-db-v1/catalog.json`):** `scripts/generate_nearax_catalog.py` generates a curated 20-entry catalog spanning QA, QH, and smooth QI configurations across `nfp = 1..5` and orders `r1`, `r2`, and `r3` with VMEC boundary modes, Boozer `|B|` contours, magnetic well (`d2V/dpsi2`), `L_grad_B`, elongation, and 1-click VMEC `input.*` and `VMEX` script exports.
- **In-browser near-axis solver (`src/lib/nearAxisMath.ts`, `src/lib/nearAxisQi.ts`):** Pure `Float64` TypeScript spectral Newton solvers for both 1st-order quasisymmetric (`Qsc`) and smooth quasi-isodynamic (`Qic`) equilibria (`< 20 ms`, verified against `NEARAX` to `< 1e-6` on `iota` and `sigma`), with live 3D `|B|` rendering, Boozer contours, and `VMEC`/`VMEX`/`NEARAX` exports.
- **In-browser plasma-coil solver (`src/lib/coilSolver.ts`):** Client-side REGCOIL-style winding-surface current-potential least-squares solver (`< 150 ms`) using dense Cholesky factorization, periodic Marching Squares closed filament extraction, discrete Biot-Savart `B.n/|B|` verification, live Three.js modular coil rendering, and `coils.*` + `ESSOS`/`VMEX` refinement script exports.
- **GitHub Pages preview:** Configured by default for `https://uwplasma.github.io/Stellarator_Webapp`. Deployment in `.github/workflows/deploy-pages.yml` is manual (`workflow_dispatch`) only. For custom domain cutover (`stellarator.physics.wisc.edu`), build with `SITE_URL=https://stellarator.physics.wisc.edu BASE_PATH=/ npm run build`.

## Local Development and Verification

```bash
# 1. Compile binary columns, preview, and 1,000-row chunks from app/backend/XGStels.db
python3 scripts/build_catalog.py

# 2. Run Python catalog round-trip and parity dry-run tests
python3 -m unittest discover -s tests -v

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
- **Curated data:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`) for public reuse with attribution (`public/data/curated-v1/manifest.json`, `public/data/nearax-db-v1/catalog.json`, and compiled catalog outputs).
- **Dataset citation:** Canonical paper citations are tracked in `OWNER-CHECKLIST.md` and per-entry `reference` metadata.
