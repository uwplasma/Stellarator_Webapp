# UWPlasma Stellarator Portal (`uwplasma/Stellarator_Webapp`)

Static stellarator web portal built with Astro, Markdown, React, and WebGL for the UWPlasma group at the University of Wisconsin-Madison.

## Overview

- **Static architecture:** No backend server, no live database process, and no external API dependency.
- **Compiled XGStels catalog (`public/data/xgstels-v1/`):** `scripts/build_catalog.py` compiles all 245,028 rows of `app/backend/XGStels.db` across all six field periods (`nfp = 1..6`) and both signs of `iota` into typed-array columns (`14.46 MB` raw), a `< 200 KB` gzipped stratified preview, and 246 compact 1,000-row binary chunks (`<= 60 KB` each) for fast single-configuration loading.
- **Interactive browser physics:** Client-side typed-array filtering with exact 2D Pareto frontiers (`src/lib/catalogFilterKernel.ts`) and an exact `Float64` 1st-order Garren-Boozer near-axis solver (`src/lib/nearAxisMath.ts`). Precomputed 2nd-order catalog diagnostics (`r_singularity`, `B20_variation`, `beta`, `DMerc_times_r2`) are read directly from `XGStels.db`.
- **GitHub Pages preview:** Configured by default for `https://uwplasma.github.io/Stellarator_Webapp`. Deployment in `.github/workflows/deploy-pages.yml` is manual (`workflow_dispatch`) only. For custom domain cutover (`stellarator.physics.wisc.edu`), build with `SITE_URL=https://stellarator.physics.wisc.edu BASE_PATH=/ npm run build`.

## Local Development and Verification

```bash
# 1. Compile binary columns, preview, and 1,000-row chunks from app/backend/XGStels.db
python3 scripts/build_catalog.py

# 2. Run Python catalog round-trip and parity dry-run tests
python3 -m unittest discover -s tests -v

# 3. Install frontend dependencies, typecheck, and run JS unit + 1st-order parity tests
npm install
npm run check
npm test

# 4. Build static site and verify byte budgets (< 100 MB dist)
npm run build
python3 scripts/check_budgets.py
```

## NEARAX 100-Row Reconciliation

Run the live 100-row CPU reconciliation on a host with `jax[cpu]` and `nearax` installed:

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 ESSOS_CPU_DEVICES=1 \
  python3 scripts/verify_nearax_parity.py --db app/backend/XGStels.db
```

On machines without `nearax`, run the deterministic sample, golden-20 selector, and schema self-test with `--dry-run`.

## Licensing and Citation

- **Source code:** MIT License (see `LICENSE`).
- **Curated data:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`) for public reuse with attribution (`public/data/curated-v1/manifest.json` and compiled catalog outputs).
- **Dataset citation:** Canonical paper citation for `XGStels.db` is tracked in `OWNER-CHECKLIST.md`.
