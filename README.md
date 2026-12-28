# UWPlasma Stellarator Portal (`uwplasma/Stellarator_Webapp`)

Pure-static stellarator web portal built with Astro, Markdown, React/WebGL islands, and browser Web Workers for the UWPlasma group at the University of Wisconsin-Madison.

## Architecture

- **Zero backend servers:** No WordPress, no Next.js SSR runtime, no Flask API, and no live database process.
- **Compiled binary catalog (`public/data/xgstels-v1/`):** `scripts/build_catalog.py` compiles all 245,028 rows of `app/backend/XGStels.db` across all 6 field periods (`nfp = 1..6`) and all signed `iota` values into compact little-endian typed-array columns (`14.46 MB` raw total) plus a `< 200 KB` gzipped stratified preview.
- **Browser Web Workers:** Client-side typed-array filtering (`catalogFilter.worker.ts`), Float64 Garren-Boozer near-axis equilibrium and 3D flux-surface generation (`nearAxisPhysics.worker.ts`), and bounded RK4 field-line / guiding-center Poincare tracing (`orbitTracer.worker.ts`).
- **GitHub Pages preview:** Configured by default for `https://uwplasma.github.io/Stellarator_Webapp`. For custom domain cutover (`stellarator.physics.wisc.edu`), build with `SITE_URL=https://stellarator.physics.wisc.edu BASE_PATH=/ npm run build`.

## Local Development and Verification

```bash
# 1. Compile the binary catalog from app/backend/XGStels.db (pure Python stdlib)
python3 scripts/build_catalog.py

# 2. Run Python catalog round-trip and parity dry-run tests
python3 -m unittest discover -s tests -v

# 3. Install frontend dependencies and run JS unit + near-axis parity tests
npm install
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

On machines without `nearax`, run the deterministic sample and schema self-test with `--dry-run`.
