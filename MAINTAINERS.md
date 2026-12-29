# Maintainer Guide

## Editing Content

Ordinary site prose lives in `src/content/pages/*.md` and code cards live in `src/content/codes/*.md`. Standard GitHub pull requests update those Markdown files without touching interactive React or WebGL code.

## Rebuilding the XGStels Catalog

`app/backend/XGStels.db` remains in-tree so catalog builds and parity tests run offline. Running `npm run build` automatically ensures all columnar binaries, the stratified preview, and the 246 compact 1,000-row binary chunks exist via `python3 scripts/build_catalog.py --ensure`. Once Release asset `data-xgstels-v1` is published, update `.github/workflows/deploy-pages.yml` to fetch `XGStels.db` from that release and remove the 45.7 MB SQLite file from `main`.

## Deployment and Custom Domain Cutover

1. Run `npm run check`, `npm test`, `npm run test:py`, `pytest -v tests/test_live_exports.py` (on a host with `nearax`, `vmex`, and `essos` installed), `npm run build`, and `npm run budget`.
2. Trigger `.github/workflows/deploy-pages.yml` manually (`workflow_dispatch`) to publish the preview at `https://uwplasma.github.io/Stellarator_Webapp`.
3. Complete UW Physics IT DNS and TLS verification before changing `SITE_URL` and `BASE_PATH` to `https://stellarator.physics.wisc.edu` and `/`.
