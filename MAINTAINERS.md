# Maintainer Guide

## Editing Content

Ordinary site prose lives in `src/content/pages/*.md` and code cards live in `src/content/codes/*.md`. Standard GitHub pull requests update those Markdown files without touching interactive React or WebGL code.

## Rebuilding the XGStels Binary Catalog

`app/backend/XGStels.db` remains in-tree on the Wave 1 branch so builds and tests run offline. Once the maintainer publishes Release asset `data-xgstels-v1`, update `.github/workflows/deploy-pages.yml` to fetch `XGStels.db` (or the compiled `xgstels-v1` archive) from that release and remove the 45.7 MB SQLite file from `main`.

## Custom Domain Cutover

1. Verify preview at `https://uwplasma.github.io/Stellarator_Webapp`.
2. Run `scripts/verify_nearax_parity.py` on a CPU-only `nearax` host and review `RECONCILIATION.md`.
3. Complete UW Physics IT DNS verification before changing `SITE_URL` and `BASE_PATH` to `https://stellarator.physics.wisc.edu` and `/`.
