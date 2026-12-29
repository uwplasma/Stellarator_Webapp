# Pre-Publication Owner Checklist

Remaining items before custom domain cutover (`stellarator.physics.wisc.edu`):

1. **XGStels Canonical Paper Citation:** Add the preferred paper citation and generating code version for `app/backend/XGStels.db` to `src/content/pages/about.md` and `README.md` (repository code is licensed under MIT and curated data under CC-BY-4.0).
2. **Live 100-Row NEARAX CPU Parity Run:** Run `CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 ESSOS_CPU_DEVICES=1 python3 scripts/verify_nearax_parity.py --db app/backend/XGStels.db` on a CPU host with `NEARAX` installed, review the updated `RECONCILIATION.md`, and commit the refreshed `tests/fixtures/nearax_golden_v1.json`.
3. **GitHub Pages Preview and Custom Domain:** Enable GitHub Pages (Source: GitHub Actions) in repository settings and trigger `.github/workflows/deploy-pages.yml` (`workflow_dispatch`) to publish the preview at `https://uwplasma.github.io/Stellarator_Webapp`. Coordinate DNS and TLS with UW Physics IT before switching to `stellarator.physics.wisc.edu`.
