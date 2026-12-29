# Pre-Publication Owner Checklist

Complete these items before making the portal public or switching the custom domain.

1. **Repository License:** Choose and add a root `LICENSE` file (for example MIT or BSD-3-Clause), and update the license note in `src/content/pages/about.md`, `README.md`, and `public/data/curated-v1/manifest.json`.
2. **XGStels Dataset Provenance & Citation:** Confirm who generated `app/backend/XGStels.db`, which code version produced it, its data license, and the preferred paper or dataset citation, then add those details to `src/content/pages/about.md` and `README.md`.
3. **Live 100-Row NEARAX CPU Parity Run:** Run `CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 ESSOS_CPU_DEVICES=1 python3 scripts/verify_nearax_parity.py --db app/backend/XGStels.db` on a CPU host with `NEARAX` installed, review the updated `RECONCILIATION.md`, and commit the refreshed `tests/fixtures/nearax_golden_v1.json`.
4. **Collaborator Code Card Sign-Off:** Confirm the public 2-sentence descriptions on `src/content/codes/drbx.md`, `src/content/codes/spectrax.md`, and `src/content/codes/hartmax.md` with their respective maintainers.
5. **Manual Deployment Trigger:** `.github/workflows/deploy-pages.yml` is intentionally restricted to `workflow_dispatch`. Run it manually from the Actions tab only after items 1 to 4 are settled.
