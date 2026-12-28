# XGStels vs NEARAX 100-Row Reconciliation

Generated: `2026-12-28T23:46:14Z`  
Sample seed: `20261228` (70 stratified rows + 30 deduplicated boundary rows)

## Sample Coverage

| Field Periods (`nfp`) | Sampled Rows |
|---:|---:|
| 1 | 11 |
| 2 | 20 |
| 3 | 33 |
| 4 | 18 |
| 5 | 10 |
| 6 | 8 |
| **Total** | **100** |

Signed rotational transform split: `54` negative `iota` rows and `46` non-negative `iota` rows.

## Verification Status

Status: **Dry-run sample verified locally (`nearax` CPU environment pending)**.

Run the full comparison on a CPU-only `nearax` host with:

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 ESSOS_CPU_DEVICES=1 \
  python3 scripts/verify_nearax_parity.py --db app/backend/XGStels.db
```

## Worst-Case Boundary Rows Selected (30 IDs)

| ID | Bucket | nfp | iota | max_elongation | r_singularity | B20_variation | beta |
|---:|---|---:|---:|---:|---:|---:|---:|
| 13557 | `worst_max_elongation_high` | 3 | 2.14488 | 9.9992 | 0.16391 | 2.3281 | 0.00855 |
| 180413 | `worst_max_elongation_high` | 3 | -2.28278 | 9.9986 | 0.13094 | 1.6005 | 0.00217 |
| 200732 | `worst_max_elongation_high` | 2 | -1.51168 | 9.9984 | 0.05415 | 1.8367 | 0.00016 |
| 116784 | `worst_r_singularity_low` | 3 | 2.13538 | 6.1670 | 0.05000 | 3.2639 | 0.00048 |
| 43471 | `worst_r_singularity_low` | 4 | -2.79319 | 3.1043 | 0.05000 | 4.7855 | 0.00074 |
| 242737 | `worst_r_singularity_low` | 3 | -2.20124 | 3.1001 | 0.05000 | 2.6758 | 0.00027 |
| 238954 | `worst_abs_iota_high` | 6 | 5.30180 | 5.3140 | 0.05897 | 0.2954 | 0.00010 |
| 125265 | `worst_abs_iota_high` | 6 | 5.18330 | 4.3461 | 0.08038 | 0.3759 | 0.00014 |
| 151997 | `worst_abs_iota_high` | 6 | -5.16809 | 4.7919 | 0.06690 | 0.3735 | 0.00018 |
| 139390 | `worst_abs_iota_low` | 1 | 0.20095 | 9.1251 | 0.07343 | 2.2973 | 0.00315 |
| 140442 | `worst_abs_iota_low` | 1 | -0.20104 | 5.0304 | 0.07052 | 2.0857 | 0.00029 |
| 139395 | `worst_abs_iota_low` | 1 | 0.20185 | 6.3016 | 0.08660 | 2.0731 | 0.00315 |
| 40009 | `worst_B20_variation_high` | 3 | 1.99162 | 8.8031 | 0.07899 | 4.9999 | 0.00241 |
| 50464 | `worst_B20_variation_high` | 2 | 1.38746 | 4.3609 | 0.05252 | 4.9998 | 0.00012 |
| 151162 | `worst_B20_variation_high` | 3 | -2.01316 | 3.0824 | 0.05635 | 4.9997 | 0.00035 |
| 146939 | `worst_min_L_grad_B_low` | 2 | -1.48046 | 6.2378 | 0.05073 | 4.9048 | 0.00058 |
| 145167 | `worst_min_L_grad_B_low` | 2 | -1.49556 | 5.9684 | 0.05902 | 4.5660 | 0.00034 |
| 38695 | `worst_min_L_grad_B_low` | 2 | -1.50739 | 5.8131 | 0.05696 | 3.6244 | 0.00081 |
| 144714 | `worst_beta_high` | 3 | -2.00978 | 4.1682 | 0.19510 | 3.2080 | 0.06722 |
| 111766 | `worst_beta_high` | 3 | -2.28819 | 7.4183 | 0.15785 | 1.2031 | 0.06135 |
| 179855 | `worst_beta_high` | 3 | -2.04840 | 3.6672 | 0.18728 | 2.9078 | 0.05840 |
| 74672 | `worst_DMerc_times_r2_low` | 4 | -2.73315 | 2.6687 | 0.12947 | 0.9634 | 0.00028 |
| 154552 | `worst_DMerc_times_r2_low` | 3 | -2.00253 | 3.7827 | 0.18571 | 3.9626 | 0.00113 |
| 69024 | `worst_DMerc_times_r2_low` | 4 | -3.00308 | 3.7277 | 0.14848 | 1.7018 | 0.00077 |
| 134170 | `worst_abs_p2_high` | 3 | 2.07323 | 8.3397 | 0.05211 | 4.8218 | 0.01118 |
| 122565 | `worst_abs_p2_high` | 3 | -2.00078 | 4.5351 | 0.07864 | 2.5474 | 0.02235 |
| 114010 | `worst_abs_p2_high` | 3 | -2.13653 | 3.9309 | 0.06341 | 2.4881 | 0.01443 |
| 142411 | `worst_min_R0_low` | 2 | 1.55672 | 6.5727 | 0.14116 | 1.4676 | 0.01076 |
| 15980 | `worst_min_R0_low` | 2 | -1.45874 | 6.1130 | 0.07076 | 1.9596 | 0.00163 |
| 177876 | `worst_min_R0_low` | 2 | -1.46557 | 4.9260 | 0.12010 | 2.9628 | 0.00100 |
