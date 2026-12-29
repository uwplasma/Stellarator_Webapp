#!/usr/bin/env python3
"""Unit tests for the 100-row NEARAX parity harness dry-run, golden-20 selector, validation, and atomic writer."""

from __future__ import annotations

import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_nearax_parity as vnp


def _build_stub_eval_report(
    sample: list[dict],
    *,
    finite_boundary: bool = True,
    nan_axis_id: int | None = None,
) -> dict:
    out_rows = []
    for row in sample:
        rid = int(row["id"])
        diffs = {}
        for field in vnp.DIAGNOSTIC_FIELDS:
            val = math.nan if (nan_axis_id == rid and field == "axis_length") else float(row[field])
            diffs[field] = {"computed": val, "abs_err": 0.0, "rel_err": 0.0}
        out_rows.append(
            {
                "id": rid,
                "nfp": int(row["nfp"]),
                "sample_bucket": row["sample_bucket"],
                "stored": {k: float(row[k]) for k in vnp.DIAGNOSTIC_FIELDS},
                "status": "ok",
                "orders": {
                    "r2": {
                        "status": "ok",
                        "finite_boundary": finite_boundary,
                        "r_eval": 0.05,
                        "diffs": diffs,
                    },
                    "r3": {
                        "status": "ok",
                        "finite_boundary": finite_boundary,
                        "r_eval": 0.05,
                        "diffs": diffs,
                    },
                },
            }
        )
    return {
        "mode": "nearax_cpu_x64",
        "jax_version": "stub",
        "nphi": 71,
        "seed": vnp.SEED,
        "rows": out_rows,
    }


class TestVerifyNearaxParity(unittest.TestCase):
    def test_100_row_selection_invariants(self) -> None:
        rows = vnp.load_rows(ROOT / "app" / "backend" / "XGStels.db")
        stratified, worst_case = vnp.select_100_rows(rows)

        self.assertEqual(len(stratified), 70)
        self.assertEqual(len(worst_case), 30)

        combined = stratified + worst_case
        ids = [int(r["id"]) for r in combined]
        self.assertEqual(len(set(ids)), 100)

        strat_nfps = {k: sum(1 for r in stratified if int(r["nfp"]) == k) for k in range(1, 7)}
        self.assertEqual(strat_nfps, vnp.STRATIFIED_QUOTAS)

        neg_iota = sum(1 for r in combined if float(r["iota"]) < 0.0)
        pos_iota = sum(1 for r in combined if float(r["iota"]) >= 0.0)
        self.assertGreater(neg_iota, 20)
        self.assertGreater(pos_iota, 20)

        worst_buckets = {r["sample_bucket"] for r in worst_case}
        self.assertEqual(len(worst_buckets), 10)

    def test_golden_20_selector_covers_all_nfp_and_both_iota_signs(self) -> None:
        rows = vnp.load_rows(ROOT / "app" / "backend" / "XGStels.db")
        stratified, worst_case = vnp.select_100_rows(rows)
        sample = stratified + worst_case

        golden = vnp.select_golden_20(sample, target=20)
        self.assertEqual(len(golden), 20)
        self.assertEqual(len({int(r["id"]) for r in golden}), 20)

        nfps = {int(r["nfp"]) for r in golden}
        self.assertEqual(nfps, {1, 2, 3, 4, 5, 6})

        iotas = [float(r["iota"]) for r in golden]
        self.assertTrue(any(v < 0.0 for v in iotas))
        self.assertTrue(any(v > 0.0 for v in iotas))

        self.assertEqual(
            [int(r["id"]) for r in golden],
            [int(r["id"]) for r in vnp.select_golden_20(sample, target=20)],
        )

    def test_golden_fixture_schema_if_present(self) -> None:
        golden = ROOT / "tests" / "fixtures" / "nearax_golden_v1.json"
        if golden.is_file():
            vnp.validate_golden_fixture(golden)

    def test_non_finite_boundary_aborts_and_preserves_prior_golden_bytes(self) -> None:
        rows = vnp.load_rows(ROOT / "app" / "backend" / "XGStels.db")
        stratified, worst_case = vnp.select_100_rows(rows)
        sample = stratified + worst_case
        bad_report = _build_stub_eval_report(sample, finite_boundary=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            golden_path = tmp / "nearax_golden_v1.json"
            prior_bytes = b'{"sentinel": "keep-me-intact"}\n'
            golden_path.write_bytes(prior_bytes)
            report_path = tmp / "report.json"
            md_path = tmp / "RECONCILIATION.md"

            argv = [
                "verify_nearax_parity.py",
                "--db",
                str(ROOT / "app" / "backend" / "XGStels.db"),
                "--golden-json",
                str(golden_path),
                "--report-json",
                str(report_path),
                "--reconciliation-md",
                str(md_path),
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                vnp, "evaluate_with_nearax", return_value=bad_report
            ):
                rc = vnp.main()

            self.assertEqual(rc, 1)
            self.assertEqual(golden_path.read_bytes(), prior_bytes)

    def test_nan_axis_length_in_row_112245_fails_validation_and_preserves_golden_bytes(self) -> None:
        rows = vnp.load_rows(ROOT / "app" / "backend" / "XGStels.db")
        stratified, worst_case = vnp.select_100_rows(rows)
        sample = stratified + worst_case
        golden_rows = vnp.select_golden_20(sample)
        self.assertIn(112245, [int(r["id"]) for r in golden_rows])

        # 1. Direct in-memory validator check with NaN axis_length on row 112245.
        bad_golden_obj = {
            "schema_version": 1,
            "generated_utc": "2026-12-29T00:00:00Z",
            "source": "nearax_cpu_x64",
            "seed": vnp.SEED,
            "nphi": 71,
            "cases": [
                {
                    "id": int(r["id"]),
                    "label": f"XGStels #{int(r['id'])} (nfp={int(r['nfp'])})",
                    "inputs": {
                        "rc": [1.0, float(r["rc1"]), float(r["rc2"]), float(r["rc3"])],
                        "zs": [0.0, float(r["zs1"]), float(r["zs2"]), float(r["zs3"])],
                        "nfp": int(r["nfp"]),
                        "etabar": float(r["etabar"]),
                        "B2c": float(r["B2c"]),
                        "p2": float(r["p2"]),
                        "I2": 0.0,
                        "B0": 1.0,
                    },
                    "expected": {
                        k: (math.nan if (int(r["id"]) == 112245 and k == "axis_length") else float(r[k]))
                        for k in vnp.GOLDEN_EXPECTED_KEYS
                    },
                }
                for r in golden_rows
            ],
        }
        with self.assertRaises(ValueError):
            vnp.validate_golden_object(bad_golden_obj)

        # 2. Full main() execution returns exit code 1 and preserves prior golden bytes identically.
        bad_report = _build_stub_eval_report(sample, finite_boundary=True, nan_axis_id=112245)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            golden_path = tmp / "nearax_golden_v1.json"
            prior_bytes = b'{"sentinel": "prior-golden-bytes-112245"}\n'
            golden_path.write_bytes(prior_bytes)
            report_path = tmp / "report.json"
            md_path = tmp / "RECONCILIATION.md"

            argv = [
                "verify_nearax_parity.py",
                "--db",
                str(ROOT / "app" / "backend" / "XGStels.db"),
                "--golden-json",
                str(golden_path),
                "--report-json",
                str(report_path),
                "--reconciliation-md",
                str(md_path),
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                vnp, "evaluate_with_nearax", return_value=bad_report
            ):
                rc = vnp.main()

            self.assertEqual(rc, 1)
            self.assertEqual(golden_path.read_bytes(), prior_bytes)

    def test_nphi_101_convergence_call_avoids_duplicate_nphi_typeerror(self) -> None:
        rows = vnp.load_rows(ROOT / "app" / "backend" / "XGStels.db")
        stratified, _ = vnp.select_100_rows(rows)
        mini_sample = stratified[:2]

        recorded_calls: list[dict] = []

        class FakeStel:
            def __init__(self, row: dict, nphi_val: int) -> None:
                self.axis_length = float(row["axis_length"])
                self.iota = float(row["iota"]) + (1e-6 if nphi_val == 101 else 0.0)
                self.elongation = [float(row["max_elongation"])]
                self.L_grad_B = [float(row["min_L_grad_B"])]
                self.R0 = [float(row["min_R0"])]
                self.r_singularity = float(row["r_singularity"])
                self.L_grad_grad_B = [float(row["L_grad_grad_B"])]
                self.B20_variation = float(row["B20_variation"])
                self.beta = float(row["beta"])
                self.DMerc_times_r2 = float(row["DMerc_times_r2"])

            def get_boundary(self, r: float):
                return ([1.0, 1.0 + r], [0.0, r])

        row_by_etabar = {float(r["etabar"]): r for r in mini_sample}

        def fake_near_axis(
            *,
            rc,
            zs,
            nfp,
            etabar,
            B2c,
            p2,
            I2,
            B0,
            nphi,
            order,
        ):
            recorded_calls.append({"nphi": nphi, "order": order, "nfp": nfp})
            return FakeStel(row_by_etabar[float(etabar)], nphi)

        fake_dev = types.SimpleNamespace(platform="cpu")
        fake_jax = types.ModuleType("jax")
        fake_jax.__version__ = "0.0-stub"
        fake_jax.devices = lambda platform=None: [fake_dev]
        fake_jax.config = types.SimpleNamespace(jax_enable_x64=True)

        fake_np = types.ModuleType("numpy")
        fake_np.max = max
        fake_np.min = min
        fake_np.isfinite = lambda arr: [math.isfinite(x) for x in arr]
        fake_np.all = all

        fake_nearax = types.ModuleType("nearax")
        fake_nearax_mod = types.ModuleType("nearax.near_axis")
        fake_nearax_mod.near_axis = fake_near_axis
        fake_nearax.near_axis = fake_nearax_mod

        patched_modules = {
            "jax": fake_jax,
            "numpy": fake_np,
            "nearax": fake_nearax,
            "nearax.near_axis": fake_nearax_mod,
        }
        with mock.patch.dict(sys.modules, patched_modules):
            report = vnp.evaluate_with_nearax(mini_sample, nphi=71)

        self.assertEqual(len(report["rows"]), 2)
        for entry, row in zip(report["rows"], mini_sample):
            self.assertNotIn("nphi_101_error", entry)
            self.assertIn("nphi_101_iota", entry)
            self.assertAlmostEqual(entry["nphi_101_iota"], float(row["iota"]) + 1e-6, places=12)

        nphi_101_calls = [c for c in recorded_calls if c["nphi"] == 101 and c["order"] == "r2"]
        self.assertEqual(len(nphi_101_calls), 2)


if __name__ == "__main__":
    unittest.main()
