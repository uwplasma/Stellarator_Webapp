#!/usr/bin/env python3
"""Unit tests for the 100-row NEARAX parity harness dry-run, golden-20 selector, and schema."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_nearax_parity as vnp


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

        # Determinism check
        self.assertEqual([int(r["id"]) for r in golden], [int(r["id"]) for r in vnp.select_golden_20(sample, target=20)])

    def test_golden_fixture_schema_if_present(self) -> None:
        golden = ROOT / "tests" / "fixtures" / "nearax_golden_v1.json"
        if golden.is_file():
            vnp.validate_golden_fixture(golden)


if __name__ == "__main__":
    unittest.main()
