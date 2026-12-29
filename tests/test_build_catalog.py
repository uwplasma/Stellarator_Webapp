#!/usr/bin/env python3
"""Verify compiled binary catalog against app/backend/XGStels.db."""

from __future__ import annotations

import array
import gzip
import hashlib
import json
import math
import sqlite3
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "app" / "backend" / "XGStels.db"
OUT_DIR = ROOT / "public" / "data" / "xgstels-v1"

EXPECTED_ROW_COUNT = 245028
EXPECTED_NFP_COUNTS = {"1": 132, "2": 10644, "3": 165571, "4": 65608, "5": 3041, "6": 32}
MAX_F32_REL_ERR = 6e-8
MAX_I16_REL_ERR = 2.5e-4
MAX_RAW_BIN_BYTES = 15_000_000
MAX_PREVIEW_GZIP_BYTES = 200_000


def decode_column(raw: bytes, col_meta: dict) -> list[float]:
    dtype = col_meta["dtype"]
    if dtype == "u8":
        arr = array.array("B")
        arr.frombytes(raw)
        return [float(v) for v in arr]
    if dtype == "f32":
        arr = array.array("f")
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
        return [float(v) for v in arr]
    if dtype in ("i16_linear", "i16_log10"):
        arr = array.array("h")
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
        sentinel = col_meta["nan_sentinel"]
        if dtype == "i16_linear":
            vmin = col_meta["min"]
            span = col_meta["max"] - vmin
            return [
                math.nan if q == sentinel else vmin + ((q + 32767) / 65534.0) * span
                for q in arr
            ]
        lmin = col_meta["log10_min"]
        lspan = col_meta["log10_max"] - lmin
        return [
            math.nan if q == sentinel else 10.0 ** (lmin + ((q + 32767) / 65534.0) * lspan)
            for q in arr
        ]
    raise AssertionError(f"Unknown dtype: {dtype}")


class TestBuildCatalog(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        meta_path = OUT_DIR / "catalog.meta.json"
        if not meta_path.is_file():
            sys.path.insert(0, str(ROOT / "scripts"))
            import build_catalog

            build_catalog.compile_catalog(DB_PATH, OUT_DIR)
        cls.meta = json.loads(meta_path.read_text(encoding="utf-8"))

    def test_metadata_row_and_nfp_counts(self) -> None:
        self.assertEqual(self.meta["row_count"], EXPECTED_ROW_COUNT)
        self.assertEqual(self.meta["id_mode"], "contiguous_1_based")
        self.assertEqual(self.meta["nfp_counts"], EXPECTED_NFP_COUNTS)
        self.assertEqual(sum(self.meta["nfp_counts"].values()), EXPECTED_ROW_COUNT)
        self.assertEqual(len(self.meta["columns"]), 20)

    def test_byte_budgets_and_checksums(self) -> None:
        total_raw = 0
        for name, cmeta in self.meta["columns"].items():
            fpath = OUT_DIR / cmeta["file"]
            self.assertTrue(fpath.is_file(), f"Missing binary file for {name}")
            raw = fpath.read_bytes()
            self.assertEqual(len(raw), cmeta["raw_bytes"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), cmeta["sha256"])
            total_raw += len(raw)

        self.assertEqual(total_raw, self.meta["total_bin_raw_bytes"])
        self.assertLess(total_raw, MAX_RAW_BIN_BYTES)

        preview_path = OUT_DIR / self.meta["preview_file"]
        preview_raw = preview_path.read_bytes()
        self.assertEqual(hashlib.sha256(preview_raw).hexdigest(), self.meta["preview_sha256"])
        preview_gz = gzip.compress(preview_raw, compresslevel=6)
        self.assertLess(len(preview_gz), MAX_PREVIEW_GZIP_BYTES)

    def test_preview_contains_all_rare_nfp_classes(self) -> None:
        preview = json.loads((OUT_DIR / self.meta["preview_file"]).read_text(encoding="utf-8"))
        self.assertTrue(preview["sampled"])
        self.assertEqual(preview["total_rows"], EXPECTED_ROW_COUNT)
        self.assertEqual(preview["sample_rows"], 6164)
        self.assertEqual(preview["nfp_sample_counts"]["1"], 132)
        self.assertEqual(preview["nfp_sample_counts"]["6"], 32)
        self.assertEqual(len(preview["columns"]["id"]), 6164)
        self.assertTrue(any(v < 0 for v in preview["columns"]["iota"]))
        self.assertTrue(any(v > 0 for v in preview["columns"]["iota"]))

    def test_exact_roundtrip_and_signed_iota_against_sqlite(self) -> None:
        col_names = list(self.meta["columns"].keys())
        conn = sqlite3.connect(str(DB_PATH))
        try:
            rows = conn.execute(
                "SELECT " + ", ".join(col_names) + " FROM XGStels ORDER BY id ASC"
            ).fetchall()
        finally:
            conn.close()

        self.assertEqual(len(rows), EXPECTED_ROW_COUNT)

        for col_idx, name in enumerate(col_names):
            cmeta = self.meta["columns"][name]
            raw = (OUT_DIR / cmeta["file"]).read_bytes()
            decoded = decode_column(raw, cmeta)
            self.assertEqual(len(decoded), EXPECTED_ROW_COUNT)

            max_rel = 0.0
            for r_idx, dec in enumerate(decoded):
                self.assertTrue(math.isfinite(dec), f"Non-finite decoded value in {name}[{r_idx}]")
                orig = float(rows[r_idx][col_idx])
                denom = max(abs(orig), 1e-30)
                rel = abs(dec - orig) / denom
                if rel > max_rel:
                    max_rel = rel

            if cmeta["dtype"] == "u8":
                self.assertEqual(max_rel, 0.0)
            elif cmeta["dtype"] == "f32":
                self.assertLessEqual(max_rel, MAX_F32_REL_ERR, f"f32 rel err too high for {name}")
            else:
                self.assertLessEqual(max_rel, MAX_I16_REL_ERR, f"i16 rel err too high for {name}")

            if name == "iota":
                neg_count = sum(1 for v in decoded if v < 0.0)
                pos_count = sum(1 for v in decoded if v > 0.0)
                self.assertEqual(neg_count, 164168)
                self.assertEqual(pos_count, 80860)



    def test_row_chunks_complete_and_bounded(self) -> None:
        rc = self.meta.get("row_chunks")
        self.assertIsNotNone(rc, "Missing row_chunks metadata")
        chunk_dir = OUT_DIR / rc["dir"]
        self.assertEqual(rc["rows_per_chunk"], 1000)
        self.assertEqual(rc["row_stride_bytes"], 60)
        self.assertEqual(rc["chunk_count"], 246)
        total = 0
        for cidx in range(rc["chunk_count"]):
            cpath = chunk_dir / f"chunk_{cidx:03d}.bin"
            self.assertTrue(cpath.is_file(), f"Missing chunk {cpath.name}")
            sz = cpath.stat().st_size
            self.assertLessEqual(sz, 60_000)
            total += sz
        self.assertEqual(total, rc["total_bytes"])
        self.assertEqual(total, EXPECTED_ROW_COUNT * 60)

        sys.path.insert(0, str(ROOT / "scripts"))
        import build_catalog

        self.assertTrue(build_catalog.catalog_is_complete(OUT_DIR))


if __name__ == "__main__":
    unittest.main()
