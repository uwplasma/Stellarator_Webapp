#!/usr/bin/env python3
"""Compile app/backend/XGStels.db into compact static binary columns."""

from __future__ import annotations

import argparse
import array
import datetime as dt
import gzip
import hashlib
import json
import math
import random
import sqlite3
import sys
from pathlib import Path
from typing import Any

EXPECTED_DB_SHA256 = "c4eebba8bcf4f7224c5d8f6893f6714e0d8792248718f62cef1b6992480cdb5a"
EXPECTED_ROW_COUNT = 245028
EXPECTED_NFP_COUNTS = {1: 132, 2: 10644, 3: 165571, 4: 65608, 5: 3041, 6: 32}
PREVIEW_SEED = 20261228
NAN_SENTINEL = -32768
INT16_STEPS = 65534.0
MAX_RAW_BIN_BYTES = 15_000_000
MAX_PREVIEW_GZIP_BYTES = 200_000
MAX_F32_REL_ERR = 6e-8
MAX_I16_REL_ERR = 2.5e-4

COLUMN_SPECS: list[dict[str, Any]] = [
    {"name": "nfp", "dtype": "u8", "tier": 1, "unit": "1"},
    {"name": "iota", "dtype": "f32", "tier": 1, "unit": "1", "signed": True},
    {"name": "beta", "dtype": "i16_log10", "tier": 1, "unit": "1"},
    {"name": "r_singularity", "dtype": "i16_linear", "tier": 1, "unit": "m"},
    {"name": "max_elongation", "dtype": "i16_linear", "tier": 1, "unit": "1"},
    {"name": "B20_variation", "dtype": "i16_linear", "tier": 1, "unit": "T"},
    {"name": "DMerc_times_r2", "dtype": "i16_log10", "tier": 1, "unit": "1"},
    {"name": "min_L_grad_B", "dtype": "i16_linear", "tier": 1, "unit": "m"},
    {"name": "rc1", "dtype": "f32", "tier": 2, "unit": "m"},
    {"name": "rc2", "dtype": "f32", "tier": 2, "unit": "m"},
    {"name": "rc3", "dtype": "f32", "tier": 2, "unit": "m"},
    {"name": "zs1", "dtype": "f32", "tier": 2, "unit": "m"},
    {"name": "zs2", "dtype": "f32", "tier": 2, "unit": "m"},
    {"name": "zs3", "dtype": "f32", "tier": 2, "unit": "m"},
    {"name": "etabar", "dtype": "f32", "tier": 2, "unit": "1/m"},
    {"name": "B2c", "dtype": "f32", "tier": 2, "unit": "T/m^2"},
    {"name": "p2", "dtype": "f32", "tier": 2, "unit": "Pa/m^2"},
    {"name": "axis_length", "dtype": "i16_linear", "tier": 3, "unit": "m"},
    {"name": "min_R0", "dtype": "i16_linear", "tier": 3, "unit": "m"},
    {"name": "L_grad_grad_B", "dtype": "i16_linear", "tier": 3, "unit": "m"},
]

PREVIEW_COLUMNS = [
    "nfp",
    "iota",
    "beta",
    "r_singularity",
    "max_elongation",
    "B20_variation",
    "DMerc_times_r2",
    "min_L_grad_B",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def round_sig(value: float, digits: int = 5) -> float:
    if value == 0.0:
        return 0.0
    return float(f"{value:.{digits}g}")


def to_little_endian_bytes(arr: array.array) -> bytes:
    if sys.byteorder != "little" and arr.itemsize > 1:
        copy = array.array(arr.typecode, arr)
        copy.byteswap()
        return copy.tobytes()
    return arr.tobytes()


def encode_column(spec: dict[str, Any], values: list[float | int]) -> tuple[bytes, dict[str, Any]]:
    name = spec["name"]
    dtype = spec["dtype"]
    n = len(values)

    for v in values:
        if v is None or not math.isfinite(float(v)):
            raise ValueError(f"Non-finite value in column {name}")

    if dtype == "u8":
        arr = array.array("B", (int(v) for v in values))
        raw = to_little_endian_bytes(arr)
        meta: dict[str, Any] = {
            "file": f"{name}.u8.bin",
            "dtype": "u8",
            "tier": spec["tier"],
            "unit": spec["unit"],
            "min": int(min(values)),
            "max": int(max(values)),
            "null_count": 0,
            "raw_bytes": len(raw),
            "max_rel_err": 0.0,
            "sha256": sha256_bytes(raw),
        }
        return raw, meta

    fvals = [float(v) for v in values]
    vmin = min(fvals)
    vmax = max(fvals)

    if dtype == "f32":
        arr = array.array("f", fvals)
        max_rel = 0.0
        for orig, dec in zip(fvals, arr):
            denom = max(abs(orig), 1e-30)
            rel = abs(dec - orig) / denom
            if rel > max_rel:
                max_rel = rel
        if max_rel > MAX_F32_REL_ERR:
            raise ValueError(f"Float32 error {max_rel:.3e} exceeded bound for {name}")
        raw = to_little_endian_bytes(arr)
        meta = {
            "file": f"{name}.f32.bin",
            "dtype": "f32",
            "tier": spec["tier"],
            "unit": spec["unit"],
            "min": vmin,
            "max": vmax,
            "null_count": 0,
            "raw_bytes": len(raw),
            "max_rel_err": max_rel,
            "sha256": sha256_bytes(raw),
        }
        if spec.get("signed"):
            meta["signed"] = True
            meta["abs_min"] = min(abs(v) for v in fvals)
            meta["abs_max"] = max(abs(v) for v in fvals)
            meta["neg_count"] = sum(1 for v in fvals if v < 0.0)
            meta["pos_count"] = sum(1 for v in fvals if v > 0.0)
        return raw, meta

    if dtype == "i16_linear":
        span = vmax - vmin
        if span <= 0.0:
            raise ValueError(f"Zero span for {name}")
        inv_span = INT16_STEPS / span
        arr = array.array("h", [0] * n)
        max_rel = 0.0
        max_abs = 0.0
        for i, orig in enumerate(fvals):
            q = int(round((orig - vmin) * inv_span)) - 32767
            if q < -32767:
                q = -32767
            elif q > 32767:
                q = 32767
            arr[i] = q
            dec = vmin + ((q + 32767) / INT16_STEPS) * span
            err = abs(dec - orig)
            if err > max_abs:
                max_abs = err
            rel = err / max(abs(orig), 1e-30)
            if rel > max_rel:
                max_rel = rel
        if max_rel > MAX_I16_REL_ERR:
            raise ValueError(f"Int16 linear error {max_rel:.3e} exceeded bound for {name}")
        raw = to_little_endian_bytes(arr)
        meta = {
            "file": f"{name}.i16.bin",
            "dtype": "i16_linear",
            "tier": spec["tier"],
            "unit": spec["unit"],
            "min": vmin,
            "max": vmax,
            "nan_sentinel": NAN_SENTINEL,
            "null_count": 0,
            "raw_bytes": len(raw),
            "max_abs_err": max_abs,
            "max_rel_err": max_rel,
            "sha256": sha256_bytes(raw),
        }
        return raw, meta

    if dtype == "i16_log10":
        if vmin <= 0.0:
            raise ValueError(f"Non-positive value in log10 column {name}: {vmin}")
        log_min = math.log10(vmin)
        log_max = math.log10(vmax)
        log_span = log_max - log_min
        inv_span = INT16_STEPS / log_span
        arr = array.array("h", [0] * n)
        max_rel = 0.0
        for i, orig in enumerate(fvals):
            q = int(round((math.log10(orig) - log_min) * inv_span)) - 32767
            if q < -32767:
                q = -32767
            elif q > 32767:
                q = 32767
            arr[i] = q
            dec = 10.0 ** (log_min + ((q + 32767) / INT16_STEPS) * log_span)
            rel = abs(dec - orig) / orig
            if rel > max_rel:
                max_rel = rel
        if max_rel > MAX_I16_REL_ERR:
            raise ValueError(f"Int16 log10 error {max_rel:.3e} exceeded bound for {name}")
        raw = to_little_endian_bytes(arr)
        meta = {
            "file": f"{name}.i16.bin",
            "dtype": "i16_log10",
            "tier": spec["tier"],
            "unit": spec["unit"],
            "min": vmin,
            "max": vmax,
            "log10_min": log_min,
            "log10_max": log_max,
            "nan_sentinel": NAN_SENTINEL,
            "null_count": 0,
            "raw_bytes": len(raw),
            "max_rel_err": max_rel,
            "sha256": sha256_bytes(raw),
        }
        return raw, meta

    raise ValueError(f"Unsupported dtype: {dtype}")


def build_stratified_preview(
    nfp_vals: list[int],
    columns_data: dict[str, list[float | int]],
) -> dict[str, Any]:
    rng = random.Random(PREVIEW_SEED)
    by_nfp: dict[int, list[int]] = {k: [] for k in range(1, 7)}
    for idx, nfp in enumerate(nfp_vals):
        by_nfp[int(nfp)].append(idx)

    selected_indices: list[int] = []
    sample_counts: dict[str, int] = {}
    for nfp in range(1, 7):
        indices = by_nfp[nfp]
        if len(indices) <= 1500:
            picked = list(indices)
        else:
            picked = sorted(rng.sample(indices, 1500))
        sample_counts[str(nfp)] = len(picked)
        selected_indices.extend(picked)

    selected_indices.sort()

    preview_cols: dict[str, list[Any]] = {
        "id": [i + 1 for i in selected_indices],
    }
    for col in PREVIEW_COLUMNS:
        vals = columns_data[col]
        if col == "nfp":
            preview_cols[col] = [int(vals[i]) for i in selected_indices]
        else:
            preview_cols[col] = [round_sig(float(vals[i]), 5) for i in selected_indices]

    return {
        "schema_version": 1,
        "catalog_id": "xgstels-v1",
        "sampled": True,
        "seed": PREVIEW_SEED,
        "total_rows": len(nfp_vals),
        "sample_rows": len(selected_indices),
        "nfp_sample_counts": sample_counts,
        "columns": preview_cols,
    }


def compile_catalog(
    db_path: Path,
    out_dir: Path,
    allow_new_db: bool = False,
) -> dict[str, Any]:
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")

    db_sha = sha256_file(db_path)
    if not allow_new_db and db_sha != EXPECTED_DB_SHA256:
        raise ValueError(
            f"Database SHA-256 mismatch: expected {EXPECTED_DB_SHA256}, got {db_sha}"
        )

    col_names = ["id"] + [spec["name"] for spec in COLUMN_SPECS]
    sql = "SELECT " + ", ".join(col_names) + " FROM XGStels ORDER BY id ASC"

    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(sql).fetchall()
    finally:
        conn.close()

    row_count = len(rows)
    if not allow_new_db and row_count != EXPECTED_ROW_COUNT:
        raise ValueError(f"Expected {EXPECTED_ROW_COUNT} rows, got {row_count}")

    ids = [int(r[0]) for r in rows]
    if ids[0] != 1 or ids[-1] != row_count or len(set(ids)) != row_count:
        raise ValueError("Row IDs are not contiguous 1..N")

    columns_data: dict[str, list[Any]] = {}
    for pos, spec in enumerate(COLUMN_SPECS, start=1):
        columns_data[spec["name"]] = [r[pos] for r in rows]

    nfp_vals = [int(v) for v in columns_data["nfp"]]
    nfp_counts = {k: 0 for k in range(1, 7)}
    for v in nfp_vals:
        if v not in nfp_counts:
            raise ValueError(f"Unexpected nfp value: {v}")
        nfp_counts[v] += 1

    if not allow_new_db and nfp_counts != EXPECTED_NFP_COUNTS:
        raise ValueError(
            f"nfp distribution mismatch: expected {EXPECTED_NFP_COUNTS}, got {nfp_counts}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    col_meta: dict[str, Any] = {}
    total_bin_bytes = 0
    tier_bytes = {1: 0, 2: 0, 3: 0}

    for spec in COLUMN_SPECS:
        name = spec["name"]
        raw, meta = encode_column(spec, columns_data[name])
        out_path = out_dir / meta["file"]
        out_path.write_bytes(raw)
        col_meta[name] = meta
        total_bin_bytes += len(raw)
        tier_bytes[spec["tier"]] += len(raw)

    if total_bin_bytes >= MAX_RAW_BIN_BYTES:
        raise ValueError(
            f"Raw binary total {total_bin_bytes} exceeds limit {MAX_RAW_BIN_BYTES}"
        )

    preview_obj = build_stratified_preview(nfp_vals, columns_data)
    preview_bytes = json.dumps(preview_obj, separators=(",", ":")).encode("utf-8")
    preview_gz_bytes = gzip.compress(preview_bytes, compresslevel=6)
    if len(preview_gz_bytes) >= MAX_PREVIEW_GZIP_BYTES:
        raise ValueError(
            f"Preview gzip size {len(preview_gz_bytes)} exceeds {MAX_PREVIEW_GZIP_BYTES}"
        )
    preview_path = out_dir / "scatter_preview.json"
    preview_path.write_bytes(preview_bytes)

    meta_obj = {
        "schema_version": 1,
        "catalog_id": "xgstels-v1",
        "title": "XGStels Near-Axis Quasisymmetric Stellarator Database",
        "source_db": db_path.name,
        "source_sha256": db_sha,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "row_count": row_count,
        "id_mode": "contiguous_1_based",
        "endianness": "little",
        "nfp_counts": {str(k): v for k, v in nfp_counts.items()},
        "preview_file": "scatter_preview.json",
        "preview_count": preview_obj["sample_rows"],
        "preview_raw_bytes": len(preview_bytes),
        "preview_gzip_bytes": len(preview_gz_bytes),
        "preview_sha256": sha256_bytes(preview_bytes),
        "total_bin_raw_bytes": total_bin_bytes,
        "tier_raw_bytes": {str(k): v for k, v in tier_bytes.items()},
        "parquet_release_url": (
            "https://github.com/uwplasma/Stellarator_Webapp/releases/download/"
            "data-xgstels-v1/xgstels-v1.parquet"
        ),
        "columns": col_meta,
    }

    meta_path = out_dir / "catalog.meta.json"
    meta_path.write_text(json.dumps(meta_obj, indent=2) + "\n", encoding="utf-8")
    return meta_obj



def catalog_is_complete(out_dir: Path) -> bool:
    meta_path = out_dir / "catalog.meta.json"
    preview_path = out_dir / "scatter_preview.json"
    if not (meta_path.is_file() and preview_path.is_file()):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cols = meta.get("columns", {})
        if not cols:
            return False
        for col in cols.values():
            bin_path = out_dir / col["file"]
            if not bin_path.is_file() or bin_path.stat().st_size != int(col["raw_bytes"]):
                return False
    except Exception:
        return False
    return True

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compile XGStels SQLite database into static typed-array binary columns."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("app/backend/XGStels.db"),
        help="Path to XGStels.db",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("public/data/xgstels-v1"),
        help="Output directory for binary columns and metadata",
    )
    parser.add_argument(
        "--ensure",
        action="store_true",
        help="Only rebuild if any catalog column or preview artifact is missing",
    )
    parser.add_argument(
        "--allow-new-db",
        action="store_true",
        help="Bypass pinned XGStels.db SHA-256 and row-count checks",
    )
    args = parser.parse_args()
    if args.ensure and catalog_is_complete(args.out_dir):
        print(f"Catalog already complete in {args.out_dir}")
        return 0

    meta = compile_catalog(args.db, args.out_dir, allow_new_db=args.allow_new_db)
    print(
        f"Compiled {meta['row_count']} rows -> {args.out_dir} "
        f"(bins={meta['total_bin_raw_bytes']:,} B, "
        f"preview_gz={meta['preview_gzip_bytes']:,} B)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
