#!/usr/bin/env python3
"""Compile app/backend/XGStels.db into compact static binary columns and row chunks."""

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
import struct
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
ROWS_PER_CHUNK = 1000
MAX_CHUNK_BYTES = 100_000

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

CHUNK_F32_COLUMNS = [
    "iota",
    "rc1",
    "rc2",
    "rc3",
    "zs1",
    "zs2",
    "zs3",
    "etabar",
    "B2c",
    "p2",
]

CHUNK_I16_COLUMNS = [
    "beta",
    "r_singularity",
    "max_elongation",
    "B20_variation",
    "DMerc_times_r2",
    "min_L_grad_B",
    "axis_length",
    "min_R0",
    "L_grad_grad_B",
]

ROW_RECORD_STRUCT = struct.Struct("<10f9hBB")
ROW_STRIDE_BYTES = ROW_RECORD_STRUCT.size  # 60 bytes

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


def encode_column(
    spec: dict[str, Any], values: list[float | int]
) -> tuple[bytes, dict[str, Any], array.array]:
    name = spec["name"]
    dtype = spec["dtype"]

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
        return raw, meta, arr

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
            meta["pos_count"] = sum(1 for v in fvals if v >= 0.0)
        return raw, meta, arr

    if dtype == "i16_linear":
        span = vmax - vmin
        if span <= 0.0:
            raise ValueError(f"Zero span in linear int16 column {name}")
        qvals = array.array("h")
        max_rel = 0.0
        for v in fvals:
            q = int(round(((v - vmin) / span) * INT16_STEPS)) - 32767
            q = max(-32767, min(32767, q))
            qvals.append(q)
            dec = vmin + ((q + 32767) / INT16_STEPS) * span
            rel = abs(dec - v) / max(abs(v), 1e-30)
            if rel > max_rel:
                max_rel = rel
        if max_rel > MAX_I16_REL_ERR:
            raise ValueError(f"Int16 linear error {max_rel:.3e} exceeded bound for {name}")
        raw = to_little_endian_bytes(qvals)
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
            "max_rel_err": max_rel,
            "sha256": sha256_bytes(raw),
        }
        return raw, meta, qvals

    if dtype == "i16_log10":
        if vmin <= 0.0:
            raise ValueError(f"Non-positive value {vmin} in log10 column {name}")
        lmin = math.log10(vmin)
        lmax = math.log10(vmax)
        lspan = lmax - lmin
        qvals = array.array("h")
        max_rel = 0.0
        for v in fvals:
            lv = math.log10(v)
            q = int(round(((lv - lmin) / lspan) * INT16_STEPS)) - 32767
            q = max(-32767, min(32767, q))
            qvals.append(q)
            dec = 10.0 ** (lmin + ((q + 32767) / INT16_STEPS) * lspan)
            rel = abs(dec - v) / max(abs(v), 1e-30)
            if rel > max_rel:
                max_rel = rel
        if max_rel > MAX_I16_REL_ERR:
            raise ValueError(f"Int16 log10 error {max_rel:.3e} exceeded bound for {name}")
        raw = to_little_endian_bytes(qvals)
        meta = {
            "file": f"{name}.i16.bin",
            "dtype": "i16_log10",
            "tier": spec["tier"],
            "unit": spec["unit"],
            "min": vmin,
            "max": vmax,
            "log10_min": lmin,
            "log10_max": lmax,
            "nan_sentinel": NAN_SENTINEL,
            "null_count": 0,
            "raw_bytes": len(raw),
            "max_rel_err": max_rel,
            "sha256": sha256_bytes(raw),
        }
        return raw, meta, qvals

    raise ValueError(f"Unsupported dtype: {dtype}")


def build_stratified_preview(
    nfp_vals: list[int], columns: dict[str, list[Any]]
) -> dict[str, Any]:
    """Build deterministic preview preserving all nfp=1 and nfp=6 rows and balanced nfp=2..5."""
    rng = random.Random(PREVIEW_SEED)
    by_nfp: dict[int, list[int]] = {k: [] for k in range(1, 7)}
    for idx, nfp in enumerate(nfp_vals):
        by_nfp[nfp].append(idx)

    quotas = {1: len(by_nfp[1]), 2: 1200, 3: 2400, 4: 1600, 5: 800, 6: len(by_nfp[6])}
    selected: list[int] = []
    nfp_sample_counts: dict[str, int] = {}

    for k in range(1, 7):
        pool = by_nfp[k]
        quota = min(quotas[k], len(pool))
        if quota == len(pool):
            chosen = list(pool)
        else:
            neg = [i for i in pool if float(columns["iota"][i]) < 0.0]
            pos = [i for i in pool if float(columns["iota"][i]) >= 0.0]
            neg_q = round(quota * (len(neg) / len(pool)))
            pos_q = quota - neg_q
            chosen = rng.sample(neg, min(neg_q, len(neg))) + rng.sample(pos, min(pos_q, len(pos)))
            chosen.sort()
        selected.extend(chosen)
        nfp_sample_counts[str(k)] = len(chosen)

    selected.sort()
    preview_cols: dict[str, list[Any]] = {"id": [i + 1 for i in selected]}
    for col_name in PREVIEW_COLUMNS:
        vals = columns[col_name]
        if col_name == "nfp":
            preview_cols[col_name] = [int(vals[i]) for i in selected]
        else:
            preview_cols[col_name] = [round_sig(float(vals[i]), 5) for i in selected]

    return {
        "schema_version": 1,
        "catalog_id": "xgstels-v1",
        "sampled": True,
        "seed": PREVIEW_SEED,
        "total_rows": len(nfp_vals),
        "sample_rows": len(selected),
        "nfp_sample_counts": nfp_sample_counts,
        "columns": preview_cols,
    }


def write_row_chunks(
    out_dir: Path, row_count: int, encoded_arrays: dict[str, array.array]
) -> dict[str, Any]:
    """Write 1,000-row binary chunks (60 bytes/row) for fast single-configuration fetches."""
    chunks_dir = out_dir / "rows"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for stale in chunks_dir.glob("chunk_*.bin"):
        stale.unlink()

    f32_arrs = [encoded_arrays[name] for name in CHUNK_F32_COLUMNS]
    i16_arrs = [encoded_arrays[name] for name in CHUNK_I16_COLUMNS]
    nfp_arr = encoded_arrays["nfp"]

    chunk_count = (row_count + ROWS_PER_CHUNK - 1) // ROWS_PER_CHUNK
    total_bytes = 0

    for cidx in range(chunk_count):
        lo = cidx * ROWS_PER_CHUNK
        hi = min(row_count, lo + ROWS_PER_CHUNK)
        buf = bytearray((hi - lo) * ROW_STRIDE_BYTES)
        off = 0
        for i in range(lo, hi):
            ROW_RECORD_STRUCT.pack_into(
                buf,
                off,
                f32_arrs[0][i],
                f32_arrs[1][i],
                f32_arrs[2][i],
                f32_arrs[3][i],
                f32_arrs[4][i],
                f32_arrs[5][i],
                f32_arrs[6][i],
                f32_arrs[7][i],
                f32_arrs[8][i],
                f32_arrs[9][i],
                i16_arrs[0][i],
                i16_arrs[1][i],
                i16_arrs[2][i],
                i16_arrs[3][i],
                i16_arrs[4][i],
                i16_arrs[5][i],
                i16_arrs[6][i],
                i16_arrs[7][i],
                i16_arrs[8][i],
                nfp_arr[i],
                0,
            )
            off += ROW_STRIDE_BYTES

        if len(buf) > MAX_CHUNK_BYTES:
            raise ValueError(f"Chunk {cidx} size {len(buf)} exceeds {MAX_CHUNK_BYTES}")
        chunk_path = chunks_dir / f"chunk_{cidx:03d}.bin"
        chunk_path.write_bytes(buf)
        total_bytes += len(buf)

    return {
        "dir": "rows",
        "rows_per_chunk": ROWS_PER_CHUNK,
        "chunk_count": chunk_count,
        "row_stride_bytes": ROW_STRIDE_BYTES,
        "total_bytes": total_bytes,
        "f32_columns": list(CHUNK_F32_COLUMNS),
        "i16_columns": list(CHUNK_I16_COLUMNS),
    }


def compile_catalog(db_path: Path, out_dir: Path, allow_new_db: bool = False) -> dict[str, Any]:
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite catalog not found: {db_path}")

    db_sha = sha256_file(db_path)
    if not allow_new_db and db_sha != EXPECTED_DB_SHA256:
        raise ValueError(
            f"XGStels.db SHA-256 mismatch: expected {EXPECTED_DB_SHA256}, got {db_sha}. "
            "Pass --allow-new-db only for an intentional catalog version bump."
        )

    col_names = [spec["name"] for spec in COLUMN_SPECS]
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT id, " + ", ".join(col_names) + " FROM XGStels ORDER BY id ASC"
        ).fetchall()
    finally:
        conn.close()

    row_count = len(rows)
    if not allow_new_db and row_count != EXPECTED_ROW_COUNT:
        raise ValueError(f"Expected {EXPECTED_ROW_COUNT} rows, found {row_count}")

    for idx, row in enumerate(rows):
        if int(row[0]) != idx + 1:
            raise ValueError(
                f"Expected contiguous 1-based IDs, found id={row[0]} at index {idx}"
            )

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
    encoded_arrays: dict[str, array.array] = {}
    total_bin_bytes = 0
    tier_bytes = {1: 0, 2: 0, 3: 0}

    for spec in COLUMN_SPECS:
        name = spec["name"]
        raw, meta, arr = encode_column(spec, columns_data[name])
        out_path = out_dir / meta["file"]
        out_path.write_bytes(raw)
        col_meta[name] = meta
        encoded_arrays[name] = arr
        total_bin_bytes += len(raw)
        tier_bytes[spec["tier"]] += len(raw)

    if total_bin_bytes >= MAX_RAW_BIN_BYTES:
        raise ValueError(
            f"Raw binary total {total_bin_bytes} exceeds limit {MAX_RAW_BIN_BYTES}"
        )

    row_chunks_meta = write_row_chunks(out_dir, row_count, encoded_arrays)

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
        "schema_version": 2,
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
        "row_chunks": row_chunks_meta,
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
        rc = meta.get("row_chunks")
        if not rc:
            return False
        chunk_dir = out_dir / rc["dir"]
        chunk_count = int(rc["chunk_count"])
        rows_per_chunk = int(rc["rows_per_chunk"])
        stride = int(rc["row_stride_bytes"])
        row_count = int(meta["row_count"])
        for cidx in range(chunk_count):
            cpath = chunk_dir / f"chunk_{cidx:03d}.bin"
            lo = cidx * rows_per_chunk
            hi = min(row_count, lo + rows_per_chunk)
            expected_size = (hi - lo) * stride
            if not cpath.is_file() or cpath.stat().st_size != expected_size:
                return False
    except Exception:
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compile XGStels SQLite database into static typed-array binary columns and row chunks."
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
        help="Only rebuild if any catalog column, preview, or row chunk artifact is missing",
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
    rc_info = meta["row_chunks"]
    print(
        "Compiled %d rows -> %s (bins=%s B, chunks=%d x <=60 KB, preview_gz=%s B)"
        % (
            meta["row_count"],
            args.out_dir,
            format(meta["total_bin_raw_bytes"], ","),
            rc_info["chunk_count"],
            format(meta["preview_gzip_bytes"], ","),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
