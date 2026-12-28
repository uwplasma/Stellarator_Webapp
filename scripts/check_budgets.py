#!/usr/bin/env python3
"""Enforce static site and catalog byte budgets."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

MAX_DIST_BYTES = 100_000_000
MAX_CATALOG_BIN_BYTES = 15_000_000
MAX_PREVIEW_GZIP_BYTES = 200_000
MAX_LANDING_GZIP_BYTES = 500_000


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify static build byte budgets.")
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--catalog", type=Path, default=Path("dist/data/xgstels-v1"))
    args = parser.parse_args()

    if not args.dist.is_dir():
        print(f"Missing dist directory: {args.dist}", file=sys.stderr)
        return 1

    total_dist = dir_size(args.dist)
    meta_path = args.catalog / "catalog.meta.json"
    if not meta_path.is_file():
        print(f"Missing catalog metadata: {meta_path}", file=sys.stderr)
        return 1

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bin_bytes = sum(p.stat().st_size for p in args.catalog.glob("*.bin"))
    preview_raw = (args.catalog / meta["preview_file"]).read_bytes()
    preview_gz = len(gzip.compress(preview_raw, compresslevel=6))

    index_html = args.dist / "index.html"
    if not index_html.is_file():
        print(f"Missing landing page: {index_html}", file=sys.stderr)
        return 1
    landing_gz = len(gzip.compress(index_html.read_bytes(), compresslevel=6))
    for css in (args.dist / "_astro").glob("*.css") if (args.dist / "_astro").is_dir() else []:
        landing_gz += len(gzip.compress(css.read_bytes(), compresslevel=6))

    print(f"dist total raw:     {total_dist:,} B (limit {MAX_DIST_BYTES:,} B)")
    print(f"catalog bins raw:   {bin_bytes:,} B (limit {MAX_CATALOG_BIN_BYTES:,} B)")
    print(f"preview gzip-6:     {preview_gz:,} B (limit {MAX_PREVIEW_GZIP_BYTES:,} B)")
    print(f"landing html+css gz:{landing_gz:,} B (limit {MAX_LANDING_GZIP_BYTES:,} B)")

    ok = True
    if total_dist >= MAX_DIST_BYTES:
        print("FAIL: dist exceeds 100 MB budget", file=sys.stderr)
        ok = False
    if bin_bytes >= MAX_CATALOG_BIN_BYTES:
        print("FAIL: catalog binary columns exceed 15 MB budget", file=sys.stderr)
        ok = False
    if preview_gz >= MAX_PREVIEW_GZIP_BYTES:
        print("FAIL: catalog preview exceeds 200 KB gzip budget", file=sys.stderr)
        ok = False
    if landing_gz >= MAX_LANDING_GZIP_BYTES:
        print("FAIL: landing page exceeds 500 KB gzip budget", file=sys.stderr)
        ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
