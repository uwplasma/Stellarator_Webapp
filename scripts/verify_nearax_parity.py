#!/usr/bin/env python3
"""100-row stratified and worst-case XGStels vs NEARAX parity harness.

Runs in two modes:
1. Full NEARAX mode on a CPU host with jax[cpu] and nearax installed.
2. Dry-run and schema self-test mode (--dry-run) for machines without nearax.
"""

from __future__ import annotations

import os

# Enforce single-device CPU X64 before any optional JAX/NEARAX/ESSOS import.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("ESSOS_CPU_DEVICES", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import datetime as dt
import json
import math
import random
import sqlite3
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

SEED = 20261228
STRATIFIED_QUOTAS = {1: 8, 2: 12, 3: 20, 4: 15, 5: 10, 6: 5}
WORST_CASE_PER_BUCKET = 3

COLUMNS = [
    "id",
    "rc1",
    "rc2",
    "rc3",
    "zs1",
    "zs2",
    "zs3",
    "nfp",
    "etabar",
    "B2c",
    "p2",
    "axis_length",
    "iota",
    "max_elongation",
    "min_L_grad_B",
    "min_R0",
    "r_singularity",
    "L_grad_grad_B",
    "B20_variation",
    "beta",
    "DMerc_times_r2",
]

DIAGNOSTIC_FIELDS = [
    "axis_length",
    "iota",
    "max_elongation",
    "min_L_grad_B",
    "min_R0",
    "r_singularity",
    "L_grad_grad_B",
    "B20_variation",
    "beta",
    "DMerc_times_r2",
]

GOLDEN_REQUIRED_KEYS = {
    "schema_version",
    "generated_utc",
    "source",
    "seed",
    "nphi",
    "cases",
}

GOLDEN_EXPECTED_KEYS = (
    "axis_length",
    "iota",
    "max_elongation",
    "min_L_grad_B",
    "r_singularity",
    "B20_variation",
)


def load_rows(db_path: Path) -> list[dict[str, Any]]:
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.execute("SELECT " + ", ".join(COLUMNS) + " FROM XGStels ORDER BY id ASC")
        rows = [dict(zip(COLUMNS, r)) for r in cur.fetchall()]
    finally:
        conn.close()
    return rows


def select_100_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select 70 stratified rows and 30 deduplicated worst-case boundary rows."""
    rng = random.Random(SEED)
    by_nfp: dict[int, list[dict[str, Any]]] = {k: [] for k in range(1, 7)}
    for row in rows:
        by_nfp[int(row["nfp"])].append(row)

    stratified: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    for nfp, quota in STRATIFIED_QUOTAS.items():
        group = by_nfp[nfp]
        neg = [r for r in group if float(r["iota"]) < 0.0]
        pos = [r for r in group if float(r["iota"]) >= 0.0]

        def pick_balanced(pool: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
            if count <= 0 or not pool:
                return []
            ordered = sorted(pool, key=lambda r: (float(r["r_singularity"]), float(r["beta"]), int(r["id"])))
            if len(ordered) <= count:
                return list(ordered)
            bins = 4
            picked: list[dict[str, Any]] = []
            for b in range(bins):
                lo = (b * len(ordered)) // bins
                hi = ((b + 1) * len(ordered)) // bins
                sub = ordered[lo:hi]
                k = count // bins + (1 if b < (count % bins) else 0)
                if k > len(sub):
                    k = len(sub)
                picked.extend(rng.sample(sub, k))
            while len(picked) < count:
                remaining = [r for r in ordered if r not in picked]
                if not remaining:
                    break
                picked.append(rng.choice(remaining))
            return picked

        half = quota // 2
        neg_target = min(len(neg), half)
        pos_target = min(len(pos), quota - neg_target)
        if neg_target + pos_target < quota:
            if len(neg) > neg_target:
                neg_target = min(len(neg), quota - pos_target)
            elif len(pos) > pos_target:
                pos_target = min(len(pos), quota - neg_target)

        chosen = pick_balanced(neg, neg_target) + pick_balanced(pos, pos_target)
        chosen.sort(key=lambda r: int(r["id"]))
        for row in chosen:
            rec = dict(row)
            rec["sample_bucket"] = f"stratified_nfp{nfp}"
            stratified.append(rec)
            seen_ids.add(int(row["id"]))

    buckets: list[tuple[str, list[dict[str, Any]]]] = [
        ("max_elongation_high", sorted(rows, key=lambda r: float(r["max_elongation"]), reverse=True)),
        ("r_singularity_low", sorted(rows, key=lambda r: float(r["r_singularity"]))),
        ("abs_iota_high", sorted(rows, key=lambda r: abs(float(r["iota"])), reverse=True)),
        ("abs_iota_low", sorted(rows, key=lambda r: abs(float(r["iota"])))),
        ("B20_variation_high", sorted(rows, key=lambda r: float(r["B20_variation"]), reverse=True)),
        ("min_L_grad_B_low", sorted(rows, key=lambda r: float(r["min_L_grad_B"]))),
        ("beta_high", sorted(rows, key=lambda r: float(r["beta"]), reverse=True)),
        ("DMerc_times_r2_low", sorted(rows, key=lambda r: float(r["DMerc_times_r2"]))),
        ("abs_p2_high", sorted(rows, key=lambda r: abs(float(r["p2"])), reverse=True)),
        ("min_R0_low", sorted(rows, key=lambda r: float(r["min_R0"]))),
    ]

    worst_case: list[dict[str, Any]] = []
    for label, ranked in buckets:
        taken = 0
        for row in ranked:
            rid = int(row["id"])
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            rec = dict(row)
            rec["sample_bucket"] = f"worst_{label}"
            worst_case.append(rec)
            taken += 1
            if taken >= WORST_CASE_PER_BUCKET:
                break

    if len(stratified) != 70 or len(worst_case) != 30:
        raise RuntimeError(
            f"Unexpected sample sizes: stratified={len(stratified)}, worst_case={len(worst_case)}"
        )
    return stratified, worst_case


def evaluate_with_nearax(sample: list[dict[str, Any]], nphi: int = 71) -> dict[str, Any]:
    import jax
    import numpy as np
    from nearax.near_axis import near_axis

    devices = jax.devices()
    assert all(d.platform == "cpu" for d in devices), f"Non-CPU JAX devices detected: {devices}"
    assert jax.config.jax_enable_x64 is True, "JAX_ENABLE_X64 must be active"
    assert len(jax.devices("cpu")) == 1, f"Expected 1 CPU device, got {len(jax.devices('cpu'))}"

    results: list[dict[str, Any]] = []
    for idx, row in enumerate(sample):
        rc = [1.0, float(row["rc1"]), float(row["rc2"]), float(row["rc3"])]
        zs = [0.0, float(row["zs1"]), float(row["zs2"]), float(row["zs3"])]
        kwargs = {
            "rc": rc,
            "zs": zs,
            "nfp": int(row["nfp"]),
            "etabar": float(row["etabar"]),
            "B2c": float(row["B2c"]),
            "p2": float(row["p2"]),
            "I2": 0.0,
            "B0": 1.0,
            "nphi": nphi,
        }
        entry: dict[str, Any] = {
            "id": int(row["id"]),
            "nfp": int(row["nfp"]),
            "sample_bucket": row["sample_bucket"],
            "stored": {k: float(row[k]) for k in DIAGNOSTIC_FIELDS},
            "status": "ok",
            "orders": {},
        }
        for order in ("r2", "r3"):
            try:
                stel = near_axis(**kwargs, order=order)
                computed = {
                    "axis_length": float(stel.axis_length),
                    "iota": float(stel.iota),
                    "max_elongation": float(np.max(stel.elongation)),
                    "min_L_grad_B": float(np.min(stel.L_grad_B)),
                    "min_R0": float(np.min(stel.R0)),
                    "r_singularity": float(getattr(stel, "r_singularity", math.nan)),
                    "L_grad_grad_B": float(np.min(getattr(stel, "L_grad_grad_B", [math.nan]))),
                    "B20_variation": float(getattr(stel, "B20_variation", math.nan)),
                    "beta": float(getattr(stel, "beta", math.nan)),
                    "DMerc_times_r2": float(getattr(stel, "DMerc_times_r2", math.nan)),
                }
                r_eval = min(0.1, 0.5 * float(row["r_singularity"]))
                bnd = stel.get_boundary(r=r_eval)
                finite_bnd = all(bool(np.all(np.isfinite(arr))) for arr in bnd)
                diffs = {}
                for field in DIAGNOSTIC_FIELDS:
                    s_val = float(row[field])
                    c_val = computed[field]
                    abs_err = abs(c_val - s_val)
                    rel_err = abs_err / max(abs(s_val), 1e-30)
                    diffs[field] = {"computed": c_val, "abs_err": abs_err, "rel_err": rel_err}
                entry["orders"][order] = {
                    "status": "ok",
                    "finite_boundary": finite_bnd,
                    "r_eval": r_eval,
                    "diffs": diffs,
                }
            except Exception as exc:
                entry["orders"][order] = {"status": "error", "error": repr(exc)}
                entry["status"] = "partial_error"

        if idx < 10:
            try:
                stel_hi = near_axis(**{**kwargs, "nphi": 101}, order="r2")
                entry["nphi_101_iota"] = float(stel_hi.iota)
            except Exception as exc:
                entry["nphi_101_error"] = repr(exc)
        results.append(entry)

    return {
        "mode": "nearax_cpu_x64",
        "jax_version": getattr(jax, "__version__", "unknown"),
        "nphi": nphi,
        "seed": SEED,
        "rows": results,
    }


def render_reconciliation_md(
    stratified: list[dict[str, Any]],
    worst_case: list[dict[str, Any]],
    eval_report: dict[str, Any] | None,
) -> str:
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    all_sample = stratified + worst_case
    nfp_counts = {k: sum(1 for r in all_sample if int(r["nfp"]) == k) for k in range(1, 7)}
    neg_iota = sum(1 for r in all_sample if float(r["iota"]) < 0.0)
    pos_iota = sum(1 for r in all_sample if float(r["iota"]) >= 0.0)

    lines = [
        "# XGStels vs NEARAX 100-Row Reconciliation",
        "",
        f"Generated: `{now}`  ",
        f"Sample seed: `{SEED}` (70 stratified rows + 30 deduplicated boundary rows)",
        "",
        "## Sample Coverage",
        "",
        "| Field Periods (`nfp`) | Sampled Rows |",
        "|---:|---:|",
    ]
    for k in range(1, 7):
        lines.append(f"| {k} | {nfp_counts[k]} |")
    lines.extend(
        [
            f"| **Total** | **{len(all_sample)}** |",
            "",
            f"Signed rotational transform split: `{neg_iota}` negative `iota` rows and `{pos_iota}` non-negative `iota` rows.",
            "",
        ]
    )

    if eval_report is None:
        lines.extend(
            [
                "## Verification Status",
                "",
                "Status: **Dry-run sample verified locally (`nearax` CPU environment pending)**.",
                "",
                "Run the full comparison on a CPU-only `nearax` host with:",
                "",
                "```bash",
                "CUDA_VISIBLE_DEVICES=\"\" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 ESSOS_CPU_DEVICES=1 \\",
                "  python3 scripts/verify_nearax_parity.py --db app/backend/XGStels.db",
                "```",
                "",
                "## Worst-Case Boundary Rows Selected (30 IDs)",
                "",
                "| ID | Bucket | nfp | iota | max_elongation | r_singularity | B20_variation | beta |",
                "|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in worst_case:
            lines.append(
                f"| {int(r['id'])} | `{r['sample_bucket']}` | {int(r['nfp'])} | "
                f"{float(r['iota']):.5f} | {float(r['max_elongation']):.4f} | "
                f"{float(r['r_singularity']):.5f} | {float(r['B20_variation']):.4f} | "
                f"{float(r['beta']):.5f} |"
            )
    else:
        lines.extend(
            [
                "## Live NEARAX CPU Verification Summary (`order=r2`, `nphi=71`)",
                "",
                f"JAX version: `{eval_report.get('jax_version', 'unknown')}`",
                "",
                "| Diagnostic | Median Rel Err | P95 Rel Err | Max Rel Err |",
                "|---|---:|---:|---:|",
            ]
        )
        for field in DIAGNOSTIC_FIELDS:
            errs = []
            for row in eval_report["rows"]:
                r2 = row["orders"].get("r2", {})
                if r2.get("status") == "ok":
                    val = r2["diffs"][field]["rel_err"]
                    if math.isfinite(val):
                        errs.append(val)
            if errs:
                errs.sort()
                med = statistics.median(errs)
                p95 = errs[min(len(errs) - 1, int(0.95 * len(errs)))]
                mx = errs[-1]
                lines.append(f"| `{field}` | {med:.3e} | {p95:.3e} | {mx:.3e} |")
            else:
                lines.append(f"| `{field}` | n/a | n/a | n/a |")

    lines.append("")
    return "\n".join(lines)




def select_golden_20(sample: list[dict[str, Any]], target: int = 20) -> list[dict[str, Any]]:
    """Select 20 golden rows, reserving nfp=1..6 and both iota signs before filling remaining slots."""
    selected: list[dict[str, Any]] = []
    seen: set[int] = set()
    by_nfp: dict[int, list[dict[str, Any]]] = {k: [] for k in range(1, 7)}
    for row in sample:
        by_nfp[int(row["nfp"])].append(row)

    # Pass 1: reserve at least one negative-iota and one positive-iota row for each nfp in 1..6.
    for nfp in range(1, 7):
        group = by_nfp[nfp]
        neg = next((r for r in group if float(r["iota"]) < 0.0 and int(r["id"]) not in seen), None)
        if neg is not None:
            selected.append(neg)
            seen.add(int(neg["id"]))
        pos = next((r for r in group if float(r["iota"]) > 0.0 and int(r["id"]) not in seen), None)
        if pos is not None:
            selected.append(pos)
            seen.add(int(pos["id"]))
        if not any(int(r["nfp"]) == nfp for r in selected) and group:
            selected.append(group[0])
            seen.add(int(group[0]["id"]))

    # Pass 2: fill remaining slots to target using round-robin across nfp=1..6.
    while len(selected) < target:
        added_any = False
        for nfp in range(1, 7):
            if len(selected) >= target:
                break
            nxt = next((r for r in by_nfp[nfp] if int(r["id"]) not in seen), None)
            if nxt is not None:
                selected.append(nxt)
                seen.add(int(nxt["id"]))
                added_any = True
        if not added_any:
            break

    selected.sort(key=lambda r: (int(r["nfp"]), int(r["id"])))
    return selected[:target]


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_golden_object(data: dict[str, Any]) -> None:
    if not isinstance(data, dict):
        raise ValueError("Golden fixture root must be a JSON object")
    missing = GOLDEN_REQUIRED_KEYS - set(data.keys())
    if missing:
        raise ValueError(f"Golden fixture missing keys: {sorted(missing)}")
    cases = data["cases"]
    if not isinstance(cases, list) or len(cases) != 20:
        raise ValueError(
            f"Golden fixture must contain exactly 20 cases, got "
            f"{len(cases) if isinstance(cases, list) else type(cases).__name__}"
        )
    nfps: set[int] = set()
    seen_ids: set[int] = set()
    has_neg = False
    has_pos = False
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Each golden case must be an object")
        for req in ("id", "label", "inputs", "expected"):
            if req not in case:
                raise ValueError(f"Golden case missing key: {req}")
        cid = int(case["id"])
        if cid in seen_ids:
            raise ValueError(f"Duplicate golden case id: {cid}")
        seen_ids.add(cid)
        inp = case["inputs"]
        exp = case["expected"]
        if not isinstance(inp, dict) or not isinstance(exp, dict):
            raise ValueError(f"Golden case {cid} inputs/expected must be objects")
        nfps.add(int(inp["nfp"]))
        for key in GOLDEN_EXPECTED_KEYS:
            if key not in exp:
                raise ValueError(f"Missing expected diagnostic {key} in case {cid}")
            raw_val = exp[key]
            if not _is_finite_number(raw_val):
                raise ValueError(f"Non-finite expected value {key} in case {cid}: {raw_val!r}")
        iota = float(exp["iota"])
        if iota < 0.0:
            has_neg = True
        if iota > 0.0:
            has_pos = True
    if nfps != {1, 2, 3, 4, 5, 6}:
        raise ValueError(f"Golden fixture must cover nfp 1..6, got {sorted(nfps)}")
    if not (has_neg and has_pos):
        raise ValueError("Golden fixture must cover both positive and negative iota")


def validate_golden_fixture(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Golden fixture missing: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_golden_object(data)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="100-row stratified and worst-case XGStels vs NEARAX parity harness."
    )
    parser.add_argument("--db", type=Path, default=Path("app/backend/XGStels.db"))
    parser.add_argument("--reconciliation-md", type=Path, default=Path("RECONCILIATION.md"))
    parser.add_argument("--report-json", type=Path, default=Path("reconciliation_report.json"))
    parser.add_argument(
        "--golden-json",
        type=Path,
        default=Path("tests/fixtures/nearax_golden_v1.json"),
    )
    parser.add_argument("--nphi", type=int, default=71)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run sample selection and schema checks without requiring nearax",
    )
    parser.add_argument(
        "--write-reconciliation",
        action="store_true",
        help="Write RECONCILIATION.md even during --dry-run",
    )
    args = parser.parse_args()

    rows = load_rows(args.db)
    stratified, worst_case = select_100_rows(rows)
    sample = stratified + worst_case

    ids = [int(r["id"]) for r in sample]
    if len(ids) != 100 or len(set(ids)) != 100:
        raise RuntimeError("Sample must contain exactly 100 unique row IDs")

    # Verify golden-20 selection invariants before touching any files.
    dry_golden = select_golden_20(sample)
    dry_nfps = {int(r["nfp"]) for r in dry_golden}
    dry_iotas = [float(r["iota"]) for r in dry_golden]
    if len(dry_golden) != 20 or dry_nfps != {1, 2, 3, 4, 5, 6} or not (
        any(x < 0 for x in dry_iotas) and any(x > 0 for x in dry_iotas)
    ):
        raise RuntimeError("Golden-20 selector failed nfp=1..6 or signed iota coverage invariants")

    if args.dry_run:
        if args.write_reconciliation:
            md_text = render_reconciliation_md(stratified, worst_case, eval_report=None)
            args.reconciliation_md.write_text(md_text, encoding="utf-8")
        if args.golden_json.is_file():
            validate_golden_fixture(args.golden_json)
        print(
            f"Dry-run OK: selected 100 unique rows (70 stratified, 30 worst-case), "
            f"golden-20 selector verified (nfp=1..6, neg={sum(1 for x in dry_iotas if x < 0)}, "
            f"pos={sum(1 for x in dry_iotas if x > 0)}), "
            f"sample neg_iota={sum(1 for r in sample if float(r['iota']) < 0)}, "
            f"pos_iota={sum(1 for r in sample if float(r['iota']) >= 0)}"
        )
        return 0

    try:
        eval_report = evaluate_with_nearax(sample, nphi=args.nphi)
    except ModuleNotFoundError as exc:
        print(
            f"NEARAX runtime dependency missing ({exc}). Re-run with --dry-run on non-NEARAX hosts.",
            file=sys.stderr,
        )
        return 2

    args.report_json.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")
    md_text = render_reconciliation_md(stratified, worst_case, eval_report=eval_report)
    args.reconciliation_md.write_text(md_text, encoding="utf-8")

    # Verify EVERY r2 row before touching the golden fixture.
    row_failures: list[str] = []
    eval_rows = eval_report.get("rows", [])
    if len(eval_rows) != len(sample):
        print(
            f"Live NEARAX parity returned {len(eval_rows)} rows, expected {len(sample)}. "
            "Refusing to overwrite golden fixture.",
            file=sys.stderr,
        )
        return 1

    for row_out in eval_rows:
        rid = row_out.get("id")
        r2 = row_out.get("orders", {}).get("r2", {})
        if r2.get("status") != "ok":
            row_failures.append(f"id={rid}: r2 status={r2.get('status')!r}")
            continue
        if r2.get("finite_boundary") is not True:
            row_failures.append(f"id={rid}: finite_boundary={r2.get('finite_boundary')!r}")
            continue
        diffs = r2.get("diffs")
        if not isinstance(diffs, dict):
            row_failures.append(f"id={rid}: missing r2 diffs")
            continue
        for key in GOLDEN_EXPECTED_KEYS:
            entry = diffs.get(key)
            val = entry.get("computed") if isinstance(entry, dict) else None
            if not _is_finite_number(val):
                row_failures.append(f"id={rid}: non-finite or missing {key}={val!r}")
                break

    if row_failures:
        print(
            f"Live NEARAX parity failed on {len(row_failures)} row(s): {row_failures[:10]}. "
            "Refusing to overwrite golden fixture.",
            file=sys.stderr,
        )
        return 1

    # Emit 20-case golden fixture from the live NEARAX run, reserving all 6 nfp and both iota signs first.
    out_by_id = {int(row_out["id"]): row_out for row_out in eval_rows}
    selected_golden = select_golden_20(sample)
    golden_cases = []
    for row_in in selected_golden:
        rid = int(row_in["id"])
        nfp = int(row_in["nfp"])
        r2 = out_by_id[rid]["orders"]["r2"]
        golden_cases.append(
            {
                "id": rid,
                "label": f"XGStels #{rid} (nfp={nfp})",
                "inputs": {
                    "rc": [1.0, float(row_in["rc1"]), float(row_in["rc2"]), float(row_in["rc3"])],
                    "zs": [0.0, float(row_in["zs1"]), float(row_in["zs2"]), float(row_in["zs3"])],
                    "nfp": nfp,
                    "etabar": float(row_in["etabar"]),
                    "B2c": float(row_in["B2c"]),
                    "p2": float(row_in["p2"]),
                    "I2": 0.0,
                    "B0": 1.0,
                },
                "expected": {
                    k: float(r2["diffs"][k]["computed"])
                    for k in GOLDEN_EXPECTED_KEYS
                },
            }
        )
    golden_obj = {
        "schema_version": 1,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "nearax_cpu_x64",
        "seed": SEED,
        "nphi": args.nphi,
        "cases": golden_cases,
    }
    try:
        validate_golden_object(golden_obj)
        serialized = json.dumps(golden_obj, indent=2, allow_nan=False) + "\n"
    except (ValueError, KeyError, TypeError) as exc:
        print(
            f"Candidate golden fixture failed in-memory validation: {exc}. "
            "Refusing to overwrite golden fixture.",
            file=sys.stderr,
        )
        return 1

    args.golden_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=args.golden_json.parent,
            prefix=f".{args.golden_json.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(serialized)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, args.golden_json)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()

    validate_golden_fixture(args.golden_json)
    print(f"NEARAX parity run completed: {len(eval_rows)} rows evaluated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
