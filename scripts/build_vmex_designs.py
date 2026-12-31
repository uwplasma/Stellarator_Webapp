#!/usr/bin/env python3
"""Solve the designs in scripts/vmex_designs.json with VMEX and write the website data.

    pip install vmex neo-jax
    git clone --branch v<vmex version> https://github.com/uwplasma/VMEX
    JAX_PLATFORMS=cpu python3 scripts/build_vmex_designs.py --vmex-dir VMEX [--only SLUG ...]
    python3 scripts/build_vmex_designs.py --text-only

Every number on the page comes from the solve made here. A design that does not
reach the force tolerance of its input file is left out, and any older data for
it is removed. --only solves the named designs and keeps the data of the others.
--text-only solves nothing: it copies the names and text of the list into the
solved data and rewrites the index.

One entry of scripts/vmex_designs.json:

    slug, name, family ("QA", "QH", "QI" or "Tokamak"), summary
    input            VMEX input file. A path starting with "examples/" is read from
                     --vmex-dir, any other path from this repository
    replace          optional [[old, new], ...] text changes to the input file
    change           one sentence describing those changes, shown to the visitor
    reference        optional paper
    input_licence    licence of the input file, "MIT" (that of VMEX) unless given.
                     null states no licence
    boundary_from    optional source of the boundary named in the input file
    near_axis_input  optional file holding the near-axis inputs the boundary came
                     from (a path in this repository), offered for download
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

ROOT = Path(__file__).resolve().parent.parent
LIST = ROOT / "scripts/vmex_designs.json"
OUT = ROOT / "public/data/vmex-db-v1"
VMEX_URL = "https://github.com/uwplasma/VMEX"


def rounded(values, digits=5):
    return [round(float(v), digits) for v in values]


def grid_b(coefficients, m, n, nfp, ntheta, nphi):
    """|B| = sum c cos(m theta - n phi) on one field period, rows in theta."""
    import numpy as np

    theta = np.linspace(0.0, 2.0 * np.pi, ntheta, endpoint=False)[:, None, None]
    phi = np.linspace(0.0, 2.0 * np.pi / nfp, nphi, endpoint=False)[None, :, None]
    b = np.sum(coefficients * np.cos(theta * m - phi * n), axis=2)
    return {
        "nTheta": ntheta,
        "nPhi": nphi,
        "bMin": round(float(b.min()), 5),
        "bMax": round(float(b.max()), 5),
        "values": rounded(b.ravel(), 4),
    }


def boozer_edge(wout):
    """Boozer |B| on the outermost half-mesh surface."""
    import numpy as np
    from booz_xform_jax import Booz_xform

    bx = Booz_xform(verbose=0, mboz=24, nboz=24)
    bx.read_wout_data(wout)
    last = len(np.asarray(bx.s_in)) - 1
    bx.compute_surfs = [last]
    bx.run()
    out = grid_b(np.asarray(bx.bmnc_b)[:, 0], np.asarray(bx.xm_b), np.asarray(bx.xn_b), int(wout.nfp), 48, 48)
    out["s"] = round(float(np.asarray(bx.s_in)[last]), 4)
    return out


# Every resolution setting of the effective ripple: name, first value, largest value tried.
RIPPLE_SETTINGS = (
    ("nodes_per_period", 16, 128),     # nodes along a field line in each field period
    ("n_pitch", 4, 32),                # pitch nodes per interval
    ("n_well", 64, 256),               # nodes across each magnetic well
    ("n_transits", 3, 24),             # length of each field line, in toroidal turns
    ("n_extension", 3, 24),            # extra turns that close the last wells
    ("mboz", 24, 96),                  # Boozer modes, mboz = nboz
    ("n_lines", 16, 64),               # field lines
    ("n_surface", 64, 256),            # surface points per direction
    ("criticals_per_period", 4, 16),   # room for the extrema of |B| along a line
)


def within(values, limit):
    """True if every value is a finite number from 0 to limit."""
    return all(math.isfinite(v) and 0 <= v <= limit for v in values)


def effective_ripple(wout):
    """epsilon_eff^(3/2), published only when no setting changes it by more than 10% when doubled.

    Each setting is doubled in turn, then all of them together. A change above
    10% at any radius keeps the finer value and starts again. The value returned
    is the one with all settings doubled, the finest computed. The result is None
    if a setting passes its largest value first. NEO_JAX's default sampling
    alone is too coarse for some fields.
    """
    import numpy as np
    from neo_jax import RippleBudget
    from vmex.core.neoclassical import epsilon_effective_3_2_from_wout

    surfaces = [0.25, 0.5, 0.75]

    def ripple(setting):
        budget = {k: v for k, v in setting.items() if k not in ("mboz", "criticals_per_period")}
        budget["max_critical"] = (setting["criticals_per_period"] * int(wout.nfp)
                                  * (setting["n_transits"] + setting["n_extension"]))
        out = np.asarray(epsilon_effective_3_2_from_wout(
            wout, surfaces, mboz=setting["mboz"], nboz=setting["mboz"], budget=RippleBudget(**budget)), float)
        print(f"  ripple^(3/2) {[float(f'{v:.4e}') for v in out]} at {setting}", flush=True)
        return out

    setting = {name: first for name, first, _ in RIPPLE_SETTINGS}
    value = ripple(setting)
    if not within(value, math.inf):
        return None
    changed = True
    while changed:
        changed = False
        for names in [(name,) for name in setting] + [tuple(setting)]:
            finer = setting | {name: 2 * setting[name] for name in names}
            passed = [name for name, _, largest in RIPPLE_SETTINGS if finer[name] > largest]
            if passed:
                print(f"  ripple NOT GIVEN: {passed} would pass the largest value", flush=True)
                return None
            other = ripple(finer)
            if not within(other, math.inf):  # before comparing: inf <= inf would pass
                return None
            if not np.all(np.abs(other - value) <= 0.10 * np.abs(other)):
                setting, value, changed = finer, other, True
                break
    # The last check doubled every setting together: that is the finest value.
    return {"s": surfaces, "values": [float(f"{v:.3e}") for v in other],
            **finer, "nboz": finer["mboz"]}


def text_fields(entry):
    """The fields of a design that come from the list file, not from the solve."""
    return {
        "name": entry["name"],
        "family": entry["family"],
        "summary": entry["summary"],
        "reference": entry.get("reference"),
        "change": entry.get("change"),
        "input_licence": entry.get("input_licence", "MIT" if entry["input"].startswith("examples/") else None),
        "boundary_from": entry.get("boundary_from"),
    }


def build(entry, vmex_dir, commit):
    import numpy as np
    import vmex as vj
    from vmex import optimize as opt
    from vmex.core.qi import ConstructedQIResidual

    slug, family = entry["slug"], entry["family"]
    from_vmex = entry["input"].startswith("examples/")
    source = (vmex_dir if from_vmex else ROOT) / entry["input"]
    text = source.read_text()
    for old, new in entry.get("replace", []):
        if old not in text:
            raise SystemExit(f"{slug}: text to replace not found: {old!r}")
        text = text.replace(old, new)

    with tempfile.TemporaryDirectory() as tmp:
        deck = Path(tmp) / f"input.{slug}"
        deck.write_text(text)
        inp = vj.VmecInput.from_file(deck)
    if inp.lfreeb or inp.lasym:
        raise SystemExit(f"{slug}: only fixed-boundary, stellarator-symmetric inputs are handled")
    eq = opt.solve_equilibrium(inp)
    result, wout = eq.result, eq.wout
    ftol = float(np.atleast_1d(inp.ftol_array)[-1])
    residuals = {k: float(getattr(result, k)) for k in ("fsqr", "fsqz", "fsql")}
    if not result.converged or not within(residuals.values(), ftol * (1 + 1e-9)):
        print(f"  LEFT OUT: {slug} did not converge: {residuals}, tolerance {ftol}")
        return None

    nfp = int(wout.nfp)
    iota = np.asarray(wout.iotaf, float)
    s_full = np.linspace(0.0, 1.0, len(iota))
    s_out = np.linspace(0.0, 1.0, 33)

    symmetry_error = None
    if family in ("QA", "QH"):
        surfaces = np.linspace(0.1, 1.0, 10)
        # The sign of the helical direction follows the input, so take the matching one.
        trials = [0] if family == "QA" else [-1, 1]
        values = [float(opt.QuasisymmetryRatioResidual(surfaces, helicity_m=1, helicity_n=n).compute(wout)["total"])
                  for n in trials]
        symmetry_error = {"kind": "quasisymmetry", "value": float(f"{min(values):.3e}"),
                          "helicity_n": trials[int(np.argmin(values))]}
    elif family == "QI":
        qi = ConstructedQIResidual(np.linspace(0.1, 1.0, 6), mboz=14, nboz=14, nphi=101, nalpha=29, n_bounce=31)
        symmetry_error = {"kind": "quasi-isodynamic", "value": float(f"{float(qi.total(eq)):.3e}")}

    ripple = None if family == "Tokamak" else effective_ripple(wout)

    # Boundary shape: the outermost surface of the solved equilibrium.
    xm = np.asarray(wout.xm).astype(int)
    xn = np.asarray(wout.xn).astype(int)
    rmnc = np.asarray(wout.rmnc, float)[-1]
    zmns = np.asarray(wout.zmns, float)[-1]
    small = 2e-5 * float(wout.Aminor_p)
    modes = [[int(m), int(n // nfp), round(float(r), 6), round(float(z), 6)]
             for m, n, r, z in zip(xm, xn, rmnc, zmns) if max(abs(r), abs(z)) > small]

    bmnc = np.asarray(wout.bmnc, float)  # half mesh
    edge = 1.5 * bmnc[-1] - 0.5 * bmnc[-2]
    surface_b = grid_b(edge, np.asarray(wout.xm_nyq), np.asarray(wout.xn_nyq), nfp, 24, 32)

    (OUT / "inputs").mkdir(parents=True, exist_ok=True)
    (OUT / "inputs" / f"input.{slug}").write_text(text)
    near_axis_file = None
    if entry.get("near_axis_input"):
        extra = ROOT / entry["near_axis_input"]
        near_axis_file = f"inputs/{slug}.near_axis{extra.suffix}"
        shutil.copyfile(extra, OUT / near_axis_file)

    if from_vmex:
        origin = {"label": f"VMEX {vj.__version__} {entry['input']}",
                  "url": f"{VMEX_URL}/blob/v{vj.__version__}/{entry['input']}"}
    else:
        origin = {"label": entry["input"],
                  "url": f"https://github.com/uwplasma/Stellarator_Webapp/blob/main/{entry['input']}"}

    return {
        "schema_version": 1,
        "slug": slug,
        **text_fields(entry),
        "source": origin,
        "vmex_version": vj.__version__,
        "vmex_commit": commit,
        "input_file": f"inputs/input.{slug}",
        "near_axis_file": near_axis_file,
        "solve": {"ns": int(wout.ns), "mpol": int(inp.mpol), "ntor": int(inp.ntor), "ftol": ftol,
                  "magnetic_energy": float(f"{float(wout.wb):.10g}"),
                  **{k: float(f"{v:.2e}") for k, v in residuals.items()}},
        "metrics": {
            "nfp": nfp,
            "aspect": round(float(wout.aspect), 3),
            "beta": float(f"{float(wout.betatotal):.4g}"),
            "iota_axis": round(float(iota[0]), 4),
            "iota_edge": round(float(iota[-1]), 4),
            "magnetic_well": float(f"{float(opt.magnetic_well(eq.state, eq.runtime)):.4g}"),
            "major_radius": round(float(wout.Rmajor_p), 4),
            "minor_radius": round(float(wout.Aminor_p), 4),
            "volume": float(f"{float(wout.volume_p):.4g}"),
            "field": round(float(wout.b0), 4),
            "symmetry_error": symmetry_error,
            "effective_ripple": ripple,
        },
        "iota": {"s": rounded(s_out, 4), "values": rounded(np.interp(s_out, s_full, iota), 5)},
        "boundary": {"modes": modes, "raxis_cc": rounded(wout.raxis_cc, 6), "zaxis_cs": rounded(wout.zaxis_cs, 6)},
        "surface_b": surface_b,
        "boozer_b": boozer_edge(wout),
    }


def write_index(entries):
    """One row per solved design, in the order of the list file."""
    rows, versions = [], set()
    for entry in entries:
        path = OUT / f"{entry['slug']}.json"
        if not path.is_file():
            continue
        d = json.loads(path.read_text())
        versions.add(d["vmex_version"])
        m = d["metrics"]
        rows.append({k: d[k] for k in ("slug", "name", "family")} | {
            "nfp": m["nfp"], "aspect": m["aspect"], "beta": m["beta"], "iota_axis": m["iota_axis"],
            "iota_edge": m["iota_edge"], "iota_min": min(d["iota"]["values"]), "iota_max": max(d["iota"]["values"]),
            "magnetic_well": m["magnetic_well"],
            "symmetry_error": m["symmetry_error"] and m["symmetry_error"]["value"],
            "effective_ripple": m["effective_ripple"] and m["effective_ripple"]["values"][1],
        })
    index = {"schema_version": 1, "license": "CC-BY-4.0", "vmex_versions": sorted(versions),
             "count": len(rows), "designs": rows}
    (OUT / "index.json").write_text(json.dumps(index, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"index: {len(rows)} designs")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vmex-dir", type=Path)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    entries = json.loads(LIST.read_text())["designs"]
    if args.text_only:
        for entry in entries:
            path = OUT / f"{entry['slug']}.json"
            if path.is_file():
                data = json.loads(path.read_text()) | text_fields(entry)
                path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
        write_index(entries)
        return
    if args.vmex_dir is None:
        parser.error("--vmex-dir is needed to solve")

    import vmex as vj

    tag = subprocess.run(["git", "-C", str(args.vmex_dir), "tag", "--points-at", "HEAD"],
                         capture_output=True, text=True, check=True).stdout.split()
    if f"v{vj.__version__}" not in tag:
        raise SystemExit(f"--vmex-dir must be checked out at tag v{vj.__version__}")
    commit = subprocess.run(["git", "-C", str(args.vmex_dir), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    print(f"vmex {vj.__version__} imported from {Path(vj.__file__).parent}, commit of --vmex-dir {commit}", flush=True)

    unknown = set(args.only or []) - {e["slug"] for e in entries}
    if unknown:
        raise SystemExit(f"not in the list: {sorted(unknown)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        if args.only and entry["slug"] not in args.only:
            continue
        print(f"solving {entry['slug']}", flush=True)
        data = build(entry, args.vmex_dir, commit)
        path = OUT / f"{entry['slug']}.json"
        if data is None:
            path.unlink(missing_ok=True)
            (OUT / "inputs" / f"input.{entry['slug']}").unlink(missing_ok=True)
        else:
            path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
            print("  " + json.dumps(data["metrics"]) + " " + json.dumps(data["solve"]), flush=True)
        write_index(entries)


if __name__ == "__main__":
    main()
