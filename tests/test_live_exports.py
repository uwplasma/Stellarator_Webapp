"""Live round-trip execution tests for TypeScript-generated NEARAX, VMEX, and ESSOS exports.

Bundles and invokes the real TypeScript export functions from src/lib/wave2Exports.ts,
src/lib/vmecSurface.ts, src/lib/builderPresets.ts, src/lib/coilSolver.ts, and
src/lib/fieldJetCoilSolver.ts via esbuild + Node, then executes the generated scripts
and VMEC/coil decks against live NEARAX, VMEX, and ESSOS.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


HAS_NEARAX = _has_module("nearax")
HAS_QSC = _has_module("qsc")
HAS_VMEX = _has_module("vmex")
HAS_ESSOS = _has_module("essos")


def _emit_ts_exports(out_dir: Path) -> dict:
    """Bundle and run the real TS export generators into out_dir, returning metadata JSON."""
    driver_ts = out_dir / "emit_driver.ts"
    bundle_mjs = out_dir / "emit_driver.mjs"
    meta_json = out_dir / "meta.json"

    driver_ts.write_text(
        f"""
import fs from "node:fs";
import path from "node:path";
import {{
  buildNearaxWave2Script,
  buildVmexPythonScript,
  buildEssosVmexCoilScript,
  buildNearaxEssosFieldJetScript,
  formatEssosCoilsJson,
  formatVmecInputNamelist,
  formatMakegridCoilsFile,
}} from {json.dumps(str(ROOT / "src/lib/wave2Exports.ts"))};
import {{ solveNearAxis }} from {json.dumps(str(ROOT / "src/lib/nearAxisMath.ts"))};
import {{ solveNearAxisSecondOrder }} from {json.dumps(str(ROOT / "src/lib/nearAxisSecondOrder.ts"))};
import {{ solveNearAxisQi }} from {json.dumps(str(ROOT / "src/lib/nearAxisQi.ts"))};
import {{ fitVmecBoundaryFromNearAxis, validateVmecBoundary }} from {json.dumps(str(ROOT / "src/lib/vmecSurface.ts"))};
import {{ QS_BUILDER_PRESETS, QI_BUILDER_PRESETS }} from {json.dumps(str(ROOT / "src/lib/builderPresets.ts"))};
import {{ solveRegcoilCoils }} from {json.dumps(str(ROOT / "src/lib/coilSolver.ts"))};
import {{
  buildFieldJetTargetFromNearAxis,
  solveFieldJetCoils,
}} from {json.dumps(str(ROOT / "src/lib/fieldJetCoilSolver.ts"))};

const outDir = {json.dumps(str(out_dir))};
const catalog = JSON.parse(fs.readFileSync({json.dumps(str(ROOT / "public/data/nearax-db-v1/catalog.json"))}, "utf8"));
const getEntry = (slug: string) => catalog.entries.find((e: any) => e.slug === slug);

const qa = getEntry("precise-qa");
const qh = getEntry("precise-qh");
const beta = getEntry("r2-section-5-3-beta");
const qiPlh = getEntry("qi-nfp1-plh-buffer");
const qiNzs = getEntry("qi-nfp1-jorge-nzs");
const qiJorgeSf = getEntry("qi-nfp1-jorge-sf");
const qh5 = getEntry("qh-nfp5-r2");

const toSpec = (e: any) => ({{
  title: e.name,
  slug: e.slug,
  mode: e.mode,
  order: e.order,
  nfp: e.nfp,
  rc: e.inputs.rc,
  zs: e.inputs.zs,
  evalRadius: e.metrics.eval_radius,
  etabar: e.inputs.etabar,
  B0: e.inputs.B0,
  I2: e.inputs.I2,
  p2: e.inputs.p2,
  B2c: e.inputs.B2c,
  B2s: e.inputs.B2s,
  sigma0: e.inputs.sigma0,
  B0_vals: e.inputs.B0_vals,
  d_over_curvature: e.inputs.d_over_curvature,
  d_svals: e.inputs.d_svals,
  omn_method: e.inputs.omn_method,
  k_buffer: e.inputs.k_buffer,
  p_buffer: e.inputs.p_buffer,
  delta: e.inputs.delta,
  nphi: e.inputs.nphi,
  vmecMpol: e.vmec_boundary?.mpol,
  vmecNtor: e.vmec_boundary?.ntor,
}});

// 1. NEARAX scripts (QS beta + QI buffer + QI non-zone-smoother)
fs.writeFileSync(path.join(outDir, "nearax_beta.py"), buildNearaxWave2Script(toSpec(beta)));
fs.writeFileSync(path.join(outDir, "nearax_qi_plh.py"), buildNearaxWave2Script(toSpec(qiPlh)));
fs.writeFileSync(path.join(outDir, "nearax_qi_nzs.py"), buildNearaxWave2Script(toSpec(qiNzs)));
fs.writeFileSync(path.join(outDir, "nearax_qi_jorge_sf.py"), buildNearaxWave2Script(toSpec(qiJorgeSf)));
fs.writeFileSync(path.join(outDir, "nearax_qh_nfp5_r2.py"), buildNearaxWave2Script(toSpec(qh5)));
const builderQi5 = QI_BUILDER_PRESETS.find((p) => p.slug === "qi-nfp5-smooth")!;
fs.writeFileSync(
  path.join(outDir, "nearax_builder_qi_nfp5.py"),
  buildNearaxWave2Script({{
    title: builderQi5.label,
    slug: builderQi5.slug,
    mode: "qi",
    order: "r1",
    nfp: builderQi5.nfp,
    rc: builderQi5.rc,
    zs: builderQi5.zs,
    evalRadius: builderQi5.radius,
    B0_vals: [1.0, builderQi5.B0_1],
    d_over_curvature: builderQi5.d_over_curvature,
    d_svals: builderQi5.d_svals,
    omn_method: builderQi5.omn_method,
    k_buffer: builderQi5.k_buffer,
    p_buffer: builderQi5.p_buffer,
    delta: builderQi5.delta,
    vmecMpol: 12,
    vmecNtor: 30,
  }})
);

// 2. Builder 12/30 VMEX script for precise-qh (default Builder preset, order="r2", 12/30 modes)
const builderQhPreset = QS_BUILDER_PRESETS.find((p) => p.slug === "precise-qh")!;
fs.writeFileSync(
  path.join(outDir, "vmex_builder_precise_qh_12_30.py"),
  buildVmexPythonScript({{
    title: builderQhPreset.label,
    slug: builderQhPreset.slug,
    mode: "qs",
    order: "r2",
    nfp: builderQhPreset.nfp,
    rc: builderQhPreset.rc,
    zs: builderQhPreset.zs,
    evalRadius: builderQhPreset.openingRadius,
    etabar: builderQhPreset.etabar,
    B0: builderQhPreset.B0,
    I2: builderQhPreset.I2,
    p2: builderQhPreset.p2,
    B2c: builderQhPreset.B2c,
    B2s: builderQhPreset.B2s,
    sigma0: builderQhPreset.sigma0,
    vmecMpol: 12,
    vmecNtor: 30,
  }})
);

// 3. Site-exported VMEC decks for ALL 11 Builder presets (6 QS r2 + 5 QI r1)
const presetDecks: Array<{{ slug: string; path: string; nfp: number; r: number }}> = [];
for (const p of QS_BUILDER_PRESETS) {{
  const inp = {{
    nfp: p.nfp, rc: p.rc, zs: p.zs, etabar: p.etabar, B0: p.B0,
    I2: p.I2, p2: p.p2, B2c: p.B2c, B2s: p.B2s, sigma0: p.sigma0, nphi: 51,
  }};
  const s1 = solveNearAxis(inp);
  const s2 = solveNearAxisSecondOrder(s1, inp);
  const b = fitVmecBoundaryFromNearAxis(s1, p.openingRadius, {{
    r2: s2, rc: p.rc, zs: p.zs, B0: p.B0, I2: p.I2, p2: p.p2, mpol: 12, ntor: 30,
  }});
  const chk = validateVmecBoundary(b, 0.02);
  if (!chk.ok) throw new Error(`Preset ${{p.slug}} failed TS validateVmecBoundary: ${{chk.reason}}`);
  const deckPath = path.join(outDir, `input.preset_${{p.slug}}`);
  fs.writeFileSync(deckPath, formatVmecInputNamelist(b, p.nfp, p.label));
  presetDecks.push({{ slug: p.slug, path: deckPath, nfp: p.nfp, r: p.openingRadius }});
}}
for (const p of QI_BUILDER_PRESETS) {{
  const s = solveNearAxisQi({{
    nfp: p.nfp, rc: p.rc, zs: p.zs, B0_vals: [1.0, p.B0_1],
    d_over_curvature: p.d_over_curvature, d_svals: p.d_svals,
    omn_method: p.omn_method, k_buffer: p.k_buffer, p_buffer: p.p_buffer,
    delta: p.delta, nphi: 61,
  }});
  const b = fitVmecBoundaryFromNearAxis(s, p.radius, {{ B0: 1.0, I2: 0.0, mpol: 12, ntor: 30 }});
  const chk = validateVmecBoundary(b, 0.02);
  if (!chk.ok) throw new Error(`Preset ${{p.slug}} failed TS validateVmecBoundary: ${{chk.reason}}`);
  const deckPath = path.join(outDir, `input.preset_${{p.slug}}`);
  fs.writeFileSync(deckPath, formatVmecInputNamelist(b, p.nfp, p.label));
  presetDecks.push({{ slug: p.slug, path: deckPath, nfp: p.nfp, r: p.radius }});
}}

// 4. Every Catalog entry allowed by validateVmecBoundary(<= 2%) emits a VMEX script
const exportableCatalogScripts: Array<{{ slug: string; path: string }}> = [];
for (const e of catalog.entries) {{
  const chk = validateVmecBoundary(e.vmec_boundary, 0.02);
  if (chk.ok) {{
    const sp = path.join(outDir, `vmex_cat_${{e.slug}}.py`);
    fs.writeFileSync(sp, buildVmexPythonScript(toSpec(e)));
    exportableCatalogScripts.push({{ slug: e.slug, path: sp }});
  }}
}}

// 5. Field-jet coils + MAKEGRID coils.* + NEARAX+ESSOS script for precise-qa
const qaSol = solveNearAxis({{
  nfp: qa.nfp, rc: qa.inputs.rc, zs: qa.inputs.zs,
  etabar: qa.inputs.etabar, B0: qa.inputs.B0, I2: 0.0, nphi: 51,
}});
const fjTarget = buildFieldJetTargetFromNearAxis(qaSol, {{
  name: qa.name, slug: qa.slug, B0: qa.inputs.B0, etabar: qa.inputs.etabar,
  I2: 0.0, p2: 0.0, plasmaRadius: qa.metrics.eval_radius, plasmaBoundary: qa.vmec_boundary, nEval: 18,
}});
const fjRes = solveFieldJetCoils({{
  target: fjTarget, coilsPerHalfPeriod: 4, coilRadius: 0.34, fourierOrder: 4,
  maxCurvatureTarget: 6.0, curvatureWeight: 0.6, clearanceWeight: 1.0, maxIterations: 80,
}});
const fjMakegrid = formatMakegridCoilsFile(
  {{
    status: "ok", nfp: fjRes.nfp, coilsPerHalfPeriod: fjRes.coilsPerHalfPeriod,
    totalCoils: fjRes.totalCoils, coilDistance: fjRes.coilRadius, lambda: 0,
    netPoloidalCurrentA: fjRes.coilCurrentA * fjRes.totalCoils, coilCurrentA: fjRes.coilCurrentA,
    baselineBnOverB: 0, sheetBnOverB: 0, coilBnOverB: fjRes.plasmaBnOverB ?? 0,
    coilBnOverBRms: 0, coilBnOverBMax: 0, fB: 0, fK: 0,
    minCoilPlasmaDistance: fjRes.minCoilPlasmaDistance, minCoilCoilDistance: fjRes.minCoilCoilDistance,
    meanCoilLength: fjRes.meanCoilLength, islandLoopCount: 0, fallbackLoopCount: 0, warnings: [],
    numPotentialModes: 0, runtimeMs: fjRes.runtimeMs, windingBoundary: qa.vmec_boundary,
    coils: fjRes.coils, plasmaBnOverB: fjRes.plasmaBnOverBGrid,
    plasmaGridNTheta: fjRes.plasmaGridNTheta, plasmaGridNPhiPerPeriod: fjRes.plasmaGridNPhiPerPeriod,
  }},
  qa.slug
);
fs.writeFileSync(path.join(outDir, "coils.fieldjet"), fjMakegrid);
fs.writeFileSync(
  path.join(outDir, "essos_coils_precise-qa.json"),
  formatEssosCoilsJson(fjRes.coils, qa.nfp, fjRes.coilsPerHalfPeriod, fjRes.fourierOrder, 64)
);
fs.writeFileSync(path.join(outDir, "essos_fieldjet_qa.py"), buildNearaxEssosFieldJetScript(toSpec(qa), fjRes));
const augmented = {{ ...fjRes, method: "augmented" as const }};
fs.writeFileSync(path.join(outDir, "essos_augmented_qa.py"), buildNearaxEssosFieldJetScript(toSpec(qa), augmented));

// 5b. Nonzero I2 target parity check (r2-section-5-3-beta, I2 = 0.9)
const betaSol = solveNearAxis({{
  nfp: beta.nfp, rc: beta.inputs.rc, zs: beta.inputs.zs,
  etabar: beta.inputs.etabar, B0: beta.inputs.B0, I2: beta.inputs.I2, nphi: 51,
}});
const betaFjTarget = buildFieldJetTargetFromNearAxis(betaSol, {{
  name: beta.name, slug: beta.slug, B0: beta.inputs.B0, etabar: beta.inputs.etabar,
  I2: beta.inputs.I2, p2: beta.inputs.p2, plasmaRadius: beta.metrics.eval_radius, nEval: 51,
}});
const betaSymGradB: number[] = [];
for (let k = 0; k < betaFjTarget.phi.length; k++) {{
  const off = k * 9;
  for (let r = 0; r < 3; r++) {{
    for (let c = 0; c < 3; c++) {{
      betaSymGradB.push(0.5 * (betaFjTarget.gradBTarget[off + r * 3 + c] + betaFjTarget.gradBTarget[off + c * 3 + r]));
    }}
  }}
}}
const betaFjRes = solveFieldJetCoils({{
  target: betaFjTarget, coilsPerHalfPeriod: 4, coilRadius: 0.34, fourierOrder: 4,
  maxCurvatureTarget: 5.5, curvatureWeight: 1.0, clearanceWeight: 1.4, maxIterations: 25,
}});
fs.writeFileSync(
  path.join(outDir, "essos_fieldjet_beta_i2.py"),
  buildNearaxEssosFieldJetScript(toSpec(beta), betaFjRes)
);

// 6. REGCOIL coils + input.* + ESSOS refinement script
const regRes = solveRegcoilCoils({{
  plasmaBoundary: qa.vmec_boundary, nfp: qa.nfp, coilDistance: 0.25,
  coilsPerHalfPeriod: 4, lambda: 1e-16, B0: qa.inputs.B0, axisG0: qa.metrics.G0,
}});
fs.writeFileSync(path.join(outDir, "input.precise-qa"), formatVmecInputNamelist(qa.vmec_boundary, qa.nfp, qa.name));
fs.writeFileSync(path.join(outDir, "coils.precise-qa"), formatMakegridCoilsFile(regRes, qa.slug));
fs.writeFileSync(path.join(outDir, "refine_essos_qa.py"), buildEssosVmexCoilScript(qa.name, qa.slug, regRes));

fs.writeFileSync(
  {json.dumps(str(meta_json))},
  JSON.stringify({{
    qa_nfp: qa.nfp,
    qh_iota: qh.metrics.iota,
    beta_iota: beta.metrics.iota,
    qi_plh_iota: qiPlh.metrics.iota,
    qi_nzs_iota: qiNzs.metrics.iota,
    qi_jorge_sf_iota: qiJorgeSf.metrics.iota,
    qh5_iota: qh5.metrics.iota,
    qi_nfp5_iota: solveNearAxisQi({{ nfp: builderQi5.nfp, rc: builderQi5.rc, zs: builderQi5.zs, B0_vals: [1.0, builderQi5.B0_1], d_over_curvature: builderQi5.d_over_curvature, d_svals: builderQi5.d_svals, omn_method: builderQi5.omn_method, k_buffer: builderQi5.k_buffer, p_buffer: builderQi5.p_buffer, delta: builderQi5.delta, nphi: 99 }}).iota,
    preset_decks: presetDecks,
    exportable_catalog_scripts: exportableCatalogScripts,
    fj_axis_pts: Array.from(fjTarget.axisPoints),
    fj_b_opt_mag: Array.from(fjRes.bOptimizedMag),
    fj_n_base: fjRes.coilsPerHalfPeriod,
    fj_order: fjRes.fourierOrder,
    reg_n_base: regRes.coilsPerHalfPeriod,
    beta_inputs: beta.inputs,
    beta_nfp: beta.nfp,
    beta_b_target: Array.from(betaFjTarget.BTarget),
    beta_sym_gradb_target: betaSymGradB,
  }})
);
""",
        encoding="utf-8",
    )

    esbuild_bin = ROOT / "node_modules/.bin/esbuild"
    env = os.environ.copy()
    env["PATH"] = f"/opt/homebrew/bin:/usr/local/bin:{env.get('PATH', '')}"
    subprocess.run(
        [
            str(esbuild_bin),
            str(driver_ts),
            "--bundle",
            "--platform=node",
            "--format=esm",
            f"--outfile={bundle_mjs}",
        ],
        check=True,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["node", str(bundle_mjs)],
        check=True,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    return json.loads(meta_json.read_text(encoding="utf-8"))


class TestLivePythonExports(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (HAS_NEARAX or HAS_VMEX or HAS_ESSOS):
            raise unittest.SkipTest("Live NEARAX/VMEX/ESSOS packages not installed in this Python env")
        if not (ROOT / "node_modules/.bin/esbuild").exists():
            raise unittest.SkipTest("node_modules/.bin/esbuild not installed")
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="stellarator_live_exports_"))
        cls.meta = _emit_ts_exports(cls.tmp_dir)
        cls.env = os.environ.copy()
        cls.env["CUDA_VISIBLE_DEVICES"] = ""
        cls.env["JAX_PLATFORMS"] = "cpu"
        cls.env["JAX_ENABLE_X64"] = "1"
        cls.env["ESSOS_CPU_DEVICES"] = "1"

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "tmp_dir") and cls.tmp_dir.exists():
            shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    @unittest.skipUnless(HAS_NEARAX, "nearax not installed")
    def test_exported_nearax_qs_and_qi_scripts_execute_cleanly(self) -> None:
        for script_name, expected_iota in [
            ("nearax_beta.py", self.meta["beta_iota"]),
            ("nearax_qi_plh.py", self.meta["qi_plh_iota"]),
            ("nearax_qi_nzs.py", self.meta["qi_nzs_iota"]),
            ("nearax_qi_jorge_sf.py", self.meta["qi_jorge_sf_iota"]),
            ("nearax_builder_qi_nfp5.py", self.meta["qi_nfp5_iota"]),
            ("nearax_qh_nfp5_r2.py", self.meta["qh5_iota"]),
        ]:
            proc = subprocess.run(
                [sys.executable, str(self.tmp_dir / script_name)],
                cwd=self.tmp_dir,
                env=self.env,
                check=True,
                capture_output=True,
                text=True,
            )
            iota_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("iota:")]
            self.assertTrue(iota_line, f"Missing iota output from {script_name}: {proc.stdout}")
            got_iota = float(iota_line[0].split(":", 1)[1].strip())
            self.assertAlmostEqual(got_iota, expected_iota, delta=1e-3, msg=script_name)
            err_ln = [ln for ln in proc.stdout.splitlines() if "Written VMEC boundary pointwise error:" in ln]
            self.assertTrue(err_ln, msg=f"{script_name}: {proc.stdout}")
            print(f"[NEARAX script] {script_name:28s} iota={got_iota:+.5f} {err_ln[0]}")

    @unittest.skipUnless(HAS_NEARAX and HAS_VMEX, "nearax and vmex required")
    def test_exported_builder_12_30_vmex_script_runs_end_to_end(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(self.tmp_dir / "vmex_builder_precise_qh_12_30.py")],
            cwd=self.tmp_dir,
            env=self.env,
            check=True,
            capture_output=True,
            text=True,
        )
        out = proc.stdout
        self.assertIn("Written VMEC boundary pointwise error:", out)
        self.assertIn("VMEX converged: True", out)
        self.assertIn("Aspect ratio:", out)
        self.assertIn("Plasma volume [m^3]:", out)
        iotaf_line = [ln for ln in out.splitlines() if "VMEX edge iotaf" in ln][0]
        iotaf_val = float(iotaf_line.split(":")[-1].strip())
        # precise-qh has negative NEARAX iota (-1.2449) and positive VMEC iotaf (+1.25)
        self.assertGreater(iotaf_val, 0.0)

    @unittest.skipUnless(HAS_VMEX, "vmex required")
    def test_every_builder_preset_vmec_deck_solves_in_vmex_first_stage(self) -> None:
        import vmex

        decks = self.meta["preset_decks"]
        self.assertEqual(len(decks), 11)
        for item in decks:
            raw = Path(item["path"]).read_text(encoding="utf-8")
            # Override NS_ARRAY / FTOL_ARRAY / NITER_ARRAY to first-stage (ns=17) solve
            stage1 = re.sub(r"NS_ARRAY\s*=.*", "NS_ARRAY = 17", raw)
            stage1 = re.sub(r"FTOL_ARRAY\s*=.*", "FTOL_ARRAY = 1.0e-10", stage1)
            stage1 = re.sub(r"NITER_ARRAY\s*=.*", "NITER_ARRAY = 2000", stage1)
            stage1_path = Path(item["path"] + ".stage1")
            stage1_path.write_text(stage1, encoding="utf-8")
            vi = vmex.VmecInput.from_file(stage1_path)
            eq = vmex.solve(vi)
            res = float(eq.fsqr + eq.fsqz + eq.fsql)
            print(
                f"[Preset VMEX] {item['slug']:20s} r={item['r']:.3f} "
                f"conv={bool(eq.converged)} res={res:.2e} iotaf={float(eq.iotaf[-1]):+.4f}"
            )
            self.assertTrue(bool(eq.converged), f"Preset {item['slug']} did not converge in VMEX")

    @unittest.skipUnless(HAS_NEARAX, "nearax required")
    def test_every_exportable_catalog_entry_passes_its_own_vmex_script_guard(self) -> None:
        scripts = self.meta["exportable_catalog_scripts"]
        self.assertGreaterEqual(len(scripts), 14)
        for item in scripts:
            src = Path(item["path"]).read_text(encoding="utf-8")
            # Execute Steps 1-3 (NEARAX construction, nax.to_vmec export, and 2% pointwise guard)
            stop_idx = src.index('print("4. Solving fixed-boundary')
            guard_script = self.tmp_dir / f"guard_{item['slug']}.py"
            guard_script.write_text(src[:stop_idx], encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(guard_script)],
                cwd=self.tmp_dir,
                env=self.env,
                check=True,
                capture_output=True,
                text=True,
            )
            err_line = [ln for ln in proc.stdout.splitlines() if "Written VMEC boundary pointwise error:" in ln]
            self.assertTrue(err_line, f"Missing guard line for {item['slug']}: {proc.stdout}")
            print(f"[Catalog VMEX guard] {item['slug']:22s} {err_line[0]}")

    @unittest.skipUnless(HAS_ESSOS, "essos not installed")
    def test_exported_makegrid_and_essos_dofs_match_ts_biot_savart_and_load_surface(self) -> None:
        import jax
        import jax.numpy as jnp
        import numpy as np
        from essos.coils import Coils, Curves
        from essos.fields import BiotSavart
        from essos.surfaces import BdotN_over_B, SurfaceRZFourier

        jax.config.update("jax_enable_x64", True)

        refine_src = (self.tmp_dir / "refine_essos_qa.py").read_text(encoding="utf-8")
        fn_start = refine_src.index("def load_base_coils_from_makegrid(")
        fn_end = refine_src.index('print("1. Loading plasma boundary')
        ns: dict = {"Path": Path, "np": np}
        exec(refine_src[fn_start:fn_end], ns)
        load_fn = ns["load_base_coils_from_makegrid"]

        dofs_fj, curr_fj = load_fn(
            self.tmp_dir / "coils.fieldjet", self.meta["fj_n_base"], self.meta["fj_order"]
        )
        curves_fj = Curves(dofs=dofs_fj, n_segments=64, nfp=self.meta["qa_nfp"], stellsym=True)
        coils_fj = Coils(curves=curves_fj, currents=curr_fj)
        bs_fj = BiotSavart(coils_fj)

        axis_pts = np.asarray(self.meta["fj_axis_pts"], dtype=float).reshape((-1, 3))
        b_essos = np.linalg.norm(np.asarray(jax.vmap(bs_fj.B)(jnp.asarray(axis_pts))), axis=-1)
        b_ts = np.asarray(self.meta["fj_b_opt_mag"], dtype=float)
        rel_diff = float(np.max(np.abs(b_essos - b_ts)) / np.mean(b_ts))
        self.assertLess(
            rel_diff,
            5e-3,
            f"ESSOS vs TS Biot-Savart on-axis |B| mismatch: {rel_diff:.4e} (check odd=sin/even=cos!)",
        )

        surface = SurfaceRZFourier.from_input_file(
            str(self.tmp_dir / "input.precise-qa"),
            ntheta=24,
            nphi=24,
            range_torus="half period",
        )
        dofs_reg, curr_reg = load_fn(
            self.tmp_dir / "coils.precise-qa", self.meta["reg_n_base"], 6
        )
        curves_reg = Curves(dofs=dofs_reg, n_segments=64, nfp=self.meta["qa_nfp"], stellsym=True)
        coils_reg = Coils(curves=curves_reg, currents=curr_reg)
        bn_essos = float(jnp.mean(jnp.abs(BdotN_over_B(surface, BiotSavart(coils_reg)))))
        self.assertLess(bn_essos, 0.05)

    @unittest.skipUnless(HAS_NEARAX or HAS_QSC, "nearax or qsc required")
    def test_nonzero_i2_field_jet_target_parity_ts_vs_python(self) -> None:
        """Verify nonzero-I2 target-formula parity (B_axis and symmetrized grad_B_axis)
        between TS and Python on the matched 51-point grid.

        Note: The emitted ESSOS refinement script evaluates NEARAX on nphi=71 points
        while the in-browser L-BFGS preview samples nEval=18 points; this test verifies
        exact formula equivalence on the matched 51-point grid.
        """
        import numpy as np

        script_src = (self.tmp_dir / "essos_fieldjet_beta_i2.py").read_text(encoding="utf-8")
        self.assertIn("I2_VAL = 0.9000000000", script_src)
        self.assertIn("I2=I2_VAL,", script_src)
        self.assertIn("0.5 * (gradB_raw + jnp.swapaxes(gradB_raw, -1, -2))", script_src)
        self.assertIn("curl-free local vacuum approximation", script_src)

        inp = self.meta["beta_inputs"]
        nfp = int(self.meta["beta_nfp"])
        if HAS_NEARAX:
            import nearax as nax

            sol = nax.Qsc(
                nfp=nfp,
                rc=inp["rc"],
                zs=inp["zs"],
                etabar=inp["etabar"],
                B0=inp["B0"],
                I2=inp["I2"],
                p2=inp["p2"],
                B2c=inp["B2c"],
                order="r2",
                nphi=51,
            )
            b_py = np.asarray(sol.B_axis, dtype=float)
            g_raw = np.asarray(sol.grad_B_axis, dtype=float)
        else:
            import qsc

            sol = qsc.Qsc(
                nfp=nfp,
                rc=inp["rc"],
                zs=inp["zs"],
                etabar=inp["etabar"],
                B0=inp["B0"],
                I2=inp["I2"],
                nphi=51,
            )
            tc = np.asarray(sol.tangent_cylindrical, dtype=float)
            phi = np.asarray(sol.phi, dtype=float)
            cp, sp = np.cos(phi), np.sin(phi)
            b_py = sol.B0 * np.column_stack(
                (tc[:, 0] * cp - tc[:, 1] * sp, tc[:, 0] * sp + tc[:, 1] * cp, tc[:, 2])
            )
            # pyqsc grad_B_tensor_cartesian() has shape (3, 3, nphi) = [derivDir, fieldComp, phi];
            # transpose to NEARAX/ESSOS convention (nphi, fieldComp, derivDir)
            g_raw = np.transpose(np.asarray(sol.grad_B_tensor_cartesian(), dtype=float), (2, 1, 0))
            sol_zero = qsc.Qsc(
                nfp=nfp,
                rc=inp["rc"],
                zs=inp["zs"],
                etabar=inp["etabar"],
                B0=inp["B0"],
                I2=0.0,
                nphi=51,
            )
            g_zero = np.transpose(np.asarray(sol_zero.grad_B_tensor_cartesian(), dtype=float), (2, 1, 0))
            g_sym_check = 0.5 * (g_raw + np.swapaxes(g_raw, -1, -2))
            # Confirm I2=0.0 would give a completely different target
            self.assertGreater(float(np.max(np.abs(g_sym_check - g_zero))), 0.5)

        g_sym_py = 0.5 * (g_raw + np.swapaxes(g_raw, -1, -2))
        b_ts = np.asarray(self.meta["beta_b_target"], dtype=float).reshape((-1, 3))
        g_sym_ts = np.asarray(self.meta["beta_sym_gradb_target"], dtype=float).reshape((-1, 3, 3))

        b_err = float(np.max(np.abs(b_py - b_ts)))
        g_err = float(np.max(np.abs(g_sym_py - g_sym_ts)))
        self.assertLess(b_err, 1e-10, f"Nonzero I2 B_target mismatch: {b_err:.3e}")
        self.assertLess(g_err, 1e-10, f"Nonzero I2 symmetrized gradB_target mismatch: {g_err:.3e}")

    @unittest.skipUnless(HAS_ESSOS, "essos not installed")
    def test_field_jet_script_preserves_input_json_and_validates_loaded_coils(self) -> None:
        import numpy as np
        from essos.coils import Coils

        script_src = (self.tmp_dir / "essos_fieldjet_qa.py").read_text(encoding="utf-8")
        self.assertIn('INITIAL_COILS_JSON = Path("essos_coils_precise-qa.json")', script_src)
        self.assertIn('OUTPUT_COILS_JSON = Path("essos_coils_precise-qa_refined.json")', script_src)
        self.assertNotIn('opt_coils.to_json("essos_coils_precise-qa.json")', script_src)
        self.assertIn("def verify_optimization_result(", script_src)
        self.assertEqual(script_src.count("\nimport math\n"), 1)

        fn_start = script_src.index("def validate_loaded_coils(")
        fn_end = script_src.index('print("1. Computing NEARAX')
        ns: dict = {"np": np}
        exec(script_src[fn_start:fn_end], ns)
        validate_fn = ns["validate_loaded_coils"]

        coils_path = self.tmp_dir / "essos_coils_precise-qa.json"
        orig_bytes = coils_path.read_bytes()
        loaded = Coils.from_json(str(coils_path))
        validate_fn(loaded, self.meta["qa_nfp"], self.meta["fj_n_base"], self.meta["fj_order"])

        # Mismatched metadata must raise ValueError
        with self.assertRaises(ValueError):
            validate_fn(loaded, self.meta["qa_nfp"] + 1, self.meta["fj_n_base"], self.meta["fj_order"])
        with self.assertRaises(ValueError):
            validate_fn(loaded, self.meta["qa_nfp"], self.meta["fj_n_base"] + 1, self.meta["fj_order"])
        with self.assertRaises(ValueError):
            validate_fn(loaded, self.meta["qa_nfp"], self.meta["fj_n_base"], self.meta["fj_order"] + 1)

        # Non-finite DOFs must raise ValueError
        bad_dofs = np.asarray(loaded.dofs, dtype=float).copy()
        bad_dofs[0] = float("nan")
        bad_coils = loaded.with_dofs(bad_dofs)
        with self.assertRaises(ValueError):
            validate_fn(bad_coils, self.meta["qa_nfp"], self.meta["fj_n_base"], self.meta["fj_order"])

        # Original input file remains untouched
        self.assertEqual(coils_path.read_bytes(), orig_bytes)

    def test_both_essos_scripts_enforce_strict_optimization_save_guards(self) -> None:
        """Planted tests (a, b, c) executed directly against verify_optimization_result
        extracted from BOTH buildNearaxEssosFieldJetScript and buildEssosVmexCoilScript.
        """
        import math
        import types
        import numpy as np

        cases = [
            (
                "essos_fieldjet_qa.py",
                "t0 = perf_counter()",
                lambda fn, res, init_val: fn(res, init_val, 250, Path("out.json"), Path("in.json")),
            ),
            (
                "refine_essos_qa.py",
                'OUTPUT_COILS_JSON = Path("essos_refined_',
                lambda fn, res, init_val: fn(res, init_val, 250, Path("out.json")),
            ),
        ]

        x_ok = np.array([1.0, 2.0, 3.0], dtype=float)
        for script_name, end_marker, invoke in cases:
            src = (self.tmp_dir / script_name).read_text(encoding="utf-8")
            start_idx = src.index("def verify_optimization_result(")
            end_idx = src.index(end_marker)
            ns: dict = {"math": math, "np": np, "Path": Path}
            exec(src[start_idx:end_idx], ns)
            guard = ns["verify_optimization_result"]

            # (a) Abnormal stop improved (status=2, ABNORMAL_TERMINATION_IN_LNSRCH, nfev=12, 2.0 -> 1.0) -> REFUSED
            res_abnormal = types.SimpleNamespace(
                x=x_ok,
                fun=1.0,
                success=False,
                status=2,
                nfev=12,
                message="ABNORMAL_TERMINATION_IN_LNSRCH",
            )
            with self.assertRaises(RuntimeError, msg=f"{script_name}: abnormal stop must be refused"):
                invoke(guard, res_abnormal, 2.0)

            # Low-nfev status=1 stop -> REFUSED
            res_low_nfev = types.SimpleNamespace(
                x=x_ok,
                fun=1.0,
                success=False,
                status=1,
                nfev=20,
                message="STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT",
            )
            with self.assertRaises(RuntimeError, msg=f"{script_name}: low-nfev stop must be refused"):
                invoke(guard, res_low_nfev, 2.0)

            # (b) Real maxfun budget stop improved (status=1, nfev=250, 2.0 -> 1.0) -> ACCEPTED
            res_budget = types.SimpleNamespace(
                x=x_ok,
                fun=1.0,
                success=False,
                status=1,
                nfev=250,
                message="STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT",
            )
            got = invoke(guard, res_budget, 2.0)
            np.testing.assert_allclose(got, x_ok)

            # (c) Unchanged success=True (2.0 -> 2.0) -> REFUSED
            res_unchanged = types.SimpleNamespace(
                x=x_ok,
                fun=2.0,
                success=True,
                status=0,
                nfev=5,
                message="CONVERGENCE: NORM_OF_PROJECTED_GRADIENT_<=_PGTOL",
            )
            with self.assertRaises(RuntimeError, msg=f"{script_name}: unchanged objective must be refused"):
                invoke(guard, res_unchanged, 2.0)

            # Clean convergence with strict improvement -> ACCEPTED
            res_clean = types.SimpleNamespace(
                x=x_ok,
                fun=0.5,
                success=True,
                status=0,
                nfev=42,
                message="CONVERGENCE: REL_REDUCTION_OF_F_<=_FACTR*EPSMCH",
            )
            got_clean = invoke(guard, res_clean, 2.0)
            np.testing.assert_allclose(got_clean, x_ok)

            # Non-finite initial/final/x -> REFUSED
            with self.assertRaises(RuntimeError):
                invoke(guard, res_clean, float("nan"))
            with self.assertRaises(RuntimeError):
                invoke(
                    guard,
                    types.SimpleNamespace(x=np.array([1.0, float("nan")]), fun=0.5, success=True, status=0, nfev=10, message="ok"),
                    2.0,
                )

    def test_augmented_script_writes_only_checked_and_improved_coils(self) -> None:
        """The minimizer is replaced, the rest is the code of the exported script.

        The model loss is x^2 with one limit x <= limit.
        """
        import math
        import types
        from time import perf_counter
        import numpy as np

        src = (self.tmp_dir / "essos_augmented_qa.py").read_text(encoding="utf-8")
        self.assertIn('METHOD = "augmented"', src)
        code = src[src.index("def verify_optimization_result("):src.index("opt_coils = init_coils.with_dofs(x_opt)")]

        def run(step, status=0, nfev=5, limit=1.0, limits=("length",)):
            def loss(x, weights, shifts):
                return float(np.sum(np.asarray(x) ** 2)) + sum(
                    weights[k] * float(np.sum(np.maximum(0.0, violation(k, limit, coils(x))[0] + shifts[k]) ** 2)) for k in limits
                )

            def violation(name, most, c):
                return np.asarray(c.dofs) / most - 1.0, 1.0

            def coils(x):
                return types.SimpleNamespace(dofs=np.asarray(x, dtype=float), with_dofs=coils)

            def minimize(f, x, args, **_):
                x = step(np.asarray(x))
                message = "EVALUATIONS EXCEEDS LIMIT" if status == 1 else "ABNORMAL" if status else "CONVERGENCE"
                return types.SimpleNamespace(x=x, fun=loss(x, *args), success=status == 0, status=status, nfev=nfev, message=message)

            fake_jax = types.SimpleNamespace(jit=lambda f: f, value_and_grad=lambda f: lambda *a: (f(*a), None))
            ns = dict(
                math=math, np=np, jnp=np, jax=fake_jax, Path=Path, perf_counter=perf_counter, minimize=minimize, loss=loss,
                violation=violation, init_coils=coils([2.0]), term_values=lambda *_: {}, METHOD="augmented", MAX_EVALUATIONS=100,
                TERMS={k: (1.0, limit) for k in limits}, LIMITS=list(limits), OUTPUT_COILS_JSON=Path("out"), INITIAL_COILS_JSON=Path("in"),
            )
            exec(code, ns)
            return float(ns["x_opt"][0])

        def halve(x):
            return x / 2

        self.assertLess(run(halve), 1.01)
        self.assertLess(run(halve, status=1, nfev=100), 1.01)
        self.assertLess(run(halve, limits=()), 2.0)
        with self.assertRaisesRegex(RuntimeError, "terminated abnormally"):
            run(halve, status=2)
        with self.assertRaisesRegex(RuntimeError, "terminated abnormally"):
            run(halve, status=1, nfev=5)
        with self.assertRaisesRegex(RuntimeError, "did not improve"):
            run(lambda x: x)
        with self.assertRaises(RuntimeError):
            run(lambda x: x + 1)
        for limit in (float("nan"), 0.0, -1.0):
            with self.assertRaisesRegex(RuntimeError, "no valid value"):
                run(halve, limit=limit)


if __name__ == "__main__":
    unittest.main()
