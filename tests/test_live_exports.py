"""Live round-trip execution tests for TypeScript-generated NEARAX, VMEX, and ESSOS exports.

Bundles and invokes the real TypeScript export functions from src/lib/wave2Exports.ts,
src/lib/coilSolver.ts, and src/lib/fieldJetCoilSolver.ts via esbuild + Node, then executes
the generated scripts and coil/boundary decks against live NEARAX, VMEX, and ESSOS.
"""

from __future__ import annotations

import json
import os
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
  formatVmecInputNamelist,
  formatMakegridCoilsFile,
}} from {json.dumps(str(ROOT / "src/lib/wave2Exports.ts"))};
import {{ solveNearAxis }} from {json.dumps(str(ROOT / "src/lib/nearAxisMath.ts"))};
import {{ solveRegcoilCoils }} from {json.dumps(str(ROOT / "src/lib/coilSolver.ts"))};
import {{
  buildFieldJetTargetFromNearAxis,
  solveFieldJetCoils,
}} from {json.dumps(str(ROOT / "src/lib/fieldJetCoilSolver.ts"))};

const outDir = {json.dumps(str(out_dir))};
const catalog = JSON.parse(fs.readFileSync({json.dumps(str(ROOT / "public/data/nearax-db-v1/catalog.json"))}, "utf8"));
const getEntry = (slug: string) => catalog.entries.find((e: any) => e.slug === slug);

const qa = getEntry("precise-qa");
const beta = getEntry("r2-section-5-3-beta");
const qiPlh = getEntry("qi-nfp1-plh-buffer");
const qiNzs = getEntry("qi-nfp1-jorge-nzs");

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
  vmecMpol: e.vmec_boundary?.mpol,
  vmecNtor: e.vmec_boundary?.ntor,
}});

// 1. NEARAX scripts (QS beta + QI buffer + QI non-zone-smoother)
fs.writeFileSync(path.join(outDir, "nearax_beta.py"), buildNearaxWave2Script(toSpec(beta)));
fs.writeFileSync(path.join(outDir, "nearax_qi_plh.py"), buildNearaxWave2Script(toSpec(qiPlh)));
fs.writeFileSync(path.join(outDir, "nearax_qi_nzs.py"), buildNearaxWave2Script(toSpec(qiNzs)));

// 2. VMEX script for precise-qa
fs.writeFileSync(path.join(outDir, "vmex_precise_qa.py"), buildVmexPythonScript(toSpec(qa)));

// 3. Field-jet coils + MAKEGRID coils.* + NEARAX+ESSOS script for precise-qa
const qaSol = solveNearAxis({{
  nfp: qa.nfp,
  rc: qa.inputs.rc,
  zs: qa.inputs.zs,
  etabar: qa.inputs.etabar,
  B0: qa.inputs.B0,
  I2: 0.0,
  nphi: 51,
}});
const fjTarget = buildFieldJetTargetFromNearAxis(qaSol, {{
  name: qa.name,
  slug: qa.slug,
  B0: qa.inputs.B0,
  etabar: qa.inputs.etabar,
  I2: 0.0,
  plasmaRadius: qa.metrics.eval_radius,
  plasmaBoundary: qa.vmec_boundary,
  nEval: 18,
}});
const fjRes = solveFieldJetCoils({{
  target: fjTarget,
  coilsPerHalfPeriod: 4,
  coilRadius: 0.34,
  fourierOrder: 4,
  maxCurvatureTarget: 6.0,
  curvatureWeight: 0.6,
  clearanceWeight: 1.0,
  maxIterations: 80,
}});
const fjMakegrid = formatMakegridCoilsFile(
  {{
    status: "ok",
    nfp: fjRes.nfp,
    coilsPerHalfPeriod: fjRes.coilsPerHalfPeriod,
    totalCoils: fjRes.totalCoils,
    coilDistance: fjRes.coilRadius,
    lambda: 0,
    netPoloidalCurrentA: fjRes.coilCurrentA * fjRes.totalCoils,
    coilCurrentA: fjRes.coilCurrentA,
    baselineBnOverB: 0,
    sheetBnOverB: 0,
    coilBnOverB: fjRes.plasmaBnOverB ?? 0,
    coilBnOverBRms: 0,
    coilBnOverBMax: 0,
    fB: 0,
    fK: 0,
    minCoilPlasmaDistance: fjRes.minCoilPlasmaDistance,
    minCoilCoilDistance: fjRes.minCoilCoilDistance,
    meanCoilLength: fjRes.meanCoilLength,
    islandLoopCount: 0,
    fallbackLoopCount: 0,
    warnings: [],
    numPotentialModes: 0,
    runtimeMs: fjRes.runtimeMs,
    windingBoundary: qa.vmec_boundary,
    coils: fjRes.coils,
    plasmaBnOverB: fjRes.plasmaBnOverBGrid,
    plasmaGridNTheta: fjRes.plasmaGridNTheta,
    plasmaGridNPhiPerPeriod: fjRes.plasmaGridNPhiPerPeriod,
  }},
  qa.slug
);
fs.writeFileSync(path.join(outDir, "coils.fieldjet"), fjMakegrid);
fs.writeFileSync(
  path.join(outDir, "essos_fieldjet_qa.py"),
  buildNearaxEssosFieldJetScript(toSpec(qa), fjRes)
);

// 4. REGCOIL coils + input.* + ESSOS refinement script
const regRes = solveRegcoilCoils({{
  plasmaBoundary: qa.vmec_boundary,
  nfp: qa.nfp,
  coilDistance: 0.25,
  coilsPerHalfPeriod: 4,
  lambda: 1e-16,
  B0: qa.inputs.B0,
}});
fs.writeFileSync(
  path.join(outDir, "input.precise-qa"),
  formatVmecInputNamelist(qa.vmec_boundary, qa.nfp, qa.name)
);
fs.writeFileSync(
  path.join(outDir, "coils.precise-qa"),
  formatMakegridCoilsFile(regRes, qa.slug)
);
fs.writeFileSync(
  path.join(outDir, "refine_essos_qa.py"),
  buildEssosVmexCoilScript(qa.name, qa.slug, regRes)
);

fs.writeFileSync(
  {json.dumps(str(meta_json))},
  JSON.stringify({{
    qa_nfp: qa.nfp,
    qa_iota: qa.metrics.iota,
    beta_iota: beta.metrics.iota,
    qi_plh_iota: qiPlh.metrics.iota,
    qi_nzs_iota: qiNzs.metrics.iota,
    fj_axis_pts: Array.from(fjTarget.axisPoints),
    fj_b_opt_mag: Array.from(fjRes.bOptimizedMag),
    fj_n_base: fjRes.coilsPerHalfPeriod,
    fj_order: fjRes.fourierOrder,
    reg_n_base: regRes.coilsPerHalfPeriod,
    reg_coil_bn: regRes.coilBnOverB,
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

    @unittest.skipUnless(HAS_NEARAX and HAS_VMEX, "nearax and vmex required")
    def test_exported_vmex_script_executes_full_solve(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(self.tmp_dir / "vmex_precise_qa.py")],
            cwd=self.tmp_dir,
            env=self.env,
            check=True,
            capture_output=True,
            text=True,
        )
        out = proc.stdout
        self.assertIn("VMEX converged: True", out)
        self.assertIn("Aspect ratio:", out)
        self.assertIn("Plasma volume [m^3]:", out)
        # Verify opposite sign convention note and numerical signs
        iotaf_line = [ln for ln in out.splitlines() if "VMEX edge iotaf" in ln][0]
        iotaf_val = float(iotaf_line.split(":")[-1].strip())
        # precise-qa has positive NEARAX iota (+0.4226) and negative VMEC iotaf (-0.426)
        self.assertLess(iotaf_val, 0.0)

    @unittest.skipUnless(HAS_ESSOS, "essos not installed")
    def test_exported_makegrid_and_essos_dofs_match_ts_biot_savart_and_load_surface(self) -> None:
        import jax
        import jax.numpy as jnp
        import numpy as np
        from essos.coils import Coils, Curves
        from essos.fields import BiotSavart
        from essos.surfaces import BdotN_over_B, SurfaceRZFourier

        jax.config.update("jax_enable_x64", True)

        # Extract the exact load_base_coils_from_makegrid function from the generated ESSOS script
        refine_src = (self.tmp_dir / "refine_essos_qa.py").read_text(encoding="utf-8")
        fn_start = refine_src.index("def load_base_coils_from_makegrid(")
        fn_end = refine_src.index('print("1. Loading plasma boundary')
        ns: dict = {"Path": Path, "np": np}
        exec(refine_src[fn_start:fn_end], ns)
        load_fn = ns["load_base_coils_from_makegrid"]

        # 1. Verify Field-Jet MAKEGRID coils.* loaded into ESSOS reproduce TS Biot-Savart |B| on axis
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

        # 2. Verify REGCOIL input.* loads via SurfaceRZFourier.from_input_file and gives low <|B.n|>/<|B|>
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


if __name__ == "__main__":
    unittest.main()
