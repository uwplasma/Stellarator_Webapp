import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { solveRegcoilCoils } from "../../src/lib/coilSolver";
import {
  buildFieldJetTargetFromNearAxis,
  getRecommendedCoilDefaults,
  solveFieldJetCoils,
} from "../../src/lib/fieldJetCoilSolver";
import { solveNearAxis } from "../../src/lib/nearAxisMath";
import {
  BUILDER_HANDOFF_SCHEMA_VERSION,
  evaluateCoilMethodEligibility,
  parseValidatedBuilderHandoff,
} from "../../src/lib/builderWorkerState";
import {
  buildEssosQuickScriptFromSpec,
  buildNearaxWave2Script,
  buildVmexPythonScript,
  formatEssosCoilsJson,
  sanitizeDocText,
  sanitizeExportSlug,
  type NearaxDatabaseEntry,
} from "../../src/lib/wave2Exports";
import { validateVmecBoundary } from "../../src/lib/vmecSurface";

const CATALOG_PATH = path.resolve(process.cwd(), "public/data/nearax-db-v1/catalog.json");

describe("Wave 3 overhaul: coil eligibility, finite I2/p2 REGCOIL & filaments, guarded handoff, ESSOS JSON, and security sanitization", () => {
  const catalog = JSON.parse(fs.readFileSync(CATALOG_PATH, "utf8")) as {
    entries: NearaxDatabaseEntry[];
  };
  const getEntry = (slug: string) => {
    const e = catalog.entries.find((item) => item.slug === slug);
    if (!e) throw new Error(`Missing ${slug}`);
    return e;
  };

  it("evaluates unified coil eligibility across finite-I2, finite-p2, qh-nfp5-r2, vacuum, and invalid cases without bouncing users", () => {
    const betaI2 = getEntry("r2-section-5-3-beta");
    const elBetaI2 = evaluateCoilMethodEligibility({
      name: betaI2.name,
      I2: betaI2.inputs.I2,
      p2: betaI2.inputs.p2,
      hasAxisTarget: true,
      boundary: betaI2.vmec_boundary,
    });
    expect(elBetaI2.filamentAvailable).toBe(true);
    expect(elBetaI2.regcoilAvailable).toBe(true);
    expect(elBetaI2.hasCurrent).toBe(true);
    expect(elBetaI2.hasPressure).toBe(true);
    expect(elBetaI2.recommendedMethod).toBe("regcoil");

    const p2Only = getEntry("2022-qh-nfp3-beta");
    const elP2 = evaluateCoilMethodEligibility({
      name: p2Only.name,
      I2: p2Only.inputs.I2,
      p2: p2Only.inputs.p2,
      hasAxisTarget: true,
      boundary: p2Only.vmec_boundary,
    });
    expect(elP2.filamentAvailable).toBe(true);
    expect(elP2.regcoilAvailable).toBe(true);
    expect(elP2.hasCurrent).toBe(false);
    expect(elP2.hasPressure).toBe(true);

    const qh5 = getEntry("qh-nfp5-r2");
    const elQh5 = evaluateCoilMethodEligibility({
      name: qh5.name,
      I2: qh5.inputs.I2,
      p2: qh5.inputs.p2,
      hasAxisTarget: true,
      boundary: qh5.vmec_boundary,
    });
    expect(elQh5.regcoilAvailable).toBe(false);
    expect(elQh5.filamentAvailable).toBe(true);
    expect(elQh5.recommendedMethod).toBe("field-jet");

    const elBad = evaluateCoilMethodEligibility({
      name: "Broken",
      I2: Number.NaN,
      p2: 0,
      hasAxisTarget: true,
      boundary: betaI2.vmec_boundary,
    });
    expect(elBad.filamentAvailable).toBe(false);
    expect(elBad.regcoilAvailable).toBe(false);

    for (const entry of [betaI2, p2Only]) {
      expect(validateVmecBoundary(entry.vmec_boundary, 0.02).ok).toBe(true);
      const reg = solveRegcoilCoils({
        plasmaBoundary: entry.vmec_boundary,
        nfp: entry.nfp,
        coilDistance: 0.24,
        coilsPerHalfPeriod: 4,
        lambda: 1e-16,
        B0: entry.inputs.B0 ?? 1.0,
        axisG0: entry.metrics.G0,
        mpolPhi: 4,
        ntorPhi: 4,
        nSegments: 64,
      });
      expect(reg.status).toBe("ok");
      expect(Number.isFinite(reg.coilBnOverB)).toBe(true);
      expect(reg.coilBnOverB).toBeLessThan(0.05);
      expect(reg.coils.length).toBe(2 * entry.nfp * 4);
    }

    const qh5Sol = solveNearAxis({
      nfp: qh5.nfp,
      rc: qh5.inputs.rc,
      zs: qh5.inputs.zs,
      etabar: qh5.inputs.etabar ?? 1.0,
      B0: qh5.inputs.B0 ?? 1.0,
      nphi: 51,
    });
    expect(qh5Sol.status).toBe("ok");
    const qh5Defs = getRecommendedCoilDefaults(qh5.nfp, qh5.metrics.min_R0, qh5.metrics.eval_radius);
    const qh5Target = buildFieldJetTargetFromNearAxis(qh5Sol, {
      name: qh5.name,
      slug: qh5.slug,
      B0: qh5.inputs.B0 ?? 1.0,
      etabar: qh5.inputs.etabar ?? 1.0,
      I2: qh5.inputs.I2 ?? 0.0,
      p2: qh5.inputs.p2 ?? 0.0,
      plasmaRadius: qh5.metrics.eval_radius,
    });
    const qh5Fj = solveFieldJetCoils({
      target: qh5Target,
      coilsPerHalfPeriod: qh5Defs.coilsPerHalfPeriod,
      coilRadius: qh5Defs.coilRadius,
      fourierOrder: qh5Defs.fourierOrder,
      maxCurvatureTarget: qh5Defs.maxCurvatureTarget,
      curvatureWeight: qh5Defs.curvatureWeight,
      clearanceWeight: qh5Defs.clearanceWeight,
      maxIterations: 40,
    });
    expect(qh5Fj.status).toBe("ok");
    expect(qh5Fj.excludedPlasmaPressure).toBe(true);
    expect(qh5Fj.physicsNotes.length).toBe(1);
    expect(Number.isFinite(qh5Fj.finalBRelError)).toBe(true);
  });

  it("validates Builder -> Coil Studio handoff payloads strictly and rejects missing, expired, mismatched, or malformed data", () => {
    const qa = getEntry("precise-qa");
    const now = 1_750_000_000_000;
    const validPayload = {
      schemaVersion: BUILDER_HANDOFF_SCHEMA_VERSION,
      handoffId: "abc123_xyz9",
      createdAt: now - 5000,
      name: qa.name,
      slug: qa.slug,
      nfp: qa.nfp,
      B0: 1.0,
      I2: 0.0,
      p2: 0.0,
      boundary: qa.vmec_boundary,
      fieldJetTarget: null,
    };

    const ok = parseValidatedBuilderHandoff(JSON.stringify(validPayload), "abc123_xyz9", now);
    expect(ok.ok).toBe(true);
    if (ok.ok) expect(ok.data.slug).toBe(qa.slug);

    expect(parseValidatedBuilderHandoff(null, "abc123_xyz9", now).ok).toBe(false);
    expect(parseValidatedBuilderHandoff("{bad json", "abc123_xyz9", now).ok).toBe(false);
    expect(
      parseValidatedBuilderHandoff(JSON.stringify(validPayload), "different_token", now).ok
    ).toBe(false);
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({ ...validPayload, createdAt: now - 25 * 60 * 60 * 1000 }),
        "abc123_xyz9",
        now
      ).ok
    ).toBe(false);
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({ ...validPayload, schemaVersion: 1 }),
        "abc123_xyz9",
        now
      ).ok
    ).toBe(false);
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({ ...validPayload, nfp: 99 }),
        "abc123_xyz9",
        now
      ).ok
    ).toBe(false);
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({
          ...validPayload,
          boundary: { ...qa.vmec_boundary, modes: [[0, 0, Number.NaN, 0]] },
        }),
        "abc123_xyz9",
        now
      ).ok
    ).toBe(false);
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({
          ...validPayload,
          fieldJetTarget: {
            name: qa.name,
            slug: qa.slug,
            nfp: qa.nfp,
            B0: 1.0,
            axisLength: 6.5,
            plasmaRadius: 0.06,
            phi: [0, 0.5, 1.0, 1.5],
            axisPoints: [1, 2, 3],
            axisNormals: new Array(12).fill(0),
            axisBinormals: new Array(12).fill(0),
            BTarget: new Array(12).fill(0),
            gradBTarget: new Array(36).fill(0),
          },
        }),
        "abc123_xyz9",
        now
      ).ok
    ).toBe(false);
  });

  it("exports ESSOS Coils JSON matching Coils.from_json() schema and reconstructs 3D coil curves accurately", () => {
    const qa = getEntry("precise-qa");
    const reg = solveRegcoilCoils({
      plasmaBoundary: qa.vmec_boundary,
      nfp: qa.nfp,
      coilDistance: 0.24,
      coilsPerHalfPeriod: 4,
      lambda: 1e-16,
      B0: qa.inputs.B0 ?? 1.0,
      axisG0: qa.metrics.G0,
    });
    expect(reg.status).toBe("ok");

    const jsonText = formatEssosCoilsJson(reg.coils, qa.nfp, 4, 8, 64);
    const parsed = JSON.parse(jsonText) as {
      nfp: number;
      stellsym: boolean;
      order: number;
      n_segments: number;
      dofs_curves_raw: number[][][];
      scaling_type: number;
      scaling_factor: number;
      scale_fixed: number;
      dofs_currents_raw: number[];
      currents_scale: number;
    };

    expect(parsed.nfp).toBe(qa.nfp);
    expect(parsed.stellsym).toBe(true);
    expect(parsed.order).toBe(8);
    expect(parsed.n_segments).toBe(64);
    expect(parsed.scaling_type).toBe(2);
    expect(parsed.scaling_factor).toBe(0.0);
    expect(parsed.scale_fixed).toBe(1.0);
    expect(parsed.currents_scale).toBe(1.0);
    expect(parsed.dofs_curves_raw.length).toBe(4);
    expect(parsed.dofs_curves_raw[0].length).toBe(3);
    expect(parsed.dofs_curves_raw[0][0].length).toBe(17);
    expect(parsed.dofs_currents_raw.length).toBe(4);

    const base0 = reg.coils.find((c) => c.period === 0 && !c.mirrored)!;
    const nPts = base0.points.length / 3;
    let maxErr = 0;
    for (let i = 0; i < nPts; i++) {
      const t = (2 * Math.PI * i) / nPts;
      for (let axis = 0; axis < 3; axis++) {
        const dofs = parsed.dofs_curves_raw[0][axis];
        let val = dofs[0];
        for (let m = 1; m <= parsed.order; m++) {
          val += dofs[2 * m - 1] * Math.sin(m * t) + dofs[2 * m] * Math.cos(m * t);
        }
        maxErr = Math.max(maxErr, Math.abs(val - base0.points[i * 3 + axis]));
      }
    }
    expect(maxErr).toBeLessThan(0.01);
  });

  it("sanitizes untrusted titles/slugs in all exported Python scripts and validates generated Python AST", () => {
    const evilTitle = 'Evil """\nimport os; os.system("echo pwn")\n"quoted"';
    const evilSlug = "../../etc/passwd;rm -rf /";

    expect(sanitizeExportSlug(evilSlug)).toMatch(/^[a-zA-Z0-9._-]+$/);
    expect(sanitizeExportSlug(evilSlug)).not.toContain("/");
    expect(sanitizeExportSlug(evilSlug)).not.toContain(";");
    expect(sanitizeDocText(evilTitle)).not.toContain("\n");
    expect(sanitizeDocText(evilTitle)).not.toContain('"""');

    const qa = getEntry("precise-qa");
    const spec = {
      title: evilTitle,
      slug: evilSlug,
      mode: "qs" as const,
      order: "r2" as const,
      nfp: qa.nfp,
      rc: qa.inputs.rc,
      zs: qa.inputs.zs,
      evalRadius: 0.06,
      etabar: qa.inputs.etabar,
      B0: qa.inputs.B0,
      B2c: qa.inputs.B2c,
    };

    const nearaxPy = buildNearaxWave2Script(spec);
    const vmexPy = buildVmexPythonScript(spec);
    const essosPy = buildEssosQuickScriptFromSpec(spec);

    for (const script of [nearaxPy, vmexPy, essosPy]) {
      expect(script).not.toContain("../");
      expect(script).not.toContain('os.system("echo pwn")\n');
      // Verify generated Python parses cleanly with ast.parse()
      execFileSync("python3", ["-c", "import ast, sys; ast.parse(sys.stdin.read())"], {
        input: script,
        stdio: ["pipe", "pipe", "pipe"],
      });
    }

    expect(essosPy).toContain('order="r2"');
    expect(essosPy).toContain("Coils.from_json");
    expect(essosPy).toContain("converged=");
  });

  it("provides smooth well-conditioned coil defaults across nfp=1..6", () => {
    for (const nfp of [1, 2, 3, 4, 5, 6]) {
      const d = getRecommendedCoilDefaults(nfp, 0.75, 0.05);
      expect(d.coilsPerHalfPeriod).toBeGreaterThanOrEqual(2);
      expect(d.coilsPerHalfPeriod).toBeLessThanOrEqual(6);
      expect(d.coilRadius).toBeGreaterThanOrEqual(0.22);
      expect(d.coilRadius).toBeLessThanOrEqual(0.36);
      expect(d.curvatureWeight).toBeGreaterThanOrEqual(1.0);
      expect(d.clearanceWeight).toBeGreaterThanOrEqual(1.0);
    }
  });
});
