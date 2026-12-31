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
  configDetailSolveKey,
  evaluateCoilMethodEligibility,
  parseValidatedBuilderHandoff,
  reconcileConfigDetailState,
  resolveBuilderModeSwitchMetadata,
} from "../../src/lib/builderWorkerState";
import { buildNearaxPythonScript, builderSpecToJson } from "../../src/lib/exportFormats";
import {
  buildEssosQuickScriptFromSpec,
  buildNearaxEssosFieldJetScript,
  buildNearaxWave2Script,
  buildVmexPythonScript,
  formatEssosCoilsJson,
  formatVmecInputNamelist,
  sanitizeDocText,
  sanitizeExportSlug,
  type NearaxDatabaseEntry,
  type NearaxScriptSpec,
} from "../../src/lib/wave2Exports";
import { formatAxisTick } from "../../src/islands/DiagnosticChart";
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
    expect(qh5Fj.physicsNotes.some((n) => n.includes("This design has pressure"))).toBe(true);
    expect(Number.isFinite(qh5Fj.finalBRelError)).toBe(true);
  });

  it("validates Builder -> Coil Studio handoff payloads strictly and rejects missing, empty, expired, mismatched, or malformed data", () => {
    const qa = getEntry("precise-qa");
    const now = 1_750_000_000_000;
    const validScriptSpec: NearaxScriptSpec = {
      title: qa.name,
      slug: qa.slug,
      mode: "qs",
      order: qa.order,
      nfp: qa.nfp,
      rc: qa.inputs.rc,
      zs: qa.inputs.zs,
      evalRadius: qa.metrics.eval_radius,
      etabar: qa.inputs.etabar,
      B0: qa.inputs.B0,
      I2: 0.0,
      p2: 0.0,
      B2c: qa.inputs.B2c,
      B2s: 0.0,
      sigma0: 0.0,
      vmecMpol: qa.vmec_boundary.mpol,
      vmecNtor: qa.vmec_boundary.ntor,
    };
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
      scriptSpec: validScriptSpec,
      fieldJetTarget: null,
    };

    const ok = parseValidatedBuilderHandoff(JSON.stringify(validPayload), "abc123_xyz9", now, {
      requireHandoffId: true,
    });
    expect(ok.ok).toBe(true);
    if (ok.ok) {
      expect(ok.data.slug).toBe(qa.slug);
      expect(ok.data.scriptSpec.slug).toBe(qa.slug);
    }

    // Explicit ?source=builder MUST require a nonempty exact handoff token
    expect(
      parseValidatedBuilderHandoff(JSON.stringify(validPayload), null, now, {
        requireHandoffId: true,
      }).ok
    ).toBe(false);
    expect(
      parseValidatedBuilderHandoff(JSON.stringify(validPayload), "", now, {
        requireHandoffId: true,
      }).ok
    ).toBe(false);
    expect(
      parseValidatedBuilderHandoff(JSON.stringify(validPayload), "", now).ok
    ).toBe(false);
    expect(
      parseValidatedBuilderHandoff(JSON.stringify(validPayload), "   ", now, {
        requireHandoffId: true,
      }).ok
    ).toBe(false);

    expect(parseValidatedBuilderHandoff(null, "abc123_xyz9", now).ok).toBe(false);
    expect(parseValidatedBuilderHandoff("{bad json", "abc123_xyz9", now).ok).toBe(false);
    expect(
      parseValidatedBuilderHandoff(JSON.stringify(validPayload), "different_token", now, {
        requireHandoffId: true,
      }).ok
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

    // Complete boundary validation: missing metadata, invalid (m, n), non-finite entries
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
          boundary: { ...qa.vmec_boundary, raxis_cc: [] },
        }),
        "abc123_xyz9",
        now
      ).ok
    ).toBe(false);
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({
          ...validPayload,
          boundary: { ...qa.vmec_boundary, modes: [[99, 0, 1.0, 0.0]] },
        }),
        "abc123_xyz9",
        now
      ).ok
    ).toBe(false);

    // Planted Case (a): deleting convergence & reconstruction error evidence fields MUST fail both handoff and REGCOIL eligibility
    const strippedBoundary = { ...qa.vmec_boundary };
    delete strippedBoundary.max_R_error;
    delete strippedBoundary.max_Z_error;
    delete strippedBoundary.max_reconstruction_error;
    delete strippedBoundary.rel_reconstruction_error;
    delete strippedBoundary.toroidal_angle_converged;
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({ ...validPayload, boundary: strippedBoundary }),
        "abc123_xyz9",
        now,
        { requireHandoffId: true }
      ).ok
    ).toBe(false);
    expect(validateVmecBoundary(strippedBoundary, 0.02).ok).toBe(false);
    expect(
      evaluateCoilMethodEligibility({
        name: qa.name,
        I2: 0.0,
        p2: 0.0,
        hasAxisTarget: true,
        boundary: strippedBoundary,
      }).regcoilAvailable
    ).toBe(false);

    // Planted Case (b): huge max_reconstruction_error (0.3752*r) with stale rel_reconstruction_error (0.001) MUST be rejected
    const staleRelBoundary = {
      ...qa.vmec_boundary,
      max_reconstruction_error: 0.3752 * qa.vmec_boundary.r,
      rel_reconstruction_error: 0.001,
    };
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({ ...validPayload, boundary: staleRelBoundary }),
        "abc123_xyz9",
        now,
        { requireHandoffId: true }
      ).ok
    ).toBe(false);
    expect(validateVmecBoundary(staleRelBoundary, 0.02).ok).toBe(false);
    expect(
      evaluateCoilMethodEligibility({
        name: qa.name,
        I2: 0.0,
        p2: 0.0,
        hasAxisTarget: true,
        boundary: staleRelBoundary,
      }).regcoilAvailable
    ).toBe(false);

    // Inconsistent max_reconstruction_error < max(max_R_error, max_Z_error) MUST be rejected
    const underReportedRecon = {
      ...qa.vmec_boundary,
      max_R_error: 0.01,
      max_Z_error: 0.005,
      max_reconstruction_error: 0.001,
      rel_reconstruction_error: 0.001 / qa.vmec_boundary.r,
    };
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({ ...validPayload, boundary: underReportedRecon }),
        "abc123_xyz9",
        now,
        { requireHandoffId: true }
      ).ok
    ).toBe(false);
    expect(validateVmecBoundary(underReportedRecon, 0.02).ok).toBe(false);

    // Missing max_R_error / max_Z_error MUST also fail shared validateVmecBoundary
    const missingRZ = { ...qa.vmec_boundary };
    delete missingRZ.max_R_error;
    delete missingRZ.max_Z_error;
    expect(validateVmecBoundary(missingRZ, 0.02).ok).toBe(false);

    // Valid handoff with minR0 and minLGradB passes cleanly
    const withMinR0 = parseValidatedBuilderHandoff(
      JSON.stringify({ ...validPayload, minR0: 0.72, minLGradB: 0.65 }),
      "abc123_xyz9",
      now,
      { requireHandoffId: true }
    );
    expect(withMinR0.ok).toBe(true);
    if (withMinR0.ok) {
      expect(withMinR0.data.minR0).toBeCloseTo(0.72, 10);
      expect(withMinR0.data.minLGradB).toBeCloseTo(0.65, 10);
    }

    // Complete scriptSpec validation: missing, invalid enums, mismatched slug/nfp/I2/p2
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({ ...validPayload, scriptSpec: undefined }),
        "abc123_xyz9",
        now
      ).ok
    ).toBe(false);
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({
          ...validPayload,
          scriptSpec: { ...validScriptSpec, slug: "other-slug" },
        }),
        "abc123_xyz9",
        now
      ).ok
    ).toBe(false);
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({
          ...validPayload,
          scriptSpec: { ...validScriptSpec, nfp: qa.nfp + 1 },
        }),
        "abc123_xyz9",
        now
      ).ok
    ).toBe(false);
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({
          ...validPayload,
          scriptSpec: { ...validScriptSpec, I2: 0.9 },
        }),
        "abc123_xyz9",
        now
      ).ok
    ).toBe(false);
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({
          ...validPayload,
          scriptSpec: { ...validScriptSpec, p2: -1e5 },
        }),
        "abc123_xyz9",
        now
      ).ok
    ).toBe(false);
    expect(
      parseValidatedBuilderHandoff(
        JSON.stringify({
          ...validPayload,
          scriptSpec: { ...validScriptSpec, mode: "qi", order: "r1", omn_method: 'evil";import os' },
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
      expect((script.match(/^import math$/gm) ?? []).length).toBeLessThanOrEqual(1);
      // Verify generated Python parses cleanly with ast.parse()
      execFileSync("python3", ["-c", "import ast, sys; ast.parse(sys.stdin.read())"], {
        input: script,
        stdio: ["pipe", "pipe", "pipe"],
      });
    }

    expect(essosPy).toContain('order="r2"');
    expect(essosPy).toContain("Coils.from_json");
    expect(essosPy).toContain("converged=");
    expect(essosPy).toContain("validate_loaded_coils");
    expect(essosPy).toContain("_refined.json");
    // Standalone quick script must NEVER print fabricated browser preview metrics
    expect(essosPy).not.toContain("Browser Near-Axis Filament L-BFGS result");
    expect(essosPy).not.toContain("10.00% -> 1.00%");
    expect(essosPy).toContain("no browser coil preview was run");
  });

  it("preserves real nonzero I2, symmetrizes grad_B_axis, and protects input JSON in generated ESSOS+NEARAX scripts", () => {
    const beta = getEntry("r2-section-5-3-beta");
    expect(beta.inputs.I2).toBeCloseTo(0.9, 8);
    const betaSol = solveNearAxis({
      nfp: beta.nfp,
      rc: beta.inputs.rc,
      zs: beta.inputs.zs,
      etabar: beta.inputs.etabar ?? 1.0,
      B0: beta.inputs.B0 ?? 1.0,
      I2: beta.inputs.I2 ?? 0.0,
      nphi: 51,
    });
    const betaTarget = buildFieldJetTargetFromNearAxis(betaSol, {
      name: beta.name,
      slug: beta.slug,
      B0: beta.inputs.B0 ?? 1.0,
      etabar: beta.inputs.etabar ?? 1.0,
      I2: beta.inputs.I2 ?? 0.0,
      p2: beta.inputs.p2 ?? 0.0,
      plasmaRadius: beta.metrics.eval_radius,
    });
    const betaFj = solveFieldJetCoils({
      target: betaTarget,
      coilsPerHalfPeriod: 4,
      coilRadius: 0.34,
      fourierOrder: 4,
      maxCurvatureTarget: 5.5,
      curvatureWeight: 1.0,
      clearanceWeight: 1.4,
      maxIterations: 25,
    });
    const script = buildNearaxEssosFieldJetScript(
      {
        title: beta.name,
        slug: beta.slug,
        mode: "qs",
        order: "r2",
        nfp: beta.nfp,
        rc: beta.inputs.rc,
        zs: beta.inputs.zs,
        evalRadius: beta.metrics.eval_radius,
        etabar: beta.inputs.etabar,
        B0: beta.inputs.B0,
        I2: beta.inputs.I2,
        p2: beta.inputs.p2,
        B2c: beta.inputs.B2c,
      },
      betaFj
    );

    expect(script).toContain("I2_VAL = 0.9000000000");
    expect(script).toContain("I2=I2_VAL,");
    expect(script).not.toContain("I2=0.0,");
    expect(script).toContain("0.5 * (gradB_raw + jnp.swapaxes(gradB_raw, -1, -2))");
    expect(script).toContain("curl-free local vacuum approximation");
    expect(script).toContain("not a full subtraction");
    expect(script).toContain('INITIAL_COILS_JSON = Path("essos_coils_r2-section-5-3-beta.json")');
    expect(script).toContain('OUTPUT_COILS_JSON = Path("essos_coils_r2-section-5-3-beta_refined.json")');
    expect(script).toContain("validate_loaded_coils(init_coils, NFP, N_COILS, FOURIER_ORDER)");
    expect(script).toContain("def verify_optimization_result(");
    expect(script).toContain("if not (final_loss < init_loss):");
    expect(script).toContain("TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT");
    expect(script).toContain("Browser Near-Axis Filament L-BFGS result:");
    expect(script).not.toContain('opt_coils.to_json("essos_coils_r2-section-5-3-beta.json")');
    expect((script.match(/^import math$/gm) ?? []).length).toBe(1);

    execFileSync("python3", ["-c", "import ast, sys; ast.parse(sys.stdin.read())"], {
      input: script,
      stdio: ["pipe", "pipe", "pipe"],
    });
  });

  it("handles ConfigDetail (a) delayed worker response on radius change, (b) clamped mesh.rEval display, and (c) r2->r1 fallback without false r2 export", () => {
    const qa = getEntry("precise-qa");
    const row = {
      id: 60052,
      nfp: 2,
      rc1: 0.15,
      rc2: 0.01,
      rc3: 0.0,
      zs1: -0.15,
      zs2: 0.01,
      zs3: 0.0,
      etabar: 0.9,
      B2c: -0.1,
      p2: -1e5,
      r_singularity: 0.10,
      iota: 0.42,
      max_elongation: 2.1,
      min_L_grad_B: 0.65,
      B20_variation: 0.05,
      beta: 0.01,
      DMerc_times_r2: 0.0,
    };
    const makeMesh = (rEval: number) => ({
      positions: new Float32Array(0),
      normals: new Float32Array(0),
      indices: new Uint32Array(0),
      bMag: new Float32Array(0),
      axisPositions: new Float32Array(0),
      nPhiTotal: 0,
      nTheta: 0,
      crossSections: [],
      rEval,
      bMin: 0.9,
      bMax: 1.1,
    });

    // (a) Delayed worker response during radius change (0.05 -> 0.03)
    const keyOld = configDetailSolveKey(row.id, 0.05);
    const keyNew = configDetailSolveKey(row.id, 0.03);
    const acceptedOld = {
      key: keyOld,
      requestId: 1,
      status: "ok" as const,
      solution: { order: "r2" as const },
      mesh: makeMesh(0.05),
      boozer: null,
      vmecBoundary: qa.vmec_boundary,
      vmecBoundaryError: null,
      fieldJetTarget: null,
      validityWarnings: [],
      fellBackToR1: false,
      r2FailureReason: null,
      reason: null,
    };
    const pendingNew = reconcileConfigDetailState(row, acceptedOld, keyNew, 0.03);
    expect(pendingNew.isCurrent).toBe(false);
    expect(pendingNew.isSolving).toBe(true);
    expect(pendingNew.canTransferToCoils).toBe(false);
    expect(pendingNew.canExportScripts).toBe(false);
    expect(pendingNew.scriptSpec).toBeNull();
    expect(pendingNew.vmecBoundary).toBeNull();

    // (b) Clamped slider radius (requested 0.85*r_sing = 0.085, worker mesh clamped to 0.78*r_sing = 0.078)
    const reqClamped = 0.085;
    const keyClamped = configDetailSolveKey(row.id, reqClamped);
    const acceptedClamped = {
      key: keyClamped,
      requestId: 2,
      status: "ok" as const,
      solution: { order: "r2" as const },
      mesh: makeMesh(0.078),
      boozer: null,
      vmecBoundary: qa.vmec_boundary,
      vmecBoundaryError: null,
      fieldJetTarget: null,
      validityWarnings: [],
      fellBackToR1: false,
      r2FailureReason: null,
      reason: null,
    };
    const clampedState = reconcileConfigDetailState(row, acceptedClamped, keyClamped, reqClamped);
    expect(clampedState.isCurrent).toBe(true);
    expect(clampedState.evaluatedRadius).toBeCloseTo(0.078, 6);
    expect(clampedState.wasRadiusClamped).toBe(true);
    expect(clampedState.warnings.some((w) => w.includes("0.0780") && w.includes("0.0850"))).toBe(true);
    expect(clampedState.scriptSpec?.evalRadius).toBeCloseTo(0.078, 6);

    // (c) r2 failure falling back to r1 MUST NOT falsely export as r2
    const keyFallback = configDetailSolveKey(row.id, 0.04);
    const acceptedFallback = {
      key: keyFallback,
      requestId: 3,
      status: "ok" as const,
      solution: { order: "r1" as const },
      mesh: makeMesh(0.04),
      boozer: null,
      vmecBoundary: qa.vmec_boundary,
      vmecBoundaryError: null,
      fieldJetTarget: null,
      validityWarnings: [],
      fellBackToR1: true,
      r2FailureReason: "2nd-order linear solve singular",
      reason: null,
    };
    const fbState = reconcileConfigDetailState(row, acceptedFallback, keyFallback, 0.04);
    expect(fbState.isCurrent).toBe(true);
    expect(fbState.fellBackToR1).toBe(true);
    expect(fbState.acceptedOrder).toBe("r1");
    expect(fbState.scriptSpec?.order).toBe("r1");
    expect(fbState.scriptSpec?.B2c).toBe(0);
    expect(fbState.scriptSpec?.p2).toBe(0);
    expect(fbState.warnings.some((w) => w.includes("1st-order"))).toBe(true);
    const fbEssosScript = buildEssosQuickScriptFromSpec(fbState.scriptSpec!);
    expect(fbEssosScript).toContain('order="r1"');
    expect(fbEssosScript).not.toContain('order="r2"');
    const fbNearaxScript = buildNearaxPythonScript(row, {
      order: fbState.acceptedOrder!,
      evalRadius: fbState.evaluatedRadius!,
    });
    expect(fbNearaxScript).toContain('order="r1"');
    expect(fbNearaxScript).not.toContain('order="r2"');
  });

  it("computes exact all-pairs min coil-to-coil gap across all field periods on 2022-qh-nfp2 and computes REGCOIL peak curvature", () => {
    const qh2 = getEntry("2022-qh-nfp2");
    const bruteForceMinGap = (coils: Array<{ points: Float32Array }>) => {
      let minD2 = Number.POSITIVE_INFINITY;
      for (let i = 0; i < coils.length; i++) {
        const pi = coils[i].points;
        const ni = pi.length / 3;
        for (let j = i + 1; j < coils.length; j++) {
          const pj = coils[j].points;
          const nj = pj.length / 3;
          for (let a = 0; a < ni; a++) {
            const ax = pi[a * 3], ay = pi[a * 3 + 1], az = pi[a * 3 + 2];
            for (let b = 0; b < nj; b++) {
              const dx = ax - pj[b * 3], dy = ay - pj[b * 3 + 1], dz = az - pj[b * 3 + 2];
              const d2 = dx * dx + dy * dy + dz * dz;
              if (d2 < minD2) minD2 = d2;
            }
          }
        }
      }
      return Math.sqrt(minD2);
    };

    const sol = solveNearAxis({
      nfp: qh2.nfp,
      rc: qh2.inputs.rc,
      zs: qh2.inputs.zs,
      etabar: qh2.inputs.etabar ?? 1.0,
      B0: qh2.inputs.B0 ?? 1.0,
      nphi: 51,
    });
    const target = buildFieldJetTargetFromNearAxis(sol, {
      name: qh2.name,
      slug: qh2.slug,
      B0: qh2.inputs.B0 ?? 1.0,
      etabar: qh2.inputs.etabar ?? 1.0,
      plasmaRadius: qh2.metrics.eval_radius,
      plasmaBoundary: qh2.vmec_boundary,
    });
    const fjRes = solveFieldJetCoils({
      target,
      coilsPerHalfPeriod: 2,
      coilRadius: 0.34,
      fourierOrder: 4,
      maxCurvatureTarget: 5.5,
      curvatureWeight: 1.0,
      clearanceWeight: 1.4,
      maxIterations: 40,
    });
    expect(fjRes.status).toBe("ok");
    expect(Math.abs(fjRes.minCoilCoilDistance - bruteForceMinGap(fjRes.coils))).toBeLessThan(1e-12);

    const regRes = solveRegcoilCoils({
      plasmaBoundary: qh2.vmec_boundary,
      nfp: qh2.nfp,
      coilDistance: 0.22,
      coilsPerHalfPeriod: 4,
      lambda: Math.pow(10, -14.5),
      B0: qh2.inputs.B0 ?? 1.0,
      axisG0: qh2.metrics.G0,
    });
    expect(regRes.status).toBe("ok");
    expect(Math.abs(regRes.minCoilCoilDistance - bruteForceMinGap(regRes.coils))).toBeLessThan(1e-12);
    expect(Number.isFinite(regRes.maxCurvature)).toBe(true);
    expect(regRes.maxCurvature).toBeGreaterThan(0);

    // Tight lambda on smooth QI nfp=2 produces kinked coils and must trigger curvature warning
    const qi2 = getEntry("qi-nfp2-smooth");
    const kinked = solveRegcoilCoils({
      plasmaBoundary: qi2.vmec_boundary,
      nfp: qi2.nfp,
      coilDistance: 0.22,
      coilsPerHalfPeriod: 4,
      lambda: 1e-16,
      B0: qi2.inputs.B0_vals?.[0] ?? 1.0,
      axisG0: qi2.metrics.G0,
    });
    expect(kinked.status).toBe("ok");
    expect(kinked.maxCurvature).toBeGreaterThan(15);
    expect(kinked.warnings.some((w) => w.includes("Peak coil curvature"))).toBe(true);
  });

  it("suppresses surface diagnostics when boundary fit is rejected (qh-nfp5-r2) while keeping axis-only coil fitting", () => {
    const qh5 = getEntry("qh-nfp5-r2");
    expect(validateVmecBoundary(qh5.vmec_boundary, 0.02).ok).toBe(false);
    const sol = solveNearAxis({
      nfp: qh5.nfp,
      rc: qh5.inputs.rc,
      zs: qh5.inputs.zs,
      etabar: qh5.inputs.etabar ?? 1.0,
      B0: qh5.inputs.B0 ?? 1.0,
      nphi: 51,
    });
    const axisOnlyTarget = buildFieldJetTargetFromNearAxis(sol, {
      name: qh5.name,
      slug: qh5.slug,
      B0: qh5.inputs.B0 ?? 1.0,
      etabar: qh5.inputs.etabar ?? 1.0,
      I2: qh5.inputs.I2 ?? 0.0,
      p2: qh5.inputs.p2 ?? 0.0,
      plasmaRadius: qh5.metrics.eval_radius,
      plasmaBoundary: undefined,
    });
    const res = solveFieldJetCoils({
      target: axisOnlyTarget,
      coilsPerHalfPeriod: 3,
      coilRadius: 0.30,
      fourierOrder: 4,
      maxCurvatureTarget: 5.5,
      curvatureWeight: 1.0,
      clearanceWeight: 1.4,
      maxIterations: 30,
    });
    expect(res.status).toBe("ok");
    expect(res.plasmaBnOverB).toBeNull();
    expect(res.plasmaBnOverBGrid.length).toBe(0);
  });

  it("provides smooth well-conditioned coil defaults across nfp=1..6 and preserves near-axis field accuracy on key curated cases", () => {
    for (const nfp of [1, 2, 3, 4, 5, 6]) {
      const d = getRecommendedCoilDefaults(nfp, 0.75, 0.05, 0.45);
      expect(d.coilsPerHalfPeriod).toBeGreaterThanOrEqual(3);
      expect(d.coilsPerHalfPeriod).toBeLessThanOrEqual(6);
      expect(d.coilRadius).toBeGreaterThanOrEqual(0.32);
      expect(d.coilRadius).toBeLessThanOrEqual(0.42);
      expect(d.curvatureWeight).toBeGreaterThanOrEqual(0.5);
      expect(d.clearanceWeight).toBeGreaterThanOrEqual(0.8);
      expect(d.regcoilLog10Lambda).toBe(-14.5);
      expect(d.regcoilDistance).toBeGreaterThanOrEqual(0.14);
      expect(d.regcoilDistance).toBeLessThanOrEqual(0.30);
    }

    // Explicit axis field accuracy bounds preventing regressions like 2022-qh-nfp2 (39.7%) or qh-nfp5-r2 (17.0%)
    const accuracyChecks = [
      { slug: "precise-qa", maxBRelErr: 0.02, expectZeroWarnings: true },
      { slug: "2022-qh-nfp2", maxBRelErr: 0.11, expectZeroWarnings: false },
      { slug: "2022-qh-nfp3-vacuum", maxBRelErr: 0.035, expectZeroWarnings: true },
      { slug: "qh-nfp5-r2", maxBRelErr: 0.035, expectZeroWarnings: false },
    ];
    for (const chk of accuracyChecks) {
      const e = getEntry(chk.slug);
      const bOk = validateVmecBoundary(e.vmec_boundary, 0.02).ok;
      const sol = solveNearAxis({
        nfp: e.nfp,
        rc: e.inputs.rc,
        zs: e.inputs.zs,
        etabar: e.inputs.etabar ?? 1.0,
        B0: e.inputs.B0 ?? 1.0,
        I2: e.inputs.I2 ?? 0.0,
        nphi: 51,
      });
      expect(sol.status).toBe("ok");
      const target = buildFieldJetTargetFromNearAxis(sol, {
        name: e.name,
        slug: e.slug,
        B0: e.inputs.B0 ?? 1.0,
        etabar: e.inputs.etabar ?? 1.0,
        I2: e.inputs.I2 ?? 0.0,
        p2: e.inputs.p2 ?? 0.0,
        plasmaRadius: e.metrics.eval_radius,
        plasmaBoundary: bOk ? e.vmec_boundary : undefined,
        nEval: 18,
      });
      const d = getRecommendedCoilDefaults(
        e.nfp,
        e.metrics.min_R0,
        e.metrics.eval_radius,
        e.metrics.min_L_grad_B
      );
      const res = solveFieldJetCoils({
        target,
        coilsPerHalfPeriod: d.coilsPerHalfPeriod,
        coilRadius: d.coilRadius,
        fourierOrder: d.fourierOrder,
        maxCurvatureTarget: d.maxCurvatureTarget,
        curvatureWeight: d.curvatureWeight,
        clearanceWeight: d.clearanceWeight,
        maxIterations: 180,
      });
      expect(res.status).toBe("ok");
      expect(
        res.finalBRelError,
        `${chk.slug} finalBRelError=${(100 * res.finalBRelError).toFixed(2)}% > ${(100 * chk.maxBRelErr).toFixed(1)}%`
      ).toBeLessThan(chk.maxBRelErr);
      expect(res.minCoilCoilDistance).toBeGreaterThan(0.05);
      if (chk.expectZeroWarnings) {
        expect(res.warnings, `${chk.slug} unexpected warnings: ${res.warnings.join("; ")}`).toEqual([]);
        if (!res.converged) {
          // Non-converged optimizer stop must still be surfaced transparently in plain English in physicsNotes
          expect(
            res.physicsNotes.some((n) => n.startsWith("The optimizer stopped early")),
            `${chk.slug} non-converged optimizer note must appear in physicsNotes`
          ).toBe(true);
        }
      }
    }
  });

  it("resets activePresetSlug, activeCatalog, and activeName on QS <-> QI mode switch across every export and Coil Studio handoff", () => {
    const qi2 = getEntry("qi-nfp2-smooth");
    const qh4 = getEntry("precise-qh");

    // Switching from Precise QH (nfp=4) to Smooth QI (nfp=2) without picking a QI preset
    const qiMeta = resolveBuilderModeSwitchMetadata("qi", qi2.nfp);
    expect(qiMeta.activePresetSlug).toBeNull();
    expect(qiMeta.activeCatalog).toBeNull();
    expect(qiMeta.activeName).toBe("Custom Smooth QI (nfp=2)");
    expect(qiMeta.activeName).not.toContain("Precise QH");

    const qiSpec: NearaxScriptSpec = {
      title: qiMeta.activeName,
      slug: qiMeta.activePresetSlug ?? `custom_qi_nfp${qi2.nfp}`,
      mode: "qi",
      order: "r1",
      nfp: qi2.nfp,
      rc: qi2.inputs.rc,
      zs: qi2.inputs.zs,
      evalRadius: qi2.metrics.eval_radius,
      nphi: 99,
      B0_vals: qi2.inputs.B0_vals ?? [1.0, 0.14],
      d_over_curvature: qi2.inputs.d_over_curvature ?? 0.6,
      d_svals: qi2.inputs.d_svals ?? [0.0],
      omn_method: qi2.inputs.omn_method ?? "simple-fourier",
      k_buffer: qi2.inputs.k_buffer ?? 4,
      p_buffer: qi2.inputs.p_buffer ?? 5,
      delta: qi2.inputs.delta,
      sigma0: 0.0,
      I2: 0.0,
      vmecMpol: qi2.vmec_boundary.mpol,
      vmecNtor: qi2.vmec_boundary.ntor,
    };

    const nearaxPy = buildNearaxWave2Script(qiSpec);
    const jsonText = builderSpecToJson(qiSpec, {
      mode: "qi",
      order: "r1",
      iota: qi2.metrics.iota,
      iotaN: qi2.metrics.iotaN,
      helicity: qi2.metrics.helicity,
      axis_length: qi2.metrics.axis_length,
      min_R0: qi2.metrics.min_R0,
      max_elongation: qi2.metrics.max_elongation,
      min_L_grad_B: qi2.metrics.min_L_grad_B,
    });
    const vmecText = formatVmecInputNamelist(qi2.vmec_boundary, qi2.nfp, qiMeta.activeName);
    const essosPy = buildEssosQuickScriptFromSpec(qiSpec);
    const handoff = parseValidatedBuilderHandoff(
      JSON.stringify({
        schemaVersion: BUILDER_HANDOFF_SCHEMA_VERSION,
        handoffId: "mode_switch_tok1",
        createdAt: 1_750_000_000_000,
        name: qiMeta.activeName,
        slug: qiSpec.slug,
        nfp: qi2.nfp,
        B0: 1.0,
        I2: 0.0,
        p2: 0.0,
        boundary: qi2.vmec_boundary,
        scriptSpec: qiSpec,
        fieldJetTarget: null,
      }),
      "mode_switch_tok1",
      1_750_000_005_000,
      { requireHandoffId: true }
    );

    expect(handoff.ok).toBe(true);
    if (handoff.ok) {
      expect(handoff.data.name).toBe("Custom Smooth QI (nfp=2)");
      expect(handoff.data.slug).toBe("custom_qi_nfp2");
      expect(handoff.data.scriptSpec.title).toBe("Custom Smooth QI (nfp=2)");
    }

    for (const exported of [nearaxPy, jsonText, vmecText, essosPy]) {
      expect(exported).toContain("Custom Smooth QI (nfp=2)");
      expect(exported).not.toContain("Precise QH");
      expect(exported).not.toContain("precise-qh");
    }

    // Switching back from QI to QS (nfp=4) without picking a QS preset
    const qsMeta = resolveBuilderModeSwitchMetadata("qs", qh4.nfp);
    expect(qsMeta.activePresetSlug).toBeNull();
    expect(qsMeta.activeCatalog).toBeNull();
    expect(qsMeta.activeName).toBe("Custom QS (nfp=4)");
    expect(qsMeta.activeName).not.toContain("Smooth QI");
  });

  it("formats near-zero SVG axis ticks (like 1.1e-15 on the sigma plot) cleanly as 0", () => {
    expect(formatAxisTick(1.11e-15, 4.0)).toBe("0");
    expect(formatAxisTick(-2.22e-16, 2.0)).toBe("0");
    expect(formatAxisTick(0, 1.0)).toBe("0");
    expect(formatAxisTick(-1.5, 4.0)).toBe("-1.50");
    expect(formatAxisTick(0.0025, 0.01)).toBe("2.5e-3");
    expect(formatAxisTick(250, 500)).toBe("2.5e+2");
  });

  it("surfaces early-stop notes in physicsNotes alongside quality warnings without promising usable coils when quality/gap targets fail", () => {
    const qh = getEntry("precise-qh");
    const sol = solveNearAxis({
      nfp: qh.nfp,
      rc: qh.inputs.rc,
      zs: qh.inputs.zs,
      etabar: qh.inputs.etabar ?? 1.0,
      B0: qh.inputs.B0 ?? 1.0,
      nphi: 51,
    });
    const target = buildFieldJetTargetFromNearAxis(sol, {
      name: qh.name,
      slug: qh.slug,
      B0: qh.inputs.B0 ?? 1.0,
      etabar: qh.inputs.etabar ?? 1.0,
      plasmaRadius: qh.metrics.eval_radius,
      plasmaBoundary: qh.vmec_boundary,
      nEval: 18,
    });
    // Planted non-convergence + tight curvature/gap miss
    const res = solveFieldJetCoils({
      target,
      coilsPerHalfPeriod: 6,
      coilRadius: 0.24,
      fourierOrder: 4,
      maxCurvatureTarget: 3.0,
      curvatureWeight: 0.2,
      clearanceWeight: 0.2,
      maxIterations: 20,
    });
    expect(res.status).toBe("ok");
    expect(res.converged).toBe(false);
    expect(res.warnings.length).toBeGreaterThan(0);
    expect(res.warnings.some((w) => w.includes("gap") || w.includes("curvature") || w.includes("error"))).toBe(true);
    // Early-stop note must appear once in physicsNotes, NOT duplicated in warnings, and MUST NOT promise usable coils
    expect(res.warnings.filter((w) => w.startsWith("The optimizer stopped early")).length).toBe(0);
    const earlyStopNotes = res.physicsNotes.filter((n) => n.startsWith("The optimizer stopped early"));
    expect(earlyStopNotes.length).toBe(1);
    expect(earlyStopNotes[0]).not.toContain("usable as a starting point");
    expect(earlyStopNotes[0]).toContain("Review the coil quality warnings");
  });
});
