import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { solveNearAxis } from "../../src/lib/nearAxisMath";
import { solveNearAxisQi } from "../../src/lib/nearAxisQi";
import {
  buildFieldJetTargetFromNearAxis,
  isVacuumZeroCurrentZeroPressure,
  solveFieldJetCoils,
} from "../../src/lib/fieldJetCoilSolver";
import type { NearaxDatabaseEntry } from "../../src/lib/wave2Exports";

const CATALOG_PATH = path.resolve(process.cwd(), "public/data/nearax-db-v1/catalog.json");

describe("Near-axis plasma-coil field-jet filament optimizer", () => {
  const catalog = JSON.parse(fs.readFileSync(CATALOG_PATH, "utf8")) as {
    entries: NearaxDatabaseEntry[];
  };

  const getEntry = (slug: string): NearaxDatabaseEntry => {
    const e = catalog.entries.find((item) => item.slug === slug);
    if (!e) throw new Error(`Missing ${slug}`);
    return e;
  };

  it("reduces on-axis |B_coils - B_0| and ||gradB_coils - gradB_0|| cleanly around QA and QH axes", () => {
    const cases = [
      { slug: "r1-section-5-1", nHp: 3, radius: 0.34, order: 4 },
      { slug: "precise-qa", nHp: 4, radius: 0.34, order: 4 },
      { slug: "precise-qh", nHp: 3, radius: 0.30, order: 4 },
    ];

    // Warm V8 JIT
    {
      const e0 = getEntry("r1-section-5-1");
      const s0 = solveNearAxis({
        rc: e0.inputs.rc,
        zs: e0.inputs.zs,
        nfp: e0.nfp,
        etabar: e0.inputs.etabar ?? 1.0,
        B0: e0.inputs.B0 ?? 1.0,
        nphi: 51,
      });
      const t0 = buildFieldJetTargetFromNearAxis(s0, {
        name: e0.name,
        slug: e0.slug,
        B0: e0.inputs.B0 ?? 1.0,
        etabar: e0.inputs.etabar ?? 1.0,
        plasmaRadius: e0.metrics.eval_radius,
      });
      solveFieldJetCoils({
        purpose: "axis",
        target: t0,
        coilsPerHalfPeriod: 3,
        coilRadius: 0.34,
        fourierOrder: 3,
        maxCurvatureTarget: 6.0,
        curvatureWeight: 0.5,
        clearanceWeight: 1.0,
        maxIterations: 10,
      });
    }

    for (const c of cases) {
      const e = getEntry(c.slug);
      const sol = solveNearAxis({
        rc: e.inputs.rc,
        zs: e.inputs.zs,
        nfp: e.nfp,
        etabar: e.inputs.etabar ?? 1.0,
        B0: e.inputs.B0 ?? 1.0,
        nphi: 51,
      });
      expect(sol.status).toBe("ok");

      const target = buildFieldJetTargetFromNearAxis(sol, {
        name: e.name,
        slug: e.slug,
        B0: e.inputs.B0 ?? 1.0,
        etabar: e.inputs.etabar ?? 1.0,
        plasmaRadius: e.metrics.eval_radius,
        plasmaBoundary: e.vmec_boundary,
        nEval: 18,
      });

      const res = solveFieldJetCoils({
        purpose: "axis",
        target,
        coilsPerHalfPeriod: c.nHp,
        coilRadius: c.radius,
        fourierOrder: c.order,
        maxCurvatureTarget: 6.5,
        curvatureWeight: 0.5,
        clearanceWeight: 1.0,
        maxIterations: 35,
      });

      expect(res.status).toBe("ok");
      expect(res.totalCoils).toBe(2 * e.nfp * c.nHp);
      expect(res.finalBRelError).toBeLessThan(0.4 * res.initialBRelError);
      expect(res.finalGradBRelError).toBeLessThan(0.65 * res.initialGradBRelError);
      expect(res.minCoilCoilDistance).toBeGreaterThan(0.03);
      expect(res.minCoilPlasmaDistance).toBeGreaterThan(0.05);
      expect(res.baseCoilCurvatures.length).toBe(c.nHp);
    }
  });

  it("enforces lower max curvature when curvatureWeight is increased", () => {
    const e = getEntry("precise-qa");
    const sol = solveNearAxis({
      rc: e.inputs.rc,
      zs: e.inputs.zs,
      nfp: e.nfp,
      etabar: e.inputs.etabar ?? 1.0,
      B0: e.inputs.B0 ?? 1.0,
      nphi: 51,
    });
    const target = buildFieldJetTargetFromNearAxis(sol, {
      name: e.name,
      slug: e.slug,
      B0: e.inputs.B0 ?? 1.0,
      etabar: e.inputs.etabar ?? 1.0,
      plasmaRadius: e.metrics.eval_radius,
      nEval: 18,
    });

    const loose = solveFieldJetCoils({
        purpose: "axis",
      target,
      coilsPerHalfPeriod: 4,
      coilRadius: 0.34,
      fourierOrder: 4,
      maxCurvatureTarget: 4.5,
      curvatureWeight: 0.0,
      clearanceWeight: 0.5,
      maxIterations: 30,
    });
    const tight = solveFieldJetCoils({
        purpose: "axis",
      target,
      coilsPerHalfPeriod: 4,
      coilRadius: 0.34,
      fourierOrder: 4,
      maxCurvatureTarget: 4.5,
      curvatureWeight: 4.0,
      clearanceWeight: 0.5,
      maxIterations: 30,
    });

    expect(tight.maxCurvature).toBeLessThanOrEqual(loose.maxCurvature + 0.05);
  });

  it("matches NEARAX Qic.B_axis, Qic.grad_B_axis, and Qic.G0 to < 1e-10 across all 7 QI presets and records fixture metadata", () => {
    const goldenPath = path.resolve(process.cwd(), "tests/fixtures/nearax_qi_gradb_golden_v1.json");
    const golden = JSON.parse(fs.readFileSync(goldenPath, "utf8")) as {
      nearax_version?: string;
      generator?: string;
      cases: Array<{
        slug: string;
        label: string;
        inputs: Parameters<typeof solveNearAxisQi>[0];
        expected: {
          iota: number;
          G0: number;
          B_axis: number[];
          grad_B_axis: number[];
        };
      }>;
    };
    expect(typeof golden.nearax_version).toBe("string");
    expect((golden.nearax_version ?? "").length).toBeGreaterThan(0);
    expect(typeof golden.generator).toBe("string");
    expect(golden.cases.length).toBeGreaterThanOrEqual(5);

    for (const c of golden.cases) {
      const sol = solveNearAxisQi(c.inputs);
      expect(sol.status, `${c.slug}: ${sol.reason}`).toBe("ok");
      let maxBErr = 0.0;
      for (let i = 0; i < sol.B_axis.length; i++) {
        maxBErr = Math.max(maxBErr, Math.abs(sol.B_axis[i] - c.expected.B_axis[i]));
      }
      let maxGradErr = 0.0;
      let gradNorm = 0.0;
      for (let i = 0; i < sol.grad_B_axis.length; i++) {
        maxGradErr = Math.max(maxGradErr, Math.abs(sol.grad_B_axis[i] - c.expected.grad_B_axis[i]));
        gradNorm = Math.max(gradNorm, Math.abs(c.expected.grad_B_axis[i]));
      }
      const relGradErr = maxGradErr / Math.max(gradNorm, 1.0);
      const g0Err = Math.abs(sol.G0 - c.expected.G0);
      console.log(
        `[QI parity] ${c.slug.padEnd(20)} B=${maxBErr.toExponential(2)} gradB=${relGradErr.toExponential(2)} G0=${g0Err.toExponential(2)}`
      );
      expect(maxBErr, `${c.slug} B_axis`).toBeLessThan(1e-10);
      expect(relGradErr, `${c.slug} grad_B_axis`).toBeLessThan(1e-10);
      expect(g0Err, `${c.slug} G0`).toBeLessThan(1e-10);
    }
  });

  it("gracefully produces vacuum external coils with clear physicsNotes for finite I2/p2, and still supports strict vacuum rejection", () => {
    const betaI2 = getEntry("r2-section-5-3-beta");
    const betaSol = solveNearAxis({
      rc: betaI2.inputs.rc,
      zs: betaI2.inputs.zs,
      nfp: betaI2.nfp,
      etabar: betaI2.inputs.etabar ?? 1.0,
      B0: betaI2.inputs.B0 ?? 1.0,
      I2: betaI2.inputs.I2 ?? 0.0,
      nphi: 51,
    });
    const betaTarget = buildFieldJetTargetFromNearAxis(betaSol, {
      name: betaI2.name,
      slug: betaI2.slug,
      B0: betaI2.inputs.B0 ?? 1.0,
      etabar: betaI2.inputs.etabar ?? 1.0,
      I2: betaI2.inputs.I2 ?? 0.0,
      p2: betaI2.inputs.p2 ?? 0.0,
      plasmaRadius: betaI2.metrics.eval_radius,
    });

    const betaGraceful = solveFieldJetCoils({
        purpose: "axis",
      target: betaTarget,
      coilsPerHalfPeriod: 4,
      coilRadius: 0.34,
      fourierOrder: 4,
      maxCurvatureTarget: 5.5,
      curvatureWeight: 1.0,
      clearanceWeight: 1.4,
      maxIterations: 40,
    });
    expect(betaGraceful.status).toBe("ok");
    expect(betaGraceful.coils.length).toBe(2 * betaI2.nfp * 4);
    expect(betaGraceful.excludedPlasmaCurrent).toBe(true);
    expect(betaGraceful.excludedPlasmaPressure).toBe(true);
    expect(betaGraceful.physicsNotes.length).toBeGreaterThanOrEqual(2);
    expect(betaGraceful.physicsNotes[0]).toContain("plasma current");
    expect(betaGraceful.physicsNotes[1]).toContain("This design has pressure");
    expect(Number.isFinite(betaGraceful.finalBRelError)).toBe(true);

    const betaStrict = solveFieldJetCoils({
        purpose: "axis",
      target: betaTarget,
      coilsPerHalfPeriod: 4,
      coilRadius: 0.34,
      fourierOrder: 4,
      maxCurvatureTarget: 6.0,
      curvatureWeight: 0.5,
      clearanceWeight: 1.0,
      allowVacuumApproximation: false,
    });
    expect(betaStrict.status).toBe("infeasible");
    expect(betaStrict.reason).toContain("I2");

    const p2Entry = getEntry("2022-qh-nfp3-beta");
    expect(p2Entry.inputs.I2 ?? 0).toBe(0);
    expect(Math.abs(p2Entry.inputs.p2 ?? 0)).toBeGreaterThan(0);
    const p2Sol = solveNearAxis({
      rc: p2Entry.inputs.rc,
      zs: p2Entry.inputs.zs,
      nfp: p2Entry.nfp,
      etabar: p2Entry.inputs.etabar ?? 1.0,
      B0: p2Entry.inputs.B0 ?? 1.0,
      I2: 0.0,
      nphi: 51,
    });
    const p2Target = buildFieldJetTargetFromNearAxis(p2Sol, {
      name: p2Entry.name,
      slug: p2Entry.slug,
      B0: p2Entry.inputs.B0 ?? 1.0,
      etabar: p2Entry.inputs.etabar ?? 1.0,
      I2: 0.0,
      p2: p2Entry.inputs.p2 ?? 0.0,
      plasmaRadius: p2Entry.metrics.eval_radius,
    });

    const p2Graceful = solveFieldJetCoils({
        purpose: "axis",
      target: p2Target,
      coilsPerHalfPeriod: 4,
      coilRadius: 0.30,
      fourierOrder: 4,
      maxCurvatureTarget: 5.5,
      curvatureWeight: 1.0,
      clearanceWeight: 1.4,
      maxIterations: 40,
    });
    expect(p2Graceful.status).toBe("ok");
    expect(p2Graceful.excludedPlasmaCurrent).toBe(false);
    expect(p2Graceful.excludedPlasmaPressure).toBe(true);
    expect(p2Graceful.physicsNotes.length).toBeGreaterThanOrEqual(1);
    expect(p2Graceful.physicsNotes[0]).toContain("This design has pressure");

    const p2Strict = solveFieldJetCoils({
        purpose: "axis",
      target: p2Target,
      coilsPerHalfPeriod: 4,
      coilRadius: 0.30,
      fourierOrder: 4,
      maxCurvatureTarget: 6.0,
      curvatureWeight: 0.5,
      clearanceWeight: 1.0,
      allowVacuumApproximation: false,
    });
    expect(p2Strict.status).toBe("infeasible");
    expect(p2Strict.reason).toContain("p2");

    const tinyCheck = isVacuumZeroCurrentZeroPressure(0.0, 1e-8);
    expect(tinyCheck.ok).toBe(false);
    expect(tinyCheck.hasCurrent).toBe(false);
    expect(tinyCheck.hasPressure).toBe(true);
    const tinyTarget = { ...p2Target, I2: 0.0, p2: 1e-8 };
    const tinyStrict = solveFieldJetCoils({
        purpose: "axis",
      target: tinyTarget,
      coilsPerHalfPeriod: 4,
      coilRadius: 0.30,
      fourierOrder: 4,
      maxCurvatureTarget: 6.0,
      curvatureWeight: 0.5,
      clearanceWeight: 1.0,
      allowVacuumApproximation: false,
    });
    expect(tinyStrict.status).toBe("infeasible");
    expect(tinyStrict.reason).toContain("p2");
  });

  it("converges precise-qh well below 1% |B| error, flags max-iteration cap honestly, and warns when peak curvature exceeds target", () => {
    const qh = getEntry("precise-qh");
    const qhSol = solveNearAxis({
      rc: qh.inputs.rc,
      zs: qh.inputs.zs,
      nfp: qh.nfp,
      etabar: qh.inputs.etabar ?? 1.0,
      B0: qh.inputs.B0 ?? 1.0,
      nphi: 51,
    });
    const qhTarget = buildFieldJetTargetFromNearAxis(qhSol, {
      name: qh.name,
      slug: qh.slug,
      B0: qh.inputs.B0 ?? 1.0,
      etabar: qh.inputs.etabar ?? 1.0,
      I2: 0.0,
      p2: 0.0,
      plasmaRadius: qh.metrics.eval_radius,
      plasmaBoundary: qh.vmec_boundary,
      nEval: 18,
    });

    // Hitting a tight iteration cap must NOT report converged: true
    const capped = solveFieldJetCoils({
        purpose: "axis",
      target: qhTarget,
      coilsPerHalfPeriod: 3,
      coilRadius: 0.30,
      fourierOrder: 4,
      maxCurvatureTarget: 3.0,
      curvatureWeight: 0.1,
      clearanceWeight: 1.0,
      maxIterations: 8,
    });
    expect(capped.status).toBe("ok");
    expect(capped.converged).toBe(false);
    expect(capped.warnings.some((w) => w.includes("curvature"))).toBe(true);
    expect(capped.warnings.some((w) => w.includes("The optimizer stopped early"))).toBe(false);
    expect(capped.physicsNotes.some((n) => n.includes("iteration cap"))).toBe(true);
    expect(capped.physicsNotes.some((n) => n.includes("usable as a starting point"))).toBe(false);

    // Full optimization drives precise-qh |B| error well below 1%
    const qhRes = solveFieldJetCoils({
        purpose: "axis",
      target: qhTarget,
      coilsPerHalfPeriod: 3,
      coilRadius: 0.30,
      fourierOrder: 4,
      maxCurvatureTarget: 6.5,
      curvatureWeight: 0.5,
      clearanceWeight: 1.0,
      maxIterations: 260,
    });
    expect(qhRes.status).toBe("ok");
    expect(qhRes.finalBRelError).toBeLessThan(0.01);
    expect(Array.isArray(qhRes.warnings)).toBe(true);
    console.log(
      `[FieldJet precise-qh 260] B_err=${(100 * qhRes.finalBRelError).toFixed(2)}% ` +
        `gradB=${(100 * qhRes.finalGradBRelError).toFixed(1)}% converged=${qhRes.converged} ` +
        `iters=${qhRes.iterations} warnings=${qhRes.warnings.length} t=${qhRes.runtimeMs.toFixed(1)}ms`
    );
  });
});
