import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { solveNearAxis } from "../../src/lib/nearAxisMath";
import {
  buildFieldJetTargetFromNearAxis,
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

  it("reduces on-axis |B_coils - B_ext| and ||gradB_coils - gradB_ext|| cleanly around QA and QH axes", () => {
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

      console.log(
        `[FieldJet bench] ${c.slug.padEnd(16)} coils=${res.totalCoils} ` +
          `B_err=${(100 * res.initialBRelError).toFixed(2)}%->${(100 * res.finalBRelError).toFixed(2)}% ` +
          `gradB=${(100 * res.initialGradBRelError).toFixed(1)}%->${(100 * res.finalGradBRelError).toFixed(1)}% ` +
          `kMax=${res.maxCurvature.toFixed(2)}/m dCP=${res.minCoilPlasmaDistance.toFixed(3)}m ` +
          `dCC=${res.minCoilCoilDistance.toFixed(3)}m t=${res.runtimeMs.toFixed(1)}ms`
      );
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
});
