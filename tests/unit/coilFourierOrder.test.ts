import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { entryToFieldJetTarget } from "../../src/lib/catalogCoilTarget";
import type { CoilFilament } from "../../src/lib/coilSolver";
import {
  getRecommendedCoilDefaults,
  solveFieldJetCoils,
  type FieldJetCoilResult,
} from "../../src/lib/fieldJetCoilSolver";
import { MIN_COIL_GAP_M } from "../../src/lib/resultText";
import { evaluateVmecSurface, validateVmecBoundary } from "../../src/lib/vmecSurface";
import type { NearaxDatabaseEntry } from "../../src/lib/wave2Exports";

const { entries } = JSON.parse(
  fs.readFileSync(path.resolve(process.cwd(), "public/data/nearax-db-v1/catalog.json"), "utf8")
) as { entries: NearaxDatabaseEntry[] };

/** <|B.n|>/<|B|> from the coil points alone, on a surface grid that the solver does not use. */
function independentBnOverB(coils: CoilFilament[], e: NearaxDatabaseEntry): number {
  const grid = evaluateVmecSurface(e.vmec_boundary, e.nfp, 50, 7 * (coils.length / e.nfp) + 2, false);
  let sumB = 0.0;
  let sumBn = 0.0;
  for (let p = 0; p < grid.areaElement.length; p++) {
    const [x, y, z] = grid.gamma.subarray(3 * p, 3 * p + 3);
    const [nx, ny, nz] = grid.unitNormal.subarray(3 * p, 3 * p + 3);
    let bx = 0.0, by = 0.0, bz = 0.0;
    for (const { points: r } of coils) {
      for (let i = 0; i < r.length; i += 3) {
        const a = (i + 3) % r.length;
        const b = (i + r.length - 3) % r.length;
        const tx = r[a] - r[b], ty = r[a + 1] - r[b + 1], tz = r[a + 2] - r[b + 2];
        const dx = x - r[i], dy = y - r[i + 1], dz = z - r[i + 2];
        const r2 = dx * dx + dy * dy + dz * dz;
        const f = 1.0 / (r2 * Math.sqrt(r2));
        bx += f * (ty * dz - tz * dy);
        by += f * (tz * dx - tx * dz);
        bz += f * (tx * dy - ty * dx);
      }
    }
    sumB += grid.areaElement[p] * Math.hypot(bx, by, bz);
    sumBn += grid.areaElement[p] * Math.abs(bx * nx + by * ny + bz * nz);
  }
  return sumBn / sumB;
}

const solveInput = (e: NearaxDatabaseEntry, fourierOrder: number) => {
  const target = entryToFieldJetTarget(e);
  if (!target) throw new Error(`No coil target for ${e.slug}`);
  const defaults = getRecommendedCoilDefaults(
    e.nfp,
    e.metrics.min_R0,
    e.metrics.eval_radius,
    e.metrics.min_L_grad_B
  );
  return { ...defaults, target, fourierOrder };
};

const limitsMet = (r: FieldJetCoilResult) => ({
  coilGap: r.reached.coilDistance! >= MIN_COIL_GAP_M,
  plasmaGap: r.reached.plasmaDistance! >= MIN_COIL_GAP_M,
  curvature: r.maxCurvature <= 1.05 * r.maxCurvatureTarget,
});

describe("a higher coil Fourier order never gives worse coils", () => {
  const withSurface = entries.filter((e) => validateVmecBoundary(e.vmec_boundary, 0.02).ok);

  it.each(withSurface.map((e) => [e.slug, e] as const))(
    "%s",
    (_slug, e) => {
      const perOrder: FieldJetCoilResult[] = [];
      solveFieldJetCoils(solveInput(e, 6), (best) => perOrder.push(best));
      const bn = perOrder.map((r) => independentBnOverB(r.coils, e));
      expect(perOrder.length).toBe(5);
      for (let k = 1; k < perOrder.length; k++) {
        const text = `${e.slug} order ${k + 1} to ${k + 2}`;
        expect(perOrder[k].minimizedValue, text).toBeLessThanOrEqual(perOrder[k - 1].minimizedValue);
        expect(bn[k], text).toBeLessThanOrEqual(1.02 * bn[k - 1]);
        const before = limitsMet(perOrder[k - 1]);
        const after = limitsMet(perOrder[k]);
        for (const key of ["coilGap", "plasmaGap", "curvature"] as const) {
          expect(after[key] || !before[key], `${text}: ${key}`).toBe(true);
        }
      }
    },
    60_000
  );

  it("gives the same order 4 coils whether the solve stops at 4 or goes on to 6", () => {
    const e = entries.find((item) => item.slug === "precise-qa")!;
    const perOrder: FieldJetCoilResult[] = [];
    solveFieldJetCoils(solveInput(e, 6), (best) => perOrder.push(best));
    const four = solveFieldJetCoils(solveInput(e, 4));
    expect(four.minimizedValue).toBe(perOrder[2].minimizedValue);
    expect(four.coils[0].points).toEqual(perOrder[2].coils[0].points);
  }, 60_000);

  it("keeps the longest coil within the length the user sets", () => {
    const e = entries.find((item) => item.slug === "precise-qa")!;
    for (const maxCoilLength of [2.6, 3.4]) {
      const r = solveFieldJetCoils({ ...solveInput(e, 4), maxCoilLength });
      expect(Math.max(...r.coils.map((c) => c.lengthM))).toBeLessThan(1.01 * maxCoilLength);
    }
  }, 60_000);
});
