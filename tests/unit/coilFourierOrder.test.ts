import { afterEach, describe, it, expect } from "vitest";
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

/** Lets the test runner send its messages. Long solves in a row would block it until it gives up. */
const pause = () => new Promise((resolve) => setImmediate(resolve));
afterEach(pause);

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

/** The same Fourier curves with more points. */
function withMorePoints(coils: CoilFilament[], order: number, count: number): CoilFilament[] {
  return coils.map((coil) => {
    const n = coil.points.length / 3;
    const points = new Float32Array(3 * count);
    for (let k = 0; k < 3; k++) {
      for (let m = 0; m <= order; m++) {
        let c = 0.0, s = 0.0;
        for (let i = 0; i < n; i++) {
          c += ((m ? 2 : 1) / n) * coil.points[3 * i + k] * Math.cos((2 * Math.PI * m * i) / n);
          s += ((m ? 2 : 1) / n) * coil.points[3 * i + k] * Math.sin((2 * Math.PI * m * i) / n);
        }
        for (let j = 0; j < count; j++) {
          const t = (2 * Math.PI * m * j) / count;
          points[3 * j + k] += c * Math.cos(t) + s * Math.sin(t);
        }
      }
    }
    return { ...coil, points };
  });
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

/** Each limit with 3 percent room, measured from the limit or from the coils of the first order if those break it. */
const limitsMet = (r: FieldJetCoilResult, first: FieldJetCoilResult) => ({
  coilGap: 1.03 * r.reached.coilDistance! >= Math.min(MIN_COIL_GAP_M, first.reached.coilDistance!),
  plasmaGap: 1.03 * r.reached.plasmaDistance! >= Math.min(MIN_COIL_GAP_M, first.reached.plasmaDistance!),
  curvature: r.maxCurvature <= 1.03 * Math.max(1.05 * r.maxCurvatureTarget, first.maxCurvature),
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
        expect(limitsMet(perOrder[k], perOrder[0]), text).toEqual({ coilGap: true, plasmaGap: true, curvature: true });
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

  it("shows the same B.n/B as a finer calculation, also for strongly bent coils", () => {
    const e = entries.find((item) => item.slug === "precise-qh")!;
    for (const maxCurvatureTarget of [6, 12]) {
      const r = solveFieldJetCoils({ ...solveInput(e, 6), maxCurvatureTarget });
      const fine = independentBnOverB(withMorePoints(r.coils, 6, 512), e);
      expect(Math.abs(r.plasmaBnOverB! / fine - 1)).toBeLessThan(0.03);
    }
  }, 60_000);

  // Rounding errors lead the search to different coils of similar quality. For 24 such starts B.n/B was
  // between 0.85 and 0.99 percent, so the order must agree but B.n/B only within 20 percent.
  it("keeps the same order when rounding errors change the start", async () => {
    const e = entries.find((item) => item.slug === "qi-nfp2-smooth")!;
    const input = { ...solveInput(e, 6), coilsPerHalfPeriod: 8 };
    const runs: FieldJetCoilResult[] = [];
    for (const k of [0, 1, -1, 2]) {
      runs.push(solveFieldJetCoils({ ...input, coilRadius: input.coilRadius * (1 + k * 1e-13) }));
      await pause();
    }
    for (const r of runs) {
      expect(r.keptOrder).toBe(runs[0].keptOrder);
      expect(Math.abs(r.plasmaBnOverB! / runs[0].plasmaBnOverB! - 1)).toBeLessThan(0.2);
    }
  }, 120_000);

  it("says so when the step limit ends the solve before the chosen order", () => {
    const e = entries.find((item) => item.slug === "precise-qa")!;
    const r = solveFieldJetCoils({ ...solveInput(e, 6), maxIterations: 20 });
    expect(r.keptOrder).toBe(2);
    expect(r.physicsNotes.join(" ")).toContain("stopped at its limit of 20 steps at Fourier order 2 of 6");
  });
});
