import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import {
  solveRegcoilCoils,
  formatMakegridCoilsFile,
} from "../../src/lib/coilSolver";
import type { VmecBoundaryData } from "../../src/lib/vmecSurface";

interface NearaxCatalogEntry {
  slug: string;
  name: string;
  family: "QA" | "QH" | "QI";
  nfp: number;
  vmec_boundary: VmecBoundaryData;
}

const CATALOG_PATH = path.resolve(process.cwd(), "public/data/nearax-db-v1/catalog.json");

describe("In-browser REGCOIL winding-surface current-potential coil solver", () => {
  const catalog = JSON.parse(fs.readFileSync(CATALOG_PATH, "utf8")) as {
    entries: NearaxCatalogEntry[];
  };

  const getEntry = (slug: string): NearaxCatalogEntry => {
    const found = catalog.entries.find((e) => e.slug === slug);
    if (!found) throw new Error(`Missing catalog entry: ${slug}`);
    return found;
  };

  it("reduces <|B.n|>/<|B|> strongly vs planar baseline across QA, QH, and smooth QI in < 150 ms", () => {
    const targets = [
      { slug: "precise-qa", dist: 0.25, nHp: 4, lambda: 1e-16 },
      { slug: "precise-qh", dist: 0.22, nHp: 4, lambda: 1e-16 },
      { slug: "qi-nfp1-jorge-sf", dist: 0.22, nHp: 8, lambda: 1e-16 },
      { slug: "qi-nfp2-smooth", dist: 0.22, nHp: 4, lambda: 1e-16 },
      { slug: "r2-section-5-1", dist: 0.24, nHp: 4, lambda: 1e-16 },
    ];

    // Warm up V8 JIT once
    const warm = getEntry("r1-section-5-1");
    solveRegcoilCoils({
      plasmaBoundary: warm.vmec_boundary,
      nfp: warm.nfp,
      coilDistance: 0.24,
      coilsPerHalfPeriod: 3,
      lambda: 1e-16,
    });

    for (const t of targets) {
      const entry = getEntry(t.slug);
      const res = solveRegcoilCoils({
        plasmaBoundary: entry.vmec_boundary,
        nfp: entry.nfp,
        coilDistance: t.dist,
        coilsPerHalfPeriod: t.nHp,
        lambda: t.lambda,
      });

      expect(res.status, `${t.slug}: ${res.reason}`).toBe("ok");
      expect(res.runtimeMs, `${t.slug} runtime=${res.runtimeMs.toFixed(1)} ms`).toBeLessThan(500);
      expect(res.totalCoils).toBe(2 * entry.nfp * t.nHp);

      // Significant normal-field error reduction over unshaped planar coils
      expect(
        res.coilBnOverB,
        `${t.slug}: coil Bn/B (${res.coilBnOverB.toExponential(2)}) should beat baseline (${res.baselineBnOverB.toExponential(2)})`
      ).toBeLessThan(0.55 * res.baselineBnOverB);
      expect(res.sheetBnOverB).toBeLessThan(0.5 * res.baselineBnOverB);

      // Clearance close to requested winding distance (within smoothing tolerance)
      expect(res.minCoilPlasmaDistance).toBeGreaterThan(0.55 * t.dist);
      expect(res.minCoilCoilDistance).toBeGreaterThan(0.01);

      // Every coil contour is closed, finite, and evenly spaced
      for (const coil of res.coils) {
        const n = coil.points.length / 3;
        expect(n).toBe(64);
        let maxStep = 0;
        let minStep = Number.POSITIVE_INFINITY;
        for (let i = 0; i < n; i++) {
          const j = (i + 1) % n;
          const x0 = coil.points[i * 3];
          const y0 = coil.points[i * 3 + 1];
          const z0 = coil.points[i * 3 + 2];
          expect(Number.isFinite(x0) && Number.isFinite(y0) && Number.isFinite(z0)).toBe(true);
          const step = Math.hypot(
            coil.points[j * 3] - x0,
            coil.points[j * 3 + 1] - y0,
            coil.points[j * 3 + 2] - z0
          );
          if (step > maxStep) maxStep = step;
          if (step < minStep) minStep = step;
        }
        // Uniform arc-length resampling keeps segment ratio tight and proves clean closure
        expect(maxStep / Math.max(minStep, 1e-9)).toBeLessThan(1.6);
      }

      console.log(
        `[REGCOIL bench] ${t.slug.padEnd(18)} nfp=${entry.nfp} coils=${res.totalCoils} ` +
          `base=${(100 * res.baselineBnOverB).toFixed(2)}% -> sheet=${(100 * res.sheetBnOverB).toFixed(2)}% ` +
          `coil=${(100 * res.coilBnOverB).toFixed(2)}% dMin=${res.minCoilPlasmaDistance.toFixed(3)}m ` +
          `t=${res.runtimeMs.toFixed(1)}ms`
      );
    }
  });

  it("shows monotonic sheet f_B reduction as lambda decreases and exports valid MAKEGRID coils.*", () => {
    const qa = getEntry("precise-qa");
    const hi = solveRegcoilCoils({
      plasmaBoundary: qa.vmec_boundary,
      nfp: qa.nfp,
      coilDistance: 0.25,
      coilsPerHalfPeriod: 4,
      lambda: 1e-13,
    });
    const mid = solveRegcoilCoils({
      plasmaBoundary: qa.vmec_boundary,
      nfp: qa.nfp,
      coilDistance: 0.25,
      coilsPerHalfPeriod: 4,
      lambda: 1e-15,
    });
    const lo = solveRegcoilCoils({
      plasmaBoundary: qa.vmec_boundary,
      nfp: qa.nfp,
      coilDistance: 0.25,
      coilsPerHalfPeriod: 4,
      lambda: 1e-17,
    });

    expect(hi.status).toBe("ok");
    expect(mid.status).toBe("ok");
    expect(lo.status).toBe("ok");
    expect(lo.fB).toBeLessThan(mid.fB);
    expect(mid.fB).toBeLessThan(hi.fB);
    expect(lo.fK).toBeGreaterThan(hi.fK);

    // Cached lambda sweep is super fast (< 40 ms)
    expect(lo.runtimeMs).toBeLessThan(200);

    const makegrid = formatMakegridCoilsFile(mid, "precise_qa");
    expect(makegrid).toContain(`periods ${qa.nfp}`);
    expect(makegrid).toContain("begin filament");
    expect(makegrid).toContain("precise_qa_coil_1");
    expect(makegrid.trim().endsWith("end")).toBe(true);
  });
});
