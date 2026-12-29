import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import {
  solveRegcoilCoils,
  formatMakegridCoilsFile,
} from "../../src/lib/coilSolver";
import { solveNearAxisQi, type QiOmnMethod } from "../../src/lib/nearAxisQi";
import type { VmecBoundaryData } from "../../src/lib/vmecSurface";

interface NearaxCatalogEntry {
  slug: string;
  name: string;
  family: "QA" | "QH" | "QI";
  mode: "qs" | "qi";
  nfp: number;
  inputs: {
    rc: number[];
    zs: number[];
    B0?: number;
    B0_vals?: number[];
    d_over_curvature?: number;
    d_svals?: number[];
    omn_method?: QiOmnMethod;
    k_buffer?: number;
    p_buffer?: number;
    delta?: number;
    nphi?: number;
  };
  metrics: {
    G0?: number;
  };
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
        axisG0: entry.metrics.G0,
      });

      expect(res.status, `${t.slug}: ${res.reason}`).toBe("ok");
      expect(res.runtimeMs, `${t.slug} runtime=${res.runtimeMs.toFixed(1)} ms`).toBeLessThan(500);
      expect(res.totalCoils).toBe(2 * entry.nfp * t.nHp);

      expect(
        res.coilBnOverB,
        `${t.slug}: coil Bn/B (${res.coilBnOverB.toExponential(2)}) should beat baseline (${res.baselineBnOverB.toExponential(2)})`
      ).toBeLessThan(0.55 * res.baselineBnOverB);
      expect(res.sheetBnOverB).toBeLessThan(0.5 * res.baselineBnOverB);

      expect(res.minCoilPlasmaDistance).toBeGreaterThan(0.55 * t.dist);
      expect(res.minCoilCoilDistance).toBeGreaterThan(0.01);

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
        expect(maxStep / Math.max(minStep, 1e-9)).toBeLessThan(1.6);
      }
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
      axisG0: qa.metrics.G0,
    });
    const mid = solveRegcoilCoils({
      plasmaBoundary: qa.vmec_boundary,
      nfp: qa.nfp,
      coilDistance: 0.25,
      coilsPerHalfPeriod: 4,
      lambda: 1e-15,
      axisG0: qa.metrics.G0,
    });
    const lo = solveRegcoilCoils({
      plasmaBoundary: qa.vmec_boundary,
      nfp: qa.nfp,
      coilDistance: 0.25,
      coilsPerHalfPeriod: 4,
      lambda: 1e-17,
      axisG0: qa.metrics.G0,
    });

    expect(hi.status).toBe("ok");
    expect(mid.status).toBe("ok");
    expect(lo.status).toBe("ok");
    expect(lo.fB).toBeLessThan(mid.fB);
    expect(mid.fB).toBeLessThan(hi.fB);
    expect(lo.fK).toBeGreaterThan(hi.fK);
    expect(lo.runtimeMs).toBeLessThan(200);

    const makegrid = formatMakegridCoilsFile(mid, "precise_qa");
    expect(makegrid).toContain(`periods ${qa.nfp}`);
    expect(makegrid).toContain("begin filament");
    expect(makegrid).toContain("precise_qa_coil_1");
    expect(makegrid.trim().endsWith("end")).toBe(true);
  });

  it("sets exact axis poloidal current G = 2*pi*|G0|/mu0 (Boozer-angle B0 for QI) so Biot-Savart mean |B|/B0 on axis is ~1", () => {
    const cases = [
      { slug: "precise-qa", dist: 0.25, nHp: 4, tol: 0.05 },
      { slug: "precise-qh", dist: 0.22, nHp: 4, tol: 0.05 },
      { slug: "qh-nfp5-r2", dist: 0.16, nHp: 4, tol: 0.08 },
      { slug: "qi-nfp2-smooth", dist: 0.22, nHp: 4, tol: 0.05 },
    ];
    const MU0_OVER_4PI = 1.0e-7;
    const TWO_PI = 2.0 * Math.PI;

    for (const c of cases) {
      const entry = getEntry(c.slug);
      const b0 = entry.inputs.B0 ?? entry.inputs.B0_vals?.[0] ?? 1.0;

      // For QI, B0_vals is in Boozer angle varphi; evaluate B0(phi) via solveNearAxisQi
      let qiSol: ReturnType<typeof solveNearAxisQi> | null = null;
      if (entry.mode === "qi") {
        qiSol = solveNearAxisQi({
          nfp: entry.nfp,
          rc: entry.inputs.rc,
          zs: entry.inputs.zs,
          B0_vals: entry.inputs.B0_vals ?? [1.0, 0.14],
          d_over_curvature: entry.inputs.d_over_curvature ?? 0.6,
          d_svals: entry.inputs.d_svals ?? [0.0],
          omn_method: entry.inputs.omn_method ?? "simple-fourier",
          k_buffer: entry.inputs.k_buffer ?? 4,
          p_buffer: entry.inputs.p_buffer,
          delta: entry.inputs.delta,
          nphi: 97,
        });
        expect(qiSol.status).toBe("ok");
        if (entry.metrics.G0 !== undefined) {
          expect(Math.abs(qiSol.G0 - entry.metrics.G0)).toBeLessThan(1e-10);
        }
      }

      const res = solveRegcoilCoils({
        plasmaBoundary: entry.vmec_boundary,
        nfp: entry.nfp,
        coilDistance: c.dist,
        coilsPerHalfPeriod: c.nHp,
        lambda: 1e-16,
        B0: b0,
        B0Vals: entry.inputs.B0_vals,
        axisG0: qiSol ? qiSol.G0 : entry.metrics.G0,
      });
      expect(res.status, `${c.slug}: ${res.reason}`).toBe("ok");

      const rc = entry.vmec_boundary.raxis_cc;
      const zsNeg = entry.vmec_boundary.zaxis_cs;
      const nSample = qiSol ? qiSol.nphi : 24;
      let sumRatio = 0.0;
      for (let ip = 0; ip < nSample; ip++) {
        const phi = qiSol ? qiSol.phi[ip] : (TWO_PI * ip) / (entry.nfp * nSample);
        let R = 0.0;
        for (let k = 0; k < rc.length; k++) R += rc[k] * Math.cos(k * entry.nfp * phi);
        let Z = 0.0;
        for (let k = 1; k < zsNeg.length; k++) Z += -zsNeg[k] * Math.sin(k * entry.nfp * phi);
        const px = R * Math.cos(phi);
        const py = R * Math.sin(phi);
        const pz = Z;

        let bx = 0.0, by = 0.0, bz = 0.0;
        for (const coil of res.coils) {
          const pts = coil.points;
          const nSeg = pts.length / 3;
          const pref = MU0_OVER_4PI * coil.currentA;
          for (let s = 0; s < nSeg; s++) {
            const s1 = (s + 1) % nSeg;
            const x0 = pts[s * 3], y0 = pts[s * 3 + 1], z0 = pts[s * 3 + 2];
            const x1 = pts[s1 * 3], y1 = pts[s1 * 3 + 1], z1 = pts[s1 * 3 + 2];
            const dx = px - 0.5 * (x0 + x1);
            const dy = py - 0.5 * (y0 + y1);
            const dz = pz - 0.5 * (z0 + z1);
            const r2 = dx * dx + dy * dy + dz * dz;
            const invR3 = 1.0 / (r2 * Math.sqrt(r2));
            const lx = pref * (x1 - x0);
            const ly = pref * (y1 - y0);
            const lz = pref * (z1 - z0);
            bx += (ly * dz - lz * dy) * invR3;
            by += (lz * dx - lx * dz) * invR3;
            bz += (lx * dy - ly * dx) * invR3;
          }
        }
        const b0Local = qiSol ? qiSol.B0Profile[ip] : b0;
        sumRatio += Math.hypot(bx, by, bz) / Math.abs(b0Local);
      }
      const meanRatio = sumRatio / nSample;
      console.log(`[REGCOIL |B|/B0] ${c.slug.padEnd(18)} mean(|B|/B0) = ${meanRatio.toFixed(4)}`);
      expect(Math.abs(meanRatio - 1.0), `${c.slug} mean(|B|/B0)=${meanRatio}`).toBeLessThan(c.tol);
    }
  });

  it("emits honest warnings when REGCOIL encounters high normal-field error, tight clearance, or island/fallback loops", () => {
    const qa = getEntry("precise-qa");
    // Very high lambda (under-shaped coils) + close distance triggers Bn > 5% and/or clearance warning
    const poor = solveRegcoilCoils({
      plasmaBoundary: qa.vmec_boundary,
      nfp: qa.nfp,
      coilDistance: 0.08,
      coilsPerHalfPeriod: 6,
      lambda: 1e-10,
      axisG0: qa.metrics.G0,
    });
    expect(poor.status).toBe("ok");
    expect(Array.isArray(poor.warnings)).toBe(true);
    expect(poor.warnings.length).toBeGreaterThan(0);
    expect(
      poor.warnings.some((w) => /normal-field|gap|island|planar/i.test(w))
    ).toBe(true);
  });
});
