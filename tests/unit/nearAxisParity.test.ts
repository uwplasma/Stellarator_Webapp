import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import {
  solveNearAxis,
  buildFluxSurfaceMesh,
  buildBoozerHeatmap,
} from "../../src/lib/nearAxisMath";

interface GoldenCase {
  id: number;
  label: string;
  inputs: {
    rc: number[];
    zs: number[];
    nfp: number;
    etabar: number;
    B2c: number;
    p2: number;
    I2: number;
    B0: number;
  };
  expected: {
    axis_length: number;
    iota: number;
    max_elongation: number;
    min_L_grad_B: number;
    r_singularity: number;
    B20_variation: number;
  };
}

const FIXTURE_PATH = path.resolve(process.cwd(), "tests/fixtures/nearax_golden_v1.json");

describe("1st-order near-axis TypeScript solver parity against golden XGStels cases", () => {
  const fixture = JSON.parse(fs.readFileSync(FIXTURE_PATH, "utf8")) as {
    source: string;
    nphi: number;
    cases: GoldenCase[];
  };

  it("matches 1st-order axis_length (<= 1e-6), signed iota (<= 1e-6), and 1st-order diagnostics across all 20 cases (nfp 1..6)", () => {
    expect(fixture.cases.length).toBe(20);
    const isMatchedNearax = fixture.source === "nearax_cpu_x64";
    const elongTol = isMatchedNearax ? 1e-5 : 5e-3;
    const lgbTol = isMatchedNearax ? 1e-5 : 1e-2;

    for (const c of fixture.cases) {
      const sol = solveNearAxis({
        rc: c.inputs.rc,
        zs: c.inputs.zs,
        nfp: c.inputs.nfp,
        etabar: c.inputs.etabar,
        I2: c.inputs.I2,
        B0: c.inputs.B0,
        nphi: fixture.nphi || 71,
      });

      expect(sol.status, `Case ${c.label} failed: ${sol.reason}`).toBe("ok");
      expect(sol.order).toBe("r1");

      const relAxis = Math.abs(sol.axis_length - c.expected.axis_length) / c.expected.axis_length;
      const absIota = Math.abs(sol.iota - c.expected.iota);
      const relElong =
        Math.abs(sol.max_elongation - c.expected.max_elongation) / c.expected.max_elongation;
      const relLgradB =
        Math.abs(sol.min_L_grad_B - c.expected.min_L_grad_B) / c.expected.min_L_grad_B;

      expect(relAxis, `${c.label} axis_length`).toBeLessThan(1e-6);
      expect(absIota, `${c.label} signed iota`).toBeLessThan(1e-6);
      expect(Math.sign(sol.iota), `${c.label} iota sign`).toBe(Math.sign(c.expected.iota));
      expect(relElong, `${c.label} max_elongation`).toBeLessThan(elongTol);
      expect(relLgradB, `${c.label} min_L_grad_B`).toBeLessThan(lgbTol);
    }
  });

  it("builds finite 1st-order 3D flux-surface mesh, Frenet normal-plane cross-sections, and Boozer heatmap", () => {
    const c = fixture.cases[0];
    const sol = solveNearAxis({
      rc: c.inputs.rc,
      zs: c.inputs.zs,
      nfp: c.inputs.nfp,
      etabar: c.inputs.etabar,
      nphi: 71,
    });
    expect(sol.status).toBe("ok");

    const maxCap = 0.85 * c.expected.r_singularity;
    const mesh = buildFluxSurfaceMesh(sol, c.inputs, 0.5, 36, maxCap);
    expect(mesh.rEval).toBeLessThanOrEqual(maxCap + 1e-12);
    expect(mesh.positions.length).toBeGreaterThan(1000);
    expect(mesh.crossSections.length).toBe(3);
    expect(mesh.crossSections[0].phiLabel).toContain("axis phi");
    for (let i = 0; i < mesh.positions.length; i++) {
      expect(Number.isFinite(mesh.positions[i])).toBe(true);
    }

    const heatmap = buildBoozerHeatmap(sol, c.inputs, mesh.rEval);
    expect(heatmap.values.length).toBe(heatmap.nPhi * heatmap.nTheta);
    expect(heatmap.bMax).toBeGreaterThan(heatmap.bMin);
  });

  it("returns explicit infeasible status when axis radius collapses", () => {
    const bad = solveNearAxis({
      rc: [1.0, -0.99],
      zs: [0.0, 0.0],
      nfp: 3,
      etabar: 1.0,
    });
    expect(bad.status).toBe("infeasible");
    expect(bad.reason).toBeTruthy();
  });
});
