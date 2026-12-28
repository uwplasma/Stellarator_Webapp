import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import {
  solveNearAxis,
  buildFluxSurfaceMesh,
  buildBoozerHeatmap,
  computeFourierBoundary,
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

describe("Near-axis TypeScript solver parity against golden XGStels cases", () => {
  const fixture = JSON.parse(fs.readFileSync(FIXTURE_PATH, "utf8")) as {
    cases: GoldenCase[];
  };

  it("matches axis_length, signed iota, max_elongation, and min_L_grad_B across all 20 cases (nfp 1..6)", () => {
    expect(fixture.cases.length).toBe(20);

    for (const c of fixture.cases) {
      const sol = solveNearAxis({
        ...c.inputs,
        order: "r2",
        nphi: 71,
      });

      expect(sol.status, `Case ${c.label} failed: ${sol.reason}`).toBe("ok");

      const relAxis = Math.abs(sol.axis_length - c.expected.axis_length) / c.expected.axis_length;
      const absIota = Math.abs(sol.iota - c.expected.iota);
      const relElong =
        Math.abs(sol.max_elongation - c.expected.max_elongation) / c.expected.max_elongation;
      const relLgradB =
        Math.abs(sol.min_L_grad_B - c.expected.min_L_grad_B) / c.expected.min_L_grad_B;

      expect(relAxis, `${c.label} axis_length`).toBeLessThan(1e-5);
      expect(absIota, `${c.label} signed iota`).toBeLessThan(1e-4);
      expect(Math.sign(sol.iota), `${c.label} iota sign`).toBe(Math.sign(c.expected.iota));
      expect(relElong, `${c.label} max_elongation`).toBeLessThan(5e-3);
      expect(relLgradB, `${c.label} min_L_grad_B`).toBeLessThan(1e-2);
    }
  });

  it("builds finite 3D flux-surface mesh, Boozer heatmap, and Fourier boundary", () => {
    const c = fixture.cases[0];
    const sol = solveNearAxis({ ...c.inputs, order: "r2", nphi: 71 });
    expect(sol.status).toBe("ok");

    const mesh = buildFluxSurfaceMesh(sol, c.inputs);
    expect(mesh.positions.length).toBeGreaterThan(1000);
    expect(mesh.crossSections.length).toBe(3);
    for (let i = 0; i < mesh.positions.length; i++) {
      expect(Number.isFinite(mesh.positions[i])).toBe(true);
    }

    const heatmap = buildBoozerHeatmap(sol, c.inputs, mesh.rEval);
    expect(heatmap.values.length).toBe(heatmap.nPhi * heatmap.nTheta);
    expect(heatmap.bMax).toBeGreaterThan(heatmap.bMin);

    const fourier = computeFourierBoundary(sol, c.inputs, mesh.rEval, 4, 4);
    expect(fourier.modes.length).toBeGreaterThan(3);
  });

  it("returns explicit infeasible status when axis radius collapses", () => {
    const bad = solveNearAxis({
      rc: [1.0, -0.99],
      zs: [0.0, 0.0],
      nfp: 3,
      etabar: 1.0,
      order: "r1",
    });
    expect(bad.status).toBe("infeasible");
    expect(bad.reason).toBeTruthy();
  });
});
