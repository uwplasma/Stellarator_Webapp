import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { solveNearAxis } from "../../src/lib/nearAxisMath";
import {
  axisSecondDerivativesQs,
  solveNearAxisSecondOrder,
  buildSecondOrderFluxSurfaceMesh,
  buildSecondOrderBoozerHeatmap,
} from "../../src/lib/nearAxisSecondOrder";

interface GoldenR2Case {
  label: string;
  inputs: {
    nfp: number;
    rc: number[];
    zs: number[];
    etabar: number;
    B0: number;
    I2: number;
    p2: number;
    B2c: number;
    B2s: number;
    nphi: number;
  };
  expected: {
    iota: number;
    B20_mean: number;
    B20_variation: number;
    B20: number[];
    d2_volume_d_psi2: number;
    DMerc_times_r2: number;
    r_singularity: number;
    B_axis: number[];
    grad_B_axis: number[];
  };
}

const FIXTURE_PATH = path.resolve(process.cwd(), "tests/fixtures/nearax_r2_golden_v1.json");

describe("TypeScript 2nd-order (r2) Qsc solver parity vs NEARAX (< 1e-6)", () => {
  const fixture = JSON.parse(fs.readFileSync(FIXTURE_PATH, "utf8")) as {
    cases: GoldenR2Case[];
  };

  it("matches NEARAX r2 on B20, B20_variation, magnetic well, Mercier, r_singularity, and field jet to < 1e-6", () => {
    expect(fixture.cases.length).toBeGreaterThanOrEqual(6);

    // Warm V8 JIT
    const w0 = fixture.cases[0];
    solveNearAxisSecondOrder(solveNearAxis(w0.inputs), w0.inputs);

    for (const c of fixture.cases) {
      const t0 = performance.now();
      const sol1 = solveNearAxis(c.inputs);
      const sol2 = solveNearAxisSecondOrder(sol1, c.inputs);
      const dt = performance.now() - t0;

      expect(sol1.status, `${c.label} r1`).toBe("ok");
      expect(sol2.status, `${c.label} r2: ${sol2.reason}`).toBe("ok");

      const b20MeanErr = Math.abs(sol2.B20_mean - c.expected.B20_mean);
      const b20VarErr =
        Math.abs(sol2.B20_variation - c.expected.B20_variation) /
        Math.max(1.0, Math.abs(c.expected.B20_variation));
      let b20MaxErr = 0;
      for (let i = 0; i < sol2.B20.length; i++) {
        b20MaxErr = Math.max(b20MaxErr, Math.abs(sol2.B20[i] - c.expected.B20[i]));
      }
      const wellRelErr =
        Math.abs(sol2.d2_volume_d_psi2 - c.expected.d2_volume_d_psi2) /
        Math.max(1.0, Math.abs(c.expected.d2_volume_d_psi2));
      const mercErr =
        Math.abs(sol2.DMerc_times_r2 - c.expected.DMerc_times_r2) /
        Math.max(1.0, Math.abs(c.expected.DMerc_times_r2));
      const rSingRelErr =
        Math.abs(sol2.r_singularity - c.expected.r_singularity) / c.expected.r_singularity;

      let bAxisMaxErr = 0;
      for (let i = 0; i < sol2.B_axis.length; i++) {
        bAxisMaxErr = Math.max(bAxisMaxErr, Math.abs(sol2.B_axis[i] - c.expected.B_axis[i]));
      }
      let gradBMaxErr = 0;
      for (let i = 0; i < sol2.grad_B_axis.length; i++) {
        gradBMaxErr = Math.max(gradBMaxErr, Math.abs(sol2.grad_B_axis[i] - c.expected.grad_B_axis[i]));
      }

      expect(b20MeanErr, `${c.label} B20_mean`).toBeLessThan(1e-6);
      expect(b20VarErr, `${c.label} B20_variation`).toBeLessThan(1e-6);
      expect(b20MaxErr, `${c.label} B20 profile`).toBeLessThan(1e-6);
      expect(wellRelErr, `${c.label} d2V/dpsi2`).toBeLessThan(1e-6);
      expect(mercErr, `${c.label} DMerc_times_r2`).toBeLessThan(1e-6);
      expect(rSingRelErr, `${c.label} r_singularity`).toBeLessThan(1e-5);
      expect(bAxisMaxErr, `${c.label} B_axis`).toBeLessThan(1e-6);
      expect(gradBMaxErr, `${c.label} grad_B_axis`).toBeLessThan(1e-6);

      console.log(
        `[NEARAX r2 parity] ${c.label.padEnd(28)} B20_err=${b20MaxErr.toExponential(2)} ` +
          `well_rel=${wellRelErr.toExponential(2)} rSing_rel=${rSingRelErr.toExponential(2)} ` +
          `gradB_err=${gradBMaxErr.toExponential(2)} t=${dt.toFixed(2)}ms`
      );
    }
  });

  it("builds 2nd-order 3D flux-surface mesh and 2nd-order Boozer heatmap", () => {
    const c = fixture.cases[3]; // precise QA
    const sol1 = solveNearAxis(c.inputs);
    const sol2 = solveNearAxisSecondOrder(sol1, c.inputs);
    expect(sol2.status).toBe("ok");

    const mesh = buildSecondOrderFluxSurfaceMesh(sol1, sol2, c.inputs, 0.08, 32);
    expect(mesh.rEval).toBeLessThanOrEqual(0.78 * sol2.r_singularity + 1e-9);
    expect(mesh.positions.length).toBeGreaterThan(1000);
    expect(mesh.bMax).toBeGreaterThan(mesh.bMin);

    const boozer = buildSecondOrderBoozerHeatmap(sol1, sol2, c.inputs, mesh.rEval, 48, 48);
    expect(boozer.values.length).toBe(48 * 48);
    expect(boozer.bMax).toBeGreaterThan(boozer.bMin);
  });

  // Values of total_field_jet in NEARAX along the normal, for the normal and binormal components of the field
  it.each([
    ["precise-qa", 2.880042727671691, -0.7217650471349136],
    ["precise-qh", 0.32942518544271315, 6.608599545391692],
  ])("has the second derivatives of the field on the axis for %s", (slug, nnn, nnb) => {
    const { entries } = JSON.parse(fs.readFileSync(path.resolve(process.cwd(), "public/data/nearax-db-v1/catalog.json"), "utf8"));
    const e = entries.find((entry: { slug: string }) => entry.slug === slug);
    const inputs = { ...e.inputs, nfp: e.nfp, nphi: 91 };
    const sol = solveNearAxis(inputs);
    const second = axisSecondDerivativesQs(sol, solveNearAxisSecondOrder(sol, inputs), inputs.B0 ?? 1);
    expect(second.nnn[25]).toBeCloseTo(nnn, 6);
    expect(second.nnb[25]).toBeCloseTo(nnb, 6);
  });
});
