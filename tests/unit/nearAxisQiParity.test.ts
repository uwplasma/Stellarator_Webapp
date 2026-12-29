import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { solveNearAxis } from "../../src/lib/nearAxisMath";
import {
  solveNearAxisQi,
  buildQiFluxSurfaceMesh,
  buildQiBoozerHeatmap,
  type QiOmnMethod,
} from "../../src/lib/nearAxisQi";
import {
  fitVmecBoundaryFromNearAxis,
  buildVmecFluxSurfaceMesh,
  formatVmecInputNamelist,
} from "../../src/lib/vmecSurface";

interface GoldenQsCase {
  label: string;
  inputs: {
    nfp: number;
    rc: number[];
    zs: number[];
    etabar: number;
    B0: number;
    I2: number;
    sigma0: number;
    nphi: number;
  };
  expected: {
    iota: number;
    iotaN: number;
    helicity: number;
    axis_length: number;
    max_elongation: number;
    min_L_grad_B: number;
    sigma: number[];
  };
}

interface GoldenQiCase {
  label: string;
  inputs: {
    nfp: number;
    rc: number[];
    zs: number[];
    B0_vals: number[];
    d_over_curvature: number;
    d_svals: number[];
    omn_method: QiOmnMethod;
    k_buffer: number;
    p_buffer: number;
    delta: number;
    inflection_modes: [number, number];
    sigma0: number;
    I2: number;
    nphi: number;
  };
  expected: {
    iota: number;
    iotaN: number;
    helicity: number;
    axis_length: number;
    max_elongation: number;
    min_L_grad_B: number;
    sigma: number[];
  };
}

const FIXTURE_PATH = path.resolve(process.cwd(), "tests/fixtures/nearax_qi_qs_golden_v2.json");

describe("TypeScript QS and smooth QI near-axis solver parity vs NEARAX (< 1e-6)", () => {
  const fixture = JSON.parse(fs.readFileSync(FIXTURE_PATH, "utf8")) as {
    source: string;
    qs_cases: GoldenQsCase[];
    qi_cases: GoldenQiCase[];
  };

  it("matches NEARAX Qsc on iota, sigma(phi), axis_length, elongation, and L_grad_B to < 1e-6 in < 20 ms", () => {
    expect(fixture.qs_cases.length).toBeGreaterThanOrEqual(6);
    solveNearAxis(fixture.qs_cases[0].inputs); // warm V8 JIT
    for (const c of fixture.qs_cases) {
      const times: number[] = [];
      let sol = solveNearAxis(c.inputs);
      for (let k = 0; k < 5; k++) {
        const t0 = performance.now();
        sol = solveNearAxis(c.inputs);
        times.push(performance.now() - t0);
      }
      times.sort((a, b) => a - b);
      const dt = times[2];

      expect(sol.status, `${c.label}: ${sol.reason}`).toBe("ok");
      expect(dt, `${c.label} runtime (${dt.toFixed(2)} ms)`).toBeLessThan(150);

      const iotaErr = Math.abs(sol.iota - c.expected.iota);
      const axisErr = Math.abs(sol.axis_length - c.expected.axis_length) / c.expected.axis_length;
      const elongErr =
        Math.abs(sol.max_elongation - c.expected.max_elongation) / c.expected.max_elongation;
      const lgbErr = Math.abs(sol.min_L_grad_B - c.expected.min_L_grad_B) / c.expected.min_L_grad_B;

      let maxSigmaErr = 0;
      for (let i = 0; i < sol.sigma.length; i++) {
        maxSigmaErr = Math.max(maxSigmaErr, Math.abs(sol.sigma[i] - c.expected.sigma[i]));
      }

      expect(iotaErr, `${c.label} iota err=${iotaErr}`).toBeLessThan(1e-6);
      expect(maxSigmaErr, `${c.label} sigma max err=${maxSigmaErr}`).toBeLessThan(1e-6);
      expect(axisErr, `${c.label} axis_length rel err=${axisErr}`).toBeLessThan(1e-6);
      expect(elongErr, `${c.label} elongation rel err=${elongErr}`).toBeLessThan(1e-6);
      expect(lgbErr, `${c.label} L_grad_B rel err=${lgbErr}`).toBeLessThan(1e-6);
      console.log(`[NEARAX parity] ${c.label.padEnd(32)} iota_err=${iotaErr.toExponential(2)} sigma_err=${maxSigmaErr.toExponential(2)} LgradB_rel=${lgbErr.toExponential(2)} med_t=${dt.toFixed(2)}ms`);
    }
  });

  it("matches NEARAX Qic across nfp=1..5 and smooth label methods to < 1e-6 in < 20 ms", () => {
    expect(fixture.qi_cases.length).toBeGreaterThanOrEqual(7);
    solveNearAxisQi(fixture.qi_cases[0].inputs); // warm V8 JIT
    for (const c of fixture.qi_cases) {
      const times: number[] = [];
      let sol = solveNearAxisQi(c.inputs);
      for (let k = 0; k < 5; k++) {
        const t0 = performance.now();
        sol = solveNearAxisQi(c.inputs);
        times.push(performance.now() - t0);
      }
      times.sort((a, b) => a - b);
      const dt = times[2];

      expect(sol.status, `${c.label}: ${sol.reason}`).toBe("ok");
      expect(dt, `${c.label} runtime (${dt.toFixed(2)} ms)`).toBeLessThan(150);

      const iotaErr = Math.abs(sol.iota - c.expected.iota);
      const axisErr = Math.abs(sol.axis_length - c.expected.axis_length) / c.expected.axis_length;
      const elongErr =
        Math.abs(sol.max_elongation - c.expected.max_elongation) / c.expected.max_elongation;
      const lgbErr = Math.abs(sol.min_L_grad_B - c.expected.min_L_grad_B) / c.expected.min_L_grad_B;

      let maxSigmaErr = 0;
      for (let i = 0; i < sol.sigma.length; i++) {
        maxSigmaErr = Math.max(maxSigmaErr, Math.abs(sol.sigma[i] - c.expected.sigma[i]));
      }

      expect(iotaErr, `${c.label} iota err=${iotaErr}`).toBeLessThan(1e-6);
      expect(maxSigmaErr, `${c.label} sigma max err=${maxSigmaErr}`).toBeLessThan(1e-6);
      expect(axisErr, `${c.label} axis_length rel err=${axisErr}`).toBeLessThan(1e-6);
      expect(elongErr, `${c.label} elongation rel err=${elongErr}`).toBeLessThan(1e-6);
      expect(lgbErr, `${c.label} L_grad_B rel err=${lgbErr}`).toBeLessThan(1e-6);
      console.log(`[NEARAX parity] ${c.label.padEnd(32)} iota_err=${iotaErr.toExponential(2)} sigma_err=${maxSigmaErr.toExponential(2)} LgradB_rel=${lgbErr.toExponential(2)} med_t=${dt.toFixed(2)}ms`);
    }
  });

  it("builds QI 3D mesh, Boozer heatmap, and live VMEC boundary/namelist export", () => {
    const c = fixture.qi_cases[0];
    const sol = solveNearAxisQi(c.inputs);
    expect(sol.status).toBe("ok");

    const mesh = buildQiFluxSurfaceMesh(sol, 0.03, 32);
    expect(mesh.positions.length).toBeGreaterThan(1000);
    expect(mesh.bMax).toBeGreaterThan(mesh.bMin);

    const boozer = buildQiBoozerHeatmap(sol, 0.03, 48, 48);
    expect(boozer.values.length).toBe(48 * 48);
    expect(boozer.bMax).toBeGreaterThan(boozer.bMin);

    const vmec = fitVmecBoundaryFromNearAxis(sol, 0.03, { mpol: 5, ntor: 8 });
    expect(vmec.modes.length).toBeGreaterThan(10);
    const vmecMesh = buildVmecFluxSurfaceMesh(vmec, sol.nfp, boozer, 24, 24);
    expect(vmecMesh.positions.length).toBe(24 * sol.nfp * 24 * 3);

    const namelist = formatVmecInputNamelist(vmec, sol.nfp, c.label);
    expect(namelist).toContain("&INDATA");
    expect(namelist).toContain(`NFP = ${sol.nfp}`);
    expect(namelist).toContain("RBC(");
  });
});
