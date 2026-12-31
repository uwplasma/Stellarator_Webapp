import { describe, expect, it } from "vitest";
import { coilField, prepareFieldLines, type TracedCoil } from "../../src/lib/fieldLines";
import { getRecommendedCoilDefaults, solveFieldJetCoils } from "../../src/lib/fieldJetCoilSolver";
import { parseVmecInput, surfaceCoilTarget } from "../../src/lib/surfaceCoilTarget";
import fs from "node:fs";

const circle = (n: number, at: (t: number) => number[], currentA: number): TracedCoil => ({
  points: Array.from({ length: n }, (_, i) => at((2 * Math.PI * i) / n)).flat(),
  currentA,
});

describe("field lines of coils", () => {
  it("has the known field at the centre of a circle", () => {
    const b = new Float64Array(3);
    coilField([circle(64, (t) => [0.5 * Math.cos(t), 0.5 * Math.sin(t), 0], 1e6)])(0, 0, 0, b);
    expect(b[2] / (4e-7 * Math.PI * 1e6)).toBeCloseTo(1, 6);
  });

  it("agrees with small steps through the full field for the precise QA", () => {
    const surface = parseVmecInput(fs.readFileSync("public/data/vmex-db-v1/inputs/input.qa-precise", "utf8"), "qa");
    const target = surfaceCoilTarget(surface);
    const coils = solveFieldJetCoils({
      ...getRecommendedCoilDefaults(2, 1, target.plasmaRadius),
      fourierOrder: 4,
      target,
      purpose: "surface",
    });
    const request = { coils: coils.coils, nfp: 2, boundary: surface.boundary, margin: 0.6 * coils.minCoilPlasmaDistance, turns: 40, lines: 6 };
    const { setup, trace } = prepareFieldLines(request);
    expect(setup.axis).not.toBeNull();
    expect(setup.fieldError).toBeLessThan(1e-3);

    const line = [0, 1, 2, 3, 4, 5].map(trace).filter((l) => l.closed)[0];
    expect(Math.abs(line.iota)).toBeGreaterThan(0.3);
    // The same line with twice the steps and no interpolation
    const field = coilField(coils.coils);
    const b = new Float64Array(3);
    const slope = (R: number, Z: number, phi: number) => {
      const [c, s] = [Math.cos(phi), Math.sin(phi)];
      field(R * c, R * s, Z, b);
      const f = R / (c * b[1] - s * b[0]);
      return [f * (c * b[0] + s * b[1]), f * b[2]];
    };
    let [R, Z] = [line.start[0], line.start[1]];
    const steps = 64, h = Math.PI / steps, periods = 20;
    for (let i = 0; i < periods * steps; i++) {
      const phi = i * h;
      const k1 = slope(R, Z, phi);
      const k2 = slope(R + (h / 2) * k1[0], Z + (h / 2) * k1[1], phi + h / 2);
      const k3 = slope(R + (h / 2) * k2[0], Z + (h / 2) * k2[1], phi + h / 2);
      const k4 = slope(R + h * k3[0], Z + h * k3[1], phi + h);
      R += (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
      Z += (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
    }
    const miss = Math.hypot(R - line.start[2 * periods], Z - line.start[2 * periods + 1]);
    console.log("difference after 10 turns [m]", miss, "field", setup.fieldError);
    expect(miss).toBeLessThan(1e-3);
  }, 60_000);
});
