import { describe, it, expect } from "vitest";
import {
  runFieldLineTrace,
  HARD_MAX_PARTICLES,
  HARD_MAX_STEPS,
} from "../../src/lib/fieldLineStepper";

describe("Bounded field-line and guiding-center orbit stepper", () => {
  it("produces confined nested Poincare punctures at zero perturbation", () => {
    const res = runFieldLineTrace({
      mode: "modular_coils",
      nfp: 3,
      iota: 0.62,
      axisR0: 1.0,
      rc1: 0.12,
      zs1: 0.12,
      perturbation: 0.0,
      traceKind: "field_line",
      nStarts: 6,
      nTransits: 20,
      stepsPerPeriod: 20,
      wallRadius: 0.3,
    });

    expect(res.status).toBe("ok");
    expect(res.counts.confined).toBe(6);
    expect(res.counts.lost).toBe(0);
    expect(res.punctures.length).toBeGreaterThan(100);
    expect(res.ribbons.length).toBe(4);
  });

  it("enforces hard particle and step caps and classifies lost orbits cleanly", () => {
    const res = runFieldLineTrace({
      mode: "modular_coils",
      nfp: 3,
      iota: 0.4,
      axisR0: 1.0,
      rc1: 0.1,
      zs1: 0.1,
      perturbation: 0.12,
      traceKind: "guiding_center",
      pitchLambda: 0.8,
      nStarts: 99,
      nTransits: 500,
      stepsPerPeriod: 24,
      maxSteps: 999999,
      wallRadius: 0.18,
    });

    expect(res.status).toBe("ok");
    const total = res.counts.confined + res.counts.lost + res.counts.unresolved;
    expect(total).toBe(HARD_MAX_PARTICLES);
    expect(res.stepsTaken).toBeLessThanOrEqual(HARD_MAX_PARTICLES * HARD_MAX_STEPS);
  });
});
