import { afterEach, describe, it, expect, vi } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { entryToFieldJetTarget } from "../../src/lib/catalogCoilTarget";
import {
  axisFieldTerm,
  axisSecondTerm,
  coilDistanceTerm,
  curvatureTerm,
  forceTerm,
  keepOut,
  lengthTerm,
  limitRatio,
  LimitPenalty,
  meanSquaredCurvatureTerm,
  normalFieldTerm,
  plasmaDistanceTerm,
  type CoilState,
} from "../../src/lib/coilObjectives";
import {
  defaultCoilObjectives,
  getRecommendedCoilDefaults,
  solveFieldJetCoils,
  type FieldJetCoilInput,
  type FieldJetCoilResult,
} from "../../src/lib/fieldJetCoilSolver";
import { evaluateVmecSurface } from "../../src/lib/vmecSurface";
import { buildNearaxEssosFieldJetScript, type NearaxDatabaseEntry } from "../../src/lib/wave2Exports";

const { entries } = JSON.parse(
  fs.readFileSync(path.resolve(process.cwd(), "public/data/nearax-db-v1/catalog.json"), "utf8")
) as { entries: NearaxDatabaseEntry[] };
const entry = (slug: string) => entries.find((e) => e.slug === slug)!;

// Lets the test runner send its messages between long solves
afterEach(() => new Promise((resolve) => setImmediate(resolve)));

/** Two bent base coils and their images under a half turn, with r', r'' from the formulas. */
function bentCoils(): CoilState {
  const nBase = 2, nSeg = 32, size = nBase * nSeg * 3;
  const make = (n: number) => new Float64Array(n);
  const s: CoilState = {
    nBase, nSeg, fieldEvery: 1,
    basePts: make(size), baseD1: make(size), baseD2: make(size),
    gradBasePts: make(size), gradBaseD1: make(size), gradBaseD2: make(size),
    allPts: make(2 * size), allD1: make(2 * size), gradAllPts: make(2 * size), gradAllD1: make(2 * size),
  };
  for (let p = 0; p < nBase * nSeg; p++) {
    const t = (2 * Math.PI * p) / nSeg;
    const c = Math.floor(p / nSeg);
    const [a, b] = [0.35 + 0.05 * c, 0.06];
    const r = [1 + a * Math.cos(t), 0.2 + 0.22 * c + b * Math.sin(2 * t), a * Math.sin(t) + b * Math.cos(3 * t)];
    const d1 = [-a * Math.sin(t), 2 * b * Math.cos(2 * t), a * Math.cos(t) - 3 * b * Math.sin(3 * t)];
    const d2 = [-a * Math.cos(t), -4 * b * Math.sin(2 * t), -a * Math.sin(t) - 9 * b * Math.cos(3 * t)];
    for (let k = 0; k < 3; k++) {
      const turn = k < 2 ? -1 : 1;
      s.basePts[3 * p + k] = s.allPts[3 * p + k] = r[k];
      s.baseD1[3 * p + k] = s.allD1[3 * p + k] = d1[k];
      s.baseD2[3 * p + k] = d2[k];
      s.allPts[size + 3 * p + k] = turn * r[k];
      s.allD1[size + 3 * p + k] = turn * d1[k];
    }
  }
  return s;
}

const pairs = [
  ["basePts", "gradBasePts"],
  ["baseD1", "gradBaseD1"],
  ["baseD2", "gradBaseD2"],
  ["allPts", "gradAllPts"],
  ["allD1", "gradAllD1"],
] as const;

/** Largest relative difference between the gradient and central differences along fixed directions. */
function gradientError(value: (s: CoilState) => number): number {
  const s = bentCoils();
  expect(value(s)).toBeGreaterThan(0);
  const gradients = pairs.map(([, g]) => s[g].slice());
  let worst = 0;
  for (let k = 0; k < pairs.length; k++) {
    const [name] = pairs[k];
    const direction = s[name].map((_, i) => Math.cos(2 * i + 1));
    const slope = gradients[k].reduce((sum, g, i) => sum + g * direction[i], 0);
    const h = 1e-6;
    const start = s[name].slice();
    const at = (step: number) => {
      s[name].set(start.map((v, i) => v + step * direction[i]));
      return value(s);
    };
    const difference = (at(h) - at(-h)) / (2 * h);
    s[name].set(start);
    if (slope !== 0 || Math.abs(difference) > 1e-6) worst = Math.max(worst, Math.abs(slope / difference - 1));
  }
  return worst;
}

const limitValue = (term: (p: LimitPenalty) => void): number => {
  const penalty = new LimitPenalty(2.0, 32 * 2 * 32 * 4 * 32);
  term(penalty);
  return penalty.value;
};

describe("gradients of the coil objectives agree with finite differences", () => {
  const surface = evaluateVmecSurface(entry("precise-qa").vmec_boundary, 2, 6, 6, false);
  const points = Float64Array.from(surface.gamma);
  const weight = new Float64Array(36).fill(0.3);
  const axis = Float64Array.from([1, 0.1, 0.02, 0.95, 0.4, -0.05]);
  const target = { B: new Float64Array(6).fill(0.3), gradB: new Float64Array(18).fill(-0.2) };
  const fit = { B: new Float64Array(6), bDiff2: 0, gradBDiff2: 0, dScale: 0 };

  const second = {
    normals: Float64Array.from([1, 0, 0, 0.6, 0.8, 0]),
    binormals: Float64Array.from([0, 1, 0, -0.8, 0.6, 0]),
    nnn: Float64Array.from([0.4, -0.3]),
    nnb: Float64Array.from([-0.2, 0.1]),
    norm2: 4,
  };

  const terms: Record<string, (s: CoilState) => number> = {
    normalField: (s) => normalFieldTerm(surface, weight, 0.1, s.allPts, s.allD1, 3, s.gradAllPts, s.gradAllD1),
    axisField: (s) => {
      axisFieldTerm(axis, target, [1.5, 0], 0.1, s.allPts, s.allD1, 3, s.gradAllPts, s.gradAllD1, fit);
      return 1.5 * fit.bDiff2;
    },
    axisGradient: (s) => {
      axisFieldTerm(axis, target, [0, 0.5], 0.1, s.allPts, s.allD1, 3, s.gradAllPts, s.gradAllD1, fit);
      return 0.5 * fit.gradBDiff2;
    },
    axisSecond: (s) =>
      0.7 * axisSecondTerm(axis, second, 0.7, 0.1, s.allPts, s.allD1, 3, s.gradAllPts, s.gradAllD1).error2,
    length: (s) => limitValue((p) => lengthTerm(s, 2.0, p)),
    curvature: (s) => limitValue((p) => curvatureTerm(s, 2.5, p)),
    meanSquaredCurvature: (s) => limitValue((p) => meanSquaredCurvatureTerm(s, 4.0, p)),
    coilDistance: (s) => limitValue((p) => coilDistanceTerm(s, 0.3, p)),
    plasmaDistance: (s) => limitValue((p) => plasmaDistanceTerm(s, keepOut(points, 6), 0.35, p)),
    force: (s) => limitValue((p) => forceTerm(s, 0.1, 3.0, 0.5, p)),
  };

  it.each(Object.keys(terms))("%s", (name) => {
    const error = gradientError((s) => {
      for (const [, g] of pairs) s[g].fill(0);
      return terms[name](s);
    });
    expect(error).toBeLessThan(1e-5);
  });

  it("has the second derivatives of the field that differences give", () => {
    const s = bentCoils();
    const [n, b] = [second.normals.slice(3), second.binormals.slice(3)];
    const h = 1e-3;
    const field = (step: number) => {
      const at = axis.slice(3).map((v, k) => v + step * n[k]);
      const near = { B: new Float64Array(3), bDiff2: 0, gradBDiff2: 0, dScale: 0 };
      axisFieldTerm(at, target, [0, 0], 0.1, s.allPts, s.allD1, 3, s.gradAllPts, s.gradAllD1, near);
      return near.B;
    };
    const [up, mid, down] = [field(h), field(0), field(-h)];
    const along = (e: Float64Array) => e.reduce((sum, v, k) => sum + (v * (up[k] - 2 * mid[k] + down[k])) / (h * h), 0);
    const exact = { normals: n, binormals: b, nnn: Float64Array.of(along(n)), nnb: Float64Array.of(along(b)), norm2: 1 };
    const error = (goal: typeof exact) =>
      Math.sqrt(axisSecondTerm(axis.slice(3), goal, 0, 0.1, s.allPts, s.allD1, 3, s.gradAllPts, s.gradAllD1).error2);
    const size = error({ ...exact, nnn: new Float64Array(1), nnb: new Float64Array(1) });
    expect(size).toBeGreaterThan(0.1);
    expect(error(exact) / size).toBeLessThan(1e-3);
  });
});

const inputFor = (slug: string): FieldJetCoilInput => {
  const e = entry(slug);
  const d = getRecommendedCoilDefaults(e.nfp, e.metrics.min_R0, e.metrics.eval_radius, e.metrics.min_L_grad_B);
  return { ...d, target: entryToFieldJetTarget(e)! };
};

describe("augmented Lagrangian", () => {
  it.each(["precise-qa", "precise-qh", "qi-nfp2-smooth"])("meets all limits within 1 percent for %s", (slug) => {
    const input = inputFor(slug);
    const objectives = defaultCoilObjectives(input);
    objectives.length.limit *= 0.9;
    objectives.meanSquaredCurvature = { on: true, weight: 1, limit: 12 };
    const r = solveFieldJetCoils({ ...input, objectives, method: "augmented" });
    expect(r.limits.map((l) => l.id)).toEqual(["length", "curvature", "meanSquaredCurvature", "coilDistance", "plasmaDistance"]);
    for (const { id, value, limit, met } of r.limits) {
      const broken = id.endsWith("Distance") ? limit / value : value / limit;
      expect(broken, id).toBeLessThanOrEqual(1.01);
      expect(met, id).toBe(true);
    }
  }, 120_000);

  it("holds B.n/B below a limit without switching off the current", () => {
    const input = inputFor("precise-qa");
    const objectives = defaultCoilObjectives(input);
    Object.assign(objectives.normalField, { asLimit: true, limit: 0.004 });
    const r = solveFieldJetCoils({ ...input, objectives, method: "augmented" });
    expect(r.plasmaBnOverB).toBeLessThan(1.01 * 0.004);
    expect(r.finalBRelError).toBeLessThan(0.02);
  }, 60_000);

  it("says so when the limits cannot be met", () => {
    const input = inputFor("precise-qa");
    const objectives = defaultCoilObjectives(input);
    objectives.length.limit = 0.5;
    const r = solveFieldJetCoils({ ...input, objectives, method: "augmented" });
    expect(r.limits.some((l) => !l.met)).toBe(true);
    expect(r.physicsNotes.join(" ")).toContain("No coils were found that meet all limits.");
    expect(r.converged).toBe(false);
  }, 120_000);

  it("gives the least bad coils when the limits cannot be met", () => {
    const input = inputFor("precise-qa");
    const objectives = defaultCoilObjectives(input);
    objectives.length.limit = 0.5;
    Object.assign(objectives.normalField, { asLimit: true });
    const missedBy = (r: FieldJetCoilResult) =>
      r.limits
        .filter((l) => !l.met)
        .reduce((sum, { id, value, limit }) => sum + Math.log(limitRatio(id, value, limit)), 0);
    const seen: number[] = [];
    const r = solveFieldJetCoils({ ...input, objectives, method: "augmented" }, (present) => seen.push(missedBy(present)));
    expect(missedBy(r)).toBeLessThanOrEqual(Math.min(...seen));
    expect(r.maxCurvature).toBeLessThan(12);
    expect(r.reached.plasmaDistance!).toBeGreaterThan(0.05);
  }, 120_000);

  it("gives the same coils with and without progress updates", () => {
    const input = inputFor("precise-qh");
    const objectives = defaultCoilObjectives(input);
    Object.assign(objectives.normalField, { asLimit: true });
    const run = (onProgress?: () => void) =>
      solveFieldJetCoils({ ...input, objectives, method: "augmented", maxIterations: 600 }, undefined, onProgress);
    const quiet = run();
    // Each look at the clock is one second later, so every recorded step sends an update
    let now = 0;
    const clock = vi.spyOn(performance, "now").mockImplementation(() => (now += 1000));
    let updates = 0;
    const loud = run(() => updates++);
    clock.mockRestore();
    expect(updates).toBeGreaterThan(50);
    expect(loud.iterations).toBe(quiet.iterations);
    expect(loud.dofs).toEqual(quiet.dofs);
  }, 120_000);

  it("speaks of the step limit only when it is reached", () => {
    const input = inputFor("precise-qa");
    const full = solveFieldJetCoils({ ...input, method: "augmented" });
    expect(full.limits.every((l) => l.met)).toBe(true);
    expect(full.physicsNotes.join(" ")).not.toContain("stopped early");
    const short = solveFieldJetCoils({ ...input, method: "augmented", maxIterations: 200 });
    expect(short.physicsNotes.join(" ")).toContain("200-iteration cap");
  }, 60_000);
});

describe("distances that are not positive", () => {
  it("never meet a limit and rank worst", () => {
    for (const value of [0, -0.1, Number.NaN]) expect(limitRatio("plasmaDistance", value, 0.1)).toBe(Infinity);
    expect(limitRatio("length", Number.NaN, 3)).toBe(Infinity);
    expect(limitRatio("plasmaDistance", 0.2, 0.1)).toBe(0.5);
    expect(limitRatio("length", 6, 3)).toBe(2);
  });

  it("are reported as a missed limit when coils lie inside the plasma", () => {
    // Without a boundary the distance is that to the axis less the plasma radius, here far larger than the coils
    const input = inputFor("precise-qa");
    const target = { ...input.target, plasmaBoundary: undefined, plasmaRadius: 3 };
    const objectives = defaultCoilObjectives({ ...input, target });
    for (const id of ["length", "curvature", "coilDistance"] as const) objectives[id].on = false;
    objectives.plasmaDistance.weight = 1e-9; // keeps the search from moving the coils out
    for (const method of ["weighted", "augmented"] as const) {
      const r = solveFieldJetCoils({ ...input, target, objectives, method, maxIterations: 3 });
      const gap = r.limits.find((l) => l.id === "plasmaDistance")!;
      expect(gap.value).toBeLessThan(0);
      expect(gap.met).toBe(false);
    }
  });
});

describe("continuing and exporting", () => {
  it("says when the coils are still those of the start", () => {
    const input = inputFor("precise-qa");
    // Circles meet a wide length limit, so with nothing else to improve they stay
    const objectives = defaultCoilObjectives(input);
    for (const id of Object.keys(objectives) as (keyof typeof objectives)[]) objectives[id].on = id === "length";
    const run = { ...input, method: "augmented" as const, maxIterations: 20 };
    const circles = solveFieldJetCoils({ ...run, objectives });
    expect([circles.isStart, circles.startedFrom]).toEqual([true, "circles"]);
    const next = solveFieldJetCoils({ ...run, method: "weighted", start: { dofs: circles.dofs, fourierOrder: circles.fourierOrder } });
    expect([next.isStart, next.startedFrom]).toEqual([false, "coils"]);
  });

  it("goes on from earlier coils and does not raise the minimized value", () => {
    const input = inputFor("precise-qa");
    const first = solveFieldJetCoils({ ...input, maxIterations: 40 });
    const next = solveFieldJetCoils({ ...input, start: { dofs: first.dofs, fourierOrder: first.fourierOrder } });
    expect(next.minimizedValue).toBeLessThanOrEqual(first.minimizedValue);
    expect(next.initialBRelError).toBeCloseTo(first.finalBRelError, 10);
  }, 60_000);

  it("records the distances of the coils during the run", () => {
    const r = solveFieldJetCoils(inputFor("precise-qa"));
    const last = r.history[r.history.length - 1].limitUse;
    for (const id of ["coilDistance", "plasmaDistance"] as const) {
      const { value, limit } = r.limits.find((l) => l.id === id)!;
      expect(Math.abs(last[id]! / (limit / value) - 1), id).toBeLessThan(0.02);
    }
  }, 60_000);

  it("writes the terms, weights and limits into the ESSOS script", () => {
    const input = inputFor("precise-qa");
    const objectives = defaultCoilObjectives(input);
    objectives.force = { on: true, weight: 2, limit: 150_000 };
    objectives.axisGradient.on = false;
    const r = solveFieldJetCoils({ ...input, objectives, maxIterations: 20 });
    const e = entry("precise-qa");
    const script = buildNearaxEssosFieldJetScript(
      {
        title: e.name, slug: e.slug, mode: e.mode, order: e.order, nfp: e.nfp, evalRadius: e.metrics.eval_radius,
        rc: e.inputs.rc, zs: e.inputs.zs, etabar: e.inputs.etabar, plasmaBoundary: e.vmec_boundary,
      },
      r
    );
    expect(script).toContain('"force": (2, 150000)');
    expect(script).toContain('"normalField": (15, None)');
    expect(script).not.toContain('"axisGradient": (');
    expect(script).toContain('METHOD = "weighted"');
  }, 60_000);
});
