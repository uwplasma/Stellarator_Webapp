import {
  builderSolveInputKey,
  selectCurrentBuilderResult,
  type AcceptedWorkerResult,
} from "../../src/lib/builderWorkerState";
import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import type { CatalogRow } from "../../src/lib/binaryCatalog";
import {
  buildBuilderExportRecord,
  buildNearaxPythonScript,
  rowToJson,
  rowsToCsv,
} from "../../src/lib/exportFormats";
import { buildFluxSurfaceMesh, solveNearAxis } from "../../src/lib/nearAxisMath";

const MANIFEST_PATH = path.resolve(process.cwd(), "public/data/curated-v1/manifest.json");

describe("NearAxisBuilder export safety and curated XGStels presets", () => {
  it("clears solution and blocks JSON, CSV, and NEARAX exports on impossible inputs (rc1 = 1.2)", () => {
    const sol = solveNearAxis({
      rc: [1.0, 1.2, 0.0, 0.0],
      zs: [0.0, 0.15, 0.0, 0.0],
      nfp: 2,
      etabar: 0.9,
      nphi: 71,
    });
    expect(sol.status).toBe("infeasible");

    const clearedSolution = sol.status === "ok" ? sol : null;
    expect(clearedSolution).toBeNull();

    const record = buildBuilderExportRecord(clearedSolution, null, {
      nfp: 2,
      rc1: 1.2,
      rc2: 0.0,
      rc3: 0.0,
      zs1: 0.15,
      zs2: 0.0,
      zs3: 0.0,
      etabar: 0.9,
      B2c: -0.6,
      p2: -10000,
    });
    expect(record).toBeNull();

    expect(() => rowToJson(null)).toThrow(/valid solution/i);
    expect(() => rowsToCsv([null])).toThrow(/valid solution/i);
    expect(() => rowsToCsv([])).toThrow(/valid solution/i);
    expect(() => buildNearaxPythonScript(null)).toThrow(/valid solution/i);
  });

  it("exports exact stored XGStels.db values verbatim (including L_grad_grad_B) for unedited rows, and browser 1st-order only once edited", () => {
    const storedRow: CatalogRow = {
      id: 61083,
      nfp: 4,
      rc1: -0.6554299,
      rc2: 0.05173871,
      rc3: 0.007905093,
      zs1: -0.6775354,
      zs2: 0.048601277,
      zs3: 0.009957209,
      etabar: -1.2233214,
      B2c: -0.017525554,
      p2: -16714.875,
      axis_length: 18.125580067333743,
      min_R0: 0.4042139025405047,
      iota: -2.88909994636907,
      max_elongation: 3.333983156743708,
      min_L_grad_B: 0.5853113697024543,
      r_singularity: 0.345750045480913,
      L_grad_grad_B: 0.400655435803441,
      B20_variation: 0.2313221055258492,
      beta: 0.0025109466707982,
      DMerc_times_r2: 0.0062340949633536,
    };

    const sol = solveNearAxis({
      rc: [1.0, storedRow.rc1!, storedRow.rc2!, storedRow.rc3!],
      zs: [0.0, storedRow.zs1!, storedRow.zs2!, storedRow.zs3!],
      nfp: storedRow.nfp,
      etabar: storedRow.etabar!,
      nphi: 71,
    });
    expect(sol.status).toBe("ok");

    // Unedited catalog/preset row -> exact stored XGStels.db values verbatim
    const unedited = buildBuilderExportRecord(sol, storedRow, {
      nfp: storedRow.nfp,
      rc1: storedRow.rc1!,
      rc2: storedRow.rc2!,
      rc3: storedRow.rc3!,
      zs1: storedRow.zs1!,
      zs2: storedRow.zs2!,
      zs3: storedRow.zs3!,
      etabar: storedRow.etabar!,
      B2c: storedRow.B2c!,
      p2: storedRow.p2!,
    });
    expect(unedited).not.toBeNull();
    expect(unedited!.source).toBe("XGStels.db");

    const parsedJson = JSON.parse(rowToJson(unedited!.row, unedited!.source));
    expect(parsedJson.source).toBe("XGStels.db");
    expect(parsedJson.id).toBe(61083);
    expect(parsedJson.diagnostics.iota).toBe(storedRow.iota);
    expect(parsedJson.diagnostics.axis_length).toBe(storedRow.axis_length);
    expect(parsedJson.diagnostics.max_elongation).toBe(storedRow.max_elongation);
    expect(parsedJson.diagnostics.min_L_grad_B).toBe(storedRow.min_L_grad_B);
    expect(parsedJson.diagnostics.r_singularity).toBe(storedRow.r_singularity);
    expect(parsedJson.diagnostics.B20_variation).toBe(storedRow.B20_variation);
    expect(parsedJson.diagnostics.beta).toBe(storedRow.beta);
    expect(parsedJson.diagnostics.DMerc_times_r2).toBe(storedRow.DMerc_times_r2);
    expect(parsedJson.diagnostics.L_grad_grad_B).toBe(storedRow.L_grad_grad_B);

    const csv = rowsToCsv([unedited!.row]);
    expect(csv).toContain("L_grad_grad_B");
    expect(csv).toContain(String(storedRow.L_grad_grad_B));

    // User-edited row -> browser_1st_order only (no stale stored 2nd-order fields)
    const edited = buildBuilderExportRecord(sol, null, {
      nfp: storedRow.nfp,
      rc1: storedRow.rc1! + 0.01,
      rc2: storedRow.rc2!,
      rc3: storedRow.rc3!,
      zs1: storedRow.zs1!,
      zs2: storedRow.zs2!,
      zs3: storedRow.zs3!,
      etabar: storedRow.etabar!,
      B2c: storedRow.B2c!,
      p2: storedRow.p2!,
    });
    expect(edited).not.toBeNull();
    expect(edited!.source).toBe("browser_1st_order");

    const editedJson = JSON.parse(rowToJson(edited!.row, edited!.source));
    expect(editedJson.source).toBe("browser_1st_order");
    expect(editedJson.id).toBeNull();
    expect(editedJson.diagnostics.iota).toBe(sol.iota);
    expect(editedJson.diagnostics.r_singularity).toBeUndefined();
    expect(editedJson.diagnostics.B20_variation).toBeUndefined();
    expect(editedJson.diagnostics.beta).toBeUndefined();
    expect(editedJson.diagnostics.DMerc_times_r2).toBeUndefined();
    expect(editedJson.diagnostics.L_grad_grad_B).toBeUndefined();

    const editedCsv = rowsToCsv([edited!.row]);
    expect(editedCsv).not.toContain("r_singularity");
    expect(editedCsv).not.toContain("L_grad_grad_B");
  });

  it("verifies all 4 curated XGStels presets solve cleanly and clamp display radius strictly below r_singularity", () => {
    const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, "utf8")) as {
      benchmarks: Array<{
        slug: string;
        xgstels_id: number;
        nfp: number;
        rc: number[];
        zs: number[];
        etabar: number;
        opening_radius: number;
        stored_metrics: {
          axis_length: number;
          iota: number;
          max_elongation: number;
          min_L_grad_B: number;
          r_singularity: number;
          L_grad_grad_B: number;
          B20_variation: number;
          beta: number;
          DMerc_times_r2: number;
        };
      }>;
    };

    expect(manifest.benchmarks.length).toBe(4);
    const nfps = manifest.benchmarks.map((b) => b.nfp);
    expect(new Set(nfps).size).toBe(4);

    for (const b of manifest.benchmarks) {
      expect(b.xgstels_id).toBeGreaterThan(0);
      expect(b.stored_metrics.max_elongation).toBeLessThanOrEqual(4.5);
      expect(b.stored_metrics.r_singularity).toBeGreaterThanOrEqual(0.12);
      expect(b.opening_radius).toBeLessThan(0.65 * b.stored_metrics.r_singularity);

      const sol = solveNearAxis({
        rc: b.rc,
        zs: b.zs,
        nfp: b.nfp,
        etabar: b.etabar,
        nphi: 71,
      });
      expect(sol.status, `Preset ${b.slug} failed`).toBe("ok");
      expect(Math.abs(sol.iota - b.stored_metrics.iota)).toBeLessThan(1e-4);

      const cap = 0.85 * b.stored_metrics.r_singularity;
      const mesh = buildFluxSurfaceMesh(sol, { rc: b.rc, zs: b.zs, nfp: b.nfp, etabar: b.etabar }, 0.5, 36, cap);
      expect(mesh.rEval).toBeLessThanOrEqual(cap + 1e-12);
      expect(mesh.rEval).toBeLessThan(b.stored_metrics.r_singularity);
    }

    // Even for a tiny r_singularity (< 0.02 m), mesh clamp must never exceed 0.85 * r_singularity.
    const first = manifest.benchmarks[0];
    const sol0 = solveNearAxis({ rc: first.rc, zs: first.zs, nfp: first.nfp, etabar: first.etabar, nphi: 71 });
    const tinySing = 0.015;
    const tinyMesh = buildFluxSurfaceMesh(
      sol0,
      { rc: first.rc, zs: first.zs, nfp: first.nfp, etabar: first.etabar },
      0.05,
      36,
      0.85 * tinySing
    );
    expect(tinyMesh.rEval).toBeLessThanOrEqual(0.85 * tinySing + 1e-12);
    expect(tinyMesh.rEval).toBeLessThan(tinySing);
  });
});


describe("delayed worker race protection", () => {
  it("hides stale results and blocks export while a delayed worker handles etabar = 0", () => {
    const validInputs = {
      nfp: 2,
      rc1: -0.625766,
      rc2: 0.088263,
      rc3: -0.008568,
      zs1: 0.62834,
      zs2: -0.072578,
      zs3: 0.00791,
      etabar: -0.955723,
    };
    const invalidInputs = { ...validInputs, etabar: 0 };

    let latestReqId = 0;
    const keyById = new Map<number, string>();
    const pending: Array<{ requestId: number; inputs: typeof validInputs }> = [];
    let accepted: AcceptedWorkerResult<ReturnType<typeof solveNearAxis>> | null = null;

    function dispatch(inputs: typeof validInputs) {
      const requestId = ++latestReqId;
      keyById.set(requestId, builderSolveInputKey(inputs));
      pending.push({ requestId, inputs });
      return requestId;
    }

    function deliver(reqId: number) {
      const idx = pending.findIndex((item) => item.requestId === reqId);
      const [job] = pending.splice(idx, 1);
      const reqKey = keyById.get(job.requestId);
      keyById.delete(job.requestId);
      if (job.requestId !== latestReqId || !reqKey) return;
      try {
        const input = {
          rc: [1.0, job.inputs.rc1, job.inputs.rc2, job.inputs.rc3],
          zs: [0.0, job.inputs.zs1, job.inputs.zs2, job.inputs.zs3],
          nfp: job.inputs.nfp,
          etabar: job.inputs.etabar,
          nphi: 71,
        };
        const sol = solveNearAxis(input);
        if (sol.status !== "ok") {
          accepted = {
            key: reqKey,
            status: "error",
            solution: null,
            mesh: null,
            boozer: null,
            reason: sol.reason || "Infeasible",
          };
          return;
        }
        const mesh = buildFluxSurfaceMesh(sol, input, 0.06, 36);
        accepted = { key: reqKey, status: "ok", solution: sol, mesh, boozer: null, reason: null };
      } catch (err) {
        accepted = {
          key: reqKey,
          status: "error",
          solution: null,
          mesh: null,
          boozer: null,
          reason: err instanceof Error ? err.message : "Infeasible",
        };
      }
    }

    const req1 = dispatch(validInputs);
    deliver(req1);
    const validKey = builderSolveInputKey(validInputs);
    const state1 = selectCurrentBuilderResult<ReturnType<typeof solveNearAxis>>(accepted, validKey);
    expect(state1.isCurrent).toBe(true);
    expect(state1.solution).not.toBeNull();
    expect(buildBuilderExportRecord(state1.solution, null, { ...validInputs, B2c: 0, p2: 0 })).not.toBeNull();

    const req2 = dispatch(invalidInputs);
    const invalidKey = builderSolveInputKey(invalidInputs);
    const stateBusy = selectCurrentBuilderResult<ReturnType<typeof solveNearAxis>>(accepted, invalidKey);
    expect(stateBusy.isCurrent).toBe(false);
    expect(stateBusy.isComputing).toBe(true);
    expect(stateBusy.solution).toBeNull();
    expect(stateBusy.mesh).toBeNull();
    expect(buildBuilderExportRecord(stateBusy.solution, null, { ...invalidInputs, B2c: 0, p2: 0 })).toBeNull();

    deliver(req2);
    const stateErr = selectCurrentBuilderResult<ReturnType<typeof solveNearAxis>>(accepted, invalidKey);
    expect(stateErr.isCurrent).toBe(true);
    expect(stateErr.solution).toBeNull();
    expect(stateErr.infeasibleReason).toBeTruthy();
    expect(buildBuilderExportRecord(stateErr.solution, null, { ...invalidInputs, B2c: 0, p2: 0 })).toBeNull();

    const req3 = dispatch(validInputs);
    const req4 = dispatch(invalidInputs);
    deliver(req3);
    expect(selectCurrentBuilderResult<ReturnType<typeof solveNearAxis>>(accepted, invalidKey).solution).toBeNull();
    deliver(req4);
    expect(selectCurrentBuilderResult<ReturnType<typeof solveNearAxis>>(accepted, invalidKey).solution).toBeNull();
  });
});
