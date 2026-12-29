import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { solveNearAxis } from "../../src/lib/nearAxisMath";
import { solveNearAxisSecondOrder, buildSecondOrderFluxSurfaceMesh } from "../../src/lib/nearAxisSecondOrder";
import { solveNearAxisQi } from "../../src/lib/nearAxisQi";
import { fitVmecBoundaryFromNearAxis, validateVmecBoundary, evaluateVmecSurface } from "../../src/lib/vmecSurface";
import {
  builderWorkerPayloadKey,
  extractFullNearaxBuilderInputs,
  mergeQsAxisHarmonics,
  selectCurrentBuilderResult,
  selectCurrentCoilResult,
} from "../../src/lib/builderWorkerState";
import { builderSpecToCsv, builderSpecToJson } from "../../src/lib/exportFormats";
import {
  buildNearaxWave2Script,
  buildVmexPythonScript,
  type NearaxDatabaseEntry,
  type NearaxScriptSpec,
} from "../../src/lib/wave2Exports";
import { QS_BUILDER_PRESETS, QI_BUILDER_PRESETS } from "../../src/lib/builderPresets";

const CATALOG_PATH = path.resolve(process.cwd(), "public/data/nearax-db-v1/catalog.json");

describe("Review regression checks: full input preservation, r2 VMEC fitting, QI Jorge, exports, and stale gating", () => {
  const catalog = JSON.parse(fs.readFileSync(CATALOG_PATH, "utf8")) as {
    entries: NearaxDatabaseEntry[];
  };
  const getEntry = (slug: string) => {
    const hit = catalog.entries.find((e) => e.slug === slug);
    if (!hit) throw new Error(`Missing ${slug}`);
    return hit;
  };

  it("preserves full untruncated rc/zs, B0, I2 across builder state pipeline for r2-section-5-3-beta, precise-qa, precise-qh", () => {
    const cases = [
      { slug: "r2-section-5-3-beta", expectedIota: 0.959698, expectedI2: 0.9 },
      { slug: "precise-qa", expectedIota: 0.422632, expectedI2: 0.0 },
      { slug: "precise-qh", expectedIota: -1.244876, expectedI2: 0.0 },
    ];

    for (const c of cases) {
      const entry = getEntry(c.slug);
      const full = extractFullNearaxBuilderInputs(entry);
      expect(full.mode).toBe("qs");
      if (full.mode !== "qs") continue;

      expect(full.rc.length).toBe(entry.inputs.rc.length);
      expect(full.zs.length).toBe(entry.inputs.zs.length);
      expect(full.I2).toBeCloseTo(c.expectedI2, 8);
      expect(full.B0).toBeCloseTo(entry.inputs.B0 ?? 1.0, 10);

      const mergedRc = mergeQsAxisHarmonics(
        full.rc,
        full.rc[1] ?? 0,
        full.rc[2] ?? 0,
        full.rc[3] ?? 0,
        1.0
      );
      const mergedZs = mergeQsAxisHarmonics(
        full.zs,
        full.zs[1] ?? 0,
        full.zs[2] ?? 0,
        full.zs[3] ?? 0,
        0.0
      );
      expect(mergedRc.slice(0, full.rc.length)).toEqual(full.rc);
      expect(mergedZs.slice(0, full.zs.length)).toEqual(full.zs);

      const sol = solveNearAxis({
        nfp: full.nfp,
        rc: mergedRc,
        zs: mergedZs,
        etabar: full.etabar,
        B0: full.B0,
        I2: full.I2,
        nphi: 71,
      });
      expect(sol.status).toBe("ok");
      expect(Math.abs(sol.iota - c.expectedIota)).toBeLessThan(1e-5);
    }
  });

  it("serializes exact untruncated inputs and diagnostics in Builder JSON & CSV matching NEARAX .py (r2-section-5-3-beta and precise-qh)", () => {
    for (const slug of ["r2-section-5-3-beta", "precise-qh"]) {
      const entry = getEntry(slug);
      const full = extractFullNearaxBuilderInputs(entry);
      expect(full.mode).toBe("qs");
      if (full.mode !== "qs") continue;

      const sol1 = solveNearAxis({
        nfp: full.nfp,
        rc: full.rc,
        zs: full.zs,
        etabar: full.etabar,
        B0: full.B0,
        I2: full.I2,
        nphi: 51,
      });
      const sol2 = solveNearAxisSecondOrder(sol1, {
        nfp: full.nfp,
        rc: full.rc,
        zs: full.zs,
        etabar: full.etabar,
        B0: full.B0,
        I2: full.I2,
        B2c: full.B2c,
        B2s: full.B2s,
        p2: full.p2,
        nphi: 51,
      });
      expect(sol1.status).toBe("ok");
      expect(sol2.status).toBe("ok");

      const spec: NearaxScriptSpec = {
        title: entry.name,
        slug: entry.slug,
        mode: "qs",
        order: "r2",
        nfp: full.nfp,
        rc: full.rc,
        zs: full.zs,
        evalRadius: full.evalRadius,
        etabar: full.etabar,
        B0: full.B0,
        I2: full.I2,
        p2: full.p2,
        B2c: full.B2c,
        B2s: full.B2s,
        sigma0: full.sigma0,
      };
      const py = buildNearaxWave2Script(spec);
      const diag = {
        mode: "qs" as const,
        order: "r2" as const,
        iota: sol1.iota,
        iotaN: sol1.iotaN,
        helicity: sol1.helicity,
        axis_length: sol1.axis_length,
        min_R0: sol1.min_R0,
        max_elongation: sol1.max_elongation,
        min_L_grad_B: sol1.min_L_grad_B,
        r2: {
          B20_mean: sol2.B20_mean,
          B20_variation: sol2.B20_variation,
          d2_volume_d_psi2: sol2.d2_volume_d_psi2,
          DWell_times_r2: sol2.DWell_times_r2,
          DMerc_times_r2: sol2.DMerc_times_r2,
          r_singularity: sol2.r_singularity,
        },
      };
      const jsonStr = builderSpecToJson(spec, diag);
      const parsed = JSON.parse(jsonStr) as {
        source: string;
        inputs: Record<string, unknown>;
        diagnostics: Record<string, number>;
      };
      const csvStr = builderSpecToCsv(spec, diag);

      expect(parsed.source).toBe("browser_qs_r2");
      expect(parsed.inputs.order).toBe("r2");
      expect(parsed.inputs.rc).toEqual(full.rc);
      expect(parsed.inputs.zs).toEqual(full.zs);
      expect(parsed.inputs.B0).toBeCloseTo(full.B0, 12);
      expect(parsed.inputs.I2).toBeCloseTo(full.I2, 12);
      expect(parsed.inputs.B2c).toBeCloseTo(full.B2c, 12);
      expect(parsed.inputs.p2).toBeCloseTo(full.p2, 12);
      expect(Math.abs(parsed.diagnostics.iota - sol1.iota)).toBeLessThan(1e-12);

      // Cross-check exact alignment with NEARAX .py script and CSV
      const pyI2Match = py.match(/I2=([^,\n]+)/);
      const pyB0Match = py.match(/B0=([^,\n]+)/);
      expect(pyI2Match).not.toBeNull();
      expect(pyB0Match).not.toBeNull();
      expect(Number(pyI2Match![1])).toBeCloseTo(full.I2, 8);
      expect(Number(pyB0Match![1])).toBeCloseTo(full.B0, 8);
      expect(csvStr).toContain(String(full.I2));
      expect(csvStr).toContain(String(full.B0));
      expect(csvStr).toContain("browser_qs_r2");
      expect(csvStr).not.toContain("browser_1st_order");
      expect(csvStr).toContain(String(full.rc[full.rc.length - 1]));
    }
  });

  it("changes the unrounded Builder worker key on sub-rounding B2c edits and disables exports while pending", () => {
    const basePayload = {
      mode: "qs",
      order: "r2",
      input: {
        nfp: 4,
        rc: [1.0033608429348413, 0.19993025252481125],
        zs: [0.0, 0.1788824025525348],
        etabar: -1.5002839921360023,
        B0: 1.003244143729638,
        I2: 0.0,
        B2c: 0.37896407142157423,
        B2s: 0.0,
        p2: 0.0,
        sigma0: 0.0,
        nphi: 51,
      },
      requestedRadius: 0.055,
      maxRadiusOverride: 0.25,
      includeBoozer: true,
      includeVmecBoundary: true,
    };
    const editedPayload = {
      ...basePayload,
      input: {
        ...basePayload.input,
        B2c: 0.3789650714215742,
      },
    };
    const keyBefore = builderWorkerPayloadKey(basePayload);
    const keyAfter = builderWorkerPayloadKey(editedPayload);
    expect(keyAfter).not.toBe(keyBefore);

    const dummyMesh = {
      positions: new Float32Array(0),
      normals: new Float32Array(0),
      indices: new Uint32Array(0),
      bMag: new Float32Array(0),
      axisPositions: new Float32Array(0),
      nPhiTotal: 0,
      nTheta: 0,
      crossSections: [],
      rEval: 0.055,
      bMin: 0.9,
      bMax: 1.1,
    };
    const pending = selectCurrentBuilderResult(
      {
        key: keyBefore,
        status: "ok",
        solution: { tag: "before" },
        mesh: dummyMesh,
        boozer: null,
        reason: null,
      },
      keyAfter
    );
    expect(pending.isCurrent).toBe(false);
    expect(pending.isComputing).toBe(true);
    expect(pending.exportSolution).toBeNull();
  });

  it("solves QI nfp=1 (Jorge) cleanly with its full 13-term zs series", () => {
    const jorge = getEntry("qi-nfp1-jorge-sf");
    const full = extractFullNearaxBuilderInputs(jorge);
    expect(full.mode).toBe("qi");
    if (full.mode !== "qi") return;
    expect(full.zs.length).toBe(13);

    const solFast = solveNearAxisQi({
      nfp: full.nfp,
      rc: full.rc,
      zs: full.zs,
      B0_vals: full.B0_vals,
      d_over_curvature: full.d_over_curvature,
      d_svals: full.d_svals,
      omn_method: full.omn_method,
      k_buffer: full.k_buffer,
      p_buffer: full.p_buffer,
      delta: full.delta,
      nphi: 61,
    });
    expect(solFast.status, solFast.reason).toBe("ok");
    expect(Math.abs(solFast.iota - jorge.metrics.iota)).toBeLessThan(1e-3);

    const solExact = solveNearAxisQi({
      nfp: full.nfp,
      rc: full.rc,
      zs: full.zs,
      B0_vals: full.B0_vals,
      d_over_curvature: full.d_over_curvature,
      d_svals: full.d_svals,
      omn_method: full.omn_method,
      k_buffer: full.k_buffer,
      p_buffer: full.p_buffer,
      delta: full.delta,
      nphi: jorge.inputs.nphi,
    });
    expect(solExact.status, solExact.reason).toBe("ok");
    expect(Math.abs(solExact.iota - jorge.metrics.iota)).toBeLessThan(1e-10);
  });

  it("verifies ALL 11 Builder presets (6 QS r2 + 5 QI r1 across nfp=1..5) pass validateVmecBoundary (<= 2%) at their opening radius", () => {
    expect(QS_BUILDER_PRESETS.length).toBe(6);
    expect(QI_BUILDER_PRESETS.length).toBe(5);

    for (const p of QS_BUILDER_PRESETS) {
      const inp = {
        nfp: p.nfp,
        rc: p.rc,
        zs: p.zs,
        etabar: p.etabar,
        B0: p.B0,
        I2: p.I2,
        p2: p.p2,
        B2c: p.B2c,
        B2s: p.B2s,
        sigma0: p.sigma0,
        nphi: 51,
      };
      const sol1 = solveNearAxis(inp);
      expect(sol1.status, `QS preset ${p.slug} r1: ${sol1.reason}`).toBe("ok");
      const sol2 = solveNearAxisSecondOrder(sol1, inp);
      expect(sol2.status, `QS preset ${p.slug} r2: ${sol2.reason}`).toBe("ok");
      const boundary = fitVmecBoundaryFromNearAxis(sol1, p.openingRadius, {
        r2: sol2,
        rc: p.rc,
        zs: p.zs,
        B0: p.B0,
        I2: p.I2,
        p2: p.p2,
        mpol: 12,
        ntor: 30,
      });
      const check = validateVmecBoundary(boundary, 0.02);
      console.log(
        `[Preset VMEC] ${p.slug.padEnd(20)} r=${p.openingRadius.toFixed(3)}m relErr=${(100 * (boundary.rel_reconstruction_error ?? 1)).toFixed(3)}% ok=${check.ok}`
      );
      expect(check.ok, `QS preset ${p.slug}: ${!check.ok ? check.reason : ""}`).toBe(true);
    }

    for (const p of QI_BUILDER_PRESETS) {
      const sol = solveNearAxisQi({
        nfp: p.nfp,
        rc: p.rc,
        zs: p.zs,
        B0_vals: [1.0, p.B0_1],
        d_over_curvature: p.d_over_curvature,
        d_svals: p.d_svals,
        omn_method: p.omn_method,
        k_buffer: p.k_buffer,
        p_buffer: p.p_buffer,
        delta: p.delta,
        nphi: 61,
      });
      expect(sol.status, `QI preset ${p.slug}: ${sol.reason}`).toBe("ok");
      const boundary = fitVmecBoundaryFromNearAxis(sol, p.radius, {
        B0: 1.0,
        I2: 0.0,
        mpol: 12,
        ntor: 30,
      });
      const check = validateVmecBoundary(boundary, 0.02);
      console.log(
        `[Preset VMEC] ${p.slug.padEnd(20)} r=${p.radius.toFixed(3)}m relErr=${(100 * (boundary.rel_reconstruction_error ?? 1)).toFixed(3)}% ok=${check.ok}`
      );
      expect(check.ok, `QI preset ${p.slug}: ${!check.ok ? check.reason : ""}`).toBe(true);
    }
  });

  it("fits the true r2 VMEC boundary to < 2% of r on precise-qa and precise-qh and blocks high-error boundaries", () => {
    for (const { slug, r } of [
      { slug: "precise-qa", r: 0.06 },
      { slug: "precise-qh", r: 0.055 },
    ]) {
      const entry = getEntry(slug);
      const inp = {
        nfp: entry.nfp,
        rc: entry.inputs.rc,
        zs: entry.inputs.zs,
        etabar: entry.inputs.etabar ?? 1.0,
        B0: entry.inputs.B0 ?? 1.0,
        I2: entry.inputs.I2 ?? 0.0,
        p2: entry.inputs.p2 ?? 0.0,
        B2c: entry.inputs.B2c ?? 0.0,
        B2s: entry.inputs.B2s ?? 0.0,
        nphi: 51,
      };
      const sol1 = solveNearAxis(inp);
      const sol2 = solveNearAxisSecondOrder(sol1, inp);
      expect(sol1.status).toBe("ok");
      expect(sol2.status).toBe("ok");

      const boundary = fitVmecBoundaryFromNearAxis(sol1, r, {
        r2: sol2,
        rc: inp.rc,
        zs: inp.zs,
        B0: inp.B0,
        I2: inp.I2,
        p2: inp.p2,
        mpol: 12,
        ntor: 30,
      });
      const check = validateVmecBoundary(boundary, 0.02);
      expect(check.ok, `${slug}: ${!check.ok ? check.reason : ""}`).toBe(true);
      expect(boundary.toroidal_angle_converged).toBe(true);
      expect(boundary.rel_reconstruction_error ?? 1).toBeLessThan(0.02);

      const mesh = buildSecondOrderFluxSurfaceMesh(sol1, sol2, inp, r, 32);
      const evalGrid = evaluateVmecSurface(boundary, entry.nfp, 16, 16, false);
      expect(evalGrid.gamma.length).toBe(16 * 16 * 3);
      expect(mesh.rEval).toBeCloseTo(r, 6);
    }

    // Catalog high-error entry qh-nfp5-r2 must fail shared validateVmecBoundary (> 2%)
    const qh5 = getEntry("qh-nfp5-r2");
    const qh5Check = validateVmecBoundary(qh5.vmec_boundary, 0.02);
    expect(qh5Check.ok).toBe(false);

    const badCheck = validateVmecBoundary({
      r: 0.05,
      mpol: 6,
      ntor: 10,
      lasym: false,
      phiedge: 0.01,
      curtor: 0,
      pressure_axis: 0,
      raxis_cc: [1.0],
      zaxis_cs: [0.0],
      max_reconstruction_error: 0.005,
      rel_reconstruction_error: 0.1,
      toroidal_angle_converged: true,
      modes: [[0, 0, 1.0, 0.0]],
    });
    expect(badCheck.ok).toBe(false);
  });

  it("rejects nonzero sigma0 and B2s cleanly in the stellarator-symmetric QS solver and VMEX export", () => {
    const qa = getEntry("precise-qa");
    const r1Bad = solveNearAxis({
      nfp: qa.nfp,
      rc: qa.inputs.rc,
      zs: qa.inputs.zs,
      etabar: qa.inputs.etabar ?? 1.0,
      sigma0: 0.25,
    });
    expect(r1Bad.status).toBe("infeasible");
    expect(r1Bad.reason).toContain("sigma0");

    const r1Ok = solveNearAxis({
      nfp: qa.nfp,
      rc: qa.inputs.rc,
      zs: qa.inputs.zs,
      etabar: qa.inputs.etabar ?? 1.0,
    });
    const r2Bad = solveNearAxisSecondOrder(r1Ok, {
      nfp: qa.nfp,
      rc: qa.inputs.rc,
      zs: qa.inputs.zs,
      etabar: qa.inputs.etabar ?? 1.0,
      B2s: 0.15,
    });
    expect(r2Bad.status).toBe("infeasible");
    expect(r2Bad.reason).toContain("B2s");

    expect(() =>
      buildVmexPythonScript({
        title: "Non-stellsym",
        slug: "non-stellsym",
        mode: "qs",
        order: "r2",
        nfp: qa.nfp,
        rc: qa.inputs.rc,
        zs: qa.inputs.zs,
        evalRadius: 0.05,
        etabar: qa.inputs.etabar ?? 1.0,
        B2s: 0.2,
      })
    ).toThrow(/B2s/);
  });

  it("discards stale coil worker responses and keeps exports disabled until matching success arrives", () => {
    const keyA = JSON.stringify(["field-jet", "precise-qa", 4]);
    const keyB = JSON.stringify(["field-jet", "precise-qh", 3]);

    const staleWhileSolving = selectCurrentCoilResult(
      { requestId: 1, key: keyA, method: "field-jet", result: { status: "ok" as const, tag: "A" } },
      keyB,
      "field-jet"
    );
    expect(staleWhileSolving.isCurrent).toBe(false);
    expect(staleWhileSolving.isSolving).toBe(true);
    expect(staleWhileSolving.canExport).toBe(false);
    expect(staleWhileSolving.currentResult).toBeNull();

    const wrongMethod = selectCurrentCoilResult(
      { requestId: 2, key: keyB, method: "field-jet", result: { status: "ok" as const, tag: "B" } },
      keyB,
      "regcoil"
    );
    expect(wrongMethod.canExport).toBe(false);
    expect(wrongMethod.currentResult).toBeNull();

    const errReply = selectCurrentCoilResult(
      { requestId: 3, key: keyB, method: "field-jet", result: { status: "infeasible" as const } },
      keyB,
      "field-jet"
    );
    expect(errReply.isCurrent).toBe(true);
    expect(errReply.isSolving).toBe(false);
    expect(errReply.canExport).toBe(false);

    const okReply = selectCurrentCoilResult(
      { requestId: 4, key: keyB, method: "field-jet", result: { status: "ok" as const, tag: "B-ok" } },
      keyB,
      "field-jet"
    );
    expect(okReply.isCurrent).toBe(true);
    expect(okReply.isSolving).toBe(false);
    expect(okReply.canExport).toBe(true);
    expect(okReply.currentResult?.tag).toBe("B-ok");
  });
});
