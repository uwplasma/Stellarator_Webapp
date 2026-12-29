import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import {
  buildNearaxWave2Script,
  buildVmexPythonScript,
  buildEssosVmexCoilScript,
  formatVmecInputNamelist,
  type NearaxDatabaseEntry,
} from "../../src/lib/wave2Exports";
import { solveRegcoilCoils } from "../../src/lib/coilSolver";

const CATALOG_PATH = path.resolve(process.cwd(), "public/data/nearax-db-v1/catalog.json");

describe("NEARAX QA/QH/QI database schema and Wave 2 VMEC/VMEX/ESSOS exports", () => {
  const catalog = JSON.parse(fs.readFileSync(CATALOG_PATH, "utf8")) as {
    license: string;
    count: number;
    entries: NearaxDatabaseEntry[];
  };

  it("contains curated QA, QH, and smooth QI entries spanning nfp = 1..5 and orders r1, r2, r3 under CC-BY-4.0", () => {
    expect(catalog.license).toBe("CC-BY-4.0");
    expect(catalog.entries.length).toBe(catalog.count);
    expect(catalog.count).toBeGreaterThanOrEqual(18);

    const families = new Set(catalog.entries.map((e) => e.family));
    const nfps = new Set(catalog.entries.map((e) => e.nfp));
    const orders = new Set(catalog.entries.map((e) => e.order));

    expect(families).toEqual(new Set(["QA", "QH", "QI"]));
    expect([1, 2, 3, 4, 5].every((n) => nfps.has(n))).toBe(true);
    expect(["r1", "r2", "r3"].every((o) => orders.has(o as "r1" | "r2" | "r3"))).toBe(true);

    for (const e of catalog.entries) {
      expect(e.vmec_boundary.modes.length).toBeGreaterThan(20);
      expect(e.boozer_b.values.length).toBe(e.boozer_b.nPhi * e.boozer_b.nTheta);
      expect(Number.isFinite(e.metrics.iota)).toBe(true);
      expect(Number.isFinite(e.metrics.max_elongation)).toBe(true);
      expect(Number.isFinite(e.metrics.min_L_grad_B)).toBe(true);
    }
  });

  it("generates runnable VMEC, VMEX, NEARAX (Qsc/Qic), and ESSOS/VMEX coil scripts", () => {
    const qa = catalog.entries.find((e) => e.slug === "precise-qa")!;
    const qi = catalog.entries.find((e) => e.slug === "qi-nfp1-jorge-sf")!;

    const vmecQa = formatVmecInputNamelist(qa.vmec_boundary, qa.nfp, qa.name);
    expect(vmecQa).toContain("&INDATA");
    expect(vmecQa).toContain("NFP = 2");
    expect(vmecQa).toContain("RBC(");

    const nearaxQa = buildNearaxWave2Script({
      title: qa.name,
      slug: qa.slug,
      mode: "qs",
      order: qa.order,
      nfp: qa.nfp,
      rc: qa.inputs.rc,
      zs: qa.inputs.zs,
      evalRadius: qa.metrics.eval_radius,
      etabar: qa.inputs.etabar,
      B0: qa.inputs.B0,
      B2c: qa.inputs.B2c,
    });
    expect(nearaxQa).toContain("nax.Qsc(");
    expect(nearaxQa).toContain("nax.to_vmec(");

    const nearaxQi = buildNearaxWave2Script({
      title: qi.name,
      slug: qi.slug,
      mode: "qi",
      order: "r1",
      nfp: qi.nfp,
      rc: qi.inputs.rc,
      zs: qi.inputs.zs,
      evalRadius: qi.metrics.eval_radius,
      B0_vals: qi.inputs.B0_vals,
      d_over_curvature: qi.inputs.d_over_curvature,
      d_svals: qi.inputs.d_svals,
      omn_method: qi.inputs.omn_method,
      k_buffer: qi.inputs.k_buffer,
    });
    expect(nearaxQi).toContain("nax.Qic(");
    expect(nearaxQi).toContain("simple-fourier");
    expect(nearaxQi).toContain("MPOL, NTOR = 12, 60");
    expect(nearaxQi).toContain("ntor_max=NTOR");
    expect(nearaxQi).toContain("nphi=151");
    expect(nearaxQi).toContain("MAX_BOUNDARY_REL_ERROR = 0.02");

    const vmexScript = buildVmexPythonScript({
      title: qa.name,
      slug: qa.slug,
      mode: "qs",
      order: qa.order,
      nfp: qa.nfp,
      rc: qa.inputs.rc,
      zs: qa.inputs.zs,
      evalRadius: qa.metrics.eval_radius,
      etabar: qa.inputs.etabar,
      B0: qa.inputs.B0,
      B2c: qa.inputs.B2c,
      vmecMpol: 12,
      vmecNtor: 30,
    });
    expect(vmexScript).toContain("import vmex");
    expect(vmexScript).toContain("MPOL, NTOR = 12, 30");
    expect(vmexScript).toContain("NTHETA = 36");
    expect(vmexScript).toContain("ntor_max=NTOR");
    expect(vmexScript).toContain("MAX_BOUNDARY_REL_ERROR = 0.02");
    expect(vmexScript).toContain("math.isfinite(rel_err)");
    expect(vmexScript).toContain("vmex.solve(");
    expect(vmexScript).toContain("wout.aspect");
    expect(vmexScript).toContain("wout.volume_p");
    expect(vmexScript).not.toContain("to_vmex_problem");
    expect(vmexScript).not.toContain("eq.aspect");
    expect(vmexScript).not.toContain("eq.volume");
    expect(vmexScript).toContain("opposite sign");

    // Verify r1 entries preserve order="r1" instead of forcing order="r3"
    const r1Entry = catalog.entries.find((e) => e.slug === "r1-section-5-2")!;
    const vmexR1 = buildVmexPythonScript({
      title: r1Entry.name,
      slug: r1Entry.slug,
      mode: "qs",
      order: r1Entry.order,
      nfp: r1Entry.nfp,
      rc: r1Entry.inputs.rc,
      zs: r1Entry.inputs.zs,
      evalRadius: r1Entry.metrics.eval_radius,
      etabar: r1Entry.inputs.etabar,
      B0: r1Entry.inputs.B0,
      vmecMpol: r1Entry.vmec_boundary.mpol,
      vmecNtor: r1Entry.vmec_boundary.ntor,
    });
    expect(vmexR1).toContain('order="r1"');
    expect(vmexR1).not.toContain('order="r3"');

    // Verify qh-nfp5-r2 NEARAX script uses r=0.04 and MPOL=12, NTOR=30 for < 2% boundary
    const qh5 = catalog.entries.find((e) => e.slug === "qh-nfp5-r2")!;
    const nearaxQh5 = buildNearaxWave2Script({
      title: qh5.name,
      slug: qh5.slug,
      mode: "qs",
      order: qh5.order,
      nfp: qh5.nfp,
      rc: qh5.inputs.rc,
      zs: qh5.inputs.zs,
      evalRadius: qh5.metrics.eval_radius,
      etabar: qh5.inputs.etabar,
      B0: qh5.inputs.B0,
      I2: qh5.inputs.I2,
      p2: qh5.inputs.p2,
      B2c: qh5.inputs.B2c,
      B2s: qh5.inputs.B2s,
      vmecMpol: qh5.vmec_boundary.mpol,
      vmecNtor: qh5.vmec_boundary.ntor,
    });
    expect(nearaxQh5).toContain("RADIUS = 0.040000");
    expect(nearaxQh5).toContain("MPOL, NTOR = 12, 30");
    expect(nearaxQh5).toContain("ntor_max=NTOR");

    // Verify QI p_buffer and delta preservation in VMEX and NEARAX exports
    const qiPlh = catalog.entries.find((e) => e.slug === "qi-nfp1-plh-buffer")!;
    const vmexPlh = buildVmexPythonScript({
      title: qiPlh.name,
      slug: qiPlh.slug,
      mode: "qi",
      order: "r1",
      nfp: qiPlh.nfp,
      rc: qiPlh.inputs.rc,
      zs: qiPlh.inputs.zs,
      evalRadius: qiPlh.metrics.eval_radius,
      B0_vals: qiPlh.inputs.B0_vals,
      d_over_curvature: qiPlh.inputs.d_over_curvature,
      d_svals: qiPlh.inputs.d_svals,
      omn_method: qiPlh.inputs.omn_method,
      delta: qiPlh.inputs.delta,
    });
    expect(vmexPlh).toContain("delta=");

    const qiNzs = catalog.entries.find((e) => e.slug === "qi-nfp1-jorge-nzs")!;
    const vmexNzs = buildVmexPythonScript({
      title: qiNzs.name,
      slug: qiNzs.slug,
      mode: "qi",
      order: "r1",
      nfp: qiNzs.nfp,
      rc: qiNzs.inputs.rc,
      zs: qiNzs.inputs.zs,
      evalRadius: qiNzs.metrics.eval_radius,
      B0_vals: qiNzs.inputs.B0_vals,
      d_over_curvature: qiNzs.inputs.d_over_curvature,
      d_svals: qiNzs.inputs.d_svals,
      omn_method: qiNzs.inputs.omn_method,
      k_buffer: qiNzs.inputs.k_buffer,
      p_buffer: qiNzs.inputs.p_buffer,
    });
    expect(vmexNzs).toContain("p_buffer=");

    const coilRes = solveRegcoilCoils({
      plasmaBoundary: qa.vmec_boundary,
      nfp: qa.nfp,
      coilDistance: 0.24,
      coilsPerHalfPeriod: 3,
      lambda: 1e-16,
    });
    expect(coilRes.status).toBe("ok");
    const essosScript = buildEssosVmexCoilScript(qa.name, qa.slug, coilRes);
    expect(essosScript).toContain("from essos.coils import Coils, Curves");
    expect(essosScript).toContain("SurfaceRZFourier.from_input_file(");
    expect(essosScript).not.toContain("from_vmec_input");
    expect(essosScript).toContain("2 * m - 1] = 2.0 * np.mean(xyz[:, axis] * np.sin(m * t))");
    expect(essosScript).toContain("2 * m] = 2.0 * np.mean(xyz[:, axis] * np.cos(m * t))");
    expect(essosScript).toContain("BdotN_over_B");
  });
});
