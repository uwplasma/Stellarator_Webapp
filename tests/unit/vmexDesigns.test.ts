import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { buildVmecFluxSurfaceMesh } from "../../src/lib/vmecSurface";
import {
  designToShow,
  errorText,
  loadDesign,
  percent,
  toHeatmap,
  vmexWellText,
  type VmexDesign,
  type VmexIndex,
} from "../../src/lib/vmexDesigns";

const DIR = path.resolve(process.cwd(), "public/data/vmex-db-v1");
const read = <T>(name: string): T => JSON.parse(fs.readFileSync(path.join(DIR, name), "utf8")) as T;
const index = read<VmexIndex>("index.json");
const list = JSON.parse(fs.readFileSync(path.resolve(process.cwd(), "scripts/vmex_designs.json"), "utf8")) as {
  designs: { slug: string; summary: string; reference?: string; input_licence?: string | null }[];
};

describe("VMEX equilibria data", () => {
  it("lists only designs from the list file, with QA, QH, QI and tokamak cases", () => {
    const known = new Set(list.designs.map((d) => d.slug));
    expect(index.count).toBe(index.designs.length);
    expect(index.designs.every((d) => known.has(d.slug))).toBe(true);
    expect(new Set(index.designs.map((d) => d.family))).toEqual(new Set(["QA", "QH", "QI", "Tokamak"]));
  });

  it.each(index.designs.map((d) => d.slug))("%s is converged, small and drawable", (slug) => {
    const d = read<VmexDesign>(`${slug}.json`);
    const row = index.designs.find((r) => r.slug === slug)!;
    expect(Math.max(d.solve.fsqr, d.solve.fsqz, d.solve.fsql)).toBeLessThanOrEqual(d.solve.ftol * 1.000001);
    expect(row.aspect).toBe(d.metrics.aspect);
    expect(row.beta).toBe(d.metrics.beta);
    expect(row.iota_edge).toBe(d.metrics.iota_edge);
    expect(row.iota_min).toBe(Math.min(...d.iota.values));
    expect(row.iota_max).toBe(Math.max(...d.iota.values));
    const entry = list.designs.find((e) => e.slug === slug)!;
    expect(d.summary).toBe(entry.summary);
    expect(d.reference).toBe(entry.reference ?? null);
    expect(d.input_licence).toBe(entry.input_licence === undefined ? "MIT" : entry.input_licence);
    expect(fs.statSync(path.join(DIR, `${slug}.json`)).size).toBeLessThan(120_000);

    const input = fs.readFileSync(path.join(DIR, d.input_file), "utf8");
    expect(input).toMatch(new RegExp(`NFP\\s*=\\s*0*${d.metrics.nfp}\\b`, "i"));

    for (const grid of [d.surface_b, d.boozer_b]) {
      expect(grid.values.length).toBe(grid.nPhi * grid.nTheta);
      expect(grid.bMin).toBeGreaterThan(0);
    }
    const mesh = buildVmecFluxSurfaceMesh(
      { r: d.metrics.minor_radius, mpol: d.solve.mpol, ntor: d.solve.ntor, lasym: false, phiedge: 0,
        curtor: 0, pressure_axis: 0, ...d.boundary },
      d.metrics.nfp,
      toHeatmap(d.surface_b),
    );
    expect(mesh.positions.every(Number.isFinite)).toBe(true);
  });

  it("shows nothing of the design before while the next one is on its way", async () => {
    const before = read<VmexDesign>("qa-precise.json");
    let answer!: (r: Response) => void;
    const slow = (() => new Promise<Response>((resolve) => (answer = resolve))) as typeof fetch;
    const pending = loadDesign("x", "qi-nfp3", slow);
    expect(designToShow(before, "qi-nfp3")).toBeNull();
    answer(new Response(JSON.stringify(read("qi-nfp3.json"))));
    expect(designToShow(await pending, "qi-nfp3")?.slug).toBe("qi-nfp3");
  });

  it("refuses a failed request and a file that holds another design", async () => {
    const answers = (body: string, status = 200) => (async () => new Response(body, { status })) as typeof fetch;
    await expect(loadDesign("x", "qi-nfp3", answers("", 404))).rejects.toThrow("HTTP 404");
    const offline = (async () => {
      throw new TypeError("network");
    }) as typeof fetch;
    await expect(loadDesign("x", "qi-nfp3", offline)).rejects.toThrow("network");
    const other = JSON.stringify(read("qa-precise.json"));
    await expect(loadDesign("x", "qi-nfp3", answers(other))).rejects.toThrow("qa-precise");
  });

  it("words the numbers plainly", () => {
    expect(vmexWellText(0.012)).toBe("1.20% well");
    expect(vmexWellText(-0.012)).toBe("1.20% hill");
    expect(percent(0)).toBe("0%");
    expect(errorText("Tokamak", null)).toBe("Axisymmetric");
    expect(errorText("QI", null)).toBe("Not given");
  });
});
