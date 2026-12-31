import { afterEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { getRecommendedCoilDefaults, defaultCoilObjectives, solveFieldJetCoils } from "../../src/lib/fieldJetCoilSolver";
import { parseVmecInput, parseWout, surfaceCoilTarget } from "../../src/lib/surfaceCoilTarget";
import { formatVmecInputNamelist, type NearaxDatabaseEntry } from "../../src/lib/wave2Exports";

const { entries } = JSON.parse(
  fs.readFileSync(path.resolve(process.cwd(), "public/data/nearax-db-v1/catalog.json"), "utf8")
) as { entries: NearaxDatabaseEntry[] };
const e = entries.find((item) => item.slug === "precise-qa")!;
const input = formatVmecInputNamelist(e.vmec_boundary, e.nfp, e.name);

afterEach(() => new Promise((resolve) => setImmediate(resolve)));

/** A small file in the classic netCDF format: names, dimensions, type and values in the order given. */
function netcdf(dims: number[], variables: [string, number[], 4 | 6, number[]][]): ArrayBuffer {
  const build = (begins: number[]) => {
    const bytes: number[] = [0x43, 0x44, 0x46, 1];
    const int = (v: number) => bytes.push((v >>> 24) & 255, (v >>> 16) & 255, (v >>> 8) & 255, v & 255);
    const text = (s: string) => {
      int(s.length);
      bytes.push(...Buffer.from(s.padEnd(Math.ceil(s.length / 4) * 4, "\0")));
    };
    [0, 10, dims.length].forEach(int);
    dims.forEach((n, i) => (text(`dim${i}`), int(n)));
    [0, 0, 11, variables.length].forEach(int);
    const starts: number[] = [];
    variables.forEach(([name, shape, type, values], i) => {
      text(name);
      [shape.length, ...shape].forEach(int);
      // One attribute of 5 characters, padded to 8
      [12, 1].forEach(int);
      text("units");
      int(2);
      text("metre");
      [type, values.length * (type === 6 ? 8 : 4), begins[i] ?? 0].forEach(int);
    });
    for (const [, , type, values] of variables) {
      starts.push(bytes.length);
      const b = Buffer.alloc(values.length * (type === 6 ? 8 : 4));
      values.forEach((v, k) => (type === 6 ? b.writeDoubleBE(v, 8 * k) : b.writeInt32BE(v, 4 * k)));
      bytes.push(...b);
    }
    return { bytes, starts };
  };
  return Uint8Array.from(build(build([]).starts).bytes).buffer;
}

describe("plasma surfaces from VMEC files", () => {
  it("reads the boundary of an input file and scales it to a major radius of 1 m", () => {
    const s = parseVmecInput(input, "test");
    const R0 = e.vmec_boundary.modes.find(([m, n]) => m === 0 && n === 0)![2];
    expect(s.nfp).toBe(e.nfp);
    expect(s.scale).toBeCloseTo(R0, 8);
    expect(s.boundary.r * s.scale).toBeGreaterThan(0.9 * e.vmec_boundary.r);
    expect(s.boundary.r * s.scale).toBeLessThan(1.1 * e.vmec_boundary.r);
    expect(s.B0).toBeGreaterThan(0.85);
    expect(s.B0).toBeLessThan(1.15);
    for (const [m, n, r, z] of e.vmec_boundary.modes.filter(([, , r, z]) => Math.hypot(r, z) > 1e-6)) {
      const mode = s.boundary.modes.find((item) => item[0] === m && item[1] === n)!;
      expect(mode[2] * R0).toBeCloseTo(r, 7);
      expect(mode[3] * R0).toBeCloseTo(z, 7);
    }
  });

  it("reads the last surface of a wout file, also after other variables", () => {
    // Two surfaces, a torus with R = 3 m and a = 1 m, and a flux for 2 T
    const file = netcdf(
      [2, 3],
      [
        ["lasym__logical__", [], 4, [0]],
        ["nfp", [], 4, [4]],
        ["xm", [1], 6, [0, 0, 1]],
        ["xn", [1], 6, [0, 4, 0]],
        ["rmnc", [0, 1], 6, [9, 9, 9, 3, 0.1, 1]],
        ["zmns", [0, 1], 6, [9, 9, 9, 0, 0.1, 1]],
        ["phi", [0], 6, [0, 2 * Math.PI]],
        ["presf", [0], 6, [5, 0]],
      ]
    );
    const s = parseWout(file, "test");
    expect([s.nfp, s.scale, s.hasPlasmaField]).toEqual([4, 3, true]);
    // The centre line moves up and down with slope 0.4 / 3, so it is longer than the circle by 0.16 / 18
    expect(s.B0).toBeCloseTo(2 * (1 + 0.16 / 18), 2);
    expect(s.boundary.modes[1]).toEqual([0, 1, 0.1 / 3, 0.1 / 3]);
  });

  it("explains files that it cannot use", () => {
    expect(() => parseVmecInput(input.replace(/LASYM\s*=\s*F/i, "LASYM = T"), "x")).toThrow("stellarator-symmetric");
    expect(() => parseVmecInput("&INDATA\n/", "x")).toThrow("no valid plasma boundary");
    expect(() => parseWout(Uint8Array.from([0x89, 0x48, 0x44, 0x46, 0, 0, 0, 0]).buffer, "x")).toThrow("netCDF-4");
    expect(() => parseWout(new ArrayBuffer(64), "x")).toThrow("not a VMEC wout file");
  });

  it("gives coils with a small normal field, without any target on the axis", () => {
    const target = surfaceCoilTarget(parseVmecInput(input, "test"));
    const settings = getRecommendedCoilDefaults(target.nfp, 1, target.plasmaRadius);
    const { axisField, axisGradient, normalField } = defaultCoilObjectives({ ...settings, target });
    expect([axisField.on, axisGradient.on, normalField.on]).toEqual([false, false, true]);
    const r = solveFieldJetCoils({ ...settings, target });
    expect(r.plasmaBnOverB).toBeLessThan(0.004);
    expect(r.limits.every((l) => l.met)).toBe(true);
  }, 60_000);
});

describe("coils from the magnetic axis", () => {
  it("leave the normal field on the surface out", () => {
    const target = surfaceCoilTarget(parseVmecInput(input, "test"));
    const { axisField, normalField } = defaultCoilObjectives({ ...getRecommendedCoilDefaults(2, 1, 0.1), target, purpose: "axis" });
    expect([axisField.on, normalField.on]).toEqual([true, false]);
  });
});

describe("page text", () => {
  it("is not hidden behind a click", () => {
    const files = fs.readdirSync("src", { recursive: true, encoding: "utf8" }).filter((f) => /\.(astro|tsx|md)$/.test(f));
    expect(files.length).toBeGreaterThan(20);
    for (const f of files) expect(fs.readFileSync(path.join("src", f), "utf8"), f).not.toMatch(/<(details|summary)\b/);
  });
});
