import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import {
  MIN_COIL_GAP_M,
  boundaryFitProblem,
  coilBuildProblem,
  coilPressureNote,
  windingSurfaceNote,
  hasUsableRadius,
  mercierText,
  nameWithPeriods,
  plainName,
  plasmaNotes,
  wellText,
} from "../../src/lib/resultText";
import type { NearaxDatabaseEntry } from "../../src/lib/wave2Exports";

const read = (file: string) => fs.readFileSync(path.resolve(process.cwd(), file), "utf8");
const entries = (
  JSON.parse(read("public/data/nearax-db-v1/catalog.json")) as { entries: NearaxDatabaseEntry[] }
).entries;

describe("coils that cannot be built", () => {
  it("flags a gap below 50 mm and accepts a larger one", () => {
    expect(MIN_COIL_GAP_M).toBe(0.05);
    expect(coilBuildProblem(0.0083, null)).toContain("8.3 mm of each other");
    expect(coilBuildProblem(0.2, 0.012)).toContain("12.0 mm of the plasma");
    expect(coilBuildProblem(0.05, 0.05)).toBeNull();
    expect(coilBuildProblem(0.213, null)).toBeNull();
  });
});

describe("what the coil fit leaves out", () => {
  it("says that the field of the plasma currents is not subtracted", () => {
    expect(coilPressureNote(-2e6)).toContain("is not subtracted");
    expect(windingSurfaceNote(0, -2e6)).toContain("does not add the field");
    expect(windingSurfaceNote(0.9, 0)).not.toContain("pressure (p2");
  });
});

describe("magnetic well and Mercier wording", () => {
  it("follows the sign of d2V/dpsi2, negative meaning a well", () => {
    expect(wellText(107.3)).toBe("+1.07e+2 (hill)");
    expect(wellText(-22.21)).toBe("-2.22e+1 (well)");
  });

  it("does not report a Mercier number without pressure", () => {
    expect(mercierText(0, 0)).toBe("no pressure");
    expect(mercierText(-600000, -0.0607)).toBe("-6.07e-2");
  });

  it("notes a plasma current and missing pressure", () => {
    expect(plasmaNotes(0.9, -600000)).toHaveLength(1);
    expect(plasmaNotes(0, 0).join(" ")).toContain("no pressure");
    expect(plasmaNotes(0, null)).toHaveLength(0);
  });
});

describe("what the home page offers to filter", () => {
  it("offers no magnetic well filter for the survey, which holds no well data", () => {
    const survey = JSON.parse(read("public/data/curated-v1/manifest.json"));
    expect(JSON.stringify(survey)).not.toContain("d2_volume_d_psi2");
    expect(read("scripts/build_catalog.py")).not.toContain("d2_volume_d_psi2");
    const home = read("src/pages/index.astro");
    expect(home).not.toContain("elongation, and magnetic well");
    expect(home).toContain("Filter by rotational transform, beta and elongation,");
    expect(read("src/islands/NearaxDatabase.tsx")).toContain("Magnetic well only");
  });
});

describe("labels and empty results", () => {
  it("states the number of field periods once", () => {
    expect(nameWithPeriods("Precise QA (nfp=2)", 2)).toBe("Precise QA (nfp=2)");
    expect(nameWithPeriods("QI nfp=2", 2)).toBe("QI nfp=2");
    expect(nameWithPeriods("Custom QS configuration", 3)).toBe("Custom QS configuration (nfp=3)");
  });

  it("treats a radius that rounds to zero as no surface", () => {
    expect(hasUsableRadius(0)).toBe(false);
    expect(hasUsableRadius(0.0004)).toBe(false);
    expect(hasUsableRadius(0.015)).toBe(true);
  });

  it("gives stored quantities readable names", () => {
    expect(plainName("rc1")).toBe("Axis R, n=1");
    expect(plainName("zs2")).toBe("Axis Z, n=2");
    expect(plainName("B20_variation")).not.toContain("_");
    expect(plainName("min_L_grad_B")).not.toContain("_");
  });
});

describe("boundary fit error", () => {
  it("warns for exactly the stored boundaries that are above 2%", () => {
    const flagged = entries.filter((e) => boundaryFitProblem(e.vmec_boundary)).map((e) => e.slug);
    expect(flagged.sort()).toEqual([
      "qh-nfp5-r2",
      "qi-nfp1-jorge-nzs",
      "qi-nfp1-jorge-sf",
      "qi-nfp4-smooth",
      "qi-nfp5-smooth",
    ]);
    const worst = entries.find((e) => e.slug === "qh-nfp5-r2")!;
    expect(boundaryFitProblem(worst.vmec_boundary)).toContain("37.5%");
  });
});
