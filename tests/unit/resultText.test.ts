import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import {
  MIN_COIL_GAP_M,
  boundaryFitProblem,
  coilPressureNote,
  coilSpacing,
  coilVerdict,
  fieldLineVerdict,
  failsSpacingSlug,
  windingSurfaceNote,
  hasUsableRadius,
  mercierText,
  nameWithPeriods,
  plainName,
  plasmaNotes,
  wellText,
} from "../../src/lib/resultText";
import {
  buildEssosVmexCoilScript,
  sanitizeExportSlug,
  type NearaxDatabaseEntry,
} from "../../src/lib/wave2Exports";

const read = (file: string) => fs.readFileSync(path.resolve(process.cwd(), file), "utf8");
const entries = (
  JSON.parse(read("public/data/nearax-db-v1/catalog.json")) as { entries: NearaxDatabaseEntry[] }
).entries;

describe("coil spacing rule", () => {
  it("flags a gap below 50 mm and accepts a larger one", () => {
    expect(MIN_COIL_GAP_M).toBe(0.05);
    expect(coilSpacing(0.0083, null, []).problem).toContain("within 8.3 mm of each other");
    expect(coilSpacing(0.2, 0.012, []).problem).toContain("within 12.0 mm of the plasma");
    expect(coilSpacing(0.05, 0.05, []).problem).toBeNull();
  });

  it("keeps the field warnings next to a spacing failure, for both coil methods", () => {
    const gap = "Minimum coil-to-coil gap 8.3 mm is below 50 mm.";
    for (const field of [
      "Plasma surface <|B.n|>/<|B|> = 9.00% exceeds 5% target.",
      "Discrete normal-field error 9.00% exceeds 5% target.",
    ]) {
      const result = coilSpacing(0.0083, null, [field, gap]);
      expect(result.problem).toContain("8.3 mm");
      expect(result.otherWarnings).toEqual([field]);
    }
  });

  it("keeps a plasma gap warning that the spacing text does not state", () => {
    const plasma = "Minimum coil-to-plasma gap 20.0 mm is below 50 mm. Increase coil radius.";
    expect(coilSpacing(0.0083, null, [plasma]).otherWarnings).toEqual([plasma]);
  });

  it("keeps the suffix in the download and script names of a 64 character name", () => {
    const slug = failsSpacingSlug("a".repeat(64));
    expect(slug).toHaveLength(64);
    expect(slug.endsWith("_fails_spacing")).toBe(true);
    expect(sanitizeExportSlug(slug)).toBe(slug);
    expect(failsSpacingSlug("precise-qa")).toBe("precise-qa_fails_spacing");
    const script = buildEssosVmexCoilScript("Long name", slug, {
      nfp: 2,
      coilsPerHalfPeriod: 4,
      totalCoils: 16,
      coilDistance: 0.2,
      meanCoilLength: 2,
      minCoilPlasmaDistance: 0.2,
      baselineBnOverB: 0.1,
      coilBnOverB: 0.01,
    } as Parameters<typeof buildEssosVmexCoilScript>[2]);
    expect(script).toContain(`Path("coils.${slug}")`);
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

  it("sums up filament coils in one line", () => {
    const base = { failsSpacing: false, bnOverB: 0.0016, axisError: 0.002, gradientError: 0.02 };
    const length = { label: "Coil length", met: true, excess: -0.1 };
    expect(coilVerdict({ ...base, limits: [length] })).toEqual({ good: true, text: "All limits met. B·n/B 0.16 %." });
    expect(coilVerdict({ ...base, limits: [{ ...length, met: false, excess: 0.043 }] })).toEqual({
      good: false,
      text: "Limits not met: Coil length by 4 %. B·n/B 0.16 %.",
    });
    expect(coilVerdict({ ...base, limits: [length], unchangedFrom: "circles" }).text).toContain("still the circles at the start");
    expect(coilVerdict({ ...base, limits: [length], unchangedFrom: "coils" }).text).toContain("still the coils you continued from");
    const bad = coilVerdict({ ...base, limits: [], failsSpacing: true, bnOverB: 0.5 });
    expect(bad.good).toBe(false);
    expect(bad.text).toBe(
      "These coils fail our 50 mm spacing rule. No limits are switched on. B·n/B 50.00 %. The field is not close to the target."
    );
  });

  it("does not call coils a success when their field lines leave", () => {
    const plasma = { plasmaRadius: 0.07, target: "axis" as const, plasmaField: false };
    expect(fieldLineVerdict({ ...plasma, closedRadius: 0.079 })).toEqual({
      good: true,
      text: "Field lines close out to a mean radius of 7.9 cm. The design has 7.0 cm.",
    });
    expect(fieldLineVerdict({ ...plasma, closedRadius: 0.01 }).good).toBe(false);
    const none = fieldLineVerdict({ ...plasma, closedRadius: null });
    expect(none.good).toBe(false);
    expect(none.text).toContain("do not close");
    expect(fieldLineVerdict({ ...plasma, closedRadius: 0.001, plasmaField: true }).text).toContain("without the field of the plasma");
  });
});
