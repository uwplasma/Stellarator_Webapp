import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { decodeBinaryColumn, type CatalogMeta } from "../../src/lib/binaryCatalog";
import { runCatalogFilter, computeParetoFrontier } from "../../src/lib/catalogFilterKernel";
import { sanitizeCsvCell, rowsToCsv } from "../../src/lib/exportFormats";

const DATA_DIR = path.resolve(process.cwd(), "public/data/xgstels-v1");

describe("Binary catalog decoding and filter kernel", () => {
  it("decodes Tier 1 binary columns cleanly and preserves all 6 nfp values and signed iota", () => {
    const meta = JSON.parse(
      fs.readFileSync(path.join(DATA_DIR, "catalog.meta.json"), "utf8")
    ) as CatalogMeta;

    expect(meta.row_count).toBe(245028);

    const load = (col: string) => {
      const cmeta = meta.columns[col];
      const buf = fs.readFileSync(path.join(DATA_DIR, cmeta.file));
      const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
      return decodeBinaryColumn(ab, cmeta, meta.row_count);
    };

    const nfp = load("nfp") as Uint8Array;
    const iota = load("iota") as Float32Array;
    const beta = load("beta") as Float32Array;
    const rSing = load("r_singularity") as Float32Array;

    const store = {
      rowCount: meta.row_count,
      nfp,
      columns: { iota, beta, r_singularity: rSing },
    };

    // Unfiltered query must return all 245,028 rows including nfp=6.
    const allRes = runCatalogFilter(store, {
      nfps: [1, 2, 3, 4, 5, 6],
      iotaMode: "abs",
      ranges: {},
      sortBy: "id",
      sortDir: "asc",
    });
    expect(allRes.totalMatched).toBe(245028);
    expect(allRes.nfpCounts[1]).toBe(132);
    expect(allRes.nfpCounts[6]).toBe(32);

    // Signed iota >= 0 must return 80,860 rows, while abs iota >= 0 returns all 245,028.
    const signedPos = runCatalogFilter(store, {
      nfps: [1, 2, 3, 4, 5, 6],
      iotaMode: "signed",
      ranges: { iota: { min: 0 } },
      sortBy: "id",
      sortDir: "asc",
    });
    expect(signedPos.totalMatched).toBe(80860);

    const absPos = runCatalogFilter(store, {
      nfps: [1, 2, 3, 4, 5, 6],
      iotaMode: "abs",
      ranges: { iota: { min: 0 } },
      sortBy: "id",
      sortDir: "asc",
    });
    expect(absPos.totalMatched).toBe(245028);

    // Filter strictly to nfp=6.
    const nfp6 = runCatalogFilter(store, {
      nfps: [6],
      iotaMode: "abs",
      ranges: {},
      sortBy: "beta",
      sortDir: "desc",
    });
    expect(nfp6.totalMatched).toBe(32);

    // Pareto frontier on nfp=6 subset is non-empty and bounded.
    const frontier = computeParetoFrontier(nfp6.matchedIndices, beta, iota, false, true, true, true);
    expect(frontier.length).toBeGreaterThan(0);
    expect(frontier.length).toBeLessThanOrEqual(32);
  });

  it("sanitizes CSV formula injection prefixes", () => {
    expect(sanitizeCsvCell("=SUM(A1:A2)")).toBe("'=SUM(A1:A2)");
    expect(sanitizeCsvCell("+cmd")).toBe("'+cmd");
    expect(sanitizeCsvCell("@import")).toBe("'@import");
    expect(sanitizeCsvCell(-1.25)).toBe("-1.25");

    const csv = rowsToCsv([
      {
        id: 1,
        nfp: 3,
        iota: -2.263,
        beta: 0.01,
        r_singularity: 0.15,
        max_elongation: 4.2,
        B20_variation: 0.5,
        DMerc_times_r2: 0.1,
        min_L_grad_B: 0.5,
      },
    ]);
    expect(csv).toContain("id,nfp,iota");
    expect(csv).toContain("1,3,-2.263");
  });
});
