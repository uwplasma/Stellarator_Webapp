import { describe, it, expect } from "vitest";
import fs from "node:fs";
import path from "node:path";
import {
  decodeBinaryColumn,
  decodeRowFromChunk,
  type CatalogMeta,
} from "../../src/lib/binaryCatalog";
import { runCatalogFilter, computeParetoFrontier } from "../../src/lib/catalogFilterKernel";
import { sanitizeCsvCell, rowsToCsv, rowToJson, buildNearaxPythonScript } from "../../src/lib/exportFormats";

const DATA_DIR = path.resolve(process.cwd(), "public/data/xgstels-v1");

function naiveExactPareto(
  indices: Int32Array,
  xVals: Float32Array,
  yVals: Float32Array,
  xUseAbs: boolean,
  yUseAbs: boolean,
  maxX: boolean,
  maxY: boolean
): number[] {
  const sx = maxX ? 1 : -1;
  const sy = maxY ? 1 : -1;
  const pts: Array<{ idx: number; ox: number; oy: number }> = [];
  for (let i = 0; i < indices.length; i++) {
    const r = indices[i];
    const ox = sx * (xUseAbs ? Math.abs(xVals[r]) : xVals[r]);
    const oy = sy * (yUseAbs ? Math.abs(yVals[r]) : yVals[r]);
    if (Number.isFinite(ox) && Number.isFinite(oy)) pts.push({ idx: r, ox, oy });
  }
  pts.sort((a, b) => (a.ox !== b.ox ? b.ox - a.ox : a.oy !== b.oy ? b.oy - a.oy : a.idx - b.idx));
  const out: number[] = [];
  let bestY = Number.NEGATIVE_INFINITY;
  for (const p of pts) {
    if (p.oy > bestY) {
      bestY = p.oy;
      out.push(p.idx);
    }
  }
  return out;
}

describe("Binary catalog decoding, row chunks, and exact Pareto kernel", () => {
  const meta = JSON.parse(
    fs.readFileSync(path.join(DATA_DIR, "catalog.meta.json"), "utf8")
  ) as CatalogMeta;

  const load = (col: string) => {
    const cmeta = meta.columns[col];
    const buf = fs.readFileSync(path.join(DATA_DIR, cmeta.file));
    const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    return decodeBinaryColumn(ab, cmeta, meta.row_count);
  };

  it("decodes Tier 1 binary columns cleanly and preserves all 6 nfp values and signed iota", () => {
    expect(meta.row_count).toBe(245028);

    const nfp = load("nfp") as Uint8Array;
    const iota = load("iota") as Float32Array;
    const beta = load("beta") as Float32Array;
    const rSing = load("r_singularity") as Float32Array;

    const store = {
      rowCount: meta.row_count,
      nfp,
      columns: { iota, beta, r_singularity: rSing },
    };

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

    const nfp6 = runCatalogFilter(store, {
      nfps: [6],
      iotaMode: "abs",
      ranges: {},
      sortBy: "beta",
      sortDir: "desc",
    });
    expect(nfp6.totalMatched).toBe(32);
  });

  it("computes the exact Pareto frontier over all 245,028 rows for both max and min objectives", () => {
    const nfp = load("nfp") as Uint8Array;
    const iota = load("iota") as Float32Array;
    const beta = load("beta") as Float32Array;
    const elong = load("max_elongation") as Float32Array;

    const allIdx = new Int32Array(meta.row_count);
    for (let i = 0; i < meta.row_count; i++) allIdx[i] = i;

    // Max beta vs max |iota|
    const fastMaxMax = computeParetoFrontier(allIdx, beta, iota, false, true, true, true);
    const exactMaxMax = naiveExactPareto(allIdx, beta, iota, false, true, true, true);
    expect(fastMaxMax).toEqual(exactMaxMax);
    expect(fastMaxMax.length).toBeGreaterThan(5);

    // Max beta vs min max_elongation
    const fastMaxMin = computeParetoFrontier(allIdx, beta, elong, false, false, true, false);
    const exactMaxMin = naiveExactPareto(allIdx, beta, elong, false, false, true, false);
    expect(fastMaxMin).toEqual(exactMaxMin);
    expect(fastMaxMin.length).toBeGreaterThan(5);
    expect(nfp.length).toBe(meta.row_count);
  });

  it("decodes single rows identically from <= 60 KB binary row chunks", () => {
    expect(meta.row_chunks).toBeDefined();
    const rc = meta.row_chunks!;
    expect(rc.rows_per_chunk).toBe(1000);
    expect(rc.row_stride_bytes).toBe(60);

    const nfp = load("nfp") as Uint8Array;
    const iota = load("iota") as Float32Array;
    const beta = load("beta") as Float32Array;
    const rc1 = load("rc1") as Float32Array;

    for (const id of [1, 1000, 1001, 60052, 245028]) {
      const idx = id - 1;
      const chunkIdx = Math.floor(idx / rc.rows_per_chunk);
      const localIdx = idx % rc.rows_per_chunk;
      const chunkPath = path.join(DATA_DIR, rc.dir, `chunk_${String(chunkIdx).padStart(3, "0")}.bin`);
      const buf = fs.readFileSync(chunkPath);
      expect(buf.byteLength).toBeLessThanOrEqual(60_000);
      const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
      const row = decodeRowFromChunk(ab, meta, localIdx, id);
      expect(row.id).toBe(id);
      expect(row.nfp).toBe(nfp[idx]);
      expect(row.iota).toBeCloseTo(iota[idx], 6);
      expect(row.beta).toBeCloseTo(beta[idx], 6);
      expect(row.rc1).toBeCloseTo(rc1[idx], 6);
    }
  });

  it("sanitizes CSV formula injection and builds valid NEARAX GitHub install scripts and JSON", () => {
    expect(sanitizeCsvCell("=SUM(A1:A2)")).toBe("'=SUM(A1:A2)");
    expect(sanitizeCsvCell("+cmd")).toBe("'+cmd");
    expect(sanitizeCsvCell("@import")).toBe("'@import");
    expect(sanitizeCsvCell(-1.25)).toBe("-1.25");

    const sampleRow = {
      id: 60052,
      nfp: 4,
      iota: 2.7,
      beta: 0.00148,
      r_singularity: 0.41,
      max_elongation: 3.57,
      B20_variation: 0.5,
      DMerc_times_r2: 0.1,
      min_L_grad_B: 0.5,
      rc1: -0.54,
      zs1: 0.58,
      etabar: 1.17,
    };

    const csv = rowsToCsv([sampleRow]);
    expect(csv).toContain("id,nfp,iota");
    expect(csv).toContain("60052,4,2.7");

    const json = JSON.parse(rowToJson(sampleRow));
    expect(json.id).toBe(60052);
    expect(json.inputs.nfp).toBe(4);

    const py = buildNearaxPythonScript(sampleRow);
    expect(py).toContain("pip install git+https://github.com/uwplasma/NEARAX.git");
    expect(py).not.toContain("pip install nearax");
  });
});
