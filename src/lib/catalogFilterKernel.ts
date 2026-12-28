export type IotaMode = "abs" | "signed";

export interface NumericRange {
  min?: number;
  max?: number;
}

export interface CatalogFilterQuery {
  nfps: number[];
  iotaMode: IotaMode;
  idExact?: number | null;
  ranges: Record<string, NumericRange>;
  sortBy: string;
  sortDir: "asc" | "desc";
}

export interface ColumnStore {
  rowCount: number;
  ids?: Int32Array;
  nfp: Uint8Array;
  columns: Record<string, Float32Array>;
}

export interface FilterResult {
  matchedIndices: Int32Array;
  totalMatched: number;
  nfpCounts: Record<number, number>;
}

export function runCatalogFilter(store: ColumnStore, query: CatalogFilterQuery): FilterResult {
  const n = store.rowCount;
  const nfpArr = store.nfp;
  const iotaArr = store.columns.iota;
  const nfpMask = new Uint8Array(8);
  for (const k of query.nfps) {
    if (k >= 1 && k <= 6) nfpMask[k] = 1;
  }

  const activeRanges: Array<{
    key: string;
    arr: Float32Array;
    min: number;
    max: number;
    useAbs: boolean;
  }> = [];

  for (const [key, range] of Object.entries(query.ranges)) {
    if (range.min === undefined && range.max === undefined) continue;
    const isIota = key === "iota";
    const arr = isIota ? iotaArr : store.columns[key];
    if (!arr) continue;
    activeRanges.push({
      key,
      arr,
      min: range.min ?? Number.NEGATIVE_INFINITY,
      max: range.max ?? Number.POSITIVE_INFINITY,
      useAbs: isIota && query.iotaMode === "abs",
    });
  }

  const nfpCounts: Record<number, number> = { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0 };
  const exactId = query.idExact ?? null;
  const ids = store.ids;

  const matched = new Int32Array(n);
  let count = 0;

  for (let i = 0; i < n; i++) {
    const idVal = ids ? ids[i] : i + 1;
    if (exactId !== null && idVal !== exactId) continue;

    const nfpVal = nfpArr[i];
    if (nfpMask[nfpVal] === 0) continue;

    let pass = true;
    for (let r = 0; r < activeRanges.length; r++) {
      const rule = activeRanges[r];
      const raw = rule.arr[i];
      const val = rule.useAbs ? Math.abs(raw) : raw;
      if (val < rule.min || val > rule.max || Number.isNaN(val)) {
        pass = false;
        break;
      }
    }
    if (!pass) continue;

    nfpCounts[nfpVal] = (nfpCounts[nfpVal] ?? 0) + 1;
    matched[count++] = i;
  }

  const out = matched.subarray(0, count);

  // Sort matched indices with deterministic ID tie-break.
  const sortBy = query.sortBy;
  const dir = query.sortDir === "desc" ? -1 : 1;
  const sortArr = sortBy === "nfp" ? null : store.columns[sortBy];
  const sortUseAbs = sortBy === "iota" && query.iotaMode === "abs";

  if (sortBy === "id") {
    if (dir < 0) out.reverse();
  } else if (sortBy === "nfp") {
    out.sort((a, b) => {
      const d = nfpArr[a] - nfpArr[b];
      return d !== 0 ? d * dir : a - b;
    });
  } else if (sortArr) {
    out.sort((a, b) => {
      const va = sortUseAbs ? Math.abs(sortArr[a]) : sortArr[a];
      const vb = sortUseAbs ? Math.abs(sortArr[b]) : sortArr[b];
      if (va === vb) return a - b;
      return va < vb ? -dir : dir;
    });
  }

  return {
    matchedIndices: out,
    totalMatched: count,
    nfpCounts,
  };
}

/** Compute non-dominated 2D Pareto frontier indices (maximize X or minimize X, maximize Y or minimize Y). */
export function computeParetoFrontier(
  indices: Int32Array,
  xVals: Float32Array,
  yVals: Float32Array,
  xUseAbs: boolean,
  yUseAbs: boolean,
  maximizeX = true,
  maximizeY = true
): number[] {
  const n = indices.length;
  if (n === 0) return [];
  const step = n > 20000 ? Math.ceil(n / 20000) : 1;
  const pts: Array<{ idx: number; x: number; y: number }> = [];
  for (let i = 0; i < n; i += step) {
    const rowIdx = indices[i];
    const x = xUseAbs ? Math.abs(xVals[rowIdx]) : xVals[rowIdx];
    const y = yUseAbs ? Math.abs(yVals[rowIdx]) : yVals[rowIdx];
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    pts.push({ idx: rowIdx, x, y });
  }
  pts.sort((a, b) => (maximizeX ? b.x - a.x : a.x - b.x));
  const frontier: number[] = [];
  let bestY = maximizeY ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
  for (const pt of pts) {
    if ((maximizeY && pt.y > bestY) || (!maximizeY && pt.y < bestY)) {
      bestY = pt.y;
      frontier.push(pt.idx);
    }
  }
  return frontier;
}
