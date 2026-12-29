export type ColumnDtype = "u8" | "f32" | "i16_linear" | "i16_log10";

export interface ColumnMeta {
  file: string;
  dtype: ColumnDtype;
  tier: 1 | 2 | 3;
  unit: string;
  min: number;
  max: number;
  signed?: boolean;
  abs_min?: number;
  abs_max?: number;
  neg_count?: number;
  pos_count?: number;
  log10_min?: number;
  log10_max?: number;
  nan_sentinel?: number;
  null_count: number;
  raw_bytes: number;
  max_rel_err: number;
  sha256: string;
}

export interface RowChunksMeta {
  dir: string;
  rows_per_chunk: number;
  chunk_count: number;
  row_stride_bytes: number;
  total_bytes: number;
  f32_columns: string[];
  i16_columns: string[];
}

export interface CatalogMeta {
  schema_version: number;
  catalog_id: string;
  title: string;
  source_db: string;
  source_sha256: string;
  generated_utc?: string;
  row_count: number;
  id_mode: "contiguous_1_based" | "u32_column";
  endianness: "little";
  nfp_counts: Record<string, number>;
  preview_file: string;
  preview_count: number;
  preview_raw_bytes: number;
  preview_gzip_bytes: number;
  preview_sha256: string;
  total_bin_raw_bytes: number;
  tier_raw_bytes: Record<string, number>;
  row_chunks?: RowChunksMeta;
  parquet_release_url: string;
  columns: Record<string, ColumnMeta>;
}

export interface PreviewData {
  schema_version: number;
  catalog_id: string;
  sampled: boolean;
  seed: number;
  total_rows: number;
  sample_rows: number;
  nfp_sample_counts: Record<string, number>;
  columns: {
    id: number[];
    nfp: number[];
    iota: number[];
    beta: number[];
    r_singularity: number[];
    max_elongation: number[];
    B20_variation: number[];
    DMerc_times_r2: number[];
    min_L_grad_B: number[];
  };
}

export interface CatalogRow {
  id: number;
  nfp: number;
  iota: number;
  beta: number;
  r_singularity: number;
  max_elongation: number;
  B20_variation: number;
  DMerc_times_r2: number;
  min_L_grad_B: number;
  rc1?: number;
  rc2?: number;
  rc3?: number;
  zs1?: number;
  zs2?: number;
  zs3?: number;
  etabar?: number;
  B2c?: number;
  p2?: number;
  axis_length?: number;
  min_R0?: number;
  L_grad_grad_B?: number;
}

export const TIER1_COLUMNS = [
  "nfp",
  "iota",
  "beta",
  "r_singularity",
  "max_elongation",
  "B20_variation",
  "DMerc_times_r2",
  "min_L_grad_B",
] as const;

export const TIER2_COLUMNS = [
  "rc1",
  "rc2",
  "rc3",
  "zs1",
  "zs2",
  "zs3",
  "etabar",
  "B2c",
  "p2",
] as const;

export const TIER3_COLUMNS = [
  "axis_length",
  "min_R0",
  "L_grad_grad_B",
] as const;

const chunkCache = new Map<string, ArrayBuffer>();

function decodeQuantizedInt16(q: number, meta: ColumnMeta): number {
  const sentinel = meta.nan_sentinel ?? -32768;
  if (q === sentinel) {
    return Number.NaN;
  }
  if (meta.dtype === "i16_linear") {
    return meta.min + ((q + 32767) / 65534.0) * (meta.max - meta.min);
  }
  const lmin = meta.log10_min ?? Math.log10(meta.min);
  const lmax = meta.log10_max ?? Math.log10(meta.max);
  return Math.pow(10, lmin + ((q + 32767) / 65534.0) * (lmax - lmin));
}

export function decodeBinaryColumn(
  buffer: ArrayBuffer,
  meta: ColumnMeta,
  expectedCount: number
): Float32Array | Uint8Array {
  if (meta.dtype === "u8") {
    if (buffer.byteLength !== expectedCount) {
      throw new Error(`Expected ${expectedCount} bytes for u8 column, got ${buffer.byteLength}`);
    }
    return new Uint8Array(buffer);
  }

  if (meta.dtype === "f32") {
    if (buffer.byteLength !== expectedCount * 4) {
      throw new Error(`Expected ${expectedCount * 4} bytes for f32 column, got ${buffer.byteLength}`);
    }
    return new Float32Array(buffer);
  }

  if (buffer.byteLength !== expectedCount * 2) {
    throw new Error(`Expected ${expectedCount * 2} bytes for i16 column, got ${buffer.byteLength}`);
  }

  const raw = new Int16Array(buffer);
  const out = new Float32Array(expectedCount);
  const sentinel = meta.nan_sentinel ?? -32768;

  if (meta.dtype === "i16_linear") {
    const vmin = meta.min;
    const scale = (meta.max - vmin) / 65534.0;
    for (let i = 0; i < expectedCount; i++) {
      const q = raw[i];
      out[i] = q === sentinel ? Number.NaN : vmin + (q + 32767) * scale;
    }
    return out;
  }

  const lmin = meta.log10_min ?? Math.log10(meta.min);
  const lmax = meta.log10_max ?? Math.log10(meta.max);
  const lscale = (lmax - lmin) / 65534.0;
  for (let i = 0; i < expectedCount; i++) {
    const q = raw[i];
    out[i] = q === sentinel ? Number.NaN : Math.pow(10, lmin + (q + 32767) * lscale);
  }
  return out;
}

export function decodeSingleValue(
  buffer: ArrayBuffer,
  meta: ColumnMeta,
  rowIndex: number
): number {
  const view = new DataView(buffer);
  if (meta.dtype === "u8") {
    return view.getUint8(rowIndex);
  }
  if (meta.dtype === "f32") {
    return view.getFloat32(rowIndex * 4, true);
  }
  const q = view.getInt16(rowIndex * 2, true);
  return decodeQuantizedInt16(q, meta);
}

/** Decode a single full configuration row from a compact 1,000-row binary chunk. */
export function decodeRowFromChunk(
  buffer: ArrayBuffer,
  meta: CatalogMeta,
  localIndex: number,
  id: number
): CatalogRow {
  const rc = meta.row_chunks;
  if (!rc) {
    throw new Error("Catalog metadata missing row_chunks descriptor");
  }
  const stride = rc.row_stride_bytes;
  const base = localIndex * stride;
  if (base + stride > buffer.byteLength) {
    throw new Error(`Chunk buffer too small for localIndex=${localIndex} (size=${buffer.byteLength})`);
  }
  const view = new DataView(buffer);
  const row: Record<string, number> = { id };

  let off = base;
  for (const colName of rc.f32_columns) {
    row[colName] = view.getFloat32(off, true);
    off += 4;
  }
  for (const colName of rc.i16_columns) {
    const q = view.getInt16(off, true);
    row[colName] = decodeQuantizedInt16(q, meta.columns[colName]);
    off += 2;
  }
  row.nfp = view.getUint8(off);
  return row as unknown as CatalogRow;
}

export function joinBase(baseUrl: string, relPath: string): string {
  const cleanBase = baseUrl.endsWith("/") ? baseUrl.slice(0, -1) : baseUrl;
  const cleanRel = relPath.startsWith("/") ? relPath : `/${relPath}`;
  return `${cleanBase}${cleanRel}`;
}

export async function fetchCatalogMeta(baseUrl: string): Promise<CatalogMeta> {
  const url = joinBase(baseUrl, "data/xgstels-v1/catalog.meta.json");
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch catalog metadata (${resp.status})`);
  }
  return (await resp.json()) as CatalogMeta;
}

export async function fetchPreviewData(baseUrl: string, meta: CatalogMeta): Promise<PreviewData> {
  const url = joinBase(baseUrl, `data/xgstels-v1/${meta.preview_file}`);
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch catalog preview (${resp.status})`);
  }
  return (await resp.json()) as PreviewData;
}

export async function fetchDecodedColumn(
  baseUrl: string,
  meta: CatalogMeta,
  colName: string
): Promise<Float32Array | Uint8Array> {
  const colMeta = meta.columns[colName];
  if (!colMeta) {
    throw new Error(`Unknown catalog column: ${colName}`);
  }
  const url = joinBase(baseUrl, `data/xgstels-v1/${colMeta.file}`);
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch column ${colName} (${resp.status})`);
  }
  const buf = await resp.arrayBuffer();
  return decodeBinaryColumn(buf, colMeta, meta.row_count);
}

/** Fetch a single configuration row from its <= 60 KB row chunk (cached per chunk). */
export async function fetchFullRowById(
  baseUrl: string,
  meta: CatalogMeta,
  id: number
): Promise<CatalogRow> {
  if (!Number.isInteger(id) || id < 1 || id > meta.row_count) {
    throw new Error(`Configuration ID out of range (1..${meta.row_count}): ${id}`);
  }
  const rowIndex = id - 1;
  const rc = meta.row_chunks;
  if (rc) {
    const chunkIdx = Math.floor(rowIndex / rc.rows_per_chunk);
    const localIndex = rowIndex % rc.rows_per_chunk;
    const chunkFile = `${rc.dir}/chunk_${String(chunkIdx).padStart(3, "0")}.bin`;
    const url = joinBase(baseUrl, `data/xgstels-v1/${chunkFile}`);
    let buf = chunkCache.get(url);
    if (!buf) {
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Failed to load row chunk ${chunkFile} (${resp.status})`);
      }
      buf = await resp.arrayBuffer();
      if (chunkCache.size >= 16) {
        const firstKey = chunkCache.keys().next().value;
        if (firstKey) chunkCache.delete(firstKey);
      }
      chunkCache.set(url, buf);
    }
    return decodeRowFromChunk(buf, meta, localIndex, id);
  }

  // Fallback for legacy metadata without row chunks.
  const colNames = Object.keys(meta.columns);
  const values = await Promise.all(
    colNames.map(async (name) => {
      const colMeta = meta.columns[name];
      const url = joinBase(baseUrl, `data/xgstels-v1/${colMeta.file}`);
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Failed to load ${name} (${resp.status})`);
      }
      const buf = await resp.arrayBuffer();
      return [name, decodeSingleValue(buf, colMeta, rowIndex)] as const;
    })
  );
  const row: Record<string, number> = { id };
  for (const [k, v] of values) {
    row[k] = v;
  }
  return row as unknown as CatalogRow;
}
