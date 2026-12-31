/** Data written by scripts/build_vmex_designs.py, and the words used to show it. */

export type VmexFamily = "QA" | "QH" | "QI" | "Tokamak";

export interface VmexRow {
  slug: string;
  name: string;
  family: VmexFamily;
  nfp: number;
  aspect: number;
  beta: number;
  iota_axis: number;
  iota_edge: number;
  iota_min: number;
  iota_max: number;
  magnetic_well: number;
  symmetry_error: number | null;
  effective_ripple: number | null;
}

export interface VmexIndex {
  schema_version: number;
  license: string;
  vmex_versions: string[];
  count: number;
  designs: VmexRow[];
}

export interface VmexGrid {
  nTheta: number;
  nPhi: number;
  bMin: number;
  bMax: number;
  values: number[];
}

export interface VmexDesign {
  schema_version: number;
  slug: string;
  name: string;
  family: VmexFamily;
  summary: string;
  reference: string | null;
  source: { label: string; url: string };
  change: string | null;
  input_licence: string | null;
  boundary_from: string | null;
  vmex_version: string;
  vmex_commit: string;
  input_file: string;
  near_axis_file: string | null;
  solve: {
    ns: number;
    mpol: number;
    ntor: number;
    ftol: number;
    magnetic_energy: number;
    fsqr: number;
    fsqz: number;
    fsql: number;
  };
  metrics: {
    nfp: number;
    aspect: number;
    beta: number;
    iota_axis: number;
    iota_edge: number;
    magnetic_well: number;
    major_radius: number;
    minor_radius: number;
    volume: number;
    field: number;
    symmetry_error: { kind: string; value: number; helicity_n?: number } | null;
    effective_ripple: {
      s: number[];
      values: number[];
      mboz: number;
      nboz: number;
      nodes_per_period: number;
      n_pitch: number;
      n_transits: number;
      n_extension: number;
      n_well: number;
      n_lines: number;
      n_surface: number;
      criticals_per_period: number;
    } | null;
  };
  iota: { s: number[]; values: number[] };
  boundary: { modes: number[][]; raxis_cc: number[]; zaxis_cs: number[] };
  surface_b: VmexGrid;
  boozer_b: VmexGrid & { s: number };
}

/** One design file. A file that holds another design is refused. */
export async function loadDesign(url: string, slug: string, get: typeof fetch = fetch): Promise<VmexDesign> {
  const response = await get(url);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const design = (await response.json()) as VmexDesign;
  if (design.slug !== slug) throw new Error(`the file holds ${design.slug}, not ${slug}`);
  return design;
}

/** The design to draw: only the one asked for, never the one shown before. */
export function designToShow(design: VmexDesign | null, slug: string | null): VmexDesign | null {
  return design?.slug === slug ? design : null;
}

/** The plots take |B| as a typed array. */
export function toHeatmap(grid: VmexGrid) {
  return { ...grid, values: Float32Array.from(grid.values) };
}

export function percent(value: number): string {
  const p = 100 * value;
  return `${Math.abs(p) < 0.005 ? "0" : p.toFixed(2)}%`;
}

/** VMEX counts a well as positive. */
export function vmexWellText(well: number): string {
  if (Math.abs(well) < 5e-5) return "Flat";
  return `${percent(Math.abs(well))} ${well > 0 ? "well" : "hill"}`;
}

export function errorText(family: VmexFamily, value: number | null): string {
  if (family === "Tokamak") return "Axisymmetric";
  return value === null ? "Not given" : value.toExponential(1);
}

export function rippleText(family: VmexFamily, value: number | null): string {
  if (family === "Tokamak") return "Axisymmetric";
  return value === null ? "Not given" : value.toExponential(1);
}
