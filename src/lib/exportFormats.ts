import type { CatalogRow } from "./binaryCatalog";
import type { NearaxScriptSpec } from "./wave2Exports";

const FORMULA_PREFIX = /^[=+\-@\t\r]/;

export type ExportSource = "XGStels.db" | "browser_1st_order";

export interface BuilderExportSolution {
  order: "r1";
  nfp: number;
  axis_length: number;
  min_R0: number;
  iota: number;
  max_elongation: number;
  min_L_grad_B: number;
}

export interface BuilderInputParams {
  nfp: number;
  rc1: number;
  rc2: number;
  rc3: number;
  zs1: number;
  zs2: number;
  zs3: number;
  etabar: number;
  B2c: number;
  p2: number;
}

export interface BuilderExportRecord {
  source: ExportSource;
  row: CatalogRow;
}

/**
 * Build an export payload for NearAxisBuilder.
 * Returns null whenever the browser solver has no valid solution so stale metrics can never be exported.
 */
export function buildBuilderExportRecord(
  solution: BuilderExportSolution | null,
  activeCatalog: CatalogRow | null,
  inputs: BuilderInputParams
): BuilderExportRecord | null {
  if (!solution) {
    return null;
  }
  if (activeCatalog) {
    return {
      source: "XGStels.db",
      row: { ...activeCatalog },
    };
  }
  return {
    source: "browser_1st_order",
    row: {
      id: 0,
      nfp: inputs.nfp,
      iota: solution.iota,
      max_elongation: solution.max_elongation,
      min_L_grad_B: solution.min_L_grad_B,
      axis_length: solution.axis_length,
      min_R0: solution.min_R0,
      rc1: inputs.rc1,
      rc2: inputs.rc2,
      rc3: inputs.rc3,
      zs1: inputs.zs1,
      zs2: inputs.zs2,
      zs3: inputs.zs3,
      etabar: inputs.etabar,
      B2c: inputs.B2c,
      p2: inputs.p2,
      beta: undefined as unknown as number,
      r_singularity: undefined as unknown as number,
      B20_variation: undefined as unknown as number,
      DMerc_times_r2: undefined as unknown as number,
      L_grad_grad_B: undefined,
    },
  };
}

/** Prevent spreadsheet formula injection while preserving signed numbers. */
export function sanitizeCsvCell(value: unknown): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "number") {
    return Number.isFinite(value) ? String(value) : "";
  }
  const str = String(value);
  const safe = FORMULA_PREFIX.test(str) ? `'${str}` : str;
  if (safe.includes(",") || safe.includes('"') || safe.includes("\n")) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function buildNearaxPythonScript(
  row: CatalogRow | null,
  options?: { order?: "r1" | "r2"; evalRadius?: number }
): string {
  if (!row) {
    throw new Error("Cannot export NEARAX script without a valid solution.");
  }
  const rc = [1.0, row.rc1 ?? 0.0, row.rc2 ?? 0.0, row.rc3 ?? 0.0];
  const zs = [0.0, row.zs1 ?? 0.0, row.zs2 ?? 0.0, row.zs3 ?? 0.0];
  const order: "r1" | "r2" = options?.order === "r1" ? "r1" : "r2";
  const isR2 = order === "r2";
  const hasCatalogSing = Number.isFinite(row.r_singularity) && row.r_singularity > 0;
  const defaultREval = hasCatalogSing ? Math.min(0.06, 0.5 * row.r_singularity) : 0.06;
  const rEval =
    options?.evalRadius !== undefined && Number.isFinite(options.evalRadius) && options.evalRadius > 0
      ? options.evalRadius
      : defaultREval;
  const baseTitle = row.id > 0 ? `UWPlasma Stellarator Database configuration #${row.id}` : "Custom near-axis configuration";
  const title = isR2 ? baseTitle : `${baseTitle} (1st-order fallback)`;

  const r2Kwargs = isR2
    ? `    B2c=${(row.B2c ?? 0.0).toPrecision(8)},
    p2=${(row.p2 ?? 0.0).toPrecision(8)},
`
    : "";
  const r2Prints = isR2
    ? `print("r_singularity:", float(stel.r_singularity))
print("B20_variation:", float(stel.B20_variation))

# Evaluate boundary strictly below r_singularity
r_eval = min(${rEval.toPrecision(5)}, 0.5 * float(stel.r_singularity))`
    : `# Evaluate 1st-order boundary at the accepted browser minor radius
r_eval = ${rEval.toPrecision(5)}`;

  return `#!/usr/bin/env python3
"""Reproduce ${title} with NEARAX on CPU (float64).

Install NEARAX from GitHub:
    pip install git+https://github.com/uwplasma/NEARAX.git
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "1"

import jax
from nearax.near_axis import near_axis

jax.config.update("jax_enable_x64", True)

stel = near_axis(
    rc=[${rc.map((v) => v.toPrecision(8)).join(", ")}],
    zs=[${zs.map((v) => v.toPrecision(8)).join(", ")}],
    nfp=${row.nfp},
    etabar=${(row.etabar ?? 1.0).toPrecision(8)},
${r2Kwargs}    I2=0.0,
    B0=1.0,
    order="${order}",
    nphi=71,
)

print("Configuration:", ${JSON.stringify(title)})
print("iota:", float(stel.iota))
print("axis_length:", float(stel.axis_length))
print("max_elongation:", float(stel.elongation.max()))
${r2Prints}
boundary = stel.get_boundary(r=r_eval)
print("Boundary computed at r =", r_eval)
`;
}

export function rowToJson(row: CatalogRow | null, sourceOverride?: ExportSource): string {
  if (!row) {
    throw new Error("Cannot export JSON without a valid solution.");
  }
  const source: ExportSource = sourceOverride ?? (row.id > 0 ? "XGStels.db" : "browser_1st_order");
  const diagnostics: Record<string, number | undefined> =
    source === "XGStels.db"
      ? {
          iota: row.iota,
          axis_length: row.axis_length,
          min_R0: row.min_R0,
          max_elongation: row.max_elongation,
          min_L_grad_B: row.min_L_grad_B,
          r_singularity: row.r_singularity,
          B20_variation: row.B20_variation,
          beta: row.beta,
          DMerc_times_r2: row.DMerc_times_r2,
          L_grad_grad_B: row.L_grad_grad_B,
        }
      : {
          iota: row.iota,
          axis_length: row.axis_length,
          min_R0: row.min_R0,
          max_elongation: row.max_elongation,
          min_L_grad_B: row.min_L_grad_B,
        };

  const payload = {
    source,
    id: source === "XGStels.db" && row.id > 0 ? row.id : null,
    inputs: {
      nfp: row.nfp,
      rc: [1.0, row.rc1 ?? 0.0, row.rc2 ?? 0.0, row.rc3 ?? 0.0],
      zs: [0.0, row.zs1 ?? 0.0, row.zs2 ?? 0.0, row.zs3 ?? 0.0],
      etabar: row.etabar ?? 1.0,
      B2c: row.B2c ?? 0.0,
      p2: row.p2 ?? 0.0,
      I2: 0.0,
      B0: 1.0,
    },
    diagnostics,
  };
  return JSON.stringify(payload, null, 2) + "\n";
}

export function rowsToCsv(rows: Array<CatalogRow | null> | null, maxRows = 10000): string {
  if (!rows || rows.length === 0 || rows.some((r) => r === null || r === undefined)) {
    throw new Error("Cannot export CSV without a valid solution.");
  }
  const validRows = rows as CatalogRow[];
  const cols: Array<keyof CatalogRow> = [
    "id",
    "nfp",
    "iota",
    "beta",
    "r_singularity",
    "max_elongation",
    "B20_variation",
    "DMerc_times_r2",
    "min_L_grad_B",
    "rc1",
    "rc2",
    "rc3",
    "zs1",
    "zs2",
    "zs3",
    "etabar",
    "B2c",
    "p2",
    "axis_length",
    "min_R0",
    "L_grad_grad_B",
  ];
  const presentCols = cols.filter((c) =>
    validRows.some((r) => {
      const v = r[c];
      return v !== undefined && (typeof v !== "number" || Number.isFinite(v));
    })
  );
  const lines = [presentCols.join(",")];
  const limit = Math.min(validRows.length, maxRows);
  for (let i = 0; i < limit; i++) {
    const r = validRows[i];
    lines.push(presentCols.map((c) => sanitizeCsvCell(r[c])).join(","));
  }
  return lines.join("\n") + "\n";
}

export interface BuilderExportDiagnostics {
  mode?: "qs" | "qi";
  order: "r1" | "r2";
  iota: number;
  iotaN?: number;
  helicity?: number;
  axis_length: number;
  min_R0: number;
  max_elongation: number;
  min_L_grad_B: number;
  G0?: number;
  r2?: {
    B20_mean: number;
    B20_variation: number;
    d2_volume_d_psi2: number;
    DWell_times_r2: number;
    DMerc_times_r2: number;
    r_singularity: number;
  } | null;
}

/** Export exact active Builder inputs (full rc/zs, B0, I2, B2c, p2, QI params) and computed diagnostics to JSON. */
export function builderSpecToJson(
  spec: NearaxScriptSpec,
  sol: BuilderExportDiagnostics,
  catalogRow?: CatalogRow | null
): string {
  const isUneditedCatalog = Boolean(catalogRow && catalogRow.id > 0 && spec.mode === "qs");
  const source = isUneditedCatalog
    ? "XGStels.db"
    : spec.mode === "qi"
      ? "browser_qi_r1"
      : sol.order === "r2"
        ? "browser_qs_r2"
        : "browser_qs_r1";

  const inputs =
    spec.mode === "qi"
      ? {
          mode: "qi",
          order: "r1",
          nfp: spec.nfp,
          rc: [...spec.rc],
          zs: [...spec.zs],
          B0_vals: spec.B0_vals ? [...spec.B0_vals] : [1.0, 0.12],
          d_over_curvature: spec.d_over_curvature ?? 0.6,
          d_svals: spec.d_svals ? [...spec.d_svals] : [0.0],
          omn_method: spec.omn_method ?? "simple-fourier",
          k_buffer: spec.k_buffer ?? 4,
          p_buffer: spec.p_buffer ?? (spec.k_buffer ?? 4) + 1,
          delta: spec.delta ?? (0.2 * Math.PI) / spec.nfp,
          sigma0: spec.sigma0 ?? 0.0,
          I2: spec.I2 ?? 0.0,
          eval_radius: spec.evalRadius,
        }
      : {
          mode: "qs",
          order: spec.order,
          nfp: spec.nfp,
          rc: [...spec.rc],
          zs: [...spec.zs],
          etabar: spec.etabar ?? 1.0,
          B0: spec.B0 ?? 1.0,
          I2: spec.I2 ?? 0.0,
          p2: spec.p2 ?? 0.0,
          B2c: spec.B2c ?? 0.0,
          B2s: spec.B2s ?? 0.0,
          sigma0: spec.sigma0 ?? 0.0,
          eval_radius: spec.evalRadius,
        };

  const diagnostics: Record<string, number | undefined> = {
    iota: sol.iota,
    iotaN: sol.iotaN,
    helicity: sol.helicity,
    axis_length: sol.axis_length,
    min_R0: sol.min_R0,
    max_elongation: sol.max_elongation,
    min_L_grad_B: sol.min_L_grad_B,
  };
  if (sol.G0 !== undefined && Number.isFinite(sol.G0)) {
    diagnostics.G0 = sol.G0;
  }
  if (sol.r2) {
    diagnostics.r_singularity = sol.r2.r_singularity;
    diagnostics.B20_mean = sol.r2.B20_mean;
    diagnostics.B20_variation = sol.r2.B20_variation;
    diagnostics.d2_volume_d_psi2 = sol.r2.d2_volume_d_psi2;
    diagnostics.DWell_times_r2 = sol.r2.DWell_times_r2;
    diagnostics.DMerc_times_r2 = sol.r2.DMerc_times_r2;
  } else if (isUneditedCatalog && catalogRow) {
    diagnostics.r_singularity = catalogRow.r_singularity;
    diagnostics.B20_variation = catalogRow.B20_variation;
    diagnostics.beta = catalogRow.beta;
    diagnostics.DMerc_times_r2 = catalogRow.DMerc_times_r2;
    diagnostics.L_grad_grad_B = catalogRow.L_grad_grad_B;
  }

  return (
    JSON.stringify(
      {
        source,
        id: isUneditedCatalog && catalogRow ? catalogRow.id : null,
        title: spec.title,
        inputs,
        diagnostics,
      },
      null,
      2
    ) + "\n"
  );
}

/** Export exact active Builder inputs and computed diagnostics to a single-row CSV matching builderSpecToJson. */
export function builderSpecToCsv(
  spec: NearaxScriptSpec,
  sol: BuilderExportDiagnostics,
  catalogRow?: CatalogRow | null
): string {
  const obj = JSON.parse(builderSpecToJson(spec, sol, catalogRow)) as {
    source: string;
    id: number | null;
    inputs: Record<string, unknown>;
    diagnostics: Record<string, unknown>;
  };
  const flat: Record<string, unknown> = {
    source: obj.source,
    id: obj.id ?? "",
  };
  for (const [k, v] of Object.entries(obj.inputs)) {
    flat[k] = Array.isArray(v) ? JSON.stringify(v) : v;
  }
  for (const [k, v] of Object.entries(obj.diagnostics)) {
    if (v !== undefined) flat[k] = v;
  }
  const cols = Object.keys(flat);
  const esc = (val: unknown) => {
    const s = sanitizeCsvCell(val);
    return s.includes(",") || s.includes('"') ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return `${cols.join(",")}\n${cols.map((c) => esc(flat[c])).join(",")}\n`;
}

export function triggerTextDownload(filename: string, content: string, mime = "text/plain"): void {
  const blob = new Blob([content], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
