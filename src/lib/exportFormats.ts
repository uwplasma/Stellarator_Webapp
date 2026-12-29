import type { CatalogRow } from "./binaryCatalog";

const FORMULA_PREFIX = /^[=+\-@\t\r]/;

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

export function buildNearaxPythonScript(row: CatalogRow): string {
  const rc = [1.0, row.rc1 ?? 0.0, row.rc2 ?? 0.0, row.rc3 ?? 0.0];
  const zs = [0.0, row.zs1 ?? 0.0, row.zs2 ?? 0.0, row.zs3 ?? 0.0];
  const hasCatalogSing = Number.isFinite(row.r_singularity) && row.r_singularity > 0;
  const rEval = hasCatalogSing ? Math.min(0.1, 0.5 * row.r_singularity) : 0.08;
  const title = row.id > 0 ? `XGStels configuration #${row.id}` : "Custom near-axis configuration";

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
    B2c=${(row.B2c ?? 0.0).toPrecision(8)},
    p2=${(row.p2 ?? 0.0).toPrecision(8)},
    I2=0.0,
    B0=1.0,
    order="r2",
    nphi=71,
)

print("Configuration:", "${title}")
print("iota:", float(stel.iota))
print("axis_length:", float(stel.axis_length))
print("max_elongation:", float(stel.elongation.max()))
print("r_singularity:", float(stel.r_singularity))
print("B20_variation:", float(stel.B20_variation))

# Evaluate boundary strictly below r_singularity
r_eval = min(${rEval.toPrecision(5)}, 0.5 * float(stel.r_singularity))
boundary = stel.get_boundary(r=r_eval)
print("Boundary computed at r =", r_eval)
`;
}

export function rowToJson(row: CatalogRow): string {
  const payload = {
    source: row.id > 0 ? "XGStels.db" : "custom_near_axis",
    id: row.id > 0 ? row.id : null,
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
    diagnostics: {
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
    },
  };
  return JSON.stringify(payload, null, 2) + "\n";
}

export function rowsToCsv(rows: CatalogRow[], maxRows = 10000): string {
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
  const presentCols = cols.filter((c) => rows.some((r) => r[c] !== undefined));
  const lines = [presentCols.join(",")];
  const limit = Math.min(rows.length, maxRows);
  for (let i = 0; i < limit; i++) {
    const r = rows[i];
    lines.push(presentCols.map((c) => sanitizeCsvCell(r[c])).join(","));
  }
  return lines.join("\n") + "\n";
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
