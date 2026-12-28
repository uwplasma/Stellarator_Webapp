import type { CatalogRow } from "./binaryCatalog";
import type { FourierBoundary } from "./nearAxisMath";

export function sanitizeCsvCell(value: unknown): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "number") {
    return Number.isFinite(value) ? String(value) : "";
  }
  const str = String(value);
  const needsPrefix = /^[=+\-@\t\r]/.test(str);
  const safe = needsPrefix ? `'${str}` : str;
  if (/[",\n\r]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function buildNearaxPythonScript(row: CatalogRow): string {
  const rc = [1.0, row.rc1 ?? 0.0, row.rc2 ?? 0.0, row.rc3 ?? 0.0];
  const zs = [0.0, row.zs1 ?? 0.0, row.zs2 ?? 0.0, row.zs3 ?? 0.0];
  const rEval = Math.min(0.1, 0.5 * row.r_singularity);

  return `#!/usr/bin/env python3
"""NEARAX script for XGStels configuration #${row.id}."""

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

print("Config ID:", ${row.id})
print("iota:", float(stel.iota))
print("axis_length:", float(stel.axis_length))
print("max_elongation:", float(stel.elongation.max()))
print("r_singularity:", float(stel.r_singularity))

# Safe evaluation radius strictly below r_singularity
boundary = stel.get_boundary(r=${rEval.toPrecision(5)})
print("Boundary computed at r =", ${rEval.toPrecision(5)})
`;
}

export function buildEssosPythonScript(row: CatalogRow): string {
  const rc = [1.0, row.rc1 ?? 0.0, row.rc2 ?? 0.0, row.rc3 ?? 0.0];
  const zs = [0.0, row.zs1 ?? 0.0, row.zs2 ?? 0.0, row.zs3 ?? 0.0];

  return `#!/usr/bin/env python3
"""ESSOS guiding-center tracing starter for XGStels configuration #${row.id}."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "1"
os.environ["ESSOS_CPU_DEVICES"] = "1"

import jax.numpy as jnp
from nearax.near_axis import near_axis
from essos.dynamics import Tracing

field = near_axis(
    rc=[${rc.map((v) => v.toPrecision(8)).join(", ")}],
    zs=[${zs.map((v) => v.toPrecision(8)).join(", ")}],
    nfp=${row.nfp},
    etabar=${(row.etabar ?? 1.0).toPrecision(8)},
    B2c=${(row.B2c ?? 0.0).toPrecision(8)},
    p2=${(row.p2 ?? 0.0).toPrecision(8)},
    order="r2",
    nphi=71,
)

# Launch a small batch of particles near the magnetic axis
r_init = ${Math.min(0.05, 0.35 * row.r_singularity).toPrecision(5)}
R0 = float(field.R0[0]) + r_init
tracing = Tracing(
    field=field,
    model="GuidingCenter",
    initial_conditions=jnp.array([[R0, 0.0, 0.0, 1.0e5, 0.5]]),
    maxtime=1.0e-4,
    times_to_trace=200,
)
print("Traced trajectory shape:", tracing.trajectories.shape)
`;
}

export function buildVmexInputFile(row: CatalogRow, boundary: FourierBoundary): string {
  const rAxis = [1.0, row.rc1 ?? 0.0, row.rc2 ?? 0.0, row.rc3 ?? 0.0];
  const zAxis = [0.0, row.zs1 ?? 0.0, row.zs2 ?? 0.0, row.zs3 ?? 0.0];
  const phiEdge = Math.PI * boundary.rEval * boundary.rEval;

  const lines = [
    `! VMEX / VMEC input generated from XGStels configuration #${row.id}`,
    `! Near-axis boundary evaluated at r = ${boundary.rEval.toPrecision(5)} m (r_singularity = ${row.r_singularity.toPrecision(5)} m)`,
    `&INDATA`,
    `  NFP = ${boundary.nfp}`,
    `  LASYM = F`,
    `  MPOL = ${boundary.mpol + 1}`,
    `  NTOR = ${boundary.ntor}`,
    `  NS_ARRAY = 16 33 65`,
    `  FTOL_ARRAY = 1.0E-09 1.0E-11 1.0E-13`,
    `  NITER_ARRAY = 2000 3000 5000`,
    `  PHIEDGE = ${phiEdge.toExponential(6)}`,
    `  GAMMA = 0.0`,
    `  RAXIS_CC = ${rAxis.map((v) => v.toExponential(6)).join(" ")}`,
    `  ZAXIS_CS = ${zAxis.map((v) => v.toExponential(6)).join(" ")}`,
  ];

  for (const mode of boundary.modes) {
    lines.push(
      `  RBC(${mode.n},${mode.m}) = ${mode.rbc.toExponential(6)}  ZBS(${mode.n},${mode.m}) = ${mode.zbs.toExponential(6)}`
    );
  }
  lines.push(`/`, ``);
  return lines.join("\n");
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

export function rowToTxt(row: CatalogRow): string {
  return (
    Object.entries(row)
      .filter(([, v]) => v !== undefined)
      .map(([k, v]) => `${k}: ${v}`)
      .join("\n") + "\n"
  );
}

export function triggerTextDownload(filename: string, content: string, mime = "text/plain"): void {
  const blob = new Blob([content], { type: `${mime},charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
