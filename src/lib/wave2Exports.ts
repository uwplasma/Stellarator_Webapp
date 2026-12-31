/**
 * Script and data exporters for NEARAX (Qsc r1/r2/r3 and smooth Qic),
 * VMEC input.*, VMEX fixed-boundary equilibrium script, MAKEGRID coils.*,
 * NEARAX + ESSOS vacuum field-jet coil optimization script, and ESSOS coil refinement script.
 */

import type { QiOmnMethod } from "./nearAxisQi";
import { formatVmecInputNamelist, type VmecBoundaryData } from "./vmecSurface";
import { formatMakegridCoilsFile, type CoilFilament, type CoilSolveResult } from "./coilSolver";
import { COIL_TERMS, isCoilLimit } from "./coilObjectives";
import { defaultCoilObjectives, getRecommendedCoilDefaults, type FieldJetCoilResult } from "./fieldJetCoilSolver";

export interface NearaxDatabaseEntry {
  slug: string;
  name: string;
  family: "QA" | "QH" | "QI";
  symmetryLabel: string;
  mode: "qs" | "qi";
  order: "r1" | "r2" | "r3";
  nfp: number;
  reference: string;
  summary: string;
  inputs: {
    nfp: number;
    rc: number[];
    zs: number[];
    etabar?: number;
    B0?: number;
    I2?: number;
    p2?: number;
    B2c?: number;
    B2s?: number;
    sigma0?: number;
    B0_vals?: number[];
    d_over_curvature?: number;
    d_svals?: number[];
    omn_method?: QiOmnMethod;
    k_buffer?: number;
    p_buffer?: number;
    delta?: number;
    inflection_modes?: [number, number];
    order: "r1" | "r2" | "r3";
    nphi: number;
  };
  metrics: {
    iota: number;
    iotaN: number;
    helicity: number;
    G0?: number;
    axis_length: number;
    min_R0: number;
    max_elongation: number;
    mean_elongation: number;
    min_L_grad_B: number;
    d2_volume_d_psi2: number | null;
    magnetic_well_status: string;
    DWell_times_r2: number | null;
    DMerc_times_r2: number | null;
    r_singularity: number | null;
    B20_variation: number | null;
    L_grad_grad_B: number | null;
    eval_radius: number;
  };
  vmec_boundary: VmecBoundaryData;
  boozer_b: {
    nPhi: number;
    nTheta: number;
    bMin: number;
    bMax: number;
    values: number[];
  };
}

export interface NearaxScriptSpec {
  title: string;
  slug: string;
  mode: "qs" | "qi";
  order: "r1" | "r2" | "r3";
  nfp: number;
  rc: number[];
  zs: number[];
  evalRadius: number;
  nphi?: number;
  etabar?: number;
  B0?: number;
  I2?: number;
  p2?: number;
  B2c?: number;
  B2s?: number;
  sigma0?: number;
  B0_vals?: number[];
  d_over_curvature?: number;
  d_svals?: number[];
  omn_method?: QiOmnMethod;
  k_buffer?: number;
  p_buffer?: number;
  delta?: number;
  /** Boundary for the B.n term of the coil script. Left out if it is not a valid surface. */
  plasmaBoundary?: VmecBoundaryData;
  /** Checked VMEC Fourier cutoffs matching boundary validation. */
  vmecMpol?: number;
  vmecNtor?: number;
}

/** Restrict file/path slug segments to safe ASCII characters (prevents path traversal & injection). */
export function sanitizeExportSlug(raw: string, fallback = "stellarator"): string {
  const cleaned = String(raw ?? "")
    .replace(/[^a-zA-Z0-9._-]+/g, "_")
    .replace(/^[._-]+|[._-]+$/g, "")
    .slice(0, 64);
  return cleaned || fallback;
}

/** Strip newlines, control chars, and triple-quote sequences from docstrings/headers. */
export function sanitizeDocText(raw: string, fallback = "UWPlasma Stellarator"): string {
  const cleaned = String(raw ?? "")
    .replace(/[\r\n\t]+/g, " ")
    .replace(/[\x00-\x1f\x7f]/g, "")
    .replace(/"""/g, "'''")
    .trim()
    .slice(0, 120);
  return cleaned || fallback;
}

/** Safely quote a single-line Python string literal. */
function pyStr(raw: string): string {
  return JSON.stringify(sanitizeDocText(raw, ""));
}

function fmtArr(arr: number[]): string {
  return `[${arr.map((v) => Number(v).toPrecision(10)).join(", ")}]`;
}

/** Generate a runnable flat NEARAX Python script for Qsc (r1/r2/r3) or smooth Qic. */
export function buildNearaxWave2Script(spec: NearaxScriptSpec): string {
  const isJorgeQi = spec.slug === "qi-nfp1-jorge-sf" || spec.slug === "qi-nfp1-jorge-nzs";
  const isQhNfp5 = spec.slug === "qh-nfp5-r2";
  const mpolUse = isJorgeQi || isQhNfp5 ? 12 : Math.max(spec.vmecMpol ?? 12, spec.mode === "qi" ? 12 : 8);
  const ntorUse = isJorgeQi ? 60 : isQhNfp5 ? 30 : Math.max(spec.vmecNtor ?? 30, spec.mode === "qi" ? 30 : 12);
  const nthetaUse = Math.max(36, 2 * (mpolUse + 1));
  const nphi = isJorgeQi ? Math.max(spec.nphi ?? 151, 151) : (spec.nphi ?? 99);
  const effectiveRadius = isQhNfp5 ? Math.min(spec.evalRadius, 0.04) : spec.evalRadius;
  const rEval = effectiveRadius.toPrecision(5);
  const radiusNote = isQhNfp5
    ? "# Uses r = 0.04 m (MPOL=12, NTOR=30) for a < 2% VMEC boundary (r = 0.06 m boundary in the database has 37.5% fit error)\n"
    : "";

  const guardBlock = `export = nax.to_vmec(
    solution,
    VMEC_OUTPUT,
    r=RADIUS,
    ntheta=NTHETA,
    mpol=MPOL,
    ntor=NTOR,
    ntor_max=NTOR,
    newton_iterations=8,
)
b = export.boundary
ntheta_b, nphi_b = b.R.shape
theta_b = np.linspace(0.0, 2.0 * np.pi, ntheta_b, endpoint=False)
phi_b = np.linspace(0.0, 2.0 * np.pi / ${spec.nfp}, nphi_b, endpoint=False)
m_arr = np.arange(b.mpol + 1)
n_arr = np.arange(-b.ntor, b.ntor + 1)
c_r = np.asarray(b.RBC) - 1j * np.asarray(b.RBS)
c_z = np.asarray(b.ZBC) - 1j * np.asarray(b.ZBS)
e_t = np.exp(1j * theta_b[:, None] * m_arr[None, :])
e_p = np.exp(-1j * (n_arr[:, None] * ${spec.nfp}) * phi_b[None, :])
R_fit = np.real(e_t @ (c_r.T @ e_p))
Z_fit = np.real(e_t @ (c_z.T @ e_p))
max_pt_err = float(np.max(np.hypot(R_fit - np.asarray(b.R), Z_fit - np.asarray(b.Z))))
rel_err = max_pt_err / RADIUS
print(f"Written VMEC boundary pointwise error: {100.0 * rel_err:.3f}% of r ({1000.0 * max_pt_err:.3f} mm)")
if (not bool(b.toroidal_angle_converged)) or (not math.isfinite(rel_err)) or rel_err > MAX_BOUNDARY_REL_ERROR:
    raise RuntimeError(
        f"Written VMEC boundary error {100.0 * rel_err:.2f}% exceeds 2% limit at r={RADIUS} "
        f"(mpol={MPOL}, ntor={NTOR}). Reduce RADIUS or increase MPOL/NTOR."
    )
print("Wrote VMEC boundary:", export.path)`;

  if (spec.mode === "qi") {
    const b0 = spec.B0_vals ?? [1.0, 0.12];
    const dBar = spec.d_over_curvature ?? 0.6;
    const dSin = spec.d_svals ?? [0.0];
    const method = spec.omn_method ?? "simple-fourier";
    const kBuf = spec.k_buffer ?? 4;
    const pBuf = spec.p_buffer ?? kBuf + 1;
    const delta = spec.delta ?? (0.2 * Math.PI) / spec.nfp;
    const methodExtra =
      method === "buffer"
        ? `    delta=${delta.toPrecision(8)},\n`
        : method === "non-zone-smoother"
          ? `    k_buffer=${kBuf},\n    p_buffer=${pBuf},\n`
          : `    k_buffer=${kBuf},\n`;

    return `#!/usr/bin/env python3
"""Reproduce ${sanitizeDocText(spec.title)} with NEARAX Qic (CPU float64).

Install NEARAX:
    pip install git+https://github.com/uwplasma/NEARAX.git
"""

import math
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "1"

import jax
import numpy as np
import nearax as nax

jax.config.update("jax_enable_x64", True)

RADIUS = ${rEval}
MPOL, NTOR = ${mpolUse}, ${ntorUse}
NTHETA = ${nthetaUse}
MAX_BOUNDARY_REL_ERROR = 0.02
VMEC_OUTPUT = Path("input.${sanitizeExportSlug(spec.slug)}")

solution = nax.Qic(
    nfp=${spec.nfp},
    rc=${fmtArr(spec.rc)},
    zs=${fmtArr(spec.zs)},
    B0_vals=${fmtArr(b0)},
    d_over_curvature=${dBar.toPrecision(10)},
    d_svals=${fmtArr(dSin)},
    omn_method="${method}",
${methodExtra}    sigma0=${(spec.sigma0 ?? 0.0).toPrecision(8)},
    I2=${(spec.I2 ?? 0.0).toPrecision(8)},
    nphi=${nphi},
)

print("Configuration:", ${pyStr(spec.title)})
print("iota:", float(solution.iota))
print("helicity:", int(solution.helicity))
print("axis_length [m]:", float(solution.axis_length))
print("max_elongation:", float(np.max(solution.elongation)))
print("min_L_grad_B [m]:", float(np.min(solution.L_grad_B)))

${guardBlock}
`;
  }

  return `#!/usr/bin/env python3
"""Reproduce ${sanitizeDocText(spec.title)} with NEARAX Qsc (CPU float64).

Install NEARAX:
    pip install git+https://github.com/uwplasma/NEARAX.git
"""

import math
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "1"

import jax
import numpy as np
import nearax as nax

jax.config.update("jax_enable_x64", True)

${radiusNote}RADIUS = ${rEval}
MPOL, NTOR = ${mpolUse}, ${ntorUse}
NTHETA = ${nthetaUse}
MAX_BOUNDARY_REL_ERROR = 0.02
VMEC_OUTPUT = Path("input.${sanitizeExportSlug(spec.slug)}")

solution = nax.Qsc(
    nfp=${spec.nfp},
    rc=${fmtArr(spec.rc)},
    zs=${fmtArr(spec.zs)},
    etabar=${(spec.etabar ?? 1.0).toPrecision(10)},
    B0=${(spec.B0 ?? 1.0).toPrecision(10)},
    I2=${(spec.I2 ?? 0.0).toPrecision(10)},
    p2=${(spec.p2 ?? 0.0).toPrecision(10)},
    B2c=${(spec.B2c ?? 0.0).toPrecision(10)},
    B2s=${(spec.B2s ?? 0.0).toPrecision(10)},
    sigma0=${(spec.sigma0 ?? 0.0).toPrecision(10)},
    order="${spec.order}",
    nphi=${nphi},
)

print("Configuration:", ${pyStr(spec.title)})
print("iota:", float(solution.iota))
print("helicity:", int(solution.helicity))
print("axis_length [m]:", float(solution.axis_length))
print("max_elongation:", float(np.max(solution.elongation)))
print("min_L_grad_B [m]:", float(np.min(solution.L_grad_B)))
if solution.order in ("r2", "r3"):
    print("r_singularity [m]:", float(solution.r_singularity))
    print("d2V/dpsi2:", float(solution.d2_volume_d_psi2))
    print("DMerc * r^2:", float(solution.DMerc_times_r2))
    print("B20_variation [T/m^2]:", float(solution.B20_variation))

${guardBlock}
`;
}

function safeQiOmnMethod(method?: QiOmnMethod): QiOmnMethod {
  if (method === "buffer" || method === "non-zone-smoother" || method === "simple-fourier") {
    return method;
  }
  if (method === undefined) return "simple-fourier";
  throw new Error(`Unsupported QI omn_method: ${String(method)}`);
}

function safeOrder(order: NearaxScriptSpec["order"]): "r1" | "r2" | "r3" {
  if (order === "r1" || order === "r2" || order === "r3") return order;
  throw new Error(`Unsupported near-axis order: ${String(order)}`);
}

function formatQiOmnKwargs(spec: NearaxScriptSpec): string {
  const method = safeQiOmnMethod(spec.omn_method);
  const kBuf = spec.k_buffer ?? 4;
  const pBuf = spec.p_buffer ?? kBuf + 1;
  const delta = spec.delta ?? (0.2 * Math.PI) / spec.nfp;
  if (method === "buffer") {
    return `    omn_method="buffer",
    delta=${delta.toPrecision(8)},`;
  }
  if (method === "non-zone-smoother") {
    return `    omn_method="non-zone-smoother",
    k_buffer=${kBuf},
    p_buffer=${pBuf},`;
  }
  return `    omn_method="simple-fourier",
    k_buffer=${kBuf},`;
}

/** Generate a runnable VMEX fixed-boundary equilibrium solve script using the configuration order and checked modes. */
export function buildVmexPythonScript(spec: NearaxScriptSpec): string {
  if (spec.mode === "qs") {
    if (Math.abs(spec.sigma0 ?? 0.0) > 1e-12) {
      throw new Error("Non-zero sigma0 breaks stellarator symmetry and is not supported by VMEX export.");
    }
    if (Math.abs(spec.B2s ?? 0.0) > 1e-12) {
      throw new Error("Non-zero B2s breaks stellarator symmetry and is not supported by VMEX export.");
    }
  }
  const rEval = spec.evalRadius.toPrecision(5);
  const nphi = spec.nphi ?? (spec.mode === "qi" ? 99 : 71);
  const vmexOrder = spec.mode === "qi" ? "r1" : spec.order;
  const mpolUse = spec.vmecMpol ?? 12;
  const ntorUse = spec.vmecNtor ?? 30;
  const nthetaUse = Math.max(36, 2 * (mpolUse + 1));

  const nearaxBlock =
    spec.mode === "qi"
      ? `solution = nax.Qic(
    nfp=${spec.nfp},
    rc=${fmtArr(spec.rc)},
    zs=${fmtArr(spec.zs)},
    B0_vals=${fmtArr(spec.B0_vals ?? [1.0, 0.12])},
    d_over_curvature=${(spec.d_over_curvature ?? 0.6).toPrecision(10)},
    d_svals=${fmtArr(spec.d_svals ?? [0.0])},
${formatQiOmnKwargs(spec)}
    sigma0=${(spec.sigma0 ?? 0.0).toPrecision(8)},
    I2=${(spec.I2 ?? 0.0).toPrecision(8)},
    nphi=${nphi},
)`
      : `solution = nax.Qsc(
    nfp=${spec.nfp},
    rc=${fmtArr(spec.rc)},
    zs=${fmtArr(spec.zs)},
    etabar=${(spec.etabar ?? 1.0).toPrecision(10)},
    B0=${(spec.B0 ?? 1.0).toPrecision(10)},
    I2=${(spec.I2 ?? 0.0).toPrecision(10)},
    p2=${(spec.p2 ?? 0.0).toPrecision(10)},
    B2c=${(spec.B2c ?? 0.0).toPrecision(10)},
    B2s=${(spec.B2s ?? 0.0).toPrecision(10)},
    sigma0=${(spec.sigma0 ?? 0.0).toPrecision(10)},
    order="${vmexOrder}",
    nphi=${nphi},
)`;

  return `#!/usr/bin/env python3
"""Solve a fixed-boundary 3D MHD equilibrium in VMEX from ${sanitizeDocText(spec.title)}.

Uses NEARAX order="${vmexOrder}" boundary initialization and VMEX fixed-boundary equilibrium solve.
Note: VMEC/VMEX iotaf uses the opposite sign convention to NEARAX iota.

Install NEARAX and VMEX:
    pip install git+https://github.com/uwplasma/NEARAX.git
    pip install git+https://github.com/uwplasma/VMEX.git
"""

import math
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "1"

import jax
import numpy as np
import nearax as nax
import vmex

jax.config.update("jax_enable_x64", True)

RADIUS = ${rEval}
MPOL, NTOR = ${mpolUse}, ${ntorUse}
NTHETA = ${nthetaUse}
MAX_BOUNDARY_REL_ERROR = 0.02
NS = 25
FTOL = 1.0e-12
MAX_ITERATIONS = 4000
INPUT_PATH = Path("input.${sanitizeExportSlug(spec.slug)}")

print("1. Constructing near-axis equilibrium with NEARAX (order=${vmexOrder})...")
${nearaxBlock}

print("2. Writing VMEC fixed-boundary deck:", INPUT_PATH)
export = nax.to_vmec(
    solution,
    INPUT_PATH,
    r=RADIUS,
    ntheta=NTHETA,
    mpol=MPOL,
    ntor=NTOR,
    ntor_max=NTOR,
    newton_iterations=8,
    parameters={"ns_array": (NS,), "ftol_array": (FTOL,), "niter_array": (MAX_ITERATIONS,)},
)

print("3. Verifying written VMEC boundary accuracy (< 2% of r, pointwise)...")
b = export.boundary
ntheta_b, nphi_b = b.R.shape
theta_b = np.linspace(0.0, 2.0 * np.pi, ntheta_b, endpoint=False)
phi_b = np.linspace(0.0, 2.0 * np.pi / ${spec.nfp}, nphi_b, endpoint=False)
m_arr = np.arange(b.mpol + 1)
n_arr = np.arange(-b.ntor, b.ntor + 1)
c_r = np.asarray(b.RBC) - 1j * np.asarray(b.RBS)
c_z = np.asarray(b.ZBC) - 1j * np.asarray(b.ZBS)
e_t = np.exp(1j * theta_b[:, None] * m_arr[None, :])
e_p = np.exp(-1j * (n_arr[:, None] * ${spec.nfp}) * phi_b[None, :])
R_fit = np.real(e_t @ (c_r.T @ e_p))
Z_fit = np.real(e_t @ (c_z.T @ e_p))
max_pt_err = float(np.max(np.hypot(R_fit - np.asarray(b.R), Z_fit - np.asarray(b.Z))))
rel_err = max_pt_err / RADIUS
print(f"Written VMEC boundary pointwise error: {100.0 * rel_err:.3f}% of r ({1000.0 * max_pt_err:.3f} mm)")
if (not bool(b.toroidal_angle_converged)) or (not math.isfinite(rel_err)) or rel_err > MAX_BOUNDARY_REL_ERROR:
    raise RuntimeError(
        f"Written VMEC boundary error {100.0 * rel_err:.2f}% exceeds 2% limit at r={RADIUS} "
        f"(mpol={MPOL}, ntor={NTOR}). Reduce RADIUS or increase MPOL/NTOR."
    )

print("4. Solving fixed-boundary 3D MHD equilibrium with VMEX...")
vmec_input = vmex.VmecInput.from_file(export.path)
eq = vmex.solve(vmec_input)
wout = vmex.wout_from_result(vmec_input, eq)
print("VMEX converged:", bool(eq.converged))
print("VMEX force residual:", float(eq.fsqr + eq.fsqz + eq.fsql))
print("VMEX edge iotaf (VMEC sign, opposite to NEARAX iota):", float(eq.iotaf[-1]))
print("Aspect ratio:", float(wout.aspect))
print("Plasma volume [m^3]:", float(wout.volume_p))
`;
}

/** Generate a runnable NEARAX + ESSOS field-jet modular coil optimization script. */
export function buildNearaxEssosFieldJetScript(
  spec: NearaxScriptSpec,
  result?: FieldJetCoilResult | null
): string {
  const defs = getRecommendedCoilDefaults(spec.nfp, 0.8, spec.evalRadius);
  const nfp = result ? result.nfp : spec.nfp;
  const nHp = result ? result.coilsPerHalfPeriod : defs.coilsPerHalfPeriod;
  const totalCoils = result ? result.totalCoils : 2 * nfp * nHp;
  const order = result ? result.fourierOrder : defs.fourierOrder;
  const coilRadiusNum = result ? result.coilRadius : defs.coilRadius;
  const rad = coilRadiusNum.toFixed(3);
  const boundary = spec.plasmaBoundary;
  const objectives =
    result?.objectives ??
    defaultCoilObjectives({
      ...defs,
      target: {
        nfp,
        B0: spec.B0 ?? 1.0,
        axisLength: 2.0 * Math.PI * spec.rc[0],
        plasmaRadius: spec.evalRadius,
        plasmaBoundary: boundary,
      },
    });
  const kMax = objectives.curvature.limit.toFixed(2);
  const method = result?.method ?? "weighted";
  // The coils make the whole field only in vacuum, and only a second-order design has second derivatives
  const hasSecond = spec.mode !== "qi" && safeOrder(spec.order) !== "r1" && !spec.I2 && !spec.p2;
  const termLines = COIL_TERMS.filter(({ id }) => objectives[id].on && objectives[id].weight > 0)
    .filter(({ id }) => id !== "normalField" || boundary)
    .filter(({ id }) => id !== "axisSecond" || hasSecond)
    .map(({ id, label, kind }) => {
      const { weight, limit } = objectives[id];
      const isLimit = kind === "limit" || isCoilLimit(id, objectives[id], method);
      return `    "${id}": (${Number(weight.toPrecision(6))}, ${isLimit ? Number(limit.toPrecision(6)) : "None"}),  # ${label.replace("·", ".")}`;
    })
    .join("\n");
  const i2Val = spec.I2 ?? 0.0;
  const p2Val = spec.p2 ?? 0.0;
  const checkedOrder = safeOrder(spec.order);

  const nearaxCall =
    spec.mode === "qi"
      ? `nearax_sol = nax.Qic(
    nfp=NFP,
    rc=${fmtArr(spec.rc)},
    zs=${fmtArr(spec.zs)},
    B0_vals=${fmtArr(spec.B0_vals ?? [1.0, 0.12])},
    d_over_curvature=${(spec.d_over_curvature ?? 0.6).toPrecision(10)},
    d_svals=${fmtArr(spec.d_svals ?? [0.0])},
${formatQiOmnKwargs(spec)}
    sigma0=${(spec.sigma0 ?? 0.0).toPrecision(8)},
    I2=I2_VAL,
    nphi=71,
)`
      : `nearax_sol = nax.Qsc(
    nfp=NFP,
    rc=${fmtArr(spec.rc)},
    zs=${fmtArr(spec.zs)},
    etabar=${(spec.etabar ?? 1.0).toPrecision(10)},
    B0=${(spec.B0 ?? 1.0).toPrecision(10)},
    I2=I2_VAL,
    p2=${p2Val.toPrecision(10)},
    B2c=${(spec.B2c ?? 0.0).toPrecision(10)},
    B2s=${(spec.B2s ?? 0.0).toPrecision(10)},
    sigma0=${(spec.sigma0 ?? 0.0).toPrecision(10)},
    order="${checkedOrder}",
    nphi=71,
)`;

  const safeSlug = sanitizeExportSlug(spec.slug);
  const safeTitle = sanitizeDocText(spec.title);
  const vacNote =
    Math.abs(i2Val) > 1e-10 || Math.abs(p2Val) > 1e-10
      ? "\nNote: Solves NEARAX with the real equilibrium I2 and p2, then symmetrizes grad_B_axis when I2 != 0\n" +
        "as a curl-free local vacuum approximation matching the browser solver (not a full subtraction of 3D plasma fields)."
      : "";
  const browserSummaryBlock = result
    ? `Browser Near-Axis Filament L-BFGS result:
  On-axis |B| error: ${(100 * result.initialBRelError).toFixed(2)}% -> ${(100 * result.finalBRelError).toFixed(2)}%
  On-axis grad B error: ${(100 * result.initialGradBRelError).toFixed(1)}% -> ${(100 * result.finalGradBRelError).toFixed(1)}%
  Max curvature: ${result.maxCurvature.toFixed(2)} m^-1 (target ${kMax} m^-1)`
    : "Standalone ESSOS script (no browser coil preview was run; starts from circular coils unless INITIAL_COILS_JSON is present).";

  // Boundary as the arrays [n + ntor, m] of ESSOS, and the points that the coils must stay away from
  const table = (column: number): string => {
    if (!boundary) return "";
    const rows = Array.from({ length: 2 * boundary.ntor + 1 }, () => new Array<number>(boundary.mpol + 1).fill(0));
    for (const mode of boundary.modes) rows[mode[1] + boundary.ntor][mode[0]] = mode[column] ?? 0;
    return rows.map((row) => `    [${row.map((v) => Number(v.toPrecision(10))).join(", ")}],`).join("\n");
  };
  const more = boundary?.lasym ? ", rbs=RBS, zbc=ZBC" : "";
  const surfaceBlock = boundary
    ? `
# Plasma surface: RBC and ZBS with rows n = -${boundary.ntor}..${boundary.ntor} and columns m = 0..${boundary.mpol}
RBC = np.array([
${table(2)}
])
ZBS = np.array([
${table(3)}
])${
        boundary.lasym ? `\nRBS = np.array([\n${table(4)}\n])\nZBC = np.array([\n${table(5)}\n])` : ""
      }
surface = surfacerzfourier_from_boundary(RBC, ZBS, NFP, ntheta=34, nphi=32, range_torus="${boundary.lasym ? "full torus" : "half period"}"${more})
KEEP_OUT_GROUP = 34
keep_out = surfacerzfourier_from_boundary(RBC, ZBS, NFP, ntheta=34, nphi=${16 * nHp} * NFP${more}).gamma.reshape(-1, 3)
keep_out_offset = 0.0
`
    : `
surface = None
KEEP_OUT_GROUP = len(axis_pts) / 18
keep_out = jnp.concatenate([
    axis_pts @ jnp.array([[jnp.cos(a), jnp.sin(a), 0.0], [-jnp.sin(a), jnp.cos(a), 0.0], [0.0, 0.0, 1.0]])
    for a in 2.0 * jnp.pi * jnp.arange(NFP) / NFP
])
keep_out_offset = PLASMA_RADIUS_M
`;

  return `#!/usr/bin/env python3
"""Optimize near-axis modular filament coils against NEARAX (B_0, grad B_0) in ESSOS.

Configuration: ${safeTitle} (nfp = ${nfp}, ${totalCoils} modular coils, order = ${order})${vacNote}
${browserSummaryBlock}

Install NEARAX and ESSOS:
    pip install git+https://github.com/uwplasma/NEARAX.git git+https://github.com/uwplasma/ESSOS.git
"""

import math
import os
from pathlib import Path
from time import perf_counter

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "1"
os.environ["ESSOS_CPU_DEVICES"] = "1"

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

import nearax as nax
from essos.coils import Coils, CreateEquallySpacedCurves
from essos.fields import BiotSavart
from essos.objective_functions import coil_force_density, coil_separation
from essos.surfaces import BdotN, surfacerzfourier_from_boundary

jax.config.update("jax_enable_x64", True)

NFP = ${nfp}
N_COILS = ${nHp}
FOURIER_ORDER = ${order}
COIL_RADIUS_M = ${rad}
# Terms used on the page: name: (weight, limit). Lengths in m, curvature in 1/m, force in N/m, B.n/B as a fraction.
TERMS = {
${termLines}
}
METHOD = "${method}"  # "weighted": one weighted sum. "augmented": limits are met by an augmented Lagrangian.
PLASMA_RADIUS_M = ${spec.evalRadius.toPrecision(6)}
MAX_EVALUATIONS = 250
I2_VAL = ${i2Val.toPrecision(10)}
INITIAL_COILS_JSON = Path("essos_coils_${safeSlug}.json")
OUTPUT_COILS_JSON = Path("essos_coils_${safeSlug}_refined.json")


def validate_loaded_coils(coils, expected_nfp: int, expected_n_coils: int, expected_order: int) -> None:
    """Verify loaded coil geometry metadata and finite arrays before optimization."""
    if int(coils.nfp) != expected_nfp:
        raise ValueError(f"Loaded coils nfp={coils.nfp} does not match expected nfp={expected_nfp}")
    if not bool(coils.stellsym):
        raise ValueError("Loaded coils must have stellsym=True for this stellarator-symmetric script")
    if int(coils.order) != expected_order:
        raise ValueError(f"Loaded coils order={coils.order} does not match expected order={expected_order}")
    dofs_curves = np.asarray(coils.dofs_curves, dtype=float)
    expected_shape = (expected_n_coils, 3, 2 * expected_order + 1)
    if dofs_curves.shape != expected_shape:
        raise ValueError(f"Loaded coils dofs_curves shape {dofs_curves.shape} != expected {expected_shape}")
    expected_total = 2 * expected_nfp * expected_n_coils
    if len(coils) != expected_total:
        raise ValueError(f"Loaded coil count {len(coils)} does not match expected {expected_total}")
    for name, arr in (
        ("dofs", coils.dofs),
        ("dofs_curves", dofs_curves),
        ("currents", coils.currents),
        ("gamma", coils.gamma),
    ):
        if not bool(np.all(np.isfinite(np.asarray(arr, dtype=float)))):
            raise ValueError(f"Loaded coils contain non-finite values in {name}")


print("1. Computing NEARAX on-axis magnetic field and gradient (B_axis, grad_B_axis)...")
${nearaxCall}

phi = np.asarray(nearax_sol.phi)
R0 = np.asarray(nearax_sol.R0)
Z0 = np.asarray(nearax_sol.Z0)
axis_pts = jnp.asarray(np.column_stack((R0 * np.cos(phi), R0 * np.sin(phi), Z0)))
B_target = jnp.asarray(nearax_sol.B_axis)
gradB_raw = jnp.asarray(nearax_sol.grad_B_axis)
if abs(I2_VAL) > 1e-10:
    # External modular coils generate a curl-free vacuum field (curl B = 0 => symmetric grad B).
    # Symmetrizing grad_B_axis matches the browser field-jet solver target: it is a curl-free
    # local vacuum approximation around the magnetic axis, NOT a full subtraction of 3D plasma fields.
    gradB_target = 0.5 * (gradB_raw + jnp.swapaxes(gradB_raw, -1, -2))
    print(
        f"Note: Finite on-axis plasma current (I2={I2_VAL:g} T/m); symmetrizing grad_B_axis "
        "as a curl-free local vacuum approximation (not a full subtraction of plasma fields)."
    )
else:
    gradB_target = gradB_raw
B_norm2 = jnp.sum(B_target ** 2)
gradB_norm2 = jnp.sum(gradB_target ** 2)
B0_REF = float(jnp.linalg.norm(B_target[0]))
if "axisSecond" in TERMS:
    # Second derivatives along the normal, for the normal and binormal components of the field
    normals = nearax_sol.geometry.normal_cartesian
    across = jnp.stack([normals, nearax_sol.geometry.binormal_cartesian], axis=1)
    second_target = jnp.einsum("pai,pijk,pj,pk->pa", across, nax.total_field_jet(nearax_sol).hessian, normals, normals)
${surfaceBlock}
if INITIAL_COILS_JSON.exists():
    print("2. Continuing from exported browser coils (input file will be preserved):", INITIAL_COILS_JSON)
    init_coils = Coils.from_json(str(INITIAL_COILS_JSON))
    validate_loaded_coils(init_coils, NFP, N_COILS, FOURIER_ORDER)
else:
    print("2. Starting a fresh circular coil fit around the magnetic axis...")
    mu0 = 4.0e-7 * np.pi
    B0_mean = float(np.mean(np.linalg.norm(np.asarray(B_target), axis=-1)))
    I_coil = B0_mean * float(nearax_sol.axis_length) / (mu0 * 2 * NFP * N_COILS)
    curves = CreateEquallySpacedCurves(
        n_curves=N_COILS,
        order=FOURIER_ORDER,
        R=float(np.mean(R0)),
        r=COIL_RADIUS_M,
        n_segments=64,
        nfp=NFP,
        stellsym=True,
    )
    init_coils = Coils(curves=curves, currents=jnp.full((N_COILS,), I_coil))


def axis_errors(coils):
    """Squared relative errors of the field and of its gradient on the axis."""
    bs = BiotSavart(coils)
    err_B = jnp.sum((jax.vmap(bs.B)(axis_pts) - B_target) ** 2) / B_norm2
    err_gradB = jnp.sum((jax.vmap(bs.dB_by_dX)(axis_pts) - gradB_target) ** 2) / gradB_norm2
    return err_B, err_gradB


def axis_second_error(coils):
    """Squared relative error of the second derivatives of the field along the normal of the axis."""
    gradient = BiotSavart(coils).dB_by_dX

    def at_point(x, n, frame):
        return frame @ jax.jvp(gradient, (x,), (n,))[1] @ n

    return jnp.sum((jax.vmap(at_point)(axis_pts, normals, across) - second_target) ** 2) / jnp.sum(second_target ** 2)


def normal_field(coils):
    """Mean of (B.n)^2 / B0^2 and of |B.n| / B0 over the plasma surface."""
    bn = BdotN(surface, BiotSavart(coils)) / B0_REF
    area = surface.area_element
    return jnp.sum(bn ** 2 * area) / jnp.sum(area), jnp.sum(jnp.abs(bn) * area) / jnp.sum(area)


def violation(name, limit, coils):
    """How far a limit is broken at each coil or point (c <= 0 is fine), and the factor of the sum over them."""
    n = coils.gamma.shape[1]
    if name == "normalField":
        return normal_field(coils)[0] / (limit * BN_RMS_TO_MEAN) ** 2 - 1.0, 1.0
    if name == "length":
        return coils.length[:N_COILS] / limit - 1.0, 1.0 / N_COILS
    if name == "curvature":
        return coils.curvature[:N_COILS] / limit - 1.0, 1.0 / (N_COILS * n)
    if name == "meanSquaredCurvature":
        speed = jnp.linalg.norm(coils.gamma_dash[:N_COILS], axis=-1)
        mean = jnp.mean(coils.curvature[:N_COILS] ** 2 * speed, axis=1) / jnp.mean(speed, axis=1)
        return mean / limit - 1.0, 1.0 / N_COILS
    if name == "coilDistance":
        others = np.array([[j for j in range(len(coils)) if j != i] for i in range(N_COILS)])
        gap = coils.gamma[:N_COILS, None, :, None] - coils.gamma[others][:, :, None]
        return 1.0 - jnp.linalg.norm(gap, axis=-1) / limit, 1.0 / n ** 2
    if name == "plasmaDistance":
        gap = jnp.linalg.norm(coils.gamma[:N_COILS, :, None] - keep_out[None, None], axis=-1) - keep_out_offset
        return 1.0 - gap / limit, 1.0 / (n * KEEP_OUT_GROUP)
    if name == "force":
        return jnp.linalg.norm(coil_force_density(coils), axis=-1) / limit - 1.0, 1.0 / (N_COILS * n)
    raise ValueError(name)


FIELD_TERMS = ("normalField", "axisField", "axisGradient", "axisSecond")
LIMITS = [name for name, (_, limit) in TERMS.items() if limit is not None]
# Ampere's law fixes the current when the field on the axis is not a target or B.n/B is a limit
FREE_CURRENT = "normalField" not in LIMITS and ("axisField" in TERMS or "axisGradient" in TERMS)
BN_RMS_TO_MEAN = 1.0
if "normalField" in LIMITS:
    mean_square, mean = normal_field(init_coils)
    BN_RMS_TO_MEAN = float(jnp.sqrt(mean_square) / mean)


def term_values(coils, weights, shifts):
    """Every term times its weight. With all shifts zero this is what the page minimizes."""
    values = {}
    if "axisField" in TERMS or "axisGradient" in TERMS:
        for name, value in zip(("axisField", "axisGradient"), axis_errors(coils)):
            if name in TERMS:
                values[name] = weights[name] * value
    if "axisSecond" in TERMS:
        values["axisSecond"] = weights["axisSecond"] * axis_second_error(coils)
    if "normalField" in TERMS and "normalField" not in LIMITS:
        values["normalField"] = weights["normalField"] * normal_field(coils)[0]
    for name in LIMITS:
        c, share = violation(name, TERMS[name][1], coils)
        values[name] = weights[name] * share * jnp.sum(jnp.maximum(0.0, c + shifts[name]) ** 2)
    return values


def loss(flat_dofs, weights, shifts):
    if not FREE_CURRENT:
        flat_dofs = flat_dofs.at[-N_COILS:].set(jax.lax.stop_gradient(flat_dofs[-N_COILS:]))
    return sum(term_values(init_coils.with_dofs(flat_dofs), weights, shifts).values())


def verify_optimization_result(
    res,
    init_loss: float,
    max_evaluations: int,
    output_path: Path,
    input_path: Path,
    is_round: bool = False,
) -> np.ndarray:
    """Verify finiteness, strict loss improvement, and clean convergence or true evaluation-budget exhaustion."""
    x_opt = np.asarray(res.x, dtype=float)
    final_loss = float(res.fun)
    if (not math.isfinite(init_loss)) or (not math.isfinite(final_loss)) or (not bool(np.all(np.isfinite(x_opt)))):
        raise RuntimeError(
            f"Coil optimization produced non-finite values (init={init_loss}, final={final_loss}, "
            f"message={res.message!r}); refusing to write {output_path} and preserving {input_path}."
        )
    if not (final_loss < init_loss):
        raise RuntimeError(
            f"Coil optimization did not strictly improve loss ({init_loss:.3e} -> {final_loss:.3e}, "
            f"success={bool(res.success)}, message={res.message!r}); refusing to write {output_path} and preserving {input_path}."
        )
    if not bool(res.success):
        msg_upper = str(res.message).upper()
        status_code = getattr(res, "status", None)
        nfev = int(getattr(res, "nfev", 0))
        is_eval_budget_stop = (
            status_code == 1
            and nfev >= max_evaluations
            and (
                "TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT" in msg_upper
                or ("EVALUATION" in msg_upper and "LIMIT" in msg_upper)
            )
        )
        if not is_eval_budget_stop:
            raise RuntimeError(
                f"Coil optimization terminated abnormally (status={status_code}, nfev={nfev}, "
                f"message={res.message!r}); refusing to write {output_path} and preserving {input_path}."
            )
        if is_round:
            return x_opt
        print(
            f"Note: L-BFGS-B stopped at the {max_evaluations}-evaluation budget ({res.message}) "
            f"before full gradient tolerance, with strict improvement {init_loss:.3e} -> {final_loss:.3e}; "
            "saving finite refined coils."
        )
    return x_opt


def limit_violation(name, x):
    """Violation of one limit, refused if it is not a number."""
    limit = TERMS[name][1]
    c = violation(name, limit, init_coils.with_dofs(jnp.asarray(x)))[0]
    if not (math.isfinite(limit) and limit > 0 and bool(jnp.all(jnp.isfinite(c)))):
        raise RuntimeError(f"The limit {name} has no valid value, refusing to write {OUTPUT_COILS_JSON}.")
    return c


def meet_limits(x_start, rounds=12, evaluations=100):
    """Augmented Lagrangian: minimize, move each limit by the amount it is still broken, repeat."""
    x = np.asarray(x_start, dtype=float)
    weights = {name: weight for name, (weight, _) in TERMS.items()}
    if "normalField" in LIMITS:
        weights["normalField"] = 0.01
    shifts = {name: 0.0 for name in LIMITS}
    worst = {name: math.inf for name in LIMITS}
    for round_number in range(rounds):
        next_weights, next_shifts = dict(weights), dict(shifts)
        for name in LIMITS:
            c = limit_violation(name, x)
            next_shifts[name] = jnp.maximum(0.0, c + shifts[name])
            # Raise a weight only if the shift alone does not help
            if float(jnp.max(c)) > 0.005 and float(jnp.max(c)) > 0.5 * worst[name]:
                next_weights[name] *= 3.0
                next_shifts[name] = next_shifts[name] / 3.0
            worst[name] = float(jnp.max(c))
        if round_number > 1 and max(worst.values()) < 0.005:
            break
        weights, shifts = next_weights, next_shifts
        before = float(val_and_grad(x, weights, shifts)[0])
        res = minimize(val_and_grad, x, args=(weights, shifts), jac=True, method="L-BFGS-B", options={"maxfun": evaluations})
        # A round may leave the loss unchanged, but must not raise it
        before = float(np.nextafter(before, np.inf))
        x = verify_optimization_result(res, before, evaluations, OUTPUT_COILS_JSON, INITIAL_COILS_JSON, is_round=True)
    # Weights and shifts change between rounds, so compare start and end with those of the last round
    first, last = (float(val_and_grad(v, weights, shifts)[0]) for v in (np.asarray(x_start, dtype=float), x))
    if not last < first:
        raise RuntimeError(f"The coils did not improve ({first:.3e} -> {last:.3e}), refusing to write {OUTPUT_COILS_JSON}.")
    print(f"Loss with the last weights and shifts: {first:.3e} -> {last:.3e}")
    return x


t0 = perf_counter()
weights = {name: weight for name, (weight, _) in TERMS.items()}
shifts = {name: 0.0 for name in LIMITS}
val_and_grad = jax.jit(jax.value_and_grad(loss))
print("Terms at the start:", {k: float(f"{float(v):.4g}") for k, v in term_values(init_coils, weights, shifts).items()})
if METHOD == "weighted" or not LIMITS:
    init_loss = float(loss(init_coils.dofs, weights, shifts))
    res = minimize(val_and_grad, np.asarray(init_coils.dofs), args=(weights, shifts), jac=True, method="L-BFGS-B", options={"maxfun": MAX_EVALUATIONS})
    print(f"Finished in {perf_counter() - t0:.2f} s ({res.nfev} evals, converged={bool(res.success)}: {res.message}), loss {init_loss:.3e} -> {float(res.fun):.3e}")
    x_opt = verify_optimization_result(res, init_loss, MAX_EVALUATIONS, OUTPUT_COILS_JSON, INITIAL_COILS_JSON)
else:
    x_opt = meet_limits(init_coils.dofs)
    print(f"Finished in {perf_counter() - t0:.2f} s")
opt_coils = init_coils.with_dofs(x_opt)
for name in LIMITS:
    most = float(jnp.max(limit_violation(name, x_opt)))
    print(f"Limit {name}: {'met' if most < 0.01 else 'NOT met'} (limit {TERMS[name][1]:g}, broken by {100 * max(most, 0.0):.1f}%)")
if surface is not None:
    print(f"<|B.n|>/B0 on the plasma surface: {100 * float(normal_field(opt_coils)[1]):.3f}%")
validate_loaded_coils(opt_coils, NFP, N_COILS, FOURIER_ORDER)
print(f"Min coil-coil separation: {float(coil_separation(opt_coils)):.3f} m")
opt_coils.to_json(str(OUTPUT_COILS_JSON))
print("Saved refined coils to", OUTPUT_COILS_JSON)
`;
}

/** Generate a runnable ESSOS + VMEX stage-two filament coil refinement script (REGCOIL mode). */
export function buildEssosVmexCoilScript(
  title: string,
  slug: string,
  coilResult: CoilSolveResult
): string {
  const nfp = coilResult.nfp;
  const nHp = coilResult.coilsPerHalfPeriod;
  const targetDist = coilResult.coilDistance.toFixed(3);
  const maxLen = (1.15 * coilResult.meanCoilLength).toFixed(3);

  const safeSlug = sanitizeExportSlug(slug);
  const safeTitle = sanitizeDocText(title);
  return `#!/usr/bin/env python3
"""Refine browser REGCOIL modular coils in ESSOS against the fixed-boundary plasma surface.

Configuration: ${safeTitle} (nfp = ${nfp}, ${coilResult.totalCoils} modular coils)
Browser REGCOIL baseline: <|B.n|>/<|B|> = ${(100 * coilResult.baselineBnOverB).toFixed(2)}% -> ${(100 * coilResult.coilBnOverB).toFixed(2)}%
Min coil-plasma clearance: ${coilResult.minCoilPlasmaDistance.toFixed(3)} m

Prerequisites:
    1. Download input.${safeSlug} and coils.${safeSlug} from UWPlasma Stellarators.
    2. pip install git+https://github.com/uwplasma/ESSOS.git git+https://github.com/uwplasma/VMEX.git
"""

import math
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "1"
os.environ["ESSOS_CPU_DEVICES"] = "1"

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from essos.coils import Coils, Curves
from essos.fields import BiotSavart
from essos.surfaces import BdotN_over_B, SurfaceRZFourier

jax.config.update("jax_enable_x64", True)

INPUT_FILE = Path("input.${safeSlug}")
COILS_FILE = Path("coils.${safeSlug}")
NFP = ${nfp}
COILS_PER_HALF_PERIOD = ${nHp}
FOURIER_ORDER = 5
MAX_LENGTH_M = ${maxLen}
MIN_CLEARANCE_M = ${targetDist}
MAX_EVALUATIONS = 250


def load_base_coils_from_makegrid(path: Path, n_base: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Read the first n_base closed filaments from a MAKEGRID coils.* file and fit Fourier modes."""
    filaments: list[tuple[np.ndarray, float]] = []
    pts: list[list[float]] = []
    current = 0.0
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or parts[0] in ("periods", "begin", "mirror", "end"):
            continue
        x, y, z, curr = map(float, parts[:4])
        if curr == 0.0 and pts:
            filaments.append((np.asarray(pts, dtype=float), current))
            pts = []
            if len(filaments) >= n_base:
                break
        else:
            current = curr
            pts.append([x, y, z])

    dofs = np.zeros((n_base, 3, 2 * order + 1), dtype=float)
    currents = np.zeros(n_base, dtype=float)
    for i, (xyz, curr) in enumerate(filaments):
        currents[i] = curr
        n_seg = xyz.shape[0]
        t = 2.0 * np.pi * np.arange(n_seg) / n_seg
        for axis in range(3):
            dofs[i, axis, 0] = np.mean(xyz[:, axis])
            for m in range(1, order + 1):
                # ESSOS Curves convention: odd slot (2*m - 1) = sin(2*pi*m*t), even slot (2*m) = cos(2*pi*m*t)
                dofs[i, axis, 2 * m - 1] = 2.0 * np.mean(xyz[:, axis] * np.sin(m * t))
                dofs[i, axis, 2 * m] = 2.0 * np.mean(xyz[:, axis] * np.cos(m * t))
    return dofs, currents


print("1. Loading plasma boundary from", INPUT_FILE)
surface = SurfaceRZFourier.from_input_file(str(INPUT_FILE), ntheta=28, nphi=28, range_torus="half period")

print("2. Initializing ESSOS coils from browser REGCOIL filaments:", COILS_FILE)
dofs_init, currents_init = load_base_coils_from_makegrid(COILS_FILE, COILS_PER_HALF_PERIOD, FOURIER_ORDER)
curves = Curves(dofs=dofs_init, n_segments=80, nfp=NFP, stellsym=True)
coils = Coils(curves=curves, currents=currents_init)

init_bn = float(jnp.mean(jnp.abs(BdotN_over_B(surface, BiotSavart(coils)))))
print(f"Initial discrete <|B.n|>/<|B|>: {100 * init_bn:.3f}%")


def objective(flat_dofs):
    c = coils.with_dofs(flat_dofs)
    bn = jnp.mean(jnp.abs(BdotN_over_B(surface, BiotSavart(c))))
    length_pen = jnp.mean(jnp.maximum(c.length / MAX_LENGTH_M - 1.0, 0.0) ** 2)
    return bn + 2.0 * length_pen


def verify_optimization_result(
    res,
    init_obj: float,
    max_evaluations: int,
    output_path: Path,
) -> np.ndarray:
    """Verify finiteness, strict objective improvement, and clean convergence or true evaluation-budget exhaustion."""
    x_opt = np.asarray(res.x, dtype=float)
    final_obj = float(res.fun)
    if (not math.isfinite(init_obj)) or (not math.isfinite(final_obj)) or (not bool(np.all(np.isfinite(x_opt)))):
        raise RuntimeError(
            f"ESSOS coil refinement produced non-finite values (init={init_obj}, final={final_obj}, "
            f"message={res.message!r}); refusing to write {output_path}."
        )
    if not (final_obj < init_obj):
        raise RuntimeError(
            f"ESSOS coil refinement did not strictly improve objective ({init_obj:.3e} -> {final_obj:.3e}, "
            f"success={bool(res.success)}, message={res.message!r}); refusing to write {output_path}."
        )
    if not bool(res.success):
        msg_upper = str(res.message).upper()
        status_code = getattr(res, "status", None)
        nfev = int(getattr(res, "nfev", 0))
        is_eval_budget_stop = (
            status_code == 1
            and nfev >= max_evaluations
            and (
                "TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT" in msg_upper
                or ("EVALUATION" in msg_upper and "LIMIT" in msg_upper)
            )
        )
        if not is_eval_budget_stop:
            raise RuntimeError(
                f"ESSOS coil refinement terminated abnormally (status={status_code}, nfev={nfev}, "
                f"message={res.message!r}); refusing to write {output_path}."
            )
        print(
            f"Note: L-BFGS-B stopped at the {max_evaluations}-evaluation budget ({res.message}) "
            f"before full gradient tolerance, with strict improvement {init_obj:.3e} -> {final_obj:.3e}; "
            "saving finite refined coils."
        )
    return x_opt


OUTPUT_COILS_JSON = Path("essos_refined_${safeSlug}.json")
init_obj = float(objective(coils.dofs))
val_and_grad = jax.jit(jax.value_and_grad(objective))
res = minimize(val_and_grad, np.asarray(coils.dofs), jac=True, method="L-BFGS-B", options={"maxfun": MAX_EVALUATIONS})
x_opt = verify_optimization_result(res, init_obj, MAX_EVALUATIONS, OUTPUT_COILS_JSON)
refined = coils.with_dofs(x_opt)
final_bn = float(jnp.mean(jnp.abs(BdotN_over_B(surface, BiotSavart(refined)))))
if (
    not math.isfinite(final_bn)
    or not bool(np.all(np.isfinite(np.asarray(refined.gamma, dtype=float))))
    or not bool(np.all(np.isfinite(np.asarray(refined.currents, dtype=float))))
):
    raise RuntimeError(f"Refined coils produced non-finite geometry or B.n/|B|; refusing to write {OUTPUT_COILS_JSON}.")
print(f"Refined ESSOS <|B.n|>/<|B|>: {100 * final_bn:.3f}% (evaluations: {res.nfev}, converged={bool(res.success)}: {res.message})")

refined.to_json(str(OUTPUT_COILS_JSON))
print("Saved refined coils to", OUTPUT_COILS_JSON)
`;
}

/**
 * Export browser-computed modular coils directly to ESSOS `Coils.from_json()` format.
 *
 * Uses the exact ESSOS Curves Fourier convention:
 *   slot 0 = mean, odd slot (2*m - 1) = sin(m*t), even slot (2*m) = cos(m*t)
 * with raw DOFs and scaling metadata (`scaling_type=2`, `scaling_factor=0.0`, `scale_fixed=1.0`,
 * `currents_scale=1.0`) so `essos.coils.Coils.from_json(path)` loads the coils directly in one line.
 */
export function formatEssosCoilsJson(
  coils: CoilFilament[],
  nfp: number,
  coilsPerHalfPeriod: number,
  fourierOrder = 5,
  nSegments = 64
): string {
  const order = Math.max(1, Math.min(12, Math.round(fourierOrder)));
  const nModes = 2 * order + 1;
  const baseCoils = coils.filter((c) => c.period === 0 && !c.mirrored).slice(0, coilsPerHalfPeriod);
  const selected = baseCoils.length > 0 ? baseCoils : coils.slice(0, coilsPerHalfPeriod);

  const dofsCurvesRaw: number[][][] = [];
  const dofsCurrentsRaw: number[] = [];

  for (const coil of selected) {
    const pts = coil.points;
    const nPts = Math.floor(pts.length / 3);
    const curveDofs: number[][] = [];
    for (let axis = 0; axis < 3; axis++) {
      const modeVals = new Array<number>(nModes).fill(0);
      let mean = 0;
      for (let i = 0; i < nPts; i++) mean += pts[i * 3 + axis];
      modeVals[0] = nPts > 0 ? mean / nPts : 0;
      for (let m = 1; m <= order; m++) {
        let sSum = 0;
        let cSum = 0;
        for (let i = 0; i < nPts; i++) {
          const t = (2 * Math.PI * i) / nPts;
          const v = pts[i * 3 + axis];
          sSum += v * Math.sin(m * t);
          cSum += v * Math.cos(m * t);
        }
        modeVals[2 * m - 1] = nPts > 0 ? (2 * sSum) / nPts : 0;
        modeVals[2 * m] = nPts > 0 ? (2 * cSum) / nPts : 0;
      }
      curveDofs.push(modeVals);
    }
    dofsCurvesRaw.push(curveDofs);
    dofsCurrentsRaw.push(coil.currentA);
  }

  return (
    JSON.stringify(
      {
        nfp: Math.max(1, Math.round(nfp)),
        stellsym: true,
        order,
        n_segments: Math.max(16, Math.round(nSegments)),
        dofs_curves_raw: dofsCurvesRaw,
        scaling_type: 2,
        scaling_factor: 0.0,
        scale_fixed: 1.0,
        dofs_currents_raw: dofsCurrentsRaw,
        currents_scale: 1.0,
      },
      null,
      2
    ) + "\n"
  );
}

/** Generate a standalone NEARAX + ESSOS modular coil script directly from any NearaxScriptSpec (no fabricated browser preview metrics). */
export function buildEssosQuickScriptFromSpec(spec: NearaxScriptSpec): string {
  return buildNearaxEssosFieldJetScript(spec, null);
}

export async function copyTextToClipboard(text: string): Promise<boolean> {
  try {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    return false;
  }
  return false;
}

export { formatVmecInputNamelist, formatMakegridCoilsFile };
