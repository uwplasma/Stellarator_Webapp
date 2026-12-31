/**
 * Fast in-browser Near-Axis Plasma-Coil Field-Jet Filament Optimizer in pure Float64 TypeScript.
 *
 * Optimizes stellarator-symmetric modular filament coils (Fourier curves expanded by nfp and
 * stellarator symmetry, matching uwplasma/ESSOS optimize_coils_for_nearaxis.py) directly around
 * a vacuum (I2 = 0) near-axis magnetic axis so the coils' on-axis magnetic field B_coils(phi)
 * and field gradient grad B_coils(phi) match the vacuum on-axis field (B_0, grad B_0), and, when a
 * plasma surface is given, the normal field B.n on it is small. Smooth penalties limit curvature,
 * length, and coil-coil / coil-plasma distance.
 */

import { MIN_COIL_GAP_M, coilCurrentNote, coilPressureNote } from "./resultText";
import type { CoilFilament } from "./coilSolver";
import { minimizeLbfgs, type MinimizeResult } from "./lbfgs";
import type { NearAxisResult } from "./nearAxisMath";
import type { NearAxisQiResult } from "./nearAxisQi";
import { computeAxisFieldJetQs } from "./nearAxisSecondOrder";
import type { VmecBoundaryData } from "./vmecSurface";
import { evaluateVmecSurface, type EvaluatedSurfaceGrid } from "./vmecSurface";

export interface NearAxisFieldJetTarget {
  name: string;
  slug: string;
  nfp: number;
  B0: number;
  axisLength: number;
  /** Uniformly sampled 1-period axis phi values. */
  phi: Float64Array;
  /** Flat (nEval * 3) Cartesian axis coordinates. */
  axisPoints: Float64Array;
  /** Flat (nEval * 3) Cartesian axis normal unit vectors. */
  axisNormals: Float64Array;
  /** Flat (nEval * 3) Cartesian axis binormal unit vectors. */
  axisBinormals: Float64Array;
  /** Flat (nEval * 3) target vacuum B_0 on axis [T]. */
  BTarget: Float64Array;
  /** Flat (nEval * 9) target vacuum grad B_0 on axis [T/m], row-major [comp][deriv]. */
  gradBTarget: Float64Array;
  /** On-axis toroidal current coefficient I2 [T/m]; vacuum filament optimization requires I2 = 0. */
  I2?: number;
  /** Pressure profile coefficient p2 [Pa/m^2]; vacuum filament optimization requires p2 = 0. */
  p2?: number;
  /** Plasma minor radius [m]. */
  plasmaRadius: number;
  /** Optional plasma VMEC boundary for discrete B.n/|B| and coil-plasma clearance checks. */
  plasmaBoundary?: VmecBoundaryData;
}

export interface FieldJetCoilInput {
  target: NearAxisFieldJetTarget;
  /** Base modular coils per half field period (2..8). */
  coilsPerHalfPeriod: number;
  /** Initial coil minor radius around the magnetic axis [m]. */
  coilRadius: number;
  /** Fourier order per coil coordinate (2..6). */
  fourierOrder: number;
  /** Target maximum curvature kappa_max [1/m]. */
  maxCurvatureTarget: number;
  /** Curvature penalty weight. */
  curvatureWeight: number;
  /** Coil length & coil-coil clearance weight. */
  clearanceWeight: number;
  /** Weight on grad B mismatch relative to B mismatch. */
  gradBWeight?: number;
  /** Longest coil allowed [m]. Default: DEFAULT_LENGTH_FACTOR times the first circle. */
  maxCoilLength?: number;
  /** L-BFGS iteration cap, over all Fourier orders. */
  maxIterations?: number;
  /** Points per coil (even, default 64). */
  pointsPerCoil?: number;
  /**
   * When true (default), configurations with finite I2 or p2 still produce external
   * vacuum modular coils by projecting out any on-axis plasma-current curl component
   * and returning plain-English physicsNotes explaining the vacuum approximation.
   * Set false to strictly reject non-vacuum equilibria.
   */
  allowVacuumApproximation?: boolean;
}

export interface FieldJetCoilResult {
  status: "ok" | "infeasible";
  reason?: string;
  /** True only when optimizer met quality and clearance thresholds cleanly. */
  converged: boolean;
  /** Plain-language quality/clearance warnings when thresholds are exceeded. */
  warnings: string[];
  /** Plain-English physics explanations (e.g., vacuum external coil projection for finite I2 or p2). */
  physicsNotes: string[];
  /** True when finite on-axis plasma current I2 != 0 was excluded from the curl-free vacuum coil target. */
  excludedPlasmaCurrent: boolean;
  /** True when finite plasma pressure p2 != 0 was present while designing external vacuum coils. */
  excludedPlasmaPressure: boolean;
  nfp: number;
  coilsPerHalfPeriod: number;
  totalCoils: number;
  fourierOrder: number;
  coilRadius: number;
  maxCurvatureTarget: number;
  /** Relative L2 on-axis |B_coils - B_target| / |B_target| before optimization. */
  initialBRelError: number;
  /** Relative L2 on-axis |B_coils - B_target| / |B_target| after optimization. */
  finalBRelError: number;
  /** Relative Frobenius ||gradB_coils - gradB_target|| / ||gradB_target|| before optimization. */
  initialGradBRelError: number;
  /** Relative Frobenius ||gradB_coils - gradB_target|| / ||gradB_target|| after optimization. */
  finalGradBRelError: number;
  /** Combined field-jet relative error after optimization. */
  finalJetError: number;
  /** Discrete plasma <|B.n|>/<|B|> if plasmaBoundary was provided. */
  plasmaBnOverB: number | null;
  /** Maximum coil curvature across all base coils [1/m]. */
  maxCurvature: number;
  /** Mean single coil perimeter [m]. */
  meanCoilLength: number;
  /** Minimum coil-to-plasma surface (or axis) clearance [m]. */
  minCoilPlasmaDistance: number;
  /** Minimum coil-to-coil distance [m]. */
  minCoilCoilDistance: number;
  /** Coil current per filament [A]. */
  coilCurrentA: number;
  /** L-BFGS iterations completed, over all Fourier orders. */
  iterations: number;
  /** Fourier order of these coils. Lower than fourierOrder when the higher orders gave no better coils. */
  keptOrder: number;
  /** Minimized value: field errors plus penalties. */
  minimizedValue: number;
  /** Wall-clock runtime [ms]. */
  runtimeMs: number;
  /** On-axis 1D verification profiles along 1 period. */
  phiAxis: Float64Array;
  bTargetMag: Float64Array;
  bInitialMag: Float64Array;
  bOptimizedMag: Float64Array;
  /** Per-base-coil curvature profiles kappa(s) [1/m] (each length 64). */
  baseCoilCurvatures: Float64Array[];
  /** Extracted full-torus closed modular coil filaments (64 segments each). */
  coils: CoilFilament[];
  /** Plasma B.n/|B| grid for 3D overlay (if plasmaBoundary provided). */
  plasmaBnOverBGrid: Float32Array;
  plasmaGridNTheta: number;
  plasmaGridNPhiPerPeriod: number;
}

/** Poloidal points, and toroidal points per coil, of the surface grid on which B.n is minimized. */
const SURFACE_N_THETA = 16;
const SURFACE_N_PHI_PER_COIL = 3;
/** Finer grid with other points, on which the B.n/B shown on the page is computed. */
const CHECK_N_THETA = 34;
const CHECK_N_PHI_PER_COIL = 8;
/** Weight of <(B.n)^2>/B0^2 against the squared field error on the axis. Chosen by a scan over the database. */
const NORMAL_FIELD_WEIGHT = 15;
const COIL_SPACING_WEIGHT = 3072;
const LENGTH_WEIGHT = 10;
/** Default length limit, as a multiple of the length of the first circles. */
export const DEFAULT_LENGTH_FACTOR = 1.6;
const TWO_PI = 2.0 * Math.PI;
const MU0 = 4.0e-7 * Math.PI;
const MU0_OVER_4PI = 1.0e-7;

/** Build a NearAxisFieldJetTarget from a solved 1st-order QS or smooth QI near-axis solution. */
export function buildFieldJetTargetFromNearAxis(
  sol: NearAxisResult | NearAxisQiResult,
  options: {
    name: string;
    slug: string;
    B0?: number;
    etabar?: number;
    I2?: number;
    p2?: number;
    plasmaRadius: number;
    plasmaBoundary?: VmecBoundaryData;
    nEval?: number;
  }
): NearAxisFieldJetTarget {
  const nSrc = sol.nphi;
  const nEval = Math.min(nSrc, options.nEval ?? 20);
  const isQi = "mode" in sol && sol.mode === "qi";
  const qiSol = isQi ? (sol as NearAxisQiResult) : null;
  const B0Ref = qiSol ? qiSol.B0Profile[0] : (options.B0 ?? 1.0);
  const I2Val = options.I2 ?? 0.0;
  const p2Val = options.p2 ?? 0.0;

  // Use exact Cartesian B_axis and grad_B_axis matching NEARAX first_order.py for both QS and QI
  let BFull: Float64Array;
  let gradBFull: Float64Array;

  if (qiSol) {
    BFull = qiSol.B_axis;
    gradBFull = qiSol.grad_B_axis;
  } else {
    const jet = computeAxisFieldJetQs(sol, {
      rc: [1.0],
      zs: [0.0],
      nfp: sol.nfp,
      etabar: options.etabar ?? 1.0,
      B0: B0Ref,
      I2: I2Val,
    });
    BFull = jet.B_axis;
    gradBFull = jet.grad_B_axis;
  }

  const phi = new Float64Array(nEval);
  const axisPoints = new Float64Array(nEval * 3);
  const axisNormals = new Float64Array(nEval * 3);
  const axisBinormals = new Float64Array(nEval * 3);
  const BTarget = new Float64Array(nEval * 3);
  const gradBTarget = new Float64Array(nEval * 9);

  for (let k = 0; k < nEval; k++) {
    const idx = Math.floor((k * nSrc) / nEval) % nSrc;
    const p = sol.phi[idx];
    const cp = Math.cos(p);
    const sp = Math.sin(p);
    phi[k] = p;

    axisPoints[k * 3] = sol.R0[idx] * cp;
    axisPoints[k * 3 + 1] = sol.R0[idx] * sp;
    axisPoints[k * 3 + 2] = sol.Z0[idx];

    axisNormals[k * 3] = sol.normalR[idx] * cp - sol.normalPhi[idx] * sp;
    axisNormals[k * 3 + 1] = sol.normalR[idx] * sp + sol.normalPhi[idx] * cp;
    axisNormals[k * 3 + 2] = sol.normalZ[idx];

    axisBinormals[k * 3] = sol.binormalR[idx] * cp - sol.binormalPhi[idx] * sp;
    axisBinormals[k * 3 + 1] = sol.binormalR[idx] * sp + sol.binormalPhi[idx] * cp;
    axisBinormals[k * 3 + 2] = sol.binormalZ[idx];

    BTarget[k * 3] = BFull[idx * 3];
    BTarget[k * 3 + 1] = BFull[idx * 3 + 1];
    BTarget[k * 3 + 2] = BFull[idx * 3 + 2];

    for (let j = 0; j < 9; j++) {
      gradBTarget[k * 9 + j] = gradBFull[idx * 9 + j];
    }
  }

  return {
    name: options.name,
    slug: options.slug,
    nfp: sol.nfp,
    B0: B0Ref,
    axisLength: sol.axis_length,
    phi,
    axisPoints,
    axisNormals,
    axisBinormals,
    BTarget,
    gradBTarget,
    I2: I2Val,
    p2: p2Val,
    plasmaRadius: options.plasmaRadius,
    plasmaBoundary: options.plasmaBoundary,
  };
}

/**
 * Squared differences between the coil field and the target field and field gradient on the axis, with
 * coil field B = pref * sum of r' x d / |d|^3 over every second coil point. Writes the field, both sums and
 * the derivative along the current to fit, and adds the gradient of
 * weights[0] * bDiff2 + weights[1] * gradBDiff2 with respect to the coil points and tangents r'.
 */
function axisFieldTerm(
  axisPoints: Float64Array,
  target: { B: Float64Array; gradB: Float64Array },
  weights: [number, number],
  pref: number,
  pts: Float64Array,
  tangents: Float64Array,
  gradPts: Float64Array,
  gradTangents: Float64Array,
  fit: { B: Float64Array; bDiff2: number; gradBDiff2: number; dScale: number }
): void {
  fit.bDiff2 = fit.gradBDiff2 = fit.dScale = 0.0;
  const invR2All = new Float64Array(pts.length / 6);
  const gradB = new Float64Array(9);
  const adj = new Float64Array(9);
  for (let p = 0; p < axisPoints.length; p += 3) {
    const px = axisPoints[p], py = axisPoints[p + 1], pz = axisPoints[p + 2];
    let bx = 0.0, by = 0.0, bz = 0.0;
    let g00 = 0.0, g01 = 0.0, g02 = 0.0;
    let g10 = 0.0, g11 = 0.0, g12 = 0.0;
    let g20 = 0.0, g21 = 0.0, g22 = 0.0;
    for (let s = 0, i = 0; i < pts.length; s++, i += 6) {
      const lx = tangents[i], ly = tangents[i + 1], lz = tangents[i + 2];
      const dx = px - pts[i], dy = py - pts[i + 1], dz = pz - pts[i + 2];
      const invR2 = 1.0 / (dx * dx + dy * dy + dz * dz);
      const invR3 = invR2 * Math.sqrt(invR2);
      invR2All[s] = invR2;
      // w = L x d, B += w / r^3, dB_i/dx_j += (L x e_j)_i / r^3 - 3 w_i d_j / r^5
      const wx = invR3 * (ly * dz - lz * dy);
      const wy = invR3 * (lz * dx - lx * dz);
      const wz = invR3 * (lx * dy - ly * dx);
      bx += wx;
      by += wy;
      bz += wz;
      const f = -3.0 * invR2;
      g00 += f * wx * dx;
      g01 += f * wx * dy - lz * invR3;
      g02 += f * wx * dz + ly * invR3;
      g10 += f * wy * dx + lz * invR3;
      g11 += f * wy * dy;
      g12 += f * wy * dz - lx * invR3;
      g20 += f * wz * dx - ly * invR3;
      g21 += f * wz * dy + lx * invR3;
      g22 += f * wz * dz;
    }

    // Differences from the target, and derivatives of the sum with respect to B and grad B
    fit.B[p] = pref * bx;
    fit.B[p + 1] = pref * by;
    fit.B[p + 2] = pref * bz;
    const ab = [0.0, 0.0, 0.0];
    for (let k = 0; k < 3; k++) {
      const diff = fit.B[p + k] - target.B[p + k];
      fit.bDiff2 += diff * diff;
      ab[k] = 2.0 * weights[0] * diff;
      fit.dScale += ab[k] * fit.B[p + k];
    }
    gradB[0] = g00; gradB[1] = g01; gradB[2] = g02;
    gradB[3] = g10; gradB[4] = g11; gradB[5] = g12;
    gradB[6] = g20; gradB[7] = g21; gradB[8] = g22;
    for (let k = 0; k < 9; k++) {
      const diff = pref * gradB[k] - target.gradB[p * 3 + k];
      fit.gradBDiff2 += diff * diff;
      adj[k] = 2.0 * weights[1] * diff;
      fit.dScale += adj[k] * pref * gradB[k];
    }

    const abx = pref * ab[0], aby = pref * ab[1], abz = pref * ab[2];
    const a00 = pref * adj[0], a01 = pref * adj[1], a02 = pref * adj[2];
    const a10 = pref * adj[3], a11 = pref * adj[4], a12 = pref * adj[5];
    const a20 = pref * adj[6], a21 = pref * adj[7], a22 = pref * adj[8];
    // Antisymmetric part, from the direct term L x e_j
    const cx = a21 - a12, cy = a02 - a20, cz = a10 - a01;
    for (let s = 0, i = 0; i < pts.length; s++, i += 6) {
      const lx = tangents[i], ly = tangents[i + 1], lz = tangents[i + 2];
      const dx = px - pts[i], dy = py - pts[i + 1], dz = pz - pts[i + 2];
      const invR2 = invR2All[s];
      const invR3 = invR2 * Math.sqrt(invR2);
      const f = -3.0 * invR2;
      const wx = ly * dz - lz * dy, wy = lz * dx - lx * dz, wz = lx * dy - ly * dx;
      const adx = a00 * dx + a01 * dy + a02 * dz;
      const ady = a10 * dx + a11 * dy + a12 * dz;
      const adz = a20 * dx + a21 * dy + a22 * dz;
      // Derivative with respect to w
      const awx = abx + f * adx, awy = aby + f * ady, awz = abz + f * adz;
      gradTangents[i] += invR3 * (dy * awz - dz * awy + cx);
      gradTangents[i + 1] += invR3 * (dz * awx - dx * awz + cy);
      gradTangents[i + 2] += invR3 * (dx * awy - dy * awx + cz);
      // Derivative with respect to d: from w, from w_i d_j, and from the powers of 1/r
      const radial =
        f * (abx * wx + aby * wy + abz * wz + lx * cx + ly * cy + lz * cz) +
        15.0 * invR2 * invR2 * (wx * adx + wy * ady + wz * adz);
      gradPts[i] -= invR3 * (awy * lz - awz * ly + f * (a00 * wx + a10 * wy + a20 * wz) + radial * dx);
      gradPts[i + 1] -= invR3 * (awz * lx - awx * lz + f * (a01 * wx + a11 * wy + a21 * wz) + radial * dy);
      gradPts[i + 2] -= invR3 * (awx * ly - awy * lx + f * (a02 * wx + a12 * wy + a22 * wz) + radial * dz);
    }
  }
}

/**
 * Sum over surface points of weight * (B.n)^2, with B.n = pref * sum of r' . (d x n) / |d|^3 over every
 * second coil point. Adds the gradient with respect to the coil points and tangents r'.
 */
function normalFieldTerm(
  surface: EvaluatedSurfaceGrid,
  weight: Float64Array,
  pref: number,
  pts: Float64Array,
  tangents: Float64Array,
  gradPts: Float64Array,
  gradTangents: Float64Array
): number {
  const { gamma, unitNormal } = surface;
  const invR3 = new Float64Array(pts.length / 6);
  const radial = new Float64Array(pts.length / 6);
  let total = 0.0;
  for (let p = 0; p < weight.length; p++) {
    const px = gamma[p * 3], py = gamma[p * 3 + 1], pz = gamma[p * 3 + 2];
    const nx = unitNormal[p * 3], ny = unitNormal[p * 3 + 1], nz = unitNormal[p * 3 + 2];
    let bn = 0.0;
    for (let s = 0, i = 0; i < pts.length; s++, i += 6) {
      const dx = px - pts[i], dy = py - pts[i + 1], dz = pz - pts[i + 2];
      const r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
      const r3 = r2 * Math.sqrt(r2);
      const kernel =
        r3 * (tangents[i] * (dy * nz - dz * ny) + tangents[i + 1] * (dz * nx - dx * nz) + tangents[i + 2] * (dx * ny - dy * nx));
      invR3[s] = r3;
      radial[s] = 3.0 * kernel * r2;
      bn += kernel;
    }
    bn *= pref;
    total += weight[p] * bn * bn;
    const a = 2.0 * weight[p] * bn * pref;
    for (let s = 0, i = 0; i < pts.length; s++, i += 6) {
      const dx = px - pts[i], dy = py - pts[i + 1], dz = pz - pts[i + 2];
      const tx = tangents[i], ty = tangents[i + 1], tz = tangents[i + 2];
      const f = a * invR3[s];
      const r = a * radial[s];
      gradTangents[i] += f * (dy * nz - dz * ny);
      gradTangents[i + 1] += f * (dz * nx - dx * nz);
      gradTangents[i + 2] += f * (dx * ny - dy * nx);
      gradPts[i] += r * dx - f * (ny * tz - nz * ty);
      gradPts[i + 1] += r * dy - f * (nz * tx - nx * tz);
      gradPts[i + 2] += r * dz - f * (nx * ty - ny * tx);
    }
  }
  return total;
}

/**
 * Penalty on pairs of coil points closer than minDistance, for the coils of the first field period against
 * all others. Divided by the number of point pairs, so it does not depend on the number of points.
 */
function coilSpacingTerm(
  nPeriodCoils: number,
  nSeg: number,
  minDistance: number,
  weight: number,
  pts: Float64Array,
  gradPts: Float64Array
): number {
  const size = nSeg * 3;
  const nCoils = pts.length / size;
  const scale = weight / (nSeg * nSeg);
  // Centre and radius of a ball around each coil, to skip coils that are far apart
  const center = new Float64Array(nCoils * 3);
  const radius = new Float64Array(nCoils);
  for (let c = 0; c < nCoils; c++) {
    for (let i = 0; i < size; i++) center[c * 3 + (i % 3)] += pts[c * size + i] / nSeg;
    for (let i = c * size; i < (c + 1) * size; i += 3) {
      radius[c] = Math.max(
        radius[c],
        Math.hypot(pts[i] - center[c * 3], pts[i + 1] - center[c * 3 + 1], pts[i + 2] - center[c * 3 + 2])
      );
    }
  }
  let total = 0.0;
  for (let a = 0; a < nPeriodCoils; a++) {
    for (let b = a + 1; b < nCoils; b++) {
      const cx = center[b * 3], cy = center[b * 3 + 1], cz = center[b * 3 + 2];
      const reach2 = (radius[b] + minDistance) ** 2;
      for (let i = a * size; i < (a + 1) * size; i += 3) {
        const px = pts[i], py = pts[i + 1], pz = pts[i + 2];
        if ((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2 > reach2) continue;
        for (let j = b * size; j < (b + 1) * size; j += 3) {
          const dx = px - pts[j], dy = py - pts[j + 1], dz = pz - pts[j + 2];
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 >= minDistance * minDistance || d2 < 1e-18) continue;
          const d = Math.sqrt(d2);
          const gap = minDistance - d;
          total += scale * gap * gap;
          const g = (-2.0 * scale * gap) / d;
          gradPts[i] += g * dx;
          gradPts[i + 1] += g * dy;
          gradPts[i + 2] += g * dz;
          gradPts[j] -= g * dx;
          gradPts[j + 1] -= g * dy;
          gradPts[j + 2] -= g * dz;
        }
      }
    }
  }
  return total;
}

/**
 * Run fast in-browser L-BFGS optimization of modular filament coils matching the near-axis
 * field jet (B, grad B) on the magnetic axis with exact analytic reverse-mode gradients.
 */
/** Shared tolerance for vacuum equilibrium checks (I2 = 0 and p2 = 0). */
export const VACUUM_ZERO_TOL = 1e-10;

/** Return whether an equilibrium has zero toroidal current (I2 = 0) and zero pressure (p2 = 0) within 1e-10. */
export function isVacuumZeroCurrentZeroPressure(
  I2?: number,
  p2?: number
): { ok: boolean; hasCurrent: boolean; hasPressure: boolean } {
  const hasCurrent = Math.abs(I2 ?? 0.0) > VACUUM_ZERO_TOL;
  const hasPressure = Math.abs(p2 ?? 0.0) > VACUUM_ZERO_TOL;
  return { ok: !hasCurrent && !hasPressure, hasCurrent, hasPressure };
}

export function solveFieldJetCoils(
  input: FieldJetCoilInput,
  /** Called after each Fourier order with the best coils so far. */
  onOrder?: (best: FieldJetCoilResult, order: number) => void
): FieldJetCoilResult {
  const t0 = performance.now();
  const target = input.target;
  const nfp = Math.max(1, Math.round(target.nfp));
  const nBase = Math.max(2, Math.min(8, Math.round(input.coilsPerHalfPeriod)));
  const M = Math.max(2, Math.min(6, Math.round(input.fourierOrder)));
  const coilRadius = Math.max(0.12, Math.min(0.85, input.coilRadius));
  const kappaMax = Math.max(1.0, input.maxCurvatureTarget);
  const wCurv = Math.max(0.0, input.curvatureWeight);
  const wClear = Math.max(0.0, input.clearanceWeight);
  const wGradB = input.gradBWeight ?? 0.35;
  const maxIter = Math.max(20, Math.min(3000, input.maxIterations ?? 3000));

  // Finite I2 / finite p2 handling: modular external coils always generate a curl-free vacuum field.
  // When allowVacuumApproximation is true (default), project grad B_target to its curl-free
  // symmetric part if I2 != 0, produce smooth external coils, and attach clear plain-English notes.
  const { ok: isVacuum, hasCurrent, hasPressure } = isVacuumZeroCurrentZeroPressure(target.I2, target.p2);
  const allowApprox = input.allowVacuumApproximation !== false;
  const physicsNotes: string[] = [];

  if (!isVacuum && !allowApprox) {
    const parts: string[] = [];
    if (hasCurrent) parts.push(`I2 = ${(target.I2 ?? 0).toPrecision(4)}`);
    if (hasPressure) parts.push(`p2 = ${(target.p2 ?? 0).toExponential(2)} Pa/m^2`);
    return {
      status: "infeasible",
      reason: `Strict vacuum mode requires I2 = 0 and p2 = 0, but this design has ${parts.join(" and ")}.`,
      converged: false,
      warnings: [`Non-vacuum equilibrium (${parts.join(", ")}): strict vacuum mode enabled.`],
      physicsNotes: [],
      excludedPlasmaCurrent: hasCurrent,
      excludedPlasmaPressure: hasPressure,
      nfp,
      coilsPerHalfPeriod: nBase,
      totalCoils: 2 * nfp * nBase,
      fourierOrder: M,
      coilRadius,
      maxCurvatureTarget: kappaMax,
      initialBRelError: Number.NaN,
      finalBRelError: Number.NaN,
      initialGradBRelError: Number.NaN,
      finalGradBRelError: Number.NaN,
      finalJetError: Number.NaN,
      plasmaBnOverB: null,
      maxCurvature: Number.NaN,
      meanCoilLength: Number.NaN,
      minCoilPlasmaDistance: Number.NaN,
      minCoilCoilDistance: Number.NaN,
      coilCurrentA: 0,
      iterations: 0,
      keptOrder: 0,
      minimizedValue: Number.NaN,
      runtimeMs: performance.now() - t0,
      phiAxis: new Float64Array(0),
      bTargetMag: new Float64Array(0),
      bInitialMag: new Float64Array(0),
      bOptimizedMag: new Float64Array(0),
      baseCoilCurvatures: [],
      coils: [],
      plasmaBnOverBGrid: new Float32Array(0),
      plasmaGridNTheta: 0,
      plasmaGridNPhiPerPeriod: 0,
    };
  }

  if (hasCurrent) physicsNotes.push(coilCurrentNote(target.I2 ?? 0));
  if (hasPressure) physicsNotes.push(coilPressureNote(target.p2 ?? 0));

  // Symmetrize target grad B when I2 != 0 to obtain the exact curl-free vacuum projection
  const effGradBTarget = new Float64Array(target.gradBTarget.length);
  if (hasCurrent) {
    const nPts = Math.floor(target.gradBTarget.length / 9);
    for (let k = 0; k < nPts; k++) {
      const off = k * 9;
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          effGradBTarget[off + r * 3 + c] =
            0.5 * (target.gradBTarget[off + r * 3 + c] + target.gradBTarget[off + c * 3 + r]);
        }
      }
    }
  } else {
    effGradBTarget.set(target.gradBTarget);
  }

  const nEval = target.phi.length;
  // Points per coil. The Biot-Savart sums converge fast and use every second point.
  const nSeg = input.pointsPerCoil ?? 64;
  const nModesPerCoord = 2 * M + 1;
  const dofsPerCoil = 3 * nModesPerCoord;
  const nDofs = nBase * dofsPerCoil + 1; // +1 for global current scale

  const totalCoils = 2 * nfp * nBase;
  const I0 = (target.B0 * target.axisLength) / (MU0 * totalCoils);
  const period = TWO_PI / nfp;

  // Precompute trig basis for curve evaluation and 1st/2nd derivatives on [0, 2pi)
  const basisVal = new Float64Array(nSeg * nModesPerCoord);
  const basisD1 = new Float64Array(nSeg * nModesPerCoord);
  const basisD2 = new Float64Array(nSeg * nModesPerCoord);
  for (let s = 0; s < nSeg; s++) {
    const t = (TWO_PI * s) / nSeg;
    const row = s * nModesPerCoord;
    basisVal[row] = 1.0;
    basisD1[row] = 0.0;
    basisD2[row] = 0.0;
    for (let m = 1; m <= M; m++) {
      const c = Math.cos(m * t);
      const sn = Math.sin(m * t);
      basisVal[row + 2 * m - 1] = c;
      basisVal[row + 2 * m] = sn;
      basisD1[row + 2 * m - 1] = -m * sn;
      basisD1[row + 2 * m] = m * c;
      basisD2[row + 2 * m - 1] = -m * m * c;
      basisD2[row + 2 * m] = -m * m * sn;
    }
  }

  // Initialize base coils as circles centered on the near-axis curve at half-period midpoints
  const xInit = new Float64Array(nDofs);
  xInit[nDofs - 1] = 1.0; // global current multiplier

  // Determine orientation sign so initial B_coils aligns with +BTarget on axis
  const sampleAxisAt = (phiQuery: number) => {
    const u = ((phiQuery % period) + period) % period;
    const f = (u / period) * nEval;
    const i0 = Math.floor(f) % nEval;
    const i1 = (i0 + 1) % nEval;
    const w = f - Math.floor(f);
    const lerp3 = (arr: Float64Array): [number, number, number] => [
      arr[i0 * 3] * (1 - w) + arr[i1 * 3] * w,
      arr[i0 * 3 + 1] * (1 - w) + arr[i1 * 3 + 1] * w,
      arr[i0 * 3 + 2] * (1 - w) + arr[i1 * 3 + 2] * w,
    ];
    const pt = lerp3(target.axisPoints);
    const nrm = lerp3(target.axisNormals);
    const bnr = lerp3(target.axisBinormals);
    const nl = Math.hypot(nrm[0], nrm[1], nrm[2]) || 1.0;
    const bl = Math.hypot(bnr[0], bnr[1], bnr[2]) || 1.0;
    return {
      p: pt,
      n: [nrm[0] / nl, nrm[1] / nl, nrm[2] / nl] as [number, number, number],
      b: [bnr[0] / bl, bnr[1] / bl, bnr[2] / bl] as [number, number, number],
    };
  };

  for (let c = 0; c < nBase; c++) {
    const phiC = ((c + 0.5) / (2 * nBase)) * period;
    const ax = sampleAxisAt(phiC);
    const off = c * dofsPerCoil;
    // x(t) = p_x + r*(n_x cos t + b_x sin t), etc.
    for (let comp = 0; comp < 3; comp++) {
      const cOff = off + comp * nModesPerCoord;
      xInit[cOff + 0] = ax.p[comp];
      xInit[cOff + 1] = coilRadius * ax.n[comp];
      xInit[cOff + 2] = coilRadius * ax.b[comp];
    }
  }

  // Precompute symmetry transforms (2 * nfp copies of each base coil)
  // Each copy k has rotation (cosR, sinR) and mirror flag (mirrored reverses vertex order & flips y, z)
  const nCopies = 2 * nfp;
  const copyCos = new Float64Array(nCopies);
  const copySin = new Float64Array(nCopies);
  const copyMirror = new Uint8Array(nCopies);
  for (let p = 0; p < nfp; p++) {
    const ang = p * period;
    copyCos[2 * p] = Math.cos(ang);
    copySin[2 * p] = Math.sin(ang);
    copyMirror[2 * p] = 0;

    // Stellarator mirror + shift by +period + rotate by p*period
    const angM = (p + 1) * period;
    copyCos[2 * p + 1] = Math.cos(angM);
    copySin[2 * p + 1] = Math.sin(angM);
    copyMirror[2 * p + 1] = 1;
  }

  // Normalization constants for B and gradB
  let bTargetNorm2 = 0.0;
  let gradBTargetNorm2 = 0.0;
  for (let i = 0; i < nEval * 3; i++) bTargetNorm2 += target.BTarget[i] * target.BTarget[i];
  for (let i = 0; i < nEval * 9; i++) gradBTargetNorm2 += effGradBTarget[i] * effGradBTarget[i];
  const invBNorm2 = 1.0 / Math.max(bTargetNorm2, 1e-12);
  const invGradBNorm2 = 1.0 / Math.max(gradBTargetNorm2, 1e-12);

  const lengthTarget = input.maxCoilLength ?? DEFAULT_LENGTH_FACTOR * TWO_PI * coilRadius;
  const minCoilCoilTarget = Math.min(0.14, 0.55 * (target.axisLength / totalCoils));
  const minAxisClearTarget = Math.max(target.plasmaRadius + 0.08, 0.65 * coilRadius);

  // Reusable scratch buffers for zero-GC inner evaluations
  const basePts = new Float64Array(nBase * nSeg * 3);
  const baseD1 = new Float64Array(nBase * nSeg * 3);
  const baseD2 = new Float64Array(nBase * nSeg * 3);
  const gradBasePts = new Float64Array(nBase * nSeg * 3);
  const gradBaseD1 = new Float64Array(nBase * nSeg * 3);
  const gradBaseD2 = new Float64Array(nBase * nSeg * 3);

  const allPts = new Float64Array(totalCoils * nSeg * 3);
  const allD1 = new Float64Array(totalCoils * nSeg * 3);
  const gradAllPts = new Float64Array(totalCoils * nSeg * 3);
  const gradAllD1 = new Float64Array(totalCoils * nSeg * 3);
  const axisTarget = { B: target.BTarget, gradB: effGradBTarget };
  const axisWeights: [number, number] = [invBNorm2, wGradB * invGradBNorm2];
  const axisFit = { B: new Float64Array(nEval * 3), bDiff2: 0.0, gradBDiff2: 0.0, dScale: 0.0 };

  let currentSign = 1.0; // set below so that the first coils give a field along +BTarget

  // Points on half a field period of the plasma surface. Stellarator symmetry gives the other half,
  // and maps each of the two end planes onto itself, so their points count half.
  const nPhiSurf = 2 * nBase * SURFACE_N_PHI_PER_COIL;
  const surface = target.plasmaBoundary
    ? evaluateVmecSurface(target.plasmaBoundary, nfp, SURFACE_N_THETA, nPhiSurf, false)
    : null;
  const nSurf = surface ? SURFACE_N_THETA * (target.plasmaBoundary?.lasym ? nPhiSurf : nPhiSurf / 2 + 1) : 0;
  const surfWeight = new Float64Array(nSurf);
  if (surface) {
    let area = 0.0;
    for (let p = 0; p < nSurf; p++) {
      const plane = Math.floor(p / SURFACE_N_THETA);
      const isEnd = !target.plasmaBoundary?.lasym && (plane === 0 || plane === nPhiSurf / 2);
      surfWeight[p] = surface.areaElement[p] * (isEnd ? 0.5 : 1.0);
      area += surfWeight[p];
    }
    for (let p = 0; p < nSurf; p++) surfWeight[p] *= NORMAL_FIELD_WEIGHT / (area * target.B0 * target.B0);
  }

  const evalCurves = (dofs: Float64Array) => {
    for (let c = 0; c < nBase; c++) {
      const cDofOff = c * dofsPerCoil;
      const cPtOff = c * nSeg * 3;
      for (let s = 0; s < nSeg; s++) {
        const bRow = s * nModesPerCoord;
        const pIdx = cPtOff + s * 3;
        for (let comp = 0; comp < 3; comp++) {
          const mOff = cDofOff + comp * nModesPerCoord;
          let v = 0.0;
          let d1 = 0.0;
          let d2 = 0.0;
          for (let k = 0; k < nModesPerCoord; k++) {
            const coef = dofs[mOff + k];
            v += coef * basisVal[bRow + k];
            d1 += coef * basisD1[bRow + k];
            d2 += coef * basisD2[bRow + k];
          }
          basePts[pIdx + comp] = v;
          baseD1[pIdx + comp] = d1;
          baseD2[pIdx + comp] = d2;
        }
      }
    }

    // Expand to all 2 * nfp * nBase coils
    let coilIdx = 0;
    for (let cp = 0; cp < nCopies; cp++) {
      const cs = copyCos[cp];
      const sn = copySin[cp];
      const mir = copyMirror[cp] === 1;
      for (let c = 0; c < nBase; c++) {
        const srcOff = c * nSeg * 3;
        const dstOff = coilIdx * nSeg * 3;
        for (let s = 0; s < nSeg; s++) {
          const sSrc = mir ? (nSeg - s) % nSeg : s;
          const x = basePts[srcOff + sSrc * 3];
          const y = mir ? -basePts[srcOff + sSrc * 3 + 1] : basePts[srcOff + sSrc * 3 + 1];
          const z = mir ? -basePts[srcOff + sSrc * 3 + 2] : basePts[srcOff + sSrc * 3 + 2];
          allPts[dstOff + s * 3] = cs * x - sn * y;
          allPts[dstOff + s * 3 + 1] = sn * x + cs * y;
          allPts[dstOff + s * 3 + 2] = z;
          // d/dt of (x, -y, -z) at reversed t is (-x', y', z')
          const tx = mir ? -baseD1[srcOff + sSrc * 3] : baseD1[srcOff + sSrc * 3];
          const ty = baseD1[srcOff + sSrc * 3 + 1];
          allD1[dstOff + s * 3] = cs * tx - sn * ty;
          allD1[dstOff + s * 3 + 1] = sn * tx + cs * ty;
          allD1[dstOff + s * 3 + 2] = baseD1[srcOff + sSrc * 3 + 2];
        }
        coilIdx++;
      }
    }
  };

  // Modes above the current Fourier order get no gradient, so they stay at zero
  let activeModes = nModesPerCoord;
  let bRelErr = 0.0;
  let gradBRelErr = 0.0;

  const valueAndGrad = (
    dofs: Float64Array,
    gradOut: Float64Array
  ): number => {
    evalCurves(dofs);
    gradOut.fill(0.0);
    gradAllPts.fill(0.0);
    gradAllD1.fill(0.0);
    gradBasePts.fill(0.0);
    gradBaseD1.fill(0.0);
    gradBaseD2.fill(0.0);

    const iScale = dofs[nDofs - 1];
    const pref = MU0_OVER_4PI * currentSign * I0 * iScale * (TWO_PI / (nSeg / 2));

    // 1. Field and field gradient on the axis
    axisFieldTerm(target.axisPoints, axisTarget, axisWeights, pref, allPts, allD1, gradAllPts, gradAllD1, axisFit);
    bRelErr = Math.sqrt(axisFit.bDiff2 * axisWeights[0]);
    gradBRelErr = Math.sqrt(axisFit.gradBDiff2 * invGradBNorm2);
    let loss = axisFit.bDiff2 * axisWeights[0] + axisFit.gradBDiff2 * axisWeights[1];
    let dIScale = axisFit.dScale / iScale;

    // 2. Normal field on the plasma surface
    if (surface) {
      const bn = normalFieldTerm(surface, surfWeight, pref, allPts, allD1, gradAllPts, gradAllD1);
      loss += bn;
      dIScale += (2.0 * bn) / iScale;
    }
    gradOut[nDofs - 1] += dIScale;

    // 3. Engineering penalties: distance between coils across the whole torus, and from coils to the axis.
    // Both are averages over the points, so they do not depend on the number of points per coil.
    if (wClear > 0) {
      loss += coilSpacingTerm(2 * nBase, nSeg, minCoilCoilTarget, wClear * COIL_SPACING_WEIGHT, allPts, gradAllPts);

      // Coil-axis clearance for base coils (prevents coils collapsing into plasma)
      const axScale = (wClear * 10.0 * 32 * 18) / (nSeg * nEval);
      for (let c = 0; c < nBase; c++) {
        const offC = c * nSeg * 3;
        for (let s = 0; s < nSeg; s++) {
          const idx = offC + s * 3;
          const cx = basePts[idx], cy = basePts[idx + 1], cz = basePts[idx + 2];
          for (let p = 0; p < nEval; p++) {
            const dx = cx - target.axisPoints[p * 3];
            const dy = cy - target.axisPoints[p * 3 + 1];
            const dz = cz - target.axisPoints[p * 3 + 2];
            const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
            if (d < minAxisClearTarget && d > 1e-9) {
              const gap = minAxisClearTarget - d;
              loss += axScale * gap * gap;
              const g = (-2.0 * axScale * gap) / d;
              gradBasePts[idx] += g * dx;
              gradBasePts[idx + 1] += g * dy;
              gradBasePts[idx + 2] += g * dz;
            }
          }
        }
      }
    }

    // Pull back gradAllPts through symmetry copies into gradBasePts
    let coilIdx = 0;
    for (let cp = 0; cp < nCopies; cp++) {
      const cs = copyCos[cp];
      const sn = copySin[cp];
      const mir = copyMirror[cp] === 1;
      for (let c = 0; c < nBase; c++) {
        const dstOff = c * nSeg * 3;
        const srcOff = coilIdx * nSeg * 3;
        for (let s = 0; s < nSeg; s++) {
          const gx = gradAllPts[srcOff + s * 3];
          const gy = gradAllPts[srcOff + s * 3 + 1];
          const gz = gradAllPts[srcOff + s * 3 + 2];
          // Pull back R_z(ang)^T
          const rx = cs * gx + sn * gy;
          const ry = -sn * gx + cs * gy;
          const rz = gz;
          const sBase = mir ? (nSeg - s) % nSeg : s;
          gradBasePts[dstOff + sBase * 3] += rx;
          gradBasePts[dstOff + sBase * 3 + 1] += mir ? -ry : ry;
          gradBasePts[dstOff + sBase * 3 + 2] += mir ? -rz : rz;
          const hx = gradAllD1[srcOff + s * 3];
          const hy = gradAllD1[srcOff + s * 3 + 1];
          const tx = cs * hx + sn * hy;
          gradBaseD1[dstOff + sBase * 3] += mir ? -tx : tx;
          gradBaseD1[dstOff + sBase * 3 + 1] += -sn * hx + cs * hy;
          gradBaseD1[dstOff + sBase * 3 + 2] += gradAllD1[srcOff + s * 3 + 2];
        }
        coilIdx++;
      }
    }

    // 4. Max-curvature and length penalties on base coils via analytic r'(t), r''(t)
    const dt = TWO_PI / nSeg;
    const lenWeight = LENGTH_WEIGHT;
    for (let c = 0; c < nBase; c++) {
      const off = c * nSeg * 3;
      let lengthC = 0.0;
      for (let s = 0; s < nSeg; s++) {
        const idx = off + s * 3;
        const r1x = baseD1[idx], r1y = baseD1[idx + 1], r1z = baseD1[idx + 2];
        const r2x = baseD2[idx], r2y = baseD2[idx + 1], r2z = baseD2[idx + 2];
        const speed2 = r1x * r1x + r1y * r1y + r1z * r1z;
        const speed = Math.sqrt(Math.max(speed2, 1e-14));
        lengthC += speed * dt;

        if (wCurv > 0) {
          // kappa = |r' x r''| / |r'|^3
          const cx = r1y * r2z - r1z * r2y;
          const cy = r1z * r2x - r1x * r2z;
          const cz = r1x * r2y - r1y * r2x;
          const cNorm = Math.sqrt(Math.max(cx * cx + cy * cy + cz * cz, 1e-18));
          const kappa = cNorm / (speed2 * speed);
          if (kappa > kappaMax) {
            const excess = kappa - kappaMax;
            const wt = (wCurv * 0.25) / (nBase * nSeg);
            loss += wt * excess * excess;
            const dKappa = 2.0 * wt * excess;
            // d(kappa)/d(c) = c / (cNorm * speed^3)
            const invCNSp3 = dKappa / (cNorm * speed2 * speed);
            const acx = cx * invCNSp3;
            const acy = cy * invCNSp3;
            const acz = cz * invCNSp3;
            // c = r1 x r2 => dr1 += r2 x ac, dr2 += ac x r1
            const spCoeff = (-3.0 * dKappa * kappa) / speed2;
            gradBaseD1[idx] += (r2y * acz - r2z * acy) + spCoeff * r1x;
            gradBaseD1[idx + 1] += (r2z * acx - r2x * acz) + spCoeff * r1y;
            gradBaseD1[idx + 2] += (r2x * acy - r2y * acx) + spCoeff * r1z;

            gradBaseD2[idx] += acy * r1z - acz * r1y;
            gradBaseD2[idx + 1] += acz * r1x - acx * r1z;
            gradBaseD2[idx + 2] += acx * r1y - acy * r1x;
          }
        }
      }

      if (lengthC > lengthTarget) {
        const ratioEx = lengthC / lengthTarget - 1.0;
        const wt = lenWeight / nBase;
        loss += wt * ratioEx * ratioEx;
        const dLen = (2.0 * wt * ratioEx) / lengthTarget;
        for (let s = 0; s < nSeg; s++) {
          const idx = off + s * 3;
          const r1x = baseD1[idx], r1y = baseD1[idx + 1], r1z = baseD1[idx + 2];
          const sp = Math.hypot(r1x, r1y, r1z) || 1e-7;
          const fac = (dLen * dt) / sp;
          gradBaseD1[idx] += fac * r1x;
          gradBaseD1[idx + 1] += fac * r1y;
          gradBaseD1[idx + 2] += fac * r1z;
        }
      }
    }

    // 5. Project vertex/derivative adjoints back onto Fourier DOFs
    for (let c = 0; c < nBase; c++) {
      const cDofOff = c * dofsPerCoil;
      const cPtOff = c * nSeg * 3;
      for (let s = 0; s < nSeg; s++) {
        const bRow = s * nModesPerCoord;
        const pIdx = cPtOff + s * 3;
        for (let comp = 0; comp < 3; comp++) {
          const g0 = gradBasePts[pIdx + comp];
          const g1 = gradBaseD1[pIdx + comp];
          const g2 = gradBaseD2[pIdx + comp];
          const mOff = cDofOff + comp * nModesPerCoord;
          for (let k = 0; k < activeModes; k++) {
            gradOut[mOff + k] += g0 * basisVal[bRow + k] + g1 * basisD1[bRow + k] + g2 * basisD2[bRow + k];
          }
        }
      }
    }

    return loss;
  };

  // Evaluate initial state
  const x = new Float64Array(xInit);
  const g = new Float64Array(nDofs);
  valueAndGrad(x, g);
  let alongTarget = 0.0;
  for (let i = 0; i < nEval * 3; i++) alongTarget += axisFit.B[i] * target.BTarget[i];
  if (alongTarget < 0) {
    currentSign = -1.0;
    valueAndGrad(x, g);
  }
  const initialBRelError = bRelErr;
  const initialGradBRelError = gradBRelErr;
  const bInitialMag = new Float64Array(nEval);
  const bTargetMag = new Float64Array(nEval);
  for (let p = 0; p < nEval; p++) {
    bInitialMag[p] = Math.hypot(axisFit.B[p * 3], axisFit.B[p * 3 + 1], axisFit.B[p * 3 + 2]);
    bTargetMag[p] = Math.hypot(target.BTarget[p * 3], target.BTarget[p * 3 + 1], target.BTarget[p * 3 + 2]);
  }

  const pNTheta = target.plasmaBoundary ? CHECK_N_THETA : 0;
  const pNPhi = target.plasmaBoundary ? 2 * nBase * CHECK_N_PHI_PER_COIL : 0;
  const pGrid = target.plasmaBoundary && evaluateVmecSurface(target.plasmaBoundary, nfp, pNTheta, pNPhi, false);

  // Coils, checks and texts for the current x
  const describe = (order: number, run: MinimizeResult): FieldJetCoilResult => {
    valueAndGrad(x, g);
    const bOptimizedMag = new Float64Array(nEval);
    for (let p = 0; p < nEval; p++) {
      bOptimizedMag[p] = Math.hypot(axisFit.B[p * 3], axisFit.B[p * 3 + 1], axisFit.B[p * 3 + 2]);
    }

    const finalCurrentA = currentSign * I0 * x[nDofs - 1];
    const baseCurvatures: Float64Array[] = [];
    let maxCurv = 0.0;
    for (let c = 0; c < nBase; c++) {
      const curvArr = new Float64Array(nSeg);
      for (let s = 0; s < nSeg; s++) {
        const i = (c * nSeg + s) * 3;
        const [ax, ay, az] = baseD1.subarray(i, i + 3);
        const [bx, by, bz] = baseD2.subarray(i, i + 3);
        const cross = Math.hypot(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx);
        curvArr[s] = cross / Math.max(Math.hypot(ax, ay, az) ** 3, 1e-12);
        maxCurv = Math.max(maxCurv, curvArr[s]);
      }
      baseCurvatures.push(curvArr);
    }

    const coils: CoilFilament[] = [];
    let lenSum = 0.0;
    for (let index = 0; index < totalCoils; index++) {
      const pts = Float32Array.from(allPts.subarray(index * nSeg * 3, (index + 1) * nSeg * 3));
      let len = 0.0;
      for (let i = 0; i < pts.length; i += 3) {
        const j = (i + 3) % pts.length;
        len += Math.hypot(pts[j] - pts[i], pts[j + 1] - pts[i + 1], pts[j + 2] - pts[i + 2]);
      }
      lenSum += len;
      const copy = Math.floor(index / nBase);
      coils.push({
        index,
        baseIndex: index % nBase,
        period: Math.floor(copy / 2),
        mirrored: copyMirror[copy] === 1,
        currentA: finalCurrentA,
        lengthM: len,
        points: pts,
      });
    }

    // Compute exact min coil-coil clearance across ALL distinct coil pairs and ALL vertices
    let minCcD2 = Number.POSITIVE_INFINITY;
    for (let i = 0; i < coils.length; i++) {
      const pi = coils[i].points;
      for (let j = i + 1; j < coils.length; j++) {
        const pj = coils[j].points;
        for (let a = 0; a < nSeg; a++) {
          const ax = pi[a * 3], ay = pi[a * 3 + 1], az = pi[a * 3 + 2];
          for (let b = 0; b < nSeg; b++) {
            const dx = ax - pj[b * 3], dy = ay - pj[b * 3 + 1], dz = az - pj[b * 3 + 2];
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < minCcD2) minCcD2 = d2;
          }
        }
      }
    }

    // Optional discrete plasma B.n/|B| and min coil-plasma clearance
    let plasmaBnOverB: number | null = null;
    let minCpDist = Number.POSITIVE_INFINITY;
    let plasmaBnGrid = new Float32Array(0);

    if (pGrid) {
      const nP = pGrid.areaElement.length;
      plasmaBnGrid = new Float32Array(nP);
      // All coil points here, twice as many as in the objective, so that a fit to its points shows
      const prefF = MU0_OVER_4PI * finalCurrentA * (TWO_PI / nSeg);
      let sumArea = 0.0, sumB = 0.0;
      const bnTmp = new Float64Array(nP);
      for (let p = 0; p < nP; p++) {
        const px = pGrid.gamma[p * 3], py = pGrid.gamma[p * 3 + 1], pz = pGrid.gamma[p * 3 + 2];
        const nx = pGrid.unitNormal[p * 3], ny = pGrid.unitNormal[p * 3 + 1], nz = pGrid.unitNormal[p * 3 + 2];
        let bx = 0.0, by = 0.0, bz = 0.0;
        for (let i = 0; i < allPts.length; i += 3) {
          const dx = px - allPts[i], dy = py - allPts[i + 1], dz = pz - allPts[i + 2];
          const r2 = dx * dx + dy * dy + dz * dz;
          const f = prefF / (r2 * Math.sqrt(r2));
          bx += f * (allD1[i + 1] * dz - allD1[i + 2] * dy);
          by += f * (allD1[i + 2] * dx - allD1[i] * dz);
          bz += f * (allD1[i] * dy - allD1[i + 1] * dx);
        }
        for (const { points } of coils) {
          for (let i = 0; i < points.length; i += 3) {
            minCpDist = Math.min(minCpDist, (px - points[i]) ** 2 + (py - points[i + 1]) ** 2 + (pz - points[i + 2]) ** 2);
          }
        }
        bnTmp[p] = bx * nx + by * ny + bz * nz;
        const area = pGrid.areaElement[p];
        sumArea += area;
        sumB += area * Math.hypot(bx, by, bz);
      }
      const meanB = sumB / Math.max(sumArea, 1e-12);
      let sumAbsBn = 0.0;
      for (let p = 0; p < nP; p++) {
        sumAbsBn += pGrid.areaElement[p] * Math.abs(bnTmp[p]);
        plasmaBnGrid[p] = bnTmp[p] / Math.max(meanB, 1e-12);
      }
      plasmaBnOverB = sumAbsBn / (sumArea * Math.max(meanB, 1e-12));
      minCpDist = Math.sqrt(minCpDist);
    } else {
      let minAx2 = Number.POSITIVE_INFINITY;
      for (let c = 0; c < nBase; c++) {
        const pts = coils[c].points;
        for (let s = 0; s < nSeg; s++) {
          const cx = pts[s * 3], cy = pts[s * 3 + 1], cz = pts[s * 3 + 2];
          for (let p = 0; p < nEval; p++) {
            const dx = cx - target.axisPoints[p * 3];
            const dy = cy - target.axisPoints[p * 3 + 1];
            const dz = cz - target.axisPoints[p * 3 + 2];
            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < minAx2) minAx2 = d2;
          }
        }
      }
      minCpDist = Math.max(0, Math.sqrt(minAx2) - target.plasmaRadius);
    }

    const minCcDist = Math.sqrt(minCcD2);
    const warnings: string[] = [];
    if (bRelErr > 0.03) {
      warnings.push(
        `On-axis |B| error ${(100 * bRelErr).toFixed(2)}% exceeds 3% target. Try more coils per half period or a higher Fourier order.`
      );
    }
    if (gradBRelErr > 0.15) {
      warnings.push(
        `On-axis grad B error ${(100 * gradBRelErr).toFixed(1)}% exceeds 15% target.`
      );
    }
    if (plasmaBnOverB !== null && plasmaBnOverB > 0.05) {
      warnings.push(
        `Plasma surface <|B.n|>/<|B|> = ${(100 * plasmaBnOverB).toFixed(2)}% exceeds 5% target.`
      );
    }
    if (minCcDist < MIN_COIL_GAP_M) {
      warnings.push(
        `Minimum coil-to-coil gap ${(1000 * minCcDist).toFixed(1)} mm is below 50 mm. Increase the spacing weight or use fewer coils per half period.`
      );
    }
    if (minCpDist < MIN_COIL_GAP_M) {
      warnings.push(
        `Minimum coil-to-plasma gap ${(1000 * minCpDist).toFixed(1)} mm is below 50 mm. Increase coil radius.`
      );
    }
    const longest = Math.max(...coils.map((c) => c.lengthM));
    if (longest > 1.01 * lengthTarget) {
      warnings.push(`The longest coil is ${longest.toFixed(2)} m, above the ${lengthTarget.toFixed(2)} m limit.`);
    }
    if (maxCurv > kappaMax * 1.05) {
      warnings.push(
        `Peak coil curvature ${maxCurv.toFixed(2)} /m exceeds target kappa_max = ${kappaMax.toFixed(1)} /m. Increase curvature weight.`
      );
    }
    const hasQualityWarning = warnings.length > 0;
    const notes = [...physicsNotes];
    if (run.stop !== "converged") {
      const reasonClause =
        run.stop === "cap"
          ? `at the ${maxIter}-iteration cap`
          : `during step-size search at iteration ${run.iterations}`;
      const guidance = hasQualityWarning
        ? "Review the coil quality warnings and refine the coils further in ESSOS."
        : "The coils are usable as a starting point. Refine them further in ESSOS.";
      notes.push(`The optimizer stopped early ${reasonClause}. ${guidance}`);
    }
    const converged = run.stop === "converged" && warnings.length === 0;

    return {
      status: "ok",
      converged,
      warnings,
      physicsNotes: notes,
      excludedPlasmaCurrent: hasCurrent,
      excludedPlasmaPressure: hasPressure,
      nfp,
      coilsPerHalfPeriod: nBase,
      totalCoils,
      fourierOrder: M,
      coilRadius,
      maxCurvatureTarget: kappaMax,
      initialBRelError,
      finalBRelError: bRelErr,
      initialGradBRelError,
      finalGradBRelError: gradBRelErr,
      finalJetError: Math.sqrt(0.5 * (bRelErr * bRelErr + gradBRelErr * gradBRelErr)),
      plasmaBnOverB,
      maxCurvature: maxCurv,
      meanCoilLength: lenSum / totalCoils,
      minCoilPlasmaDistance: minCpDist,
      minCoilCoilDistance: minCcDist,
      coilCurrentA: finalCurrentA,
      iterations: totalIterations,
      keptOrder: order,
      minimizedValue: run.value,
      runtimeMs: performance.now() - t0,
      phiAxis: target.phi,
      bTargetMag,
      bInitialMag,
      bOptimizedMag,
      baseCoilCurvatures: baseCurvatures,
      coils,
      plasmaBnOverBGrid: plasmaBnGrid,
      plasmaGridNTheta: pNTheta,
      plasmaGridNPhiPerPeriod: pNPhi,
    };
  };

  // Raise the Fourier order one step at a time, each time starting from the coils of the order below.
  // The minimized value then never goes up with the order. Coils of a higher order are kept only if
  // they do not raise B.n/B and stay within the limits (isNoWorse).
  let totalIterations = 0;
  let kept: FieldJetCoilResult | null = null;
  let first: FieldJetCoilResult | null = null;
  let lastOrder = 2;
  for (let order = 2; order <= M && (order === 2 || totalIterations < maxIter); order++) {
    lastOrder = order;
    activeModes = 2 * order + 1;
    const run = minimizeLbfgs(valueAndGrad, x, maxIter - totalIterations);
    totalIterations += run.iterations;
    const next = describe(order, run);
    first ??= next;
    if (!kept || isNoWorse(next, kept, first, wCurv > 0, wClear > 0)) kept = next;
    onOrder?.(kept, order);
  }
  const result = kept as FieldJetCoilResult;
  result.iterations = totalIterations;
  result.runtimeMs = performance.now() - t0;
  if (lastOrder < M) {
    result.physicsNotes.push(
      `The solve stopped at its limit of ${maxIter} steps at Fourier order ${lastOrder} of ${M}. The coils shown use order ${result.keptOrder}.`
    );
  } else if (result.keptOrder < M) {
    result.physicsNotes.push(
      `Fourier order ${M} gave no better coils within the limits. The coils shown use order ${result.keptOrder}.`
    );
  }
  return result;
}

/** Rise over a limit that is still accepted when the Fourier order goes up. */
const LIMIT_RISE = 1.03;

/**
 * Whether coils of a higher order can replace the coils kept so far. B.n/B may not rise, with one percent
 * allowed for the difference between surface grids. Curvature and distances may be 3 percent worse than the
 * limit, or than the coils of the first order if those break it. The first order is the reference for all
 * orders, so small rises cannot add up.
 */
function isNoWorse(
  next: FieldJetCoilResult,
  kept: FieldJetCoilResult,
  first: FieldJetCoilResult,
  limitCurvature: boolean,
  limitGaps: boolean
): boolean {
  const gapOk = (gap: number, firstGap: number) => !limitGaps || LIMIT_RISE * gap >= Math.min(MIN_COIL_GAP_M, firstGap);
  return (
    (next.plasmaBnOverB ?? 0) <= 1.01 * (kept.plasmaBnOverB ?? 0) &&
    (!limitCurvature || next.maxCurvature <= LIMIT_RISE * Math.max(1.05 * next.maxCurvatureTarget, first.maxCurvature)) &&
    gapOk(next.minCoilCoilDistance, first.minCoilCoilDistance) &&
    gapOk(next.minCoilPlasmaDistance, first.minCoilPlasmaDistance)
  );
}

export interface RecommendedCoilDefaults {
  coilsPerHalfPeriod: number;
  coilRadius: number;
  fourierOrder: number;
  maxCurvatureTarget: number;
  curvatureWeight: number;
  clearanceWeight: number;
  regcoilDistance: number;
  regcoilLog10Lambda: number;
}

/**
 * Choose smooth, well-conditioned default modular coil settings for a given nfp,
 * minimum axis radius minR0, and plasma minor radius so coils never collide or kink on load.
 */
export function getRecommendedCoilDefaults(
  nfp: number,
  minR0 = 0.8,
  plasmaRadius = 0.06,
  minLGradB?: number
): RecommendedCoilDefaults {
  const n = Math.max(1, Math.min(8, Math.round(nfp)));
  const coilsPerHalfPeriod = n === 1 ? 6 : n <= 5 ? 4 : 3;
  const safeMinR = Number.isFinite(minR0) && minR0 > 0.15 ? minR0 : 0.8;
  const safePlasmaR = Number.isFinite(plasmaRadius) && plasmaRadius > 0 ? plasmaRadius : 0.06;
  const rawRadius = Math.max(0.34, safePlasmaR + 0.24);
  const coilRadius = Number(Math.max(0.32, Math.min(0.42, rawRadius)).toFixed(2));
  const gradBCap =
    minLGradB !== undefined && Number.isFinite(minLGradB) && minLGradB > 0.05
      ? 0.5 * minLGradB
      : 0.32;
  const regRaw = Math.min(gradBCap, 0.4 * safeMinR, 0.32);
  const regcoilDistance = Number(Math.max(0.14, Math.min(0.30, regRaw)).toFixed(2));
  return {
    coilsPerHalfPeriod,
    coilRadius,
    fourierOrder: 4,
    maxCurvatureTarget: 6.0,
    curvatureWeight: 0.6,
    clearanceWeight: 1.0,
    regcoilDistance,
    regcoilLog10Lambda: -14.5,
  };
}
