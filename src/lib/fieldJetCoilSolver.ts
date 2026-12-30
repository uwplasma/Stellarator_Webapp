/**
 * Fast in-browser Near-Axis Plasma-Coil Field-Jet Filament Optimizer in pure Float64 TypeScript.
 *
 * Optimizes stellarator-symmetric modular filament coils (Fourier curves expanded by nfp and
 * stellarator symmetry, matching uwplasma/ESSOS optimize_coils_for_nearaxis.py) directly around
 * a vacuum (I2 = 0) near-axis magnetic axis so the coils' on-axis magnetic field B_coils(phi)
 * and field gradient grad B_coils(phi) match the vacuum on-axis field (B_0, grad B_0), subject
 * to smooth max-curvature, length, and coil-coil / coil-plasma clearance penalties.
 */

import type { CoilFilament } from "./coilSolver";
import type { NearAxisResult } from "./nearAxisMath";
import type { NearAxisQiResult } from "./nearAxisQi";
import { computeAxisFieldJetQs } from "./nearAxisSecondOrder";
import type { VmecBoundaryData } from "./vmecSurface";
import { evaluateVmecSurface } from "./vmecSurface";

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
  /** L-BFGS iteration cap. */
  maxIterations?: number;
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
  /** L-BFGS iterations completed. */
  iterations: number;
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

export function solveFieldJetCoils(input: FieldJetCoilInput): FieldJetCoilResult {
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
  const maxIter = Math.max(20, Math.min(600, input.maxIterations ?? 260));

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
      reason: `Strict vacuum mode requires I2 = 0 and p2 = 0, but this configuration has ${parts.join(" and ")}.`,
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

  if (hasCurrent) {
    physicsNotes.push(
      `This configuration has finite on-axis plasma current (I2 = ${(target.I2 ?? 0).toPrecision(4)} T/m). External modular coils generate a curl-free vacuum magnetic field, so target grad B is symmetrized as a curl-free local vacuum approximation (not a full subtraction of 3D plasma fields).`
    );
  }
  if (hasPressure) {
    physicsNotes.push(
      `Building external vacuum modular coils for this finite-pressure equilibrium (p2 = ${(target.p2 ?? 0).toExponential(2)} Pa/m^2). Plasma pressure currents enter at higher radial order and are excluded from the vacuum coil field.`
    );
  }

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
  const nSeg = 32; // quadrature segments during optimization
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

  // Target coil length (1.18x initial circle circumference) and min clearance
  const lengthTarget = 1.18 * TWO_PI * coilRadius;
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
  const gradAllPts = new Float64Array(totalCoils * nSeg * 3);
  const BPred = new Float64Array(nEval * 3);
  const gradBPred = new Float64Array(nEval * 9);
  const dBOut = new Float64Array(nEval * 3);
  const dGradBOut = new Float64Array(nEval * 9);

  // Check initial polarity of I0: ensure mean(B_init . B_target) > 0
  let currentSign = 1.0;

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
          const sSrc = mir ? nSeg - 1 - s : s;
          const x = basePts[srcOff + sSrc * 3];
          const y = mir ? -basePts[srcOff + sSrc * 3 + 1] : basePts[srcOff + sSrc * 3 + 1];
          const z = mir ? -basePts[srcOff + sSrc * 3 + 2] : basePts[srcOff + sSrc * 3 + 2];
          allPts[dstOff + s * 3] = cs * x - sn * y;
          allPts[dstOff + s * 3 + 1] = sn * x + cs * y;
          allPts[dstOff + s * 3 + 2] = z;
        }
        coilIdx++;
      }
    }
  };

  // Detect current sign on initial circular coils
  {
    evalCurves(xInit);
    let dot = 0.0;
    const pref = MU0_OVER_4PI * I0;
    for (let p = 0; p < nEval; p++) {
      const px = target.axisPoints[p * 3];
      const py = target.axisPoints[p * 3 + 1];
      const pz = target.axisPoints[p * 3 + 2];
      let bx = 0.0, by = 0.0, bz = 0.0;
      for (let c = 0; c < totalCoils; c++) {
        const off = c * nSeg * 3;
        for (let s = 0; s < nSeg; s++) {
          const s1 = (s + 1) % nSeg;
          const x0 = allPts[off + s * 3], y0 = allPts[off + s * 3 + 1], z0 = allPts[off + s * 3 + 2];
          const x1 = allPts[off + s1 * 3], y1 = allPts[off + s1 * 3 + 1], z1 = allPts[off + s1 * 3 + 2];
          const lx = pref * (x1 - x0), ly = pref * (y1 - y0), lz = pref * (z1 - z0);
          const dx = px - 0.5 * (x0 + x1), dy = py - 0.5 * (y0 + y1), dz = pz - 0.5 * (z0 + z1);
          const r2 = dx * dx + dy * dy + dz * dz;
          const invR3 = 1.0 / (r2 * Math.sqrt(r2));
          bx += (ly * dz - lz * dy) * invR3;
          by += (lz * dx - lx * dz) * invR3;
          bz += (lx * dy - ly * dx) * invR3;
        }
      }
      dot += bx * target.BTarget[p * 3] + by * target.BTarget[p * 3 + 1] + bz * target.BTarget[p * 3 + 2];
    }
    currentSign = dot >= 0 ? 1.0 : -1.0;
  }

  const valueAndGrad = (
    dofs: Float64Array,
    gradOut: Float64Array
  ): {
    loss: number;
    bRelErr: number;
    gradBRelErr: number;
  } => {
    evalCurves(dofs);
    gradOut.fill(0.0);
    gradAllPts.fill(0.0);
    gradBasePts.fill(0.0);
    gradBaseD1.fill(0.0);
    gradBaseD2.fill(0.0);
    BPred.fill(0.0);
    gradBPred.fill(0.0);

    const iScale = dofs[nDofs - 1];
    const pref = MU0_OVER_4PI * currentSign * I0 * iScale;

    // 1. Forward pass: Biot-Savart B and grad B on the nEval axis points
    for (let p = 0; p < nEval; p++) {
      const px = target.axisPoints[p * 3];
      const py = target.axisPoints[p * 3 + 1];
      const pz = target.axisPoints[p * 3 + 2];
      let bx = 0.0, by = 0.0, bz = 0.0;
      let g00 = 0.0, g01 = 0.0, g02 = 0.0;
      let g10 = 0.0, g11 = 0.0, g12 = 0.0;
      let g20 = 0.0, g21 = 0.0, g22 = 0.0;

      for (let c = 0; c < totalCoils; c++) {
        const off = c * nSeg * 3;
        for (let s = 0; s < nSeg; s++) {
          const s1 = (s + 1) % nSeg;
          const x0 = allPts[off + s * 3], y0 = allPts[off + s * 3 + 1], z0 = allPts[off + s * 3 + 2];
          const x1 = allPts[off + s1 * 3], y1 = allPts[off + s1 * 3 + 1], z1 = allPts[off + s1 * 3 + 2];
          const lx = pref * (x1 - x0);
          const ly = pref * (y1 - y0);
          const lz = pref * (z1 - z0);
          const dx = px - 0.5 * (x0 + x1);
          const dy = py - 0.5 * (y0 + y1);
          const dz = pz - 0.5 * (z0 + z1);
          const r2 = dx * dx + dy * dy + dz * dz;
          const invR = 1.0 / Math.sqrt(r2);
          const invR2 = invR * invR;
          const invR3 = invR2 * invR;
          const invR5 = invR3 * invR2;

          // w = L x d
          const wx = ly * dz - lz * dy;
          const wy = lz * dx - lx * dz;
          const wz = lx * dy - ly * dx;

          bx += wx * invR3;
          by += wy * invR3;
          bz += wz * invR3;

          const f5 = -3.0 * invR5;
          // dB_i / dx_j = (L x e_j)_i / r^3 - 3 * w_i * d_j / r^5
          // L x e_0 = (0, lz, -ly), L x e_1 = (-lz, 0, lx), L x e_2 = (ly, -lx, 0)
          g00 += f5 * wx * dx;
          g01 += -lz * invR3 + f5 * wx * dy;
          g02 += ly * invR3 + f5 * wx * dz;
          g10 += lz * invR3 + f5 * wy * dx;
          g11 += f5 * wy * dy;
          g12 += -lx * invR3 + f5 * wy * dz;
          g20 += -ly * invR3 + f5 * wz * dx;
          g21 += lx * invR3 + f5 * wz * dy;
          g22 += f5 * wz * dz;
        }
      }
      BPred[p * 3] = bx;
      BPred[p * 3 + 1] = by;
      BPred[p * 3 + 2] = bz;
      const gOff = p * 9;
      gradBPred[gOff] = g00; gradBPred[gOff + 1] = g01; gradBPred[gOff + 2] = g02;
      gradBPred[gOff + 3] = g10; gradBPred[gOff + 4] = g11; gradBPred[gOff + 5] = g12;
      gradBPred[gOff + 6] = g20; gradBPred[gOff + 7] = g21; gradBPred[gOff + 8] = g22;
    }

    // Field-jet loss terms
    let bDiff2 = 0.0;
    for (let i = 0; i < nEval * 3; i++) {
      const diff = BPred[i] - target.BTarget[i];
      bDiff2 += diff * diff;
      dBOut[i] = 2.0 * invBNorm2 * diff;
    }
    let gradBDiff2 = 0.0;
    for (let i = 0; i < nEval * 9; i++) {
      const diff = gradBPred[i] - effGradBTarget[i];
      gradBDiff2 += diff * diff;
      dGradBOut[i] = 2.0 * wGradB * invGradBNorm2 * diff;
    }

    let loss = bDiff2 * invBNorm2 + wGradB * gradBDiff2 * invGradBNorm2;
    const bRelErr = Math.sqrt(bDiff2 * invBNorm2);
    const gradBRelErr = Math.sqrt(gradBDiff2 * invGradBNorm2);

    // 2. Exact reverse-mode adjoint of B and grad B w.r.t. segment endpoints and iScale
    let dIScale = 0.0;
    for (let p = 0; p < nEval; p++) {
      const px = target.axisPoints[p * 3];
      const py = target.axisPoints[p * 3 + 1];
      const pz = target.axisPoints[p * 3 + 2];
      const abx = dBOut[p * 3], aby = dBOut[p * 3 + 1], abz = dBOut[p * 3 + 2];
      const gOff = p * 9;
      const a00 = dGradBOut[gOff], a01 = dGradBOut[gOff + 1], a02 = dGradBOut[gOff + 2];
      const a10 = dGradBOut[gOff + 3], a11 = dGradBOut[gOff + 4], a12 = dGradBOut[gOff + 5];
      const a20 = dGradBOut[gOff + 6], a21 = dGradBOut[gOff + 7], a22 = dGradBOut[gOff + 8];

      for (let c = 0; c < totalCoils; c++) {
        const off = c * nSeg * 3;
        for (let s = 0; s < nSeg; s++) {
          const s1 = (s + 1) % nSeg;
          const idx0 = off + s * 3;
          const idx1 = off + s1 * 3;
          const x0 = allPts[idx0], y0 = allPts[idx0 + 1], z0 = allPts[idx0 + 2];
          const x1 = allPts[idx1], y1 = allPts[idx1 + 1], z1 = allPts[idx1 + 2];
          const dlx = x1 - x0, dly = y1 - y0, dlz = z1 - z0;
          const lx = pref * dlx, ly = pref * dly, lz = pref * dlz;
          const dx = px - 0.5 * (x0 + x1);
          const dy = py - 0.5 * (y0 + y1);
          const dz = pz - 0.5 * (z0 + z1);
          const r2 = dx * dx + dy * dy + dz * dz;
          const invR = 1.0 / Math.sqrt(r2);
          const invR2 = invR * invR;
          const invR3 = invR2 * invR;
          const invR5 = invR3 * invR2;
          const invR7 = invR5 * invR2;

          const wx = ly * dz - lz * dy;
          const wy = lz * dx - lx * dz;
          const wz = lx * dy - ly * dx;

          // Adjoint w.r.t. w = L x d: from B (ab * invR3) and from gradB (-3 * invR5 * (A . d))
          const adx = a00 * dx + a01 * dy + a02 * dz;
          const ady = a10 * dx + a11 * dy + a12 * dz;
          const adz = a20 * dx + a21 * dy + a22 * dz;
          const awx = abx * invR3 - 3.0 * invR5 * adx;
          const awy = aby * invR3 - 3.0 * invR5 * ady;
          const awz = abz * invR3 - 3.0 * invR5 * adz;

          // Adjoint w.r.t. L from w = L x d: dL = d x aw, PLUS from direct (L x e_j) * invR3 in gradB
          // Direct term in gradB: lx*(a21 - a12) + ly*(a02 - a20) + lz*(a10 - a01) times invR3
          const alx = (dy * awz - dz * awy) + (a21 - a12) * invR3;
          const aly = (dz * awx - dx * awz) + (a02 - a20) * invR3;
          const alz = (dx * awy - dy * awx) + (a10 - a01) * invR3;

          // Adjoint w.r.t. d:
          // 1) from w = L x d: dd = aw x L
          // 2) from invR3 in B: -3 * invR5 * (ab . w) * d
          // 3) from invR3 in direct gradB: -3 * invR5 * (lx*(a21-a12) + ly*(a02-a20) + lz*(a10-a01)) * d
          // 4) from -3 * invR5 * w_i * d_j in gradB:
          //    w.r.t d_j: -3 * invR5 * (A^T . w)_j
          //    w.r.t invR5: +15 * invR7 * (w . A . d) * d
          const abDotW = abx * wx + aby * wy + abz * wz;
          const directDot = lx * (a21 - a12) + ly * (a02 - a20) + lz * (a10 - a01);
          const wAd = wx * adx + wy * ady + wz * adz;
          const radialCoeff = -3.0 * invR5 * (abDotW + directDot) + 15.0 * invR7 * wAd;

          const atwx = a00 * wx + a10 * wy + a20 * wz;
          const atwy = a01 * wx + a11 * wy + a21 * wz;
          const atwz = a02 * wx + a12 * wy + a22 * wz;

          const ad_x = (awy * lz - awz * ly) - 3.0 * invR5 * atwx + radialCoeff * dx;
          const ad_y = (awz * lx - awx * lz) - 3.0 * invR5 * atwy + radialCoeff * dy;
          const ad_z = (awx * ly - awy * lx) - 3.0 * invR5 * atwz + radialCoeff * dz;

          // d = p - 0.5*(r0 + r1) => dr0 += -0.5*ad, dr1 += -0.5*ad
          // L = pref*(r1 - r0) => dr0 += -pref*aL, dr1 += +pref*aL
          gradAllPts[idx0] += -pref * alx - 0.5 * ad_x;
          gradAllPts[idx0 + 1] += -pref * aly - 0.5 * ad_y;
          gradAllPts[idx0 + 2] += -pref * alz - 0.5 * ad_z;

          gradAllPts[idx1] += pref * alx - 0.5 * ad_x;
          gradAllPts[idx1 + 1] += pref * aly - 0.5 * ad_y;
          gradAllPts[idx1 + 2] += pref * alz - 0.5 * ad_z;

          dIScale += MU0_OVER_4PI * currentSign * I0 * (alx * dlx + aly * dly + alz * dlz);
        }
      }
    }
    gradOut[nDofs - 1] += dIScale;

    // 3. Engineering penalties: coil-coil separation across ALL distinct coils in the torus + coil-axis clearance
    if (wClear > 0) {
      // Compare every period-0 coil against every other coil across all field periods (captures wraparound & inner-torus collisions)
      const nPeriodCoils = 2 * nBase;
      const sepScale = wClear * 12.0;
      for (let i = 0; i < nPeriodCoils; i++) {
        const offI = i * nSeg * 3;
        for (let j = i + 1; j < totalCoils; j++) {
          const offJ = j * nSeg * 3;
          for (let a = 0; a < nSeg; a += 2) {
            const ia = offI + a * 3;
            const ax = allPts[ia], ay = allPts[ia + 1], az = allPts[ia + 2];
            for (let b = 0; b < nSeg; b += 2) {
              const ib = offJ + b * 3;
              const dx = ax - allPts[ib], dy = ay - allPts[ib + 1], dz = az - allPts[ib + 2];
              const d = Math.hypot(dx, dy, dz);
              if (d < minCoilCoilTarget && d > 1e-9) {
                const gap = minCoilCoilTarget - d;
                loss += sepScale * gap * gap;
                const g = (-2.0 * sepScale * gap) / d;
                gradAllPts[ia] += g * dx;
                gradAllPts[ia + 1] += g * dy;
                gradAllPts[ia + 2] += g * dz;
                gradAllPts[ib] -= g * dx;
                gradAllPts[ib + 1] -= g * dy;
                gradAllPts[ib + 2] -= g * dz;
              }
            }
          }
        }
      }

      // Coil-axis clearance for base coils (prevents coils collapsing into plasma)
      const axScale = wClear * 10.0;
      for (let c = 0; c < nBase; c++) {
        const offC = c * nSeg * 3;
        for (let s = 0; s < nSeg; s++) {
          const idx = offC + s * 3;
          const cx = basePts[idx], cy = basePts[idx + 1], cz = basePts[idx + 2];
          for (let p = 0; p < nEval; p++) {
            const dx = cx - target.axisPoints[p * 3];
            const dy = cy - target.axisPoints[p * 3 + 1];
            const dz = cz - target.axisPoints[p * 3 + 2];
            const d = Math.hypot(dx, dy, dz);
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
          const sBase = mir ? nSeg - 1 - s : s;
          gradBasePts[dstOff + sBase * 3] += rx;
          gradBasePts[dstOff + sBase * 3 + 1] += mir ? -ry : ry;
          gradBasePts[dstOff + sBase * 3 + 2] += mir ? -rz : rz;
        }
        coilIdx++;
      }
    }

    // 4. Max-curvature and length penalties on base coils via analytic r'(t), r''(t)
    const dt = TWO_PI / nSeg;
    const lenWeight = 0.4 + 0.6 * wClear;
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
          for (let k = 0; k < nModesPerCoord; k++) {
            gradOut[mOff + k] += g0 * basisVal[bRow + k] + g1 * basisD1[bRow + k] + g2 * basisD2[bRow + k];
          }
        }
      }
    }

    return { loss, bRelErr, gradBRelErr };
  };

  // Evaluate initial state
  const x = new Float64Array(xInit);
  const g = new Float64Array(nDofs);
  const initEval = valueAndGrad(x, g);
  const bInitialMag = new Float64Array(nEval);
  const bTargetMag = new Float64Array(nEval);
  for (let p = 0; p < nEval; p++) {
    bInitialMag[p] = Math.hypot(BPred[p * 3], BPred[p * 3 + 1], BPred[p * 3 + 2]);
    bTargetMag[p] = Math.hypot(target.BTarget[p * 3], target.BTarget[p * 3 + 1], target.BTarget[p * 3 + 2]);
  }

  // Limited-memory BFGS (m = 7) with backtracking Armijo line search
  const mem = 7;
  const sHist: Float64Array[] = [];
  const yHist: Float64Array[] = [];
  const rhoHist: number[] = [];
  const xTrial = new Float64Array(nDofs);
  const gTrial = new Float64Array(nDofs);
  const dir = new Float64Array(nDofs);
  const qVec = new Float64Array(nDofs);
  const alphaArr = new Float64Array(mem);

  let curLoss = initEval.loss;
  let curBRel = initEval.bRelErr;
  let curGradBRel = initEval.gradBRelErr;
  let itersDone = 0;
  let lbfgsConverged = false;
  let staleCount = 0;

  for (let iter = 0; iter < maxIter; iter++) {
    let gNorm2 = 0.0;
    for (let i = 0; i < nDofs; i++) gNorm2 += g[i] * g[i];
    if (gNorm2 < 1e-12) {
      lbfgsConverged = true;
      break;
    }

    // Two-loop L-BFGS recursion
    qVec.set(g);
    const hLen = sHist.length;
    for (let k = hLen - 1; k >= 0; k--) {
      let dot = 0.0;
      const sk = sHist[k];
      for (let i = 0; i < nDofs; i++) dot += sk[i] * qVec[i];
      const a = rhoHist[k] * dot;
      alphaArr[k] = a;
      const yk = yHist[k];
      for (let i = 0; i < nDofs; i++) qVec[i] -= a * yk[i];
    }

    let gamma = 1.0;
    if (hLen > 0) {
      const sLast = sHist[hLen - 1];
      const yLast = yHist[hLen - 1];
      let sy = 0.0, yy = 0.0;
      for (let i = 0; i < nDofs; i++) {
        sy += sLast[i] * yLast[i];
        yy += yLast[i] * yLast[i];
      }
      if (yy > 1e-20 && sy > 0) gamma = sy / yy;
    } else {
      gamma = Math.min(0.2, 0.08 / Math.sqrt(gNorm2));
    }

    for (let i = 0; i < nDofs; i++) dir[i] = gamma * qVec[i];
    for (let k = 0; k < hLen; k++) {
      let dot = 0.0;
      const yk = yHist[k];
      for (let i = 0; i < nDofs; i++) dot += yk[i] * dir[i];
      const beta = rhoHist[k] * dot;
      const sk = sHist[k];
      const diff = alphaArr[k] - beta;
      for (let i = 0; i < nDofs; i++) dir[i] += sk[i] * diff;
    }
    for (let i = 0; i < nDofs; i++) dir[i] = -dir[i];

    let slope = 0.0;
    for (let i = 0; i < nDofs; i++) slope += g[i] * dir[i];
    if (slope >= 0) {
      // Reset to steepest descent
      sHist.length = 0;
      yHist.length = 0;
      rhoHist.length = 0;
      const sc = Math.min(0.15, 0.05 / Math.sqrt(gNorm2));
      for (let i = 0; i < nDofs; i++) dir[i] = -sc * g[i];
      slope = -sc * gNorm2;
    }

    let step = 1.0;
    let accepted = false;
    let trialEval = initEval;
    for (let ls = 0; ls < 10; ls++) {
      for (let i = 0; i < nDofs; i++) xTrial[i] = x[i] + step * dir[i];
      trialEval = valueAndGrad(xTrial, gTrial);
      if (Number.isFinite(trialEval.loss) && trialEval.loss <= curLoss + 1e-4 * step * slope) {
        accepted = true;
        break;
      }
      step *= 0.45;
    }
    if (!accepted) break;

    const sVec = new Float64Array(nDofs);
    const yVec = new Float64Array(nDofs);
    let sy = 0.0;
    for (let i = 0; i < nDofs; i++) {
      sVec[i] = xTrial[i] - x[i];
      yVec[i] = gTrial[i] - g[i];
      sy += sVec[i] * yVec[i];
    }
    if (sy > 1e-16) {
      if (sHist.length >= mem) {
        sHist.shift();
        yHist.shift();
        rhoHist.shift();
      }
      sHist.push(sVec);
      yHist.push(yVec);
      rhoHist.push(1.0 / sy);
    }

    const relDrop = (curLoss - trialEval.loss) / Math.max(curLoss, 1e-12);
    x.set(xTrial);
    g.set(gTrial);
    curLoss = trialEval.loss;
    curBRel = trialEval.bRelErr;
    curGradBRel = trialEval.gradBRelErr;
    itersDone = iter + 1;

    if (relDrop < 1e-5) {
      staleCount++;
      if (staleCount >= 12 && curBRel < 0.008 && curGradBRel < 0.08) {
        lbfgsConverged = true;
        break;
      }
      if (staleCount >= 25) {
        break;
      }
    } else {
      staleCount = 0;
    }
  }

  // Re-evaluate final solution to populate BPred cleanly
  valueAndGrad(x, g);
  const bOptimizedMag = new Float64Array(nEval);
  for (let p = 0; p < nEval; p++) {
    bOptimizedMag[p] = Math.hypot(BPred[p * 3], BPred[p * 3 + 1], BPred[p * 3 + 2]);
  }

  // Sample final smooth 64-segment coils and analytic curvatures kappa(s)
  const nFinalSeg = 64;
  const finalCurrentA = currentSign * I0 * x[nDofs - 1];
  const baseCurvatures: Float64Array[] = [];
  const baseSmoothPts: Float32Array[] = [];
  let maxCurv = 0.0;

  for (let c = 0; c < nBase; c++) {
    const cDofOff = c * dofsPerCoil;
    const pts = new Float32Array(nFinalSeg * 3);
    const curvArr = new Float64Array(nFinalSeg);
    for (let s = 0; s < nFinalSeg; s++) {
      const t = (TWO_PI * s) / nFinalSeg;
      let px = 0.0, py = 0.0, pz = 0.0;
      let d1x = 0.0, d1y = 0.0, d1z = 0.0;
      let d2x = 0.0, d2y = 0.0, d2z = 0.0;
      const evalComp = (comp: number): [number, number, number] => {
        const mOff = cDofOff + comp * nModesPerCoord;
        let v = x[mOff];
        let v1 = 0.0;
        let v2 = 0.0;
        for (let m = 1; m <= M; m++) {
          const cm = Math.cos(m * t);
          const sm = Math.sin(m * t);
          const ac = x[mOff + 2 * m - 1];
          const bs = x[mOff + 2 * m];
          v += ac * cm + bs * sm;
          v1 += m * (-ac * sm + bs * cm);
          v2 += -m * m * (ac * cm + bs * sm);
        }
        return [v, v1, v2];
      };
      [px, d1x, d2x] = evalComp(0);
      [py, d1y, d2y] = evalComp(1);
      [pz, d1z, d2z] = evalComp(2);
      pts[s * 3] = px;
      pts[s * 3 + 1] = py;
      pts[s * 3 + 2] = pz;

      const sp = Math.hypot(d1x, d1y, d1z);
      const cx = d1y * d2z - d1z * d2y;
      const cy = d1z * d2x - d1x * d2z;
      const cz = d1x * d2y - d1y * d2x;
      const kVal = Math.hypot(cx, cy, cz) / Math.max(sp * sp * sp, 1e-12);
      curvArr[s] = kVal;
      if (kVal > maxCurv) maxCurv = kVal;
    }
    baseSmoothPts.push(pts);
    baseCurvatures.push(curvArr);
  }

  // Expand to full torus CoilFilament[]
  const coils: CoilFilament[] = [];
  let gIdx = 0;
  let lenSum = 0.0;
  for (let cp = 0; cp < nCopies; cp++) {
    const cs = copyCos[cp];
    const sn = copySin[cp];
    const mir = copyMirror[cp] === 1;
    const pIdx = Math.floor(cp / 2);
    for (let c = 0; c < nBase; c++) {
      const src = baseSmoothPts[c];
      const pts = new Float32Array(nFinalSeg * 3);
      for (let s = 0; s < nFinalSeg; s++) {
        const sSrc = mir ? nFinalSeg - 1 - s : s;
        const sx = src[sSrc * 3];
        const sy = mir ? -src[sSrc * 3 + 1] : src[sSrc * 3 + 1];
        const sz = mir ? -src[sSrc * 3 + 2] : src[sSrc * 3 + 2];
        pts[s * 3] = cs * sx - sn * sy;
        pts[s * 3 + 1] = sn * sx + cs * sy;
        pts[s * 3 + 2] = sz;
      }
      let len = 0.0;
      for (let s = 0; s < nFinalSeg; s++) {
        const s1 = (s + 1) % nFinalSeg;
        len += Math.hypot(
          pts[s1 * 3] - pts[s * 3],
          pts[s1 * 3 + 1] - pts[s * 3 + 1],
          pts[s1 * 3 + 2] - pts[s * 3 + 2]
        );
      }
      lenSum += len;
      coils.push({
        index: gIdx++,
        baseIndex: c,
        period: pIdx,
        mirrored: mir,
        currentA: finalCurrentA,
        lengthM: len,
        points: pts,
      });
    }
  }

  // Compute exact min coil-coil clearance across ALL distinct coil pairs and ALL vertices
  let minCcD2 = Number.POSITIVE_INFINITY;
  for (let i = 0; i < coils.length; i++) {
    const pi = coils[i].points;
    for (let j = i + 1; j < coils.length; j++) {
      const pj = coils[j].points;
      for (let a = 0; a < nFinalSeg; a++) {
        const ax = pi[a * 3], ay = pi[a * 3 + 1], az = pi[a * 3 + 2];
        for (let b = 0; b < nFinalSeg; b++) {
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
  let pNTheta = 0;
  let pNPhi = 0;

  if (target.plasmaBoundary) {
    pNTheta = 14;
    pNPhi = 14;
    const pGrid = evaluateVmecSurface(target.plasmaBoundary, nfp, pNTheta, pNPhi, false);
    const nP = pNTheta * pNPhi;
    plasmaBnGrid = new Float32Array(nP);
    const prefF = MU0_OVER_4PI * finalCurrentA;
    let sumArea = 0.0, sumB = 0.0;
    const bnTmp = new Float64Array(nP);
    for (let p = 0; p < nP; p++) {
      const px = pGrid.gamma[p * 3], py = pGrid.gamma[p * 3 + 1], pz = pGrid.gamma[p * 3 + 2];
      const nx = pGrid.unitNormal[p * 3], ny = pGrid.unitNormal[p * 3 + 1], nz = pGrid.unitNormal[p * 3 + 2];
      let bx = 0.0, by = 0.0, bz = 0.0;
      for (let c = 0; c < totalCoils; c++) {
        const pts = coils[c].points;
        for (let s = 0; s < nFinalSeg; s++) {
          const s1 = (s + 1) % nFinalSeg;
          const x0 = pts[s * 3], y0 = pts[s * 3 + 1], z0 = pts[s * 3 + 2];
          const x1 = pts[s1 * 3], y1 = pts[s1 * 3 + 1], z1 = pts[s1 * 3 + 2];
          const dx = px - 0.5 * (x0 + x1), dy = py - 0.5 * (y0 + y1), dz = pz - 0.5 * (z0 + z1);
          const r2 = dx * dx + dy * dy + dz * dz;
          if (r2 < minCpDist) minCpDist = r2;
          const invR3 = 1.0 / (r2 * Math.sqrt(r2));
          const lx = prefF * (x1 - x0), ly = prefF * (y1 - y0), lz = prefF * (z1 - z0);
          bx += (ly * dz - lz * dy) * invR3;
          by += (lz * dx - lx * dz) * invR3;
          bz += (lx * dy - ly * dx) * invR3;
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
      const pts = baseSmoothPts[c];
      for (let s = 0; s < nFinalSeg; s++) {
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
  if (curBRel > 0.03) {
    warnings.push(
      `On-axis |B| error ${(100 * curBRel).toFixed(2)}% exceeds 3% target. Try more coils/hp or higher Fourier order.`
    );
  }
  if (curGradBRel > 0.15) {
    warnings.push(
      `On-axis grad B error ${(100 * curGradBRel).toFixed(1)}% exceeds 15% target.`
    );
  }
  if (plasmaBnOverB !== null && plasmaBnOverB > 0.05) {
    warnings.push(
      `Plasma surface <|B.n|>/<|B|> = ${(100 * plasmaBnOverB).toFixed(2)}% exceeds 5% target.`
    );
  }
  if (minCcDist < 0.05) {
    warnings.push(
      `Minimum coil-to-coil gap ${(1000 * minCcDist).toFixed(1)} mm is below 50 mm. Increase clearance weight or reduce coils/hp.`
    );
  }
  if (minCpDist < 0.05) {
    warnings.push(
      `Minimum coil-to-plasma gap ${(1000 * minCpDist).toFixed(1)} mm is below 50 mm. Increase coil radius.`
    );
  }
  if (maxCurv > kappaMax * 1.05) {
    warnings.push(
      `Peak coil curvature ${maxCurv.toFixed(2)} /m exceeds target kappa_max = ${kappaMax.toFixed(1)} /m. Increase curvature weight.`
    );
  }
  const hasQualityWarning = warnings.length > 0;
  if (!lbfgsConverged) {
    const stopMsg =
      itersDone >= maxIter
        ? `The optimizer stopped early at the ${maxIter}-iteration cap. The coils are usable as a starting point; refine them further in ESSOS.`
        : staleCount >= 25
          ? `The optimizer stopped early after ${itersDone} iterations. The coils are usable as a starting point; refine them further in ESSOS.`
          : `The optimizer stopped early during step-size search at iteration ${itersDone}. The coils are usable as a starting point; refine them further in ESSOS.`;
    if (hasQualityWarning) {
      warnings.push(stopMsg);
    } else {
      // Quality and clearance targets hold, so keep warnings clean while surfacing optimizer nonconvergence transparently
      physicsNotes.push(stopMsg);
    }
  }
  const converged = lbfgsConverged && warnings.length === 0;

  return {
    status: "ok",
    converged,
    warnings,
    physicsNotes,
    excludedPlasmaCurrent: hasCurrent,
    excludedPlasmaPressure: hasPressure,
    nfp,
    coilsPerHalfPeriod: nBase,
    totalCoils,
    fourierOrder: M,
    coilRadius,
    maxCurvatureTarget: kappaMax,
    initialBRelError: initEval.bRelErr,
    finalBRelError: curBRel,
    initialGradBRelError: initEval.gradBRelErr,
    finalGradBRelError: curGradBRel,
    finalJetError: Math.sqrt(0.5 * (curBRel * curBRel + curGradBRel * curGradBRel)),
    plasmaBnOverB,
    maxCurvature: maxCurv,
    meanCoilLength: lenSum / totalCoils,
    minCoilPlasmaDistance: minCpDist,
    minCoilCoilDistance: minCcDist,
    coilCurrentA: finalCurrentA,
    iterations: itersDone,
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
