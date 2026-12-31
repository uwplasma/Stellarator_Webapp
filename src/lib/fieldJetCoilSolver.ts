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
import {
  axisFieldTerm,
  axisSecondTerm,
  COIL_TERMS,
  coilDistanceTerm,
  curvatureTerm,
  forceTerm,
  isCoilLimit,
  keepOut,
  lengthTerm,
  LimitPenalty,
  meanSquaredCurvatureTerm,
  normalFieldTerm,
  limitRatio,
  plasmaDistanceTerm,
  smallestDistance,
  type CoilMethod,
  type CoilObjectives,
  type CoilState,
  type CoilTermId,
  type AxisSecondDerivatives,
  type KeepOut,
} from "./coilObjectives";
import { minimizeLbfgs, type MinimizeResult } from "./lbfgs";
import type { NearAxisResult } from "./nearAxisMath";
import type { NearAxisQiResult } from "./nearAxisQi";
import { axisSecondDerivativesQs, computeAxisFieldJetQs, type NearAxisSecondOrderResult } from "./nearAxisSecondOrder";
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
  /** Second derivatives, for designs of second order. */
  second?: AxisSecondDerivatives;
  /** Plasma minor radius [m]. */
  plasmaRadius: number;
  /** Optional plasma VMEC boundary for discrete B.n/|B| and coil-plasma clearance checks. */
  plasmaBoundary?: VmecBoundaryData;
}

/** What the coils are for: the normal field on a given surface, or the field on the magnetic axis. */
export type CoilPurpose = "surface" | "axis";

export interface FieldJetCoilInput {
  target: NearAxisFieldJetTarget;
  /** Default: "surface". Without a surface it is always "axis". */
  purpose?: CoilPurpose;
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
  /** Points per coil, a multiple of 32. Default 64. */
  pointsPerCoil?: number;
  /** Terms, weights and limits. Default: defaultCoilObjectives(input). */
  objectives?: CoilObjectives;
  method?: CoilMethod;
  /** Unknowns of earlier coils to go on from, for the same design and number of coils. */
  start?: { dofs: Float64Array; fourierOrder: number };
  /**
   * When true (default), configurations with finite I2 or p2 still produce external
   * vacuum modular coils by projecting out any on-axis plasma-current curl component
   * and returning plain-English physicsNotes explaining the vacuum approximation.
   * Set false to strictly reject non-vacuum equilibria.
   */
  allowVacuumApproximation?: boolean;
}

/** State of the search after some steps, for the plot of the run. */
export interface CoilRunPoint {
  iteration: number;
  /** <|B.n|>/<|B|> on the points used by the solver, or null without a plasma surface. */
  bnOverB: number | null;
  axisField: number;
  axisGradient: number;
  axisSecond: number | null;
  /** For each limit in use, how far it is used: 1 at the limit, above 1 if broken. */
  limitUse: Partial<Record<CoilTermId, number>>;
}

export interface CoilLimitStatus {
  id: CoilTermId;
  value: number;
  limit: number;
  /** Within one percent of the limit. */
  met: boolean;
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
  /** Relative error of the second derivatives on the axis, or null if they are not an objective. */
  finalSecondError: number | null;
  /** Discrete plasma <|B.n|>/<|B|> if plasmaBoundary was provided. */
  plasmaBnOverB: number | null;
  /** Maximum coil curvature across all base coils [1/m]. */
  maxCurvature: number;
  /** Mean single coil perimeter [m]. */
  meanCoilLength: number;
  /** Minimum distance from the coils to the plasma surface, or to the axis less the plasma radius [m]. */
  minCoilPlasmaDistance: number;
  /** Minimum coil-to-coil distance between points [m]. reached.coilDistance is finer. */
  minCoilCoilDistance: number;
  /** Coil current per filament [A]. */
  coilCurrentA: number;
  /** L-BFGS iterations completed, over all Fourier orders. */
  iterations: number;
  /** Fourier order of these coils. Lower than fourierOrder when the higher orders gave no better coils. */
  keptOrder: number;
  /** Minimized value: field errors plus penalties. */
  minimizedValue: number;
  /** What the search started from. */
  startedFrom: "circles" | "coils";
  /** The coils are still those of the start. */
  isStart?: boolean;
  method: CoilMethod;
  objectives: CoilObjectives;
  /** Value of every quantity that can have a limit, in SI units (normalField: B.n/B). */
  reached: Partial<Record<CoilTermId, number>>;
  /** The limits in use. */
  limits: CoilLimitStatus[];
  /** Fourier coefficients of the base coils and the current, to go on from these coils. */
  dofs: Float64Array;
  history: CoilRunPoint[];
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
const PLASMA_DISTANCE_WEIGHT = 15;
const LENGTH_WEIGHT = 10;
/** Augmented Lagrangian: most rounds, steps per round, and the violation at which it stops. */
const MAX_ROUNDS = 30;
const ROUND_STEPS = 150;
const ROUND_TOLERANCE = 0.005;
const ROUND_FALL = 1e-3;
const NORMAL_LIMIT_WEIGHT = 0.01;
/** Points per coil for the Biot-Savart sums, which converge fast. */
const FIELD_POINTS = 32;
/** Points per given axis point, and per coil, where a distance is measured. */
const AXIS_REFINEMENT = 8;
const DISTANCE_POINTS = 256;
/** A limit counts as met within this relative distance. */
const LIMIT_TOLERANCE = 0.01;
/** Time between intermediate results [ms]. */
const PROGRESS_INTERVAL = 250;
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
    /** Second-order solution on the same grid. Used in vacuum only, where coils make the whole field. */
    r2?: NearAxisSecondOrderResult | null;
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
  const full =
    options.r2?.status === "ok" && !qiSol && I2Val === 0 && p2Val === 0
      ? axisSecondDerivativesQs(sol as NearAxisResult, options.r2, B0Ref)
      : null;
  const second = { normals: axisNormals, binormals: axisBinormals, nnn: new Float64Array(nEval), nnb: new Float64Array(nEval), norm2: 0.0 };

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

    if (full) {
      second.nnn[k] = full.nnn[idx];
      second.nnb[k] = full.nnb[idx];
      second.norm2 += 4.0 * (second.nnn[k] ** 2 + second.nnb[k] ** 2);
    }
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
    second: full ? second : undefined,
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
/** Points of one field period together with those of the periods next to it. */
function withNeighbourPeriods(points: ArrayLike<number>, nfp: number): Float64Array {
  const turns = nfp === 1 ? [0] : nfp === 2 ? [0, 1] : [-1, 0, 1];
  const out = new Float64Array(turns.length * points.length);
  turns.forEach((turn, copy) => {
    const c = Math.cos((turn * TWO_PI) / nfp);
    const s = Math.sin((turn * TWO_PI) / nfp);
    for (let i = 0; i < points.length; i += 3) {
      const k = copy * points.length + i;
      out[k] = c * points[i] - s * points[i + 1];
      out[k + 1] = s * points[i] + c * points[i + 1];
      out[k + 2] = points[i + 2];
    }
  });
  return out;
}

/** The axis around the whole torus, with AXIS_REFINEMENT points for each given point. */
function finerAxis(points: Float64Array, nfp: number): Float64Array {
  const n = points.length / 3;
  const at = (k: number): [number, number, number] => {
    const i = 3 * (k % n);
    const c = Math.cos((Math.floor(k / n) * TWO_PI) / nfp);
    const s = Math.sin((Math.floor(k / n) * TWO_PI) / nfp);
    return [c * points[i] - s * points[i + 1], s * points[i] + c * points[i + 1], points[i + 2]];
  };
  const out = new Float64Array(n * nfp * AXIS_REFINEMENT * 3);
  for (let k = 0; k < n * nfp * AXIS_REFINEMENT; k++) {
    const w = (k % AXIS_REFINEMENT) / AXIS_REFINEMENT;
    const a = at(Math.floor(k / AXIS_REFINEMENT));
    const b = at(Math.floor(k / AXIS_REFINEMENT) + 1);
    for (let i = 0; i < 3; i++) out[3 * k + i] = (1.0 - w) * a[i] + w * b[i];
  }
  return out;
}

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

/**
 * Terms, weights and limits that give good coils on the designs of the database. The distances and the
 * curvature enter relative to their limits, so the weights have no units.
 */
export function defaultCoilObjectives(
  input: {
    target: Pick<NearAxisFieldJetTarget, "nfp" | "B0" | "axisLength" | "plasmaRadius" | "plasmaBoundary" | "second">;
  } & Pick<
    FieldJetCoilInput,
    | "coilsPerHalfPeriod"
    | "coilRadius"
    | "maxCurvatureTarget"
    | "curvatureWeight"
    | "clearanceWeight"
    | "gradBWeight"
    | "maxCoilLength"
    | "purpose"
  >
): CoilObjectives {
  const forSurface = Boolean(input.target.plasmaBoundary) && input.purpose !== "axis";
  const { target, coilRadius, maxCurvatureTarget: kappa } = input;
  const totalCoils = 2 * target.nfp * input.coilsPerHalfPeriod;
  const coilGap = Math.min(0.14, 0.55 * (target.axisLength / totalCoils));
  const coilCurrent = (target.B0 * target.axisLength) / (MU0 * totalCoils);
  const useSecond = !forSurface && Boolean(target.second);
  // The second derivatives pull the coils towards the plasma, so the limits then need more weight to hold
  const hold = useSecond ? 100 : 1;
  return {
    normalField: { on: forSurface, weight: NORMAL_FIELD_WEIGHT, limit: 0.005 },
    axisField: { on: !forSurface, weight: 1, limit: 0 },
    axisGradient: { on: !forSurface, weight: input.gradBWeight ?? 0.35, limit: 0 },
    axisSecond: { on: useSecond, weight: 0.015, limit: 0 },
    length: { on: true, weight: LENGTH_WEIGHT, limit: input.maxCoilLength ?? DEFAULT_LENGTH_FACTOR * TWO_PI * coilRadius },
    curvature: { on: true, weight: hold * 0.25 * input.curvatureWeight * kappa * kappa, limit: kappa },
    meanSquaredCurvature: { on: false, weight: 1, limit: 8 },
    coilDistance: { on: true, weight: hold * input.clearanceWeight * COIL_SPACING_WEIGHT * coilGap * coilGap, limit: coilGap },
    plasmaDistance: {
      on: true,
      weight: hold * input.clearanceWeight * PLASMA_DISTANCE_WEIGHT,
      limit: Math.max(0.08, 0.65 * coilRadius - target.plasmaRadius),
    },
    force: { on: false, weight: 1, limit: 0.5 * target.B0 * coilCurrent },
  };
}

export function solveFieldJetCoils(
  input: FieldJetCoilInput,
  /** Called after each Fourier order with the best coils so far. */
  onOrder?: (best: FieldJetCoilResult, order: number) => void,
  /** Called about four times per second with the present coils. */
  onProgress?: (present: FieldJetCoilResult) => void
): FieldJetCoilResult {
  const t0 = performance.now();
  const target = input.target;
  const nfp = Math.max(1, Math.round(target.nfp));
  const nBase = Math.max(2, Math.min(8, Math.round(input.coilsPerHalfPeriod)));
  const M = Math.max(2, Math.min(6, Math.round(input.fourierOrder)));
  const coilRadius = Math.max(0.12, Math.min(0.85, input.coilRadius));
  const method = input.method ?? "weighted";
  const objectives = structuredClone(input.objectives ?? defaultCoilObjectives({ ...input, coilsPerHalfPeriod: nBase, coilRadius }));
  if (!target.plasmaBoundary) objectives.normalField.on = false;
  const inUse = (id: CoilTermId) => objectives[id].on && objectives[id].weight > 0;
  const kappaMax = objectives.curvature.limit;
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
      startedFrom: "circles",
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
      finalSecondError: null,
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
      method,
      objectives,
      reached: {},
      limits: [],
      dofs: new Float64Array(0),
      history: [],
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
  const nSeg = input.pointsPerCoil ?? 64;
  const fieldEvery = nSeg / FIELD_POINTS;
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
  const state: CoilState = {
    nBase, nSeg, fieldEvery, basePts, baseD1, baseD2, gradBasePts, gradBaseD1, gradBaseD2, allPts, allD1, gradAllPts, gradAllD1,
  };
  const axisTarget = { B: target.BTarget, gradB: effGradBTarget };
  const axisWeights: [number, number] = [
    inUse("axisField") ? objectives.axisField.weight * invBNorm2 : 0.0,
    inUse("axisGradient") ? objectives.axisGradient.weight * invGradBNorm2 : 0.0,
  ];
  // The current is free only while the field on the axis is a target. Otherwise, or with a limit on B.n, a
  // small current would do well, so it keeps the value that Ampere's law gives for the field on the axis.
  let freeCurrent = inUse("axisField") || inUse("axisGradient");
  const axisFit = { B: new Float64Array(nEval * 3), bDiff2: 0.0, gradBDiff2: 0.0, dScale: 0.0 };

  let secondErr = 0.0;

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
    for (let p = 0; p < nSurf; p++) surfWeight[p] /= area * target.B0 * target.B0;
  }

  const pNTheta = target.plasmaBoundary ? CHECK_N_THETA : 0;
  const pNPhi = target.plasmaBoundary ? 2 * nBase * CHECK_N_PHI_PER_COIL : 0;
  const pGrid = target.plasmaBoundary && evaluateVmecSurface(target.plasmaBoundary, nfp, pNTheta, pNPhi, false);
  const plasma: KeepOut = pGrid
    ? keepOut(withNeighbourPeriods(pGrid.gamma, nfp), pNTheta)
    : keepOut(finerAxis(target.axisPoints, nfp), AXIS_REFINEMENT, target.plasmaRadius);

  const limitSizes: Partial<Record<CoilTermId, number>> = {
    normalField: 1,
    length: nBase,
    curvature: nBase * nSeg,
    meanSquaredCurvature: nBase,
    coilDistance: nBase * nSeg * totalCoils * nSeg,
    plasmaDistance: (nBase * nSeg * plasma.points.length) / 3,
    force: nBase * nSeg,
  };
  const penalties = new Map<CoilTermId, LimitPenalty>();
  for (const { id, kind } of COIL_TERMS) {
    if (kind === "limit" && inUse(id)) penalties.set(id, new LimitPenalty(objectives[id].weight, limitSizes[id] ?? 1));
  }
  // B.n/B as a limit: root mean square on the solver points, scaled so that the mean on the check grid is right
  const scratchPts = new Float64Array(allPts.length);
  const scratchD1 = new Float64Array(allPts.length);
  let bnMeanToRms = 1.25;
  // The curves bulge a little beyond the segments between the points. The augmented Lagrangian corrects for it
  const bulge = { coilDistance: 1.0, plasmaDistance: 1.0 };
  const reached: Partial<Record<CoilTermId, number>> = {};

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
    const pref = MU0_OVER_4PI * currentSign * I0 * iScale * (TWO_PI / FIELD_POINTS);

    // 1. Field and field gradient on the axis
    axisFieldTerm(target.axisPoints, axisTarget, axisWeights, pref, allPts, allD1, 3 * fieldEvery, gradAllPts, gradAllD1, axisFit);
    bRelErr = Math.sqrt(axisFit.bDiff2 * invBNorm2);
    gradBRelErr = Math.sqrt(axisFit.gradBDiff2 * invGradBNorm2);
    let loss = axisFit.bDiff2 * axisWeights[0] + axisFit.gradBDiff2 * axisWeights[1];
    let dIScale = axisFit.dScale / iScale;

    if (target.second && inUse("axisSecond")) {
      const { weight } = objectives.axisSecond;
      const { error2, dScale } = axisSecondTerm(
        target.axisPoints, target.second, weight, pref, allPts, allD1, 3 * fieldEvery, gradAllPts, gradAllD1
      );
      secondErr = Math.sqrt(error2);
      loss += weight * error2;
      dIScale += dScale / iScale;
    }

    // 2. Normal field on the plasma surface
    if (surface && inUse("normalField")) {
      const bnLimit = penalties.get("normalField");
      scratchPts.fill(0.0);
      scratchD1.fill(0.0);
      const bn2 = normalFieldTerm(surface, surfWeight, pref, allPts, allD1, 3 * fieldEvery, scratchPts, scratchD1);
      reached.normalField = Math.sqrt(bn2) / bnMeanToRms;
      let factor = objectives.normalField.weight;
      if (bnLimit) {
        const limit2 = (objectives.normalField.limit * bnMeanToRms) ** 2;
        factor = bnLimit.add(0, bn2 / limit2 - 1.0, 1.0) / limit2;
      } else {
        loss += factor * bn2;
      }
      for (let i = 0; i < scratchPts.length; i++) {
        gradAllPts[i] += factor * scratchPts[i];
        gradAllD1[i] += factor * scratchD1[i];
      }
      dIScale += (2.0 * factor * bn2) / iScale;
    }

    // 3. Limits
    for (const [id, penalty] of penalties) {
      const limit = objectives[id].limit;
      if (id === "length") reached[id] = lengthTerm(state, limit, penalty);
      else if (id === "curvature") reached[id] = curvatureTerm(state, limit, penalty);
      else if (id === "meanSquaredCurvature") reached[id] = meanSquaredCurvatureTerm(state, limit, penalty);
      else if (id === "coilDistance") reached[id] = coilDistanceTerm(state, limit * bulge.coilDistance, penalty);
      else if (id === "plasmaDistance") reached[id] = plasmaDistanceTerm(state, plasma, limit * bulge.plasmaDistance, penalty);
      else if (id === "force") {
        const { largest, dScale } = forceTerm(state, pref, currentSign * I0 * iScale, limit, penalty);
        reached[id] = largest;
        dIScale += dScale / iScale;
      }
      loss += penalty.value;
      penalty.value = 0.0;
    }
    if (freeCurrent) gradOut[nDofs - 1] = dIScale;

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

    // Project vertex/derivative adjoints back onto Fourier DOFs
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

  const x = new Float64Array(xInit);
  const g = new Float64Array(nDofs);
  valueAndGrad(x, g);
  let alongTarget = 0.0;
  for (let i = 0; i < nEval * 3; i++) alongTarget += axisFit.B[i] * target.BTarget[i];
  if (alongTarget < 0) {
    currentSign = -1.0;
    valueAndGrad(x, g);
  }
  const history: CoilRunPoint[] = [];
  const old = input.start?.dofs;
  const oldModes = 2 * (input.start?.fourierOrder ?? 0) + 1;
  const goesOn = old !== undefined && old.length === nBase * 3 * oldModes + 1;
  if (old && goesOn) {
    for (let c = 0; c < 3 * nBase; c++) {
      for (let k = 0; k < nModesPerCoord; k++) x[c * nModesPerCoord + k] = k < oldModes ? old[c * oldModes + k] : 0.0;
    }
    x[nDofs - 1] = freeCurrent ? old[old.length - 1] : 1.0;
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

  /** Smallest distances of the present curves, from finer points on the coils. */
  const measureDistances = (): { coilDistance: number; plasmaDistance: number } => {
    const base = new Float64Array(nBase * DISTANCE_POINTS * 3);
    for (let i = 0; i < base.length; i++) {
      const comp = i % 3;
      const point = (i - comp) / 3;
      const off = (Math.floor(point / DISTANCE_POINTS) * 3 + comp) * nModesPerCoord;
      const t = (TWO_PI * point) / DISTANCE_POINTS;
      base[i] = x[off];
      for (let m = 1; m <= M; m++) base[i] += x[off + 2 * m - 1] * Math.cos(m * t) + x[off + 2 * m] * Math.sin(m * t);
    }
    const all = new Float64Array(nCopies * base.length);
    for (let cp = 0; cp < nCopies; cp++) {
      const flip = copyMirror[cp] === 1 ? -1.0 : 1.0;
      for (let i = 0; i < base.length; i += 3) {
        const k = cp * base.length + i;
        all[k] = copyCos[cp] * base[i] - copySin[cp] * flip * base[i + 1];
        all[k + 1] = copySin[cp] * base[i] + copyCos[cp] * flip * base[i + 1];
        all[k + 2] = flip * base[i + 2];
      }
    }
    const near = smallestDistance(base, plasma);
    let plasmaDistance = near.distance;
    if (pGrid) {
      // The nearest grid point is a little to the side. Its tangent plane gives the distance to the surface
      const turned = near.to % (pNTheta * pNPhi);
      const q = plasma.points.subarray(3 * near.to, 3 * near.to + 3);
      const g = pGrid.gamma.subarray(3 * turned, 3 * turned + 3);
      const n = pGrid.unitNormal.subarray(3 * turned, 3 * turned + 3);
      const angle = Math.atan2(q[1], q[0]) - Math.atan2(g[1], g[0]);
      const normal = [Math.cos(angle) * n[0] - Math.sin(angle) * n[1], Math.sin(angle) * n[0] + Math.cos(angle) * n[1], n[2]];
      // Negative inside the plasma
      plasmaDistance = normal.reduce((sum, v, k) => sum + v * (base[3 * near.from + k] - q[k]), 0.0);
    }
    return { coilDistance: smallestDistance(base, keepOut(all, DISTANCE_POINTS), DISTANCE_POINTS).distance, plasmaDistance };
  };

  // Coils, checks and texts for the current x
  const describe = (order: number, run: MinimizeResult): FieldJetCoilResult => {
    valueAndGrad(x, g);
    const bOptimizedMag = new Float64Array(nEval);
    for (let p = 0; p < nEval; p++) {
      bOptimizedMag[p] = Math.hypot(axisFit.B[p * 3], axisFit.B[p * 3 + 1], axisFit.B[p * 3 + 2]);
    }

    const finalCurrentA = currentSign * I0 * x[nDofs - 1];
    const fieldPref = MU0_OVER_4PI * finalCurrentA * (TWO_PI / FIELD_POINTS);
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
    let plasmaBnGrid = new Float32Array(0);

    if (pGrid) {
      const nP = pGrid.areaElement.length;
      plasmaBnGrid = new Float32Array(nP);
      // All coil points here, more than in the objective, so that a fit to its points shows
      const pref = fieldPref / fieldEvery;
      let sumArea = 0.0, sumB = 0.0;
      const bnTmp = new Float64Array(nP);
      for (let p = 0; p < nP; p++) {
        const px = pGrid.gamma[p * 3], py = pGrid.gamma[p * 3 + 1], pz = pGrid.gamma[p * 3 + 2];
        const nx = pGrid.unitNormal[p * 3], ny = pGrid.unitNormal[p * 3 + 1], nz = pGrid.unitNormal[p * 3 + 2];
        let bx = 0.0, by = 0.0, bz = 0.0;
        for (let i = 0; i < allPts.length; i += 3) {
          const dx = px - allPts[i], dy = py - allPts[i + 1], dz = pz - allPts[i + 2];
          const r2 = dx * dx + dy * dy + dz * dz;
          const f = pref / (r2 * Math.sqrt(r2));
          bx += f * (allD1[i + 1] * dz - allD1[i + 2] * dy);
          by += f * (allD1[i + 2] * dx - allD1[i] * dz);
          bz += f * (allD1[i] * dy - allD1[i + 1] * dx);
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
    }

    const minCcDist = Math.sqrt(minCcD2);
    const curves = measureDistances();
    const warnings: string[] = [];
    if (inUse("axisField") && bRelErr > 0.03) {
      warnings.push(
        `The field error on the axis is ${(100 * bRelErr).toFixed(2)}%, above 3%. Try more coils per half period or a higher Fourier order.`
      );
    }
    if (inUse("axisGradient") && gradBRelErr > 0.15) {
      warnings.push(
        `The error of the field gradient on the axis is ${(100 * gradBRelErr).toFixed(1)}%, above 15%.`
      );
    }
    if (inUse("normalField") && plasmaBnOverB !== null && plasmaBnOverB > 0.05) {
      warnings.push(
        `B·n/B on the plasma surface is ${(100 * plasmaBnOverB).toFixed(2)}%, above 5%.`
      );
    }
    if (curves.coilDistance < MIN_COIL_GAP_M) {
      warnings.push(
        `Minimum coil-to-coil gap ${(1000 * curves.coilDistance).toFixed(1)} mm is below 50 mm. Raise the weight of "Distance between coils" or use fewer coils per half period.`
      );
    }
    if (curves.plasmaDistance < MIN_COIL_GAP_M) {
      warnings.push(
        `Minimum coil-to-plasma gap ${(1000 * curves.plasmaDistance).toFixed(1)} mm is below 50 mm. Raise the coil radius or the weight of "Distance to the plasma".`
      );
    }
    const longest = Math.max(...coils.map((c) => c.lengthM));
    const lengthTarget = inUse("length") ? objectives.length.limit : Number.POSITIVE_INFINITY;
    if (longest > 1.01 * lengthTarget) {
      warnings.push(`The longest coil is ${longest.toFixed(2)} m, above the ${lengthTarget.toFixed(2)} m limit.`);
    }
    if (maxCurv > kappaMax * 1.05) {
      warnings.push(
        `Peak coil curvature ${maxCurv.toFixed(2)} /m is above the ${kappaMax.toFixed(1)} /m limit. Raise the weight of "Largest curvature".`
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

    // Without a penalty these terms only return the value
    const none = new LimitPenalty(0.0, 0);
    const values: Partial<Record<CoilTermId, number>> = {
      normalField: plasmaBnOverB ?? undefined,
      length: longest,
      curvature: maxCurv,
      meanSquaredCurvature: meanSquaredCurvatureTerm(state, Number.POSITIVE_INFINITY, none),
      ...curves,
      force: forceTerm(state, fieldPref, finalCurrentA, Number.POSITIVE_INFINITY, none).largest,
    };
    const limits = COIL_TERMS.filter(({ id }) => isCoilLimit(id, objectives[id], method) && objectives[id].weight > 0).map(
      ({ id }) => {
        const value = values[id] ?? Number.NaN;
        const limit = objectives[id].limit;
        return { id, value, limit, met: limitRatio(id, value, limit) <= 1.0 + LIMIT_TOLERANCE };
      }
    );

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
      finalSecondError: target.second && inUse("axisSecond") ? secondErr : null,
      finalJetError: Math.sqrt(0.5 * (bRelErr * bRelErr + gradBRelErr * gradBRelErr)),
      plasmaBnOverB,
      maxCurvature: maxCurv,
      meanCoilLength: lenSum / totalCoils,
      minCoilPlasmaDistance: curves.plasmaDistance,
      minCoilCoilDistance: minCcDist,
      coilCurrentA: finalCurrentA,
      iterations: totalIterations,
      keptOrder: order,
      minimizedValue: run.value,
      startedFrom: goesOn ? "coils" : "circles",
      method,
      objectives,
      reached: values,
      limits,
      dofs: x.slice(),
      history,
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

  /**
   * Augmented Lagrangian from the present coils: search, move the shifts by what each limit is broken, repeat.
   * Weights rise only for limits that do not improve. Returns the last coils that meet all limits, or else
   * the coils that miss the limits by the least, which can be the ones at the start.
   */
  const meetLimits = (atStart: FieldJetCoilResult): FieldJetCoilResult => {
    if (isCoilLimit("normalField", objectives.normalField, method) && inUse("normalField")) {
      penalties.set("normalField", new LimitPenalty(NORMAL_LIMIT_WEIGHT, 1));
      freeCurrent = false;
      x[nDofs - 1] = 1.0;
    }
    /** Relative amount by which a value breaks its limit. */
    const excess = (id: CoilTermId, value = Number.NaN): number => limitRatio(id, value, objectives[id].limit) - 1.0;
    let present = describe(M, {
      value: valueAndGrad(x, g),
      iterations: 0,
      stop: totalIterations < maxIter ? "converged" : "cap",
    });
    matchNormalField(present);
    const worstExcess = (r: FieldJetCoilResult) => Math.max(0.0, ...r.limits.map((l) => excess(l.id, l.value)));
    let best = present.limits.every((l) => l.met) ? present : null;
    /** How far all limits together are missed. Logarithms keep a distance close to zero from hiding the others. */
    const missedBy = (r: FieldJetCoilResult) =>
      r.limits.reduce((sum, l) => sum + (l.met ? 0.0 : Math.log(1.0 + excess(l.id, l.value))), 0.0);
    let closest = missedBy(present) <= missedBy(atStart) ? present : atStart;
    let settled = 0;
    let leastWorst = Number.POSITIVE_INFINITY;
    let stalled = 0;
    for (let round = 0; round < MAX_ROUNDS && settled < 2 && stalled < 4 && totalIterations < maxIter; round++) {
      for (const id of ["coilDistance", "plasmaDistance"] as const) {
        const ratio = (reached[id] ?? 1.0) / (present.reached[id] ?? 1.0);
        if (penalties.has(id) && excess(id, reached[id]) > -0.1) bulge[id] = Math.min(1.03, Math.max(1.0, ratio));
      }
      for (const penalty of penalties.values()) penalty.updateShifts(() => valueAndGrad(x, g));
      const before = { ...reached };
      present = search(M, ROUND_STEPS, ROUND_FALL);
      onOrder?.(present, M);
      if (present.limits.every((l) => l.met)) best = present;
      const worst = worstExcess(present);
      if (missedBy(present) < missedBy(closest)) closest = present;
      for (const [id, penalty] of penalties) {
        const now = excess(id, reached[id]);
        if (now > ROUND_TOLERANCE && !(now <= 0.5 * excess(id, before[id]) && now < Number.POSITIVE_INFINITY)) penalty.raiseWeight(3.0);
      }
      stalled = worst < 0.9 * leastWorst ? 0 : stalled + 1;
      leastWorst = Math.min(leastWorst, worst);
      settled = worst <= ROUND_TOLERANCE ? settled + 1 : 0;
    }
    return best ?? closest;
  };

  // Record the run and send the present coils from time to time
  const recordStep = (run: MinimizeResult, order: number) => {
    const iteration = totalIterations + run.iterations;
    if (iteration % 5 !== 0) return;
    const limitUse: CoilRunPoint["limitUse"] = {};
    // The search looks only at distances near the limit, so measure them here
    const present = penalties.has("coilDistance") || penalties.has("plasmaDistance") ? { ...reached, ...measureDistances() } : reached;
    for (const { id } of COIL_TERMS) {
      const value = present[id];
      if (value !== undefined && penalties.has(id)) {
        limitUse[id] = limitRatio(id, value, objectives[id].limit);
      }
    }
    const bnOverB = surface && inUse("normalField") ? (reached.normalField ?? null) : null;
    history.push({ iteration, bnOverB, axisField: bRelErr, axisGradient: gradBRelErr, axisSecond: target.second && inUse("axisSecond") ? secondErr : null, limitUse });
    if (onProgress && performance.now() - lastProgress > PROGRESS_INTERVAL) {
      onProgress({ ...describe(order, run), iterations: iteration });
      lastProgress = performance.now();
    }
  };
  /** The penalty uses the rms of B.n. Adjusts its limit to the mean. Only between searches, it changes the minimized value. */
  const matchNormalField = ({ plasmaBnOverB }: FieldJetCoilResult) => {
    if (plasmaBnOverB && reached.normalField) bnMeanToRms *= reached.normalField / plasmaBnOverB;
  };
  let lastProgress = performance.now();
  let totalIterations = 0;
  const search = (order: number, steps: number, progressFall?: number): FieldJetCoilResult => {
    activeModes = 2 * order + 1;
    const most = Math.min(steps, maxIter - totalIterations);
    const run = minimizeLbfgs(
      valueAndGrad,
      x,
      most,
      (iterations, value) => recordStep({ value, iterations, stop: "cap" }, order),
      progressFall
    );
    totalIterations += run.iterations;
    // A round of the augmented Lagrangian may end early, the next one goes on from there
    const isRound = progressFall !== undefined && totalIterations < maxIter;
    const result = describe(order, isRound ? { ...run, stop: "converged" } : run);
    matchNormalField(result);
    return result;
  };

  // Raise the Fourier order one step at a time, each time starting from the coils of the order below.
  // The minimized value then never goes up with the order. Coils of a higher order are kept only if
  // they do not raise B.n/B and stay within the limits (isNoWorse).
  const startDofs = x.slice(0, nDofs - 1);
  const atStart = method === "augmented" ? describe(M, { value: valueAndGrad(x, g), iterations: 0, stop: "converged" }) : null;
  const fieldError = (r: FieldJetCoilResult) =>
    inUse("axisField") || inUse("axisGradient")
      ? Math.hypot(r.finalBRelError, Math.sqrt(0.35) * r.finalGradBRelError, Math.sqrt(objectives.axisSecond.weight) * (r.finalSecondError ?? 0))
      : (r.plasmaBnOverB ?? 0);
  let kept: FieldJetCoilResult | null = null;
  let first: FieldJetCoilResult | null = null;
  const firstOrder = goesOn ? M : 2;
  let lastOrder = firstOrder;
  for (let order = firstOrder; order <= M && (order === firstOrder || totalIterations < maxIter); order++) {
    lastOrder = order;
    const next = search(order, maxIter);
    first ??= next;
    if (!kept || isNoWorse(next, kept, first, fieldError, inUse("curvature"), inUse("coilDistance") && inUse("plasmaDistance"))) kept = next;
    onOrder?.(kept, order);
  }
  if (atStart) kept = meetLimits(atStart);
  const result = kept as FieldJetCoilResult;
  result.iterations = totalIterations;
  result.isStart = startDofs.every((v, i) => v === result.dofs[i]);
  result.runtimeMs = performance.now() - t0;
  const missed = result.limits.filter((l) => !l.met);
  if (method === "augmented" && missed.length > 0) {
    result.converged = false;
    result.physicsNotes.push("No coils were found that meet all limits. The coils shown come closest.");
  }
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
 * Whether coils of a higher order can replace the coils kept so far. The field error (on the axis if that is an
 * objective, or else B.n/B) may not rise, with one percent allowed for the difference between surface grids. Curvature and distances may be 3 percent worse than the
 * limit, or than the coils of the first order if those break it. The first order is the reference for all
 * orders, so small rises cannot add up.
 */
function isNoWorse(
  next: FieldJetCoilResult,
  kept: FieldJetCoilResult,
  first: FieldJetCoilResult,
  fieldError: (r: FieldJetCoilResult) => number,
  limitCurvature: boolean,
  limitGaps: boolean
): boolean {
  const gapOk = (gap = 0, firstGap = 0) => !limitGaps || LIMIT_RISE * gap >= Math.min(MIN_COIL_GAP_M, firstGap);
  return (
    fieldError(next) <= 1.01 * fieldError(kept) &&
    (!limitCurvature || next.maxCurvature <= LIMIT_RISE * Math.max(1.05 * next.maxCurvatureTarget, first.maxCurvature)) &&
    gapOk(next.reached.coilDistance, first.reached.coilDistance) &&
    gapOk(next.reached.plasmaDistance, first.reached.plasmaDistance)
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
