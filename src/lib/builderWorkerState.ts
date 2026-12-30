import type { BoozerHeatmap, FluxSurfaceMesh } from "./nearAxisMath";
import type { NearaxDatabaseEntry } from "./wave2Exports";

export interface BuilderSolveInputs {
  nfp: number;
  rc1: number;
  rc2: number;
  rc3: number;
  zs1: number;
  zs2: number;
  zs3: number;
  etabar: number;
}

export type AcceptedWorkerResult<TSolution> =
  | {
      key: string;
      status: "ok";
      solution: TSolution;
      mesh: FluxSurfaceMesh;
      boozer: BoozerHeatmap | null;
      reason: null;
    }
  | {
      key: string;
      status: "error";
      solution: null;
      mesh: null;
      boozer: null;
      reason: string;
    };

export interface ReconciledBuilderResult<TSolution> {
  isCurrent: boolean;
  isComputing: boolean;
  /** Non-null only when accepted.status === "ok" and accepted.key matches current inputs. */
  exportSolution: TSolution | null;
  /** Last valid result kept visible while computing; cleared only on error or before first solve. */
  solution: TSolution | null;
  mesh: FluxSurfaceMesh | null;
  boozer: BoozerHeatmap | null;
  infeasibleReason: string | null;
}

/** Complete unrounded deterministic key for any Builder worker request payload (excluding requestId). */
export function builderWorkerPayloadKey(payload: Record<string, unknown>): string {
  return JSON.stringify(payload);
}

/** Deterministic key for the 1st-order solve inputs so stale worker replies can never match edited parameters. */
export function builderSolveInputKey(inputs: BuilderSolveInputs): string {
  return JSON.stringify([
    inputs.nfp,
    inputs.rc1,
    inputs.rc2,
    inputs.rc3,
    inputs.zs1,
    inputs.zs2,
    inputs.zs3,
    inputs.etabar,
  ]);
}

/** Reconcile the latest accepted worker result with the current inputs.
 *  Exports require an exact key match; the display keeps the last valid result dimmed while updating
 *  and clears only on an explicit solve error or impossible input.
 */
export function selectCurrentBuilderResult<TSolution>(
  accepted: AcceptedWorkerResult<TSolution> | null,
  currentKey: string
): ReconciledBuilderResult<TSolution> {
  if (!accepted) {
    return {
      isCurrent: false,
      isComputing: true,
      exportSolution: null,
      solution: null,
      mesh: null,
      boozer: null,
      infeasibleReason: null,
    };
  }
  if (accepted.key !== currentKey) {
    if (accepted.status === "ok") {
      return {
        isCurrent: false,
        isComputing: true,
        exportSolution: null,
        solution: accepted.solution,
        mesh: accepted.mesh,
        boozer: accepted.boozer,
        infeasibleReason: null,
      };
    }
    return {
      isCurrent: false,
      isComputing: true,
      exportSolution: null,
      solution: null,
      mesh: null,
      boozer: null,
      infeasibleReason: null,
    };
  }
  if (accepted.status === "ok") {
    return {
      isCurrent: true,
      isComputing: false,
      exportSolution: accepted.solution,
      solution: accepted.solution,
      mesh: accepted.mesh,
      boozer: accepted.boozer,
      infeasibleReason: null,
    };
  }
  return {
    isCurrent: true,
    isComputing: false,
    exportSolution: null,
    solution: null,
    mesh: null,
    boozer: null,
    infeasibleReason: accepted.reason,
  };
}

/** Update harmonic indices 1..3 inside a full axis array without truncating higher harmonics (4..N) or index 0. */
export function mergeQsAxisHarmonics(
  full: readonly number[],
  h1: number,
  h2: number,
  h3: number,
  defaultZero: number
): number[] {
  const out = full.length > 0 ? [...full] : [defaultZero];
  while (out.length < 4) out.push(0.0);
  out[1] = h1;
  out[2] = h2;
  out[3] = h3;
  return out;
}

/** Extract full, untruncated QS or QI builder inputs from a NEARAX database entry. */
export function extractFullNearaxBuilderInputs(entry: NearaxDatabaseEntry) {
  const inp = entry.inputs;
  const rc = [...inp.rc];
  const zs = [...inp.zs];
  if (entry.mode === "qi") {
    return {
      mode: "qi" as const,
      nfp: entry.nfp,
      rc,
      zs,
      B0_vals: inp.B0_vals ? [...inp.B0_vals] : [inp.B0 ?? 1.0, 0.12],
      d_over_curvature: inp.d_over_curvature ?? 0.6,
      d_svals: inp.d_svals ? [...inp.d_svals] : [0.0],
      omn_method: inp.omn_method ?? ("simple-fourier" as const),
      k_buffer: inp.k_buffer ?? 4,
      p_buffer: inp.p_buffer ?? (inp.k_buffer ?? 4) + 1,
      delta: inp.delta ?? (0.2 * Math.PI) / entry.nfp,
      sigma0: inp.sigma0 ?? 0.0,
      I2: inp.I2 ?? 0.0,
      evalRadius: entry.metrics.eval_radius,
    };
  }
  return {
    mode: "qs" as const,
    order: entry.order === "r1" ? ("r1" as const) : ("r2" as const),
    nfp: entry.nfp,
    rc,
    zs,
    etabar: inp.etabar ?? 1.0,
    B0: inp.B0 ?? 1.0,
    I2: inp.I2 ?? 0.0,
    p2: inp.p2 ?? 0.0,
    B2c: inp.B2c ?? 0.0,
    B2s: inp.B2s ?? 0.0,
    sigma0: inp.sigma0 ?? 0.0,
    evalRadius: entry.metrics.eval_radius,
  };
}

export interface AcceptedCoilWorkerResult<TResult> {
  requestId: number;
  key: string;
  method: "field-jet" | "regcoil";
  result: TResult;
}

export interface ReconciledCoilResult<TResult> {
  /** True only when the accepted reply matches currentKey and succeeded. */
  isCurrent: boolean;
  /** True when a solve is still in flight for currentKey. */
  isSolving: boolean;
  /** Non-null ONLY when accepted matches currentKey (never stale coils under a new target!). */
  currentResult: TResult | null;
  /** True only when currentResult matches currentKey and has status === "ok". */
  canExport: boolean;
}

/** Reconcile coil worker responses against the active (target, method, parameters) key.
 *  Never returns stale coils from a different target or method, and disables exports until matching success.
 */
export function selectCurrentCoilResult<TResult extends { status: "ok" | "infeasible" }>(
  accepted: AcceptedCoilWorkerResult<TResult> | null,
  currentKey: string,
  expectedMethod: "field-jet" | "regcoil"
): ReconciledCoilResult<TResult> {
  if (!accepted || accepted.key !== currentKey || accepted.method !== expectedMethod) {
    return {
      isCurrent: false,
      isSolving: true,
      currentResult: null,
      canExport: false,
    };
  }
  return {
    isCurrent: true,
    isSolving: false,
    currentResult: accepted.result,
    canExport: accepted.result.status === "ok",
  };
}


import { isVacuumZeroCurrentZeroPressure } from "./fieldJetCoilSolver";
import { validateVmecBoundary, type VmecBoundaryData } from "./vmecSurface";

export const BUILDER_HANDOFF_SCHEMA_VERSION = 2;

export interface SerializedFieldJetHandoff {
  name: string;
  slug: string;
  nfp: number;
  B0: number;
  axisLength: number;
  phi: number[];
  axisPoints: number[];
  axisNormals: number[];
  axisBinormals: number[];
  BTarget: number[];
  gradBTarget: number[];
  plasmaRadius: number;
}

export interface ValidatedBuilderHandoff {
  schemaVersion: number;
  handoffId: string;
  createdAt: number;
  name: string;
  slug: string;
  nfp: number;
  B0: number;
  B0Vals?: number[];
  G0?: number;
  I2: number;
  p2: number;
  boundary: VmecBoundaryData;
  scriptSpec?: Record<string, unknown>;
  fieldJetTarget: SerializedFieldJetHandoff | null;
}

function isFiniteNumberArray(arr: unknown, expectedLen?: number, maxLen = 5000): arr is number[] {
  if (!Array.isArray(arr)) return false;
  if (expectedLen !== undefined && arr.length !== expectedLen) return false;
  if (arr.length > maxLen) return false;
  for (let i = 0; i < arr.length; i++) {
    if (typeof arr[i] !== "number" || !Number.isFinite(arr[i])) return false;
  }
  return true;
}

/**
 * Strictly validate a sessionStorage Builder -> Coil Studio handoff payload.
 * Rejects malformed numbers, mismatched array dimensions, out-of-range nfp,
 * expired handoffs (> 24h), or mismatched handoffId tokens so stale/wrong designs
 * are never silently substituted.
 */
export function parseValidatedBuilderHandoff(
  raw: string | null,
  expectedHandoffId?: string | null,
  nowMs = Date.now()
): { ok: true; data: ValidatedBuilderHandoff } | { ok: false; reason: string } {
  if (!raw) {
    return {
      ok: false,
      reason: "No saved Live Builder configuration was found in this browser session.",
    };
  }
  let parsed: Record<string, unknown>;
  try {
    const val = JSON.parse(raw);
    if (!val || typeof val !== "object" || Array.isArray(val)) {
      return { ok: false, reason: "Saved Builder data is malformed." };
    }
    parsed = val as Record<string, unknown>;
  } catch {
    return { ok: false, reason: "Saved Builder data could not be parsed as JSON." };
  }

  if (parsed.schemaVersion !== BUILDER_HANDOFF_SCHEMA_VERSION) {
    return {
      ok: false,
      reason: "Saved Builder data is from an older session format. Please click Build Coils again from the Live Builder.",
    };
  }
  if (typeof parsed.handoffId !== "string" || !/^[a-z0-9_-]{4,64}$/i.test(parsed.handoffId)) {
    return { ok: false, reason: "Saved Builder handoff token is invalid." };
  }
  if (expectedHandoffId && parsed.handoffId !== expectedHandoffId) {
    return {
      ok: false,
      reason: "This Coil Studio link does not match the latest Live Builder session. Please click Build Coils again from the Live Builder.",
    };
  }
  if (
    typeof parsed.createdAt !== "number" ||
    !Number.isFinite(parsed.createdAt) ||
    Math.abs(nowMs - parsed.createdAt) > 24 * 60 * 60 * 1000
  ) {
    return {
      ok: false,
      reason: "The saved Live Builder handoff has expired. Please return to the Live Builder and click Build Coils again.",
    };
  }

  if (typeof parsed.name !== "string" || typeof parsed.slug !== "string") {
    return { ok: false, reason: "Saved Builder configuration is missing name or slug." };
  }
  const nfp = parsed.nfp;
  if (typeof nfp !== "number" || !Number.isInteger(nfp) || nfp < 1 || nfp > 12) {
    return { ok: false, reason: "Saved Builder configuration has an invalid nfp." };
  }
  const B0 = parsed.B0;
  if (typeof B0 !== "number" || !Number.isFinite(B0) || B0 <= 0) {
    return { ok: false, reason: "Saved Builder configuration has an invalid B0." };
  }
  const I2 = parsed.I2 === undefined ? 0.0 : parsed.I2;
  const p2 = parsed.p2 === undefined ? 0.0 : parsed.p2;
  if (typeof I2 !== "number" || !Number.isFinite(I2) || typeof p2 !== "number" || !Number.isFinite(p2)) {
    return { ok: false, reason: "Saved Builder configuration has non-finite I2 or p2." };
  }

  const boundary = parsed.boundary as Partial<VmecBoundaryData> | undefined;
  if (
    !boundary ||
    typeof boundary !== "object" ||
    !Array.isArray(boundary.modes) ||
    boundary.modes.length === 0 ||
    boundary.modes.length > 5000 ||
    typeof boundary.r !== "number" ||
    !Number.isFinite(boundary.r) ||
    boundary.r <= 0
  ) {
    return { ok: false, reason: "Saved Builder boundary data is invalid or missing." };
  }
  for (let i = 0; i < boundary.modes.length; i++) {
    const row = boundary.modes[i];
    if (!Array.isArray(row) || row.length < 4 || !isFiniteNumberArray(row, row.length, 8)) {
      return { ok: false, reason: "Saved Builder boundary Fourier modes contain non-finite entries." };
    }
  }

  let fieldJetTarget: SerializedFieldJetHandoff | null = null;
  if (parsed.fieldJetTarget !== null && parsed.fieldJetTarget !== undefined) {
    const fj = parsed.fieldJetTarget as Partial<SerializedFieldJetHandoff>;
    if (
      typeof fj !== "object" ||
      typeof fj.nfp !== "number" ||
      fj.nfp !== nfp ||
      typeof fj.B0 !== "number" ||
      !Number.isFinite(fj.B0) ||
      fj.B0 <= 0 ||
      typeof fj.axisLength !== "number" ||
      !Number.isFinite(fj.axisLength) ||
      fj.axisLength <= 0 ||
      typeof fj.plasmaRadius !== "number" ||
      !Number.isFinite(fj.plasmaRadius) ||
      fj.plasmaRadius <= 0 ||
      !isFiniteNumberArray(fj.phi, undefined, 512) ||
      fj.phi.length < 4
    ) {
      return { ok: false, reason: "Saved magnetic-axis target failed dimension validation." };
    }
    const nEval = fj.phi.length;
    if (
      !isFiniteNumberArray(fj.axisPoints, nEval * 3, 2000) ||
      !isFiniteNumberArray(fj.axisNormals, nEval * 3, 2000) ||
      !isFiniteNumberArray(fj.axisBinormals, nEval * 3, 2000) ||
      !isFiniteNumberArray(fj.BTarget, nEval * 3, 2000) ||
      !isFiniteNumberArray(fj.gradBTarget, nEval * 9, 6000)
    ) {
      return { ok: false, reason: "Saved magnetic-axis field arrays have inconsistent dimensions." };
    }
    fieldJetTarget = fj as SerializedFieldJetHandoff;
  }

  return {
    ok: true,
    data: {
      schemaVersion: BUILDER_HANDOFF_SCHEMA_VERSION,
      handoffId: parsed.handoffId,
      createdAt: parsed.createdAt,
      name: parsed.name,
      slug: parsed.slug,
      nfp,
      B0,
      B0Vals: isFiniteNumberArray(parsed.B0Vals, undefined, 32) ? parsed.B0Vals : undefined,
      G0: typeof parsed.G0 === "number" && Number.isFinite(parsed.G0) ? parsed.G0 : undefined,
      I2,
      p2,
      boundary: boundary as VmecBoundaryData,
      scriptSpec:
        parsed.scriptSpec && typeof parsed.scriptSpec === "object"
          ? (parsed.scriptSpec as Record<string, unknown>)
          : undefined,
      fieldJetTarget,
    },
  };
}

export interface CoilMethodEligibility {
  filamentAvailable: boolean;
  filamentReason: string | null;
  regcoilAvailable: boolean;
  regcoilReason: string | null;
  boundaryValid: boolean;
  boundaryErrorReason: string | null;
  isStrictVacuum: boolean;
  hasCurrent: boolean;
  hasPressure: boolean;
  recommendedMethod: "field-jet" | "regcoil";
}

/**
 * Single source of truth for coil-method availability across Near-Axis Filament Coils
 * and Winding-Surface Coils (REGCOIL). Prevents bouncing users between unavailable methods.
 */
export function evaluateCoilMethodEligibility(params: {
  name: string;
  I2?: number;
  p2?: number;
  hasAxisTarget: boolean;
  boundary: VmecBoundaryData;
  maxRelBoundaryError?: number;
}): CoilMethodEligibility {
  const validNums =
    Number.isFinite(params.I2 ?? 0) &&
    Number.isFinite(params.p2 ?? 0);
  const vac = isVacuumZeroCurrentZeroPressure(
    Number.isFinite(params.I2 ?? 0) ? params.I2 : 0,
    Number.isFinite(params.p2 ?? 0) ? params.p2 : 0
  );
  const bCheck = validateVmecBoundary(params.boundary, params.maxRelBoundaryError ?? 0.02);
  const boundaryValid = bCheck.ok;
  const boundaryErrorReason = bCheck.ok ? null : bCheck.reason;

  const filamentAvailable = validNums && params.hasAxisTarget;
  const filamentReason = !validNums
    ? `Invalid plasma current or pressure parameters on ${params.name}.`
    : !params.hasAxisTarget
      ? `No magnetic-axis target is available for ${params.name}.`
      : null;

  const regcoilAvailable = validNums && boundaryValid;
  const regcoilReason = !validNums
    ? `Invalid plasma parameters on ${params.name}.`
    : !boundaryValid
      ? `Stored boundary exceeds the 2% surface fit tolerance (${boundaryErrorReason}).`
      : null;

  const recommendedMethod: "field-jet" | "regcoil" =
    !vac.ok && regcoilAvailable ? "regcoil" : filamentAvailable ? "field-jet" : "regcoil";

  return {
    filamentAvailable,
    filamentReason,
    regcoilAvailable,
    regcoilReason,
    boundaryValid,
    boundaryErrorReason,
    isStrictVacuum: vac.ok && validNums,
    hasCurrent: vac.hasCurrent,
    hasPressure: vac.hasPressure,
    recommendedMethod,
  };
}
