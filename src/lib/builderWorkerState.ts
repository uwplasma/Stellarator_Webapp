import type { BoozerHeatmap, FluxSurfaceMesh } from "./nearAxisMath";
import type { QiOmnMethod } from "./nearAxisQi";
import type { NearaxDatabaseEntry, NearaxScriptSpec } from "./wave2Exports";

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

export interface BuilderModeSwitchMetadata {
  activePresetSlug: null;
  activeCatalog: null;
  activeName: string;
}

/**
 * Reset preset/catalog identity when switching between QS and QI modes without picking a preset,
 * so exports and Coil Studio handoffs never inherit the other mode's name or slug.
 */
export function resolveBuilderModeSwitchMetadata(
  nextMode: "qs" | "qi",
  nfp: number
): BuilderModeSwitchMetadata {
  return {
    activePresetSlug: null,
    activeCatalog: null,
    activeName:
      nextMode === "qi"
        ? `Custom Smooth QI (nfp=${nfp})`
        : `Custom QS (nfp=${nfp})`,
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
  minR0?: number;
  minLGradB?: number;
  I2: number;
  p2: number;
  boundary: VmecBoundaryData;
  scriptSpec: NearaxScriptSpec;
  fieldJetTarget: SerializedFieldJetHandoff | null;
}

const VALID_HANDOFF_TOKEN_RE = /^[a-z0-9_-]{4,64}$/i;
const VALID_QI_OMN_METHODS: ReadonlySet<QiOmnMethod> = new Set([
  "simple-fourier",
  "buffer",
  "non-zone-smoother",
]);

function isFiniteNumberArray(arr: unknown, expectedLen?: number, maxLen = 5000): arr is number[] {
  if (!Array.isArray(arr)) return false;
  if (expectedLen !== undefined && arr.length !== expectedLen) return false;
  if (arr.length > maxLen) return false;
  for (let i = 0; i < arr.length; i++) {
    if (typeof arr[i] !== "number" || !Number.isFinite(arr[i])) return false;
  }
  return true;
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

function validateCompleteBoundary(raw: unknown): { ok: true; data: VmecBoundaryData } | { ok: false; reason: string } {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return { ok: false, reason: "Saved Builder boundary data is invalid or missing." };
  }
  const b = raw as Record<string, unknown>;
  if (!isFiniteNumber(b.r) || b.r <= 0 || b.r > 100) {
    return { ok: false, reason: "Saved Builder boundary has an invalid minor radius r." };
  }
  if (typeof b.mpol !== "number" || !Number.isInteger(b.mpol) || b.mpol < 1 || b.mpol > 64) {
    return { ok: false, reason: "Saved Builder boundary has an invalid mpol." };
  }
  if (typeof b.ntor !== "number" || !Number.isInteger(b.ntor) || b.ntor < 0 || b.ntor > 128) {
    return { ok: false, reason: "Saved Builder boundary has an invalid ntor." };
  }
  if (typeof b.lasym !== "boolean") {
    return { ok: false, reason: "Saved Builder boundary is missing a boolean lasym flag." };
  }
  if (!isFiniteNumber(b.phiedge) || !isFiniteNumber(b.curtor) || !isFiniteNumber(b.pressure_axis)) {
    return { ok: false, reason: "Saved Builder boundary has non-finite flux, current, or pressure metadata." };
  }
  if (!isFiniteNumberArray(b.raxis_cc, undefined, 128) || b.raxis_cc.length < 1) {
    return { ok: false, reason: "Saved Builder boundary has invalid raxis_cc array." };
  }
  if (!isFiniteNumberArray(b.zaxis_cs, undefined, 128) || b.zaxis_cs.length < 1) {
    return { ok: false, reason: "Saved Builder boundary has invalid zaxis_cs array." };
  }
  if (typeof b.toroidal_angle_converged !== "boolean") {
    return {
      ok: false,
      reason: "Saved Builder boundary is missing a boolean toroidal_angle_converged flag.",
    };
  }
  for (const key of ["max_R_error", "max_Z_error", "max_reconstruction_error", "rel_reconstruction_error"] as const) {
    if (!isFiniteNumber(b[key]) || (b[key] as number) < 0) {
      return { ok: false, reason: `Saved Builder boundary is missing or has an invalid ${key}.` };
    }
  }
  const maxRErr = b.max_R_error as number;
  const maxZErr = b.max_Z_error as number;
  const maxReconErr = b.max_reconstruction_error as number;
  const reportedRel = b.rel_reconstruction_error as number;
  if (maxReconErr < Math.max(maxRErr, maxZErr) - 1e-9) {
    return {
      ok: false,
      reason: "Saved Builder boundary max_reconstruction_error is smaller than its R/Z error components.",
    };
  }
  const recomputedRel = maxReconErr / (b.r as number);
  if (
    !Number.isFinite(recomputedRel) ||
    Math.abs(reportedRel - recomputedRel) > 1e-6 * Math.max(1.0, recomputedRel)
  ) {
    return {
      ok: false,
      reason: "Saved Builder boundary rel_reconstruction_error does not match max_reconstruction_error / r.",
    };
  }
  if (!Array.isArray(b.modes) || b.modes.length === 0 || b.modes.length > 5000) {
    return { ok: false, reason: "Saved Builder boundary Fourier modes are missing or out of bounds." };
  }
  const cleanModes: number[][] = [];
  for (let i = 0; i < b.modes.length; i++) {
    const row = b.modes[i];
    if (!Array.isArray(row) || (row.length !== 4 && row.length !== 6) || !isFiniteNumberArray(row, row.length, 6)) {
      return { ok: false, reason: "Saved Builder boundary Fourier modes contain non-finite or malformed rows." };
    }
    const [m, n] = row;
    if (!Number.isInteger(m) || m < 0 || m > b.mpol || !Number.isInteger(n) || Math.abs(n) > b.ntor) {
      return { ok: false, reason: "Saved Builder boundary Fourier mode indices (m, n) are out of range." };
    }
    cleanModes.push([...row]);
  }
  return {
    ok: true,
    data: {
      r: b.r,
      mpol: b.mpol,
      ntor: b.ntor,
      lasym: b.lasym,
      phiedge: b.phiedge,
      curtor: b.curtor,
      pressure_axis: b.pressure_axis,
      raxis_cc: [...b.raxis_cc],
      zaxis_cs: [...b.zaxis_cs],
      max_R_error: maxRErr,
      max_Z_error: maxZErr,
      max_reconstruction_error: maxReconErr,
      rel_reconstruction_error: recomputedRel,
      toroidal_angle_converged: b.toroidal_angle_converged,
      modes: cleanModes,
    },
  };
}

function validateCompleteScriptSpec(
  raw: unknown,
  expected: { slug: string; nfp: number; I2: number; p2: number }
): { ok: true; data: NearaxScriptSpec } | { ok: false; reason: string } {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return { ok: false, reason: "Saved Builder script specification is missing or malformed." };
  }
  const s = raw as Record<string, unknown>;
  if (typeof s.title !== "string" || s.title.trim().length === 0 || s.title.length > 200) {
    return { ok: false, reason: "Saved Builder script specification has an invalid title." };
  }
  if (typeof s.slug !== "string" || s.slug !== expected.slug) {
    return { ok: false, reason: "Saved Builder script specification slug does not match the handoff configuration." };
  }
  if (s.mode !== "qs" && s.mode !== "qi") {
    return { ok: false, reason: "Saved Builder script specification has an invalid mode enum." };
  }
  if (s.order !== "r1" && s.order !== "r2" && s.order !== "r3") {
    return { ok: false, reason: "Saved Builder script specification has an invalid expansion order." };
  }
  if (s.mode === "qi" && s.order !== "r1") {
    return { ok: false, reason: "Saved Builder QI script specification must use order r1." };
  }
  if (typeof s.nfp !== "number" || !Number.isInteger(s.nfp) || s.nfp !== expected.nfp) {
    return { ok: false, reason: "Saved Builder script specification nfp does not match the handoff configuration." };
  }
  if (!isFiniteNumberArray(s.rc, undefined, 64) || s.rc.length < 1 || s.rc[0] <= 0) {
    return { ok: false, reason: "Saved Builder script specification has an invalid rc axis array." };
  }
  if (!isFiniteNumberArray(s.zs, undefined, 64) || s.zs.length < 1) {
    return { ok: false, reason: "Saved Builder script specification has an invalid zs axis array." };
  }
  if (!isFiniteNumber(s.evalRadius) || s.evalRadius <= 0 || s.evalRadius > 100) {
    return { ok: false, reason: "Saved Builder script specification has an invalid evalRadius." };
  }
  if (s.nphi !== undefined && (typeof s.nphi !== "number" || !Number.isInteger(s.nphi) || s.nphi < 11 || s.nphi > 1001)) {
    return { ok: false, reason: "Saved Builder script specification has an invalid nphi." };
  }
  const specI2 = s.I2 === undefined ? 0.0 : s.I2;
  const specP2 = s.p2 === undefined ? 0.0 : s.p2;
  if (!isFiniteNumber(specI2) || Math.abs(specI2 - expected.I2) > 1e-12) {
    return { ok: false, reason: "Saved Builder script specification I2 does not match the handoff configuration." };
  }
  if (!isFiniteNumber(specP2) || Math.abs(specP2 - expected.p2) > 1e-12) {
    return { ok: false, reason: "Saved Builder script specification p2 does not match the handoff configuration." };
  }
  for (const key of ["sigma0", "B2c", "B2s"] as const) {
    if (s[key] !== undefined && !isFiniteNumber(s[key])) {
      return { ok: false, reason: `Saved Builder script specification has a non-finite ${key}.` };
    }
  }
  if (s.vmecMpol !== undefined && (typeof s.vmecMpol !== "number" || !Number.isInteger(s.vmecMpol) || s.vmecMpol < 1 || s.vmecMpol > 64)) {
    return { ok: false, reason: "Saved Builder script specification has an invalid vmecMpol." };
  }
  if (s.vmecNtor !== undefined && (typeof s.vmecNtor !== "number" || !Number.isInteger(s.vmecNtor) || s.vmecNtor < 0 || s.vmecNtor > 128)) {
    return { ok: false, reason: "Saved Builder script specification has an invalid vmecNtor." };
  }

  if (s.mode === "qs") {
    if (s.etabar !== undefined && (!isFiniteNumber(s.etabar) || Math.abs(s.etabar) < 1e-12)) {
      return { ok: false, reason: "Saved Builder QS script specification has an invalid etabar." };
    }
    if (s.B0 !== undefined && (!isFiniteNumber(s.B0) || s.B0 <= 0)) {
      return { ok: false, reason: "Saved Builder QS script specification has an invalid B0." };
    }
  } else {
    if (s.B0_vals !== undefined && (!isFiniteNumberArray(s.B0_vals, undefined, 32) || s.B0_vals.length < 1 || s.B0_vals[0] <= 0)) {
      return { ok: false, reason: "Saved Builder QI script specification has an invalid B0_vals array." };
    }
    if (s.d_over_curvature !== undefined && (!isFiniteNumber(s.d_over_curvature) || Math.abs(s.d_over_curvature) < 1e-12)) {
      return { ok: false, reason: "Saved Builder QI script specification has an invalid d_over_curvature." };
    }
    if (s.d_svals !== undefined && (!isFiniteNumberArray(s.d_svals, undefined, 32) || s.d_svals.length < 1)) {
      return { ok: false, reason: "Saved Builder QI script specification has an invalid d_svals array." };
    }
    if (s.omn_method !== undefined && (typeof s.omn_method !== "string" || !VALID_QI_OMN_METHODS.has(s.omn_method as QiOmnMethod))) {
      return { ok: false, reason: "Saved Builder QI script specification has an invalid omn_method enum." };
    }
    if (s.k_buffer !== undefined && (typeof s.k_buffer !== "number" || !Number.isInteger(s.k_buffer) || s.k_buffer < 1 || s.k_buffer > 64)) {
      return { ok: false, reason: "Saved Builder QI script specification has an invalid k_buffer." };
    }
    if (s.p_buffer !== undefined && (typeof s.p_buffer !== "number" || !Number.isInteger(s.p_buffer) || s.p_buffer < 1 || s.p_buffer > 64)) {
      return { ok: false, reason: "Saved Builder QI script specification has an invalid p_buffer." };
    }
    if (s.delta !== undefined && (!isFiniteNumber(s.delta) || s.delta <= 0)) {
      return { ok: false, reason: "Saved Builder QI script specification has an invalid delta." };
    }
  }

  return {
    ok: true,
    data: {
      title: s.title,
      slug: s.slug,
      mode: s.mode,
      order: s.order,
      nfp: s.nfp,
      rc: [...s.rc],
      zs: [...s.zs],
      evalRadius: s.evalRadius,
      nphi: s.nphi as number | undefined,
      etabar: s.etabar as number | undefined,
      B0: s.B0 as number | undefined,
      I2: specI2,
      p2: specP2,
      B2c: s.B2c as number | undefined,
      B2s: s.B2s as number | undefined,
      sigma0: s.sigma0 as number | undefined,
      B0_vals: s.B0_vals ? [...(s.B0_vals as number[])] : undefined,
      d_over_curvature: s.d_over_curvature as number | undefined,
      d_svals: s.d_svals ? [...(s.d_svals as number[])] : undefined,
      omn_method: s.omn_method as QiOmnMethod | undefined,
      k_buffer: s.k_buffer as number | undefined,
      p_buffer: s.p_buffer as number | undefined,
      delta: s.delta as number | undefined,
      vmecMpol: s.vmecMpol as number | undefined,
      vmecNtor: s.vmecNtor as number | undefined,
    },
  };
}

/**
 * Strictly validate a sessionStorage Builder -> Coil Studio handoff payload.
 * Rejects missing/empty/mismatched handoff tokens (mandatory when requireHandoffId=true),
 * malformed numbers, incomplete boundary/scriptSpec metadata, invalid enums,
 * mismatched slug/nfp/I2/p2, mismatched array dimensions, out-of-range nfp,
 * and expired handoffs (> 24h) so stale or partial designs are never substituted.
 */
export function parseValidatedBuilderHandoff(
  raw: string | null,
  expectedHandoffId?: string | null,
  nowMs = Date.now(),
  options?: { requireHandoffId?: boolean }
): { ok: true; data: ValidatedBuilderHandoff } | { ok: false; reason: string } {
  const requireToken = Boolean(options?.requireHandoffId);
  if (requireToken) {
    if (typeof expectedHandoffId !== "string" || !VALID_HANDOFF_TOKEN_RE.test(expectedHandoffId)) {
      return {
        ok: false,
        reason: "Missing or invalid Live Builder handoff token in URL. Return to the Live Builder and click Build Coils again.",
      };
    }
  } else if (expectedHandoffId !== undefined && expectedHandoffId !== null) {
    if (typeof expectedHandoffId !== "string" || !VALID_HANDOFF_TOKEN_RE.test(expectedHandoffId)) {
      return {
        ok: false,
        reason: "Invalid Live Builder handoff token in URL. Return to the Live Builder and click Build Coils again.",
      };
    }
  }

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
  if (typeof parsed.handoffId !== "string" || !VALID_HANDOFF_TOKEN_RE.test(parsed.handoffId)) {
    return { ok: false, reason: "Saved Builder handoff token is invalid." };
  }
  if ((requireToken || expectedHandoffId !== undefined && expectedHandoffId !== null) && parsed.handoffId !== expectedHandoffId) {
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

  if (typeof parsed.name !== "string" || parsed.name.trim().length === 0 || parsed.name.length > 200) {
    return { ok: false, reason: "Saved Builder configuration is missing a valid name." };
  }
  if (typeof parsed.slug !== "string" || parsed.slug.trim().length === 0 || parsed.slug.length > 128) {
    return { ok: false, reason: "Saved Builder configuration is missing a valid slug." };
  }
  const nfp = parsed.nfp;
  if (typeof nfp !== "number" || !Number.isInteger(nfp) || nfp < 1 || nfp > 12) {
    return { ok: false, reason: "Saved Builder configuration has an invalid nfp." };
  }
  const B0 = parsed.B0;
  if (typeof B0 !== "number" || !Number.isFinite(B0) || B0 <= 0 || B0 > 1e6) {
    return { ok: false, reason: "Saved Builder configuration has an invalid B0." };
  }
  const I2 = parsed.I2 === undefined ? 0.0 : parsed.I2;
  const p2 = parsed.p2 === undefined ? 0.0 : parsed.p2;
  if (typeof I2 !== "number" || !Number.isFinite(I2) || typeof p2 !== "number" || !Number.isFinite(p2)) {
    return { ok: false, reason: "Saved Builder configuration has non-finite I2 or p2." };
  }

  const boundaryCheck = validateCompleteBoundary(parsed.boundary);
  if (!boundaryCheck.ok) return boundaryCheck;

  const specCheck = validateCompleteScriptSpec(parsed.scriptSpec, {
    slug: parsed.slug,
    nfp,
    I2,
    p2,
  });
  if (!specCheck.ok) return specCheck;

  let fieldJetTarget: SerializedFieldJetHandoff | null = null;
  if (parsed.fieldJetTarget !== null && parsed.fieldJetTarget !== undefined) {
    const fj = parsed.fieldJetTarget as Partial<SerializedFieldJetHandoff> & { I2?: unknown; p2?: unknown };
    if (
      typeof fj !== "object" ||
      typeof fj.name !== "string" ||
      fj.name.trim().length === 0 ||
      typeof fj.slug !== "string" ||
      fj.slug !== parsed.slug ||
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
      return { ok: false, reason: "Saved magnetic-axis target failed dimension or metadata validation." };
    }
    if (fj.I2 !== undefined && (!isFiniteNumber(fj.I2) || Math.abs(fj.I2 - I2) > 1e-12)) {
      return { ok: false, reason: "Saved magnetic-axis target I2 does not match the handoff configuration." };
    }
    if (fj.p2 !== undefined && (!isFiniteNumber(fj.p2) || Math.abs(fj.p2 - p2) > 1e-12)) {
      return { ok: false, reason: "Saved magnetic-axis target p2 does not match the handoff configuration." };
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
    fieldJetTarget = {
      name: fj.name,
      slug: fj.slug,
      nfp: fj.nfp,
      B0: fj.B0,
      axisLength: fj.axisLength,
      phi: [...fj.phi],
      axisPoints: [...fj.axisPoints],
      axisNormals: [...fj.axisNormals],
      axisBinormals: [...fj.axisBinormals],
      BTarget: [...fj.BTarget],
      gradBTarget: [...fj.gradBTarget],
      plasmaRadius: fj.plasmaRadius,
    };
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
      B0Vals:
        isFiniteNumberArray(parsed.B0Vals, undefined, 32) && parsed.B0Vals.length > 0 && parsed.B0Vals[0] > 0
          ? [...parsed.B0Vals]
          : undefined,
      G0: typeof parsed.G0 === "number" && Number.isFinite(parsed.G0) ? parsed.G0 : undefined,
      minR0:
        typeof parsed.minR0 === "number" && Number.isFinite(parsed.minR0) && parsed.minR0 > 0 && parsed.minR0 <= 100
          ? parsed.minR0
          : undefined,
      minLGradB:
        typeof parsed.minLGradB === "number" && Number.isFinite(parsed.minLGradB) && parsed.minLGradB > 0 && parsed.minLGradB <= 100
          ? parsed.minLGradB
          : undefined,
      I2,
      p2,
      boundary: boundaryCheck.data,
      scriptSpec: specCheck.data,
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

/** Deterministic solve key for ConfigDetail so delayed worker replies during a radius change cannot leak into transfers or exports. */
export function configDetailSolveKey(configId: number, requestedRadius: number): string {
  return JSON.stringify([configId, Number(requestedRadius.toFixed(6))]);
}

export interface ConfigDetailRowInputs {
  id: number;
  nfp: number;
  rc1?: number;
  rc2?: number;
  rc3?: number;
  zs1?: number;
  zs2?: number;
  zs3?: number;
  etabar?: number;
  B2c?: number;
  p2?: number;
  r_singularity: number;
}

export interface AcceptedConfigDetailResult<TSolution extends { order: "r1" | "r2" }, TFieldJet = unknown> {
  key: string;
  requestId: number;
  status: "ok" | "error";
  solution: TSolution | null;
  mesh: FluxSurfaceMesh | null;
  boozer: BoozerHeatmap | null;
  vmecBoundary: VmecBoundaryData | null;
  vmecBoundaryError: string | null;
  fieldJetTarget: TFieldJet | null;
  validityWarnings: string[];
  fellBackToR1: boolean;
  r2FailureReason: string | null;
  reason: string | null;
}

export interface ReconciledConfigDetailState<TSolution extends { order: "r1" | "r2" }, TFieldJet = unknown> {
  isCurrent: boolean;
  isSolving: boolean;
  /** True only when accepted reply matches currentKey and succeeded cleanly. */
  canExportScripts: boolean;
  /** True only when accepted reply matches currentKey, succeeded, and has a valid VMEC boundary. */
  canTransferToCoils: boolean;
  solution: TSolution | null;
  mesh: FluxSurfaceMesh | null;
  boozer: BoozerHeatmap | null;
  vmecBoundary: VmecBoundaryData | null;
  vmecBoundaryError: string | null;
  fieldJetTarget: TFieldJet | null;
  /** Actual evaluated minor radius mesh.rEval (never the unclamped requested slider value). */
  evaluatedRadius: number | null;
  wasRadiusClamped: boolean;
  acceptedOrder: "r1" | "r2" | null;
  fellBackToR1: boolean;
  warnings: string[];
  solveError: string | null;
  scriptSpec: NearaxScriptSpec | null;
}

/**
 * Reconcile ConfigDetail's accepted worker state against the active (configId, requestedRadius) key.
 * - Blocks transfers and exports while a radius-change solve is pending (no stale handoff).
 * - Reports actual mesh.rEval and clamp warnings (e.g. requested 0.85*r_sing clamped to 0.78*r_sing).
 * - Derives scriptSpec.order strictly from the accepted solution so an r1 fallback is never exported as r2.
 */
export function reconcileConfigDetailState<TSolution extends { order: "r1" | "r2" }, TFieldJet = unknown>(
  row: ConfigDetailRowInputs | null,
  accepted: AcceptedConfigDetailResult<TSolution, TFieldJet> | null,
  currentKey: string,
  requestedRadius: number
): ReconciledConfigDetailState<TSolution, TFieldJet> {
  if (!row || !accepted || accepted.key !== currentKey) {
    const keepVisual = accepted && accepted.status === "ok";
    return {
      isCurrent: false,
      isSolving: Boolean(row),
      canExportScripts: false,
      canTransferToCoils: false,
      solution: keepVisual ? accepted.solution : null,
      mesh: keepVisual ? accepted.mesh : null,
      boozer: keepVisual ? accepted.boozer : null,
      vmecBoundary: null,
      vmecBoundaryError: null,
      fieldJetTarget: null,
      evaluatedRadius: keepVisual && accepted.mesh ? accepted.mesh.rEval : null,
      wasRadiusClamped: false,
      acceptedOrder: null,
      fellBackToR1: false,
      warnings: [],
      solveError: null,
      scriptSpec: null,
    };
  }

  if (accepted.status !== "ok" || !accepted.solution || !accepted.mesh) {
    return {
      isCurrent: true,
      isSolving: false,
      canExportScripts: false,
      canTransferToCoils: false,
      solution: null,
      mesh: null,
      boozer: null,
      vmecBoundary: null,
      vmecBoundaryError: null,
      fieldJetTarget: null,
      evaluatedRadius: null,
      wasRadiusClamped: false,
      acceptedOrder: null,
      fellBackToR1: false,
      warnings: [],
      solveError: accepted.reason || "Near-axis solve failed",
      scriptSpec: null,
    };
  }

  const evaluatedRadius = accepted.mesh.rEval;
  const wasRadiusClamped = requestedRadius > evaluatedRadius + 1e-4;
  const acceptedOrder = accepted.solution.order;
  const fellBackToR1 = accepted.fellBackToR1 || acceptedOrder === "r1";
  const warnings: string[] = [];

  if (fellBackToR1) {
    const detail = accepted.r2FailureReason ? ` (${accepted.r2FailureReason})` : "";
    warnings.push(
      `2nd-order solve failed for this configuration${detail}; showing 1st-order (r1) fallback. Exports and coil handoffs use order="r1" and omit 2nd-order shaping.`
    );
  }
  if (wasRadiusClamped) {
    warnings.push(
      `Requested surface radius r = ${requestedRadius.toFixed(4)} m exceeds the regularity cap and was clamped to r_eval = ${evaluatedRadius.toFixed(4)} m.`
    );
  }
  for (const w of accepted.validityWarnings) {
    if (wasRadiusClamped && w.includes("was clamped to")) continue;
    warnings.push(w);
  }

  const isR2 = acceptedOrder === "r2";
  const scriptSpec: NearaxScriptSpec = {
    title: isR2
      ? `Database Configuration #${row.id}`
      : `Database Configuration #${row.id} (1st-order fallback)`,
    slug: `uwplasma_config_${row.id}`,
    mode: "qs",
    order: acceptedOrder,
    nfp: row.nfp,
    rc: [1.0, row.rc1 ?? 0, row.rc2 ?? 0, row.rc3 ?? 0],
    zs: [0.0, row.zs1 ?? 0, row.zs2 ?? 0, row.zs3 ?? 0],
    evalRadius: evaluatedRadius,
    nphi: 71,
    etabar: row.etabar ?? 1.0,
    B0: 1.0,
    I2: 0.0,
    p2: isR2 ? (row.p2 ?? 0.0) : 0.0,
    B2c: isR2 ? (row.B2c ?? 0.0) : 0.0,
    B2s: 0.0,
    sigma0: 0.0,
    vmecMpol: accepted.vmecBoundary?.mpol ?? 12,
    vmecNtor: accepted.vmecBoundary?.ntor ?? 30,
  };

  return {
    isCurrent: true,
    isSolving: false,
    canExportScripts: true,
    canTransferToCoils: Boolean(accepted.vmecBoundary),
    solution: accepted.solution,
    mesh: accepted.mesh,
    boozer: accepted.boozer,
    vmecBoundary: accepted.vmecBoundary,
    vmecBoundaryError: accepted.vmecBoundaryError,
    fieldJetTarget: accepted.fieldJetTarget,
    evaluatedRadius,
    wasRadiusClamped,
    acceptedOrder,
    fellBackToR1,
    warnings,
    solveError: null,
    scriptSpec,
  };
}
