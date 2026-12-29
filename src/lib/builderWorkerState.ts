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
