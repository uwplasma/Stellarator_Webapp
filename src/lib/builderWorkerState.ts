import type { BoozerHeatmap, FluxSurfaceMesh } from "./nearAxisMath";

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
