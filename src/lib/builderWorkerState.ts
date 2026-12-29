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

/** Return the active solve result only when it matches the current inputs. */
export function selectCurrentBuilderResult<TSolution>(
  accepted: AcceptedWorkerResult<TSolution> | null,
  currentKey: string
): ReconciledBuilderResult<TSolution> {
  if (!accepted || accepted.key !== currentKey) {
    return {
      isCurrent: false,
      isComputing: true,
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
      solution: accepted.solution,
      mesh: accepted.mesh,
      boozer: accepted.boozer,
      infeasibleReason: null,
    };
  }
  return {
    isCurrent: true,
    isComputing: false,
    solution: null,
    mesh: null,
    boozer: null,
    infeasibleReason: accepted.reason,
  };
}
