import { buildFieldJetTargetFromNearAxis, type NearAxisFieldJetTarget } from "./fieldJetCoilSolver";
import { solveNearAxis } from "./nearAxisMath";
import { solveNearAxisQi } from "./nearAxisQi";
import { validateVmecBoundary } from "./vmecSurface";
import type { NearaxDatabaseEntry } from "./wave2Exports";

/** Coil target of a database design. The plasma surface is left out when its fit is not valid. */
export function entryToFieldJetTarget(e: NearaxDatabaseEntry): NearAxisFieldJetTarget | null {
  const boundaryOk = validateVmecBoundary(e.vmec_boundary, 0.02).ok;
  if (e.mode === "qi") {
    const sol = solveNearAxisQi({
      nfp: e.nfp,
      rc: e.inputs.rc,
      zs: e.inputs.zs,
      B0_vals: e.inputs.B0_vals ?? [1.0, 0.12],
      d_over_curvature: e.inputs.d_over_curvature ?? 0.6,
      d_svals: e.inputs.d_svals ?? [0.0],
      omn_method: e.inputs.omn_method ?? "simple-fourier",
      k_buffer: e.inputs.k_buffer ?? 4,
      p_buffer: e.inputs.p_buffer ?? 5,
      delta: e.inputs.delta,
      nphi: 61,
    });
    if (sol.status !== "ok") return null;
    return buildFieldJetTargetFromNearAxis(sol, {
      name: e.name,
      slug: e.slug,
      I2: e.inputs.I2 ?? 0.0,
      p2: e.inputs.p2 ?? 0.0,
      plasmaRadius: e.metrics.eval_radius,
      plasmaBoundary: boundaryOk ? e.vmec_boundary : undefined,
      nEval: 18,
    });
  }
  const sol = solveNearAxis({
    nfp: e.nfp,
    rc: e.inputs.rc,
    zs: e.inputs.zs,
    etabar: e.inputs.etabar ?? 1.0,
    B0: e.inputs.B0 ?? 1.0,
    I2: e.inputs.I2 ?? 0.0,
    nphi: 51,
  });
  if (sol.status !== "ok") return null;
  return buildFieldJetTargetFromNearAxis(sol, {
    name: e.name,
    slug: e.slug,
    B0: e.inputs.B0 ?? 1.0,
    etabar: e.inputs.etabar ?? 1.0,
    I2: e.inputs.I2 ?? 0.0,
    p2: e.inputs.p2 ?? 0.0,
    plasmaRadius: e.metrics.eval_radius,
    plasmaBoundary: boundaryOk ? e.vmec_boundary : undefined,
    nEval: 18,
  });
}
