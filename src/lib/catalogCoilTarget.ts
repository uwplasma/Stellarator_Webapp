import { buildFieldJetTargetFromNearAxis, type NearAxisFieldJetTarget } from "./fieldJetCoilSolver";
import { solveNearAxis, type NearAxisResult } from "./nearAxisMath";
import { solveNearAxisQi, type NearAxisQiResult } from "./nearAxisQi";
import { solveNearAxisSecondOrder, type NearAxisSecondOrderResult } from "./nearAxisSecondOrder";
import { fitVmecBoundaryFromNearAxis, validateVmecBoundary, type VmecBoundaryData } from "./vmecSurface";
import type { NearaxDatabaseEntry } from "./wave2Exports";

/** Near-axis solution of a database design, or null if the solver fails. */
function solveEntry(e: NearaxDatabaseEntry): NearAxisResult | NearAxisQiResult | null {
  const { nfp, inputs } = e;
  const { rc, zs } = inputs;
  const sol =
    e.mode === "qi"
      ? solveNearAxisQi({
          nfp,
          rc,
          zs,
          B0_vals: inputs.B0_vals ?? [1.0, 0.12],
          d_over_curvature: inputs.d_over_curvature ?? 0.6,
          d_svals: inputs.d_svals ?? [0.0],
          omn_method: inputs.omn_method ?? "simple-fourier",
          k_buffer: inputs.k_buffer ?? 4,
          p_buffer: inputs.p_buffer ?? 5,
          delta: inputs.delta,
          nphi: 61,
        })
      : solveNearAxis({ nfp, rc, zs, etabar: inputs.etabar ?? 1.0, B0: inputs.B0 ?? 1.0, I2: inputs.I2 ?? 0.0, nphi: 51 });
  return sol.status === "ok" ? sol : null;
}

/** Second-order solution of a quasisymmetric database design, or null for a design of first order. */
function solveEntrySecond(e: NearaxDatabaseEntry, sol: NearAxisResult | NearAxisQiResult): NearAxisSecondOrderResult | null {
  if (e.mode === "qi" || e.order === "r1") return null;
  const { rc, zs, etabar = 1.0, B0, I2, p2, B2c, B2s } = e.inputs;
  return solveNearAxisSecondOrder(sol as NearAxisResult, { nfp: e.nfp, rc, zs, etabar, B0, I2, p2, B2c, B2s });
}

/** Plasma surface of a database design at another minor radius [m], computed in the browser. */
export function entryBoundaryAt(e: NearaxDatabaseEntry, radius: number): VmecBoundaryData | null {
  const sol = solveEntry(e);
  if (!sol) return null;
  const { rc, zs, B0, B0_vals, I2, p2 } = e.inputs;
  return fitVmecBoundaryFromNearAxis(sol, radius, { r2: solveEntrySecond(e, sol), rc, zs, B0: B0 ?? B0_vals?.[0], I2, p2 });
}

/** Coil target of a database design. The plasma surface is left out when its fit is not valid. */
export function entryToFieldJetTarget(
  e: NearaxDatabaseEntry,
  boundary: VmecBoundaryData = e.vmec_boundary
): NearAxisFieldJetTarget | null {
  const sol = solveEntry(e);
  if (!sol) return null;
  return buildFieldJetTargetFromNearAxis(sol, {
    name: e.name,
    slug: e.slug,
    B0: e.inputs.B0 ?? 1.0,
    etabar: e.inputs.etabar ?? 1.0,
    I2: e.inputs.I2 ?? 0.0,
    p2: e.inputs.p2 ?? 0.0,
    r2: solveEntrySecond(e, sol),
    plasmaRadius: boundary.r,
    plasmaBoundary: validateVmecBoundary(boundary, 0.02).ok ? boundary : undefined,
    nEval: 18,
  });
}
