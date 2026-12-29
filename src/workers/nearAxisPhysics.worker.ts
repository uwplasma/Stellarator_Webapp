/// <reference lib="webworker" />

import {
  solveNearAxis,
  buildFluxSurfaceMesh,
  buildBoozerHeatmap,
  type NearAxisInput,
} from "../lib/nearAxisMath";
import {
  solveNearAxisQi,
  buildQiFluxSurfaceMesh,
  buildQiBoozerHeatmap,
  type NearAxisQiInput,
} from "../lib/nearAxisQi";
import { fitVmecBoundaryFromNearAxis } from "../lib/vmecSurface";

interface SolveRequest {
  requestId: number;
  mode?: "qs" | "qi";
  input: NearAxisInput;
  qiInput?: NearAxisQiInput;
  requestedRadius?: number;
  maxRadiusOverride?: number;
  includeBoozer?: boolean;
  includeVmecBoundary?: boolean;
}

self.onmessage = (ev: MessageEvent<SolveRequest>) => {
  const msg = ev.data;
  const t0 = performance.now();

  if (msg.mode === "qi" && msg.qiInput) {
    const sol = solveNearAxisQi(msg.qiInput);
    if (sol.status !== "ok") {
      self.postMessage({
        requestId: msg.requestId,
        status: "infeasible",
        reason: sol.reason || "Smooth QI near-axis solve failed",
        runtimeMs: performance.now() - t0,
      });
      return;
    }

    const mesh = buildQiFluxSurfaceMesh(sol, msg.requestedRadius, 36);
    const boozer = msg.includeBoozer ? buildQiBoozerHeatmap(sol, mesh.rEval) : null;
    const vmecBoundary = msg.includeVmecBoundary
      ? fitVmecBoundaryFromNearAxis(sol, mesh.rEval, {
          B0: msg.qiInput.B0_vals?.[0] ?? 1.0,
          I2: msg.qiInput.I2 ?? 0.0,
          mpol: 6,
          ntor: 10,
        })
      : null;

    self.postMessage({
      requestId: msg.requestId,
      status: "ok",
      mode: "qi",
      runtimeMs: performance.now() - t0,
      solution: {
        mode: "qi",
        order: sol.order,
        nfp: sol.nfp,
        helicity: sol.helicity,
        axis_length: sol.axis_length,
        min_R0: sol.min_R0,
        iota: sol.iota,
        max_elongation: sol.max_elongation,
        min_L_grad_B: sol.min_L_grad_B,
        geometricMaxRadius: sol.geometricMaxRadius,
        phi: sol.phi,
        R0: sol.R0,
        Z0: sol.Z0,
        curvature: sol.curvature,
        torsion: sol.torsion,
        sigma: sol.sigma,
        elongation: sol.elongation,
        L_grad_B: sol.L_grad_B,
        effectiveRc: sol.effectiveRc,
        effectiveZs: sol.effectiveZs,
        omn_method: sol.omn_method,
      },
      mesh,
      boozer,
      vmecBoundary,
    });
    return;
  }

  const sol = solveNearAxis(msg.input);

  if (sol.status !== "ok") {
    self.postMessage({
      requestId: msg.requestId,
      status: "infeasible",
      reason: sol.reason || "Near-axis solve failed",
      runtimeMs: performance.now() - t0,
    });
    return;
  }

  const mesh = buildFluxSurfaceMesh(
    sol,
    msg.input,
    msg.requestedRadius,
    36,
    msg.maxRadiusOverride
  );
  const boozer = msg.includeBoozer ? buildBoozerHeatmap(sol, msg.input, mesh.rEval) : null;
  const vmecBoundary = msg.includeVmecBoundary
    ? fitVmecBoundaryFromNearAxis(sol, mesh.rEval, {
        rc: msg.input.rc,
        zs: msg.input.zs,
        B0: msg.input.B0 ?? 1.0,
        I2: msg.input.I2 ?? 0.0,
        mpol: 6,
        ntor: 10,
      })
    : null;

  self.postMessage({
    requestId: msg.requestId,
    status: "ok",
    mode: "qs",
    runtimeMs: performance.now() - t0,
    solution: {
      mode: "qs",
      order: sol.order,
      nfp: sol.nfp,
      helicity: sol.helicity,
      axis_length: sol.axis_length,
      min_R0: sol.min_R0,
      iota: sol.iota,
      max_elongation: sol.max_elongation,
      min_L_grad_B: sol.min_L_grad_B,
      geometricMaxRadius: sol.geometricMaxRadius,
      phi: sol.phi,
      R0: sol.R0,
      Z0: sol.Z0,
      curvature: sol.curvature,
      torsion: sol.torsion,
      sigma: sol.sigma,
      elongation: sol.elongation,
      L_grad_B: sol.L_grad_B,
    },
    mesh,
    boozer,
    vmecBoundary,
  });
};
