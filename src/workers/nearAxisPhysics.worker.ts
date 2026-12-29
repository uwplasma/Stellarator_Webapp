/// <reference lib="webworker" />

import {
  solveNearAxis,
  buildFluxSurfaceMesh,
  buildBoozerHeatmap,
  type NearAxisInput,
} from "../lib/nearAxisMath";

interface SolveRequest {
  requestId: number;
  input: NearAxisInput;
  requestedRadius?: number;
  maxRadiusOverride?: number;
  includeBoozer?: boolean;
}

self.onmessage = (ev: MessageEvent<SolveRequest>) => {
  const msg = ev.data;
  const t0 = performance.now();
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

  self.postMessage({
    requestId: msg.requestId,
    status: "ok",
    runtimeMs: performance.now() - t0,
    solution: {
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
  });
};
