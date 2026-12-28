/// <reference lib="webworker" />

import {
  solveNearAxis,
  buildFluxSurfaceMesh,
  buildBoozerHeatmap,
  computeFourierBoundary,
  type NearAxisInput,
} from "../lib/nearAxisMath";

interface SolveRequest {
  requestId: number;
  input: NearAxisInput;
  requestedRadius?: number;
  includeBoozer?: boolean;
  includeFourier?: boolean;
}

self.onmessage = (ev: MessageEvent<SolveRequest>) => {
  const { requestId, input, requestedRadius, includeBoozer, includeFourier } = ev.data;
  const t0 = performance.now();
  const solution = solveNearAxis(input);

  if (solution.status !== "ok") {
    self.postMessage({
      requestId,
      status: "infeasible",
      reason: solution.reason ?? "Unable to solve near-axis equilibrium",
      runtimeMs: performance.now() - t0,
    });
    return;
  }

  const mesh = buildFluxSurfaceMesh(solution, input, requestedRadius, 36);
  const boozer = includeBoozer ? buildBoozerHeatmap(solution, input, mesh.rEval, 48, 48) : null;
  const fourier = includeFourier ? computeFourierBoundary(solution, input, mesh.rEval, 4, 4) : null;

  self.postMessage({
    requestId,
    status: "ok",
    runtimeMs: performance.now() - t0,
    solution: {
      order: solution.order,
      nfp: solution.nfp,
      nphi: solution.nphi,
      helicity: solution.helicity,
      axis_length: solution.axis_length,
      min_R0: solution.min_R0,
      iota: solution.iota,
      iotaN: solution.iotaN,
      max_elongation: solution.max_elongation,
      min_L_grad_B: solution.min_L_grad_B,
      r_singularity: solution.r_singularity,
      B20_variation: solution.B20_variation,
      phi: solution.phi,
      R0: solution.R0,
      Z0: solution.Z0,
      curvature: solution.curvature,
      torsion: solution.torsion,
      sigma: solution.sigma,
      elongation: solution.elongation,
      L_grad_B: solution.L_grad_B,
      B20: solution.B20,
    },
    mesh,
    boozer,
    fourier,
  });
};
