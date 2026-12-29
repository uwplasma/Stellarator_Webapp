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
import {
  solveNearAxisSecondOrder,
  buildSecondOrderFluxSurfaceMesh,
  buildSecondOrderBoozerHeatmap,
} from "../lib/nearAxisSecondOrder";
import { fitVmecBoundaryFromNearAxis } from "../lib/vmecSurface";
import { buildFieldJetTargetFromNearAxis } from "../lib/fieldJetCoilSolver";

interface SolveRequest {
  requestId: number;
  mode?: "qs" | "qi";
  order?: "r1" | "r2";
  input: NearAxisInput & { B2c?: number; B2s?: number; p2?: number };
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

    const fieldJetTarget = buildFieldJetTargetFromNearAxis(sol, {
      name: `Smooth QI (nfp=${sol.nfp})`,
      slug: `builder_qi_nfp${sol.nfp}`,
      plasmaRadius: mesh.rEval,
      plasmaBoundary: vmecBoundary ?? undefined,
      nEval: 18,
    });

    // 1D |B| cuts along phi at theta = 0 (outboard) and theta = pi (inboard)
    const n = sol.nphi;
    const bSurfOut = new Float64Array(n);
    const bSurfIn = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const shift = (sol.iota - sol.iotaN) * sol.varphi[i];
      const c0 = Math.cos(-shift);
      const s0 = Math.sin(-shift);
      const d0 = sol.curvature[i] * (sol.X1c[i] * c0 + sol.X1s[i] * s0);
      bSurfOut[i] = sol.B0Profile[i] * (1.0 + mesh.rEval * d0);
      bSurfIn[i] = sol.B0Profile[i] * (1.0 - mesh.rEval * d0);
    }

    self.postMessage({
      requestId: msg.requestId,
      status: "ok",
      mode: "qi",
      runtimeMs: performance.now() - t0,
      solution: {
        mode: "qi",
        order: "r1",
        nfp: sol.nfp,
        helicity: sol.helicity,
        axis_length: sol.axis_length,
        min_R0: sol.min_R0,
        iota: sol.iota,
        iotaN: sol.iotaN,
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
        B0Profile: sol.B0Profile,
        bSurfOut,
        bSurfIn,
        effectiveRc: sol.effectiveRc,
        effectiveZs: sol.effectiveZs,
        omn_method: sol.omn_method,
      },
      mesh,
      boozer,
      vmecBoundary,
      fieldJetTarget,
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

  const wantR2 = msg.order === "r2";
  const r2Sol = wantR2 ? solveNearAxisSecondOrder(sol, msg.input) : null;
  const useR2 = Boolean(r2Sol && r2Sol.status === "ok");

  const mesh =
    useR2 && r2Sol
      ? buildSecondOrderFluxSurfaceMesh(sol, r2Sol, msg.input, msg.requestedRadius, 36)
      : buildFluxSurfaceMesh(sol, msg.input, msg.requestedRadius, 36, msg.maxRadiusOverride);

  const boozer = msg.includeBoozer
    ? useR2 && r2Sol
      ? buildSecondOrderBoozerHeatmap(sol, r2Sol, msg.input, mesh.rEval)
      : buildBoozerHeatmap(sol, msg.input, mesh.rEval)
    : null;

  const vmecBoundary = msg.includeVmecBoundary
    ? fitVmecBoundaryFromNearAxis(sol, mesh.rEval, {
        rc: msg.input.rc,
        zs: msg.input.zs,
        B0: msg.input.B0 ?? 1.0,
        I2: msg.input.I2 ?? 0.0,
        p2: msg.input.p2 ?? 0.0,
        mpol: 6,
        ntor: 10,
      })
    : null;

  const fieldJetTarget = buildFieldJetTargetFromNearAxis(sol, {
    name: `QS (nfp=${sol.nfp})`,
    slug: `builder_qs_nfp${sol.nfp}`,
    B0: msg.input.B0 ?? 1.0,
    etabar: msg.input.etabar,
    plasmaRadius: mesh.rEval,
    plasmaBoundary: vmecBoundary ?? undefined,
    nEval: 18,
  });

  // 1D |B| cuts along phi at vartheta = 0 and pi
  const B0 = msg.input.B0 ?? 1.0;
  const n = sol.nphi;
  const B0Profile = new Float64Array(n).fill(B0);
  const bSurfOut = new Float64Array(n);
  const bSurfIn = new Float64Array(n);
  const r2Sq = mesh.rEval * mesh.rEval;
  for (let i = 0; i < n; i++) {
    const b2Term = useR2 && r2Sol ? r2Sq * (r2Sol.B20[i] + r2Sol.B2c) : 0.0;
    bSurfOut[i] = B0 * (1.0 + mesh.rEval * msg.input.etabar) + b2Term;
    bSurfIn[i] = B0 * (1.0 - mesh.rEval * msg.input.etabar) + b2Term;
  }

  self.postMessage({
    requestId: msg.requestId,
    status: "ok",
    mode: "qs",
    runtimeMs: performance.now() - t0,
    solution: {
      mode: "qs",
      order: useR2 ? "r2" : "r1",
      nfp: sol.nfp,
      helicity: sol.helicity,
      axis_length: sol.axis_length,
      min_R0: sol.min_R0,
      iota: sol.iota,
      iotaN: sol.iotaN,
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
      B0Profile,
      bSurfOut,
      bSurfIn,
      r2:
        useR2 && r2Sol
          ? {
              B20: r2Sol.B20,
              B20_mean: r2Sol.B20_mean,
              B20_variation: r2Sol.B20_variation,
              d2_volume_d_psi2: r2Sol.d2_volume_d_psi2,
              DWell_times_r2: r2Sol.DWell_times_r2,
              DMerc_times_r2: r2Sol.DMerc_times_r2,
              r_singularity: r2Sol.r_singularity,
              r_singularity_vs_varphi: r2Sol.r_singularity_vs_varphi,
            }
          : null,
    },
    mesh,
    boozer,
    vmecBoundary,
    fieldJetTarget,
  });
};
