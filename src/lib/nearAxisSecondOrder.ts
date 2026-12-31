/**
 * Pure TypeScript (Float64) 2nd-order quasisymmetric near-axis solver (Landreman & Sengupta 2019,
 * Appendix A.2) matching uwplasma/NEARAX second_order.py and diagnostics.py to < 1e-6.
 */

import {
  spectralDiffMatrix,
  solveLinearSystem,
  type BoozerHeatmap,
  type FluxSurfaceMesh,
  type NearAxisInput,
  type NearAxisResult,
} from "./nearAxisMath";

export interface NearAxisSecondOrderInput extends NearAxisInput {
  B2c?: number;
  B2s?: number;
  p2?: number;
}

export interface NearAxisSecondOrderResult {
  status: "ok" | "infeasible";
  reason?: string;
  order: "r2";
  B2c: number;
  B2s: number;
  p2: number;
  G2: number;
  B20: Float64Array;
  B20_mean: number;
  B20_variation: number;
  X20: Float64Array;
  X2c: Float64Array;
  X2s: Float64Array;
  Y20: Float64Array;
  Y2c: Float64Array;
  Y2s: Float64Array;
  Z20: Float64Array;
  Z2c: Float64Array;
  Z2s: Float64Array;
  d2_volume_d_psi2: number;
  DWell_times_r2: number;
  DGeod_times_r2: number;
  DMerc_times_r2: number;
  r_singularity: number;
  r_singularity_vs_varphi: Float64Array;
  /** On-axis Cartesian B field (nphi * 3). */
  B_axis: Float64Array;
  /** On-axis Cartesian grad B tensor (nphi * 9, row-major [comp][deriv]). */
  grad_B_axis: Float64Array;
}

const TWO_PI = 2.0 * Math.PI;
const MU0 = 4.0e-7 * Math.PI;

function matVec(A: Float64Array, x: Float64Array, n: number): Float64Array {
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0.0;
    const row = i * n;
    for (let j = 0; j < n; j++) s += A[row + j] * x[j];
    y[i] = s;
  }
  return y;
}

function emptyR2(reason: string): NearAxisSecondOrderResult {
  const z = new Float64Array(0);
  return {
    status: "infeasible",
    reason,
    order: "r2",
    B2c: 0,
    B2s: 0,
    p2: 0,
    G2: Number.NaN,
    B20: z,
    B20_mean: Number.NaN,
    B20_variation: Number.NaN,
    X20: z,
    X2c: z,
    X2s: z,
    Y20: z,
    Y2c: z,
    Y2s: z,
    Z20: z,
    Z2c: z,
    Z2s: z,
    d2_volume_d_psi2: Number.NaN,
    DWell_times_r2: Number.NaN,
    DGeod_times_r2: Number.NaN,
    DMerc_times_r2: Number.NaN,
    r_singularity: Number.NaN,
    r_singularity_vs_varphi: z,
    B_axis: z,
    grad_B_axis: z,
  };
}

/** Compute exact Cartesian B_axis (nphi*3) and grad_B_axis (nphi*9) from a 1st-order QS solution. */
export function computeAxisFieldJetQs(
  sol: NearAxisResult,
  input: NearAxisInput
): { B_axis: Float64Array; grad_B_axis: Float64Array } {
  const n = sol.nphi;
  const B0 = input.B0 ?? 1.0;
  const sG = 1.0;
  const spsi = 1.0;
  const Dphi = spectralDiffMatrix(n, sol.nfp);
  const Dvarphi = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    const scale = sol.axis_length / (TWO_PI * sol.d_l_d_phi[i]);
    const row = i * n;
    for (let j = 0; j < n; j++) Dvarphi[row + j] = scale * Dphi[row + j];
  }

  const dX1c = matVec(Dvarphi, sol.X1c, n);
  const dY1s = matVec(Dvarphi, sol.Y1s, n);
  const dY1c = matVec(Dvarphi, sol.Y1c, n);
  const lp = sol.axis_length / TWO_PI;
  const factor = (spsi * B0) / lp;

  const B_axis = new Float64Array(n * 3);
  const grad_B_axis = new Float64Array(n * 9);

  for (let i = 0; i < n; i++) {
    const p = sol.phi[i];
    const cp = Math.cos(p);
    const sp = Math.sin(p);

    const tX = sol.tangentR[i] * cp - sol.tangentPhi[i] * sp;
    const tY = sol.tangentR[i] * sp + sol.tangentPhi[i] * cp;
    const tZ = sol.tangentZ[i];

    const nX = sol.normalR[i] * cp - sol.normalPhi[i] * sp;
    const nY = sol.normalR[i] * sp + sol.normalPhi[i] * cp;
    const nZ = sol.normalZ[i];

    const bX = sol.binormalR[i] * cp - sol.binormalPhi[i] * sp;
    const bY = sol.binormalR[i] * sp + sol.binormalPhi[i] * cp;
    const bZ = sol.binormalZ[i];

    B_axis[i * 3] = sG * B0 * tX;
    B_axis[i * 3 + 1] = sG * B0 * tY;
    B_axis[i * 3 + 2] = sG * B0 * tZ;

    const k = sol.curvature[i];
    const x1c = sol.X1c[i];
    const y1s = sol.Y1s[i];
    const y1c = sol.Y1c[i];
    const twist = sG * spsi * lp * sol.torsion[i];
    const tn = sG * B0 * k;
    const nt = tn;
    const bb = factor * (x1c * dY1s[i] - sol.iotaN * x1c * y1c);
    const nn = factor * (dX1c[i] * y1s + sol.iotaN * x1c * y1c);
    const bn = factor * (-twist - sol.iotaN * x1c * x1c);
    const nb =
      factor * (dY1c[i] * y1s - dY1s[i] * y1c + twist + sol.iotaN * (y1s * y1s + y1c * y1c));

    // Matches NEARAX _assemble_gradient: swapaxes(sum c_ab outer(a, b), -1, -2) => G[fieldComp, derivDir]
    // outer(a, b)[r, c] = a[r] * b[c]; after transpose => [c, r] = b[c] * a[r]
    const t = [tX, tY, tZ];
    const nv = [nX, nY, nZ];
    const bv = [bX, bY, bZ];
    const base = i * 9;
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        // Entry (r=fieldComp, c=derivDir) = transposed pyqsc expression[c, r]
        grad_B_axis[base + r * 3 + c] =
          nn * nv[c] * nv[r] +
          bn * bv[c] * nv[r] +
          nb * nv[c] * bv[r] +
          bb * bv[c] * bv[r] +
          tn * t[c] * nv[r] +
          nt * nv[c] * t[r];
      }
    }
  }

  return { B_axis, grad_B_axis };
}

/**
 * Second derivatives of the vacuum field on the axis along the normal, twice, for its normal (nnn) and binormal (nnb)
 * components. Matches total_field_jet of NEARAX. Moving along the normal at first order changes r cos(theta) by
 * a = 1/X1c and r sin(theta) by b = -Y1c/(X1c Y1s). The chain rule then needs the vectors of the second-order solution.
 */
export function axisSecondDerivativesQs(
  sol: NearAxisResult,
  r2: NearAxisSecondOrderResult,
  B0: number
): { nnn: Float64Array; nnb: Float64Array } {
  const n = sol.nphi;
  const lp = sol.axis_length / TWO_PI;
  const { iotaN, curvature, torsion, X1c, Y1c, Y1s } = sol;
  const { grad_B_axis } = computeAxisFieldJetQs(sol, { rc: [1.0], zs: [0.0], nfp: sol.nfp, etabar: 1.0, B0 });
  const Dphi = spectralDiffMatrix(n, sol.nfp);
  type Vectors = [Float64Array, Float64Array, Float64Array];
  const combine = (f: (i: number) => number) => Float64Array.from({ length: n }, (_, i) => f(i));
  // Derivative with the toroidal angle of a vector with components along n, b and t. Only n and b are needed.
  const along = ([x, y, z]: Vectors) => {
    const [dx, dy] = [matVec(Dphi, x, n), matVec(Dphi, y, n)];
    const scale = (i: number) => lp / sol.d_l_d_phi[i];
    return [
      combine((i) => scale(i) * dx[i] - lp * torsion[i] * y[i] + lp * curvature[i] * z[i]),
      combine((i) => scale(i) * dy[i] + lp * torsion[i] * x[i]),
    ];
  };
  const zero = new Float64Array(n);
  const d1: Vectors = [X1c, Y1c, zero];
  const d2: Vectors = [zero, Y1s, zero];
  const pair = (mean: Float64Array, cosine: Float64Array, sign: number) => combine((i) => 2 * (mean[i] + sign * cosine[i]));
  const h11: Vectors = [pair(r2.X20, r2.X2c, 1), pair(r2.Y20, r2.Y2c, 1), pair(r2.Z20, r2.Z2c, 1)];
  const h22: Vectors = [pair(r2.X20, r2.X2c, -1), pair(r2.Y20, r2.Y2c, -1), pair(r2.Z20, r2.Z2c, -1)];
  const h12: Vectors = [pair(zero, r2.X2s, 1), pair(zero, r2.Y2s, 1), pair(zero, r2.Z2s, 1)];
  const [s1, s2, s11, s12, s22] = [d1, d2, h11, h12, h22].map(along);

  const second = [0, 1].map((k) =>
    combine((i) => {
      const a = 1 / X1c[i];
      const b = -Y1c[i] / (X1c[i] * Y1s[i]);
      const v1 = s1[k][i] + iotaN * d2[k][i];
      const v2 = s2[k][i] - iotaN * d1[k][i];
      const v11 = s11[k][i] + 2 * iotaN * h12[k][i];
      const v12 = s12[k][i] + iotaN * (h22[k][i] - h11[k][i]);
      const v22 = s22[k][i] - 2 * iotaN * h12[k][i];
      const change = 2 * curvature[i] * X1c[i];
      let value = (B0 / lp) * (a * a * (2 * change * v1 + v11) + 2 * a * b * (change * v2 + v12) + b * b * v22);
      // Less the gradient along the bend of the path
      const [c, q] = [Math.cos(sol.phi[i]), Math.sin(sol.phi[i])];
      const turned = (r: number, p: number, z: number) => [r * c - p * q, r * q + p * c, z];
      const frame = [
        turned(sol.normalR[i], sol.normalPhi[i], sol.normalZ[i]),
        turned(sol.binormalR[i], sol.binormalPhi[i], sol.binormalZ[i]),
        turned(sol.tangentR[i], sol.tangentPhi[i], sol.tangentZ[i]),
      ];
      const bend = [0, 1, 2].map((m) => a * a * h11[m][i] + 2 * a * b * h12[m][i] + b * b * h22[m][i]);
      for (let row = 0; row < 3; row++)
        for (let col = 0; col < 3; col++) {
          const step = bend[0] * frame[0][col] + bend[1] * frame[1][col] + bend[2] * frame[2][col];
          value -= frame[k][row] * grad_B_axis[9 * i + 3 * row + col] * step;
        }
      return value;
    })
  );
  return { nnn: second[0], nnb: second[1] };
}

/**
 * Solve the complete 2nd-order quasisymmetric near-axis equations (B20, X2/Y2/Z2, Mercier,
 * magnetic well, and exact quadratic-map r_singularity) in pure Float64 TypeScript (< 3 ms).
 */
export function solveNearAxisSecondOrder(
  sol: NearAxisResult,
  input: NearAxisSecondOrderInput
): NearAxisSecondOrderResult {
  if (sol.status !== "ok") {
    return emptyR2(sol.reason ?? "1st-order solution is infeasible");
  }
  const n = sol.nphi;
  const B0 = input.B0 ?? 1.0;
  const I2 = input.I2 ?? 0.0;
  const p2 = input.p2 ?? 0.0;
  const B2c = input.B2c ?? 0.0;
  const B2s = input.B2s ?? 0.0;
  if (input.sigma0 !== undefined && (!Number.isFinite(input.sigma0) || Math.abs(input.sigma0) > 1e-12)) {
    return emptyR2(
      "Non-zero sigma0 breaks stellarator symmetry and is not supported by the stellarator-symmetric 2nd-order QS solver."
    );
  }
  if (!Number.isFinite(B2s) || Math.abs(B2s) > 1e-12) {
    return emptyR2(
      "Non-zero B2s breaks stellarator symmetry and is not supported by the stellarator-symmetric 2nd-order QS solver."
    );
  }
  const sG = 1.0;
  const spsi = 1.0;
  const Bbar = spsi * B0;
  const lp = sol.axis_length / TWO_PI;
  const G0 = sG * B0 * lp;
  const iotaN = sol.iotaN;

  if (!Number.isFinite(iotaN) || Math.abs(iotaN) < 1e-8) {
    return emptyR2("2nd-order solve requires non-zero iotaN");
  }

  const Dphi = spectralDiffMatrix(n, sol.nfp);
  const D = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    const scale = sol.axis_length / (TWO_PI * sol.d_l_d_phi[i]);
    const row = i * n;
    for (let j = 0; j < n; j++) D[row + j] = scale * Dphi[row + j];
  }

  const X1c = sol.X1c;
  const Y1s = sol.Y1s;
  const Y1c = sol.Y1c;
  const kappa = sol.curvature;
  const tau = sol.torsion;

  const beta1s = (-4.0 * sG * spsi * MU0 * p2 * input.etabar * lp) / (iotaN * B0 * B0);
  const b1s = 0.5 * beta1s * lp;

  const V1 = new Float64Array(n);
  const V2 = new Float64Array(n);
  const V3 = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    V1[i] = X1c[i] * X1c[i] + Y1s[i] * Y1s[i] + Y1c[i] * Y1c[i];
    V2[i] = 2.0 * Y1s[i] * Y1c[i];
    V3[i] = X1c[i] * X1c[i] + Y1c[i] * Y1c[i] - Y1s[i] * Y1s[i];
  }

  const dV1 = matVec(D, V1, n);
  const dV2 = matVec(D, V2, n);
  const dV3 = matVec(D, V3, n);

  const Z20 = new Float64Array(n);
  const Z2s = new Float64Array(n);
  const Z2c = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    Z20[i] = -dV1[i] / (8.0 * lp);
    Z2s[i] = -(dV2[i] - 2.0 * iotaN * V3[i]) / (8.0 * lp);
    Z2c[i] = -(dV3[i] + 2.0 * iotaN * V2[i]) / (8.0 * lp);
  }

  const dX1c = matVec(D, X1c, n);
  const dY1s = matVec(D, Y1s, n);
  const dY1c = matVec(D, Y1c, n);
  const dZ20 = matVec(D, Z20, n);
  const dZ2s = matVec(D, Z2s, n);
  const dZ2c = matVec(D, Z2c, n);

  const T20 = new Float64Array(n);
  const T2s = new Float64Array(n);
  const T2c = new Float64Array(n);
  const X2s = new Float64Array(n);
  const X2c = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const qs = -iotaN * X1c[i] - Y1s[i] * tau[i] * lp;
    const qc = dX1c[i] - Y1c[i] * tau[i] * lp;
    const rs = dY1s[i] - iotaN * Y1c[i];
    const rc = dY1c[i] + iotaN * Y1s[i] + X1c[i] * tau[i] * lp;
    const k2 = kappa[i] * kappa[i];
    const lp2 = lp * lp;
    T20[i] =
      0.5 * k2 * X1c[i] * X1c[i] -
      dZ20[i] / lp -
      (MU0 * p2) / (B0 * B0) -
      (qs * qs + qc * qc + rs * rs + rc * rc) / (4.0 * lp2);
    T2s[i] = -(dZ2s[i] - 2.0 * iotaN * Z2c[i]) / lp - (qc * qs + rc * rs) / (2.0 * lp2);
    T2c[i] =
      0.5 * k2 * X1c[i] * X1c[i] -
      (dZ2c[i] + 2.0 * iotaN * Z2s[i]) / lp -
      (qc * qc - qs * qs + rc * rc - rs * rs) / (4.0 * lp2);
    X2s[i] = (B2s / B0 - T2s[i]) / kappa[i];
    X2c[i] = (B2c / B0 - T2c[i]) / kappa[i];
  }

  const G2 = (-MU0 * p2 * G0) / (B0 * B0) - sol.iota * I2;

  // Evaluate force balance for X1s = 0, beta_0 = beta_1c = 0:
  // Linear operator maps u = [X20, Y20] -> [first, second] of size 2n.
  const Gcoef = (4.0 * G0) / Bbar;
  const currCoef = (I2 / Bbar) * lp;
  const dX2s = matVec(D, X2s, n);
  const dX2c = matVec(D, X2c, n);

  const solveArea = (
    X20v: Float64Array,
    Y20v: Float64Array,
    includeConst: boolean
  ): { Y2s: Float64Array; Y2c: Float64Array } => {
    const y2s = new Float64Array(n);
    const y2c = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const x1c = X1c[i];
      const halfJac = includeConst ? ((sG * Bbar) / (2.0 * B0)) * kappa[i] : 0.0;
      const x2s = includeConst ? X2s[i] : 0.0;
      const x2c = includeConst ? X2c[i] : 0.0;
      const area1 = x1c * Y20v[i] + x2s * Y1s[i] + (x2c - X20v[i]) * Y1c[i];
      const area2 = (X20v[i] + x2c) * Y1s[i] - x2s * Y1c[i] + halfJac * x1c;
      y2s[i] = -area2 / x1c;
      y2c[i] = area1 / x1c;
    }
    return { Y2s: y2s, Y2c: y2c };
  };

  const forceBalance = (
    X20v: Float64Array,
    Y20v: Float64Array,
    Y2sv: Float64Array,
    Y2cv: Float64Array,
    dX20v: Float64Array,
    dY20v: Float64Array,
    dY2sv: Float64Array,
    dY2cv: Float64Array,
    includeConst: boolean
  ): { first: Float64Array; second: Float64Array } => {
    const first = new Float64Array(n);
    const second = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const twist = tau[i] * lp;
      const bend = kappa[i] * lp;
      const half = 0.5 * kappa[i];
      const x1c = X1c[i];
      const y1s = Y1s[i];
      const y1c = Y1c[i];
      const z20 = Z20[i];
      const z2s = Z2s[i];
      const z2c = Z2c[i];
      const x2s = includeConst ? X2s[i] : 0.0;
      const x2c = includeConst ? X2c[i] : 0.0;
      const dx2s = includeConst ? dX2s[i] : 0.0;
      const dx2c = includeConst ? dX2c[i] : 0.0;
      const cFlag = includeConst ? 1.0 : 0.0;

      const fX0 =
        dX20v[i] -
        twist * Y20v[i] +
        cFlag * bend * z20 -
        Gcoef * (Y2cv[i] * z2s - Y2sv[i] * z2c) -
        currCoef * (cFlag * half * x1c * y1c - 2.0 * Y20v[i]) +
        cFlag * b1s * y1c;

      const fXs =
        dx2s -
        2.0 * iotaN * x2c -
        twist * Y2sv[i] +
        cFlag * bend * z2s -
        Gcoef * (-Y20v[i] * z2c + Y2cv[i] * z20) -
        currCoef * (cFlag * half * x1c * y1s - 2.0 * Y2sv[i]) -
        cFlag * b1s * y1s;

      const fXc =
        dx2c +
        2.0 * iotaN * x2s -
        twist * Y2cv[i] +
        cFlag * bend * z2c -
        Gcoef * (Y20v[i] * z2s - Y2sv[i] * z20) -
        currCoef * (cFlag * half * x1c * y1c - 2.0 * Y2cv[i]) -
        cFlag * b1s * y1c;

      const fY0 =
        dY20v[i] +
        twist * X20v[i] -
        Gcoef * (x2s * z2c - x2c * z2s) -
        currCoef * (-cFlag * half * x1c * x1c + 2.0 * X20v[i]) -
        cFlag * b1s * x1c;

      const fYs =
        dY2sv[i] -
        2.0 * iotaN * Y2cv[i] +
        twist * x2s -
        Gcoef * (X20v[i] * z2c - x2c * z20) -
        currCoef * (2.0 * x2s);

      const fYc =
        dY2cv[i] +
        2.0 * iotaN * Y2sv[i] +
        twist * x2c -
        Gcoef * (x2s * z20 - X20v[i] * z2s) -
        currCoef * (-cFlag * half * x1c * x1c + 2.0 * x2c) +
        cFlag * b1s * x1c;

      // With X1s = 0:
      first[i] = x1c * fXs - y1s * fY0 + y1c * fYs - y1s * fYc;
      second[i] = -x1c * fX0 + x1c * fXc - y1c * fY0 + y1s * fYs + y1c * fYc;
    }
    return { first, second };
  };

  // Assemble exact 2n x 2n linear system using the same structure as NEARAX _matrix(e)
  const zero = new Float64Array(n);
  const one = new Float64Array(n).fill(1.0);

  const of_dY2s = forceBalance(zero, zero, zero, zero, zero, zero, one, zero, false);
  const of_dY2c = forceBalance(zero, zero, zero, zero, zero, zero, zero, one, false);

  const M = 2 * n;
  const mat = new Float64Array(M * M);

  const fillBlockColumn = (colBlock: 0 | 1) => {
    const X20u = colBlock === 0 ? one : zero;
    const Y20u = colBlock === 1 ? one : zero;
    const { Y2s: as, Y2c: ac } = solveArea(X20u, Y20u, false);
    const local = forceBalance(X20u, Y20u, as, ac, zero, zero, zero, zero, false);
    const of_du = forceBalance(zero, zero, zero, zero, X20u, Y20u, zero, zero, false);

    const rowParts = [
      { c0: local.first, c1: of_du.first, s: of_dY2s.first, c: of_dY2c.first, rowOff: 0 },
      { c0: local.second, c1: of_du.second, s: of_dY2s.second, c: of_dY2c.second, rowOff: n },
    ];
    const colOff = colBlock * n;
    for (const rp of rowParts) {
      for (let i = 0; i < n; i++) {
        const matRow = (rp.rowOff + i) * M + colOff;
        const dRow = i * n;
        const c1i = rp.c1[i];
        const si = rp.s[i];
        const ci = rp.c[i];
        for (let j = 0; j < n; j++) {
          const dij = D[dRow + j];
          let val = c1i * dij + si * dij * as[j] + ci * dij * ac[j];
          if (i === j) val += rp.c0[i];
          mat[matRow + j] = val;
        }
      }
    }
  };

  fillBlockColumn(0);
  fillBlockColumn(1);

  // RHS = -linear_system(u = 0)
  const area0 = solveArea(zero, zero, true);
  const dY2s0 = matVec(D, area0.Y2s, n);
  const dY2c0 = matVec(D, area0.Y2c, n);
  const fb0 = forceBalance(zero, zero, area0.Y2s, area0.Y2c, zero, zero, dY2s0, dY2c0, true);
  const rhs = new Float64Array(M);
  for (let i = 0; i < n; i++) {
    rhs[i] = -fb0.first[i];
    rhs[n + i] = -fb0.second[i];
  }

  const u = solveLinearSystem(mat, rhs, M);
  if (!u) {
    return emptyR2("2nd-order linear system became singular");
  }

  const X20 = u.slice(0, n);
  const Y20 = u.slice(n, M);
  const { Y2s, Y2c } = solveArea(X20, Y20, true);

  const B20 = new Float64Array(n);
  let sumB20Dl = 0.0;
  let sumDl = 0.0;
  let minB20 = Number.POSITIVE_INFINITY;
  let maxB20 = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < n; i++) {
    const b20 = B0 * (kappa[i] * X20[i] + T20[i]);
    B20[i] = b20;
    sumB20Dl += b20 * sol.d_l_d_phi[i];
    sumDl += sol.d_l_d_phi[i];
    if (b20 < minB20) minB20 = b20;
    if (b20 > maxB20) maxB20 = b20;
  }
  const B20_mean = sumB20Dl / sumDl;
  const B20_variation = maxB20 - minB20;

  // Exact Mercier diagnostics matching NEARAX diagnostics.py
  const eta2 = input.etabar * input.etabar;
  const eta4 = eta2 * eta2;
  let intSum = 0.0;
  for (let i = 0; i < n; i++) {
    const k2 = kappa[i] * kappa[i];
    const k4 = k2 * k2;
    const s2 = sol.sigma[i] * sol.sigma[i];
    const num = eta4 + k4 * s2 + eta2 * k2;
    const den = eta4 + k4 * (1.0 + s2) + 2.0 * eta2 * k2;
    intSum += (sol.d_l_d_phi[i] * num) / den;
  }
  const weightedIntegral =
    (intSum * (TWO_PI / (sol.nfp * n)) * sol.nfp * TWO_PI) / sol.axis_length;
  const absG0 = Math.abs(G0);
  const DGeod_times_r2 =
    ((-2.0 * MU0 * MU0 * p2 * p2 * Math.pow(G0, 4) * eta2) /
      (Math.pow(Math.PI, 3) * Math.pow(B0, 10) * iotaN * iotaN)) *
    weightedIntegral;
  const d2_volume_d_psi2 =
    ((4.0 * Math.PI * Math.PI * absG0) / (B0 * B0 * B0)) *
    (3.0 * eta2 - (4.0 * B20_mean) / B0 + (2.0 * (G2 + sol.iota * I2)) / G0);
  const DWell_times_r2 =
    ((MU0 * p2 * absG0) / (8.0 * Math.pow(Math.PI, 4) * B0 * B0 * B0)) *
    (d2_volume_d_psi2 -
      (8.0 * Math.PI * Math.PI * MU0 * p2 * absG0) / Math.pow(B0, 5));
  const DMerc_times_r2 = DWell_times_r2 + DGeod_times_r2;

  // Exact singularity_diagnostics matching NEARAX diagnostics.py
  const dPhiDVarphi = new Float64Array(n);
  for (let i = 0; i < n; i++) dPhiDVarphi[i] = sol.axis_length / (TWO_PI * sol.d_l_d_phi[i]);

  const diffCyl = (vR: Float64Array, vP: Float64Array, vZ: Float64Array) => {
    const dR = matVec(D, vR, n);
    const dP = matVec(D, vP, n);
    const dZ = matVec(D, vZ, n);
    for (let i = 0; i < n; i++) {
      dR[i] -= dPhiDVarphi[i] * vP[i];
      dP[i] += dPhiDVarphi[i] * vR[i];
    }
    return { r: dR, p: dP, z: dZ };
  };

  const toCartVec = (vR: Float64Array, vP: Float64Array, vZ: Float64Array) => {
    const out = new Float64Array(n * 3);
    for (let i = 0; i < n; i++) {
      const cp = Math.cos(sol.phi[i]);
      const sp = Math.sin(sol.phi[i]);
      out[i * 3] = vR[i] * cp - vP[i] * sp;
      out[i * 3 + 1] = vR[i] * sp + vP[i] * cp;
      out[i * 3 + 2] = vZ[i];
    }
    return out;
  };

  const d1R = new Float64Array(n), d1P = new Float64Array(n), d1Z = new Float64Array(n);
  const d2R = new Float64Array(n), d2P = new Float64Array(n), d2Z = new Float64Array(n);
  const h11R = new Float64Array(n), h11P = new Float64Array(n), h11Z = new Float64Array(n);
  const h12R = new Float64Array(n), h12P = new Float64Array(n), h12Z = new Float64Array(n);
  const h22R = new Float64Array(n), h22P = new Float64Array(n), h22Z = new Float64Array(n);
  const axTR = new Float64Array(n), axTP = new Float64Array(n), axTZ = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    axTR[i] = lp * sol.tangentR[i];
    axTP[i] = lp * sol.tangentPhi[i];
    axTZ[i] = lp * sol.tangentZ[i];

    d1R[i] = X1c[i] * sol.normalR[i] + Y1c[i] * sol.binormalR[i];
    d1P[i] = X1c[i] * sol.normalPhi[i] + Y1c[i] * sol.binormalPhi[i];
    d1Z[i] = X1c[i] * sol.normalZ[i] + Y1c[i] * sol.binormalZ[i];

    d2R[i] = Y1s[i] * sol.binormalR[i];
    d2P[i] = Y1s[i] * sol.binormalPhi[i];
    d2Z[i] = Y1s[i] * sol.binormalZ[i];

    const xp = 2.0 * (X20[i] + X2c[i]);
    const yp = 2.0 * (Y20[i] + Y2c[i]);
    const zp = 2.0 * (Z20[i] + Z2c[i]);
    h11R[i] = xp * sol.normalR[i] + yp * sol.binormalR[i] + zp * sol.tangentR[i];
    h11P[i] = xp * sol.normalPhi[i] + yp * sol.binormalPhi[i] + zp * sol.tangentPhi[i];
    h11Z[i] = xp * sol.normalZ[i] + yp * sol.binormalZ[i] + zp * sol.tangentZ[i];

    h12R[i] = 2.0 * (X2s[i] * sol.normalR[i] + Y2s[i] * sol.binormalR[i] + Z2s[i] * sol.tangentR[i]);
    h12P[i] = 2.0 * (X2s[i] * sol.normalPhi[i] + Y2s[i] * sol.binormalPhi[i] + Z2s[i] * sol.tangentPhi[i]);
    h12Z[i] = 2.0 * (X2s[i] * sol.normalZ[i] + Y2s[i] * sol.binormalZ[i] + Z2s[i] * sol.tangentZ[i]);

    const xm = 2.0 * (X20[i] - X2c[i]);
    const ym = 2.0 * (Y20[i] - Y2c[i]);
    const zm = 2.0 * (Z20[i] - Z2c[i]);
    h22R[i] = xm * sol.normalR[i] + ym * sol.binormalR[i] + zm * sol.tangentR[i];
    h22P[i] = xm * sol.normalPhi[i] + ym * sol.binormalPhi[i] + zm * sol.tangentPhi[i];
    h22Z[i] = xm * sol.normalZ[i] + ym * sol.binormalZ[i] + zm * sol.tangentZ[i];
  }

  const d1p = diffCyl(d1R, d1P, d1Z);
  const d2p = diffCyl(d2R, d2P, d2Z);
  const h11p = diffCyl(h11R, h11P, h11Z);
  const h12p = diffCyl(h12R, h12P, h12Z);
  const h22p = diffCyl(h22R, h22P, h22Z);

  const T = toCartVec(axTR, axTP, axTZ);
  const D1 = toCartVec(d1R, d1P, d1Z);
  const D2 = toCartVec(d2R, d2P, d2Z);
  const D1P = toCartVec(d1p.r, d1p.p, d1p.z);
  const D2P = toCartVec(d2p.r, d2p.p, d2p.z);
  const H11 = toCartVec(h11R, h11P, h11Z);
  const H12 = toCartVec(h12R, h12P, h12Z);
  const H22 = toCartVec(h22R, h22P, h22Z);
  const H11P = toCartVec(h11p.r, h11p.p, h11p.z);
  const H12P = toCartVec(h12p.r, h12p.p, h12p.z);
  const H22P = toCartVec(h22p.r, h22p.p, h22p.z);

  const det3 = (A: Float64Array, B: Float64Array, C: Float64Array, i: number): number => {
    const k = i * 3;
    const cx = B[k + 1] * C[k + 2] - B[k + 2] * C[k + 1];
    const cy = B[k + 2] * C[k] - B[k] * C[k + 2];
    const cz = B[k] * C[k + 1] - B[k + 1] * C[k];
    return A[k] * cx + A[k + 1] * cy + A[k + 2] * cz;
  };

  const rSingVsVarphi = new Float64Array(n);
  let rSingMin = Number.POSITIVE_INFINITY;
  const nAng = 128;

  for (let i = 0; i < n; i++) {
    const g0 = det3(T, D1, D2, i);
    const g1c = det3(D1P, D1, D2, i) + det3(T, H11, D2, i) + det3(T, D1, H12, i);
    const g1s = det3(D2P, D1, D2, i) + det3(T, H12, D2, i) + det3(T, D1, H22, i);
    const q1sq =
      0.5 * det3(H11P, D1, D2, i) +
      det3(D1P, H11, D2, i) +
      det3(D1P, D1, H12, i) +
      det3(T, H11, H12, i);
    const q2sq =
      0.5 * det3(H22P, D1, D2, i) +
      det3(D2P, H12, D2, i) +
      det3(D2P, D1, H22, i) +
      det3(T, H12, H22, i);
    const q12 =
      det3(H12P, D1, D2, i) +
      det3(D1P, H12, D2, i) +
      det3(D2P, H11, D2, i) +
      det3(D1P, D1, H22, i) +
      det3(D2P, D1, H12, i) +
      det3(T, H11, H22, i) +
      det3(T, H12, H12, i);
    const g20 = 0.5 * (q1sq + q2sq);
    const g2c = 0.5 * (q1sq - q2sq);
    const g2s = 0.5 * q12;

    // Angular scan seed
    let bestR = Number.POSITIVE_INFINITY;
    let bestTh = 0.0;
    for (let j = 0; j < nAng; j++) {
      const th = (TWO_PI * j) / nAng;
      const lin = g1c * Math.cos(th) + g1s * Math.sin(th);
      const quad = g20 + g2s * Math.sin(2.0 * th) + g2c * Math.cos(2.0 * th);
      let rCand = Number.POSITIVE_INFINITY;
      if (Math.abs(quad) <= 1e-13) {
        if (Math.abs(lin) > 1e-14) {
          const rLin = -g0 / lin;
          if (rLin > 0) rCand = rLin;
        }
      } else {
        const disc = lin * lin - 4.0 * quad * g0;
        if (disc >= 0) {
          const s = Math.sqrt(disc);
          const r1 = (-lin - s) / (2.0 * quad);
          const r2 = (-lin + s) / (2.0 * quad);
          if (r1 > 0 && r1 < rCand) rCand = r1;
          if (r2 > 0 && r2 < rCand) rCand = r2;
        }
      }
      if (rCand < bestR) {
        bestR = rCand;
        bestTh = th;
      }
    }

    // Refine with 8 Newton steps on det = 0, d(det)/dtheta = 0
    if (Number.isFinite(bestR)) {
      let r = bestR;
      let th = bestTh;
      for (let it = 0; it < 8; it++) {
        const st = Math.sin(th);
        const ct = Math.cos(th);
        const s2 = Math.sin(2.0 * th);
        const c2 = Math.cos(2.0 * th);
        const lin = g1c * ct + g1s * st;
        const linP = -g1c * st + g1s * ct;
        const linPP = -lin;
        const quad = g20 + g2s * s2 + g2c * c2;
        const quadP = 2.0 * g2s * c2 - 2.0 * g2c * s2;
        const quadPP = -4.0 * (g2s * s2 + g2c * c2);
        const res0 = g0 + r * lin + r * r * quad;
        const res1 = r * linP + r * r * quadP;
        const j00 = lin + 2.0 * r * quad;
        const j01 = res1;
        const j10 = linP + 2.0 * r * quadP;
        const j11 = r * linPP + r * r * quadPP;
        const det = j00 * j11 - j01 * j10;
        if (Math.abs(det) < 1e-16) break;
        const dr = (-res0 * j11 + j01 * res1) / det;
        const dth = (-j00 * res1 + res0 * j10) / det;
        r = r + dr > 0 ? r + dr : 0.5 * r;
        th += dth;
      }
      bestR = r;
    }

    rSingVsVarphi[i] = bestR;
    if (bestR < rSingMin) rSingMin = bestR;
  }

  const { B_axis, grad_B_axis } = computeAxisFieldJetQs(sol, input);

  return {
    status: "ok",
    order: "r2",
    B2c,
    B2s,
    p2,
    G2,
    B20,
    B20_mean,
    B20_variation,
    X20,
    X2c,
    X2s,
    Y20,
    Y2c,
    Y2s,
    Z20,
    Z2c,
    Z2s,
    d2_volume_d_psi2,
    DWell_times_r2,
    DGeod_times_r2,
    DMerc_times_r2,
    r_singularity: rSingMin,
    r_singularity_vs_varphi: rSingVsVarphi,
    B_axis,
    grad_B_axis,
  };
}

/** Build a true 2nd-order 3D flux-surface mesh colored by 2nd-order |B|(r, theta, varphi). */
export function buildSecondOrderFluxSurfaceMesh(
  sol: NearAxisResult,
  r2: NearAxisSecondOrderResult,
  input: NearAxisSecondOrderInput,
  requestedRadius?: number,
  nTheta = 36
): FluxSurfaceMesh {
  const singCap =
    Number.isFinite(r2.r_singularity) && r2.r_singularity > 0
      ? 0.78 * r2.r_singularity
      : sol.geometricMaxRadius;
  const cap = Math.min(sol.geometricMaxRadius, singCap);
  const minR = Math.min(0.015, 0.4 * cap);
  const defaultR = Math.min(0.08, 0.6 * cap);
  const rEval = Math.max(minR, Math.min(requestedRadius ?? defaultR, cap));
  const B0 = input.B0 ?? 1.0;
  const nfp = sol.nfp;
  const nPerPeriod = sol.nphi;
  const nPhiTotal = nPerPeriod * nfp;

  const positions = new Float32Array(nPhiTotal * nTheta * 3);
  const bMag = new Float32Array(nPhiTotal * nTheta);
  const axisPositions = new Float32Array((nPhiTotal + 1) * 3);

  let bMin = Number.POSITIVE_INFINITY;
  let bMax = Number.NEGATIVE_INFINITY;
  const r2Sq = rEval * rEval;

  for (let p = 0; p < nfp; p++) {
    const phiOffset = (TWO_PI * p) / nfp;
    for (let i = 0; i < nPerPeriod; i++) {
      const phiIdx = p * nPerPeriod + i;
      const phi = sol.phi[i] + phiOffset;
      const cosP = Math.cos(phi);
      const sinP = Math.sin(phi);

      const axX = sol.R0[i] * cosP;
      const axY = sol.R0[i] * sinP;
      const axZ = sol.Z0[i];
      axisPositions[phiIdx * 3] = axX;
      axisPositions[phiIdx * 3 + 1] = axY;
      axisPositions[phiIdx * 3 + 2] = axZ;

      const tX = sol.tangentR[i] * cosP - sol.tangentPhi[i] * sinP;
      const tY = sol.tangentR[i] * sinP + sol.tangentPhi[i] * cosP;
      const tZ = sol.tangentZ[i];

      const nX = sol.normalR[i] * cosP - sol.normalPhi[i] * sinP;
      const nY = sol.normalR[i] * sinP + sol.normalPhi[i] * cosP;
      const nZ = sol.normalZ[i];

      const bX = sol.binormalR[i] * cosP - sol.binormalPhi[i] * sinP;
      const bY = sol.binormalR[i] * sinP + sol.binormalPhi[i] * cosP;
      const bZ = sol.binormalZ[i];

      for (let j = 0; j < nTheta; j++) {
        const theta = (TWO_PI * j) / nTheta;
        const c1 = Math.cos(theta);
        const s1 = Math.sin(theta);
        const c2 = Math.cos(2.0 * theta);
        const s2 = Math.sin(2.0 * theta);

        const X = rEval * sol.X1c[i] * c1 + r2Sq * (r2.X20[i] + r2.X2c[i] * c2 + r2.X2s[i] * s2);
        const Y =
          rEval * (sol.Y1c[i] * c1 + sol.Y1s[i] * s1) +
          r2Sq * (r2.Y20[i] + r2.Y2c[i] * c2 + r2.Y2s[i] * s2);
        const Zt = r2Sq * (r2.Z20[i] + r2.Z2c[i] * c2 + r2.Z2s[i] * s2);

        const vIdx = phiIdx * nTheta + j;
        positions[vIdx * 3] = axX + X * nX + Y * bX + Zt * tX;
        positions[vIdx * 3 + 1] = axY + X * nY + Y * bY + Zt * tY;
        positions[vIdx * 3 + 2] = axZ + X * nZ + Y * bZ + Zt * tZ;

        const B =
          B0 * (1.0 + rEval * input.etabar * c1) +
          r2Sq * (r2.B20[i] + r2.B2c * c2 + r2.B2s * s2);
        bMag[vIdx] = B;
        if (B < bMin) bMin = B;
        if (B > bMax) bMax = B;
      }
    }
  }

  axisPositions[nPhiTotal * 3] = axisPositions[0];
  axisPositions[nPhiTotal * 3 + 1] = axisPositions[1];
  axisPositions[nPhiTotal * 3 + 2] = axisPositions[2];

  const indices = new Uint32Array(nPhiTotal * nTheta * 6);
  let ptr = 0;
  for (let i = 0; i < nPhiTotal; i++) {
    const iNext = (i + 1) % nPhiTotal;
    for (let j = 0; j < nTheta; j++) {
      const jNext = (j + 1) % nTheta;
      const a = i * nTheta + j;
      const b = iNext * nTheta + j;
      const c = iNext * nTheta + jNext;
      const d = i * nTheta + jNext;
      indices[ptr++] = a;
      indices[ptr++] = b;
      indices[ptr++] = c;
      indices[ptr++] = a;
      indices[ptr++] = c;
      indices[ptr++] = d;
    }
  }

  const sliceIndices = [
    { idx: 0, label: "phi = 0" },
    { idx: Math.floor(nPerPeriod / 4), label: "phi = pi / (2 nfp)" },
    { idx: Math.floor(nPerPeriod / 2), label: "phi = pi / nfp" },
  ];
  const crossSections = sliceIndices.map(({ idx, label }) => {
    const R = new Float64Array(nTheta + 1);
    const Z = new Float64Array(nTheta + 1);
    for (let j = 0; j <= nTheta; j++) {
      const jj = j % nTheta;
      const vIdx = idx * nTheta + jj;
      R[j] = Math.hypot(positions[vIdx * 3], positions[vIdx * 3 + 1]);
      Z[j] = positions[vIdx * 3 + 2];
    }
    return { phiLabel: label, phi: sol.phi[idx], R, Z, R0: sol.R0[idx], Z0: sol.Z0[idx] };
  });

  return {
    positions,
    bMag,
    indices,
    nPhiTotal,
    nTheta,
    rEval,
    bMin,
    bMax,
    axisPositions,
    crossSections,
  };
}

/** Evaluate 2nd-order |B|(theta_B, varphi) on a 2D Boozer grid including B20(varphi) + B2c cos(2v). */
export function buildSecondOrderBoozerHeatmap(
  sol: NearAxisResult,
  r2: NearAxisSecondOrderResult,
  input: NearAxisSecondOrderInput,
  rEval: number,
  nPhiGrid = 64,
  nThetaGrid = 64
): BoozerHeatmap {
  const B0 = input.B0 ?? 1.0;
  const r2Sq = rEval * rEval;
  const n = sol.nphi;
  const values = new Float32Array(nPhiGrid * nThetaGrid);
  let bMin = Number.POSITIVE_INFINITY;
  let bMax = Number.NEGATIVE_INFINITY;

  for (let ip = 0; ip < nPhiGrid; ip++) {
    const varphi = (TWO_PI * ip) / (sol.nfp * nPhiGrid);
    const u = (ip / nPhiGrid) * n;
    const i0 = Math.floor(u) % n;
    const i1 = (i0 + 1) % n;
    const frac = u - Math.floor(u);
    const b20 = r2.B20[i0] * (1.0 - frac) + r2.B20[i1] * frac;
    for (let it = 0; it < nThetaGrid; it++) {
      const thetaB = (TWO_PI * it) / nThetaGrid;
      const qsAngle = thetaB - sol.helicity * varphi;
      const B =
        B0 * (1.0 + rEval * input.etabar * Math.cos(qsAngle)) +
        r2Sq * (b20 + r2.B2c * Math.cos(2.0 * qsAngle) + r2.B2s * Math.sin(2.0 * qsAngle));
      values[it * nPhiGrid + ip] = B;
      if (B < bMin) bMin = B;
      if (B > bMax) bMax = B;
    }
  }

  return { nPhi: nPhiGrid, nTheta: nThetaGrid, values, bMin, bMax };
}
