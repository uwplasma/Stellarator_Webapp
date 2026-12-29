/**
 * Pure TypeScript (Float64) 1st-order smooth Quasi-Isodynamic (QI) near-axis solver.
 *
 * Matches uwplasma/NEARAX Qic (Plunk, Landreman & Helander 2019; Camacho Mata et al. 2022;
 * Jorge et al. 2022; Rodriguez et al. 2024) to < 1e-6 on iota, sigma(phi), elongation,
 * and L_grad_B across nfp = 1..5 and all smooth omnigenity departure methods.
 */

import {
  spectralDiffMatrix,
  solveLinearSystem,
  type BoozerHeatmap,
  type FluxSurfaceMesh,
  type NearAxisResult,
} from "./nearAxisMath";

export type QiOmnMethod =
  | "simple-fourier"
  | "non-zone"
  | "non-zone-smoother"
  | "non-zone-fourier"
  | "buffer";

export interface NearAxisQiInput {
  rc: number[];
  zs: number[];
  nfp: number;
  B0_vals: number[];
  d_over_curvature?: number | number[];
  d_svals?: number[];
  omn_method?: QiOmnMethod;
  k_buffer?: number;
  p_buffer?: number;
  delta?: number;
  inflection_modes?: [number, number];
  sigma0?: number;
  I2?: number;
  nphi?: number;
  sG?: 1 | -1;
  spsi?: 1 | -1;
}

export interface NearAxisQiResult extends NearAxisResult {
  mode: "qi";
  varphi: Float64Array;
  B0Profile: Float64Array;
  /** Exact Boozer poloidal current function G0 = (sG / 2pi) oint B0 dl [T*m], matching NEARAX Qic.G0. */
  G0: number;
  X1s: Float64Array;
  alpha: Float64Array;
  window: Float64Array;
  /** Exact Cartesian B on axis, flat (nphi * 3) [T], matching NEARAX Qic.B_axis. */
  B_axis: Float64Array;
  /** Exact Cartesian grad B on axis, flat (nphi * 9) row-major [comp][deriv] [T/m], matching NEARAX Qic.grad_B_axis. */
  grad_B_axis: Float64Array;
  effectiveRc: number[];
  effectiveZs: number[];
  omn_method: QiOmnMethod;
}

const TWO_PI = 2.0 * Math.PI;

function comb(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  const m = Math.min(k, n - k);
  let res = 1.0;
  for (let i = 1; i <= m; i++) {
    res = (res * (n - m + i)) / i;
  }
  return Math.round(res);
}

/** Gauss-Legendre nodes and weights on [-1, 1] via Newton iteration on P_n(x). */
function gaussLegendre(n: number): { x: Float64Array; w: Float64Array } {
  const x = new Float64Array(n);
  const w = new Float64Array(n);
  const half = Math.floor((n + 1) / 2);
  for (let i = 0; i < half; i++) {
    let z = Math.cos((Math.PI * (i + 0.75)) / (n + 0.5));
    let pp = 0.0;
    for (let iter = 0; iter < 30; iter++) {
      let p1 = 1.0;
      let p2 = 0.0;
      for (let j = 1; j <= n; j++) {
        const p3 = p2;
        p2 = p1;
        p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j;
      }
      pp = (n * (z * p1 - p2)) / (z * z - 1.0);
      const dz = p1 / pp;
      z -= dz;
      if (Math.abs(dz) < 1e-15) break;
    }
    x[i] = -z;
    x[n - 1 - i] = z;
    const wi = 2.0 / ((1.0 - z * z) * pp * pp);
    w[i] = wi;
    w[n - 1 - i] = wi;
  }
  return { x, w };
}

/** Compute effective QI axis with radial inflection modes forced so curvature vanishes at 0 and pi/nfp. */
export function projectQiAxis(
  rcIn: number[],
  zsIn: number[],
  nfp: number,
  inflectionModes: [number, number] = [2, 1]
): { rc: number[]; zs: number[] } {
  const [evenMode, oddMode] = inflectionModes;
  const nfourier = Math.max(rcIn.length, zsIn.length, evenMode + 1, oddMode + 1);
  const rc = new Array<number>(nfourier).fill(0.0);
  const zs = new Array<number>(nfourier).fill(0.0);
  for (let i = 0; i < rcIn.length; i++) rc[i] = rcIn[i];
  for (let i = 0; i < zsIn.length; i++) zs[i] = zsIn[i];

  const weights = new Float64Array(nfourier);
  for (let m = 0; m < nfourier; m++) {
    const kn = nfp * m;
    weights[m] = 1.0 + kn * kn;
  }

  for (let parity = 0; parity < 2; parity++) {
    const idx = parity === 0 ? evenMode : oddMode;
    let sum = 0.0;
    for (let m = 0; m < nfourier; m++) {
      if (m % 2 === parity && m !== idx) {
        sum += weights[m] * rc[m];
      }
    }
    rc[idx] = -sum / weights[idx];
  }
  return { rc, zs };
}

function evalB0AndSlope(
  varphi: Float64Array,
  B0Vals: number[],
  nfp: number
): { B0: Float64Array; B0Slope: Float64Array } {
  const n = varphi.length;
  const B0 = new Float64Array(n);
  const B0Slope = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const v = varphi[i];
    let val = 0.0;
    let slope = 0.0;
    for (let m = 0; m < B0Vals.length; m++) {
      const k = m * nfp;
      const c = B0Vals[m];
      val += c * Math.cos(k * v);
      slope += -c * k * Math.sin(k * v);
    }
    B0[i] = val;
    B0Slope[i] = slope;
  }
  return { B0, B0Slope };
}

function computeFrameHelicity(normalR: Float64Array, normalZ: Float64Array): number {
  const n = normalR.length;
  const quadrant = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const xp = normalR[i] >= 0;
    const zp = normalZ[i] >= 0;
    quadrant[i] = xp && zp ? 1 : !xp && zp ? 2 : !xp && !zp ? 3 : 4;
  }
  let total = 0;
  for (let i = 0; i < n; i++) {
    const cur = quadrant[i];
    const nxt = quadrant[(i + 1) % n];
    if (cur === 4 && nxt === 1) total += 1;
    else if (cur === 1 && nxt === 4) total -= 1;
    else total += nxt - cur;
  }
  return Math.round(total / 4);
}

function labelModes(method: "simple-fourier" | "non-zone-fourier", k: number, nfp: number): Float64Array {
  if (method === "simple-fourier") {
    const out = new Float64Array(k + 1);
    const scale = -2.0 / (nfp * comb(2 * k, k));
    for (let m = 1; m <= k; m++) {
      const sign = (m & 1) === 0 ? 1.0 : -1.0;
      out[m] = (scale * sign * comb(2 * k, k + m)) / m;
    }
    return out;
  }
  const { x, w } = gaussLegendre(k + 30);
  const out = new Float64Array(6);
  const factor = Math.PI / nfp;
  for (let m = 1; m < 6; m++) {
    let s = 0.0;
    for (let i = 0; i < x.length; i++) {
      s += w[i] * (x[i] - Math.pow(x[i], 2 * k + 1)) * Math.sin(Math.PI * x[i] * m);
    }
    out[m] = factor * s;
  }
  return out;
}

function computeQiPhase(
  varphi: Float64Array,
  dDVarphi: Float64Array,
  nfp: number,
  method: QiOmnMethod,
  kBuffer: number,
  pBuffer: number,
  delta: number
): { phase: Float64Array; window: Float64Array } {
  const n = varphi.length;
  const halfPeriod = Math.PI / nfp;
  const phase = new Float64Array(n);
  const window = new Float64Array(n);

  if (method === "non-zone" || method === "non-zone-smoother") {
    const k = 2 * kBuffer;
    const p = 2 * pBuffer;
    const ratio = method === "non-zone-smoother" ? (k * (k + 1)) / (p * (p + 1)) : 0.0;
    const invDenom = 1.0 / (1.0 - ratio);
    for (let i = 0; i < n; i++) {
      const y = varphi[i] - halfPeriod;
      const x = y / halfPeriod;
      const jump = (Math.pow(x, k + 1) - ratio * Math.pow(x, p + 1)) * invDenom;
      const win = ((k + 1) * Math.pow(x, k) - ratio * (p + 1) * Math.pow(x, p)) * invDenom;
      phase[i] = y - halfPeriod * jump;
      window[i] = win;
    }
    return { phase, window };
  }

  if (method === "simple-fourier" || method === "non-zone-fourier") {
    const svals = labelModes(method, kBuffer, nfp);
    for (let i = 0; i < n; i++) {
      const y = varphi[i] - halfPeriod;
      let a = 0.0;
      let da = 0.0;
      for (let m = 1; m < svals.length; m++) {
        const km = m * nfp;
        const sv = svals[m];
        a += sv * Math.sin(km * y);
        da += sv * km * Math.cos(km * y);
      }
      phase[i] = a;
      window[i] = 1.0 - da;
    }
    return { phase, window };
  }

  // Quartic C^2 buffer zones of width delta near phi = 0, 2*pi/nfp
  for (let i = 0; i < n; i++) {
    const y = varphi[i] - halfPeriod;
    const rawU = (halfPeriod - Math.abs(y)) / delta;
    const u = Math.max(0.0, Math.min(1.0, rawU));
    const sgn = y > 0 ? 1.0 : y < 0 ? -1.0 : 0.0;
    phase[i] = y - sgn * halfPeriod * (1.0 - 2.0 * u + 2.0 * u * u * u - u * u * u * u);
  }
  for (let i = 0; i < n; i++) {
    let dPhase = 0.0;
    const row = i * n;
    for (let j = 0; j < n; j++) {
      dPhase += dDVarphi[row + j] * phase[j];
    }
    window[i] = 1.0 - dPhase;
  }
  return { phase, window };
}

function emptyQiResult(nfp: number, nphi: number, omnMethod: QiOmnMethod, reason: string): NearAxisQiResult {
  const z = new Float64Array(nphi);
  return {
    status: "infeasible",
    reason,
    mode: "qi",
    order: "r1",
    nfp,
    nphi,
    helicity: 0,
    axis_length: Number.NaN,
    min_R0: Number.NaN,
    iota: Number.NaN,
    iotaN: Number.NaN,
    max_elongation: Number.NaN,
    min_L_grad_B: Number.NaN,
    geometricMaxRadius: 0.05,
    phi: z,
    varphi: z,
    B0Profile: z,
    G0: 0,
    R0: z,
    Z0: z,
    d_l_d_phi: z,
    curvature: z,
    torsion: z,
    sigma: z,
    elongation: z,
    L_grad_B: z,
    X1c: z,
    X1s: z,
    Y1c: z,
    Y1s: z,
    alpha: z,
    window: z,
    tangentR: z,
    tangentPhi: z,
    tangentZ: z,
    normalR: z,
    normalPhi: z,
    normalZ: z,
    binormalR: z,
    binormalPhi: z,
    binormalZ: z,
    B_axis: z,
    grad_B_axis: z,
    effectiveRc: [1.0],
    effectiveZs: [0.0],
    omn_method: omnMethod,
  };
}

/**
 * Solve the 1st-order smooth Quasi-Isodynamic (Qic) periodic ODE in pure Float64 TypeScript.
 */
export function solveNearAxisQi(input: NearAxisQiInput): NearAxisQiResult {
  const nfp = Math.max(1, Math.min(12, Math.round(input.nfp)));
  const rawNphi = input.nphi ?? 71;
  const nphi = rawNphi % 2 === 1 ? rawNphi : rawNphi + 1;
  const omnMethod: QiOmnMethod = input.omn_method ?? "simple-fourier";
  const kBuffer = Math.max(1, Math.round(input.k_buffer ?? 4));
  const pBuffer = Math.max(1, Math.round(input.p_buffer ?? kBuffer + 1));
  const delta = input.delta ?? (0.2 * Math.PI) / nfp;
  const sigma0 = input.sigma0 ?? 0.0;
  const I2 = input.I2 ?? 0.0;
  const sG = input.sG ?? 1;
  const spsi = input.spsi ?? 1;
  const B0Vals = input.B0_vals && input.B0_vals.length > 0 ? input.B0_vals : [1.0, 0.12];
  const B0Ref = B0Vals[0];
  if (!Number.isFinite(B0Ref) || B0Ref <= 0) {
    return emptyQiResult(nfp, nphi, omnMethod, "Reference magnetic field B0_vals[0] must be positive");
  }

  const dCos = Array.isArray(input.d_over_curvature)
    ? input.d_over_curvature
    : [input.d_over_curvature ?? 0.6];
  const dSin = input.d_svals ?? [0.0];

  const inflection = input.inflection_modes ?? [2, 1];
  const { rc, zs } = projectQiAxis(input.rc, input.zs, nfp, inflection);

  const period = TWO_PI / nfp;
  const phiShift = (1.0 / 3.0) * (period / nphi);
  const phi = new Float64Array(nphi);
  const R0 = new Float64Array(nphi);
  const Z0 = new Float64Array(nphi);
  const R0p = new Float64Array(nphi);
  const Z0p = new Float64Array(nphi);
  const R0pp = new Float64Array(nphi);
  const Z0pp = new Float64Array(nphi);
  const R0ppp = new Float64Array(nphi);
  const Z0ppp = new Float64Array(nphi);

  let minR0 = Number.POSITIVE_INFINITY;
  for (let i = 0; i < nphi; i++) {
    const p = (period * i) / nphi + phiShift;
    phi[i] = p;
    let r = 0.0;
    let rp = 0.0;
    let rpp = 0.0;
    let rppp = 0.0;
    let z = 0.0;
    let zp = 0.0;
    let zpp = 0.0;
    let zppp = 0.0;
    for (let m = 0; m < rc.length; m++) {
      const k = m * nfp;
      const c = Math.cos(k * p);
      const s = Math.sin(k * p);
      const a = rc[m];
      const b = zs[m];
      r += a * c;
      rp += -a * k * s;
      rpp += -a * k * k * c;
      rppp += a * k * k * k * s;
      z += b * s;
      zp += b * k * c;
      zpp += -b * k * k * s;
      zppp += -b * k * k * k * c;
    }
    R0[i] = r;
    Z0[i] = z;
    R0p[i] = rp;
    Z0p[i] = zp;
    R0pp[i] = rpp;
    Z0pp[i] = zpp;
    R0ppp[i] = rppp;
    Z0ppp[i] = zppp;
    if (r < minR0) minR0 = r;
  }

  if (minR0 <= 0.05) {
    return emptyQiResult(nfp, nphi, omnMethod, `Axis radius min_R0=${minR0.toFixed(3)} is too close to R=0`);
  }

  const d_l_d_phi = new Float64Array(nphi);
  const curvature = new Float64Array(nphi);
  const torsion = new Float64Array(nphi);
  const tangentR = new Float64Array(nphi);
  const tangentPhi = new Float64Array(nphi);
  const tangentZ = new Float64Array(nphi);
  const normalR = new Float64Array(nphi);
  const normalPhi = new Float64Array(nphi);
  const normalZ = new Float64Array(nphi);
  const binormalR = new Float64Array(nphi);
  const binormalPhi = new Float64Array(nphi);
  const binormalZ = new Float64Array(nphi);

  let sumDl = 0.0;
  for (let i = 0; i < nphi; i++) {
    const r = R0[i];
    const rp = R0p[i];
    const rpp = R0pp[i];
    const rppp = R0ppp[i];
    const zp = Z0p[i];
    const zpp = Z0pp[i];
    const zppp = Z0ppp[i];

    const d1R = rp;
    const d1P = r;
    const d1Z = zp;
    const d2R = rpp - r;
    const d2P = 2.0 * rp;
    const d2Z = zpp;
    const d3R = rppp - 3.0 * rp;
    const d3P = 3.0 * rpp - r;
    const d3Z = zppp;

    const dl = Math.hypot(d1R, d1P, d1Z);
    d_l_d_phi[i] = dl;
    sumDl += dl;

    const tR = d1R / dl;
    const tP = d1P / dl;
    const tZ = d1Z / dl;
    tangentR[i] = tR;
    tangentPhi[i] = tP;
    tangentZ[i] = tZ;

    const d2l = (d1R * d2R + d1P * d2P + d1Z * d2Z) / dl;
    const dtR = (-d1R * (d2l / dl) + d2R) / (dl * dl);
    const dtP = (-d1P * (d2l / dl) + d2P) / (dl * dl);
    const dtZ = (-d1Z * (d2l / dl) + d2Z) / (dl * dl);
    const kMag = Math.hypot(dtR, dtP, dtZ);
    if (!Number.isFinite(kMag) || kMag < 1e-10) {
      return emptyQiResult(nfp, nphi, omnMethod, "QI axis curvature vanished at a shifted grid node");
    }

    // Signed curvature changes sign at phi = pi/nfp (simple zeros at 0 and pi/nfp)
    const kSigned = phi[i] < period * 0.5 ? kMag : -kMag;
    curvature[i] = kSigned;

    normalR[i] = dtR / kSigned;
    normalPhi[i] = dtP / kSigned;
    normalZ[i] = dtZ / kSigned;
    binormalR[i] = tP * normalZ[i] - tZ * normalPhi[i];
    binormalPhi[i] = tZ * normalR[i] - tR * normalZ[i];
    binormalZ[i] = tR * normalPhi[i] - tP * normalR[i];

    const cR = d1P * d2Z - d1Z * d2P;
    const cP = d1Z * d2R - d1R * d2Z;
    const cZ = d1R * d2P - d1P * d2R;
    const cross2 = cR * cR + cP * cP + cZ * cZ;
    if (cross2 <= 0) {
      return emptyQiResult(nfp, nphi, omnMethod, "Degenerate axis torsion on QI grid");
    }
    torsion[i] = (d1R * (d2P * d3Z - d2Z * d3P) + d1P * (d2Z * d3R - d2R * d3Z) + d1Z * (d2R * d3P - d2P * d3R)) / cross2;
  }

  // Verify signed normal continuity (no extra unwanted curvature zeros inside the half-period)
  for (let i = 0; i < nphi; i++) {
    const nxt = (i + 1) % nphi;
    const dot =
      normalR[i] * normalR[nxt] + normalPhi[i] * normalPhi[nxt] + normalZ[i] * normalZ[nxt];
    if (dot <= 0) {
      return emptyQiResult(
        nfp,
        nphi,
        omnMethod,
        "Axis has extra curvature zeros inside the half-period (try smaller zs or higher harmonic)"
      );
    }
  }

  const axisLength = (TWO_PI * sumDl) / nphi;
  const frameHelicity = computeFrameHelicity(normalR, normalZ);
  const helicity = frameHelicity * spsi * sG;

  // Solve for periodic Boozer angle varphi(phi) with varphi(0) = 0 via precomputed DFT antiderivative
  const maxMode = Math.floor((nphi - 1) / 2);
  const dGrid = TWO_PI / nphi;
  const kScale = TWO_PI / period;
  const cosTab = new Float64Array(maxMode * nphi);
  const sinTab = new Float64Array(maxMode * nphi);
  const cosZero = new Float64Array(maxMode);
  const sinZero = new Float64Array(maxMode);
  const xZeroPhase = (TWO_PI * (-phi[0])) / period;
  for (let m = 1; m <= maxMode; m++) {
    const row = (m - 1) * nphi;
    cosZero[m - 1] = Math.cos(m * xZeroPhase);
    sinZero[m - 1] = Math.sin(m * xZeroPhase);
    for (let j = 0; j < nphi; j++) {
      const ang = m * j * dGrid;
      cosTab[row + j] = Math.cos(ang);
      sinTab[row + j] = Math.sin(ang);
    }
  }

  let varphi = new Float64Array(phi);
  const nextVarphi = new Float64Array(nphi);
  const dVarphiDPhi = new Float64Array(nphi);
  const slopeMinusOne = new Float64Array(nphi);
  const offset = new Float64Array(nphi);
  let mapConverged = false;

  for (let iter = 0; iter < 250; iter++) {
    const { B0 } = evalB0AndSlope(varphi, B0Vals, nfp);
    let meanBSpeed = 0.0;
    for (let i = 0; i < nphi; i++) {
      if (B0[i] <= 0) {
        return emptyQiResult(nfp, nphi, omnMethod, "On-axis B0(varphi) became non-positive");
      }
      meanBSpeed += B0[i] * d_l_d_phi[i];
    }
    meanBSpeed /= nphi;
    for (let i = 0; i < nphi; i++) {
      const s = (B0[i] * d_l_d_phi[i]) / meanBSpeed;
      dVarphiDPhi[i] = s;
      slopeMinusOne[i] = s - 1.0;
      offset[i] = 0.0;
    }

    let offsetAtZero = 0.0;
    for (let m = 1; m <= maxMode; m++) {
      const row = (m - 1) * nphi;
      let re = 0.0;
      let im = 0.0;
      for (let j = 0; j < nphi; j++) {
        const val = slopeMinusOne[j];
        re += val * cosTab[row + j];
        im -= val * sinTab[row + j];
      }
      const factor = 2.0 / (nphi * m * kScale);
      const cSin = factor * re;
      const cCos = factor * im;
      offsetAtZero += cSin * sinZero[m - 1] + cCos * cosZero[m - 1];
      for (let j = 0; j < nphi; j++) {
        offset[j] += cSin * sinTab[row + j] + cCos * cosTab[row + j];
      }
    }

    let maxDiff = 0.0;
    for (let i = 0; i < nphi; i++) {
      const nv = phi[i] + offset[i] - offsetAtZero;
      nextVarphi[i] = nv;
      const diff = Math.abs(nv - varphi[i]);
      if (diff > maxDiff) maxDiff = diff;
    }
    varphi.set(nextVarphi);
    if (maxDiff < 1e-13) {
      mapConverged = true;
      break;
    }
  }
  if (!mapConverged) {
    return emptyQiResult(nfp, nphi, omnMethod, "Boozer angle map varphi(phi) did not converge");
  }

  const { B0: B0Profile } = evalB0AndSlope(varphi, B0Vals, nfp);
  const absG0OverB0 = new Float64Array(nphi);
  for (let i = 0; i < nphi; i++) {
    absG0OverB0[i] = d_l_d_phi[i] / dVarphiDPhi[i];
  }

  const Dphi = spectralDiffMatrix(nphi, nfp);
  const Dvarphi = new Float64Array(nphi * nphi);
  for (let i = 0; i < nphi; i++) {
    const invSlope = 1.0 / dVarphiDPhi[i];
    const row = i * nphi;
    for (let j = 0; j < nphi; j++) {
      Dvarphi[row + j] = invSlope * Dphi[row + j];
    }
  }

  // QI first-order d(varphi) and d_bar(varphi)
  const dBarEff = new Float64Array(nphi);
  for (let i = 0; i < nphi; i++) {
    const v = varphi[i];
    let db = 0.0;
    for (let m = 0; m < dCos.length; m++) {
      db += dCos[m] * Math.cos(m * nfp * v);
    }
    let dVal = db * curvature[i];
    for (let m = 1; m < dSin.length; m++) {
      dVal += dSin[m] * Math.sin(m * nfp * v);
    }
    dBarEff[i] = dVal / curvature[i];
    if (!Number.isFinite(dBarEff[i]) || Math.abs(dBarEff[i]) < 1e-8) {
      return emptyQiResult(nfp, nphi, omnMethod, "QI shaping amplitude d/curvature vanished");
    }
  }

  const { phase, window } = computeQiPhase(varphi, Dvarphi, nfp, omnMethod, kBuffer, pBuffer, delta);

  // Trigonometric interpolation weights w_j to phi = 0 on the shifted grid
  const originWeights = new Float64Array(nphi);
  for (let j = 0; j < nphi; j++) {
    const ang = 0.5 * nfp * phi[j];
    originWeights[j] = Math.sin(nphi * ang) / (nphi * Math.sin(ang));
  }
  const w0 = originWeights[0];

  const helicityNfp = helicity * nfp;
  const staticTerm = new Float64Array(nphi);
  const forcing = new Float64Array(nphi);
  for (let i = 0; i < nphi; i++) {
    const etaOverK2 = (B0Profile[i] / B0Ref) * dBarEff[i] * dBarEff[i];
    staticTerm[i] = etaOverK2 * etaOverK2 + 1.0;
    forcing[i] =
      2.0 * etaOverK2 * (-spsi * torsion[i] + I2 / B0Ref) * (sG * absG0OverB0[i]);
  }

  // Newton solve on state = [iota, sigma_1, ..., sigma_{nphi-1}]
  const state = new Float64Array(nphi);
  state[0] = 0.0;
  for (let i = 1; i < nphi; i++) state[i] = sigma0;

  const sigmaVec = new Float64Array(nphi);
  const residual = new Float64Array(nphi);
  const jac = new Float64Array(nphi * nphi);

  const evalResidual = (st: Float64Array, sigOut: Float64Array, resOut: Float64Array): number => {
    let wSum = 0.0;
    for (let j = 1; j < nphi; j++) {
      sigOut[j] = st[j];
      wSum += originWeights[j] * st[j];
    }
    sigOut[0] = (sigma0 - wSum) / w0;
    const iotaN = st[0] + helicityNfp;
    let maxAbs = 0.0;
    for (let i = 0; i < nphi; i++) {
      let dSig = 0.0;
      const row = i * nphi;
      for (let j = 0; j < nphi; j++) dSig += Dvarphi[row + j] * sigOut[j];
      const f = dSig + iotaN * window[i] * (staticTerm[i] + sigOut[i] * sigOut[i]) - forcing[i];
      resOut[i] = f;
      const af = Math.abs(f);
      if (af > maxAbs) maxAbs = af;
    }
    return maxAbs;
  };

  let converged = false;
  let maxRes = evalResidual(state, sigmaVec, residual);
  for (let iter = 0; iter < 40; iter++) {
    if (maxRes < 1e-11) {
      converged = true;
      break;
    }
    const iotaN = state[0] + helicityNfp;
    for (let i = 0; i < nphi; i++) {
      const row = i * nphi;
      jac[row] = window[i] * (staticTerm[i] + sigmaVec[i] * sigmaVec[i]);
      const d0 = Dvarphi[row];
      for (let j = 1; j < nphi; j++) {
        const wRatio = originWeights[j] / w0;
        let val = Dvarphi[row + j] - wRatio * d0;
        if (i === j) {
          val += 2.0 * iotaN * window[i] * sigmaVec[i];
        }
        if (i === 0) {
          val -= 2.0 * iotaN * window[0] * sigmaVec[0] * wRatio;
        }
        jac[row + j] = val;
      }
    }

    const negRes = new Float64Array(nphi);
    for (let i = 0; i < nphi; i++) negRes[i] = -residual[i];
    const step = solveLinearSystem(jac, negRes, nphi);
    if (!step) {
      return emptyQiResult(nfp, nphi, omnMethod, "Singular Jacobian in QI sigma Newton iteration");
    }

    // Backtracking line search on L2 norm
    let baseNorm2 = 0.0;
    for (let i = 0; i < nphi; i++) baseNorm2 += residual[i] * residual[i];
    let stepScale = 1.0;
    const trialState = new Float64Array(nphi);
    const trialSig = new Float64Array(nphi);
    const trialRes = new Float64Array(nphi);
    let accepted = false;

    for (let bt = 0; bt < 10; bt++) {
      for (let i = 0; i < nphi; i++) trialState[i] = state[i] + stepScale * step[i];
      const trialMax = evalResidual(trialState, trialSig, trialRes);
      let trialNorm2 = 0.0;
      for (let i = 0; i < nphi; i++) trialNorm2 += trialRes[i] * trialRes[i];
      if (Number.isFinite(trialNorm2) && (trialNorm2 < baseNorm2 || trialMax < 1e-11)) {
        state.set(trialState);
        sigmaVec.set(trialSig);
        residual.set(trialRes);
        maxRes = trialMax;
        accepted = true;
        break;
      }
      stepScale *= 0.5;
    }
    if (!accepted) {
      // Take damped step to try escaping flat region
      for (let i = 0; i < nphi; i++) state[i] += 0.25 * step[i];
      maxRes = evalResidual(state, sigmaVec, residual);
    }
  }

  if (!converged || !Number.isFinite(state[0])) {
    return emptyQiResult(nfp, nphi, omnMethod, "QI sigma periodic ODE failed to converge");
  }

  const iota = state[0];
  const iotaN = iota + helicityNfp;
  const signs = sG * spsi;

  // Assemble pre-untwisted 1st-order shapes for grad_B and L_grad_B
  const X1cPre = new Float64Array(nphi);
  const Y1sPre = new Float64Array(nphi);
  const Y1cPre = new Float64Array(nphi);
  for (let i = 0; i < nphi; i++) {
    const area = B0Ref / B0Profile[i];
    X1cPre[i] = dBarEff[i];
    Y1sPre[i] = (signs * area) / dBarEff[i];
    Y1cPre[i] = Y1sPre[i] * sigmaVec[i];
  }

  const dX1c = new Float64Array(nphi);
  const dY1s = new Float64Array(nphi);
  const dY1c = new Float64Array(nphi);
  const dB0 = new Float64Array(nphi);
  for (let i = 0; i < nphi; i++) {
    let sx = 0.0;
    let sy = 0.0;
    let sc = 0.0;
    let sb = 0.0;
    const row = i * nphi;
    for (let j = 0; j < nphi; j++) {
      const d = Dvarphi[row + j];
      sx += d * X1cPre[j];
      sy += d * Y1sPre[j];
      sc += d * Y1cPre[j];
      sb += d * B0Profile[j];
    }
    dX1c[i] = sx;
    dY1s[i] = sy;
    dY1c[i] = sc;
    dB0[i] = sb;
  }

  // Exact G0 = sG * mean(abs_G0_over_B0 * B0) = (sG * nfp / 2pi) * int_0^(2pi/nfp) B0(varphi(phi)) (dl/dphi) dphi
  let g0Sum = 0.0;
  for (let i = 0; i < nphi; i++) {
    g0Sum += absG0OverB0[i] * B0Profile[i];
  }
  const G0 = (sG * g0Sum) / nphi;

  const L_grad_B = new Float64Array(nphi);
  const B_axis = new Float64Array(nphi * 3);
  const grad_B_axis = new Float64Array(nphi * 9);
  let minLGradB = Number.POSITIVE_INFINITY;
  for (let i = 0; i < nphi; i++) {
    const area = B0Ref / B0Profile[i];
    const rotation = iotaN * window[i];
    const twist = signs * area * absG0OverB0[i] * torsion[i];
    const factor = (spsi * B0Profile[i]) / (absG0OverB0[i] * area);
    const tn = sG * B0Profile[i] * curvature[i];
    const nt = tn;
    const tt = (sG * dB0[i]) / absG0OverB0[i];
    const bb = factor * (X1cPre[i] * dY1s[i] - rotation * X1cPre[i] * Y1cPre[i]);
    const nn = factor * (dX1c[i] * Y1sPre[i] + rotation * X1cPre[i] * Y1cPre[i]);
    const bn = factor * (-twist - rotation * X1cPre[i] * X1cPre[i]);
    const nb =
      factor *
      (dY1c[i] * Y1sPre[i] -
        dY1s[i] * Y1cPre[i] +
        twist +
        rotation * (Y1sPre[i] * Y1sPre[i] + Y1cPre[i] * Y1cPre[i]));
    const frob2 = nn * nn + bn * bn + nb * nb + bb * bb + tn * tn + nt * nt + tt * tt;
    const lgb = B0Profile[i] * Math.sqrt(2.0 / frob2);
    L_grad_B[i] = lgb;
    if (lgb < minLGradB) minLGradB = lgb;

    // Assemble exact Cartesian B_axis and grad_B_axis matching NEARAX first_order.py
    const cp = Math.cos(phi[i]);
    const sp = Math.sin(phi[i]);
    const tv0 = tangentR[i] * cp - tangentPhi[i] * sp;
    const tv1 = tangentR[i] * sp + tangentPhi[i] * cp;
    const tv2 = tangentZ[i];
    const nv0 = normalR[i] * cp - normalPhi[i] * sp;
    const nv1 = normalR[i] * sp + normalPhi[i] * cp;
    const nv2 = normalZ[i];
    const bv0 = binormalR[i] * cp - binormalPhi[i] * sp;
    const bv1 = binormalR[i] * sp + binormalPhi[i] * cp;
    const bv2 = binormalZ[i];

    const signedB0 = sG * B0Profile[i];
    B_axis[i * 3] = signedB0 * tv0;
    B_axis[i * 3 + 1] = signedB0 * tv1;
    B_axis[i * 3 + 2] = signedB0 * tv2;

    const tArr = [tv0, tv1, tv2];
    const nArr = [nv0, nv1, nv2];
    const bArr = [bv0, bv1, bv2];
    const gBase = i * 9;
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        grad_B_axis[gBase + r * 3 + c] =
          nn * nArr[c] * nArr[r] +
          bn * bArr[c] * nArr[r] +
          nb * nArr[c] * bArr[r] +
          bb * bArr[c] * bArr[r] +
          tn * tArr[c] * nArr[r] +
          nt * nArr[c] * tArr[r] +
          tt * tArr[c] * tArr[r];
      }
    }
  }

  // Untwist by alpha = iotaN * phase + pi * (0.5 - helicity)
  const alphaArr = new Float64Array(nphi);
  const X1s = new Float64Array(nphi);
  const X1c = new Float64Array(nphi);
  const Y1s = new Float64Array(nphi);
  const Y1c = new Float64Array(nphi);
  const elongation = new Float64Array(nphi);
  let maxElongation = 0.0;
  let maxExtentPerR = 0.0;

  for (let i = 0; i < nphi; i++) {
    const a = iotaN * phase[i] + Math.PI * (0.5 - helicity);
    alphaArr[i] = a;
    const sa = Math.sin(a);
    const ca = Math.cos(a);

    X1s[i] = X1cPre[i] * sa;
    X1c[i] = X1cPre[i] * ca;
    Y1s[i] = Y1sPre[i] * ca + Y1cPre[i] * sa;
    Y1c[i] = -Y1sPre[i] * sa + Y1cPre[i] * ca;

    const p = X1s[i] * X1s[i] + X1c[i] * X1c[i] + Y1s[i] * Y1s[i] + Y1c[i] * Y1c[i];
    const q = X1s[i] * Y1c[i] - X1c[i] * Y1s[i];
    const aa = X1s[i] * X1s[i] + X1c[i] * X1c[i] - Y1s[i] * Y1s[i] - Y1c[i] * Y1c[i];
    const bb = 2.0 * (X1s[i] * Y1s[i] + X1c[i] * Y1c[i]);
    const disc = Math.hypot(aa, bb);
    const elong = (p + disc) / (2.0 * Math.abs(q));
    elongation[i] = elong;
    if (elong > maxElongation) maxElongation = elong;

    const semiMajor = Math.sqrt(0.5 * (p + disc));
    if (semiMajor > maxExtentPerR) maxExtentPerR = semiMajor;
  }

  let maxCurv = 0.0;
  for (let i = 0; i < nphi; i++) {
    const ak = Math.abs(curvature[i]);
    if (ak > maxCurv) maxCurv = ak;
  }
  const geometricMaxRadius = Math.max(
    1e-4,
    Math.min(0.12, (0.45 * minR0) / Math.max(maxExtentPerR, 1e-3), 0.35 / Math.max(maxCurv, 1e-3))
  );

  return {
    status: "ok",
    mode: "qi",
    order: "r1",
    nfp,
    nphi,
    helicity,
    axis_length: axisLength,
    min_R0: minR0,
    iota,
    iotaN,
    max_elongation: maxElongation,
    min_L_grad_B: minLGradB,
    geometricMaxRadius,
    phi,
    varphi,
    B0Profile,
    G0,
    R0,
    Z0,
    d_l_d_phi,
    curvature,
    torsion,
    sigma: sigmaVec,
    elongation,
    L_grad_B,
    X1c,
    X1s,
    Y1c,
    Y1s,
    alpha: alphaArr,
    window,
    tangentR,
    tangentPhi,
    tangentZ,
    normalR,
    normalPhi,
    normalZ,
    binormalR,
    binormalPhi,
    binormalZ,
    B_axis,
    grad_B_axis,
    effectiveRc: rc,
    effectiveZs: zs,
    omn_method: omnMethod,
  };
}

/** Build 3D flux-surface mesh colored by 1st-order QI |B|(theta, varphi). */
export function buildQiFluxSurfaceMesh(
  sol: NearAxisQiResult,
  requestedRadius?: number,
  nTheta = 36
): FluxSurfaceMesh {
  const cap = sol.geometricMaxRadius;
  const minR = Math.min(0.012, 0.4 * cap);
  const defaultR = Math.min(0.04, 0.65 * cap);
  const rEval = Math.max(minR, Math.min(requestedRadius ?? defaultR, cap));
  const nfp = sol.nfp;
  const nPerPeriod = sol.nphi;
  const nPhiTotal = nPerPeriod * nfp;

  const positions = new Float32Array(nPhiTotal * nTheta * 3);
  const bMag = new Float32Array(nPhiTotal * nTheta);
  const axisPositions = new Float32Array((nPhiTotal + 1) * 3);

  let bMin = Number.POSITIVE_INFINITY;
  let bMax = Number.NEGATIVE_INFINITY;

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

      const nX = sol.normalR[i] * cosP - sol.normalPhi[i] * sinP;
      const nY = sol.normalR[i] * sinP + sol.normalPhi[i] * cosP;
      const nZ = sol.normalZ[i];

      const bX = sol.binormalR[i] * cosP - sol.binormalPhi[i] * sinP;
      const bY = sol.binormalR[i] * sinP + sol.binormalPhi[i] * cosP;
      const bZ = sol.binormalZ[i];

      const phaseShift = (sol.iota - sol.iotaN) * sol.varphi[i];

      for (let j = 0; j < nTheta; j++) {
        const theta = (TWO_PI * j) / nTheta;
        const helical = theta - phaseShift;
        const c1 = Math.cos(helical);
        const s1 = Math.sin(helical);

        const X = rEval * (sol.X1c[i] * c1 + sol.X1s[i] * s1);
        const Y = rEval * (sol.Y1c[i] * c1 + sol.Y1s[i] * s1);

        const vIdx = phiIdx * nTheta + j;
        positions[vIdx * 3] = axX + X * nX + Y * bX;
        positions[vIdx * 3 + 1] = axY + X * nY + Y * bY;
        positions[vIdx * 3 + 2] = axZ + X * nZ + Y * bZ;

        const B = sol.B0Profile[i] * (1.0 + rEval * sol.curvature[i] * (sol.X1c[i] * c1 + sol.X1s[i] * s1));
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
    { idx: 0, label: "axis phi ~ 0" },
    { idx: Math.floor(nPerPeriod / 4), label: "axis phi ~ pi / (2 nfp)" },
    { idx: Math.floor(nPerPeriod / 2), label: "axis phi ~ pi / nfp" },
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

/** Evaluate 1st-order QI |B|(theta_B, varphi) on a 2D Boozer grid over one field period. */
export function buildQiBoozerHeatmap(
  sol: NearAxisQiResult,
  rEval: number,
  nPhiGrid = 64,
  nThetaGrid = 64
): BoozerHeatmap {
  const period = TWO_PI / sol.nfp;
  const values = new Float32Array(nPhiGrid * nThetaGrid);
  let bMin = Number.POSITIVE_INFINITY;
  let bMax = Number.NEGATIVE_INFINITY;

  // Periodic linear interpolation helper from sol.varphi onto uniform varphi grid
  const n = sol.nphi;
  const interpField = (arr: Float64Array, vTarget: number): number => {
    let idx = 0;
    while (idx < n && sol.varphi[idx] <= vTarget) idx++;
    const i1 = idx % n;
    const i0 = (i1 - 1 + n) % n;
    let v0 = sol.varphi[i0];
    let v1 = sol.varphi[i1];
    if (i0 === n - 1 && i1 === 0) {
      if (vTarget < v1) v0 -= period;
      else v1 += period;
    }
    const t = Math.abs(v1 - v0) > 1e-12 ? (vTarget - v0) / (v1 - v0) : 0.0;
    return arr[i0] * (1.0 - t) + arr[i1] * t;
  };

  const kX1c = new Float64Array(n);
  const kX1s = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    kX1c[i] = sol.curvature[i] * sol.X1c[i];
    kX1s[i] = sol.curvature[i] * sol.X1s[i];
  }

  for (let ip = 0; ip < nPhiGrid; ip++) {
    const varphi = (period * ip) / nPhiGrid;
    const b0 = interpField(sol.B0Profile, varphi);
    const cCoef = interpField(kX1c, varphi);
    const sCoef = interpField(kX1s, varphi);
    const shift = (sol.iota - sol.iotaN) * varphi;
    for (let it = 0; it < nThetaGrid; it++) {
      const thetaB = (TWO_PI * it) / nThetaGrid;
      const helical = thetaB - shift;
      const B = b0 * (1.0 + rEval * (cCoef * Math.cos(helical) + sCoef * Math.sin(helical)));
      values[it * nPhiGrid + ip] = B;
      if (B < bMin) bMin = B;
      if (B > bMax) bMax = B;
    }
  }

  return { nPhi: nPhiGrid, nTheta: nThetaGrid, values, bMin, bMax };
}
