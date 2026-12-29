export interface NearAxisInput {
  rc: number[];
  zs: number[];
  nfp: number;
  etabar: number;
  I2?: number;
  B0?: number;
  sigma0?: number;
  nphi?: number;
}

export interface NearAxisResult {
  status: "ok" | "infeasible";
  reason?: string;
  order: "r1";
  nfp: number;
  nphi: number;
  helicity: number;
  axis_length: number;
  min_R0: number;
  iota: number;
  iotaN: number;
  max_elongation: number;
  min_L_grad_B: number;
  geometricMaxRadius: number;
  phi: Float64Array;
  R0: Float64Array;
  Z0: Float64Array;
  d_l_d_phi: Float64Array;
  curvature: Float64Array;
  torsion: Float64Array;
  sigma: Float64Array;
  elongation: Float64Array;
  L_grad_B: Float64Array;
  X1c: Float64Array;
  Y1c: Float64Array;
  Y1s: Float64Array;
  tangentR: Float64Array;
  tangentPhi: Float64Array;
  tangentZ: Float64Array;
  normalR: Float64Array;
  normalPhi: Float64Array;
  normalZ: Float64Array;
  binormalR: Float64Array;
  binormalPhi: Float64Array;
  binormalZ: Float64Array;
}

export interface FluxSurfaceMesh {
  positions: Float32Array;
  bMag: Float32Array;
  indices: Uint32Array;
  nPhiTotal: number;
  nTheta: number;
  rEval: number;
  bMin: number;
  bMax: number;
  axisPositions: Float32Array;
  crossSections: Array<{
    phiLabel: string;
    phi: number;
    R: Float64Array;
    Z: Float64Array;
    R0: number;
    Z0: number;
  }>;
}

export interface BoozerHeatmap {
  nPhi: number;
  nTheta: number;
  values: Float32Array;
  bMin: number;
  bMax: number;
}

const TWO_PI = 2.0 * Math.PI;

/** Spectral differentiation matrix on [0, 2*pi/nfp) for odd N. */
export function spectralDiffMatrix(n: number, nfp: number): Float64Array {
  const D = new Float64Array(n * n);
  const scale = 0.5 * nfp;
  for (let j = 0; j < n; j++) {
    for (let k = 0; k < n; k++) {
      if (j === k) continue;
      const diff = j - k;
      const sign = (diff & 1) === 0 ? 1.0 : -1.0;
      const angle = (Math.PI * diff) / n;
      D[j * n + k] = (scale * sign) / Math.sin(angle);
    }
  }
  return D;
}

function matVec(A: Float64Array, x: Float64Array, n: number): Float64Array {
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0.0;
    const row = i * n;
    for (let j = 0; j < n; j++) {
      s += A[row + j] * x[j];
    }
    y[i] = s;
  }
  return y;
}

/** Dense linear solve A * x = b with partial pivoting (modifies copies). */
export function solveLinearSystem(AIn: Float64Array, bIn: Float64Array, n: number): Float64Array | null {
  const A = new Float64Array(AIn);
  const b = new Float64Array(bIn);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(A[col * n + col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(A[r * n + col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (!Number.isFinite(maxVal) || maxVal < 1e-14) {
      return null;
    }
    if (pivotRow !== col) {
      for (let j = col; j < n; j++) {
        const tmp = A[col * n + j];
        A[col * n + j] = A[pivotRow * n + j];
        A[pivotRow * n + j] = tmp;
      }
      const tb = b[col];
      b[col] = b[pivotRow];
      b[pivotRow] = tb;
    }
    const diag = A[col * n + col];
    for (let r = col + 1; r < n; r++) {
      const factor = A[r * n + col] / diag;
      if (factor === 0.0) continue;
      for (let j = col + 1; j < n; j++) {
        A[r * n + j] -= factor * A[col * n + j];
      }
      b[r] -= factor * b[col];
    }
  }

  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = b[i];
    const row = i * n;
    for (let j = i + 1; j < n; j++) {
      sum -= A[row + j] * x[j];
    }
    x[i] = sum / A[row + i];
    if (!Number.isFinite(x[i])) return null;
  }
  return x;
}

function computeHelicity(normalR: Float64Array, normalZ: Float64Array, nfp: number): number {
  const n = normalR.length;
  let totalDelta = 0.0;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const a1 = Math.atan2(normalZ[i], normalR[i]);
    const a2 = Math.atan2(normalZ[j], normalR[j]);
    let da = a2 - a1;
    while (da > Math.PI) da -= TWO_PI;
    while (da < -Math.PI) da += TWO_PI;
    totalDelta += da;
  }
  const turnsPerPeriod = Math.round(totalDelta / TWO_PI);
  return -turnsPerPeriod * nfp;
}

function emptyResult(nfp: number, nphi: number, reason: string): NearAxisResult {
  const z = new Float64Array(nphi);
  return {
    status: "infeasible",
    reason,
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
    geometricMaxRadius: 0.08,
    phi: z,
    R0: z,
    Z0: z,
    d_l_d_phi: z,
    curvature: z,
    torsion: z,
    sigma: z,
    elongation: z,
    L_grad_B: z,
    X1c: z,
    Y1c: z,
    Y1s: z,
    tangentR: z,
    tangentPhi: z,
    tangentZ: z,
    normalR: z,
    normalPhi: z,
    normalZ: z,
    binormalR: z,
    binormalPhi: z,
    binormalZ: z,
  };
}

/** Solve exact 1st-order Garren-Boozer quasisymmetric near-axis equations. */
export function solveNearAxis(input: NearAxisInput): NearAxisResult {
  const nfp = Math.max(1, Math.min(12, Math.round(input.nfp)));
  const rawNphi = input.nphi ?? 71;
  const nphi = rawNphi % 2 === 1 ? rawNphi : rawNphi + 1;
  const etabar = input.etabar;
  const B0 = input.B0 ?? 1.0;
  const I2 = input.I2 ?? 0.0;
  const sG = 1.0;
  const spsi = 1.0;

  if (!Number.isFinite(etabar) || Math.abs(etabar) < 1e-6) {
    return emptyResult(nfp, nphi, "etabar must be finite and non-zero");
  }
  if (input.sigma0 !== undefined && (!Number.isFinite(input.sigma0) || Math.abs(input.sigma0) > 1e-12)) {
    return emptyResult(
      nfp,
      nphi,
      "Non-zero sigma0 breaks stellarator symmetry and is not supported by the stellarator-symmetric QS solver."
    );
  }

  const rc = input.rc.length > 0 ? input.rc : [1.0];
  const zs = input.zs.length > 0 ? input.zs : [0.0];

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
    const p = (TWO_PI * i) / (nfp * nphi);
    phi[i] = p;
    let r = 0.0;
    let rp = 0.0;
    let rpp = 0.0;
    let rppp = 0.0;
    for (let m = 0; m < rc.length; m++) {
      const k = m * nfp;
      const c = Math.cos(k * p);
      const s = Math.sin(k * p);
      const a = rc[m];
      r += a * c;
      rp += -a * k * s;
      rpp += -a * k * k * c;
      rppp += a * k * k * k * s;
    }
    let z = 0.0;
    let zp = 0.0;
    let zpp = 0.0;
    let zppp = 0.0;
    for (let m = 0; m < zs.length; m++) {
      const k = m * nfp;
      const c = Math.cos(k * p);
      const s = Math.sin(k * p);
      const b = zs[m];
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
    return emptyResult(nfp, nphi, `Axis radius min_R0=${minR0.toFixed(3)} is too close to R=0`);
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

    const cR = d1P * d2Z - d1Z * d2P;
    const cP = d1Z * d2R - d1R * d2Z;
    const cZ = d1R * d2P - d1P * d2R;
    const crossNorm2 = cR * cR + cP * cP + cZ * cZ;
    const crossNorm = Math.sqrt(crossNorm2);

    const kappa = crossNorm / (dl * dl * dl);
    if (!Number.isFinite(kappa) || kappa < 1e-6) {
      return emptyResult(nfp, nphi, "Axis curvature vanished along the magnetic axis");
    }
    curvature[i] = kappa;

    const triple = cR * d3R + cP * d3P + cZ * d3Z;
    torsion[i] = triple / crossNorm2;

    const dot2t = d2R * tR + d2P * tP + d2Z * tZ;
    const invKdl2 = 1.0 / (kappa * dl * dl);
    const nR = (d2R - dot2t * tR) * invKdl2;
    const nP = (d2P - dot2t * tP) * invKdl2;
    const nZ = (d2Z - dot2t * tZ) * invKdl2;
    const nNorm = Math.hypot(nR, nP, nZ);
    normalR[i] = nR / nNorm;
    normalPhi[i] = nP / nNorm;
    normalZ[i] = nZ / nNorm;

    binormalR[i] = tP * normalZ[i] - tZ * normalPhi[i];
    binormalPhi[i] = tZ * normalR[i] - tR * normalZ[i];
    binormalZ[i] = tR * normalPhi[i] - tP * normalR[i];
  }

  const axisLength = (TWO_PI * sumDl) / nphi;
  const G0 = (sG * B0 * axisLength) / TWO_PI;
  const helicity = computeHelicity(normalR, normalZ, nfp);

  const Dphi = spectralDiffMatrix(nphi, nfp);
  const Dvarphi = new Float64Array(nphi * nphi);
  for (let i = 0; i < nphi; i++) {
    const dPhiDVarphi = axisLength / (TWO_PI * d_l_d_phi[i]);
    const row = i * nphi;
    for (let j = 0; j < nphi; j++) {
      Dvarphi[row + j] = dPhiDVarphi * Dphi[row + j];
    }
  }

  const eta2 = etabar * etabar;
  const eta4 = eta2 * eta2;
  const alpha = new Float64Array(nphi);
  const rhsConst = new Float64Array(nphi);
  for (let i = 0; i < nphi; i++) {
    const k2 = curvature[i] * curvature[i];
    alpha[i] = eta4 / (k2 * k2) + 1.0;
    rhsConst[i] = ((2.0 * G0 * eta2) / (B0 * k2)) * (I2 / B0 - torsion[i]);
  }

  let meanRhs = 0.0;
  let meanAlpha = 0.0;
  for (let i = 0; i < nphi; i++) {
    meanRhs += rhsConst[i];
    meanAlpha += alpha[i];
  }
  const state = new Float64Array(nphi);
  state[0] = meanRhs / meanAlpha;

  const residual = new Float64Array(nphi);
  const jac = new Float64Array(nphi * nphi);
  const sigmaVec = new Float64Array(nphi);

  let converged = false;
  for (let iter = 0; iter < 35; iter++) {
    const iotaN = state[0];
    sigmaVec[0] = 0.0;
    for (let i = 1; i < nphi; i++) sigmaVec[i] = state[i];

    const dSigma = matVec(Dvarphi, sigmaVec, nphi);
    let maxRes = 0.0;
    for (let i = 0; i < nphi; i++) {
      const s = sigmaVec[i];
      const f = dSigma[i] + iotaN * (alpha[i] + s * s) - rhsConst[i];
      residual[i] = f;
      const af = Math.abs(f);
      if (af > maxRes) maxRes = af;
    }

    if (maxRes < 1e-11) {
      converged = true;
      break;
    }

    for (let i = 0; i < nphi; i++) {
      const row = i * nphi;
      const s = sigmaVec[i];
      jac[row] = alpha[i] + s * s;
      for (let j = 1; j < nphi; j++) {
        jac[row + j] = Dvarphi[row + j];
      }
      if (i > 0) {
        jac[row + i] += 2.0 * iotaN * s;
      }
    }

    const negRes = new Float64Array(nphi);
    for (let i = 0; i < nphi; i++) negRes[i] = -residual[i];

    const step = solveLinearSystem(jac, negRes, nphi);
    if (!step) {
      return emptyResult(nfp, nphi, "Riccati Jacobian became singular during Newton solve");
    }

    let damp = 1.0;
    let accepted = false;
    for (let ls = 0; ls < 8; ls++) {
      const trialIota = state[0] + damp * step[0];
      const trialSig = new Float64Array(nphi);
      trialSig[0] = 0.0;
      for (let i = 1; i < nphi; i++) trialSig[i] = state[i] + damp * step[i];
      const trialDs = matVec(Dvarphi, trialSig, nphi);
      let trialMax = 0.0;
      for (let i = 0; i < nphi; i++) {
        const s = trialSig[i];
        const af = Math.abs(trialDs[i] + trialIota * (alpha[i] + s * s) - rhsConst[i]);
        if (af > trialMax) trialMax = af;
      }
      if (trialMax < maxRes || trialMax < 1e-11) {
        for (let i = 0; i < nphi; i++) state[i] += damp * step[i];
        accepted = true;
        break;
      }
      damp *= 0.5;
    }
    if (!accepted) {
      for (let i = 0; i < nphi; i++) state[i] += 0.25 * step[i];
    }
  }

  if (!converged) {
    return emptyResult(nfp, nphi, "Near-axis Riccati solver did not converge for these parameters");
  }

  const iotaN = state[0];
  const iota = iotaN + helicity;
  const sigma = new Float64Array(nphi);
  sigma[0] = 0.0;
  for (let i = 1; i < nphi; i++) sigma[i] = state[i];

  const X1c = new Float64Array(nphi);
  const Y1c = new Float64Array(nphi);
  const Y1s = new Float64Array(nphi);
  const elongation = new Float64Array(nphi);
  const L_grad_B = new Float64Array(nphi);

  let maxElong = 0.0;
  let geoMaxR = 0.25;

  for (let i = 0; i < nphi; i++) {
    const k = curvature[i];
    const x1c = etabar / k;
    const y1s = (sG * spsi * k) / etabar;
    const y1c = (sG * spsi * k * sigma[i]) / etabar;
    X1c[i] = x1c;
    Y1s[i] = y1s;
    Y1c[i] = y1c;

    const p = x1c * x1c + y1c * y1c + y1s * y1s;
    const q = x1c * y1s;
    const disc = Math.sqrt(Math.max(0.0, p * p - 4.0 * q * q));
    const elong = (p + disc) / (2.0 * Math.abs(q));
    elongation[i] = elong;
    if (elong > maxElong) maxElong = elong;

    // Conservative 1st-order geometric display cap keeping semi-major axis below 0.35 / kappa and 0.35 * R0.
    const semiMajor = Math.sqrt(0.5 * (p + disc));
    const rCurvCap = 0.35 / Math.max(k * semiMajor, 1e-6);
    const rAxisCap = (0.35 * R0[i]) / Math.max(semiMajor, 1e-6);
    const rCap = Math.min(rCurvCap, rAxisCap);
    if (rCap < geoMaxR) geoMaxR = rCap;
  }

  // Exact grad(B) tensor on axis matching NEARAX first_order.py (supports arbitrary B0 and I2).
  const dX1c = matVec(Dvarphi, X1c, nphi);
  const dY1s = matVec(Dvarphi, Y1s, nphi);
  const dY1c = matVec(Dvarphi, Y1c, nphi);
  const absG0OverB0 = axisLength / TWO_PI;
  const factor = (spsi * B0) / absG0OverB0;
  let minLGradB = Number.POSITIVE_INFINITY;
  for (let i = 0; i < nphi; i++) {
    const k = curvature[i];
    const t = torsion[i];
    const x1c = X1c[i];
    const y1s = Y1s[i];
    const y1c = Y1c[i];
    const twist = sG * spsi * absG0OverB0 * t;
    const tn = sG * B0 * k;
    const nt = tn;
    const bb = factor * (x1c * dY1s[i] - iotaN * x1c * y1c);
    const nn = factor * (dX1c[i] * y1s + iotaN * x1c * y1c);
    const bn = factor * (-twist - iotaN * x1c * x1c);
    const nb = factor * (dY1c[i] * y1s - dY1s[i] * y1c + twist + iotaN * (y1s * y1s + y1c * y1c));
    const frob2 = nn * nn + bn * bn + nb * nb + bb * bb + tn * tn + nt * nt;
    const lgb = B0 * Math.sqrt(2.0 / Math.max(frob2, 1e-30));
    L_grad_B[i] = lgb;
    if (lgb < minLGradB) minLGradB = lgb;
  }

  const geometricMaxRadius = Math.max(1e-4, Math.min(0.25, geoMaxR));

  return {
    status: "ok",
    order: "r1",
    nfp,
    nphi,
    helicity,
    axis_length: axisLength,
    min_R0: minR0,
    iota,
    iotaN,
    max_elongation: maxElong,
    min_L_grad_B: minLGradB,
    geometricMaxRadius,
    phi,
    R0,
    Z0,
    d_l_d_phi,
    curvature,
    torsion,
    sigma,
    elongation,
    L_grad_B,
    X1c,
    Y1c,
    Y1s,
    tangentR,
    tangentPhi,
    tangentZ,
    normalR,
    normalPhi,
    normalZ,
    binormalR,
    binormalPhi,
    binormalZ,
  };
}

/** Build a closed 3D 1st-order flux-surface triangle mesh colored by |B| and normal-plane cross-sections. */
export function buildFluxSurfaceMesh(
  sol: NearAxisResult,
  input: NearAxisInput,
  requestedRadius?: number,
  nTheta = 36,
  maxRadiusOverride?: number
): FluxSurfaceMesh {
  const cap =
    maxRadiusOverride !== undefined && Number.isFinite(maxRadiusOverride) && maxRadiusOverride > 0
      ? maxRadiusOverride
      : sol.geometricMaxRadius;
  const minR = Math.min(0.02, 0.5 * cap);
  const defaultR = Math.min(0.1, 0.65 * cap);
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

      for (let j = 0; j < nTheta; j++) {
        const theta = (TWO_PI * j) / nTheta;
        const c1 = Math.cos(theta);
        const s1 = Math.sin(theta);

        const X = rEval * sol.X1c[i] * c1;
        const Y = rEval * (sol.Y1c[i] * c1 + sol.Y1s[i] * s1);

        const vIdx = phiIdx * nTheta + j;
        positions[vIdx * 3] = axX + X * nX + Y * bX;
        positions[vIdx * 3 + 1] = axY + X * nY + Y * bY;
        positions[vIdx * 3 + 2] = axZ + X * nZ + Y * bZ;

        const B = B0 * (1.0 + rEval * input.etabar * c1);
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

  // Extract 3 Frenet normal-plane cross-sections projected to (R, Z) at axis angles 0, pi/(2*nfp), pi/nfp.
  const sliceIndices = [
    { idx: 0, label: "axis phi = 0" },
    { idx: Math.floor(nPerPeriod / 4), label: "axis phi = pi / (2 nfp)" },
    { idx: Math.floor(nPerPeriod / 2), label: "axis phi = pi / nfp" },
  ];
  const crossSections = sliceIndices.map(({ idx, label }) => {
    const R = new Float64Array(nTheta + 1);
    const Z = new Float64Array(nTheta + 1);
    for (let j = 0; j <= nTheta; j++) {
      const jj = j % nTheta;
      const vIdx = idx * nTheta + jj;
      const x = positions[vIdx * 3];
      const y = positions[vIdx * 3 + 1];
      const z = positions[vIdx * 3 + 2];
      R[j] = Math.hypot(x, y);
      Z[j] = z;
    }
    return {
      phiLabel: label,
      phi: sol.phi[idx],
      R,
      Z,
      R0: sol.R0[idx],
      Z0: sol.Z0[idx],
    };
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

/** Evaluate 1st-order |B|(theta_B, varphi) on a 2D Boozer grid to display quasisymmetry contours. */
export function buildBoozerHeatmap(
  sol: NearAxisResult,
  input: NearAxisInput,
  rEval: number,
  nPhiGrid = 64,
  nThetaGrid = 64
): BoozerHeatmap {
  const B0 = input.B0 ?? 1.0;
  const values = new Float32Array(nPhiGrid * nThetaGrid);
  let bMin = Number.POSITIVE_INFINITY;
  let bMax = Number.NEGATIVE_INFINITY;

  for (let ip = 0; ip < nPhiGrid; ip++) {
    const varphi = (TWO_PI * ip) / (sol.nfp * nPhiGrid);
    for (let it = 0; it < nThetaGrid; it++) {
      const thetaB = (TWO_PI * it) / nThetaGrid;
      // Quasisymmetry angle alpha = thetaB - helicity * varphi.
      const qsAngle = thetaB - sol.helicity * varphi;
      const B = B0 * (1.0 + rEval * input.etabar * Math.cos(qsAngle));
      values[it * nPhiGrid + ip] = B;
      if (B < bMin) bMin = B;
      if (B > bMax) bMax = B;
    }
  }

  return { nPhi: nPhiGrid, nTheta: nThetaGrid, values, bMin, bMax };
}
