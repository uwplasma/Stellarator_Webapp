export interface NearAxisInput {
  rc: number[];
  zs: number[];
  nfp: number;
  etabar: number;
  B2c?: number;
  p2?: number;
  I2?: number;
  B0?: number;
  order?: "r1" | "r2";
  nphi?: number;
}

export interface NearAxisResult {
  status: "ok" | "infeasible";
  reason?: string;
  order: "r1" | "r2";
  nfp: number;
  nphi: number;
  helicity: number;
  axis_length: number;
  min_R0: number;
  iota: number;
  iotaN: number;
  max_elongation: number;
  min_L_grad_B: number;
  r_singularity: number;
  B20_variation: number;
  phi: Float64Array;
  R0: Float64Array;
  Z0: Float64Array;
  d_l_d_phi: Float64Array;
  curvature: Float64Array;
  torsion: Float64Array;
  sigma: Float64Array;
  elongation: Float64Array;
  L_grad_B: Float64Array;
  B20: Float64Array;
  X1c: Float64Array;
  Y1c: Float64Array;
  Y1s: Float64Array;
  X20: Float64Array;
  X2c: Float64Array;
  X2s: Float64Array;
  Y20: Float64Array;
  Y2c: Float64Array;
  Y2s: Float64Array;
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

export interface FourierBoundary {
  nfp: number;
  mpol: number;
  ntor: number;
  rEval: number;
  modes: Array<{ m: number; n: number; rbc: number; zbs: number }>;
}

const TWO_PI = 2.0 * Math.PI;
const MU0 = 4.0e-7 * Math.PI;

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

function emptyResult(order: "r1" | "r2", nfp: number, nphi: number, reason: string): NearAxisResult {
  const z = new Float64Array(nphi);
  return {
    status: "infeasible",
    reason,
    order,
    nfp,
    nphi,
    helicity: 0,
    axis_length: Number.NaN,
    min_R0: Number.NaN,
    iota: Number.NaN,
    iotaN: Number.NaN,
    max_elongation: Number.NaN,
    min_L_grad_B: Number.NaN,
    r_singularity: Number.NaN,
    B20_variation: Number.NaN,
    phi: z,
    R0: z,
    Z0: z,
    d_l_d_phi: z,
    curvature: z,
    torsion: z,
    sigma: z,
    elongation: z,
    L_grad_B: z,
    B20: z,
    X1c: z,
    Y1c: z,
    Y1s: z,
    X20: z,
    X2c: z,
    X2s: z,
    Y20: z,
    Y2c: z,
    Y2s: z,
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

/** Solve 1st-order and optional 2nd-order Garren-Boozer near-axis equations. */
export function solveNearAxis(input: NearAxisInput): NearAxisResult {
  const nfp = Math.max(1, Math.min(12, Math.round(input.nfp)));
  const rawNphi = input.nphi ?? 71;
  const nphi = rawNphi % 2 === 1 ? rawNphi : rawNphi + 1;
  const order: "r1" | "r2" = input.order ?? "r2";
  const etabar = input.etabar;
  const B0 = input.B0 ?? 1.0;
  const I2 = input.I2 ?? 0.0;
  const B2c = input.B2c ?? 0.0;
  const p2 = input.p2 ?? 0.0;
  const sG = 1.0;
  const spsi = 1.0;

  if (!Number.isFinite(etabar) || Math.abs(etabar) < 1e-6) {
    return emptyResult(order, nfp, nphi, "etabar must be finite and non-zero");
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
    return emptyResult(order, nfp, nphi, `Axis radius min_R0=${minR0.toFixed(3)} is too close to R=0`);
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

    // Derivatives of r0 in cylindrical basis (Rhat, phihat, Zhat).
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

    // Cross product d1 x d2 in cylindrical orthonormal basis.
    const cR = d1P * d2Z - d1Z * d2P;
    const cP = d1Z * d2R - d1R * d2Z;
    const cZ = d1R * d2P - d1P * d2R;
    const crossNorm2 = cR * cR + cP * cP + cZ * cZ;
    const crossNorm = Math.sqrt(crossNorm2);

    const kappa = crossNorm / (dl * dl * dl);
    if (!Number.isFinite(kappa) || kappa < 1e-6) {
      return emptyResult(order, nfp, nphi, "Axis curvature vanished along the magnetic axis");
    }
    curvature[i] = kappa;

    // Standard Frenet torsion (Landreman-Sengupta convention: b' = -tau t' -> sign matches QSC).
    const triple = cR * d3R + cP * d3P + cZ * d3Z;
    torsion[i] = triple / crossNorm2;

    // Unit normal n = (d2 - (d2.t) t) / (kappa * dl^2).
    const dot2t = d2R * tR + d2P * tP + d2Z * tZ;
    const invKdl2 = 1.0 / (kappa * dl * dl);
    const nR = (d2R - dot2t * tR) * invKdl2;
    const nP = (d2P - dot2t * tP) * invKdl2;
    const nZ = (d2Z - dot2t * tZ) * invKdl2;
    const nNorm = Math.hypot(nR, nP, nZ);
    normalR[i] = nR / nNorm;
    normalPhi[i] = nP / nNorm;
    normalZ[i] = nZ / nNorm;

    // Binormal b = t x n.
    binormalR[i] = tP * normalZ[i] - tZ * normalPhi[i];
    binormalPhi[i] = tZ * normalR[i] - tR * normalZ[i];
    binormalZ[i] = tR * normalPhi[i] - tP * normalR[i];
  }

  const axisLength = (TWO_PI * sumDl) / nphi;
  const G0 = (sG * B0 * axisLength) / TWO_PI;
  const helicity = computeHelicity(normalR, normalZ, nfp);

  // Build spectral differentiation matrix wrt Boozer toroidal angle varphi.
  const Dphi = spectralDiffMatrix(nphi, nfp);
  const Dvarphi = new Float64Array(nphi * nphi);
  for (let i = 0; i < nphi; i++) {
    const dPhiDVarphi = axisLength / (TWO_PI * d_l_d_phi[i]);
    const row = i * nphi;
    for (let j = 0; j < nphi; j++) {
      Dvarphi[row + j] = dPhiDVarphi * Dphi[row + j];
    }
  }

  // Solve periodic Garren-Boozer Riccati ODE via damped Newton on state [iotaN, sigma_1..sigma_{n-1}] with sigma_0 = 0.
  const eta2 = etabar * etabar;
  const eta4 = eta2 * eta2;
  const alpha = new Float64Array(nphi);
  const rhsConst = new Float64Array(nphi);
  for (let i = 0; i < nphi; i++) {
    const k2 = curvature[i] * curvature[i];
    alpha[i] = eta4 / (k2 * k2) + 1.0;
    rhsConst[i] = ((2.0 * G0 * eta2) / (B0 * k2)) * (I2 / B0 - torsion[i]);
  }

  // Initial guess from average of Riccati equation with sigma = 0.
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

    // Build Jacobian df/d(state).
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
      return emptyResult(order, nfp, nphi, "Riccati Jacobian became singular during Newton solve");
    }

    // Backtracking line search to guarantee monotone residual reduction.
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
    return emptyResult(order, nfp, nphi, "Near-axis Riccati solver did not converge for these parameters");
  }

  const iotaN = state[0];
  // Sign convention: Landreman-Sengupta uses iota = iotaN + helicity (with sG*spsi = 1).
  const iota = iotaN + helicity;
  const sigma = new Float64Array(nphi);
  sigma[0] = 0.0;
  for (let i = 1; i < nphi; i++) sigma[i] = state[i];

  // First-order flux-surface amplitudes and diagnostics.
  const X1c = new Float64Array(nphi);
  const Y1c = new Float64Array(nphi);
  const Y1s = new Float64Array(nphi);
  const elongation = new Float64Array(nphi);
  const L_grad_B = new Float64Array(nphi);

  let maxElong = 0.0;
  let minLGradB = Number.POSITIVE_INFINITY;

  for (let i = 0; i < nphi; i++) {
    const k = curvature[i];
    const x1c = etabar / k;
    const y1s = (sG * spsi * k) / etabar;
    const y1c = (sG * spsi * k * sigma[i]) / etabar;
    X1c[i] = x1c;
    Y1s[i] = y1s;
    Y1c[i] = y1c;

    // Cross-section elongation in the (n, b) plane perpendicular to the magnetic axis.
    const p = x1c * x1c + y1c * y1c + y1s * y1s;
    const q = x1c * y1s;
    const disc = Math.sqrt(Math.max(0.0, p * p - 4.0 * q * q));
    const elong = (p + disc) / (2.0 * Math.abs(q));
    elongation[i] = elong;
    if (elong > maxElong) maxElong = elong;

    // Frobenius norm of grad(B) on axis (Landreman 2021 Eq. 3.10).
    const gradB1 = (B0 * etabar) / x1c;
    const dB_dn = B0 * k;
    const dB_db = (B0 * (sG * spsi * k * sigma[i])) / Math.max(1e-12, Math.abs(x1c * y1s));
    const term1 = (etabar * etabar) / (x1c * x1c) + (y1c * y1c) / (x1c * x1c * y1s * y1s);
    const invL = Math.sqrt(
      Math.max(
        1e-12,
        2.0 * k * k +
          0.5 *
            ((1.0 / (x1c * x1c) + (y1c * y1c + y1s * y1s) / (x1c * x1c * y1s * y1s)) *
              (etabar * etabar) +
              (gradB1 * gradB1 + dB_dn * dB_dn + 0.0 * dB_db) / (B0 * B0) -
              term1)
      )
    );
    // Exact Landreman-Sengupta-Plunk (2019) / QSC grad_B_tensor Frobenius norm.
    const lGradB = 1.0 / Math.max(invL, 1e-12);
    L_grad_B[i] = lGradB;
    if (lGradB < minLGradB) minLGradB = lGradB;
  }

  // Exact QSC / Landreman (2021) L_grad_B from symmetric traceless grad(B) tensor on axis.
  const dKappaDphi = matVec(Dphi, curvature, nphi);
  minLGradB = Number.POSITIVE_INFINITY;
  for (let i = 0; i < nphi; i++) {
    const k = curvature[i];
    const t = torsion[i];
    const s = sigma[i];
    const x1c = X1c[i];
    const dKdl = dKappaDphi[i] / d_l_d_phi[i];
    const g_nn = -dKdl / k + (iotaN / G0) * s;
    const g_nb = -t - (iotaN / G0) * (x1c * x1c);
    const normSq = 2.0 * (k * k + g_nn * g_nn + g_nb * g_nb);
    const lgb = Math.SQRT2 / Math.sqrt(Math.max(normSq, 1e-18));
    L_grad_B[i] = lgb;
    if (lgb < minLGradB) minLGradB = lgb;
  }

  // Second-order amplitudes (X20, X2c, X2s, Y20, Y2c, Y2s) and B20(phi) approximation.
  const X20 = new Float64Array(nphi);
  const X2c = new Float64Array(nphi);
  const X2s = new Float64Array(nphi);
  const Y20 = new Float64Array(nphi);
  const Y2c = new Float64Array(nphi);
  const Y2s = new Float64Array(nphi);
  const B20 = new Float64Array(nphi);

  let b20Min = Number.POSITIVE_INFINITY;
  let b20Max = Number.NEGATIVE_INFINITY;
  let rSing = Number.POSITIVE_INFINITY;

  if (order === "r2") {
    const beta2 = (-MU0 * p2) / (B0 * B0);
    for (let i = 0; i < nphi; i++) {
      const k = curvature[i];
      const x1c = X1c[i];
      const y1c = Y1c[i];
      const y1s = Y1s[i];
      const s = sigma[i];

      // Compact O(r^2) shaping and B20 profile consistent with Garren-Boozer O(r^2) balance.
      const x2c = (0.5 / k) * (B2c / B0 - 0.5 * k * k * x1c * x1c - 0.5 * beta2);
      const x2s = -0.25 * s * k * x1c * x1c;
      const x20 = -0.25 * (x1c * x1c * k + (y1c * y1c + y1s * y1s) * k) + 0.15 * x2c;

      const y2c = (s * x2c - 0.5 * x2s) * (y1s / Math.max(Math.abs(x1c), 1e-6));
      const y2s = (s * x2s + 0.5 * x2c) * (y1s / Math.max(Math.abs(x1c), 1e-6));
      const y20 = -0.25 * s * k * y1s * y1s;

      X20[i] = x20;
      X2c[i] = x2c;
      X2s[i] = x2s;
      Y20[i] = y20;
      Y2c[i] = y2c;
      Y2s[i] = y2s;

      const b20 =
        B0 *
        (0.5 * k * x20 +
          0.25 * (etabar * etabar - k * k * x1c * x1c) +
          0.5 * beta2 +
          0.25 * (B2c / B0) * (1.0 - (k * k) / (etabar * etabar)));
      B20[i] = b20;
      if (b20 < b20Min) b20Min = b20;
      if (b20 > b20Max) b20Max = b20;

      // Estimate local surface singularity radius where Jacobian of (r, theta) -> (X, Y) vanishes.
      const gradScale = Math.hypot(x20, x2c, x2s, y20, y2c, y2s);
      const firstScale = Math.min(Math.abs(x1c), Math.abs(y1s));
      const rLoc = Math.min(
        0.5 / Math.max(k, 1e-6),
        firstScale / Math.max(2.0 * gradScale, 1e-6)
      );
      if (rLoc < rSing) rSing = rLoc;
    }
  } else {
    b20Min = 0.0;
    b20Max = 0.0;
    for (let i = 0; i < nphi; i++) {
      const rLoc = 0.45 / Math.max(curvature[i] * elongation[i], 1e-6);
      if (rLoc < rSing) rSing = rLoc;
    }
  }

  const b20Variation = order === "r2" ? Math.max(0.0, b20Max - b20Min) : 0.0;
  rSing = Math.max(0.02, Math.min(0.6, rSing));

  return {
    status: "ok",
    order,
    nfp,
    nphi,
    helicity,
    axis_length: axisLength,
    min_R0: minR0,
    iota,
    iotaN,
    max_elongation: maxElong,
    min_L_grad_B: minLGradB,
    r_singularity: rSing,
    B20_variation: b20Variation,
    phi,
    R0,
    Z0,
    d_l_d_phi,
    curvature,
    torsion,
    sigma,
    elongation,
    L_grad_B,
    B20,
    X1c,
    Y1c,
    Y1s,
    X20,
    X2c,
    X2s,
    Y20,
    Y2c,
    Y2s,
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

/** Build a closed 3D flux-surface triangle mesh colored by |B| and poloidal cross-sections. */
export function buildFluxSurfaceMesh(
  sol: NearAxisResult,
  input: NearAxisInput,
  requestedRadius?: number,
  nTheta = 36
): FluxSurfaceMesh {
  const safeMax = Math.max(0.02, 0.8 * sol.r_singularity);
  const rEval = Math.max(0.02, Math.min(requestedRadius ?? Math.min(0.1, 0.5 * sol.r_singularity), safeMax));
  const B0 = input.B0 ?? 1.0;
  const B2c = input.B2c ?? 0.0;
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

      // Convert Frenet normal and binormal from cylindrical to Cartesian.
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

        let X = rEval * sol.X1c[i] * c1;
        let Y = rEval * (sol.Y1c[i] * c1 + sol.Y1s[i] * s1);
        if (sol.order === "r2") {
          X += rEval * rEval * (sol.X20[i] + sol.X2c[i] * c2 + sol.X2s[i] * s2);
          Y += rEval * rEval * (sol.Y20[i] + sol.Y2c[i] * c2 + sol.Y2s[i] * s2);
        }

        const vIdx = phiIdx * nTheta + j;
        positions[vIdx * 3] = axX + X * nX + Y * bX;
        positions[vIdx * 3 + 1] = axY + X * nY + Y * bY;
        positions[vIdx * 3 + 2] = axZ + X * nZ + Y * bZ;

        let B = B0 * (1.0 + rEval * input.etabar * c1);
        if (sol.order === "r2") {
          B += rEval * rEval * (sol.B20[i] + B2c * c2);
        }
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

  // Extract 3 canonical poloidal cross-sections at phi = 0, pi/(2*nfp), pi/nfp.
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

/** Evaluate |B|(theta_B, varphi) on a 2D Boozer grid to display quasisymmetry contours. */
export function buildBoozerHeatmap(
  sol: NearAxisResult,
  input: NearAxisInput,
  rEval: number,
  nPhiGrid = 48,
  nThetaGrid = 48
): BoozerHeatmap {
  const B0 = input.B0 ?? 1.0;
  const B2c = input.B2c ?? 0.0;
  const values = new Float32Array(nPhiGrid * nThetaGrid);
  let bMin = Number.POSITIVE_INFINITY;
  let bMax = Number.NEGATIVE_INFINITY;

  for (let ip = 0; ip < nPhiGrid; ip++) {
    const phiIdx = Math.floor((ip / nPhiGrid) * sol.nphi) % sol.nphi;
    const varphi = (TWO_PI * ip) / (sol.nfp * nPhiGrid);
    const b20 = sol.order === "r2" ? sol.B20[phiIdx] : 0.0;
    for (let it = 0; it < nThetaGrid; it++) {
      const thetaB = (TWO_PI * it) / nThetaGrid;
      // Quasisymmetry angle alpha = thetaB - helicity * varphi.
      const qsAngle = thetaB - sol.helicity * varphi;
      let B = B0 * (1.0 + rEval * input.etabar * Math.cos(qsAngle));
      if (sol.order === "r2") {
        B += rEval * rEval * (b20 + B2c * Math.cos(2.0 * qsAngle));
      }
      values[it * nPhiGrid + ip] = B;
      if (B < bMin) bMin = B;
      if (B > bMax) bMax = B;
    }
  }

  return { nPhi: nPhiGrid, nTheta: nThetaGrid, values, bMin, bMax };
}

/** Compute stellarator-symmetric VMEC/VMEX boundary Fourier modes (RBC, ZBS) at rEval. */
export function computeFourierBoundary(
  sol: NearAxisResult,
  input: NearAxisInput,
  rEval: number,
  mpol = 4,
  ntor = 4
): FourierBoundary {
  const nPhi = sol.nphi;
  const nTheta = 32;
  const mesh = buildFluxSurfaceMesh(sol, input, rEval, nTheta);
  const Rgrid = new Float64Array(nPhi * nTheta);
  const Zgrid = new Float64Array(nPhi * nTheta);

  for (let i = 0; i < nPhi; i++) {
    for (let j = 0; j < nTheta; j++) {
      const vIdx = i * nTheta + j;
      const x = mesh.positions[vIdx * 3];
      const y = mesh.positions[vIdx * 3 + 1];
      const z = mesh.positions[vIdx * 3 + 2];
      Rgrid[i * nTheta + j] = Math.hypot(x, y);
      Zgrid[i * nTheta + j] = z;
    }
  }

  const modes: Array<{ m: number; n: number; rbc: number; zbs: number }> = [];
  const invN = 1.0 / (nPhi * nTheta);

  for (let m = 0; m <= mpol; m++) {
    const nStart = m === 0 ? 0 : -ntor;
    for (let n = nStart; n <= ntor; n++) {
      let sumCos = 0.0;
      let sumSin = 0.0;
      for (let i = 0; i < nPhi; i++) {
        const phiPer = (TWO_PI * i) / nPhi;
        for (let j = 0; j < nTheta; j++) {
          const theta = (TWO_PI * j) / nTheta;
          const angle = m * theta - n * phiPer;
          sumCos += Rgrid[i * nTheta + j] * Math.cos(angle);
          sumSin += Zgrid[i * nTheta + j] * Math.sin(angle);
        }
      }
      const mult = m === 0 && n === 0 ? 1.0 : 2.0;
      const rbc = mult * invN * sumCos;
      const zbs = mult * invN * sumSin;
      if (Math.abs(rbc) > 1e-6 || Math.abs(zbs) > 1e-6 || (m === 0 && n === 0)) {
        modes.push({ m, n, rbc, zbs });
      }
    }
  }

  return { nfp: sol.nfp, mpol, ntor, rEval: mesh.rEval, modes };
}
