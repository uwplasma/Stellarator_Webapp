/**
 * Fast in-browser REGCOIL-style winding-surface current-potential plasma-coil solver
 * in pure Float64 TypeScript.
 *
 * Implements the regularized linear least-squares current potential formulation
 * (Landreman, Nucl. Fusion 57, 046003, 2017; ESSOS current_potential.py):
 *   min_c  int_plasma (B.n)^2 dA  +  lambda * int_winding |K|^2 dA
 * solved via dense Cholesky factorization of (A^T A + lambda C^T C) c = -(A^T b + lambda C^T d),
 * followed by exact periodic Marching Squares contour extraction for closed 3D modular coils
 * and discrete Biot-Savart verification.
 */

import { MIN_COIL_GAP_M } from "./resultText";
import { evaluateVmecSurface, type VmecBoundaryData } from "./vmecSurface";

export interface CoilSolveInput {
  plasmaBoundary: VmecBoundaryData;
  nfp: number;
  /** Offset distance from plasma to winding surface [m]. */
  coilDistance: number;
  /** Modular coils per half field period (total coils = 2 * nfp * coilsPerHalfPeriod). */
  coilsPerHalfPeriod: number;
  /** Regularization parameter lambda multiplying f_K = int |K|^2 dA (SI units: T^2 m^2 / A^2). */
  lambda: number;
  /** Reference on-axis magnetic field [T] for setting net poloidal current G. */
  B0?: number;
  /** Exact NEARAX Boozer current function G0 = (1/2pi) oint B0(varphi) dl [T*m] (preferred for QI). */
  axisG0?: number;
  /** Optional cosine harmonics B0(phi) fallback when axisG0 is not provided. */
  B0Vals?: number[];
  /** Poloidal Fourier cutoff for single-valued current potential Phi. */
  mpolPhi?: number;
  /** Toroidal Fourier cutoff for single-valued current potential Phi. */
  ntorPhi?: number;
  /** Segments per extracted closed modular coil filament. */
  nSegments?: number;
  /** Optional equilibrium on-axis plasma current I2 [T/m] for plasma-field transparency notices. */
  I2?: number;
  /** Optional equilibrium pressure gradient p2 [Pa/m^2] for plasma-field transparency notices. */
  p2?: number;
}

export interface CoilFilament {
  index: number;
  baseIndex: number;
  period: number;
  mirrored: boolean;
  currentA: number;
  lengthM: number;
  /** Flat (nSegments * 3) closed Cartesian vertices (last point connects back to first). */
  points: Float32Array;
}

export interface CoilSolveResult {
  status: "ok" | "infeasible";
  reason?: string;
  nfp: number;
  coilsPerHalfPeriod: number;
  totalCoils: number;
  coilDistance: number;
  lambda: number;
  netPoloidalCurrentA: number;
  coilCurrentA: number;
  /** Unshaped planar (c = 0) baseline < |B.n| > / < |B| > from discrete filaments. */
  baselineBnOverB: number;
  /** Continuous sheet current-potential < |B.n| > / < |B| >. */
  sheetBnOverB: number;
  /** Discrete modular coil < |B.n| > / < |B| > evaluated by Biot-Savart on the plasma. */
  coilBnOverB: number;
  /** Discrete modular coil RMS(B.n) / < |B| >. */
  coilBnOverBRms: number;
  /** Discrete modular coil max |B.n| / < |B| >. */
  coilBnOverBMax: number;
  /** Continuous sheet f_B = int (B.n)^2 dA [T^2 m^2]. */
  fB: number;
  /** Continuous sheet f_K = int |K|^2 dA [A^2]. */
  fK: number;
  /** Minimum Euclidean distance between extracted coil filaments and plasma surface [m]. */
  minCoilPlasmaDistance: number;
  /** Minimum Euclidean distance between distinct coils [m]. */
  minCoilCoilDistance: number;
  /** Peak discrete curvature across extracted modular coils [1/m]. */
  maxCurvature: number;
  /** Mean single modular coil perimeter [m]. */
  meanCoilLength: number;
  /** True when equilibrium has finite on-axis plasma current I2 != 0 (not included in vacuum winding-surface field). */
  excludedPlasmaCurrent?: boolean;
  /** True when equilibrium has finite plasma pressure p2 != 0 (not included in vacuum winding-surface field). */
  excludedPlasmaPressure?: boolean;
  /** Number of non-poloidal island loops discarded during contour extraction. */
  islandLoopCount: number;
  /** Number of base modular coils that fell back to planar poloidal cuts. */
  fallbackLoopCount: number;
  /** Plain-language quality, clearance, and contour warnings. */
  warnings: string[];
  /** Number of Fourier modes in single-valued potential Phi. */
  numPotentialModes: number;
  /** Wall-clock runtime [ms]. */
  runtimeMs: number;
  /** Winding surface Fourier boundary. */
  windingBoundary: VmecBoundaryData;
  /** Extracted closed 3D modular coil filaments covering the full torus. */
  coils: CoilFilament[];
  /** Discrete B.n / < |B| > on one period of plasma (nPhiP * nThetaP) for optional 3D coloring. */
  plasmaBnOverB: Float32Array;
  plasmaGridNTheta: number;
  plasmaGridNPhiPerPeriod: number;
}

interface CachedOperators {
  key: string;
  nfp: number;
  windingBoundary: VmecBoundaryData;
  xm: Float64Array;
  xnNfp: Float64Array;
  M: number;
  nThetaP: number;
  nPhiP: number;
  nThetaW: number;
  nPhiW: number;
  netCurrentG: number;
  HB: Float64Array;
  gB: Float64Array;
  fB0: number;
  HK: Float64Array;
  gK: Float64Array;
  fK0: number;
  /** A (nP x M) and b (nP) for continuous sheet B.n evaluation. */
  A: Float64Array;
  b: Float64Array;
  plasmaWeights: Float64Array;
  plasmaAreaSum: number;
  plasmaGamma: Float64Array;
  plasmaUnitNormal: Float64Array;
  plasmaAreaElement: Float64Array;
  /** Baseline (c=0) discrete coil Bn/B cached by coilsPerHalfPeriod. */
  baselineCache: Map<number, number>;
}

const TWO_PI = 2.0 * Math.PI;
const MU0 = 4.0e-7 * Math.PI;
const MU0_OVER_4PI = 1.0e-7;

let lastOperatorCache: CachedOperators | null = null;

/** Build a smooth stellarator-symmetric Fourier winding surface offset by distance d from plasma. */
export function buildOffsetWindingSurface(
  plasmaBoundary: VmecBoundaryData,
  nfp: number,
  coilDistance: number,
  mpolW = 5,
  ntorW = 5
): { ok: true; boundary: VmecBoundaryData; minR: number } | { ok: false; reason: string } {
  if (!Number.isFinite(coilDistance) || coilDistance <= 0.01) {
    return { ok: false, reason: "Coil-plasma distance must be at least 0.01 m" };
  }

  const nTheta = 24;
  const nPhi = 24;
  const period = TWO_PI / nfp;
  const pGrid = evaluateVmecSurface(plasmaBoundary, nfp, nTheta, nPhi, false);

  // Offset each point along outward unit normal, then resample onto uniform cylindrical phi at each theta
  const rawPhi = new Float64Array(nTheta * nPhi);
  const rawR = new Float64Array(nTheta * nPhi);
  const rawZ = new Float64Array(nTheta * nPhi);
  let minR = Number.POSITIVE_INFINITY;

  for (let ip = 0; ip < nPhi; ip++) {
    const phi0 = pGrid.phi[ip];
    for (let it = 0; it < nTheta; it++) {
      const idx = ip * nTheta + it;
      const idx3 = idx * 3;
      const wx = pGrid.gamma[idx3] + coilDistance * pGrid.unitNormal[idx3];
      const wy = pGrid.gamma[idx3 + 1] + coilDistance * pGrid.unitNormal[idx3 + 1];
      const wz = pGrid.gamma[idx3 + 2] + coilDistance * pGrid.unitNormal[idx3 + 2];
      const Rw = Math.hypot(wx, wy);
      if (Rw < minR) minR = Rw;
      let pw = Math.atan2(wy, wx);
      // Unwrap close to phi0
      while (pw - phi0 > Math.PI) pw -= TWO_PI;
      while (pw - phi0 < -Math.PI) pw += TWO_PI;
      const dst = it * nPhi + ip;
      rawPhi[dst] = pw;
      rawR[dst] = Rw;
      rawZ[dst] = wz;
    }
  }

  if (!Number.isFinite(minR) || minR <= 0.03) {
    return {
      ok: false,
      reason: `Offset winding surface collapsed toward R=0 (min R = ${minR.toFixed(3)} m). Reduce coil distance.`,
    };
  }

  // Interpolate Rw(theta, phi_cyl) and Zw(theta, phi_cyl) onto uniform cylindrical phi grid
  const uR = new Float64Array(nTheta * nPhi);
  const uZ = new Float64Array(nTheta * nPhi);
  const extPhi = new Float64Array(nPhi + 2);
  const extR = new Float64Array(nPhi + 2);
  const extZ = new Float64Array(nPhi + 2);

  for (let it = 0; it < nTheta; it++) {
    const base = it * nPhi;
    // Sort by rawPhi in case normal tilt slightly reordered points near tight bends
    const order = Array.from({ length: nPhi }, (_, k) => k).sort(
      (a, b) => rawPhi[base + a] - rawPhi[base + b]
    );
    extPhi[0] = rawPhi[base + order[nPhi - 1]] - period;
    extR[0] = rawR[base + order[nPhi - 1]];
    extZ[0] = rawZ[base + order[nPhi - 1]];
    for (let k = 0; k < nPhi; k++) {
      extPhi[k + 1] = rawPhi[base + order[k]];
      extR[k + 1] = rawR[base + order[k]];
      extZ[k + 1] = rawZ[base + order[k]];
    }
    extPhi[nPhi + 1] = rawPhi[base + order[0]] + period;
    extR[nPhi + 1] = rawR[base + order[0]];
    extZ[nPhi + 1] = rawZ[base + order[0]];

    for (let ip = 0; ip < nPhi; ip++) {
      const target = (period * ip) / nPhi;
      let seg = 0;
      while (seg < nPhi && extPhi[seg + 1] < target) seg++;
      const denom = extPhi[seg + 1] - extPhi[seg];
      const frac = Math.abs(denom) > 1e-12 ? (target - extPhi[seg]) / denom : 0.0;
      uR[base + ip] = extR[seg] + frac * (extR[seg + 1] - extR[seg]);
      uZ[base + ip] = extZ[seg] + frac * (extZ[seg + 1] - extZ[seg]);
    }
  }

  // 2D stellarator-symmetric DFT onto smooth winding-surface Fourier modes
  const modes: number[][] = [];
  const invN = 1.0 / (nTheta * nPhi);
  for (let m = 0; m <= mpolW; m++) {
    for (let n = -ntorW; n <= ntorW; n++) {
      if (m === 0 && n < 0) continue;
      let sumR = 0.0;
      let sumZ = 0.0;
      for (let it = 0; it < nTheta; it++) {
        const t = (TWO_PI * it) / nTheta;
        const base = it * nPhi;
        for (let ip = 0; ip < nPhi; ip++) {
          const p = (period * ip) / nPhi;
          const ang = m * t - n * nfp * p;
          sumR += uR[base + ip] * Math.cos(ang);
          sumZ += uZ[base + ip] * Math.sin(ang);
        }
      }
      const mult = m === 0 && n === 0 ? invN : 2.0 * invN;
      const rbc = sumR * mult;
      const zbs = sumZ * mult;
      if (Math.max(Math.abs(rbc), Math.abs(zbs)) > 1e-7) {
        modes.push([m, n, rbc, zbs]);
      }
    }
  }

  return {
    ok: true,
    minR,
    boundary: {
      r: plasmaBoundary.r + coilDistance,
      mpol: mpolW,
      ntor: ntorW,
      lasym: false,
      phiedge: plasmaBoundary.phiedge,
      curtor: 0.0,
      pressure_axis: 0.0,
      raxis_cc: [...plasmaBoundary.raxis_cc],
      zaxis_cs: [...plasmaBoundary.zaxis_cs],
      modes,
    },
  };
}

/** Dense Cholesky solver for SPD matrix H * x = rhs (dimension M). */
export function solveCholeskySPD(H: Float64Array, rhs: Float64Array, M: number): Float64Array | null {
  const L = new Float64Array(M * M);
  let trace = 0.0;
  for (let i = 0; i < M; i++) trace += H[i * M + i];
  const jitter = Math.max(1e-30, 1e-14 * (trace / Math.max(1, M)));

  for (let i = 0; i < M; i++) {
    const iRow = i * M;
    for (let j = 0; j <= i; j++) {
      const jRow = j * M;
      let sum = H[iRow + j];
      if (i === j) sum += jitter;
      for (let k = 0; k < j; k++) {
        sum -= L[iRow + k] * L[jRow + k];
      }
      if (i === j) {
        if (!Number.isFinite(sum) || sum <= 0.0) return null;
        L[iRow + j] = Math.sqrt(sum);
      } else {
        L[iRow + j] = sum / L[jRow + j];
      }
    }
  }

  // Forward solve L y = rhs
  const y = new Float64Array(M);
  for (let i = 0; i < M; i++) {
    const iRow = i * M;
    let sum = rhs[i];
    for (let k = 0; k < i; k++) sum -= L[iRow + k] * y[k];
    y[i] = sum / L[iRow + i];
  }

  // Backward solve L^T x = y
  const x = new Float64Array(M);
  for (let i = M - 1; i >= 0; i--) {
    let sum = y[i];
    for (let k = i + 1; k < M; k++) sum -= L[k * M + i] * x[k];
    x[i] = sum / L[i * M + i];
    if (!Number.isFinite(x[i])) return null;
  }
  return x;
}

function potentialModes(nfp: number, mpol: number, ntor: number): { xm: Float64Array; xnNfp: Float64Array } {
  const M = ntor + mpol * (2 * ntor + 1);
  const xm = new Float64Array(M);
  const xnNfp = new Float64Array(M);
  let ptr = 0;
  for (let n = 1; n <= ntor; n++) {
    xm[ptr] = 0;
    xnNfp[ptr] = n * nfp;
    ptr++;
  }
  for (let m = 1; m <= mpol; m++) {
    for (let n = -ntor; n <= ntor; n++) {
      xm[ptr] = m;
      xnNfp[ptr] = n * nfp;
      ptr++;
    }
  }
  return { xm, xnNfp };
}

/** Compute exact magnetic-axis integral oint B0(phi) dl [T*m] from VMEC axis Fourier harmonics. */
export function computeAxisB0LineIntegral(
  plasmaBoundary: VmecBoundaryData,
  nfp: number,
  B0: number,
  B0Vals?: number[],
  fallbackMeanR = 1.0
): number {
  const rc = plasmaBoundary.raxis_cc ?? [];
  const zsNeg = plasmaBoundary.zaxis_cs ?? [];
  if (rc.length === 0) {
    return TWO_PI * fallbackMeanR * B0;
  }
  const nAxis = 256;
  const period = TWO_PI / nfp;
  const dPhi = period / nAxis;
  let integralOnePeriod = 0.0;

  for (let i = 0; i < nAxis; i++) {
    const phi = i * dPhi;
    let R = 0.0;
    let dRdPhi = 0.0;
    for (let k = 0; k < rc.length; k++) {
      const ang = k * nfp * phi;
      R += rc[k] * Math.cos(ang);
      if (k > 0) dRdPhi -= rc[k] * (k * nfp) * Math.sin(ang);
    }
    let dZdPhi = 0.0;
    for (let k = 1; k < zsNeg.length; k++) {
      // VMEC ZAXIS_CS stores -zs[k], so Z(phi) = sum (-zaxis_cs[k]) * sin(k * nfp * phi)
      const zsK = -zsNeg[k];
      dZdPhi += zsK * (k * nfp) * Math.cos(k * nfp * phi);
    }
    let b0Phi = B0;
    if (B0Vals && B0Vals.length > 0) {
      b0Phi = 0.0;
      for (let k = 0; k < B0Vals.length; k++) {
        b0Phi += B0Vals[k] * Math.cos(k * nfp * phi);
      }
    }
    const dlDphi = Math.hypot(dRdPhi, R, dZdPhi);
    integralOnePeriod += b0Phi * dlDphi * dPhi;
  }
  return nfp * integralOnePeriod;
}

function operatorCacheKey(
  boundary: VmecBoundaryData,
  nfp: number,
  coilDistance: number,
  B0: number,
  mpolPhi: number,
  ntorPhi: number,
  axisG0?: number,
  B0Vals?: number[]
): string {
  const firstModes = boundary.modes.slice(0, 8).map((m) => m.join(",")).join("|");
  const axKey = `${(boundary.raxis_cc ?? []).slice(0, 6).join(",")}/${(boundary.zaxis_cs ?? []).slice(0, 6).join(",")}`;
  const gKey =
    axisG0 !== undefined && Number.isFinite(axisG0)
      ? `G0=${axisG0.toPrecision(12)}`
      : B0Vals
        ? B0Vals.map((v) => v.toFixed(5)).join(",")
        : B0.toFixed(5);
  return `${nfp}:${boundary.r.toFixed(6)}:${boundary.modes.length}:${firstModes}:${axKey}:${coilDistance.toFixed(5)}:${gKey}:${mpolPhi}:${ntorPhi}`;
}

function assembleOperators(
  plasmaBoundary: VmecBoundaryData,
  nfp: number,
  coilDistance: number,
  B0: number,
  mpolPhi: number,
  ntorPhi: number,
  axisG0?: number,
  B0Vals?: number[]
): { ok: true; ops: CachedOperators } | { ok: false; reason: string } {
  const key = operatorCacheKey(
    plasmaBoundary,
    nfp,
    coilDistance,
    B0,
    mpolPhi,
    ntorPhi,
    axisG0,
    B0Vals
  );
  if (lastOperatorCache && lastOperatorCache.key === key) {
    return { ok: true, ops: lastOperatorCache };
  }

  const wRes = buildOffsetWindingSurface(plasmaBoundary, nfp, coilDistance, 5, 5);
  if (!wRes.ok) return wRes;
  const windingBoundary = wRes.boundary;

  const nThetaP = 16;
  const nPhiP = 16;
  const nThetaW = 16;
  const nPhiW = 16;

  const pGrid = evaluateVmecSurface(plasmaBoundary, nfp, nThetaP, nPhiP, false);
  const wGrid = evaluateVmecSurface(windingBoundary, nfp, nThetaW, nPhiW, false);

  const nP = nThetaP * nPhiP;
  const nW = nThetaW * nPhiW;
  const { xm, xnNfp } = potentialModes(nfp, mpolPhi, ntorPhi);
  const M = xm.length;

  // Exact net poloidal current G = (2*pi*G0)/mu_0 = (oint B0(varphi) dl) / mu_0
  const b0DlIntegral =
    axisG0 !== undefined && Number.isFinite(axisG0) && Math.abs(axisG0) > 0
      ? TWO_PI * Math.abs(axisG0)
      : computeAxisB0LineIntegral(plasmaBoundary, nfp, B0, B0Vals, pGrid.meanMajorRadius);
  const netCurrentG = b0DlIntegral / MU0;

  // Angle-space cell sizes over one period (full torus has nfp copies)
  const cellW = (TWO_PI / nThetaW) * (TWO_PI / (nfp * nPhiW));
  const cellP = (TWO_PI / nThetaP) * (TWO_PI / (nfp * nPhiP));
  const scale = MU0_OVER_4PI * cellW;

  // Precompute period-0 winding basis vectors: basis[q, j, 3] and fixed[q, 3]
  const basisX = new Float64Array(nW * M);
  const basisY = new Float64Array(nW * M);
  const basisZ = new Float64Array(nW * M);
  const fixedX = new Float64Array(nW);
  const fixedY = new Float64Array(nW);
  const fixedZ = new Float64Array(nW);

  const HK = new Float64Array(M * M);
  const gK = new Float64Array(M);
  let fK0 = 0.0;
  const gOver2Pi = netCurrentG / TWO_PI;

  for (let ip = 0; ip < nPhiW; ip++) {
    const ph = wGrid.phi[ip];
    for (let it = 0; it < nThetaW; it++) {
      const th = wGrid.theta[it];
      const q = ip * nThetaW + it;
      const q3 = q * 3;
      const rtX = wGrid.rTheta[q3];
      const rtY = wGrid.rTheta[q3 + 1];
      const rtZ = wGrid.rTheta[q3 + 2];
      const rpX = wGrid.rPhi[q3];
      const rpY = wGrid.rPhi[q3 + 1];
      const rpZ = wGrid.rPhi[q3 + 2];

      const fx = gOver2Pi * rtX;
      const fy = gOver2Pi * rtY;
      const fz = gOver2Pi * rtZ;
      fixedX[q] = fx;
      fixedY[q] = fy;
      fixedZ[q] = fz;

      const qRow = q * M;
      for (let j = 0; j < M; j++) {
        const ang = xm[j] * th - xnNfp[j] * ph;
        const negCos = -Math.cos(ang);
        const nn = xnNfp[j];
        const mm = xm[j];
        basisX[qRow + j] = negCos * (nn * rtX + mm * rpX);
        basisY[qRow + j] = negCos * (nn * rtY + mm * rpY);
        basisZ[qRow + j] = negCos * (nn * rtZ + mm * rpZ);
      }

      // Accumulate f_K normal equations over all nfp periods
      const areaW = Math.max(wGrid.areaElement[q], 1e-12);
      const wtK = (nfp * cellW) / areaW;
      fK0 += wtK * (fx * fx + fy * fy + fz * fz);
      for (let i = 0; i < M; i++) {
        const bix = basisX[qRow + i];
        const biy = basisY[qRow + i];
        const biz = basisZ[qRow + i];
        gK[i] += wtK * (bix * fx + biy * fy + biz * fz);
        const iRow = i * M;
        for (let j = i; j < M; j++) {
          HK[iRow + j] += wtK * (bix * basisX[qRow + j] + biy * basisY[qRow + j] + biz * basisZ[qRow + j]);
        }
      }
    }
  }
  for (let i = 0; i < M; i++) {
    for (let j = 0; j < i; j++) {
      HK[i * M + j] = HK[j * M + i];
    }
  }

  // Precompute nfp rotation cosines/sines
  const rotCos = new Float64Array(nfp);
  const rotSin = new Float64Array(nfp);
  for (let k = 0; k < nfp; k++) {
    const ang = (TWO_PI * k) / nfp;
    rotCos[k] = Math.cos(ang);
    rotSin[k] = Math.sin(ang);
  }

  // Assemble A (nP x M) and b (nP) exploiting exact nfp rotational symmetry
  const A = new Float64Array(nP * M);
  const b = new Float64Array(nP);
  const plasmaWeights = new Float64Array(nP);
  let plasmaAreaSum = 0.0;

  const kxBuf = new Float64Array(nW);
  const kyBuf = new Float64Array(nW);
  const kzBuf = new Float64Array(nW);

  for (let p = 0; p < nP; p++) {
    const p3 = p * 3;
    const px = pGrid.gamma[p3];
    const py = pGrid.gamma[p3 + 1];
    const pz = pGrid.gamma[p3 + 2];
    const nx = pGrid.unitNormal[p3];
    const ny = pGrid.unitNormal[p3 + 1];
    const nz = pGrid.unitNormal[p3 + 2];

    const dA = nfp * pGrid.areaElement[p] * cellP;
    plasmaAreaSum += dA;
    const wP = Math.sqrt(Math.max(dA, 1e-18));
    plasmaWeights[p] = wP;
    const wScale = wP * scale;

    // Sum symmetry-pulled-back Biot-Savart normal kernel over all nfp rotated winding periods
    let bp = 0.0;
    for (let q = 0; q < nW; q++) {
      const q3 = q * 3;
      const wx0 = wGrid.gamma[q3];
      const wy0 = wGrid.gamma[q3 + 1];
      const wz0 = wGrid.gamma[q3 + 2];
      let sx = 0.0;
      let sy = 0.0;
      let sz = 0.0;

      for (let k = 0; k < nfp; k++) {
        const ck = rotCos[k];
        const sk = rotSin[k];
        const wx = ck * wx0 - sk * wy0;
        const wy = sk * wx0 + ck * wy0;
        const dx = px - wx;
        const dy = py - wy;
        const dz = pz - wz0;
        const r2 = dx * dx + dy * dy + dz * dz;
        const invR3 = 1.0 / (r2 * Math.sqrt(r2));
        // g = (d x n) / |d|^3
        const gx = (dy * nz - dz * ny) * invR3;
        const gy = (dz * nx - dx * nz) * invR3;
        const gz = (dx * ny - dy * nx) * invR3;
        // Pull back to period 0 via R_z(-phi_k)
        sx += ck * gx + sk * gy;
        sy += -sk * gx + ck * gy;
        sz += gz;
      }

      kxBuf[q] = sx;
      kyBuf[q] = sy;
      kzBuf[q] = sz;
      bp += sx * fixedX[q] + sy * fixedY[q] + sz * fixedZ[q];
    }
    b[p] = wScale * bp;

    const pRow = p * M;
    for (let q = 0; q < nW; q++) {
      const sx = kxBuf[q];
      const sy = kyBuf[q];
      const sz = kzBuf[q];
      const qRow = q * M;
      for (let j = 0; j < M; j++) {
        A[pRow + j] += sx * basisX[qRow + j] + sy * basisY[qRow + j] + sz * basisZ[qRow + j];
      }
    }
    for (let j = 0; j < M; j++) {
      A[pRow + j] *= wScale;
    }
  }

  // Form HB = A^T A, gB = A^T b, fB0 = b^T b
  const HB = new Float64Array(M * M);
  const gB = new Float64Array(M);
  let fB0 = 0.0;
  for (let p = 0; p < nP; p++) {
    const bp = b[p];
    fB0 += bp * bp;
    const pRow = p * M;
    for (let i = 0; i < M; i++) {
      const api = A[pRow + i];
      gB[i] += api * bp;
      const iRow = i * M;
      for (let j = i; j < M; j++) {
        HB[iRow + j] += api * A[pRow + j];
      }
    }
  }
  for (let i = 0; i < M; i++) {
    for (let j = 0; j < i; j++) {
      HB[i * M + j] = HB[j * M + i];
    }
  }

  const ops: CachedOperators = {
    key,
    nfp,
    windingBoundary,
    xm,
    xnNfp,
    M,
    nThetaP,
    nPhiP,
    nThetaW,
    nPhiW,
    netCurrentG,
    HB,
    gB,
    fB0,
    HK,
    gK,
    fK0,
    A,
    b,
    plasmaWeights,
    plasmaAreaSum,
    plasmaGamma: pGrid.gamma,
    plasmaUnitNormal: pGrid.unitNormal,
    plasmaAreaElement: pGrid.areaElement,
    baselineCache: new Map<number, number>(),
  };
  lastOperatorCache = ops;
  return { ok: true, ops };
}

/** Evaluate a point (X, Y, Z) on a VMEC Fourier surface at (theta, phi). */
function evalWindingPoint(
  modes: number[][],
  nfp: number,
  theta: number,
  phi: number
): [number, number, number] {
  let R = 0.0;
  let Z = 0.0;
  for (let k = 0; k < modes.length; k++) {
    const row = modes[k];
    const ang = row[0] * theta - row[1] * nfp * phi;
    R += row[2] * Math.cos(ang);
    Z += row[3] * Math.sin(ang);
  }
  return [R * Math.cos(phi), R * Math.sin(phi), Z];
}

/**
 * Extract clean closed poloidally-winding 3D modular coil contours using Marching Squares
 * on a periodic (theta) x padded-2-period (phi) grid with exact edge-key loop stitching.
 */
function extractModularCoils(
  windingBoundary: VmecBoundaryData,
  nfp: number,
  xm: Float64Array,
  xnNfp: Float64Array,
  coeffs: Float64Array,
  netCurrentG: number,
  coilsPerHalfPeriod: number,
  nSegments: number
): { coils: CoilFilament[]; islandLoopCount: number; fallbackLoopCount: number } {
  const period = TWO_PI / nfp;
  const nT = 64;
  const nZ = 128; // covers [-0.5 period, +1.5 period] -> 2 full periods
  const phiStart = -0.5 * period;
  const dT = TWO_PI / nT;
  const dZ = (2.0 * period) / nZ;

  // Evaluate normalized potential Phi_tilde = (nfp / G) * Phi_tot on (nT x (nZ + 1)) grid
  const invScale = nfp / netCurrentG;
  const grid = new Float64Array(nT * (nZ + 1));
  const M = coeffs.length;

  for (let iz = 0; iz <= nZ; iz++) {
    const ph = phiStart + iz * dZ;
    const secular = ph / period;
    for (let it = 0; it < nT; it++) {
      const th = it * dT;
      let sv = 0.0;
      for (let j = 0; j < M; j++) {
        sv += coeffs[j] * Math.sin(xm[j] * th - xnNfp[j] * ph);
      }
      grid[it * (nZ + 1) + iz] = secular + invScale * sv;
    }
  }

  // Marching squares cell lookup: edges 0=bottom(t0->t1, z0), 1=right(t1, z0->z1), 2=top(t0->t1, z1), 3=left(t0, z0->z1)
  const MS_TABLE: number[][][] = [
    [],
    [[3, 0]],
    [[0, 1]],
    [[3, 1]],
    [[1, 2]],
    [[3, 0], [1, 2]], // saddle
    [[0, 2]],
    [[3, 2]],
    [[2, 3]],
    [[0, 2]],
    [[0, 1], [2, 3]], // saddle
    [[1, 2]],
    [[1, 3]],
    [[0, 1]],
    [[3, 0]],
    [],
  ];

  // Canonical integer edge key for exact topological stitching (theta periodic mod nT)
  const edgeKey = (it: number, iz: number, edge: number): number => {
    const nZ1 = nZ + 1;
    if (edge === 0) {
      // horizontal edge from (it, iz) to ((it+1)%nT, iz) -> vertical-z index iz, theta cell it
      return ((it % nT) * nZ1 + iz) * 2;
    }
    if (edge === 2) {
      return ((it % nT) * nZ1 + (iz + 1)) * 2;
    }
    if (edge === 3) {
      // vertical edge at it, from iz to iz+1
      return ((it % nT) * nZ1 + iz) * 2 + 1;
    }
    // edge === 1: vertical edge at (it+1)%nT, from iz to iz+1
    return (((it + 1) % nT) * nZ1 + iz) * 2 + 1;
  };

  const edgePos = (it: number, iz: number, edge: number, level: number): [number, number] => {
    const it1 = (it + 1) % nT;
    const v00 = grid[it * (nZ + 1) + iz];
    const v10 = grid[it1 * (nZ + 1) + iz];
    const v11 = grid[it1 * (nZ + 1) + (iz + 1)];
    const v01 = grid[it * (nZ + 1) + (iz + 1)];
    const interp = (a: number, b: number): number => {
      const den = b - a;
      if (Math.abs(den) < 1e-14) return 0.5;
      return Math.max(0.0, Math.min(1.0, (level - a) / den));
    };
    if (edge === 0) {
      const u = interp(v00, v10);
      return [(it + u) * dT, phiStart + iz * dZ];
    }
    if (edge === 2) {
      const u = interp(v01, v11);
      return [(it + u) * dT, phiStart + (iz + 1) * dZ];
    }
    if (edge === 3) {
      const u = interp(v00, v01);
      return [it * dT, phiStart + (iz + u) * dZ];
    }
    const u = interp(v10, v11);
    return [(it + 1) * dT, phiStart + (iz + u) * dZ];
  };

  const baseCoils: Float32Array[] = [];
  let islandLoopCount = 0;
  let fallbackLoopCount = 0;

  for (let k = 0; k < coilsPerHalfPeriod; k++) {
    const level = (k + 0.5) / (2 * coilsPerHalfPeriod);
    const adj = new Map<number, number[]>();
    const coords = new Map<number, [number, number]>();

    const addEdge = (a: number, b: number) => {
      let la = adj.get(a);
      if (!la) {
        la = [];
        adj.set(a, la);
      }
      la.push(b);
      let lb = adj.get(b);
      if (!lb) {
        lb = [];
        adj.set(b, lb);
      }
      lb.push(a);
    };

    for (let it = 0; it < nT; it++) {
      const it1 = (it + 1) % nT;
      for (let iz = 0; iz < nZ; iz++) {
        const v00 = grid[it * (nZ + 1) + iz];
        const v10 = grid[it1 * (nZ + 1) + iz];
        const v11 = grid[it1 * (nZ + 1) + (iz + 1)];
        const v01 = grid[it * (nZ + 1) + (iz + 1)];
        const mask =
          (v00 >= level ? 1 : 0) |
          (v10 >= level ? 2 : 0) |
          (v11 >= level ? 4 : 0) |
          (v01 >= level ? 8 : 0);
        if (mask === 0 || mask === 15) continue;

        let segs = MS_TABLE[mask];
        if (mask === 5 || mask === 10) {
          const avg = 0.25 * (v00 + v10 + v11 + v01);
          if ((mask === 5 && avg >= level) || (mask === 10 && avg < level)) {
            segs = mask === 5 ? [[3, 2], [0, 1]] : [[3, 0], [1, 2]];
          }
        }

        for (let s = 0; s < segs.length; s++) {
          const eA = segs[s][0];
          const eB = segs[s][1];
          const kA = edgeKey(it, iz, eA);
          const kB = edgeKey(it, iz, eB);
          if (!coords.has(kA)) {
            const pA = edgePos(it, iz, eA, level);
            coords.set(kA, [((pA[0] % TWO_PI) + TWO_PI) % TWO_PI, pA[1]]);
          }
          if (!coords.has(kB)) {
            const pB = edgePos(it, iz, eB, level);
            coords.set(kB, [((pB[0] % TWO_PI) + TWO_PI) % TWO_PI, pB[1]]);
          }
          addEdge(kA, kB);
        }
      }
    }

    // Walk all connected components into closed loops
    const visited = new Set<number>();
    let bestLoop: Array<[number, number]> | null = null;
    let bestLoopWinding = 0;

    for (const startKey of adj.keys()) {
      if (visited.has(startKey)) continue;
      const loop: Array<[number, number]> = [];
      let curr = startKey;
      let prev = -1;
      let closed = false;

      for (let guard = 0; guard < 10000; guard++) {
        visited.add(curr);
        const pt = coords.get(curr);
        if (pt) loop.push(pt);
        const nbrs = adj.get(curr);
        if (!nbrs || nbrs.length === 0) break;
        let next = -1;
        for (let i = 0; i < nbrs.length; i++) {
          if (nbrs[i] !== prev && !visited.has(nbrs[i])) {
            next = nbrs[i];
            break;
          }
        }
        if (next === -1) {
          if (nbrs.includes(startKey) && loop.length > 3) closed = true;
          break;
        }
        prev = curr;
        curr = next;
      }

      if (!closed || loop.length < 4) continue;
      // Compute poloidal winding number
      let dThetaSum = 0.0;
      for (let i = 0; i < loop.length; i++) {
        const j = (i + 1) % loop.length;
        let dt = loop[j][0] - loop[i][0];
        while (dt > Math.PI) dt -= TWO_PI;
        while (dt < -Math.PI) dt += TWO_PI;
        dThetaSum += dt;
      }
      const winding = Math.round(dThetaSum / TWO_PI);
      if (Math.abs(winding) === 1) {
        if (!bestLoop || loop.length > bestLoop.length) {
          bestLoop = loop;
          bestLoopWinding = winding;
        }
      } else {
        islandLoopCount++;
      }
    }

    if (!bestLoop) {
      fallbackLoopCount++;
      // Fallback: constant-phi poloidal circle at level * period
      const fallbackPts = new Float32Array(nSegments * 3);
      const ph = level * period;
      for (let s = 0; s < nSegments; s++) {
        const th = (TWO_PI * s) / nSegments;
        const [x, y, z] = evalWindingPoint(windingBoundary.modes, nfp, th, ph);
        fallbackPts[s * 3] = x;
        fallbackPts[s * 3 + 1] = y;
        fallbackPts[s * 3 + 2] = z;
      }
      baseCoils.push(fallbackPts);
      continue;
    }

    // Ensure positive poloidal orientation (Delta theta = +2*pi) matching K = +(G/2pi) r_theta
    if (bestLoopWinding < 0) {
      bestLoop.reverse();
    }

    // Map loop vertices to 3D and resample uniformly by 3D arc length to nSegments points
    const nRaw = bestLoop.length;
    const raw3d = new Float64Array(nRaw * 3);
    for (let i = 0; i < nRaw; i++) {
      const [x, y, z] = evalWindingPoint(windingBoundary.modes, nfp, bestLoop[i][0], bestLoop[i][1]);
      raw3d[i * 3] = x;
      raw3d[i * 3 + 1] = y;
      raw3d[i * 3 + 2] = z;
    }

    const cumLen = new Float64Array(nRaw + 1);
    for (let i = 0; i < nRaw; i++) {
      const j = (i + 1) % nRaw;
      const dx = raw3d[j * 3] - raw3d[i * 3];
      const dy = raw3d[j * 3 + 1] - raw3d[i * 3 + 1];
      const dz = raw3d[j * 3 + 2] - raw3d[i * 3 + 2];
      cumLen[i + 1] = cumLen[i] + Math.hypot(dx, dy, dz);
    }
    const totalLen = cumLen[nRaw];
    const resampled = new Float32Array(nSegments * 3);
    let rawIdx = 0;
    for (let s = 0; s < nSegments; s++) {
      const targetS = (totalLen * s) / nSegments;
      while (rawIdx < nRaw - 1 && cumLen[rawIdx + 1] < targetS) rawIdx++;
      const segLen = cumLen[rawIdx + 1] - cumLen[rawIdx];
      const u = segLen > 1e-12 ? (targetS - cumLen[rawIdx]) / segLen : 0.0;
      const nextIdx = (rawIdx + 1) % nRaw;
      resampled[s * 3] = raw3d[rawIdx * 3] + u * (raw3d[nextIdx * 3] - raw3d[rawIdx * 3]);
      resampled[s * 3 + 1] = raw3d[rawIdx * 3 + 1] + u * (raw3d[nextIdx * 3 + 1] - raw3d[rawIdx * 3 + 1]);
      resampled[s * 3 + 2] = raw3d[rawIdx * 3 + 2] + u * (raw3d[nextIdx * 3 + 2] - raw3d[rawIdx * 3 + 2]);
    }
    baseCoils.push(resampled);
  }

  // Expand half-period base coils via stellarator symmetry + nfp toroidal rotations
  const coilCurrentA = netCurrentG / (2 * nfp * coilsPerHalfPeriod);
  const coils: CoilFilament[] = [];
  let globalIdx = 0;

  const computeLength = (pts: Float32Array): number => {
    const n = pts.length / 3;
    let len = 0.0;
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      len += Math.hypot(
        pts[j * 3] - pts[i * 3],
        pts[j * 3 + 1] - pts[i * 3 + 1],
        pts[j * 3 + 2] - pts[i * 3 + 2]
      );
    }
    return len;
  };

  // Period-0 coils: first half-period (k = 0..coilsPerHalfPeriod-1) + stellarator-symmetric second half
  const period0Coils: Array<{ pts: Float32Array; baseIndex: number; mirrored: boolean }> = [];
  for (let k = 0; k < coilsPerHalfPeriod; k++) {
    period0Coils.push({ pts: baseCoils[k], baseIndex: k, mirrored: false });
  }
  const cosP1 = Math.cos(period);
  const sinP1 = Math.sin(period);
  for (let k = coilsPerHalfPeriod - 1; k >= 0; k--) {
    const src = baseCoils[k];
    const n = src.length / 3;
    const dst = new Float32Array(src.length);
    // Stellarator mirror (x, -y, -z) reversed for identical poloidal current sense, then rotated by +period
    for (let i = 0; i < n; i++) {
      const srcIdx = n - 1 - i;
      const mx = src[srcIdx * 3];
      const my = -src[srcIdx * 3 + 1];
      const mz = -src[srcIdx * 3 + 2];
      dst[i * 3] = cosP1 * mx - sinP1 * my;
      dst[i * 3 + 1] = sinP1 * mx + cosP1 * my;
      dst[i * 3 + 2] = mz;
    }
    period0Coils.push({ pts: dst, baseIndex: k, mirrored: true });
  }

  for (let p = 0; p < nfp; p++) {
    const ang = p * period;
    const cp = Math.cos(ang);
    const sp = Math.sin(ang);
    for (const item of period0Coils) {
      const src = item.pts;
      const n = src.length / 3;
      const pts = new Float32Array(src.length);
      for (let i = 0; i < n; i++) {
        const x = src[i * 3];
        const y = src[i * 3 + 1];
        pts[i * 3] = cp * x - sp * y;
        pts[i * 3 + 1] = sp * x + cp * y;
        pts[i * 3 + 2] = src[i * 3 + 2];
      }
      coils.push({
        index: globalIdx++,
        baseIndex: item.baseIndex,
        period: p,
        mirrored: item.mirrored,
        currentA: coilCurrentA,
        lengthM: computeLength(pts),
        points: pts,
      });
    }
  }

  return { coils, islandLoopCount, fallbackLoopCount };
}

/** Evaluate discrete Biot-Savart magnetic field of all modular coils on one period of plasma. */
function evaluateDiscreteCoilsOnPlasma(
  coils: CoilFilament[],
  plasmaGamma: Float64Array,
  plasmaUnitNormal: Float64Array,
  plasmaAreaElement: Float64Array
): {
  meanAbsBnOverB: number;
  rmsBnOverB: number;
  maxAbsBnOverB: number;
  meanBMag: number;
  bnOverBGrid: Float32Array;
  minCoilPlasmaDist: number;
} {
  const nP = plasmaAreaElement.length;
  const nCoils = coils.length;

  // Precompute segment midpoints and dl vectors for all coils
  const segCountPerCoil = coils[0].points.length / 3;
  const totalSegs = nCoils * segCountPerCoil;
  const midX = new Float64Array(totalSegs);
  const midY = new Float64Array(totalSegs);
  const midZ = new Float64Array(totalSegs);
  const idlX = new Float64Array(totalSegs);
  const idlY = new Float64Array(totalSegs);
  const idlZ = new Float64Array(totalSegs);

  let sPtr = 0;
  for (let c = 0; c < nCoils; c++) {
    const pts = coils[c].points;
    const pref = MU0_OVER_4PI * coils[c].currentA;
    for (let i = 0; i < segCountPerCoil; i++) {
      const j = (i + 1) % segCountPerCoil;
      const x0 = pts[i * 3];
      const y0 = pts[i * 3 + 1];
      const z0 = pts[i * 3 + 2];
      const x1 = pts[j * 3];
      const y1 = pts[j * 3 + 1];
      const z1 = pts[j * 3 + 2];
      midX[sPtr] = 0.5 * (x0 + x1);
      midY[sPtr] = 0.5 * (y0 + y1);
      midZ[sPtr] = 0.5 * (z0 + z1);
      idlX[sPtr] = pref * (x1 - x0);
      idlY[sPtr] = pref * (y1 - y0);
      idlZ[sPtr] = pref * (z1 - z0);
      sPtr++;
    }
  }

  const bnArr = new Float64Array(nP);
  const bMagArr = new Float64Array(nP);
  let minDist2 = Number.POSITIVE_INFINITY;
  let sumArea = 0.0;
  let sumB = 0.0;

  for (let p = 0; p < nP; p++) {
    const p3 = p * 3;
    const px = plasmaGamma[p3];
    const py = plasmaGamma[p3 + 1];
    const pz = plasmaGamma[p3 + 2];
    const nx = plasmaUnitNormal[p3];
    const ny = plasmaUnitNormal[p3 + 1];
    const nz = plasmaUnitNormal[p3 + 2];

    let bx = 0.0;
    let by = 0.0;
    let bz = 0.0;
    for (let s = 0; s < totalSegs; s++) {
      const dx = px - midX[s];
      const dy = py - midY[s];
      const dz = pz - midZ[s];
      const r2 = dx * dx + dy * dy + dz * dz;
      if (r2 < minDist2) minDist2 = r2;
      const invR3 = 1.0 / (r2 * Math.sqrt(r2));
      const lx = idlX[s];
      const ly = idlY[s];
      const lz = idlZ[s];
      bx += (ly * dz - lz * dy) * invR3;
      by += (lz * dx - lx * dz) * invR3;
      bz += (lx * dy - ly * dx) * invR3;
    }

    const bn = bx * nx + by * ny + bz * nz;
    const bm = Math.hypot(bx, by, bz);
    bnArr[p] = bn;
    bMagArr[p] = bm;
    const area = plasmaAreaElement[p];
    sumArea += area;
    sumB += area * bm;
  }

  const meanBMag = sumB / Math.max(sumArea, 1e-18);
  let sumAbsBn = 0.0;
  let sumBn2 = 0.0;
  let maxAbsBn = 0.0;
  const bnOverBGrid = new Float32Array(nP);
  for (let p = 0; p < nP; p++) {
    const area = plasmaAreaElement[p];
    const absBn = Math.abs(bnArr[p]);
    sumAbsBn += area * absBn;
    sumBn2 += area * bnArr[p] * bnArr[p];
    if (absBn > maxAbsBn) maxAbsBn = absBn;
    bnOverBGrid[p] = bnArr[p] / Math.max(meanBMag, 1e-12);
  }

  return {
    meanAbsBnOverB: sumAbsBn / (sumArea * Math.max(meanBMag, 1e-12)),
    rmsBnOverB: Math.sqrt(sumBn2 / sumArea) / Math.max(meanBMag, 1e-12),
    maxAbsBnOverB: maxAbsBn / Math.max(meanBMag, 1e-12),
    meanBMag,
    bnOverBGrid,
    minCoilPlasmaDist: Math.sqrt(minDist2),
  };
}

function computeMinCoilCoilDistance(coils: CoilFilament[]): number {
  let minD2 = Number.POSITIVE_INFINITY;
  for (let i = 0; i < coils.length; i++) {
    const pi = coils[i].points;
    const ni = pi.length / 3;
    for (let j = i + 1; j < coils.length; j++) {
      const pj = coils[j].points;
      const nj = pj.length / 3;
      for (let a = 0; a < ni; a++) {
        const ax = pi[a * 3];
        const ay = pi[a * 3 + 1];
        const az = pi[a * 3 + 2];
        for (let b = 0; b < nj; b++) {
          const dx = ax - pj[b * 3];
          const dy = ay - pj[b * 3 + 1];
          const dz = az - pj[b * 3 + 2];
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < minD2) minD2 = d2;
        }
      }
    }
  }
  return Number.isFinite(minD2) ? Math.sqrt(minD2) : 0.0;
}

/** Compute peak discrete Menger curvature [1/m] across base modular coil filaments. */
function computeMaxCoilCurvature(coils: CoilFilament[], coilsPerHalfPeriod: number): number {
  const nCheck = Math.min(coils.length, Math.max(1, coilsPerHalfPeriod));
  let maxK = 0.0;
  for (let c = 0; c < nCheck; c++) {
    const pts = coils[c].points;
    const n = pts.length / 3;
    if (n < 3) continue;
    for (let i = 0; i < n; i++) {
      const prev = (i - 1 + n) % n;
      const next = (i + 1) % n;
      const e1x = pts[i * 3] - pts[prev * 3];
      const e1y = pts[i * 3 + 1] - pts[prev * 3 + 1];
      const e1z = pts[i * 3 + 2] - pts[prev * 3 + 2];
      const e2x = pts[next * 3] - pts[i * 3];
      const e2y = pts[next * 3 + 1] - pts[i * 3 + 1];
      const e2z = pts[next * 3 + 2] - pts[i * 3 + 2];
      const e3x = pts[next * 3] - pts[prev * 3];
      const e3y = pts[next * 3 + 1] - pts[prev * 3 + 1];
      const e3z = pts[next * 3 + 2] - pts[prev * 3 + 2];
      const l1 = Math.hypot(e1x, e1y, e1z);
      const l2 = Math.hypot(e2x, e2y, e2z);
      const l3 = Math.hypot(e3x, e3y, e3z);
      const denom = l1 * l2 * l3;
      if (denom <= 1e-14) continue;
      const cx = e1y * e2z - e1z * e2y;
      const cy = e1z * e2x - e1x * e2z;
      const cz = e1x * e2y - e1y * e2x;
      const k = (2.0 * Math.hypot(cx, cy, cz)) / denom;
      if (Number.isFinite(k) && k > maxK) maxK = k;
    }
  }
  return maxK;
}

/**
 * Solve the REGCOIL winding-surface current-potential least-squares problem and extract
 * clean closed 3D modular coils with Biot-Savart normal-field verification.
 */
export function solveRegcoilCoils(input: CoilSolveInput): CoilSolveResult {
  const t0 = performance.now();
  const nfp = Math.max(1, Math.round(input.nfp));
  const coilsPerHalfPeriod = Math.max(1, Math.min(10, Math.round(input.coilsPerHalfPeriod)));
  const B0 = input.B0 ?? 1.0;
  const mpolPhi = input.mpolPhi ?? 4;
  const ntorPhi = input.ntorPhi ?? 4;
  const nSegments = input.nSegments ?? 64;
  const lambda = Math.max(0.0, input.lambda);

  const empty = (reason: string): CoilSolveResult => ({
    status: "infeasible",
    reason,
    nfp,
    coilsPerHalfPeriod,
    totalCoils: 0,
    coilDistance: input.coilDistance,
    lambda,
    netPoloidalCurrentA: 0,
    coilCurrentA: 0,
    baselineBnOverB: Number.NaN,
    sheetBnOverB: Number.NaN,
    coilBnOverB: Number.NaN,
    coilBnOverBRms: Number.NaN,
    coilBnOverBMax: Number.NaN,
    fB: Number.NaN,
    fK: Number.NaN,
    minCoilPlasmaDistance: Number.NaN,
    minCoilCoilDistance: Number.NaN,
    maxCurvature: Number.NaN,
    meanCoilLength: Number.NaN,
    excludedPlasmaCurrent: Math.abs(input.I2 ?? 0.0) > 1e-10,
    excludedPlasmaPressure: Math.abs(input.p2 ?? 0.0) > 1e-10,
    islandLoopCount: 0,
    fallbackLoopCount: 0,
    warnings: [],
    numPotentialModes: 0,
    runtimeMs: performance.now() - t0,
    windingBoundary: input.plasmaBoundary,
    coils: [],
    plasmaBnOverB: new Float32Array(0),
    plasmaGridNTheta: 0,
    plasmaGridNPhiPerPeriod: 0,
  });

  const opRes = assembleOperators(
    input.plasmaBoundary,
    nfp,
    input.coilDistance,
    B0,
    mpolPhi,
    ntorPhi,
    input.axisG0,
    input.B0Vals
  );
  if (!opRes.ok) return empty(opRes.reason);
  const ops = opRes.ops;
  const M = ops.M;

  // Solve (HB + lambda * HK) c = -(gB + lambda * gK) via dense Cholesky
  const H = new Float64Array(M * M);
  const rhs = new Float64Array(M);
  for (let i = 0; i < M * M; i++) {
    H[i] = ops.HB[i] + lambda * ops.HK[i];
  }
  for (let i = 0; i < M; i++) {
    rhs[i] = -(ops.gB[i] + lambda * ops.gK[i]);
  }
  const coeffs = solveCholeskySPD(H, rhs, M);
  if (!coeffs) {
    return empty("Current-potential linear system became ill-conditioned. Increase regularization lambda.");
  }

  // Evaluate continuous sheet f_B, f_K, and < |B.n| > / < |B| >
  const nP = ops.nThetaP * ops.nPhiP;
  let fB = 0.0;
  let sumAbsBnArea = 0.0;
  for (let p = 0; p < nP; p++) {
    const pRow = p * M;
    let bnW = ops.b[p];
    for (let j = 0; j < M; j++) bnW += ops.A[pRow + j] * coeffs[j];
    fB += bnW * bnW;
    // bnW = sqrt(dA) * B.n -> |B.n| * dA = |bnW| * sqrt(dA)
    sumAbsBnArea += Math.abs(bnW) * ops.plasmaWeights[p];
  }
  let fK = ops.fK0;
  for (let i = 0; i < M; i++) {
    fK += 2.0 * ops.gK[i] * coeffs[i];
    const iRow = i * M;
    for (let j = 0; j < M; j++) {
      fK += coeffs[i] * ops.HK[iRow + j] * coeffs[j];
    }
  }
  fK = Math.max(0.0, fK);

  // Extract clean closed 3D modular coil filaments
  const { coils, islandLoopCount, fallbackLoopCount } = extractModularCoils(
    ops.windingBoundary,
    nfp,
    ops.xm,
    ops.xnNfp,
    coeffs,
    ops.netCurrentG,
    coilsPerHalfPeriod,
    nSegments
  );

  // Evaluate discrete coil Biot-Savart on the plasma surface
  const bs = evaluateDiscreteCoilsOnPlasma(
    coils,
    ops.plasmaGamma,
    ops.plasmaUnitNormal,
    ops.plasmaAreaElement
  );
  const sheetBnOverB = sumAbsBnArea / (ops.plasmaAreaSum * Math.max(bs.meanBMag, 1e-12));

  // Evaluate cached baseline (c = 0) unshaped planar coils for before/after comparison
  let baselineBnOverB = ops.baselineCache.get(coilsPerHalfPeriod);
  if (baselineBnOverB === undefined) {
    const zeroCoeffs = new Float64Array(M);
    const { coils: baseCoils } = extractModularCoils(
      ops.windingBoundary,
      nfp,
      ops.xm,
      ops.xnNfp,
      zeroCoeffs,
      ops.netCurrentG,
      coilsPerHalfPeriod,
      nSegments
    );
    const baseBs = evaluateDiscreteCoilsOnPlasma(
      baseCoils,
      ops.plasmaGamma,
      ops.plasmaUnitNormal,
      ops.plasmaAreaElement
    );
    baselineBnOverB = baseBs.meanAbsBnOverB;
    ops.baselineCache.set(coilsPerHalfPeriod, baselineBnOverB);
  }

  let meanLen = 0.0;
  for (let i = 0; i < coils.length; i++) meanLen += coils[i].lengthM;
  meanLen /= Math.max(1, coils.length);

  const minCoilCoilDistance = computeMinCoilCoilDistance(coils);
  const maxCurvature = computeMaxCoilCurvature(coils, coilsPerHalfPeriod);
  const warnings: string[] = [];
  if (bs.meanAbsBnOverB > 0.05) {
    warnings.push(
      `Discrete normal-field error ${(100 * bs.meanAbsBnOverB).toFixed(2)}% exceeds 5% target.`
    );
  }
  if (minCoilCoilDistance < MIN_COIL_GAP_M) {
    warnings.push(
      `Minimum coil-to-coil gap ${(1000 * minCoilCoilDistance).toFixed(1)} mm is below 50 mm.`
    );
  }
  if (bs.minCoilPlasmaDist < MIN_COIL_GAP_M) {
    warnings.push(
      `Minimum coil-to-plasma gap ${(1000 * bs.minCoilPlasmaDist).toFixed(1)} mm is below 50 mm.`
    );
  }
  if (maxCurvature > 15.0) {
    warnings.push(
      `Peak coil curvature ${maxCurvature.toFixed(1)} /m indicates tight bends or kinks (> 15 /m). Increase smoothness lambda or adjust coil distance.`
    );
  }
  if (islandLoopCount > 0) {
    warnings.push(
      `${islandLoopCount} closed island loop(s) were discarded during contour extraction (increase lambda for smoother coils).`
    );
  }
  if (fallbackLoopCount > 0) {
    warnings.push(
      `${fallbackLoopCount} modular coil(s) fell back to planar poloidal cuts because no single-winding contour existed at those levels.`
    );
  }

  return {
    status: "ok",
    nfp,
    coilsPerHalfPeriod,
    totalCoils: coils.length,
    coilDistance: input.coilDistance,
    lambda,
    netPoloidalCurrentA: ops.netCurrentG,
    coilCurrentA: coils[0]?.currentA ?? 0,
    baselineBnOverB,
    sheetBnOverB,
    coilBnOverB: bs.meanAbsBnOverB,
    coilBnOverBRms: bs.rmsBnOverB,
    coilBnOverBMax: bs.maxAbsBnOverB,
    fB,
    fK,
    minCoilPlasmaDistance: bs.minCoilPlasmaDist,
    minCoilCoilDistance,
    maxCurvature,
    meanCoilLength: meanLen,
    excludedPlasmaCurrent: Math.abs(input.I2 ?? 0.0) > 1e-10,
    excludedPlasmaPressure: Math.abs(input.p2 ?? 0.0) > 1e-10,
    islandLoopCount,
    fallbackLoopCount,
    warnings,
    numPotentialModes: M,
    runtimeMs: performance.now() - t0,
    windingBoundary: ops.windingBoundary,
    coils,
    plasmaBnOverB: bs.bnOverBGrid,
    plasmaGridNTheta: ops.nThetaP,
    plasmaGridNPhiPerPeriod: ops.nPhiP,
  };
}

/** Export closed modular coils in standard MAKEGRID / REGCOIL / ESSOS coils.* filament format. */
export function formatMakegridCoilsFile(result: CoilSolveResult, label: string): string {
  const lines: string[] = [
    `periods ${result.nfp}`,
    `begin filament`,
    `mirror NIL`,
  ];
  const fmt = (v: number): string => (v >= 0 ? " " : "") + v.toExponential(8);
  for (const coil of result.coils) {
    const pts = coil.points;
    const n = pts.length / 3;
    const currStr = fmt(coil.currentA);
    for (let i = 0; i < n; i++) {
      lines.push(`${fmt(pts[i * 3])} ${fmt(pts[i * 3 + 1])} ${fmt(pts[i * 3 + 2])} ${currStr}`);
    }
    // Closing vertex with 0.0 current marks end of filament
    lines.push(
      `${fmt(pts[0])} ${fmt(pts[1])} ${fmt(pts[2])}  0.00000000e+00 ${coil.index + 1} ${label}_coil_${coil.index + 1}`
    );
  }
  lines.push("end");
  return lines.join("\n") + "\n";
}
