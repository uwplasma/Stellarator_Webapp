/**
 * VMEC cylindrical Fourier boundary fitting, exact surface evaluation, 3D mesh construction,
 * and VMEC input.* namelist formatting in pure TypeScript (Float64).
 */

import type { BoozerHeatmap, FluxSurfaceMesh, NearAxisResult } from "./nearAxisMath";
import type { NearAxisQiResult } from "./nearAxisQi";

export interface VmecBoundaryData {
  r: number;
  mpol: number;
  ntor: number;
  lasym: boolean;
  phiedge: number;
  curtor: number;
  pressure_axis: number;
  raxis_cc: number[];
  zaxis_cs: number[];
  max_R_error?: number;
  max_Z_error?: number;
  /** Compact modes: [m, n, rbc, zbs] for stellarator-symmetric or [m, n, rbc, zbs, rbs, zbc]. */
  modes: number[][];
}

export interface EvaluatedSurfaceGrid {
  nfp: number;
  nTheta: number;
  nPhi: number;
  fullTorus: boolean;
  theta: Float64Array;
  phi: Float64Array;
  /** Flat (nPoints * 3) Cartesian positions. */
  gamma: Float64Array;
  /** Flat (nPoints * 3) d r / d theta. */
  rTheta: Float64Array;
  /** Flat (nPoints * 3) d r / d phi. */
  rPhi: Float64Array;
  /** Flat (nPoints * 3) outward unit normal. */
  unitNormal: Float64Array;
  /** Flat (nPoints) area element |r_theta x r_phi|. */
  areaElement: Float64Array;
  /** Outward sign (+1 or -1) applied so unitNormal points away from the magnetic axis. */
  normalSign: number;
  meanMajorRadius: number;
  meanMinorRadius: number;
}

const TWO_PI = 2.0 * Math.PI;
const MU0 = 4.0e-7 * Math.PI;

/**
 * Evaluate a VMEC Fourier boundary on a uniform (theta, phi) grid with analytic derivatives
 * and outward unit normals.
 */
export function evaluateVmecSurface(
  boundary: VmecBoundaryData,
  nfp: number,
  nTheta: number,
  nPhiPerPeriod: number,
  fullTorus = false
): EvaluatedSurfaceGrid {
  const nPhi = fullTorus ? nPhiPerPeriod * nfp : nPhiPerPeriod;
  const nPts = nTheta * nPhi;
  const theta = new Float64Array(nTheta);
  const phi = new Float64Array(nPhi);
  const phiSpan = fullTorus ? TWO_PI : TWO_PI / nfp;

  for (let it = 0; it < nTheta; it++) theta[it] = (TWO_PI * it) / nTheta;
  for (let ip = 0; ip < nPhi; ip++) phi[ip] = (phiSpan * ip) / nPhi;

  const gamma = new Float64Array(nPts * 3);
  const rTheta = new Float64Array(nPts * 3);
  const rPhi = new Float64Array(nPts * 3);
  const unitNormal = new Float64Array(nPts * 3);
  const areaElement = new Float64Array(nPts);

  const modes = boundary.modes;
  const nModes = modes.length;
  const mArr = new Float64Array(nModes);
  const nNfpArr = new Float64Array(nModes);
  const rbcArr = new Float64Array(nModes);
  const zbsArr = new Float64Array(nModes);
  const rbsArr = new Float64Array(nModes);
  const zbcArr = new Float64Array(nModes);
  let hasAsym = false;

  for (let k = 0; k < nModes; k++) {
    const row = modes[k];
    mArr[k] = row[0];
    nNfpArr[k] = row[1] * nfp;
    rbcArr[k] = row[2];
    zbsArr[k] = row[3];
    if (row.length >= 6 && (row[4] !== 0 || row[5] !== 0)) {
      rbsArr[k] = row[4];
      zbcArr[k] = row[5];
      hasAsym = true;
    }
  }

  // Axis center at each phi for outward normal orientation check
  const axR = new Float64Array(nPhi);
  const axZ = new Float64Array(nPhi);
  for (let ip = 0; ip < nPhi; ip++) {
    const p = phi[ip];
    let r0 = 0.0;
    let z0 = 0.0;
    for (let k = 0; k < boundary.raxis_cc.length; k++) {
      r0 += boundary.raxis_cc[k] * Math.cos(k * nfp * p);
    }
    for (let k = 0; k < boundary.zaxis_cs.length; k++) {
      z0 += -boundary.zaxis_cs[k] * Math.sin(k * nfp * p);
    }
    axR[ip] = r0;
    axZ[ip] = z0;
  }

  let orientSum = 0.0;
  let r0Sum = 0.0;
  let minorSum = 0.0;

  for (let ip = 0; ip < nPhi; ip++) {
    const p = phi[ip];
    const cosP = Math.cos(p);
    const sinP = Math.sin(p);
    const axX = axR[ip] * cosP;
    const axY = axR[ip] * sinP;
    const axZp = axZ[ip];
    r0Sum += axR[ip];

    for (let it = 0; it < nTheta; it++) {
      const t = theta[it];
      let R = 0.0;
      let dRdT = 0.0;
      let dRdP = 0.0;
      let Z = 0.0;
      let dZdT = 0.0;
      let dZdP = 0.0;

      for (let k = 0; k < nModes; k++) {
        const m = mArr[k];
        const nn = nNfpArr[k];
        const ang = m * t - nn * p;
        const c = Math.cos(ang);
        const s = Math.sin(ang);
        const rbc = rbcArr[k];
        const zbs = zbsArr[k];

        R += rbc * c;
        dRdT += -rbc * m * s;
        dRdP += rbc * nn * s;

        Z += zbs * s;
        dZdT += zbs * m * c;
        dZdP += -zbs * nn * c;

        if (hasAsym) {
          const rbs = rbsArr[k];
          const zbc = zbcArr[k];
          R += rbs * s;
          dRdT += rbs * m * c;
          dRdP += -rbs * nn * c;
          Z += zbc * c;
          dZdT += -zbc * m * s;
          dZdP += zbc * nn * s;
        }
      }

      const idx = ip * nTheta + it;
      const idx3 = idx * 3;
      const x = R * cosP;
      const y = R * sinP;
      gamma[idx3] = x;
      gamma[idx3 + 1] = y;
      gamma[idx3 + 2] = Z;

      const rtX = dRdT * cosP;
      const rtY = dRdT * sinP;
      const rtZ = dZdT;
      rTheta[idx3] = rtX;
      rTheta[idx3 + 1] = rtY;
      rTheta[idx3 + 2] = rtZ;

      const rpX = dRdP * cosP - R * sinP;
      const rpY = dRdP * sinP + R * cosP;
      const rpZ = dZdP;
      rPhi[idx3] = rpX;
      rPhi[idx3 + 1] = rpY;
      rPhi[idx3 + 2] = rpZ;

      // Cross product r_theta x r_phi
      const nx = rtY * rpZ - rtZ * rpY;
      const ny = rtZ * rpX - rtX * rpZ;
      const nz = rtX * rpY - rtY * rpX;
      const norm = Math.hypot(nx, ny, nz);
      areaElement[idx] = norm;
      const invNorm = norm > 1e-14 ? 1.0 / norm : 0.0;
      unitNormal[idx3] = nx * invNorm;
      unitNormal[idx3 + 1] = ny * invNorm;
      unitNormal[idx3 + 2] = nz * invNorm;

      const dx = x - axX;
      const dy = y - axY;
      const dz = Z - axZp;
      orientSum += dx * unitNormal[idx3] + dy * unitNormal[idx3 + 1] + dz * unitNormal[idx3 + 2];
      minorSum += Math.hypot(dx, dy, dz);
    }
  }

  const normalSign = orientSum >= 0 ? 1 : -1;
  if (normalSign < 0) {
    for (let i = 0; i < unitNormal.length; i++) unitNormal[i] = -unitNormal[i];
  }

  return {
    nfp,
    nTheta,
    nPhi,
    fullTorus,
    theta,
    phi,
    gamma,
    rTheta,
    rPhi,
    unitNormal,
    areaElement,
    normalSign,
    meanMajorRadius: r0Sum / nPhi,
    meanMinorRadius: minorSum / nPts,
  };
}

/**
 * Build a 3D FluxSurfaceMesh from a VMEC Fourier boundary (preserving exact r2/r3 or QI shaping).
 * Optionally colors the mesh from a precomputed 2D Boozer |B| heatmap or 1/R fallback.
 */
export function buildVmecFluxSurfaceMesh(
  boundary: VmecBoundaryData,
  nfp: number,
  boozerB?: BoozerHeatmap | null,
  nPhiPerPeriod = 48,
  nTheta = 36
): FluxSurfaceMesh {
  const grid = evaluateVmecSurface(boundary, nfp, nTheta, nPhiPerPeriod, true);
  const nPhiTotal = grid.nPhi;
  const nPts = nPhiTotal * nTheta;
  const positions = new Float32Array(nPts * 3);
  const bMag = new Float32Array(nPts);

  for (let i = 0; i < nPts * 3; i++) {
    positions[i] = grid.gamma[i];
  }

  let bMin = Number.POSITIVE_INFINITY;
  let bMax = Number.NEGATIVE_INFINITY;
  if (boozerB && boozerB.values.length === boozerB.nPhi * boozerB.nTheta) {
    for (let ip = 0; ip < nPhiTotal; ip++) {
      const pPeriod = ((ip % nPhiPerPeriod) / nPhiPerPeriod) * boozerB.nPhi;
      const ip0 = Math.floor(pPeriod) % boozerB.nPhi;
      const ip1 = (ip0 + 1) % boozerB.nPhi;
      const fp = pPeriod - Math.floor(pPeriod);
      for (let it = 0; it < nTheta; it++) {
        const tIdx = (it / nTheta) * boozerB.nTheta;
        const it0 = Math.floor(tIdx) % boozerB.nTheta;
        const it1 = (it0 + 1) % boozerB.nTheta;
        const ft = tIdx - Math.floor(tIdx);
        const v00 = boozerB.values[it0 * boozerB.nPhi + ip0];
        const v10 = boozerB.values[it0 * boozerB.nPhi + ip1];
        const v01 = boozerB.values[it1 * boozerB.nPhi + ip0];
        const v11 = boozerB.values[it1 * boozerB.nPhi + ip1];
        const v = (1 - fp) * (1 - ft) * v00 + fp * (1 - ft) * v10 + (1 - fp) * ft * v01 + fp * ft * v11;
        const idx = ip * nTheta + it;
        bMag[idx] = v;
        if (v < bMin) bMin = v;
        if (v > bMax) bMax = v;
      }
    }
  } else {
    for (let i = 0; i < nPts; i++) {
      const R = Math.hypot(positions[i * 3], positions[i * 3 + 1]);
      const v = 1.0 / Math.max(0.1, R);
      bMag[i] = v;
      if (v < bMin) bMin = v;
      if (v > bMax) bMax = v;
    }
  }

  const axisPositions = new Float32Array((nPhiTotal + 1) * 3);
  for (let ip = 0; ip < nPhiTotal; ip++) {
    const p = (TWO_PI * ip) / nPhiTotal;
    let r0 = 0.0;
    let z0 = 0.0;
    for (let k = 0; k < boundary.raxis_cc.length; k++) {
      r0 += boundary.raxis_cc[k] * Math.cos(k * nfp * p);
    }
    for (let k = 0; k < boundary.zaxis_cs.length; k++) {
      z0 += -boundary.zaxis_cs[k] * Math.sin(k * nfp * p);
    }
    axisPositions[ip * 3] = r0 * Math.cos(p);
    axisPositions[ip * 3 + 1] = r0 * Math.sin(p);
    axisPositions[ip * 3 + 2] = z0;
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
    { idx: Math.floor(nPhiPerPeriod / 4), label: "phi = pi / (2 nfp)" },
    { idx: Math.floor(nPhiPerPeriod / 2), label: "phi = pi / nfp" },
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
    const p = (TWO_PI * idx) / nPhiTotal;
    return {
      phiLabel: label,
      phi: p,
      R,
      Z,
      R0: Math.hypot(axisPositions[idx * 3], axisPositions[idx * 3 + 1]),
      Z0: axisPositions[idx * 3 + 2],
    };
  });

  return {
    positions,
    bMag,
    indices,
    nPhiTotal,
    nTheta,
    rEval: boundary.r,
    bMin,
    bMax,
    axisPositions,
    crossSections,
  };
}

/**
 * Convert a live 1st-order TS near-axis solution (QS or smooth QI) at radius rEval
 * into a uniform-cylindrical VMEC Fourier boundary via Newton angle inversion + 2D DFT.
 */
export function fitVmecBoundaryFromNearAxis(
  sol: NearAxisResult | NearAxisQiResult,
  rEval: number,
  options?: {
    rc?: number[];
    zs?: number[];
    B0?: number;
    I2?: number;
    p2?: number;
    mpol?: number;
    ntor?: number;
    nTheta?: number;
    nPhi?: number;
  }
): VmecBoundaryData {
  const nfp = sol.nfp;
  const period = TWO_PI / nfp;
  const mpol = options?.mpol ?? 6;
  const ntor = options?.ntor ?? 10;
  const nTheta = options?.nTheta ?? 32;
  const nPhi = options?.nPhi ?? 32;
  const B0 = options?.B0 ?? 1.0;
  const I2 = options?.I2 ?? 0.0;
  const p2 = options?.p2 ?? 0.0;

  const isQi = "mode" in sol && sol.mode === "qi";
  const qiSol = isQi ? (sol as NearAxisQiResult) : null;
  const nSrc = sol.nphi;

  // Periodic cubic-linear interpolator on sol.phi
  const samplePeriodic = (arr: Float64Array, phiQuery: number): number => {
    let q = phiQuery % period;
    if (q < 0) q += period;
    // Shift relative to sol.phi[0]
    const rel = ((q - sol.phi[0]) % period + period) % period;
    const u = (rel / period) * nSrc;
    const i0 = Math.floor(u) % nSrc;
    const i1 = (i0 + 1) % nSrc;
    const t = u - Math.floor(u);
    return arr[i0] * (1.0 - t) + arr[i1] * t;
  };

  // Sample unwrapped varphi for QI (varphi increases by period across one period)
  const sampleVarphi = (phiQuery: number): number => {
    if (!qiSol) return phiQuery;
    let q = phiQuery % period;
    if (q < 0) q += period;
    const rel = ((q - sol.phi[0]) % period + period) % period;
    const u = (rel / period) * nSrc;
    const i0 = Math.floor(u) % nSrc;
    const i1 = (i0 + 1) % nSrc;
    const t = u - Math.floor(u);
    const v0 = qiSol.varphi[i0];
    let v1 = qiSol.varphi[i1];
    if (i1 < i0) v1 += period;
    return v0 * (1.0 - t) + v1 * t;
  };

  const evalCylPoint = (phi0: number, theta: number): { R: number; Z: number; phiCyl: number } => {
    const R0 = samplePeriodic(sol.R0, phi0);
    const Z0 = samplePeriodic(sol.Z0, phi0);
    const nR = samplePeriodic(sol.normalR, phi0);
    const nP = samplePeriodic(sol.normalPhi, phi0);
    const nZ = samplePeriodic(sol.normalZ, phi0);
    const bR = samplePeriodic(sol.binormalR, phi0);
    const bP = samplePeriodic(sol.binormalPhi, phi0);
    const bZ = samplePeriodic(sol.binormalZ, phi0);

    let X: number;
    let Y: number;
    if (qiSol) {
      const vp = sampleVarphi(phi0);
      const helical = theta - (qiSol.iota - qiSol.iotaN) * vp;
      const c = Math.cos(helical);
      const s = Math.sin(helical);
      X = rEval * (samplePeriodic(qiSol.X1c, phi0) * c + samplePeriodic(qiSol.X1s, phi0) * s);
      Y = rEval * (samplePeriodic(qiSol.Y1c, phi0) * c + samplePeriodic(qiSol.Y1s, phi0) * s);
    } else {
      // Untwist QS helical angle theta -> vartheta = theta - helicity * phi0 (note sol.helicity = N = H*nfp in nearAxisMath)
      const vartheta = theta - sol.helicity * phi0;
      const c = Math.cos(vartheta);
      const s = Math.sin(vartheta);
      X = rEval * samplePeriodic(sol.X1c, phi0) * c;
      Y = rEval * (samplePeriodic(sol.Y1c, phi0) * c + samplePeriodic(sol.Y1s, phi0) * s);
    }

    const dR = X * nR + Y * bR;
    const dP = X * nP + Y * bP;
    const dZ = X * nZ + Y * bZ;
    const Rloc = R0 + dR;
    const R = Math.hypot(Rloc, dP);
    const dPhi = Math.atan2(dP, Rloc);
    return { R, Z: Z0 + dZ, phiCyl: phi0 + dPhi };
  };

  // Sample (R, Z) on uniform cylindrical (theta, phi_target) via Newton inversion of phiCyl(phi0) = phi_target
  const Rgrid = new Float64Array(nTheta * nPhi);
  const Zgrid = new Float64Array(nTheta * nPhi);
  const eps = 1e-5;

  for (let ip = 0; ip < nPhi; ip++) {
    const phiTarget = (period * ip) / nPhi;
    for (let it = 0; it < nTheta; it++) {
      const theta = (TWO_PI * it) / nTheta;
      let phi0 = phiTarget;
      for (let iter = 0; iter < 6; iter++) {
        const pt = evalCylPoint(phi0, theta);
        let diff = pt.phiCyl - phiTarget;
        while (diff > Math.PI) diff -= TWO_PI;
        while (diff < -Math.PI) diff += TWO_PI;
        if (Math.abs(diff) < 1e-11) break;
        const ptPlus = evalCylPoint(phi0 + eps, theta);
        let dPhi = ptPlus.phiCyl - pt.phiCyl;
        while (dPhi > Math.PI) dPhi -= TWO_PI;
        while (dPhi < -Math.PI) dPhi += TWO_PI;
        const deriv = dPhi / eps;
        if (Math.abs(deriv) < 1e-4) break;
        phi0 -= diff / deriv;
      }
      const finalPt = evalCylPoint(phi0, theta);
      Rgrid[it * nPhi + ip] = finalPt.R;
      Zgrid[it * nPhi + ip] = finalPt.Z;
    }
  }

  // 2D Fourier transform: R(theta, phi) = sum rbc cos(m theta - n nfp phi), Z = sum zbs sin(m theta - n nfp phi)
  const modes: number[][] = [];
  const invN = 1.0 / (nTheta * nPhi);

  for (let m = 0; m <= mpol; m++) {
    for (let n = -ntor; n <= ntor; n++) {
      if (m === 0 && n < 0) continue;
      let sumRc = 0.0;
      let sumZs = 0.0;
      for (let it = 0; it < nTheta; it++) {
        const t = (TWO_PI * it) / nTheta;
        for (let ip = 0; ip < nPhi; ip++) {
          const p = (period * ip) / nPhi;
          const ang = m * t - n * nfp * p;
          const idx = it * nPhi + ip;
          sumRc += Rgrid[idx] * Math.cos(ang);
          sumZs += Zgrid[idx] * Math.sin(ang);
        }
      }
      const mult = m === 0 && n === 0 ? invN : 2.0 * invN;
      const rbc = sumRc * mult;
      const zbs = sumZs * mult;
      if (Math.max(Math.abs(rbc), Math.abs(zbs)) > 1e-7) {
        modes.push([m, n, Number(rbc.toFixed(8)), Number(zbs.toFixed(8))]);
      }
    }
  }

  const rcUse = qiSol ? qiSol.effectiveRc : (options?.rc ?? [1.0]);
  const zsUse = qiSol ? qiSol.effectiveZs : (options?.zs ?? [0.0]);
  const phiedge = Math.PI * B0 * rEval * rEval;
  const curtor = (I2 * TWO_PI * rEval * rEval) / MU0;
  const pressureAxis = -p2 * rEval * rEval;

  return {
    r: rEval,
    mpol,
    ntor,
    lasym: false,
    phiedge,
    curtor,
    pressure_axis: pressureAxis,
    raxis_cc: rcUse.map((v) => Number(v.toFixed(8))),
    zaxis_cs: zsUse.map((v) => Number((-v).toFixed(8))),
    modes,
  };
}

/** Format a VMEC fixed-boundary input.* namelist ready for VMEC or VMEX. */
export function formatVmecInputNamelist(
  boundary: VmecBoundaryData,
  nfp: number,
  title: string
): string {
  const fmtExp = (v: number): string => v.toExponential(10);
  const fmtSeq = (arr: number[]): string => arr.map((v) => fmtExp(v)).join(", ");

  const lines: string[] = [
    `! VMEC fixed-boundary input generated by UWPlasma Stellarator Portal`,
    `! Configuration: ${title} (nfp = ${nfp}, r = ${boundary.r.toPrecision(5)} m)`,
    `&INDATA`,
    `  DELT = 0.9`,
    `  TCON0 = 1.0`,
    `  NS_ARRAY = 16, 49`,
    `  FTOL_ARRAY = 1.0e-10, 1.0e-14`,
    `  NITER_ARRAY = 2000, 10000`,
    `  LASYM = ${boundary.lasym ? "T" : "F"}`,
    `  LFREEB = F`,
    `  NFP = ${nfp}`,
    `  MPOL = ${boundary.mpol + 1}`,
    `  NTOR = ${boundary.ntor}`,
    `  PHIEDGE = ${fmtExp(boundary.phiedge)}`,
    `  PRES_SCALE = 1.0e+00`,
    `  PMASS_TYPE = power_series`,
    `  AM = ${fmtExp(boundary.pressure_axis)}, ${fmtExp(-boundary.pressure_axis)}`,
    `  CURTOR = ${fmtExp(boundary.curtor)}`,
    `  NCURR = 1`,
    `  PCURR_TYPE = power_series`,
    `  AC = 1.0e+00`,
    `  RAXIS_CC = ${fmtSeq(boundary.raxis_cc)}`,
    `  ZAXIS_CS = ${fmtSeq(boundary.zaxis_cs)}`,
    `! Boundary Fourier modes`,
  ];

  for (const row of boundary.modes) {
    const m = row[0];
    const n = row[1];
    const rbc = row[2];
    const zbs = row[3];
    const nStr = String(n).padStart(3, " ");
    const mStr = String(m).padStart(3, " ");
    lines.push(`  RBC(${nStr},${mStr}) = ${rbc >= 0 ? "+" : ""}${fmtExp(rbc)}, ZBS(${nStr},${mStr}) = ${zbs >= 0 ? "+" : ""}${fmtExp(zbs)}`);
    if (boundary.lasym && row.length >= 6) {
      const rbs = row[4];
      const zbc = row[5];
      lines.push(`  RBS(${nStr},${mStr}) = ${rbs >= 0 ? "+" : ""}${fmtExp(rbs)}, ZBC(${nStr},${mStr}) = ${zbc >= 0 ? "+" : ""}${fmtExp(zbc)}`);
    }
  }
  lines.push(`/`);
  return lines.join("\n") + "\n";
}
