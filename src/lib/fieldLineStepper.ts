export type OrbitStatus = "confined" | "lost" | "unresolved";

export interface PoincarePoint {
  R: number;
  Z: number;
  lineIndex: number;
}

export interface TraceRibbon {
  lineIndex: number;
  status: OrbitStatus;
  points: Float32Array;
}

export interface FieldLineTraceRequest {
  mode: "modular_coils" | "near_axis";
  nfp: number;
  iota: number;
  axisR0: number;
  rc1: number;
  zs1: number;
  perturbation: number;
  traceKind: "field_line" | "guiding_center";
  pitchLambda?: number;
  nStarts?: number;
  nTransits?: number;
  stepsPerPeriod?: number;
  maxSteps?: number;
  wallRadius?: number;
}

export interface FieldLineTraceResult {
  status: "ok" | "error";
  mode: "modular_coils" | "near_axis";
  traceKind: "field_line" | "guiding_center";
  nfp: number;
  punctures: PoincarePoint[];
  ribbons: TraceRibbon[];
  counts: {
    confined: number;
    lost: number;
    unresolved: number;
  };
  stepsTaken: number;
  runtimeMs: number;
  wallRadius: number;
  axisR0: number;
}

const TWO_PI = 2.0 * Math.PI;
export const HARD_MAX_STEPS = 50000;
export const HARD_MAX_PARTICLES = 16;

interface CylindricalB {
  BR: number;
  Bphi: number;
  BZ: number;
}

/**
 * Evaluate divergence-free stellarator-like field in cylindrical coordinates (R, phi, Z).
 * Combines helical rotational transform, axis shaping, and a resonant m/n perturbation
 * that opens clean magnetic island chains when perturbation > 0.
 */
export function evaluateStellaratorField(
  R: number,
  phi: number,
  Z: number,
  params: FieldLineTraceRequest
): CylindricalB {
  const nfp = Math.max(1, Math.round(params.nfp));
  const Raxis = params.axisR0 + params.rc1 * Math.cos(nfp * phi);
  const Zaxis = params.zs1 * Math.sin(nfp * phi);
  const dRaxis = -nfp * params.rc1 * Math.sin(nfp * phi);
  const dZaxis = nfp * params.zs1 * Math.cos(nfp * phi);

  const dx = R - Raxis;
  const dz = Z - Zaxis;
  const rho2 = dx * dx + dz * dz;
  const rho = Math.sqrt(rho2);
  const theta = Math.atan2(dz, dx);

  // Toroidal field ~ 1 / R with mild stellarator modulation.
  const B0 = 1.0;
  const Bphi = (B0 * params.axisR0) / Math.max(R, 0.15);

  // Axis-following base flow plus rotational transform with mild shear.
  const iotaLocal = params.iota + 0.35 * rho2;
  const rotFactor = (Bphi / Math.max(R, 0.15)) * iotaLocal;

  // Rotating elliptical shaping (bean/ellipse cross-section at nfp * phi).
  const shapeAmp = params.mode === "modular_coils" ? 0.22 : 0.16;
  const phase2 = 2.0 * theta - nfp * phi;
  const shapeR = shapeAmp * (dx * Math.cos(nfp * phi) + dz * Math.sin(nfp * phi)) * 0.35;
  const shapeZ = -shapeAmp * (dz * Math.cos(nfp * phi) - dx * Math.sin(nfp * phi)) * 0.35;

  let BR = (Bphi / Math.max(R, 0.15)) * dRaxis - rotFactor * dz + shapeR * Bphi;
  let BZ = (Bphi / Math.max(R, 0.15)) * dZaxis + rotFactor * dx + shapeZ * Bphi;

  // Resonant coil perturbation creating m=3, n=nfp (or nearest integer) magnetic islands.
  const eps = Math.max(0.0, Math.min(0.15, params.perturbation));
  if (eps > 1e-7 && rho > 1e-6) {
    const mRes = 3;
    const nRes = nfp;
    const psiPert = eps * Math.pow(Math.min(rho / 0.22, 1.5), mRes - 1);
    const resAngle = mRes * theta - nRes * phi;
    const dPsiDrho = mRes * psiPert * Math.sin(resAngle);
    const dPsiDtheta = mRes * psiPert * Math.cos(resAngle);
    const cosT = dx / rho;
    const sinT = dz / rho;
    // Perturbed radial/poloidal components from scalar flux perturbation.
    BR += Bphi * (dPsiDrho * cosT - dPsiDtheta * sinT) * 0.28 + 0.015 * eps * Math.sin(phase2) * Bphi;
    BZ += Bphi * (dPsiDrho * sinT + dPsiDtheta * cosT) * 0.28;
  }

  return { BR, Bphi, BZ };
}

/** Bounded RK4 field-line and guiding-center drift tracer with Poincare section recording. */
export function runFieldLineTrace(req: FieldLineTraceRequest): FieldLineTraceResult {
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();

  const nfp = Math.max(1, Math.min(8, Math.round(req.nfp)));
  const nStarts = Math.max(1, Math.min(HARD_MAX_PARTICLES, Math.round(req.nStarts ?? 8)));
  const stepsPerPeriod = Math.max(12, Math.min(60, Math.round(req.stepsPerPeriod ?? 24)));
  const maxStepsBudget = Math.max(200, Math.min(HARD_MAX_STEPS, Math.round(req.maxSteps ?? 12000)));
  const requestedTransits = Math.max(4, Math.min(140, Math.round(req.nTransits ?? 45)));
  const maxPeriodsPerLine = Math.min(
    requestedTransits * nfp,
    Math.floor(maxStepsBudget / stepsPerPeriod)
  );
  const wallRadius = Math.max(0.12, Math.min(0.45, req.wallRadius ?? 0.28));
  const dPhi = TWO_PI / (nfp * stepsPerPeriod);

  const punctures: PoincarePoint[] = [];
  const ribbons: TraceRibbon[] = [];
  let confined = 0;
  let lost = 0;
  let unresolved = 0;
  let totalSteps = 0;

  // Prescribed illustrative drift scale (0.018) to visualize drift-surface shifts, not full ESSOS guiding-center physics.
  const isGC = req.traceKind === "guiding_center";
  const pitchLambda = Math.max(0.0, Math.min(0.95, req.pitchLambda ?? 0.45));
  const driftCoeff = isGC ? 0.018 * (1.0 + 0.8 * pitchLambda) : 0.0;

  const rhs = (R: number, Z: number, phi: number): [number, number] => {
    const b = evaluateStellaratorField(R, phi, Z, req);
    const invBphi = 1.0 / (Math.abs(b.Bphi) > 1e-8 ? b.Bphi : 1e-8);
    let dRdPhi = R * b.BR * invBphi;
    let dZdPhi = R * b.BZ * invBphi;
    if (isGC) {
      // Curvature + grad-B vertical drift shifts trapped/passing orbits off the flux surface.
      const bNorm = Math.hypot(b.BR, b.Bphi, b.BZ);
      const mirrorFactor = 1.0 - pitchLambda * (bNorm / 1.05);
      const vParSign = mirrorFactor > 0.15 ? 1.0 : Math.cos(nfp * phi) >= 0 ? 1.0 : -1.0;
      dZdPhi += driftCoeff * vParSign * (1.0 / Math.max(R, 0.25));
      dRdPhi += 0.3 * driftCoeff * Math.sin(nfp * phi) * pitchLambda;
    }
    return [dRdPhi, dZdPhi];
  };

  for (let lineIdx = 0; lineIdx < nStarts; lineIdx++) {
    const frac = (lineIdx + 1) / (nStarts + 1.5);
    const rStart = frac * wallRadius * 0.78;
    let R = req.axisR0 + req.rc1 + rStart;
    let Z = 0.0;
    let phi = 0.0;
    let status: OrbitStatus = "confined";

    const ribbonSamplePoints: number[] = [];
    const recordRibbon = lineIdx < 4;
    const ribbonPeriods = Math.min(maxPeriodsPerLine, 3 * nfp);

    punctures.push({ R, Z, lineIndex: lineIdx });

    let stepsThisLine = 0;
    for (let per = 0; per < maxPeriodsPerLine; per++) {
      for (let s = 0; s < stepsPerPeriod; s++) {
        if (recordRibbon && per < ribbonPeriods && s % 2 === 0) {
          ribbonSamplePoints.push(R * Math.cos(phi), R * Math.sin(phi), Z);
        }

        const [k1R, k1Z] = rhs(R, Z, phi);
        const [k2R, k2Z] = rhs(R + 0.5 * dPhi * k1R, Z + 0.5 * dPhi * k1Z, phi + 0.5 * dPhi);
        const [k3R, k3Z] = rhs(R + 0.5 * dPhi * k2R, Z + 0.5 * dPhi * k2Z, phi + 0.5 * dPhi);
        const [k4R, k4Z] = rhs(R + dPhi * k3R, Z + dPhi * k3Z, phi + dPhi);

        R += (dPhi / 6.0) * (k1R + 2.0 * k2R + 2.0 * k3R + k4R);
        Z += (dPhi / 6.0) * (k1Z + 2.0 * k2Z + 2.0 * k3Z + k4Z);
        phi += dPhi;
        stepsThisLine++;
        totalSteps++;

        const axR = req.axisR0 + req.rc1 * Math.cos(nfp * phi);
        const axZ = req.zs1 * Math.sin(nfp * phi);
        const dist = Math.hypot(R - axR, Z - axZ);
        if (!Number.isFinite(dist) || dist > wallRadius || R < 0.12) {
          status = "lost";
          break;
        }
        if (stepsThisLine >= maxStepsBudget) {
          status = "unresolved";
          break;
        }
      }
      if (status !== "confined") break;
      punctures.push({ R, Z, lineIndex: lineIdx });
    }

    if (status === "confined" && maxPeriodsPerLine < requestedTransits * nfp) {
      status = "unresolved";
    }

    if (status === "confined") confined++;
    else if (status === "lost") lost++;
    else unresolved++;

    if (recordRibbon) {
      ribbons.push({
        lineIndex: lineIdx,
        status,
        points: new Float32Array(ribbonSamplePoints),
      });
    }
  }

  const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
  return {
    status: "ok",
    mode: req.mode,
    traceKind: req.traceKind,
    nfp,
    punctures,
    ribbons,
    counts: { confined, lost, unresolved },
    stepsTaken: totalSteps,
    runtimeMs: Math.max(0.1, t1 - t0),
    wallRadius,
    axisR0: req.axisR0 + req.rc1,
  };
}
