/**
 * The terms of the filament coil problem. Each term is one function that returns its value and adds its
 * gradient, with respect to the coil points and their derivatives, to the arrays in CoilState.
 *
 * To add a term: write its function here, give it an entry in COIL_TERMS and a default in
 * defaultCoilObjectives, and call it in valueAndGrad in fieldJetCoilSolver.ts.
 */
import type { EvaluatedSurfaceGrid } from "./vmecSurface";

export type CoilTermId =
  | "normalField"
  | "axisField"
  | "axisGradient"
  | "axisSecond"
  | "length"
  | "curvature"
  | "meanSquaredCurvature"
  | "coilDistance"
  | "plasmaDistance"
  | "force";

export interface CoilTermSetting {
  on: boolean;
  weight: number;
  /** Largest value allowed, or smallest for the distances. For normalField: B.n/B, used if asLimit is set. */
  limit: number;
  /** normalField only, with the augmented Lagrangian: hold B.n/B below the limit in place of minimizing it. */
  asLimit?: boolean;
}

export type CoilObjectives = Record<CoilTermId, CoilTermSetting>;

/** "weighted": one weighted sum. "augmented": limits are met by an augmented Lagrangian, not traded. */
export type CoilMethod = "weighted" | "augmented";

export interface CoilTermInfo {
  id: CoilTermId;
  label: string;
  /** One plain line for the page. */
  help: string;
  /** Shown value and limit = scale * value in SI units. */
  unit: string;
  scale: number;
  /** field: always has a target. limit: a penalty only beyond the limit. */
  kind: "field" | "limit";
  /** The limit is a smallest allowed value. */
  isMinimum?: boolean;
}

export const COIL_TERMS: CoilTermInfo[] = [
  { id: "normalField", label: "B·n on the plasma surface", help: "Field that crosses the plasma surface. Smaller is better.", unit: "%", scale: 100, kind: "field" },
  { id: "axisField", label: "Field on the axis", help: "Match the field that the design needs at the centre of the plasma.", unit: "", scale: 1, kind: "field" },
  { id: "axisGradient", label: "Field gradient on the axis", help: "Match how the field changes near the centre. This shapes the plasma.", unit: "", scale: 1, kind: "field" },
  { id: "axisSecond", label: "Second derivatives on the axis", help: "Match how the field bends near the axis. This keeps field lines closed further out.", unit: "", scale: 1, kind: "field" },
  { id: "length", label: "Coil length", help: "Length of the longest coil. Shorter coils need less conductor.", unit: "m", scale: 1, kind: "limit" },
  { id: "curvature", label: "Largest curvature", help: "Sharpest bend. A curvature of 6 per metre is a bend radius of 17 cm.", unit: "1/m", scale: 1, kind: "limit" },
  { id: "meanSquaredCurvature", label: "Mean squared curvature", help: "Average bending of a coil. A low value keeps the whole coil smooth.", unit: "1/m²", scale: 1, kind: "limit" },
  { id: "coilDistance", label: "Distance between coils", help: "Smallest gap between the centre lines of two coils.", unit: "m", scale: 1, kind: "limit", isMinimum: true },
  { id: "plasmaDistance", label: "Distance to the plasma", help: "Smallest gap between a coil centre line and the plasma.", unit: "m", scale: 1, kind: "limit", isMinimum: true },
  { id: "force", label: "Force between coils", help: "Largest force per metre from the other coils. The force of a coil on itself is left out.", unit: "kN/m", scale: 1e-3, kind: "limit" },
];

/** Value over limit, or limit over value for a smallest allowed value. Above 1 the limit is broken. */
export function limitRatio(id: CoilTermId, value: number, limit: number): number {
  const isMinimum = COIL_TERMS.find((term) => term.id === id)?.isMinimum;
  // A distance of zero or less means that coils cross each other or the plasma
  if (!Number.isFinite(value) || (isMinimum && value <= 0.0)) return Number.POSITIVE_INFINITY;
  return isMinimum ? limit / value : value / limit;
}

export const isCoilLimit = (id: CoilTermId, setting: CoilTermSetting, method: CoilMethod): boolean =>
  setting.on && (id === "normalField" ? method === "augmented" && setting.asLimit === true : !id.startsWith("axis"));

/**
 * Penalty weight * share * max(0, c + shift)^2 for many limits c_k <= 0. With zero shifts this is the usual
 * penalty. The augmented Lagrangian moves each shift by the amount its limit is broken, so that the limits
 * end up met without a very large weight.
 */
export class LimitPenalty {
  value = 0.0;
  private shift: Float32Array | null = null;
  private next: Float32Array | null = null;

  constructor(
    public weight: number,
    private readonly size: number
  ) {}

  /** Largest shift, so that terms know how far beyond the limit they must look. */
  maxShift = 0.0;

  /** Adds limit k and returns the derivative with respect to c. */
  add(k: number, c: number, share: number): number {
    const v = this.shift ? c + this.shift[k] : c;
    if (v <= 0.0) return 0.0;
    if (this.next) this.next[k] = v;
    this.value += this.weight * share * v * v;
    return 2.0 * this.weight * share * v;
  }

  /** Runs evaluate, which must call add for the present coils, and takes the new shifts from it. */
  updateShifts(evaluate: () => void): void {
    this.next = new Float32Array(this.size);
    evaluate();
    this.shift = this.next;
    this.next = null;
    this.maxShift = this.shift.reduce((a, b) => Math.max(a, b), 0.0);
  }

  /** Raises the weight and keeps the multipliers (weight * shift) as they are. */
  raiseWeight(factor: number): void {
    this.weight *= factor;
    this.maxShift /= factor;
    if (this.shift) for (let k = 0; k < this.shift.length; k++) this.shift[k] /= factor;
  }
}

/** Coil points r(t) with derivatives, for the base coils and for all coils, and the gradient of the total. */
export interface CoilState {
  nBase: number;
  /** Points per coil. The sums for the field converge fast and use only one point in fieldEvery. */
  nSeg: number;
  fieldEvery: number;
  basePts: Float64Array;
  baseD1: Float64Array;
  baseD2: Float64Array;
  gradBasePts: Float64Array;
  gradBaseD1: Float64Array;
  gradBaseD2: Float64Array;
  allPts: Float64Array;
  allD1: Float64Array;
  gradAllPts: Float64Array;
  gradAllD1: Float64Array;
}

/** Points that the coils must stay away from, in groups that lie close together. */
export interface KeepOut {
  points: Float64Array;
  /** Points per group. */
  groupSize: number;
  /** Subtracted from the distance to the points. */
  offset: number;
  /** A ball around each group, to skip groups that are far away. */
  center: Float64Array;
  radius: Float64Array;
}

const TWO_PI = 2.0 * Math.PI;

/**
 * Squared differences between the coil field and the target field and field gradient on the axis, with
 * coil field B = pref * sum of r' x d / |d|^3 over every step-th array entry. Writes the field, both sums and
 * the derivative along the current to fit, and adds the gradient of
 * weights[0] * bDiff2 + weights[1] * gradBDiff2 with respect to the coil points and tangents r'.
 */
export function axisFieldTerm(
  axisPoints: Float64Array,
  target: { B: Float64Array; gradB: Float64Array },
  weights: [number, number],
  pref: number,
  pts: Float64Array,
  tangents: Float64Array,
  step: number,
  gradPts: Float64Array,
  gradTangents: Float64Array,
  fit: { B: Float64Array; bDiff2: number; gradBDiff2: number; dScale: number }
): void {
  fit.bDiff2 = fit.gradBDiff2 = fit.dScale = 0.0;
  const invR2All = new Float64Array(pts.length / step);
  const gradB = new Float64Array(9);
  const adj = new Float64Array(9);
  for (let p = 0; p < axisPoints.length; p += 3) {
    const px = axisPoints[p], py = axisPoints[p + 1], pz = axisPoints[p + 2];
    let bx = 0.0, by = 0.0, bz = 0.0;
    let g00 = 0.0, g01 = 0.0, g02 = 0.0;
    let g10 = 0.0, g11 = 0.0, g12 = 0.0;
    let g20 = 0.0, g21 = 0.0, g22 = 0.0;
    for (let s = 0, i = 0; i < pts.length; s++, i += step) {
      const lx = tangents[i], ly = tangents[i + 1], lz = tangents[i + 2];
      const dx = px - pts[i], dy = py - pts[i + 1], dz = pz - pts[i + 2];
      const invR2 = 1.0 / (dx * dx + dy * dy + dz * dz);
      const invR3 = invR2 * Math.sqrt(invR2);
      invR2All[s] = invR2;
      // w = L x d, B += w / r^3, dB_i/dx_j += (L x e_j)_i / r^3 - 3 w_i d_j / r^5
      const wx = invR3 * (ly * dz - lz * dy);
      const wy = invR3 * (lz * dx - lx * dz);
      const wz = invR3 * (lx * dy - ly * dx);
      bx += wx;
      by += wy;
      bz += wz;
      const f = -3.0 * invR2;
      g00 += f * wx * dx;
      g01 += f * wx * dy - lz * invR3;
      g02 += f * wx * dz + ly * invR3;
      g10 += f * wy * dx + lz * invR3;
      g11 += f * wy * dy;
      g12 += f * wy * dz - lx * invR3;
      g20 += f * wz * dx - ly * invR3;
      g21 += f * wz * dy + lx * invR3;
      g22 += f * wz * dz;
    }

    // Differences from the target, and derivatives of the sum with respect to B and grad B
    fit.B[p] = pref * bx;
    fit.B[p + 1] = pref * by;
    fit.B[p + 2] = pref * bz;
    const ab = [0.0, 0.0, 0.0];
    for (let k = 0; k < 3; k++) {
      const diff = fit.B[p + k] - target.B[p + k];
      fit.bDiff2 += diff * diff;
      ab[k] = 2.0 * weights[0] * diff;
      fit.dScale += ab[k] * fit.B[p + k];
    }
    gradB[0] = g00; gradB[1] = g01; gradB[2] = g02;
    gradB[3] = g10; gradB[4] = g11; gradB[5] = g12;
    gradB[6] = g20; gradB[7] = g21; gradB[8] = g22;
    for (let k = 0; k < 9; k++) {
      const diff = pref * gradB[k] - target.gradB[p * 3 + k];
      fit.gradBDiff2 += diff * diff;
      adj[k] = 2.0 * weights[1] * diff;
      fit.dScale += adj[k] * pref * gradB[k];
    }

    const abx = pref * ab[0], aby = pref * ab[1], abz = pref * ab[2];
    const a00 = pref * adj[0], a01 = pref * adj[1], a02 = pref * adj[2];
    const a10 = pref * adj[3], a11 = pref * adj[4], a12 = pref * adj[5];
    const a20 = pref * adj[6], a21 = pref * adj[7], a22 = pref * adj[8];
    // Antisymmetric part, from the direct term L x e_j
    const cx = a21 - a12, cy = a02 - a20, cz = a10 - a01;
    for (let s = 0, i = 0; i < pts.length; s++, i += step) {
      const lx = tangents[i], ly = tangents[i + 1], lz = tangents[i + 2];
      const dx = px - pts[i], dy = py - pts[i + 1], dz = pz - pts[i + 2];
      const invR2 = invR2All[s];
      const invR3 = invR2 * Math.sqrt(invR2);
      const f = -3.0 * invR2;
      const wx = ly * dz - lz * dy, wy = lz * dx - lx * dz, wz = lx * dy - ly * dx;
      const adx = a00 * dx + a01 * dy + a02 * dz;
      const ady = a10 * dx + a11 * dy + a12 * dz;
      const adz = a20 * dx + a21 * dy + a22 * dz;
      // Derivative with respect to w
      const awx = abx + f * adx, awy = aby + f * ady, awz = abz + f * adz;
      gradTangents[i] += invR3 * (dy * awz - dz * awy + cx);
      gradTangents[i + 1] += invR3 * (dz * awx - dx * awz + cy);
      gradTangents[i + 2] += invR3 * (dx * awy - dy * awx + cz);
      // Derivative with respect to d: from w, from w_i d_j, and from the powers of 1/r
      const radial =
        f * (abx * wx + aby * wy + abz * wz + lx * cx + ly * cy + lz * cz) +
        15.0 * invR2 * invR2 * (wx * adx + wy * ady + wz * adz);
      gradPts[i] -= invR3 * (awy * lz - awz * ly + f * (a00 * wx + a10 * wy + a20 * wz) + radial * dx);
      gradPts[i + 1] -= invR3 * (awz * lx - awx * lz + f * (a01 * wx + a11 * wy + a21 * wz) + radial * dy);
      gradPts[i + 2] -= invR3 * (awx * ly - awy * lx + f * (a02 * wx + a12 * wy + a22 * wz) + radial * dz);
    }
  }
}

/**
 * Sum over surface points of weight * (B.n)^2, with B.n = pref * sum of r' . (d x n) / |d|^3 over the
 * coil points step entries apart. Adds the gradient with respect to the coil points and tangents r'.
 */
export function normalFieldTerm(
  surface: EvaluatedSurfaceGrid,
  weight: Float64Array,
  pref: number,
  pts: Float64Array,
  tangents: Float64Array,
  step: number,
  gradPts: Float64Array,
  gradTangents: Float64Array
): number {
  const { gamma, unitNormal } = surface;
  const invR3 = new Float64Array(pts.length / step);
  const radial = new Float64Array(pts.length / step);
  let total = 0.0;
  for (let p = 0; p < weight.length; p++) {
    const px = gamma[p * 3], py = gamma[p * 3 + 1], pz = gamma[p * 3 + 2];
    const nx = unitNormal[p * 3], ny = unitNormal[p * 3 + 1], nz = unitNormal[p * 3 + 2];
    let bn = 0.0;
    for (let s = 0, i = 0; i < pts.length; s++, i += step) {
      const dx = px - pts[i], dy = py - pts[i + 1], dz = pz - pts[i + 2];
      const r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
      const r3 = r2 * Math.sqrt(r2);
      const kernel =
        r3 * (tangents[i] * (dy * nz - dz * ny) + tangents[i + 1] * (dz * nx - dx * nz) + tangents[i + 2] * (dx * ny - dy * nx));
      invR3[s] = r3;
      radial[s] = 3.0 * kernel * r2;
      bn += kernel;
    }
    bn *= pref;
    total += weight[p] * bn * bn;
    const a = 2.0 * weight[p] * bn * pref;
    for (let s = 0, i = 0; i < pts.length; s++, i += step) {
      const dx = px - pts[i], dy = py - pts[i + 1], dz = pz - pts[i + 2];
      const tx = tangents[i], ty = tangents[i + 1], tz = tangents[i + 2];
      const f = a * invR3[s];
      const r = a * radial[s];
      gradTangents[i] += f * (dy * nz - dz * ny);
      gradTangents[i + 1] += f * (dz * nx - dx * nz);
      gradTangents[i + 2] += f * (dx * ny - dy * nx);
      gradPts[i] += r * dx - f * (ny * tz - nz * ty);
      gradPts[i + 1] += r * dy - f * (nz * tx - nx * tz);
      gradPts[i + 2] += r * dz - f * (nx * ty - ny * tx);
    }
  }
  return total;
}

/** Length of each base coil against the limit. Returns the longest length. */
export function lengthTerm(s: CoilState, limit: number, penalty: LimitPenalty): number {
  const { baseD1, gradBaseD1, nBase, nSeg } = s;
  let longest = 0.0;
  for (let c = 0; c < nBase; c++) {
    let length = 0.0;
    for (let i = c * nSeg * 3; i < (c + 1) * nSeg * 3; i += 3) {
      length += (Math.hypot(baseD1[i], baseD1[i + 1], baseD1[i + 2]) * TWO_PI) / nSeg;
    }
    longest = Math.max(longest, length);
    const d = penalty.add(c, length / limit - 1.0, 1.0 / nBase);
    if (d === 0.0) continue;
    for (let i = c * nSeg * 3; i < (c + 1) * nSeg * 3; i += 3) {
      const f = (d * TWO_PI) / (limit * nSeg * Math.hypot(baseD1[i], baseD1[i + 1], baseD1[i + 2]));
      for (let k = 0; k < 3; k++) gradBaseD1[i + k] += f * baseD1[i + k];
    }
  }
  return longest;
}

/** Curvature |r' x r''| / |r'|^3 at point i of the base coils. */
const curvatureAt = (d1: Float64Array, d2: Float64Array, i: number): number => {
  const cx = d1[i + 1] * d2[i + 2] - d1[i + 2] * d2[i + 1];
  const cy = d1[i + 2] * d2[i] - d1[i] * d2[i + 2];
  const cz = d1[i] * d2[i + 1] - d1[i + 1] * d2[i];
  const speed2 = d1[i] * d1[i] + d1[i + 1] * d1[i + 1] + d1[i + 2] * d1[i + 2];
  return Math.sqrt((cx * cx + cy * cy + cz * cz) / (speed2 * speed2 * speed2));
};

/** Adds a times the derivative of the curvature at point i. */
function addCurvatureGradient(s: CoilState, i: number, kappa: number, a: number): void {
  const { baseD1: d1, baseD2: d2, gradBaseD1, gradBaseD2 } = s;
  const [ax, ay, az] = [d1[i], d1[i + 1], d1[i + 2]];
  const [bx, by, bz] = [d2[i], d2[i + 1], d2[i + 2]];
  const speed2 = ax * ax + ay * ay + az * az;
  const f = a / (Math.max(kappa, 1e-12) * speed2 * speed2 * speed2);
  const cx = f * (ay * bz - az * by), cy = f * (az * bx - ax * bz), cz = f * (ax * by - ay * bx);
  const radial = (3.0 * a * kappa) / speed2;
  gradBaseD1[i] += by * cz - bz * cy - radial * ax;
  gradBaseD1[i + 1] += bz * cx - bx * cz - radial * ay;
  gradBaseD1[i + 2] += bx * cy - by * cx - radial * az;
  gradBaseD2[i] += cy * az - cz * ay;
  gradBaseD2[i + 1] += cz * ax - cx * az;
  gradBaseD2[i + 2] += cx * ay - cy * ax;
}

/** Curvature at every point against the limit. Returns the largest curvature. */
export function curvatureTerm(s: CoilState, limit: number, penalty: LimitPenalty): number {
  const n = s.nBase * s.nSeg;
  let largest = 0.0;
  for (let p = 0; p < n; p++) {
    const kappa = curvatureAt(s.baseD1, s.baseD2, 3 * p);
    largest = Math.max(largest, kappa);
    const d = penalty.add(p, kappa / limit - 1.0, 1.0 / n);
    if (d !== 0.0) addCurvatureGradient(s, 3 * p, kappa, d / limit);
  }
  return largest;
}

/** Mean of curvature^2 along each base coil against the limit. Returns the largest mean. */
export function meanSquaredCurvatureTerm(s: CoilState, limit: number, penalty: LimitPenalty): number {
  const { baseD1, baseD2, gradBaseD1, nBase, nSeg } = s;
  let largest = 0.0;
  for (let c = 0; c < nBase; c++) {
    let sum = 0.0;
    let length = 0.0;
    for (let i = c * nSeg * 3; i < (c + 1) * nSeg * 3; i += 3) {
      const speed = Math.hypot(baseD1[i], baseD1[i + 1], baseD1[i + 2]);
      sum += curvatureAt(baseD1, baseD2, i) ** 2 * speed;
      length += speed;
    }
    const mean = sum / length;
    largest = Math.max(largest, mean);
    const d = penalty.add(c, mean / limit - 1.0, 1.0 / nBase) / (limit * length);
    if (d === 0.0) continue;
    for (let i = c * nSeg * 3; i < (c + 1) * nSeg * 3; i += 3) {
      const speed = Math.hypot(baseD1[i], baseD1[i + 1], baseD1[i + 2]);
      const kappa = curvatureAt(baseD1, baseD2, i);
      addCurvatureGradient(s, i, kappa, 2.0 * d * kappa * speed);
      const f = (d * (kappa * kappa - mean)) / speed;
      for (let k = 0; k < 3; k++) gradBaseD1[i + k] += f * baseD1[i + k];
    }
  }
  return largest;
}

export function keepOut(points: Float64Array, groupSize: number, offset = 0.0): KeepOut {
  const size = groupSize * 3;
  const nGroups = points.length / size;
  const center = new Float64Array(nGroups * 3);
  const radius = new Float64Array(nGroups);
  for (let c = 0; c < nGroups; c++) {
    for (let i = 0; i < size; i++) center[c * 3 + (i % 3)] += points[c * size + i] / groupSize;
    for (let i = c * size; i < (c + 1) * size; i += 3) {
      const dx = points[i] - center[c * 3], dy = points[i + 1] - center[c * 3 + 1], dz = points[i + 2] - center[c * 3 + 2];
      radius[c] = Math.max(radius[c], Math.sqrt(dx * dx + dy * dy + dz * dz));
    }
  }
  return { points, groupSize, offset, center, radius };
}

function segmentMiddles(points: Float64Array, groupSize: number): Float64Array {
  const out = new Float64Array(points.length);
  for (let i = 0; i < points.length; i += 3) {
    const i1 = (i / 3) % groupSize === groupSize - 1 ? i + 3 - 3 * groupSize : i + 3;
    for (let k = 0; k < 3; k++) out[i + k] = 0.5 * (points[i + k] + points[i1 + k]);
  }
  return out;
}

const clamp01 = (v: number): number => (v < 0.0 ? 0.0 : v > 1.0 ? 1.0 : v);

/**
 * Closest points of the segments p + s u and q + t v. Writes s, t and the vector from the second to the
 * first point to out, and returns its squared length.
 */
function closestPoints(
  p: Float64Array, i: number, i1: number,
  q: Float64Array, j: number, j1: number,
  out: Float64Array
): number {
  const ux = p[i1] - p[i], uy = p[i1 + 1] - p[i + 1], uz = p[i1 + 2] - p[i + 2];
  const vx = q[j1] - q[j], vy = q[j1 + 1] - q[j + 1], vz = q[j1 + 2] - q[j + 2];
  const wx = p[i] - q[j], wy = p[i + 1] - q[j + 1], wz = p[i + 2] - q[j + 2];
  const uu = ux * ux + uy * uy + uz * uz;
  const vv = vx * vx + vy * vy + vz * vz;
  const uv = ux * vx + uy * vy + uz * vz;
  const uw = ux * wx + uy * wy + uz * wz;
  const vw = vx * wx + vy * wy + vz * wz;
  const det = uu * vv - uv * uv;
  let s = det > 1e-9 * uu * vv ? clamp01((uv * vw - vv * uw) / det) : 0.0;
  let t = vv > 0.0 ? (uv * s + vw) / vv : 0.0;
  if (t < 0.0 || t > 1.0 || vv === 0.0) {
    t = clamp01(t);
    s = clamp01((t * uv - uw) / uu);
  }
  out[0] = s;
  out[1] = t;
  const dx = (out[2] = wx + s * ux - t * vx);
  const dy = (out[3] = wy + s * uy - t * vy);
  const dz = (out[4] = wz + s * uz - t * vz);
  return dx * dx + dy * dy + dz * dz;
}

/**
 * Distance of the segments of the first nFrom coils to all other coils (gradTo given, taken as segments) or to fixed points, against a smallest distance. Returns the smallest distance found, or a value
 * above the limit if none is near.
 */
function distanceTerm(
  from: Float64Array,
  gradFrom: Float64Array,
  nFrom: number,
  nSeg: number,
  to: KeepOut,
  gradTo: Float64Array | null,
  limit: number,
  share: number,
  penalty: LimitPenalty
): number {
  const { points, groupSize, offset, center, radius } = to;
  // The run plot needs distances a little beyond the limit
  const reach = limit * (1.1 + penalty.maxShift) + offset;
  const active2 = (limit * (1.0 + penalty.maxShift) + offset) ** 2;
  let segment = 0.0;
  for (let i = 0; i < nFrom * nSeg * 3; i += 3) {
    const k = (i / 3) % nSeg === nSeg - 1 ? i + 3 - 3 * nSeg : i + 3;
    segment = Math.max(segment, Math.hypot(from[k] - from[i], from[k + 1] - from[i + 1], from[k + 2] - from[i + 2]));
  }
  // Segments can come closer than their middles by half a segment each
  const near2 = (reach + (gradTo ? 1.0 : 0.5) * segment) ** 2;
  const middles = gradTo ? segmentMiddles(points, groupSize) : points;
  const nTo = points.length / 3;
  const c = new Float64Array(5);
  let smallest2 = reach * reach;
  for (let a = 0; a < nFrom; a++) {
    for (let b = 0; b < radius.length; b++) {
      if (gradTo && b === a) continue;
      const cx = center[b * 3], cy = center[b * 3 + 1], cz = center[b * 3 + 2];
      const ball2 = (radius[b] + reach + segment) ** 2;
      for (let p = a * nSeg; p < (a + 1) * nSeg; p++) {
        const i = 3 * p;
        const i1 = p === (a + 1) * nSeg - 1 ? 3 * a * nSeg : i + 3;
        const px = 0.5 * (from[i] + from[i1]), py = 0.5 * (from[i + 1] + from[i1 + 1]), pz = 0.5 * (from[i + 2] + from[i1 + 2]);
        if ((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2 > ball2) continue;
        for (let q = b * groupSize; q < (b + 1) * groupSize; q++) {
          const j = 3 * q;
          const dx = px - middles[j], dy = py - middles[j + 1], dz = pz - middles[j + 2];
          if (dx * dx + dy * dy + dz * dz > near2) continue;
          const j1 = !gradTo ? j : q === (b + 1) * groupSize - 1 ? 3 * b * groupSize : j + 3;
          const d2 = closestPoints(from, i, i1, points, j, j1, c);
          if (d2 < smallest2) smallest2 = d2;
          if (d2 >= active2 || d2 < 1e-18) continue;
          const d = Math.sqrt(d2);
          const g = -penalty.add(p * nTo + q, 1.0 - (d - offset) / limit, share) / (limit * d);
          if (g === 0.0) continue;
          for (let k = 0; k < 3; k++) {
            const f = g * c[2 + k];
            gradFrom[i + k] += (1.0 - c[0]) * f;
            gradFrom[i1 + k] += c[0] * f;
            if (gradTo) {
              gradTo[j + k] -= (1.0 - c[1]) * f;
              gradTo[j1 + k] -= c[1] * f;
            }
          }
        }
      }
    }
  }
  return Math.sqrt(smallest2) - offset;
}

/** Smallest distance between points and groups, without the group that a point belongs to if ownGroup is given. */
export function smallestDistance(
  from: Float64Array,
  to: KeepOut,
  ownGroup?: number
): { distance: number; from: number; to: number } {
  const { points, groupSize, offset, center, radius } = to;
  const best = { distance: Number.POSITIVE_INFINITY, from: 0, to: 0 };
  let best2 = Number.POSITIVE_INFINITY;
  for (let p = 0; p < from.length / 3; p++) {
    const px = from[3 * p], py = from[3 * p + 1], pz = from[3 * p + 2];
    for (let b = 0; b < radius.length; b++) {
      if (ownGroup !== undefined && b === Math.floor(p / ownGroup)) continue;
      const cx = px - center[b * 3], cy = py - center[b * 3 + 1], cz = pz - center[b * 3 + 2];
      if (cx * cx + cy * cy + cz * cz > (Math.sqrt(best2) + radius[b]) ** 2) continue;
      for (let q = b * groupSize; q < (b + 1) * groupSize; q++) {
        const dx = px - points[3 * q], dy = py - points[3 * q + 1], dz = pz - points[3 * q + 2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best2) {
          best2 = d2;
          best.from = p;
          best.to = q;
        }
      }
    }
  }
  best.distance = Math.sqrt(best2) - offset;
  return best;
}

/** Distance between each base coil and all other coils. */
export function coilDistanceTerm(s: CoilState, limit: number, penalty: LimitPenalty): number {
  const others = keepOut(s.allPts, s.nSeg);
  const share = 1.0 / (s.nSeg * s.nSeg);
  return distanceTerm(s.allPts, s.gradAllPts, s.nBase, s.nSeg, others, s.gradAllPts, limit, share, penalty);
}

/** Distance between the base coils and the plasma. */
export function plasmaDistanceTerm(s: CoilState, plasma: KeepOut, limit: number, penalty: LimitPenalty): number {
  const share = 1.0 / (s.nSeg * plasma.groupSize);
  return distanceTerm(s.basePts, s.gradBasePts, s.nBase, s.nSeg, plasma, null, limit, share, penalty);
}

/** Second derivatives of the target field on the axis along the normal n, twice, for the field components along n and b. */
export interface AxisSecondDerivatives {
  /** n and b on the axis, three numbers per point. */
  normals: Float64Array;
  binormals: Float64Array;
  nnn: Float64Array;
  nnb: Float64Array;
  /** Sum of the squares of the numbers in which nnn and nnb appear, over the points. */
  norm2: number;
}

/**
 * Relative squared error of the second derivatives of the coil field on the axis. Outside the coils the field has no
 * curl and no divergence. With the gradient known along the axis only two of its second derivatives are free, and
 * each error in them shows in four of the 27 numbers. Adds weight times the gradient of the error.
 */
export function axisSecondTerm(
  axisPoints: Float64Array,
  target: AxisSecondDerivatives,
  weight: number,
  pref: number,
  pts: Float64Array,
  tangents: Float64Array,
  step: number,
  gradPts: Float64Array,
  gradTangents: Float64Array
): { error2: number; dScale: number } {
  let error2 = 0.0, dScale = 0.0;
  const { normals, binormals } = target;
  for (let p = 0; p < axisPoints.length; p += 3) {
    const px = axisPoints[p], py = axisPoints[p + 1], pz = axisPoints[p + 2];
    const nx = normals[p], ny = normals[p + 1], nz = normals[p + 2];
    const bx = binormals[p], by = binormals[p + 1], bz = binormals[p + 2];
    let sn = 0.0, sb = 0.0;
    for (let i = 0; i < pts.length; i += step) {
      const lx = tangents[i], ly = tangents[i + 1], lz = tangents[i + 2];
      const dx = px - pts[i], dy = py - pts[i + 1], dz = pz - pts[i + 2];
      const invR2 = 1.0 / (dx * dx + dy * dy + dz * dz);
      const invR5 = invR2 * invR2 * Math.sqrt(invR2);
      const nd = nx * dx + ny * dy + nz * dz;
      const f = invR5 * (15.0 * nd * nd * invR2 - 3.0);
      // n . (L x d) and b . (L x d), and b . (L x n)
      const wx = ly * dz - lz * dy, wy = lz * dx - lx * dz, wz = lx * dy - ly * dx;
      sn += f * (nx * wx + ny * wy + nz * wz);
      sb +=
        f * (bx * wx + by * wy + bz * wz) -
        6.0 * nd * invR5 * (bx * (ly * nz - lz * ny) + by * (lz * nx - lx * nz) + bz * (lx * ny - ly * nx));
    }
    const k = p / 3;
    const [en, eb] = [pref * sn - target.nnn[k], pref * sb - target.nnb[k]];
    error2 += (4.0 * (en * en + eb * eb)) / target.norm2;
    const c = (8.0 * weight * pref) / target.norm2;
    dScale += c * (en * sn + eb * sb);
    // One direction q holds both errors: the sum is q . (second derivative of the field along n)
    const qx = c * (en * nx + eb * bx), qy = c * (en * ny + eb * by), qz = c * (en * nz + eb * bz);
    const mx = ny * qz - nz * qy, my = nz * qx - nx * qz, mz = nx * qy - ny * qx;
    for (let i = 0; i < pts.length; i += step) {
      const lx = tangents[i], ly = tangents[i + 1], lz = tangents[i + 2];
      const dx = px - pts[i], dy = py - pts[i + 1], dz = pz - pts[i + 2];
      const invR2 = 1.0 / (dx * dx + dy * dy + dz * dz);
      const invR5 = invR2 * invR2 * Math.sqrt(invR2);
      const nd = nx * dx + ny * dy + nz * dz;
      const f = invR5 * (15.0 * nd * nd * invR2 - 3.0);
      const h = 6.0 * nd * invR5;
      gradTangents[i] += f * (dy * qz - dz * qy) - h * mx;
      gradTangents[i + 1] += f * (dz * qx - dx * qz) - h * my;
      gradTangents[i + 2] += f * (dx * qy - dy * qx) - h * mz;
      // u = q x L
      const ux = qy * lz - qz * ly, uy = qz * lx - qx * lz, uz = qx * ly - qy * lx;
      const ud = ux * dx + uy * dy + uz * dz;
      const un = lx * mx + ly * my + lz * mz;
      const alongN = invR5 * (30.0 * ud * nd * invR2 - 6.0 * un);
      const radial = 15.0 * invR5 * invR2 * (ud + 2.0 * un * nd - 7.0 * ud * nd * nd * invR2);
      gradPts[i] -= f * ux + alongN * nx + radial * dx;
      gradPts[i + 1] -= f * uy + alongN * ny + radial * dy;
      gradPts[i + 2] -= f * uz + alongN * nz + radial * dz;
    }
  }
  return { error2, dScale };
}

/**
 * Force per length |I t x B| on the base coils from the field of all other coils, at the points used for the field.
 * fieldPref * r' is the source strength of a point and current the coil current. Returns the largest force and
 * the derivative along the current. The force of a coil on itself is left out.
 */
export function forceTerm(
  s: CoilState,
  fieldPref: number,
  current: number,
  limit: number,
  penalty: LimitPenalty
): { largest: number; dScale: number } {
  const { allPts: pts, allD1: d1, gradAllPts, gradAllD1, nBase, nSeg } = s;
  const share = s.fieldEvery / (nBase * nSeg);
  const step = 3 * s.fieldEvery;
  let largest = 0.0;
  let dScale = 0.0;
  for (let p = 0; p < nBase * nSeg; p += s.fieldEvery) {
    const i = 3 * p;
    const first = Math.floor(p / nSeg) * nSeg * 3;
    const last = first + nSeg * 3;
    const px = pts[i], py = pts[i + 1], pz = pts[i + 2];
    let bx = 0.0, by = 0.0, bz = 0.0;
    for (let j = 0; j < pts.length; j += step) {
      if (j === first) j = last;
      if (j >= pts.length) break;
      const dx = px - pts[j], dy = py - pts[j + 1], dz = pz - pts[j + 2];
      const r2 = dx * dx + dy * dy + dz * dz;
      const f = fieldPref / (r2 * Math.sqrt(r2));
      bx += f * (d1[j + 1] * dz - d1[j + 2] * dy);
      by += f * (d1[j + 2] * dx - d1[j] * dz);
      bz += f * (d1[j] * dy - d1[j + 1] * dx);
    }
    const speed = Math.hypot(d1[i], d1[i + 1], d1[i + 2]);
    const tx = d1[i] / speed, ty = d1[i + 1] / speed, tz = d1[i + 2] / speed;
    const fx = current * (ty * bz - tz * by), fy = current * (tz * bx - tx * bz), fz = current * (tx * by - ty * bx);
    const force = Math.hypot(fx, fy, fz);
    largest = Math.max(largest, force);
    const d = penalty.add(p, force / limit - 1.0, share) / limit;
    if (d === 0.0) continue;
    dScale += 2.0 * d * force;
    // Derivatives with respect to B, the unit tangent t, and then r'
    const a = (d * current) / force;
    const ux = a * (fy * tz - fz * ty), uy = a * (fz * tx - fx * tz), uz = a * (fx * ty - fy * tx);
    const vx = a * (by * fz - bz * fy), vy = a * (bz * fx - bx * fz), vz = a * (bx * fy - by * fx);
    const along = vx * tx + vy * ty + vz * tz;
    gradAllD1[i] += (vx - along * tx) / speed;
    gradAllD1[i + 1] += (vy - along * ty) / speed;
    gradAllD1[i + 2] += (vz - along * tz) / speed;
    for (let j = 0; j < pts.length; j += step) {
      if (j === first) j = last;
      if (j >= pts.length) break;
      const dx = px - pts[j], dy = py - pts[j + 1], dz = pz - pts[j + 2];
      const lx = d1[j], ly = d1[j + 1], lz = d1[j + 2];
      const invR2 = 1.0 / (dx * dx + dy * dy + dz * dz);
      const f = fieldPref * invR2 * Math.sqrt(invR2);
      // u . (r' x d) = r' . (d x u) = d . (u x r')
      const cx = dy * uz - dz * uy, cy = dz * ux - dx * uz, cz = dx * uy - dy * ux;
      gradAllD1[j] += f * cx;
      gradAllD1[j + 1] += f * cy;
      gradAllD1[j + 2] += f * cz;
      const radial = 3.0 * invR2 * (lx * cx + ly * cy + lz * cz);
      const gx = f * (uy * lz - uz * ly - radial * dx);
      const gy = f * (uz * lx - ux * lz - radial * dy);
      const gz = f * (ux * ly - uy * lx - radial * dz);
      gradAllPts[i] += gx;
      gradAllPts[i + 1] += gy;
      gradAllPts[i + 2] += gz;
      gradAllPts[j] -= gx;
      gradAllPts[j + 1] -= gy;
      gradAllPts[j + 2] -= gz;
    }
  }
  return { largest, dScale };
}
