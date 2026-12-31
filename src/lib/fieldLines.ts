/**
 * Field lines of a set of coils in vacuum. The field is computed once on planes of constant toroidal angle and
 * interpolated there with cubic polynomials. The steps of the integrator land on the same planes, so nothing is
 * interpolated along the torus.
 */

import type { VmecBoundaryData } from "./vmecSurface";

export interface TracedCoil {
  /** Closed curve, points evenly spaced in its parameter. */
  points: ArrayLike<number>;
  currentA: number;
}

export interface FieldLineRequest {
  coils: TracedCoil[];
  nfp: number;
  boundary: VmecBoundaryData;
  /** Space around the plasma to look at [m]. Must stay clear of the coils. */
  margin: number;
  lines?: number;
  turns?: number;
}

/** Points R, Z of a line in the planes at the start and in the middle of a field period. */
export interface FieldLine {
  start: Float64Array;
  middle: Float64Array;
  /** Distance from the axis where the line starts [m]. */
  from: number;
  /** Mean minor radius [m], from the area inside the points. */
  radius: number;
  /** Turns around the axis per turn around the torus. */
  iota: number;
  /** The line stayed in the space around the plasma for all turns. */
  closed: boolean;
}

/** Mean radius [m] out to which every line stays, or null if even the first one leaves. */
export function closedRadius(lines: FieldLine[]): number | null {
  let radius: number | null = null;
  for (const line of [...lines].sort((a, b) => a.from - b.from)) {
    if (!line.closed) break;
    radius = Math.max(radius ?? 0, line.radius);
  }
  return radius;
}

export interface FieldLineSetup {
  nfp: number;
  axis: { start: [number, number]; middle: [number, number] } | null;
  /** Plasma section in the two planes, R, Z in turn. */
  plasma: { start: Float64Array; middle: Float64Array };
  plasmaRadius: number;
  /** Turns around the torus for which each line is followed. */
  turns: number;
  /** Largest relative error of the interpolated field inside the plasma, against the full sum over the coils. */
  fieldError: number;
}

/** Integrator steps per field period. The field is needed at each step and half way. */
const STEPS = 32;
const PLANES = 2 * STEPS;
const GRID = 44;
const TWO_PI = 2 * Math.PI;

/** Field [T] at a point as the full sum over the coils. */
export function coilField(coils: TracedCoil[]): (x: number, y: number, z: number, out: Float64Array) => void {
  const parts: number[] = [];
  for (const { points: p, currentA } of coils) {
    const m = p.length / 3;
    for (let i = 0; i < m; i++) {
      const at = (o: number, k: number) => p[3 * ((i + o + m) % m) + k];
      const slope = (k: number) =>
        (45 * (at(1, k) - at(-1, k)) - 9 * (at(2, k) - at(-2, k)) + at(3, k) - at(-3, k)) / 60;
      parts.push(at(0, 0), at(0, 1), at(0, 2), ...[0, 1, 2].map((k) => 1e-7 * currentA * slope(k)));
    }
  }
  const s = Float64Array.from(parts);
  return (x, y, z, out) => {
    let bx = 0, by = 0, bz = 0;
    for (let i = 0; i < s.length; i += 6) {
      const dx = x - s[i], dy = y - s[i + 1], dz = z - s[i + 2];
      const r2 = dx * dx + dy * dy + dz * dz;
      const f = 1 / (r2 * Math.sqrt(r2));
      bx += f * (s[i + 4] * dz - s[i + 5] * dy);
      by += f * (s[i + 5] * dx - s[i + 3] * dz);
      bz += f * (s[i + 3] * dy - s[i + 4] * dx);
    }
    out[0] = bx;
    out[1] = by;
    out[2] = bz;
  };
}

function plasmaSection(b: VmecBoundaryData, nfpPhi: number, n = 96): Float64Array {
  const out = new Float64Array(2 * n);
  for (let i = 0; i < n; i++)
    for (const [m, mode, rbc, zbs] of b.modes) {
      const angle = (m * TWO_PI * i) / n - mode * nfpPhi;
      out[2 * i] += rbc * Math.cos(angle);
      out[2 * i + 1] += zbs * Math.sin(angle);
    }
  return out;
}

const areaOf = (p: Float64Array): number => {
  let sum = 0;
  for (let i = 0; i < p.length; i += 2) {
    const j = (i + 2) % p.length;
    sum += 0.5 * (p[i] * p[j + 1] - p[j] * p[i + 1]);
  }
  return Math.abs(sum);
};

/** Weights of the cubic polynomial through the points -1, 0, 1, 2. */
function cubic(t: number, w: Float64Array): void {
  w[0] = (-t * (t - 1) * (t - 2)) / 6;
  w[1] = ((t + 1) * (t - 1) * (t - 2)) / 2;
  w[2] = (-(t + 1) * t * (t - 2)) / 2;
  w[3] = ((t + 1) * t * (t - 1)) / 6;
}

/**
 * Prepares the field and finds the axis. The function that comes back traces line number k. The numbers start in the
 * middle and fill the gaps, so that the first lines already show the whole region.
 */
export function prepareFieldLines(request: FieldLineRequest): { setup: FieldLineSetup; trace: (k: number) => FieldLine; lines: number } {
  const { coils, nfp, boundary, margin, lines = 24, turns = 150 } = request;
  const field = coilField(coils);
  const h = TWO_PI / nfp / STEPS;

  // dR/dphi and dZ/dphi on each plane. Stellarator symmetry gives the second half of the period.
  const corner = new Float64Array(PLANES * 4);
  const slopes = new Float64Array(PLANES * GRID * GRID * 2);
  const b = new Float64Array(3);
  const slopeAt = (R: number, Z: number, phi: number, out: Float64Array, at: number) => {
    const [c, s] = [Math.cos(phi), Math.sin(phi)];
    field(R * c, R * s, Z, b);
    const f = R / (c * b[1] - s * b[0]);
    out[at] = f * (c * b[0] + s * b[1]);
    out[at + 1] = f * b[2];
  };
  for (let p = 0; p <= PLANES / 2; p++) {
    const phi = (p * h) / 2;
    const section = plasmaSection(boundary, nfp * phi);
    let [r0, r1, z0, z1] = [Infinity, -Infinity, Infinity, -Infinity];
    for (let i = 0; i < section.length; i += 2) {
      r0 = Math.min(r0, section[i]);
      r1 = Math.max(r1, section[i]);
      z0 = Math.min(z0, section[i + 1]);
      z1 = Math.max(z1, section[i + 1]);
    }
    r0 = Math.max(r0 - margin, 0.2 * r0);
    const [dr, dz] = [(r1 + margin - r0) / (GRID - 1), (z1 - z0 + 2 * margin) / (GRID - 1)];
    z0 -= margin;
    corner.set([r0, z0, 1 / dr, 1 / dz], 4 * p);
    const q = (PLANES - p) % PLANES;
    corner.set([r0, -(z0 + (GRID - 1) * dz), 1 / dr, 1 / dz], 4 * q);
    for (let i = 0; i < GRID; i++)
      for (let j = 0; j < GRID; j++) {
        const at = 2 * ((p * GRID + i) * GRID + j);
        slopeAt(r0 + i * dr, z0 + j * dz, phi, slopes, at);
        if (q === p) continue;
        const twin = 2 * ((q * GRID + i) * GRID + GRID - 1 - j);
        slopes[twin] = -slopes[at];
        slopes[twin + 1] = slopes[at + 1];
      }
  }

  const [wr, wz] = [new Float64Array(4), new Float64Array(4)];
  /** False outside the space around the plasma. */
  const lookUp = (R: number, Z: number, plane: number, out: Float64Array): boolean => {
    const p = plane % PLANES;
    const x = (R - corner[4 * p]) * corner[4 * p + 2];
    const y = (Z - corner[4 * p + 1]) * corner[4 * p + 3];
    if (!(x >= 0 && y >= 0 && x <= GRID - 1 && y <= GRID - 1)) return false;
    const i = Math.min(Math.max(Math.floor(x), 1), GRID - 3);
    const j = Math.min(Math.max(Math.floor(y), 1), GRID - 3);
    cubic(x - i, wr);
    cubic(y - j, wz);
    let [u, v] = [0, 0];
    for (let a = 0; a < 4; a++) {
      const row = 2 * ((p * GRID + i - 1 + a) * GRID + j - 1);
      let [su, sv] = [0, 0];
      for (let c = 0; c < 4; c++) {
        su += wz[c] * slopes[row + 2 * c];
        sv += wz[c] * slopes[row + 2 * c + 1];
      }
      u += wr[a] * su;
      v += wr[a] * sv;
    }
    out[0] = u;
    out[1] = v;
    return true;
  };

  const [k1, k2, k3, k4] = [0, 1, 2, 3].map(() => new Float64Array(2));
  /** One Runge-Kutta step of fourth order. */
  const step = (y: [number, number], i: number): boolean => {
    const p = 2 * i;
    const [R, Z] = y;
    if (!lookUp(R, Z, p, k1)) return false;
    if (!lookUp(R + (h / 2) * k1[0], Z + (h / 2) * k1[1], p + 1, k2)) return false;
    if (!lookUp(R + (h / 2) * k2[0], Z + (h / 2) * k2[1], p + 1, k3)) return false;
    if (!lookUp(R + h * k3[0], Z + h * k3[1], p + 2, k4)) return false;
    y[0] = R + (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
    y[1] = Z + (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
    return true;
  };

  // The axis comes back to itself after one period. Newton's method finds it from the middle of the plasma.
  const afterPeriod = (R: number, Z: number): [number, number] => {
    const y: [number, number] = [R, Z];
    for (let i = 0; i < STEPS; i++) if (!step(y, i)) return [Number.NaN, Number.NaN];
    return y;
  };
  const middleOf = (p: Float64Array): [number, number] => {
    let [R, Z] = [0, 0];
    for (let i = 0; i < p.length; i += 2) {
      R += (2 * p[i]) / p.length;
      Z += (2 * p[i + 1]) / p.length;
    }
    return [R, Z];
  };
  const plasma = { start: plasmaSection(boundary, 0), middle: plasmaSection(boundary, Math.PI) };
  const plasmaRadius = Math.sqrt(areaOf(plasma.start) / Math.PI);
  // Lines turn around the axis only where the trace of the map over one period is below 2. Other points that come
  // back to themselves are the crossings between islands, so then the search starts again from another place.
  const centre = middleOf(plasma.start);
  let guess = centre;
  let found = false;
  for (const shift of [0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9]) {
    guess = [centre[0] + shift * plasmaRadius, centre[1]];
    for (let round = 0; round < 15 && !found; round++) {
      const d = 1e-4;
      const [R, Z] = guess;
      const [end, right, left, up, down] = [
        afterPeriod(R, Z), afterPeriod(R + d, Z), afterPeriod(R - d, Z), afterPeriod(R, Z + d), afterPeriod(R, Z - d),
      ];
      const a = (right[0] - left[0]) / (2 * d) - 1, e = (up[0] - down[0]) / (2 * d);
      const c = (right[1] - left[1]) / (2 * d), g = (up[1] - down[1]) / (2 * d) - 1;
      const [u, v] = [end[0] - R, end[1] - Z];
      const miss = Math.hypot(u, v);
      if (!Number.isFinite(miss) || (miss < 1e-9 && Math.abs(a + g + 2) >= 2)) break;
      found = miss < 1e-9;
      const det = a * g - e * c;
      guess = [R - (g * u - e * v) / det, Z - (a * v - c * u) / det];
    }
    if (found) break;
  }
  const axis: [number, number][] = [];
  if (found) {
    const y: [number, number] = [guess[0], guess[1]];
    axis.push([y[0], y[1]]);
    for (let i = 0; i < STEPS && step(y, i); i++) axis.push([y[0], y[1]]);
  }
  const hasAxis = axis.length === STEPS + 1;

  // Compare with the full sum at fixed points inside the plasma
  let fieldError = 0;
  const [near, exact] = [new Float64Array(2), new Float64Array(2)];
  for (let k = 0; k < 60; k++) {
    const p = (k * 7) % PLANES;
    const section = plasmaSection(boundary, (nfp * p * h) / 2);
    const [cR, cZ] = middleOf(section);
    const i = 2 * ((k * 37) % (section.length / 2));
    const depth = Math.sqrt((k + 0.5) / 60);
    const [R, Z] = [cR + depth * (section[i] - cR), cZ + depth * (section[i + 1] - cZ)];
    slopeAt(R, Z, (p * h) / 2, exact, 0);
    if (!lookUp(R, Z, p, near)) continue;
    // The slopes are field ratios times R, so this is the error of the field direction
    fieldError = Math.max(fieldError, Math.hypot(near[0] - exact[0], near[1] - exact[1]) / Math.hypot(R, exact[0], exact[1]));
  }

  const setup: FieldLineSetup = {
    nfp,
    axis: hasAxis ? { start: axis[0], middle: axis[STEPS / 2] } : null,
    plasma,
    plasmaRadius,
    turns,
    fieldError,
  };

  // Start on the outer side of the axis, out to the plasma edge and the free space behind it
  const reach = Math.max(...plasma.start.filter((_, i) => i % 2 === 0)) + 0.9 * margin - guess[0];
  const order: number[] = [];
  for (let gap = 2 ** Math.ceil(Math.log2(lines)); gap >= 1; gap /= 2)
    for (let k = gap; k <= lines; k += gap) if (!order.includes(k)) order.push(k);

  const trace = (k: number): FieldLine => {
    const from = (reach * order[k]) / lines;
    const y: [number, number] = [guess[0] + from, guess[1]];
    const periods = turns * nfp;
    const start = new Float64Array(2 * periods);
    const middle = new Float64Array(2 * periods);
    let [turned, last, done] = [0, 0, 0];
    let closed = hasAxis;
    trip: for (; closed && done < periods; done++) {
      start[2 * done] = y[0];
      start[2 * done + 1] = y[1];
      for (let i = 0; i < STEPS; i++) {
        if (!step(y, i)) {
          closed = false;
          break trip;
        }
        const o = axis[i + 1];
        const angle = Math.atan2(y[1] - o[1], y[0] - o[0]);
        const change = angle - last;
        turned += change - TWO_PI * Math.round(change / TWO_PI);
        last = angle;
        if (i === STEPS / 2 - 1) {
          middle[2 * done] = y[0];
          middle[2 * done + 1] = y[1];
        }
      }
    }
    const points = Array.from({ length: done }, (_, i) => [start[2 * i], start[2 * i + 1]]);
    points.sort((p, q) => Math.atan2(p[1] - guess[1], p[0] - guess[0]) - Math.atan2(q[1] - guess[1], q[0] - guess[0]));
    return {
      start: start.slice(0, 2 * done),
      middle: middle.slice(0, 2 * done),
      from,
      radius: Math.sqrt(areaOf(Float64Array.from(points.flat())) / Math.PI),
      iota: turned / TWO_PI / (done / nfp),
      closed,
    };
  };
  return { setup, trace, lines: hasAxis ? lines : 0 };
}
