/** Plasma surfaces from VMEC files, and the coil target of a surface without a near-axis expansion. */
import type { NearAxisFieldJetTarget } from "./fieldJetCoilSolver";
import { evaluateVmecSurface, type VmecBoundaryData } from "./vmecSurface";

export interface PlasmaSurface {
  name: string;
  slug: string;
  nfp: number;
  /** Boundary scaled to a major radius of 1 m. */
  boundary: VmecBoundaryData;
  /** Major radius of the original [m]. Coils are multiplied by it for download. */
  scale: number;
  /** Mean field along the centre line of the original [T], from the flux through the surface. */
  B0: number;
  /** Whether the plasma has pressure or current, whose field is left out. Null if the file does not say. */
  hasPlasmaField: boolean | null;
}

/** Surface from Fourier modes [m, n, rbc, zbs], R = sum rbc cos(m theta - n nfp phi). */
export function plasmaSurface(
  name: string,
  nfp: number,
  modes: number[][],
  phiedge: number,
  hasPlasmaField: boolean | null
): PlasmaSurface {
  const scale = modes.find(([m, n]) => m === 0 && n === 0)?.[2] ?? 0;
  if (!Number.isInteger(nfp) || nfp < 1 || nfp > 20) throw new Error("The file has no valid number of field periods.");
  if (!(scale > 0) || !modes.flat().every(Number.isFinite)) throw new Error("The file has no valid plasma boundary.");
  if (!modes.some(([m]) => m > 0)) throw new Error("The boundary in the file has no width.");
  const boundary: VmecBoundaryData = {
    r: 1,
    mpol: Math.max(...modes.map((mode) => mode[0])),
    ntor: Math.max(...modes.map((mode) => Math.abs(mode[1]))),
    lasym: false,
    phiedge: 0,
    curtor: 0,
    pressure_axis: 0,
    raxis_cc: [],
    zaxis_cs: [],
    max_R_error: 0,
    max_Z_error: 0,
    max_reconstruction_error: 0,
    rel_reconstruction_error: 0,
    toroidal_angle_converged: true,
    modes: modes.map(([m, n, r, z]) => [m, n, r / scale, z / scale]),
  };
  // Cross-section areas at fixed toroidal angle. The field is the flux over the area across the centre line
  const nTheta = 64, nPhi = 32, h = 1e-4;
  const { gamma, phi } = evaluateVmecSurface(boundary, nfp, nTheta, nPhi, false);
  let meanArea = 0, meanField = 0;
  for (let p = 0; p < nPhi; p++) {
    let area = 0;
    for (let t = 0; t < nTheta; t++) {
      const [i, j] = [3 * (p * nTheta + t), 3 * (p * nTheta + ((t + 1) % nTheta))];
      area += 0.5 * (Math.hypot(gamma[i], gamma[i + 1]) * gamma[j + 2] - Math.hypot(gamma[j], gamma[j + 1]) * gamma[i + 2]);
    }
    const [[R1, Z1], [R2, Z2]] = [centreLine(boundary, nfp, phi[p] - h), centreLine(boundary, nfp, phi[p] + h)];
    const tilt = (R1 + R2) / 2 / Math.hypot((R1 + R2) / 2, (R2 - R1) / (2 * h), (Z2 - Z1) / (2 * h));
    meanArea += Math.abs(area) / nPhi;
    meanField += Math.abs(phiedge) / (Math.abs(area) * tilt * scale * scale) / nPhi;
  }
  boundary.r = Math.sqrt(meanArea / Math.PI);
  const B0 = meanField;
  return { name, slug: name, nfp, boundary, scale, B0: B0 > 0 ? B0 : 1, hasPlasmaField };
}

/** Boundary of a VMEC input file (&INDATA with RBC(n,m) and ZBS(n,m)). */
export function parseVmecInput(text: string, name: string): PlasmaSurface {
  const body = text.replace(/!.*$/gm, "");
  const number = (s: string) => Number(s.replace(/d/i, "e"));
  const scalar = (key: string) => body.match(new RegExp(`\\b${key}\\s*=\\s*([^\\s,/]+)`, "i"))?.[1];
  if (/^\.?t/i.test(scalar("LASYM") ?? "f")) throw new Error(NOT_SYMMETRIC);
  const table = new Map<string, number[]>();
  for (const [, key, n, m, value] of body.matchAll(/\b(RBC|ZBS)\s*\(\s*([-+]?\d+)\s*,\s*(\d+)\s*\)\s*=\s*([-+\d.ed]+)/gi)) {
    const id = `${Number(m)},${Number(n)}`;
    const mode = table.get(id) ?? [Number(m), Number(n), 0, 0];
    mode[/rbc/i.test(key) ? 2 : 3] = number(value);
    table.set(id, mode);
  }
  const am = body.match(/\bAM\s*=\s*([-+\d.ed]+)/i)?.[1];
  const hasPlasmaField = number(scalar("CURTOR") ?? "0") !== 0 || number(am ?? "0") * number(scalar("PRES_SCALE") ?? "1") !== 0;
  return plasmaSurface(name, Number(scalar("NFP") ?? 1), [...table.values()], number(scalar("PHIEDGE") ?? "0"), hasPlasmaField);
}

const NOT_SYMMETRIC = "Only stellarator-symmetric plasmas are supported, and this file has LASYM = T.";

/** Outermost surface of a VMEC wout file in the classic netCDF format. */
export function parseWout(buffer: ArrayBuffer, name: string): PlasmaSurface {
  const view = new DataView(buffer);
  const magic = view.getUint32(0);
  if (magic === 0x89484446) {
    throw new Error("This wout file is in the netCDF-4 format, which the page cannot read. Use the VMEC input file.");
  }
  const version = magic & 0xff;
  if (magic >>> 8 !== 0x434446 || (version !== 1 && version !== 2)) throw new Error("This is not a VMEC wout file.");
  let at = 8; // after the magic number and the number of records
  const int = () => view.getInt32((at += 4) - 4);
  const text = () => {
    const n = int();
    const s = new TextDecoder().decode(new Uint8Array(buffer, at, n));
    at += Math.ceil(n / 4) * 4;
    return s;
  };
  const list = <T,>(item: () => T): T[] => {
    int(); // tag
    return Array.from({ length: int() }, item);
  };
  const SIZE = [0, 1, 1, 2, 4, 4, 8];
  const skipAttribute = () => {
    text();
    const type = int();
    const bytes = int() * SIZE[type];
    at += Math.ceil(bytes / 4) * 4;
  };
  const dims = list(() => (text(), int()));
  list(skipAttribute);
  const variables = new Map(
    list(() => {
      const key = text();
      const shape = Array.from({ length: int() }, () => dims[int()]);
      list(skipAttribute);
      const type = int();
      int(); // size in bytes
      const begin = version === 1 ? view.getUint32((at += 4) - 4) : Number(view.getBigUint64((at += 8) - 8));
      return [key, { shape, type, begin }] as const;
    })
  );
  const read = (key: string, lastRow = false): number[] => {
    const v = variables.get(key);
    if (!v) throw new Error(`The wout file has no ${key}.`);
    const width = v.shape[v.shape.length - 1] ?? 1;
    const count = lastRow ? width : v.shape.reduce((a, b) => a * b, 1);
    const from = lastRow ? v.shape.slice(0, -1).reduce((a, b) => a * b, 1) * width - width : 0;
    return Array.from({ length: count }, (_, i) => {
      const p = v.begin + (from + i) * SIZE[v.type];
      return v.type === 6 ? view.getFloat64(p) : v.type === 5 ? view.getFloat32(p) : view.getInt32(p);
    });
  };
  const optional = (key: string) => (variables.has(key) ? read(key) : []);
  if (optional("lasym__logical__")[0]) throw new Error(NOT_SYMMETRIC);
  const nfp = read("nfp")[0];
  const [xm, xn, r, z] = [read("xm"), read("xn"), read("rmnc", true), read("zmns", true)];
  const phi = optional("phi");
  const plasma = [...optional("presf"), ...optional("ctor")];
  return plasmaSurface(
    name,
    nfp,
    xm.map((m, k) => [m, Math.round(xn[k] / nfp), r[k], z[k]]),
    phi[phi.length - 1] ?? 0,
    plasma.length ? plasma.some((v) => Math.abs(v) > 1e-6) : null
  );
}

/** R and Z of the line through the middle of the surface, from the modes with m = 0. */
function centreLine(boundary: VmecBoundaryData, nfp: number, phi: number): [number, number] {
  let R = 0, Z = 0;
  for (const [m, n, r, z] of boundary.modes) {
    if (m !== 0) continue;
    R += r * Math.cos(n * nfp * phi);
    Z -= z * Math.sin(n * nfp * phi);
  }
  return [R, Z];
}

/**
 * Coil target of a surface. The first circles lie around its centre line, and the coil current follows from
 * B = 1 T there. The field on the centre line is only a direction and must not be used as an objective.
 */
export function surfaceCoilTarget(s: PlasmaSurface): NearAxisFieldJetTarget {
  const n = 36;
  const period = (2 * Math.PI) / s.nfp;
  const make = (size: number) => new Float64Array(size * n);
  const target = {
    phi: make(1), axisPoints: make(3), axisNormals: make(3), axisBinormals: make(3), BTarget: make(3), gradBTarget: make(9),
  };
  const centre = (phi: number): number[] => {
    const [R, Z] = centreLine(s.boundary, s.nfp, phi);
    return [R * Math.cos(phi), R * Math.sin(phi), Z];
  };
  const h = 1e-4;
  let axisLength = 0;
  for (let i = 0; i < n; i++) {
    const phi = (i * period) / n;
    const [a, b] = [centre(phi - h), centre(phi + h)];
    const d = b.map((v, k) => (v - a[k]) / (2 * h));
    const speed = Math.hypot(...d);
    axisLength += (speed * period * s.nfp) / n;
    const t = d.map((v) => v / speed);
    // Vertical direction without its part along the centre line, then the outward one
    const up = t.map((v, k) => (k === 2 ? 1 : 0) - v * t[2]);
    const size = Math.hypot(...up);
    const b3 = up.map((v) => v / size);
    const normal = [t[1] * b3[2] - t[2] * b3[1], t[2] * b3[0] - t[0] * b3[2], t[0] * b3[1] - t[1] * b3[0]];
    target.phi[i] = phi;
    target.axisPoints.set(centre(phi), 3 * i);
    target.axisNormals.set(normal, 3 * i);
    target.axisBinormals.set(b3, 3 * i);
    target.BTarget.set(t, 3 * i);
  }
  return { name: s.name, slug: s.slug, nfp: s.nfp, B0: 1, axisLength, ...target, plasmaRadius: surfaceReach(s), plasmaBoundary: s.boundary };
}

/** Largest distance from the centre line to the surface, both at the same toroidal angle. */
export function surfaceReach(s: PlasmaSurface): number {
  const nTheta = 48, nPhi = 24;
  const { gamma } = evaluateVmecSurface(s.boundary, s.nfp, nTheta, nPhi, false);
  let reach = 0;
  for (let p = 0; p < nPhi; p++) {
    const [R, Z] = centreLine(s.boundary, s.nfp, (2 * Math.PI * p) / s.nfp / nPhi);
    for (let t = 0; t < nTheta; t++) {
      const i = 3 * (p * nTheta + t);
      reach = Math.max(reach, Math.hypot(Math.hypot(gamma[i], gamma[i + 1]) - R, gamma[i + 2] - Z));
    }
  }
  return reach;
}
