/** Display rules and wording for computed results. Nothing here changes a computed value. */
import type { VmecBoundaryData } from "./vmecSurface";

/** Smallest coil-coil or coil-plasma gap that leaves room for a real coil. */
export const MIN_COIL_GAP_M = 0.05;

/** Largest accepted boundary fit error relative to the minor radius. */
export const MAX_BOUNDARY_FIT_ERROR = 0.02;

/** Below this radius there is no flux surface to report. */
export const MIN_USABLE_RADIUS_M = 0.001;

export function coilBuildProblem(coilGap: number, plasmaGap: number | null): string | null {
  const parts: string[] = [];
  if (coilGap < MIN_COIL_GAP_M) {
    parts.push(`Neighbouring coils come within ${(1000 * coilGap).toFixed(1)} mm of each other.`);
  }
  if (plasmaGap !== null && plasmaGap < MIN_COIL_GAP_M) {
    parts.push(`A coil comes within ${(1000 * plasmaGap).toFixed(1)} mm of the plasma.`);
  }
  if (parts.length === 0) return null;
  parts.push(`A real coil needs a gap of at least ${1000 * MIN_COIL_GAP_M} mm.`);
  return parts.join(" ");
}

export function boundaryFitProblem(boundary: VmecBoundaryData): string | null {
  const maxErr =
    boundary.max_reconstruction_error ??
    Math.hypot(boundary.max_R_error ?? 0, boundary.max_Z_error ?? 0);
  const relErr = boundary.rel_reconstruction_error ?? (boundary.r > 0 ? maxErr / boundary.r : 0);
  if (!(relErr > MAX_BOUNDARY_FIT_ERROR)) return null;
  return `The stored plasma boundary is wrong by up to ${(100 * relErr).toFixed(1)}% of the minor radius (${(1000 * maxErr).toFixed(2)} mm). The limit is ${100 * MAX_BOUNDARY_FIT_ERROR}%.`;
}

/** NEARAX sign convention: d2V/dpsi2 < 0 is a magnetic well. */
export function wellText(d2VolumeDPsi2: number): string {
  const value = `${d2VolumeDPsi2 > 0 ? "+" : ""}${d2VolumeDPsi2.toExponential(2)}`;
  if (d2VolumeDPsi2 === 0) return value;
  return `${value} (${d2VolumeDPsi2 < 0 ? "well" : "hill"})`;
}

export function mercierText(p2: number | null | undefined, dMercTimesR2: number): string {
  return p2 === 0 ? "no pressure" : dMercTimesR2.toExponential(2);
}

/** Notes shown above the results. Pass p2 = null when no Mercier number is shown. */
export function plasmaNotes(I2: number | null | undefined, p2: number | null | undefined): string[] {
  const notes: string[] = [];
  if (I2) {
    notes.push(
      `There is a plasma current on the axis (I2 = ${I2.toPrecision(3)} T/m). Coils alone do not produce the field of this current.`
    );
  }
  if (p2 === 0) {
    notes.push("There is no pressure (p2 = 0), so the Mercier stability number DMerc r^2 has no meaning.");
  }
  return notes;
}

/** Coil pages: what a plasma current or pressure means for the fitted coils. */
export function coilCurrentNote(I2: number): string {
  return `This design has a plasma current on the axis (I2 = ${I2.toPrecision(4)} T/m). Coils outside the plasma cannot make the part of the field gradient that this current causes on the axis, so that part is removed from the target. The rest of the field of the plasma current is not subtracted.`;
}

export function coilPressureNote(p2: number): string {
  return `This design has pressure (p2 = ${p2.toExponential(2)} Pa/m^2). The filament coils are fitted to the field and its gradient on the axis, and pressure does not appear in either. The field made by the currents that pressure drives in the plasma is not subtracted. Check the coils with a free-boundary equilibrium calculation.`;
}

export function windingSurfaceNote(I2: number, p2: number): string {
  const parts = [
    ...(I2 ? [`a plasma current on the axis (I2 = ${I2.toPrecision(4)} T/m)`] : []),
    ...(p2 ? [`pressure (p2 = ${p2.toExponential(2)} Pa/m^2)`] : []),
  ];
  return `This design has ${parts.join(" and ")}. The fit assumes that the coils alone make the field and does not add the field of the currents in the plasma. Check the coils with a free-boundary equilibrium calculation.`;
}

export function hasUsableRadius(radius: number): boolean {
  return radius >= MIN_USABLE_RADIUS_M;
}

export function nameWithPeriods(name: string, nfp: number): string {
  return /nfp\s*=\s*\d/.test(name) ? name : `${name} (nfp=${nfp})`;
}

const PLAIN_NAMES: Record<string, string> = {
  r_singularity: "Singularity radius (m)",
  max_elongation: "Max elongation",
  B20_variation: "B20 variation (T/m^2)",
  DMerc_times_r2: "Mercier DMerc r^2",
  min_L_grad_B: "Min. field-gradient length (m)",
  L_grad_grad_B: "Field second-gradient length (m)",
  axis_length: "Axis length (m)",
  min_R0: "Min. axis major radius (m)",
};

/** Readable name of a stored quantity. rc1 is the cos(1 nfp phi) term of the axis R. */
export function plainName(key: string): string {
  const axis = /^(rc|zs)(\d)$/.exec(key);
  if (axis) return `Axis ${axis[1] === "rc" ? "R" : "Z"}, n=${axis[2]}`;
  return PLAIN_NAMES[key] ?? key;
}
