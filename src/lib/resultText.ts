/** Display rules and wording for computed results. Nothing here changes a computed value. */
import type { VmecBoundaryData } from "./vmecSurface";

/**
 * This site's spacing rule: smallest distance between coil centre lines, and from a centre line to the
 * plasma. It takes no account of conductor size or supports.
 */
export const MIN_COIL_GAP_M = 0.05;

/** Largest accepted boundary fit error relative to the minor radius. */
export const MAX_BOUNDARY_FIT_ERROR = 0.02;

/** Below this radius there is no flux surface to report. */
export const MIN_USABLE_RADIUS_M = 0.001;

/**
 * Spacing check of a coil set. `otherWarnings` holds every solver warning that the spacing text does not
 * already state, so that a field error is still shown when the spacing rule fails.
 */
export function coilSpacing(coilGap: number, plasmaGap: number | null, warnings: string[]) {
  const parts: string[] = [];
  const stated: string[] = [];
  if (coilGap < MIN_COIL_GAP_M) {
    parts.push(`Neighbouring coil centre lines come within ${(1000 * coilGap).toFixed(1)} mm of each other.`);
    stated.push("Minimum coil-to-coil gap");
  }
  if (plasmaGap !== null && plasmaGap < MIN_COIL_GAP_M) {
    parts.push(
      plasmaGap > 0
        ? `A coil centre line comes within ${(1000 * plasmaGap).toFixed(1)} mm of the plasma.`
        : "A coil passes through the plasma."
    );
    stated.push("Minimum coil-to-plasma gap");
  }
  if (parts.length) parts.push("The rule takes no account of conductor size or supports.");
  return {
    problem: parts.length ? parts.join(" ") : null,
    otherWarnings: warnings.filter((w) => !stated.some((start) => w.startsWith(start))),
  };
}

/** The one line that says how good the filament coils are. */
export function coilVerdict(r: {
  failsSpacing: boolean;
  /** excess: how far the value is beyond its limit, as a fraction. */
  limits: { label: string; met: boolean; excess: number }[];
  /** B.n/B on the surface, or null without a valid surface. */
  bnOverB: number | null;
  axisError: number;
  gradientError: number;
  /** Set if the search found nothing better than what it started from. */
  unchangedFrom?: "circles" | "coils" | null;
}): { good: boolean; text: string } {
  const missed = r.limits.filter((l) => !l.met).map((l) => (Number.isFinite(l.excess) ? `${l.label} by ${(100 * l.excess).toFixed(0)} %` : l.label));
  const far = (r.bnOverB ?? 0) > 0.05 || r.axisError > 0.03 || r.gradientError > 0.15;
  const limits = missed.length
    ? `Limits not met: ${missed.join(", ")}.`
    : r.limits.length
      ? "All limits met."
      : "No limits are switched on.";
  const field =
    r.bnOverB === null
      ? `Field error on the axis ${(100 * r.axisError).toFixed(2)} %.`
      : `B·n/B ${(100 * r.bnOverB).toFixed(2)} %.`;
  const start =
    r.unchangedFrom === "circles"
      ? "These are still the circles at the start."
      : r.unchangedFrom === "coils"
        ? "These are still the coils you continued from."
        : "";
  return {
    good: !r.failsSpacing && missed.length === 0 && !far,
    text: [r.failsSpacing ? SPACING_RULE_FAILED : "", limits, field, far ? "The field is not close to the target." : "", start]
      .filter(Boolean)
      .join(" "),
  };
}

/** Only changes that gave closed lines further out for designs of ours. */
const FIELD_LINE_ADVICE = {
  "axis with second derivatives":
    "Try one more coil per half period, or a third of the weight of the second derivatives. Both helped for two of our designs.",
  axis: "Try a larger length limit, which helped a little for our designs of first order.",
  surface: "Try a larger coil radius or one more coil per half period. Both helped for two of our designs.",
};

/** What the field lines of the coils do, for the line with the result. */
export function fieldLineVerdict(r: {
  closedRadius: number | null;
  plasmaRadius: number;
  /** Coils from the magnetic axis, with or without second derivatives, or coils for a surface. */
  target: "axis with second derivatives" | "axis" | "surface";
  /** The plasma has pressure or current, whose field is left out. */
  plasmaField: boolean;
}): { good: boolean; text: string } {
  const cm = (radius: number) => `${(100 * radius).toFixed(1)} cm`;
  const advice = r.plasmaField
    ? "This is without the field of the plasma, which can be needed to close them."
    : FIELD_LINE_ADVICE[r.target];
  if (r.closedRadius === null || r.closedRadius < 0.02 * r.plasmaRadius) {
    return { good: false, text: `The field lines of these coils do not close, so they cannot hold this plasma. ${advice}` };
  }
  const good = r.closedRadius >= 0.95 * r.plasmaRadius;
  const text = `Field lines close out to a mean radius of ${cm(r.closedRadius)}. The design has ${cm(r.plasmaRadius)}.`;
  return { good, text: good ? text : `${text} ${advice}` };
}

export const SPACING_RULE_FAILED = `These coils fail our ${1000 * MIN_COIL_GAP_M} mm spacing rule.`;

/** Export names are cut to 64 characters, so shorten the name first to keep the suffix. */
export function failsSpacingSlug(slug: string): string {
  const suffix = "_fails_spacing";
  return `${slug.slice(0, 64 - suffix.length)}${suffix}`;
}

export function boundaryFitProblem(boundary: VmecBoundaryData): string | null {
  const maxErr =
    boundary.max_reconstruction_error ??
    Math.hypot(boundary.max_R_error ?? 0, boundary.max_Z_error ?? 0);
  const relErr = boundary.rel_reconstruction_error ?? (boundary.r > 0 ? maxErr / boundary.r : 0);
  if (!(relErr > MAX_BOUNDARY_FIT_ERROR)) return null;
  return `The saved plasma boundary is wrong by up to ${(100 * relErr).toFixed(1)}% of the minor radius (${(1000 * maxErr).toFixed(2)} mm). The limit is ${100 * MAX_BOUNDARY_FIT_ERROR}%.`;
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
