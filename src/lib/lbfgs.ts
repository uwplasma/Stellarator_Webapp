export interface MinimizeResult {
  value: number;
  iterations: number;
  /** "converged", "cap" (maxIterations reached) or "stuck" (no lower value along the search direction). */
  stop: "converged" | "cap" | "stuck";
}

/** Steps over which the value must still fall, and the least relative fall, for the search to go on. */
const PROGRESS_STEPS = 20;
const PROGRESS_FALL = 1e-2;

/**
 * Limited-memory BFGS with a backtracking line search. Changes x in place and never accepts a higher value.
 */
export function minimizeLbfgs(
  valueAndGrad: (x: Float64Array, grad: Float64Array) => number,
  x: Float64Array,
  maxIterations: number,
  /** Called after each step, when x holds the new values. */
  onStep?: (iteration: number, value: number) => void,
  progressFall = PROGRESS_FALL
): MinimizeResult {
  const n = x.length;
  // With fewer steps in memory, rounding errors in the start change the result much more
  const memory = 20;
  const history: { s: Float64Array; y: Float64Array; rho: number }[] = [];
  const g = new Float64Array(n);
  const xTrial = new Float64Array(n);
  const gTrial = new Float64Array(n);
  const dir = new Float64Array(n);
  const alpha = new Float64Array(memory);
  const dot = (a: Float64Array, b: Float64Array) => {
    let sum = 0.0;
    for (let i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
  };
  const axpy = (a: number, from: Float64Array, to: Float64Array) => {
    for (let i = 0; i < n; i++) to[i] += a * from[i];
  };

  const values = [valueAndGrad(x, g)];
  for (let iter = 0; iter < maxIterations; iter++) {
    const value = values[iter];
    const gNorm2 = dot(g, g);
    if (gNorm2 < 1e-12) return { value, iterations: iter, stop: "converged" };

    // Two-loop recursion for dir = -H g
    dir.set(g);
    for (let k = history.length - 1; k >= 0; k--) {
      alpha[k] = history[k].rho * dot(history[k].s, dir);
      axpy(-alpha[k], history[k].y, dir);
    }
    const last = history[history.length - 1];
    const scale = last ? 1.0 / (last.rho * dot(last.y, last.y)) : Math.min(0.2, 0.08 / Math.sqrt(gNorm2));
    for (let i = 0; i < n; i++) dir[i] *= -scale;
    for (let k = 0; k < history.length; k++) {
      axpy(-alpha[k] - history[k].rho * dot(history[k].y, dir), history[k].s, dir);
    }

    let slope = dot(g, dir);
    if (slope >= 0) {
      history.length = 0;
      const sc = Math.min(0.15, 0.05 / Math.sqrt(gNorm2));
      for (let i = 0; i < n; i++) dir[i] = -sc * g[i];
      slope = -sc * gNorm2;
    }

    let step = 1.0;
    let trial = Number.POSITIVE_INFINITY;
    for (let ls = 0; ls < 25; ls++) {
      for (let i = 0; i < n; i++) xTrial[i] = x[i] + step * dir[i];
      trial = valueAndGrad(xTrial, gTrial);
      if (trial <= value + 1e-4 * step * slope) break;
      step *= 0.45;
      trial = Number.POSITIVE_INFINITY;
    }
    if (!Number.isFinite(trial)) return { value, iterations: iter, stop: "stuck" };

    const s = xTrial.map((v, i) => v - x[i]);
    const y = gTrial.map((v, i) => v - g[i]);
    const sy = dot(s, y);
    if (sy > 1e-16) {
      if (history.length >= memory) history.shift();
      history.push({ s, y, rho: 1.0 / sy });
    }
    x.set(xTrial);
    g.set(gTrial);
    values.push(trial);
    onStep?.(iter + 1, trial);
    if (iter + 1 >= PROGRESS_STEPS && values[iter + 1 - PROGRESS_STEPS] - trial < progressFall * trial) {
      return { value: trial, iterations: iter + 1, stop: "converged" };
    }
  }
  return { value: values[maxIterations], iterations: maxIterations, stop: "cap" };
}
