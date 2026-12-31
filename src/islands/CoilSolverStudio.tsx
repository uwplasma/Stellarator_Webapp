import { useEffect, useMemo, useRef, useState } from "react";
import type { CoilFilament, CoilSolveInput, CoilSolveResult } from "../lib/coilSolver";
import { COIL_TERMS, limitRatio, type CoilMethod, type CoilObjectives, type CoilTermId, type CoilTermSetting } from "../lib/coilObjectives";
import {
  defaultCoilObjectives,
  getRecommendedCoilDefaults,
  type CoilPurpose,
  type FieldJetCoilInput,
  type FieldJetCoilResult,
  type NearAxisFieldJetTarget,
} from "../lib/fieldJetCoilSolver";
import { entryBoundaryAt, entryToFieldJetTarget } from "../lib/catalogCoilTarget";
import { parseVmecInput, parseWout, surfaceCoilTarget, type PlasmaSurface } from "../lib/surfaceCoilTarget";
import type { BoozerHeatmap } from "../lib/nearAxisMath";
import {
  buildVmecFluxSurfaceMesh,
  validateVmecBoundary,
  type VmecBoundaryData,
} from "../lib/vmecSurface";
import { triggerTextDownload } from "../lib/exportFormats";
import {
  boundaryFitProblem,
  coilVerdict,
  coilCurrentNote,
  coilPressureNote,
  coilSpacing,
  failsSpacingSlug,
  fieldLineVerdict,
  nameWithPeriods,
  SPACING_RULE_FAILED,
  windingSurfaceNote,
} from "../lib/resultText";
import {
  evaluateCoilMethodEligibility,
  parseValidatedBuilderHandoff,
  selectCurrentCoilResult,
  type AcceptedCoilWorkerResult,
  type ValidatedBuilderHandoff,
} from "../lib/builderWorkerState";
import {
  buildEssosVmexCoilScript,
  buildNearaxEssosFieldJetScript,
  copyTextToClipboard,
  formatEssosCoilsJson,
  formatMakegridCoilsFile,
  formatVmecInputNamelist,
  sanitizeExportSlug,
  type NearaxDatabaseEntry,
  type NearaxScriptSpec,
} from "../lib/wave2Exports";
import CoilObjectivesPanel from "./CoilObjectivesPanel";
import FieldLinePlot from "./FieldLinePlot";
import CoilRunPlot from "./CoilRunPlot";
import FluxSurface3D from "./FluxSurface3D";

export const LIVE_BUILDER_SURFACE_KEY = "uwplasma_wave2_live_surface_v1";



/** Changes to the default objectives, and how the next search starts. */
interface CoilRun {
  edits: Partial<Record<CoilTermId, Partial<CoilTermSetting>>>;
  coilMethod: CoilMethod;
  start?: FieldJetCoilInput["start"];
  id: number;
}

interface CoilSolverStudioProps {
  baseUrl: string;
  purpose: CoilPurpose;
}

const CURV_COLORS = ["#c5050c", "#1d3e6a", "#1b6b3a", "#b45309", "#6d28d9", "#0f766e", "#475569", "#9b1c2c"];



function estimateMinR0FromBoundary(boundary: VmecBoundaryData): number {
  let r00 = 1.0;
  for (const mode of boundary.modes) {
    if (mode[0] === 0 && mode[1] === 0 && Number.isFinite(mode[2])) {
      r00 = mode[2];
      break;
    }
  }
  return Math.max(0.35, r00 * 0.85);
}

function buildFullTorusAxisPolyline(target: NearAxisFieldJetTarget): Float32Array {
  const nEval = target.phi.length;
  const nfp = Math.max(1, target.nfp);
  const totalPts = nEval * nfp;
  const out = new Float32Array((totalPts + 1) * 3);
  for (let p = 0; p < nfp; p++) {
    const ang = (2 * Math.PI * p) / nfp;
    const cs = Math.cos(ang);
    const sn = Math.sin(ang);
    for (let k = 0; k < nEval; k++) {
      const x = target.axisPoints[k * 3];
      const y = target.axisPoints[k * 3 + 1];
      const z = target.axisPoints[k * 3 + 2];
      const idx = (p * nEval + k) * 3;
      out[idx] = cs * x - sn * y;
      out[idx + 1] = sn * x + cs * y;
      out[idx + 2] = z;
    }
  }
  out[totalPts * 3] = out[0];
  out[totalPts * 3 + 1] = out[1];
  out[totalPts * 3 + 2] = out[2];
  return out;
}

function entryToSpec(e: NearaxDatabaseEntry): NearaxScriptSpec {
  return {
    title: e.name,
    slug: e.slug,
    mode: e.mode,
    order: e.order,
    nfp: e.nfp,
    rc: e.inputs.rc,
    zs: e.inputs.zs,
    evalRadius: e.metrics.eval_radius,
    etabar: e.inputs.etabar,
    B0: e.inputs.B0,
    I2: e.inputs.I2,
    p2: e.inputs.p2,
    B2c: e.inputs.B2c,
    B2s: e.inputs.B2s,
    sigma0: e.inputs.sigma0,
    B0_vals: e.inputs.B0_vals,
    d_over_curvature: e.inputs.d_over_curvature,
    d_svals: e.inputs.d_svals,
    omn_method: e.inputs.omn_method,
    k_buffer: e.inputs.k_buffer,
    p_buffer: e.inputs.p_buffer,
    delta: e.inputs.delta,
    vmecMpol: e.vmec_boundary.mpol,
    vmecNtor: e.vmec_boundary.ntor,
  };
}

/** Whether something other than the limits is minimized. */
const hasFieldObjective = (objectives: CoilObjectives | null, purpose: CoilPurpose): boolean =>
  !!objectives && (purpose === "surface" ? objectives.normalField.on : objectives.axisField.on || objectives.axisGradient.on);

const NO_FIELD_OBJECTIVE = {
  surface: "B·n on the plasma surface must be switched on, or nothing leads the coils to the plasma.",
  axis: "Switch on the field on the axis, its gradient, or both. Nothing else leads the coils to the plasma.",
};

/** One line that says what the solver makes small. */
const SEARCH_SUMMARY = {
  surface: "The solver makes the field through the plasma surface (B·n) small, within the limits you set.",
  axis: "The solver makes the field error on the magnetic axis small, within the limits you set.",
};

/** Choices that hold an exact surface: a file of the user, or a design solved with VMEX, as "vmex:" and its slug. */
const UPLOAD = "upload";
const VMEX = "vmex:";

/** B.n/B on one field period of the plasma surface, blue inward and red outward. */
function NormalFieldMap({ res }: { res: FieldJetCoilResult }) {
  const { plasmaBnOverBGrid: values, plasmaGridNTheta: nTheta, plasmaGridNPhiPerPeriod: nPhi } = res;
  const most = values.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-12);
  const [W, H, L, B] = [420, 205, 34, 24];
  const [w, h] = [(W - L - 8) / nPhi, (H - B - 8) / nTheta];
  const color = (v: number) => {
    const fade = Math.round(250 * (1 - Math.abs(v) / most));
    return v > 0 ? `rgb(${Math.max(197, fade)},${fade},${fade})` : `rgb(${fade},${fade},${Math.max(140, fade)})`;
  };
  return (
    <div className="plot-card">
      <div className="plot-card-header">
        <span className="plot-card-title">B·n/B on the plasma surface</span>
        <span className="plot-card-sub">
          blue inward, red outward, up to {(100 * most).toFixed(1)}%
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }} role="img" aria-label="Map of the normal field on the plasma surface">
        <g shapeRendering="crispEdges">
          {Array.from(values, (v, i) => (
            <rect
              key={i}
              x={L + Math.floor(i / nTheta) * w}
              y={H - B - ((i % nTheta) + 1) * h}
              width={w + 0.3}
              height={h + 0.3}
              fill={color(v)}
            />
          ))}
        </g>
        <text x={(L + W) / 2} y={H - 7} textAnchor="middle" fontSize="9" fontFamily="ui-monospace, monospace" fill="#5a616d">
          Angle around the torus, one field period
        </text>
        <text
          transform={`translate(18 ${(H - B) / 2}) rotate(-90)`}
          textAnchor="middle"
          fontSize="9"
          fontFamily="ui-monospace, monospace"
          fill="#5a616d"
        >
          Angle around the plasma
        </text>
      </svg>
    </div>
  );
}

function FilamentDiagnosticsPlots({ res, purpose }: { res: FieldJetCoilResult; purpose: CoilPurpose }) {
  const n = res.phiAxis.length;
  const phiMax = n > 0 ? res.phiAxis[n - 1] : 1;

  let bMin = Number.POSITIVE_INFINITY;
  let bMax = Number.NEGATIVE_INFINITY;
  for (const arr of [res.bTargetMag, res.bInitialMag, res.bOptimizedMag]) {
    for (let i = 0; i < arr.length; i++) {
      if (arr[i] < bMin) bMin = arr[i];
      if (arr[i] > bMax) bMax = arr[i];
    }
  }
  const bPad = Math.max(0.02, 0.1 * (bMax - bMin));
  bMin -= bPad;
  bMax += bPad;

  const W = 420;
  const H = 205;
  const pL = 60;
  const pR = 12;
  const pT = 12;
  const pB = 28;
  const pw = W - pL - pR;
  const ph = H - pT - pB;

  const bx = (v: number) => pL + (phiMax > 0 ? (v / phiMax) * pw : 0);
  const by = (v: number) => pT + ph - ((v - bMin) / Math.max(1e-6, bMax - bMin)) * ph;

  const overlap = res.bTargetMag.every((v, i) => Math.abs(res.bOptimizedMag[i] - v) < 0.03 * (bMax - bMin));

  const linePts = (arr: Float64Array) =>
    Array.from(arr, (v, i) => `${bx(res.phiAxis[i]).toFixed(1)},${by(v).toFixed(1)}`).join(" ");

  const kMaxPlot = Math.max(res.maxCurvatureTarget * 1.15, res.maxCurvature * 1.08, 1.0);
  const ky = (v: number) => pT + ph - (v / kMaxPlot) * ph;

  return (
    <div
      className="multiplot-grid"
      style={{ paddingTop: "1.25rem", borderTop: "1px solid var(--rule)" }}
    >
      {purpose === "surface" ? <NormalFieldMap res={res} /> : <div className="plot-card">
        <div className="plot-card-header">
          <span className="plot-card-title">Field strength on the axis</span>
          <span className="plot-card-sub">computed from the coils</span>
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block", background: "#faf9f6", borderRadius: 3 }}>
          {[0, 0.5, 1].map((f) => {
            const v = bMin + f * (bMax - bMin);
            const y = by(v);
            return (
              <g key={f}>
                <line x1={pL} y1={y} x2={W - pR} y2={y} stroke="#e5e3dc" strokeWidth="1" />
                <text x={pL - 6} y={y + 3} textAnchor="end" fontSize="9" fontFamily="ui-monospace, monospace" fill="#5a616d">
                  {v.toFixed(2)}
                </text>
              </g>
            );
          })}
          <rect x={pL} y={pT} width={pw} height={ph} fill="none" stroke="#cfccc2" strokeWidth="1" />
          <polyline fill="none" stroke="#94a3b8" strokeWidth="1.4" strokeDasharray="4 3" points={linePts(res.bInitialMag)} />
          <polyline fill="none" stroke="#a9afb9" strokeWidth="6" points={linePts(res.bTargetMag)} />
          <polyline fill="none" stroke="#c5050c" strokeWidth="1.8" points={linePts(res.bOptimizedMag)} />
          <text x={pL + pw * 0.5} y={H - 6} textAnchor="middle" fontSize="9" fontFamily="ui-monospace, monospace" fill="#5a616d">
            Angle around the torus, one field period
          </text>
          <text
            transform={`translate(10 ${pT + ph * 0.5}) rotate(-90)`}
            textAnchor="middle"
            fontSize="9"
            fontFamily="ui-monospace, monospace"
            fill="#5a616d"
          >
            |B| (T)
          </text>
        </svg>
        <div className="plot-legend">
          <span className="plot-legend-item">
            <span style={{ display: "inline-block", width: 12, height: 6, background: "#a9afb9" }} />
            Target
          </span>
          <span className="plot-legend-item">
            <span style={{ display: "inline-block", width: 12, height: 2.5, background: "#c5050c" }} />
            {overlap ? "Coils (nearly equal to the target, the lines overlap)" : "Coils"}
          </span>
          <span className="plot-legend-item">
            <span style={{ display: "inline-block", width: 12, height: 2.5, background: "#94a3b8" }} />
            {res.startedFrom === "circles" ? "Circles at the start" : "Coils at the start"}
          </span>
        </div>
      </div>}

      <div className="plot-card">
        <div className="plot-card-header">
          <span className="plot-card-title">Curvature along each coil</span>
          <span className="plot-card-sub">lower is smoother</span>
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block", background: "#faf9f6", borderRadius: 3 }}>
          {[0, 0.5, 1].map((f) => {
            const v = f * kMaxPlot;
            const y = ky(v);
            return (
              <g key={f}>
                <line x1={pL} y1={y} x2={W - pR} y2={y} stroke="#e5e3dc" strokeWidth="1" />
                <text x={pL - 6} y={y + 3} textAnchor="end" fontSize="9" fontFamily="ui-monospace, monospace" fill="#5a616d">
                  {v.toFixed(1)}
                </text>
              </g>
            );
          })}
          <rect x={pL} y={pT} width={pw} height={ph} fill="none" stroke="#cfccc2" strokeWidth="1" />
          <line
            x1={pL}
            y1={ky(res.maxCurvatureTarget)}
            x2={W - pR}
            y2={ky(res.maxCurvatureTarget)}
            stroke="#5a616d"
            strokeWidth="1.2"
            strokeDasharray="4 3"
          />
          <text
            x={W - pR - 4}
            y={Math.max(pT + 10, ky(res.maxCurvatureTarget) - 4)}
            textAnchor="end"
            fontSize="8.5"
            fontFamily="ui-monospace, monospace"
            fill="#5a616d"
          >
            limit {res.maxCurvatureTarget.toFixed(1)} /m
          </text>
          {res.baseCoilCurvatures.map((arr, idx) => {
            const pts = Array.from(arr, (v, i) => {
              const x = pL + (i / Math.max(1, arr.length - 1)) * pw;
              return `${x.toFixed(1)},${ky(v).toFixed(1)}`;
            }).join(" ");
            return (
              <polyline
                key={idx}
                fill="none"
                stroke={CURV_COLORS[idx % CURV_COLORS.length]}
                strokeWidth="1.6"
                points={pts}
              />
            );
          })}
          <text x={pL + pw * 0.5} y={H - 6} textAnchor="middle" fontSize="9" fontFamily="ui-monospace, monospace" fill="#5a616d">
            Position along the coil (coils 1 to {res.coilsPerHalfPeriod})
          </text>
          <text
            transform={`translate(10 ${pT + ph * 0.5}) rotate(-90)`}
            textAnchor="middle"
            fontSize="9"
            fontFamily="ui-monospace, monospace"
            fill="#5a616d"
          >
            Curvature (1/m)
          </text>
        </svg>
        <div style={{ marginTop: "0.35rem", fontSize: "0.75rem", color: "var(--ink-muted)" }}>
          Largest curvature of all {res.totalCoils} coils: <span className="mono">{res.maxCurvature.toFixed(2)} /m</span> · Mean length: <span className="mono">{res.meanCoilLength.toFixed(2)} m</span>
        </div>
      </div>
    </div>
  );
}

export default function CoilSolverStudio({ baseUrl, purpose }: CoilSolverStudioProps) {
  const base = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  const [entries, setEntries] = useState<NearaxDatabaseEntry[]>([]);
  const [builderSurface, setBuilderSurface] = useState<ValidatedBuilderHandoff | null>(null);
  const [handoffError, setHandoffError] = useState<string | null>(null);
  const [sourceId, setSourceId] = useState<string>(purpose === "surface" ? `${VMEX}qa-precise` : "precise-qa");
  const [method, setMethod] = useState<"field-jet" | "regcoil">("field-jet");
  const [loadError, setLoadError] = useState<string | null>(null);
  // Exact surfaces read so far, by their choice, and the VMEX designs on offer
  const [surfaces, setSurfaces] = useState<Record<string, PlasmaSurface>>({});
  const [vmexDesigns, setVmexDesigns] = useState([{ slug: "qa-precise", name: "Precise QA", nfp: 2 }]);
  /** Minor radius of a near-axis surface as chosen on the page [m]. */
  const [chosenRadius, setChosenRadius] = useState<number | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  // Smooth, well-conditioned defaults for Near-Axis Filament Coils
  const initDefs = getRecommendedCoilDefaults(2, 0.84, 0.06);
  const [coilsPerHalfPeriod, setCoilsPerHalfPeriod] = useState<number>(initDefs.coilsPerHalfPeriod);
  const [coilRadius, setCoilRadius] = useState<number>(initDefs.coilRadius);
  const [fourierOrder, setFourierOrder] = useState<number>(initDefs.fourierOrder);
  // Objectives as set on the page, and the ones of the last search
  const [edits, setEdits] = useState<CoilRun["edits"]>({});
  const [coilMethod, setCoilMethod] = useState<CoilMethod>("weighted");
  const [run, setRun] = useState<CoilRun>({ edits: {}, coilMethod: "weighted", id: 0 });
  const startRun = (start?: CoilRun["start"], by = coilMethod) => setRun({ edits, coilMethod: by, start, id: run.id + 1 });

  // Smooth defaults for Winding-Surface Coils (REGCOIL)
  const [coilDistance, setCoilDistance] = useState<number>(initDefs.regcoilDistance);
  const [log10Lambda, setLog10Lambda] = useState<number>(initDefs.regcoilLog10Lambda);
  const [potentialOrder, setPotentialOrder] = useState<number>(4);

  const [acceptedFj, setAcceptedFj] =
    useState<AcceptedCoilWorkerResult<FieldJetCoilResult> | null>(null);
  const [acceptedReg, setAcceptedReg] =
    useState<AcceptedCoilWorkerResult<CoilSolveResult> | null>(null);
  const [partialFj, setPartialFj] = useState<{ key: string; result: FieldJetCoilResult } | null>(null);
  const [resets, setResets] = useState(0);
  const [stoppedId, setStoppedId] = useState<number | null>(null);
  const [copyStatus, setCopyStatus] = useState<string | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const reqIdRef = useRef<number>(0);
  const reqKeyMapRef = useRef<Map<number, string>>(new Map());

  const applyRecommendedDefaults = (
    nfp: number,
    minR0: number,
    plasmaRadius: number,
    minLGradB?: number
  ) => {
    const d = getRecommendedCoilDefaults(nfp, minR0, plasmaRadius, minLGradB);
    setCoilsPerHalfPeriod(d.coilsPerHalfPeriod);
    setCoilRadius(d.coilRadius);
    setFourierOrder(d.fourierOrder);
    setEdits({});
    setCoilMethod("weighted");
    setResets((n) => n + 1);
    setRun((last) => ({ edits: {}, coilMethod: "weighted", id: last.id + 1 }));
    setCoilDistance(d.regcoilDistance);
    setLog10Lambda(d.regcoilLog10Lambda);
  };

  useEffect(() => {
    let active = true;
    const params = new URLSearchParams(window.location.search);
    if (purpose === "surface" && params.get("method") === "winding-surface") setMethod("regcoil");
    const vmexParam = params.get("vmex");
    if (purpose === "surface" && vmexParam && /^[a-z0-9-]{1,64}$/.test(vmexParam)) setSourceId(VMEX + vmexParam);
    const srcParam = params.get("source");
    const handoffParam = params.get("handoff");
    const isExplicitBuilder = srcParam === "builder";
    let saved: ValidatedBuilderHandoff | null = null;
    let handoffErr: string | null = null;
    try {
      const raw = sessionStorage.getItem(LIVE_BUILDER_SURFACE_KEY);
      const parsed = parseValidatedBuilderHandoff(
        raw,
        isExplicitBuilder ? handoffParam : undefined,
        Date.now(),
        { requireHandoffId: isExplicitBuilder }
      );
      if (parsed.ok) {
        saved = parsed.data;
        setBuilderSurface(saved);
      } else if (isExplicitBuilder) {
        setBuilderSurface(null);
        handoffErr = parsed.reason;
      }
    } catch {
      if (isExplicitBuilder) {
        setBuilderSurface(null);
        handoffErr =
          "Browser session storage is unavailable, so the Live Builder design could not be passed on.";
      }
    }

    if (isExplicitBuilder) {
      setSourceId("live-builder");
      if (saved) {
        setHandoffError(null);
        applyRecommendedDefaults(
          saved.nfp,
          saved.minR0 ?? estimateMinR0FromBoundary(saved.boundary),
          saved.boundary.r || 0.05,
          saved.minLGradB
        );
      } else {
        setHandoffError(
          handoffErr ??
            "Your Live Builder design was not found. Return to the Live Builder and click Build Coils again, or choose a ready-made design."
        );
      }
    }

    fetch(`${base}data/nearax-db-v1/catalog.json`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<{ entries: NearaxDatabaseEntry[] }>;
      })
      .then((data) => {
        if (!active) return;
        setEntries(data.entries);
        const nearaxParam = params.get("nearax");
        if (isExplicitBuilder) {
          return;
        }
        if (
          nearaxParam &&
          /^[a-z0-9_-]{1,64}$/i.test(nearaxParam) &&
          data.entries.some((e) => e.slug === nearaxParam)
        ) {
          setSourceId(nearaxParam);
          const hit = data.entries.find((e) => e.slug === nearaxParam);
          if (hit) {
            applyRecommendedDefaults(
              hit.nfp,
              hit.metrics.min_R0,
              hit.metrics.eval_radius,
              hit.metrics.min_L_grad_B
            );
          }
        }
      })
      .catch((err) => {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : "Could not load the plasma designs");
      });

    return () => {
      active = false;
    };
  }, [base]);

  const chooseSurface = (id: string, surface: PlasmaSurface) => {
    const { plasmaRadius } = surfaceCoilTarget(surface);
    setSurfaces((last) => ({ ...last, [id]: surface }));
    setUploadError(null);
    setSourceId(id);
    applyRecommendedDefaults(surface.nfp, 1, plasmaRadius);
  };

  const readUpload = async (file: File) => {
    try {
      const name = sanitizeExportSlug(file.name.replace(/^(input\.|wout_)|\.(nc|txt)$/g, ""));
      const isWout = /\.nc$/i.test(file.name);
      chooseSurface(UPLOAD, isWout ? parseWout(await file.arrayBuffer(), name) : parseVmecInput(await file.text(), name));
    } catch (err) {
      setUploadError(err instanceof RangeError ? "This is not a VMEC wout file." : err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    if (purpose !== "surface") return;
    fetch(`${base}data/vmex-db-v1/index.json`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { designs?: typeof vmexDesigns } | null) => data?.designs?.length && setVmexDesigns(data.designs))
      .catch(() => undefined); // the first design is always there
  }, [base, purpose]);

  useEffect(() => {
    if (!sourceId.startsWith(VMEX) || surfaces[sourceId]) return;
    let active = true;
    const slug = sourceId.slice(VMEX.length);
    fetch(`${base}data/vmex-db-v1/inputs/input.${slug}`)
      .then((res) => (res.ok ? res.text() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((text) => active && chooseSurface(sourceId, parseVmecInput(text, slug)))
      .catch((err) => active && setUploadError(`Could not load this design: ${err instanceof Error ? err.message : err}`));
    return () => {
      active = false;
    };
  }, [base, sourceId, surfaces]);

  const exact = surfaces[sourceId] ?? null;
  const isExact = sourceId === UPLOAD || sourceId.startsWith(VMEX);

  const activePlasma = useMemo(() => {
    if (isExact) {
      if (!exact) return null;
      const target = surfaceCoilTarget(exact);
      return {
        name: vmexDesigns.find(({ slug }) => VMEX + slug === sourceId)?.name ?? exact.name,
        slug: exact.slug,
        nfp: exact.nfp,
        minR0: 1,
        minLGradB: undefined,
        plasmaRadius: target.plasmaRadius,
        B0: 1,
        B0Vals: undefined,
        axisG0: undefined,
        I2: 0,
        p2: 0,
        boundary: exact.boundary,
        boozer: null as BoozerHeatmap | null,
        fieldJetTarget: target,
        scriptSpec: null,
      };
    }
    if (sourceId === "live-builder") {
      if (!builderSurface) return null;
      const boundaryOk = validateVmecBoundary(builderSurface.boundary, 0.02).ok;
      let fj: NearAxisFieldJetTarget | null = null;
      if (builderSurface.fieldJetTarget) {
        const s = builderSurface.fieldJetTarget;
        fj = {
          name: s.name,
          slug: s.slug,
          nfp: s.nfp,
          B0: s.B0,
          axisLength: s.axisLength,
          phi: Float64Array.from(s.phi),
          axisPoints: Float64Array.from(s.axisPoints),
          axisNormals: Float64Array.from(s.axisNormals),
          axisBinormals: Float64Array.from(s.axisBinormals),
          BTarget: Float64Array.from(s.BTarget),
          gradBTarget: Float64Array.from(s.gradBTarget),
          I2: builderSurface.I2 ?? builderSurface.scriptSpec.I2 ?? 0.0,
          p2: builderSurface.p2 ?? builderSurface.scriptSpec.p2 ?? 0.0,
          plasmaRadius: s.plasmaRadius,
          plasmaBoundary: boundaryOk ? builderSurface.boundary : undefined,
        };
      }
      return {
        name: builderSurface.name,
        slug: builderSurface.slug,
        nfp: builderSurface.nfp,
        minR0: builderSurface.minR0 ?? estimateMinR0FromBoundary(builderSurface.boundary),
        minLGradB: builderSurface.minLGradB,
        plasmaRadius: builderSurface.boundary.r || 0.05,
        B0: builderSurface.B0,
        B0Vals: builderSurface.B0Vals ?? builderSurface.scriptSpec.B0_vals,
        axisG0: builderSurface.G0,
        I2: builderSurface.I2 ?? builderSurface.scriptSpec.I2 ?? 0.0,
        p2: builderSurface.p2 ?? builderSurface.scriptSpec.p2 ?? 0.0,
        boundary: builderSurface.boundary,
        boozer: null as BoozerHeatmap | null,
        fieldJetTarget: fj,
        scriptSpec: builderSurface.scriptSpec,
      };
    }
    const found = entries.find((e) => e.slug === sourceId) ?? entries[0] ?? null;
    if (!found) return null;
    const boundary = (chosenRadius && entryBoundaryAt(found, chosenRadius)) || found.vmec_boundary;
    const boozer: BoozerHeatmap = {
      nPhi: found.boozer_b.nPhi,
      nTheta: found.boozer_b.nTheta,
      bMin: found.boozer_b.bMin,
      bMax: found.boozer_b.bMax,
      values: Float32Array.from(found.boozer_b.values),
    };
    return {
      name: found.name,
      slug: found.slug,
      nfp: found.nfp,
      minR0: found.metrics.min_R0,
      minLGradB: found.metrics.min_L_grad_B,
      plasmaRadius: boundary.r,
      B0: found.inputs.B0 ?? found.inputs.B0_vals?.[0] ?? 1.0,
      B0Vals: found.inputs.B0_vals,
      axisG0: found.metrics.G0,
      I2: found.inputs.I2 ?? 0.0,
      p2: found.inputs.p2 ?? 0.0,
      boundary,
      boozer: chosenRadius ? null : boozer,
      fieldJetTarget: entryToFieldJetTarget(found, boundary),
      scriptSpec: entryToSpec(found),
    };
  }, [sourceId, builderSurface, entries, exact, vmexDesigns, chosenRadius]);

  const eligibility = useMemo(() => {
    if (!activePlasma) return null;
    return evaluateCoilMethodEligibility({
      name: activePlasma.name,
      I2: activePlasma.I2,
      p2: activePlasma.p2,
      hasAxisTarget: Boolean(activePlasma.fieldJetTarget),
      boundary: activePlasma.boundary,
      maxRelBoundaryError: 0.02,
    });
  }, [activePlasma]);

  const boundaryValid = Boolean(eligibility?.boundaryValid);
  const boundaryErrorReason = eligibility?.boundaryErrorReason ?? null;

  const plasmaMesh = useMemo(() => {
    if (!activePlasma || !boundaryValid) return null;
    return buildVmecFluxSurfaceMesh(activePlasma.boundary, activePlasma.nfp, activePlasma.boozer, 40, 32);
  }, [activePlasma, boundaryValid]);

  const axisPositionsOverride = useMemo(() => {
    if (boundaryValid || !activePlasma?.fieldJetTarget) return null;
    return buildFullTorusAxisPolyline(activePlasma.fieldJetTarget);
  }, [activePlasma, boundaryValid]);
  const vacCheck = {
    ok: eligibility ? eligibility.isStrictVacuum : true,
    hasCurrent: Boolean(eligibility?.hasCurrent),
    hasPressure: Boolean(eligibility?.hasPressure),
  };

  const fjBlockedReason =
    method === "field-jet" && eligibility && !eligibility.filamentAvailable
      ? `${eligibility.filamentReason} ${eligibility.regcoilAvailable ? "Switch to Winding-Surface Coils (REGCOIL)." : ""}`
      : null;
  const regBlockedReason =
    method === "regcoil" && eligibility && !eligibility.regcoilAvailable
      ? `Coils on a winding surface cannot use this saved boundary because ${eligibility.regcoilReason} ${eligibility.filamentAvailable ? "Switch to filament coils or open this design in the Live Builder at a smaller minor radius." : "Open this design in the Live Builder at a smaller minor radius."}`
      : null;

  const recommended = getRecommendedCoilDefaults(
    activePlasma?.nfp ?? 2,
    activePlasma?.minR0,
    activePlasma?.plasmaRadius,
    activePlasma?.minLGradB
  );
  const withEdits = (changes: CoilRun["edits"]): CoilObjectives | null => {
    if (!activePlasma?.fieldJetTarget) return null;
    const out = defaultCoilObjectives({ ...recommended, purpose, target: activePlasma.fieldJetTarget, coilsPerHalfPeriod, coilRadius });
    for (const { id } of COIL_TERMS) Object.assign(out[id], changes[id]);
    return out;
  };
  const objectives = withEdits(edits);
  const { second, I2, p2 } = activePlasma?.fieldJetTarget ?? {};
  const noSecondReason = second
    ? null
    : I2 || p2
      ? "Off, because pressure and current in the plasma make a part of them that is not known here."
      : "Not available, because this design is known only to first order.";
  const noFieldReason =
    method === "field-jet" && activePlasma?.fieldJetTarget && !hasFieldObjective(withEdits(run.edits), purpose)
      ? `${NO_FIELD_OBJECTIVE[purpose]} Then press Start again.`
      : null;
  const noSurfaceReason =
    purpose === "surface" && method === "field-jet" && activePlasma && !boundaryValid
      ? "This design has no valid plasma surface at this radius. Use a smaller minor radius in the Live Builder, or design coils from its magnetic axis."
      : null;
  const activeBlockedReason = handoffError ?? noSurfaceReason ?? fjBlockedReason ?? regBlockedReason ?? noFieldReason;
  const settingsChanged = coilMethod !== run.coilMethod || JSON.stringify(edits) !== JSON.stringify(run.edits);
  const hasFieldTerm = hasFieldObjective(objectives, purpose);

  const currentRequestKey = activePlasma
    ? JSON.stringify(
        method === "field-jet"
          ? [
              "field-jet",
              sourceId,
              activePlasma.slug,
              activePlasma.boundary.r,
              coilsPerHalfPeriod,
              coilRadius,
              fourierOrder,
              run.id,
              activePlasma.I2 ?? 0,
              activePlasma.p2 ?? 0,
            ]
          : [
              "regcoil",
              sourceId,
              activePlasma.slug,
              activePlasma.boundary.r,
              coilsPerHalfPeriod,
              coilDistance,
              log10Lambda,
              potentialOrder,
              activePlasma.B0,
            ]
      )
    : "";

  const startWorker = () => {
    const w = new Worker(new URL("../workers/coilSolver.worker.ts", import.meta.url), {
      type: "module",
    });
    w.onmessage = (
      ev: MessageEvent<{
        requestId: number;
        method: "field-jet" | "regcoil";
        partial?: FieldJetCoilResult;
        result?: CoilSolveResult | FieldJetCoilResult;
      }>
    ) => {
      const { requestId, method: from, partial, result } = ev.data;
      if (requestId !== reqIdRef.current) return;
      const key = reqKeyMapRef.current.get(requestId);
      if (!key) return;
      if (partial) {
        setPartialFj({ key, result: partial });
        return;
      }
      reqKeyMapRef.current.clear();
      if (from === "field-jet") {
        setAcceptedFj({ requestId, key, method: from, result: result as FieldJetCoilResult });
      } else {
        setAcceptedReg({ requestId, key, method: from, result: result as CoilSolveResult });
      }
    };
    return w;
  };

  useEffect(
    () => () => {
      workerRef.current?.terminate();
      workerRef.current = null;
    },
    []
  );

  useEffect(() => {
    if (!activePlasma || !currentRequestKey) return;
    // A new request replaces the one still running
    if (reqKeyMapRef.current.size > 0) {
      workerRef.current?.terminate();
      workerRef.current = null;
    }
    const worker = (workerRef.current ??= startWorker());
    if (activeBlockedReason) {
      reqIdRef.current += 1;
      reqKeyMapRef.current.clear();
      return;
    }
    const id = ++reqIdRef.current;
    reqKeyMapRef.current.clear();
    reqKeyMapRef.current.set(id, currentRequestKey);

    const runObjectives = withEdits(run.edits);
    if (method === "field-jet" && activePlasma.fieldJetTarget && runObjectives) {
      const fieldJetInput: FieldJetCoilInput = {
        ...recommended,
        target: activePlasma.fieldJetTarget,
        coilsPerHalfPeriod,
        coilRadius,
        fourierOrder,
        objectives: runObjectives,
        method: run.coilMethod,
        start: run.start,
        allowVacuumApproximation: true,
      };
      worker.postMessage({ requestId: id, method: "field-jet", fieldJetInput });
      return;
    }

    const input: CoilSolveInput = {
      plasmaBoundary: activePlasma.boundary,
      nfp: activePlasma.nfp,
      coilDistance,
      coilsPerHalfPeriod,
      lambda: Math.pow(10, log10Lambda),
      B0: activePlasma.B0,
      axisG0: activePlasma.axisG0,
      B0Vals: activePlasma.B0Vals,
      mpolPhi: potentialOrder,
      ntorPhi: potentialOrder,
      nSegments: 64,
      I2: activePlasma.I2,
      p2: activePlasma.p2,
    };
    worker.postMessage({ requestId: id, method: "regcoil", input });
  }, [
    activePlasma,
    method,
    activeBlockedReason,
    currentRequestKey,
    coilsPerHalfPeriod,
    coilRadius,
    fourierOrder,
    run,
    coilDistance,
    log10Lambda,
    potentialOrder,
  ]);

  /** Ends the search and keeps the present coils. */
  const stopRun = () => {
    if (!partialFj || partialFj.key !== currentRequestKey) return;
    workerRef.current?.terminate();
    workerRef.current = null;
    reqKeyMapRef.current.clear();
    const notes = partialFj.result.physicsNotes.filter((note) => !note.startsWith("The optimizer stopped"));
    const result = { ...partialFj.result, physicsNotes: notes };
    setStoppedId(reqIdRef.current);
    setAcceptedFj({ requestId: reqIdRef.current, key: currentRequestKey, method: "field-jet", result });
  };

  const notifyCopy = (label: string, ok: boolean) => {
    setCopyStatus(ok ? `Copied ${label}.` : `Clipboard unavailable for ${label}.`);
    setTimeout(() => setCopyStatus(null), 2400);
  };

  if (loadError) {
    return <div className="alert-banner">Could not load the starting designs: {loadError}</div>;
  }

  const fjReconciled = selectCurrentCoilResult(acceptedFj, currentRequestKey, "field-jet");
  const regReconciled = selectCurrentCoilResult(acceptedReg, currentRequestKey, "regcoil");
  const isSolving =
    !activeBlockedReason && (method === "field-jet" ? fjReconciled.isSolving : regReconciled.isSolving);
  const validFj =
    method === "field-jet" && !activeBlockedReason && fjReconciled.canExport
      ? fjReconciled.currentResult
      : null;
  // Field lines of the final coils, in a space around the plasma that stays clear of them
  const fieldLines = useMemo(
    () =>
      validFj && activePlasma && boundaryValid
        ? {
            coils: validFj.coils,
            nfp: validFj.nfp,
            boundary: activePlasma.boundary,
            margin: Math.min(0.6 * validFj.minCoilPlasmaDistance, activePlasma.plasmaRadius),
          }
        : null,
    [validFj, activePlasma, boundaryValid]
  );

  const [lineResult, setLineResult] = useState<{ of: object; closed: number | null; plasmaRadius: number } | null>(null);
  const onFieldLines = (closed: number | null, plasmaRadius: number) =>
    fieldLines && setLineResult({ of: fieldLines, closed, plasmaRadius });
  const lineVerdict =
    lineResult && lineResult.of === fieldLines
      ? fieldLineVerdict({
          closedRadius: lineResult.closed,
          plasmaRadius: lineResult.plasmaRadius,
          target: purpose === "surface" ? purpose : validFj?.finalSecondError != null ? "axis with second derivatives" : purpose,
          plasmaField: Boolean(exact?.hasPlasmaField || I2 || p2),
        })
      : null;
  const validReg =
    method === "regcoil" && !activeBlockedReason && regReconciled.canExport
      ? regReconciled.currentResult
      : null;
  const solveErrorMsg =
    activeBlockedReason ??
    (method === "field-jet" &&
    fjReconciled.isCurrent &&
    fjReconciled.currentResult?.status === "infeasible"
      ? fjReconciled.currentResult.reason || "Near-axis filament coil optimization failed."
      : method === "regcoil" &&
          regReconciled.isCurrent &&
          regReconciled.currentResult?.status === "infeasible"
        ? regReconciled.currentResult.reason || "REGCOIL winding-surface solve failed."
        : null);
  const activeCoils = validFj ? validFj.coils : validReg ? validReg.coils : null;

  const partial = method === "field-jet" && !activeBlockedReason && partialFj?.key === currentRequestKey ? partialFj.result : null;
  const shownCoils = activeCoils ?? partial?.coils ?? null;
  const shownFj = validFj ?? partial;

  const bnOverlay =
    purpose === "surface" && boundaryValid && validFj && validFj.plasmaBnOverBGrid.length > 0
      ? {
          values: validFj.plasmaBnOverBGrid,
          nTheta: validFj.plasmaGridNTheta,
          nPhiPerPeriod: validFj.plasmaGridNPhiPerPeriod,
          nfp: validFj.nfp,
        }
      : boundaryValid && validReg
        ? {
            values: validReg.plasmaBnOverB,
            nTheta: validReg.plasmaGridNTheta,
            nPhiPerPeriod: validReg.plasmaGridNPhiPerPeriod,
            nfp: validReg.nfp,
          }
        : null;

  const safeSlug = activePlasma ? sanitizeExportSlug(activePlasma.slug) : "stellarator";
  const validCoils = validFj ?? validReg;
  const spacing = validCoils
    ? coilSpacing(
        validFj?.reached.coilDistance ?? validCoils.minCoilCoilDistance,
        boundaryValid ? (validFj?.reached.plasmaDistance ?? validCoils.minCoilPlasmaDistance) : null,
        validCoils.warnings
      )
    : null;
  const spacingProblem = spacing?.problem ?? null;
  const stopped = validFj !== null && acceptedFj?.requestId === stoppedId;
  const verdict = validFj
    ? coilVerdict({
        failsSpacing: spacingProblem !== null,
        limits: validFj.limits.map(({ id, met, value, limit }) => ({
          label: COIL_TERMS.find((term) => term.id === id)!.label,
          met,
          excess: limitRatio(id, value, limit) - 1,
        })),
        bnOverB: purpose === "surface" ? validFj.plasmaBnOverB : null,
        axisError: purpose === "axis" ? validFj.finalBRelError : 0,
        gradientError: purpose === "axis" ? validFj.finalGradBRelError : 0,
        unchangedFrom: validFj.isStart ? validFj.startedFrom : null,
      })
    : null;
  const coilWarnings = spacing?.otherWarnings ?? [];
  const coilSlug = spacingProblem ? failsSpacingSlug(safeSlug) : safeSlug;
  const fitProblem = activePlasma && !boundaryValid ? boundaryFitProblem(activePlasma.boundary) : null;

  /** Coils in the size and field of an uploaded plasma. */
  const inFileSize = (coils: CoilFilament[]): CoilFilament[] => {
    if (!exact) return coils;
    const { scale, B0 } = exact;
    return coils.map((c) => ({
      ...c,
      points: c.points.map((v) => v * scale),
      lengthM: c.lengthM * scale,
      currentA: c.currentA * scale * B0,
    }));
  };

  const makegridText = (): string | null => {
    if (!activePlasma) return null;
    if (validReg) return formatMakegridCoilsFile({ ...validReg, coils: inFileSize(validReg.coils) }, coilSlug);
    if (validFj) {
      return formatMakegridCoilsFile(
        {
          status: "ok",
          nfp: validFj.nfp,
          coilsPerHalfPeriod: validFj.coilsPerHalfPeriod,
          totalCoils: validFj.totalCoils,
          coilDistance: validFj.coilRadius,
          lambda: 0,
          netPoloidalCurrentA: validFj.coilCurrentA * validFj.totalCoils,
          coilCurrentA: validFj.coilCurrentA,
          baselineBnOverB: 0,
          sheetBnOverB: 0,
          coilBnOverB: boundaryValid ? (validFj.plasmaBnOverB ?? 0) : 0,
          coilBnOverBRms: 0,
          coilBnOverBMax: 0,
          fB: 0,
          fK: 0,
          minCoilPlasmaDistance: boundaryValid ? validFj.minCoilPlasmaDistance : Number.NaN,
          minCoilCoilDistance: validFj.minCoilCoilDistance,
          maxCurvature: validFj.maxCurvature,
          meanCoilLength: validFj.meanCoilLength,
          islandLoopCount: 0,
          fallbackLoopCount: 0,
          warnings: [],
          numPotentialModes: 0,
          runtimeMs: validFj.runtimeMs,
          windingBoundary: activePlasma.boundary,
          coils: inFileSize(validFj.coils),
          plasmaBnOverB: boundaryValid ? validFj.plasmaBnOverBGrid : new Float32Array(0),
          plasmaGridNTheta: boundaryValid ? validFj.plasmaGridNTheta : 0,
          plasmaGridNPhiPerPeriod: boundaryValid ? validFj.plasmaGridNPhiPerPeriod : 0,
        },
        coilSlug
      );
    }
    return null;
  };

  const essosJsonText = (): string | null => {
    if (!activeCoils || !activePlasma) return null;
    const order = method === "field-jet" ? fourierOrder : 8;
    return formatEssosCoilsJson(inFileSize(activeCoils), activePlasma.nfp, coilsPerHalfPeriod, order, 64);
  };

  // Plain-English vacuum coil notes shown immediately for finite I2 / finite p2 configurations in BOTH methods
  const physicsNotes: string[] = [];
  if (method === "field-jet" && validFj && validFj.physicsNotes.length > 0) {
    physicsNotes.push(...validFj.physicsNotes);
  } else if (activePlasma && !vacCheck.ok) {
    const I2 = activePlasma.I2 ?? 0;
    const p2 = activePlasma.p2 ?? 0;
    if (method === "regcoil") {
      physicsNotes.push(windingSurfaceNote(I2, p2));
    } else {
      if (vacCheck.hasCurrent) physicsNotes.push(coilCurrentNote(I2));
      if (vacCheck.hasPressure) physicsNotes.push(coilPressureNote(p2));
    }
  }

  const surfaceNote = (
    <li>
      {activePlasma ? (boundaryFitProblem(activePlasma.boundary) ?? boundaryErrorReason) : boundaryErrorReason} The 3D
      plasma surface, B·n, the distance to the plasma, VMEC export and coils on a winding surface are off. To get a valid
      surface, use a smaller minor radius in the{" "}
      <a
        href={
          activePlasma && sourceId !== "live-builder"
            ? `${base}explore/?nearax=${encodeURIComponent(activePlasma.slug)}`
            : `${base}explore/`
        }
      >
        Live Builder
      </a>
      .
    </li>
  );

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.75rem",
          paddingBottom: "0.85rem",
          borderBottom: "1px solid var(--rule)",
        }}
      >
        {purpose === "surface" ? (
          <div className="btn-row" role="group" aria-label="Coil design method">
            <button
              type="button"
              aria-pressed={method === "field-jet"}
              className={`btn btn-sm ${method === "field-jet" ? "btn-active" : ""}`}
              onClick={() => setMethod("field-jet")}
            >
              Filament coils
            </button>
            <button
              type="button"
              aria-pressed={method === "regcoil"}
              className={`btn btn-sm ${method === "regcoil" ? "btn-active" : ""}`}
              onClick={() => setMethod("regcoil")}
            >
              Coils on a winding surface
            </button>
          </div>
        ) : (
          <span />
        )}

        <span className="mono" aria-live="polite" style={{ fontSize: "0.78rem", color: "var(--ink-muted)" }}>
          {solveErrorMsg
            ? "Unavailable"
            : validFj
              ? `${validFj.totalCoils} modular coils · ${validFj.iterations} steps · ${validFj.runtimeMs.toFixed(0)} ms`
              : validReg
                ? `${validReg.totalCoils} modular coils · REGCOIL · ${validReg.runtimeMs.toFixed(0)} ms`
                : partial
                  ? `Optimizing coils, Fourier order ${partial.keptOrder} of ${fourierOrder}, step ${partial.iterations}...`
                  : "Optimizing coils..."}
        </span>
      </div>

      <div className="panel-split coil-split">
        <aside className="studio-rail">
          <div className="card coil-controls" style={{ paddingTop: 0 }}>
            <label
              htmlFor="coil-target-select"
              style={{ fontSize: "0.86rem", fontWeight: 600, display: "block", marginBottom: "0.4rem" }}
            >
              Stellarator design
            </label>
            <select
              id="coil-target-select"
              className="select-sm"
              style={{ width: "100%", marginBottom: "0.5rem" }}
              value={sourceId}
              onChange={(e) => {
                const next = e.target.value;
                setSourceId(next);
                setChosenRadius(null);
                if (next !== "live-builder") setHandoffError(null);
                if (next === "live-builder" && builderSurface) {
                  applyRecommendedDefaults(
                    builderSurface.nfp,
                    builderSurface.minR0 ?? estimateMinR0FromBoundary(builderSurface.boundary),
                    builderSurface.boundary.r || 0.05,
                    builderSurface.minLGradB
                  );
                } else if (surfaces[next]) {
                  chooseSurface(next, surfaces[next]);
                } else {
                  const hit = entries.find((item) => item.slug === next);
                  if (hit) {
                    applyRecommendedDefaults(
                      hit.nfp,
                      hit.metrics.min_R0,
                      hit.metrics.eval_radius,
                      hit.metrics.min_L_grad_B
                    );
                  }
                }
              }}
            >
              {builderSurface && (
                <option value="live-builder">
                  Live Builder: {nameWithPeriods(builderSurface.name, builderSurface.nfp)}
                </option>
              )}
              {surfaces[UPLOAD] && (
                <option value={UPLOAD}>Your file: {nameWithPeriods(surfaces[UPLOAD].name, surfaces[UPLOAD].nfp)}</option>
              )}
              {purpose === "surface" && (
                <optgroup label="Exact surfaces, solved with VMEX">
                  {vmexDesigns.map(({ slug, name, nfp }) => (
                    <option key={slug} value={VMEX + slug}>
                      {nameWithPeriods(name, nfp)}
                    </option>
                  ))}
                </optgroup>
              )}
              <optgroup label={purpose === "surface" ? "Near-axis surfaces, approximate" : "Near-axis designs"}>
                {entries.map((e) => (
                  <option key={e.slug} value={e.slug}>
                    [{e.family} {e.order}] {e.name}
                  </option>
                ))}
              </optgroup>
            </select>

            {purpose === "surface" && (
              <div className="coil-upload">
                <label htmlFor="coil-upload">Or use your own plasma: a VMEC input file or a wout file</label>
                <input
                  id="coil-upload"
                  type="file"
                  onChange={(e) => e.target.files?.[0] && void readUpload(e.target.files[0])}
                />
                {uploadError && <p role="alert">{uploadError}</p>}
                {isExact ? (
                  exact && (
                    <p>
                      {`The page works at a major radius of 1 m and a field of 1 T. Downloads have the size of the design, ${exact.scale.toPrecision(3)} m and ${exact.B0.toPrecision(3)} T.`}
                      {exact.hasPlasmaField &&
                        " This plasma has pressure or current. The field it makes is left out, so B·n of the coils alone is not the full answer."}
                    </p>
                  )
                ) : (
                  <>
                    {sourceId !== "live-builder" && activePlasma && (
                      <div className="slider-row">
                        <label htmlFor="surface-radius">Minor radius</label>
                        <input
                          id="surface-radius"
                          type="range"
                          min={0.02}
                          max={0.15}
                          step={0.005}
                          value={activePlasma.boundary.r}
                          onChange={(e) => setChosenRadius(Number(e.target.value))}
                        />
                        <span className="mono">{activePlasma.boundary.r.toFixed(3)} m</span>
                      </div>
                    )}
                    <p>
                      This surface comes from a near-axis expansion, so it is approximate. The error grows with the minor
                      radius.
                    </p>
                  </>
                )}
              </div>
            )}

            <p style={{ margin: "0 0 0.85rem", fontSize: "0.78rem", color: "var(--ink-muted)" }}>
              Want a custom plasma? Shape one in the <a href={`${base}explore/`}>Live Builder</a> and click <strong>Build Coils</strong> to optimize modular coils directly for it.
            </p>

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.5rem" }}>
              <strong style={{ fontSize: "0.86rem" }}>
                {method === "field-jet" ? "Filament coils" : "Winding surface"}
              </strong>
              {activePlasma && (
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() =>
                    applyRecommendedDefaults(
                      activePlasma.nfp,
                      activePlasma.minR0,
                      activePlasma.plasmaRadius,
                      activePlasma.minLGradB
                    )
                  }
                >
                  Reset to defaults
                </button>
              )}
            </div>

            <div className="slider-row">
              <label htmlFor="coil-nhp">Coils per half period</label>
              <input
                id="coil-nhp"
                type="range"
                min={2}
                max={8}
                step={1}
                value={coilsPerHalfPeriod}
                onChange={(e) => {
                  setCoilsPerHalfPeriod(Number(e.target.value));
                  startRun();
                }}
              />
              <span className="mono">
                {coilsPerHalfPeriod} ({activePlasma ? 2 * activePlasma.nfp * coilsPerHalfPeriod : 0})
              </span>
            </div>

            {method === "field-jet" ? (
              <>
                <div className="slider-row">
                  <label htmlFor="coil-radius">Coil radius</label>
                  <input
                    id="coil-radius"
                    type="range"
                    min={0.18}
                    max={0.8}
                    step={0.01}
                    value={coilRadius}
                    onChange={(e) => {
                      setCoilRadius(Number(e.target.value));
                      startRun();
                    }}
                  />
                  <span className="mono">{coilRadius.toFixed(2)} m</span>
                </div>
                <div className="slider-row">
                  <label htmlFor="coil-order">Fourier order</label>
                  <input
                    id="coil-order"
                    type="range"
                    min={2}
                    max={6}
                    step={1}
                    value={fourierOrder}
                    onChange={(e) => {
                      setFourierOrder(Number(e.target.value));
                      startRun();
                    }}
                  />
                  <span className="mono">{fourierOrder}</span>
                </div>
                {objectives && (
                  <CoilObjectivesPanel
                    objectives={objectives}
                    resets={resets}
                    method={coilMethod}
                    purpose={purpose}
                    hasSurface={boundaryValid}
                    noSecond={noSecondReason}
                    onChange={(id, change) => setEdits({ ...edits, [id]: { ...edits[id], ...change } })}
                    onMethod={setCoilMethod}
                  />
                )}
                <div className="btn-row">
                  <button
                    type="button"
                    className={`btn btn-xs ${settingsChanged ? "btn-active" : ""}`}
                    disabled={!validFj || !hasFieldTerm}
                    onClick={() => validFj && startRun({ dofs: validFj.dofs, fourierOrder: validFj.fourierOrder })}
                  >
                    Continue from these coils
                  </button>
                  <button type="button" className="btn btn-xs" disabled={!hasFieldTerm} onClick={() => startRun()}>
                    Start again
                  </button>
                  <button type="button" className="btn btn-xs" disabled={!partial || !isSolving} onClick={stopRun}>
                    Stop
                  </button>
                </div>
                {(settingsChanged || !hasFieldTerm) && (
                  <p style={{ margin: "0.4rem 0 0", fontSize: "0.78rem", color: "var(--ink-muted)" }}>
                    {hasFieldTerm
                      ? "Your changes apply when you continue or start again."
                      : NO_FIELD_OBJECTIVE[purpose]}
                  </p>
                )}
              </>
            ) : (
              <>
                <div className="slider-row">
                  <label htmlFor="reg-dist">Distance</label>
                  <input
                    id="reg-dist"
                    type="range"
                    min={0.14}
                    max={0.44}
                    step={0.01}
                    value={coilDistance}
                    onChange={(e) => setCoilDistance(Number(e.target.value))}
                  />
                  <span className="mono">{coilDistance.toFixed(2)} m</span>
                </div>
                <div className="slider-row">
                  <label htmlFor="reg-lambda">Smoothness</label>
                  <input
                    id="reg-lambda"
                    type="range"
                    min={-17.0}
                    max={-11.5}
                    step={0.25}
                    value={log10Lambda}
                    onChange={(e) => setLog10Lambda(Number(e.target.value))}
                  />
                  <span className="mono">1e{log10Lambda.toFixed(1)}</span>
                </div>
                <div className="slider-row">
                  <label htmlFor="reg-modes">Phi modes</label>
                  <select
                    id="reg-modes"
                    className="select-sm"
                    value={potentialOrder}
                    onChange={(e) => setPotentialOrder(Number(e.target.value))}
                  >
                    <option value={3}>3 &times; 3 (24 modes)</option>
                    <option value={4}>4 &times; 4 (40 modes)</option>
                    <option value={5}>5 &times; 5 (60 modes)</option>
                  </select>
                  <span className="mono">REGCOIL</span>
                </div>
              </>
            )}
          </div>

          <div className="card">
            <strong style={{ fontSize: "0.86rem", display: "block", marginBottom: "0.45rem" }}>
              Download the coils{spacingProblem ? " (fails spacing rule)" : ""}
            </strong>
            {spacingProblem && (
              <p style={{ margin: "0 0 0.45rem", fontSize: "0.78rem", color: "var(--bad)" }}>
                {SPACING_RULE_FAILED} Use the files for study only.
              </p>
            )}
            {fitProblem && (
              <p style={{ margin: "0 0 0.45rem", fontSize: "0.78rem", color: "var(--warn)" }}>
                {fitProblem} VMEC input export is off.
              </p>
            )}

            <div className="btn-row" style={{ marginBottom: "0.45rem" }}>
              <button
                type="button"
                className="btn btn-sm btn-primary"
                disabled={!activeCoils || !activePlasma}
                onClick={() => {
                  const json = essosJsonText();
                  if (!json || !activePlasma) return;
                  triggerTextDownload(`essos_coils_${coilSlug}.json`, json, "application/json");
                }}
              >
                ESSOS Coils (.json)
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!activeCoils || !activePlasma}
                onClick={async () => {
                  const json = essosJsonText();
                  if (!json || !activePlasma) return;
                  notifyCopy(`ESSOS JSON (${coilSlug})`, await copyTextToClipboard(json));
                }}
              >
                Copy JSON
              </button>
            </div>

            <div className="btn-row" style={{ marginBottom: "0.45rem" }}>
              {method === "field-jet" ? (
                <>
                  <button
                    type="button"
                    className="btn btn-sm btn-accent"
                    disabled={!validFj || !activePlasma?.scriptSpec}
                    onClick={() => {
                      if (!validFj || !activePlasma?.scriptSpec) return;
                      triggerTextDownload(
                        `essos_nearax_coils_${coilSlug}.py`,
                        buildNearaxEssosFieldJetScript(
                          { ...activePlasma.scriptSpec, slug: coilSlug, plasmaBoundary: activePlasma.fieldJetTarget?.plasmaBoundary },
                          validFj
                        ),
                        "text/x-python"
                      );
                    }}
                  >
                    ESSOS + NEARAX (.py)
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!validFj || !activePlasma?.scriptSpec}
                    onClick={async () => {
                      if (!validFj || !activePlasma?.scriptSpec) return;
                      notifyCopy(
                        "ESSOS + NEARAX script",
                        await copyTextToClipboard(
                          buildNearaxEssosFieldJetScript(
                          { ...activePlasma.scriptSpec, slug: coilSlug, plasmaBoundary: activePlasma.fieldJetTarget?.plasmaBoundary },
                          validFj
                        )
                        )
                      );
                    }}
                  >
                    Copy .py
                  </button>
                </>
              ) : (
                <>
                  <button
                    type="button"
                    className="btn btn-sm btn-accent"
                    disabled={!validReg || !activePlasma}
                    onClick={() => {
                      if (!validReg || !activePlasma) return;
                      triggerTextDownload(
                        `essos_refine_${coilSlug}.py`,
                        buildEssosVmexCoilScript(activePlasma.name, coilSlug, validReg),
                        "text/x-python"
                      );
                    }}
                  >
                    ESSOS Refine (.py)
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!validReg || !activePlasma}
                    onClick={async () => {
                      if (!validReg || !activePlasma) return;
                      notifyCopy(
                        "ESSOS refinement script",
                        await copyTextToClipboard(
                          buildEssosVmexCoilScript(activePlasma.name, coilSlug, validReg)
                        )
                      );
                    }}
                  >
                    Copy .py
                  </button>
                </>
              )}
            </div>

            <div className="btn-row">
              <button
                type="button"
                className="btn btn-sm"
                disabled={!activeCoils || !activePlasma}
                onClick={() => {
                  const txt = makegridText();
                  if (!txt || !activePlasma) return;
                  triggerTextDownload(`coils.${coilSlug}`, txt, "text/plain");
                }}
              >
                MAKEGRID coils.*
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!activePlasma || !boundaryValid}
                onClick={() => {
                  if (!activePlasma || !boundaryValid) return;
                  triggerTextDownload(
                    `input.${coilSlug}`,
                    formatVmecInputNamelist(activePlasma.boundary, activePlasma.nfp, activePlasma.name),
                    "text/plain"
                  );
                }}
              >
                VMEC input.*
              </button>
            </div>
            <p
              style={{
                margin: "0.45rem 0 0",
                fontSize: "0.74rem",
                color: "var(--ink-muted)",
                overflowWrap: "anywhere",
              }}
            >
              Load exported JSON directly in Python with{" "}
              <code style={{ overflowWrap: "anywhere", wordBreak: "break-word" }}>
                essos.coils.Coils.from_json(&quot;essos_coils_{coilSlug}.json&quot;)
              </code>.
            </p>
            {copyStatus && (
              <p style={{ margin: "0.35rem 0 0", fontSize: "0.78rem", color: "var(--ok)" }}>
                {copyStatus}
              </p>
            )}
          </div>

          {(validFj || validReg) && (
            <div className="card" style={{ fontSize: "0.8rem", color: "var(--ink-muted)" }}>
              <strong style={{ color: "var(--ink)", display: "block", marginBottom: "0.3rem" }}>
                Results in numbers
              </strong>
              {validFj && (
                <>
                  {purpose === "axis" && (
                    <>
                      <div>
                        Field error on the axis, start to end:{" "}
                        <span className="mono">
                          {(100 * validFj.initialBRelError).toFixed(2)}% &rarr; {(100 * validFj.finalBRelError).toFixed(2)}%
                        </span>
                      </div>
                      <div>
                        Field gradient error, start to end:{" "}
                        <span className="mono">
                          {(100 * validFj.initialGradBRelError).toFixed(1)}% &rarr; {(100 * validFj.finalGradBRelError).toFixed(1)}%
                        </span>
                      </div>
                    </>
                  )}
                  <div>
                    Current / coil:{" "}
                    <span className="mono">{(Math.abs(validFj.coilCurrentA) / 1e6).toFixed(3)} MA</span>
                  </div>
                  <div>
                    Mean length:{" "}
                    <span className="mono">{validFj.meanCoilLength.toFixed(2)} m</span>
                  </div>
                  <div>
                    Distance between coils:{" "}
                    <span className="mono">{validFj.reached.coilDistance?.toFixed(3)} m</span>
                  </div>
                </>
              )}
              {validReg && (
                <>
                  <div>
                    Normal field, planar coils:{" "}
                    <span className="mono">{(100 * validReg.baselineBnOverB).toFixed(2)}%</span>
                  </div>
                  <div>
                    Normal field, current sheet:{" "}
                    <span className="mono">{(100 * validReg.sheetBnOverB).toFixed(2)}%</span>
                  </div>
                  <div>
                    Current / coil:{" "}
                    <span className="mono">{(validReg.coilCurrentA / 1e6).toFixed(3)} MA</span>
                  </div>
                  <div>
                    Mean length:{" "}
                    <span className="mono">{validReg.meanCoilLength.toFixed(2)} m</span>
                  </div>
                  <div>
                    Distance between coils:{" "}
                    <span className="mono">{validReg.minCoilCoilDistance.toFixed(3)} m</span>
                  </div>
                </>
              )}
            </div>
          )}
        </aside>

        <div className="coil-results">
          {solveErrorMsg && (
            <div className="alert-banner msg-first" role="alert">
              <div>{solveErrorMsg}</div>
              {(handoffError || (method === "regcoil" && activePlasma && !boundaryValid)) && (
                <div className="btn-row" style={{ marginTop: "0.55rem" }}>
                  <a
                    className="btn btn-sm btn-primary"
                    href={
                      activePlasma && sourceId !== "live-builder"
                        ? `${base}explore/?nearax=${encodeURIComponent(activePlasma.slug)}`
                        : `${base}explore/`
                    }
                  >
                    {handoffError ? "Return to Live Builder" : "Recompute Smaller Surface in Live Builder"}
                  </a>
                  {method === "regcoil" && eligibility?.filamentAvailable && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => setMethod("field-jet")}
                    >
                      Use filament coils instead
                    </button>
                  )}
                </div>
              )}
            </div>
          )}

          {verdict && (
            <div className={`${verdict.good && lineVerdict?.good !== false ? "info-banner" : "alert-banner"} msg-first`} role="status">
              <strong>{verdict.text}</strong>
              {fieldLines && ` ${lineVerdict?.text ?? "Following the field lines of these coils."}`}
              {validFj && (validFj.excludedPlasmaCurrent || validFj.excludedPlasmaPressure) && " The field made by the plasma is left out."}
              {stopped && " You stopped the search, so these are the coils at that step."}
              {validFj && run.coilMethod === "weighted" && validFj.limits.some(({ met }) => !met) && (
                <p className="coil-enforce">
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={isSolving}
                    onClick={() => {
                      setCoilMethod("augmented");
                      startRun({ dofs: validFj.dofs, fourierOrder: validFj.fourierOrder }, "augmented");
                    }}
                  >
                    Enforce the limits
                  </button>{" "}
                  goes on from these coils with the augmented Lagrangian.
                </p>
              )}
              {(spacingProblem || boundaryErrorReason || coilWarnings.length > 0 || physicsNotes.length > 0) && (
                <ul className="coil-notes">
                  {spacingProblem && (
                    <li>
                      {spacingProblem} Use these coils for study only. Try fewer coils per half period, or a larger weight
                      of "Distance between coils" or "Distance to the plasma".
                    </li>
                  )}
                  {boundaryErrorReason && surfaceNote}
                  {[...coilWarnings, ...physicsNotes].map((note) => (
                    <li key={note}>{note}</li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {!solveErrorMsg && method === "regcoil" && physicsNotes.length > 0 && (
            <div className="info-banner msg-first" role="status">
              <strong>{!vacCheck.ok ? "What is left out:" : "Solver note:"}</strong> {physicsNotes.join(" ")}
            </div>
          )}

          {validReg && spacingProblem && (
            <div className="alert-banner msg-first" role="alert">
              <strong>{SPACING_RULE_FAILED}</strong> {spacingProblem} Use these coils for study only.
            </div>
          )}

          {validReg && coilWarnings.length > 0 && (
            <div
              className="alert-banner msg-first"
              style={{ borderLeftColor: "var(--warn)", background: "#fdf7ee", color: "#6b3b09" }}
            >
              <strong>Advice:</strong> {coilWarnings.join(" ")}
            </div>
          )}

          {validReg && (
            <p className="msg-first" style={{ margin: 0, fontSize: "0.8rem", color: "var(--ink-muted)" }}>
              The normal field is |B·n| averaged over the plasma surface, divided by the average |B| there.
              It is not the field error on the magnetic axis, which is not computed for winding-surface coils.
            </p>
          )}

          {method === "field-jet" && !solveErrorMsg && (
            <p className="msg-first" style={{ margin: 0, fontSize: "0.8rem", color: "var(--ink-muted)" }}>
              {SEARCH_SUMMARY[purpose]}
              {purpose === "axis" &&
                boundaryValid &&
                ` The plasma surface in the picture is approximate${objectives?.normalField.on ? "" : " and is not used for the field"}.`}
            </p>
          )}

          {validFj && (
            <div
              className="grid-4"
              style={{ opacity: isSolving ? 0.65 : 1, transition: "opacity 120ms ease" }}
            >
              {purpose === "surface" ? (
                <>
                  <div className="stat-card">
                    <div className="stat-label">B·n/B, surface average</div>
                    <div className="stat-value">{(100 * (validFj.plasmaBnOverB ?? 0)).toFixed(2)}%</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">B·n/B, largest value</div>
                    <div className="stat-value">
                      {(100 * validFj.plasmaBnOverBGrid.reduce((most, v) => Math.max(most, Math.abs(v)), 0)).toFixed(1)}%
                    </div>
                  </div>
                </>
              ) : (
                <>
                  <div className="stat-card">
                    <div className="stat-label">Field error on the axis</div>
                    <div className="stat-value">{(100 * validFj.finalBRelError).toFixed(2)}%</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">Field gradient error on the axis</div>
                    <div className="stat-value">{(100 * validFj.finalGradBRelError).toFixed(1)}%</div>
                  </div>
                  {validFj.finalSecondError !== null && (
                    <div className="stat-card">
                      <div className="stat-label">Second derivative error on the axis</div>
                      <div className="stat-value">{(100 * validFj.finalSecondError).toFixed(1)}%</div>
                    </div>
                  )}
                </>
              )}
              <div className="stat-card">
                <div className="stat-label">Largest curvature</div>
                <div className="stat-value">{validFj.maxCurvature.toFixed(2)} /m</div>
              </div>
              {boundaryValid ? (
                <div className="stat-card">
                  <div className="stat-label">Distance to the plasma</div>
                  <div className="stat-value">{validFj.reached.plasmaDistance?.toFixed(3)} m</div>
                </div>
              ) : (
                <div className="stat-card">
                  <div className="stat-label">Distance between coils</div>
                  <div className="stat-value">{validFj.reached.coilDistance?.toFixed(3)} m</div>
                </div>
              )}
            </div>
          )}

          {shownFj && shownFj.limits.length > 0 && (
            <table className="coil-limits" style={{ opacity: isSolving ? 0.65 : 1 }}>
              <thead>
                <tr>
                  <th>Limit</th>
                  <th>Reached</th>
                  <th>Allowed</th>
                  <th>Met within 1%</th>
                </tr>
              </thead>
              <tbody>
                {shownFj.limits.map(({ id, value, limit, met }) => {
                  const { label, unit, scale, isMinimum } = COIL_TERMS.find((term) => term.id === id)!;
                  return (
                    <tr key={id}>
                      <td>{label}</td>
                      <td className="mono">{Number((value * scale).toPrecision(3))} {unit}</td>
                      <td className="mono">
                        {isMinimum ? "at least" : "at most"} {Number((limit * scale).toPrecision(3))}
                      </td>
                      <td style={{ color: met ? "var(--ok)" : "var(--bad)" }}>{met ? "yes" : "no"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}

          {validReg && (
            <div
              className="grid-4"
              style={{ opacity: isSolving ? 0.65 : 1, transition: "opacity 120ms ease" }}
            >
              <div className="stat-card">
                <div className="stat-label">B·n/B on the plasma surface</div>
                <div className="stat-value">{(100 * validReg.coilBnOverB).toFixed(2)}%</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Distance between coils</div>
                <div className="stat-value">{validReg.minCoilCoilDistance.toFixed(3)} m</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Distance to the plasma</div>
                <div className="stat-value">{validReg.minCoilPlasmaDistance.toFixed(3)} m</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Largest curvature</div>
                <div className="stat-value">{validReg.maxCurvature.toFixed(1)} /m</div>
              </div>
            </div>
          )}

          <div className="plot-first" style={{ opacity: isSolving && activeCoils ? 0.7 : 1, transition: "opacity 120ms ease" }}>
            <FluxSurface3D
              mesh={boundaryValid ? plasmaMesh : null}
              hideSurface={!boundaryValid}
              axisPositionsOverride={axisPositionsOverride}
              height={520}
              title={
                activePlasma
                  ? solveErrorMsg
                    ? `${activePlasma.name} · Modular Coils Unavailable`
                    : `${activePlasma.name} · ${activeCoils ? `${activeCoils.length} Modular Coils` : "Optimizing..."}${!boundaryValid ? " (Axis-Only View)" : ""}`
                  : solveErrorMsg
                    ? "Modular Coils Unavailable"
                    : "Modular Coil Set"
              }
              coils={shownCoils}
              windingBoundary={boundaryValid ? (validReg?.windingBoundary ?? null) : null}
              windingNfp={activePlasma?.nfp ?? 2}
              bnOverlay={boundaryValid ? bnOverlay : null}
            />
          </div>

          {shownFj && <CoilRunPlot history={shownFj.history} purpose={purpose} />}
          {validFj && <FilamentDiagnosticsPlots res={validFj} purpose={purpose} />}
          {fieldLines && <FieldLinePlot request={fieldLines} onDone={onFieldLines} />}
        </div>
      </div>
    </div>
  );
}
