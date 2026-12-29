import { useEffect, useMemo, useRef, useState } from "react";
import type { CoilSolveInput, CoilSolveResult } from "../lib/coilSolver";
import {
  buildFieldJetTargetFromNearAxis,
  type FieldJetCoilInput,
  type FieldJetCoilResult,
  type NearAxisFieldJetTarget,
  isVacuumZeroCurrentZeroPressure,
} from "../lib/fieldJetCoilSolver";
import { solveNearAxis, type BoozerHeatmap } from "../lib/nearAxisMath";
import { solveNearAxisQi } from "../lib/nearAxisQi";
import {
  buildVmecFluxSurfaceMesh,
  validateVmecBoundary,
  type VmecBoundaryData,
} from "../lib/vmecSurface";
import { triggerTextDownload } from "../lib/exportFormats";
import {
  selectCurrentCoilResult,
  type AcceptedCoilWorkerResult,
} from "../lib/builderWorkerState";
import {
  buildEssosVmexCoilScript,
  buildNearaxEssosFieldJetScript,
  copyTextToClipboard,
  formatMakegridCoilsFile,
  formatVmecInputNamelist,
  type NearaxDatabaseEntry,
  type NearaxScriptSpec,
} from "../lib/wave2Exports";
import FluxSurface3D from "./FluxSurface3D";

export const LIVE_BUILDER_SURFACE_KEY = "uwplasma_wave2_live_surface_v1";

interface SerializedFieldJet {
  name: string;
  slug: string;
  nfp: number;
  B0: number;
  axisLength: number;
  phi: number[];
  axisPoints: number[];
  axisNormals: number[];
  axisBinormals: number[];
  BTarget: number[];
  gradBTarget: number[];
  plasmaRadius: number;
}

interface SavedBuilderSurface {
  name: string;
  slug: string;
  nfp: number;
  B0: number;
  B0Vals?: number[];
  G0?: number;
  I2?: number;
  p2?: number;
  boundary: VmecBoundaryData;
  scriptSpec?: NearaxScriptSpec;
  fieldJetTarget?: SerializedFieldJet | null;
}

interface CoilSolverStudioProps {
  baseUrl: string;
}

const CURV_COLORS = ["#c5050c", "#1d3e6a", "#1b6b3a", "#b45309", "#6d28d9", "#0f766e", "#475569", "#9b1c2c"];

function entryToFieldJetTarget(e: NearaxDatabaseEntry): NearAxisFieldJetTarget | null {
  if (e.mode === "qi") {
    const sol = solveNearAxisQi({
      nfp: e.nfp,
      rc: e.inputs.rc,
      zs: e.inputs.zs,
      B0_vals: e.inputs.B0_vals ?? [1.0, 0.12],
      d_over_curvature: e.inputs.d_over_curvature ?? 0.6,
      d_svals: e.inputs.d_svals ?? [0.0],
      omn_method: e.inputs.omn_method ?? "simple-fourier",
      k_buffer: e.inputs.k_buffer ?? 4,
      p_buffer: e.inputs.p_buffer ?? 5,
      delta: e.inputs.delta,
      nphi: 61,
    });
    if (sol.status !== "ok") return null;
    return buildFieldJetTargetFromNearAxis(sol, {
      name: e.name,
      slug: e.slug,
      I2: e.inputs.I2 ?? 0.0,
      p2: e.inputs.p2 ?? 0.0,
      plasmaRadius: e.metrics.eval_radius,
      plasmaBoundary: e.vmec_boundary,
      nEval: 18,
    });
  }
  const sol = solveNearAxis({
    nfp: e.nfp,
    rc: e.inputs.rc,
    zs: e.inputs.zs,
    etabar: e.inputs.etabar ?? 1.0,
    B0: e.inputs.B0 ?? 1.0,
    I2: e.inputs.I2 ?? 0.0,
    nphi: 51,
  });
  if (sol.status !== "ok") return null;
  return buildFieldJetTargetFromNearAxis(sol, {
    name: e.name,
    slug: e.slug,
    B0: e.inputs.B0 ?? 1.0,
    etabar: e.inputs.etabar ?? 1.0,
    I2: e.inputs.I2 ?? 0.0,
    p2: e.inputs.p2 ?? 0.0,
    plasmaRadius: e.metrics.eval_radius,
    plasmaBoundary: e.vmec_boundary,
    nEval: 18,
  });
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

function FieldJetDiagnosticsPlots({ res }: { res: FieldJetCoilResult }) {
  const n = res.phiAxis.length;
  const phiMax = n > 0 ? res.phiAxis[n - 1] : 1;

  // Plot 1: On-axis |B|(phi) target vs initial vs optimized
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
  const pL = 48;
  const pR = 12;
  const pT = 12;
  const pB = 28;
  const pw = W - pL - pR;
  const ph = H - pT - pB;

  const bx = (v: number) => pL + (phiMax > 0 ? (v / phiMax) * pw : 0);
  const by = (v: number) => pT + ph - ((v - bMin) / Math.max(1e-6, bMax - bMin)) * ph;

  const linePts = (arr: Float64Array) =>
    Array.from(arr, (v, i) => `${bx(res.phiAxis[i]).toFixed(1)},${by(v).toFixed(1)}`).join(" ");

  // Plot 2: Coil curvature kappa(s) vs kappa_max target
  let kMaxPlot = Math.max(res.maxCurvatureTarget * 1.15, res.maxCurvature * 1.08, 1.0);
  const ky = (v: number) => pT + ph - (v / kMaxPlot) * ph;

  return (
    <div
      className="grid-2"
      style={{ paddingTop: "1.25rem", borderTop: "1px solid var(--rule)", alignItems: "start" }}
    >
      <div>
        <div style={{ marginBottom: "0.45rem", fontFamily: "var(--display)", fontSize: "0.96rem", fontWeight: 500 }}>
          On-Axis |B|(phi): Target vs Optimized Coils
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block", background: "#faf9f6" }}>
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
          <polyline fill="none" stroke="#17191c" strokeWidth="2.0" points={linePts(res.bTargetMag)} />
          <polyline fill="none" stroke="#c5050c" strokeWidth="1.8" points={linePts(res.bOptimizedMag)} />
          <text x={pL + pw * 0.5} y={H - 6} textAnchor="middle" fontSize="9" fontFamily="ui-monospace, monospace" fill="#5a616d">
            Toroidal angle phi [0, 2pi/nfp] (T)
          </text>
        </svg>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.85rem", marginTop: "0.35rem", fontSize: "0.75rem", color: "var(--ink-muted)" }}>
          <span><span style={{ display: "inline-block", width: 12, height: 2, background: "#17191c", marginRight: 4, verticalAlign: "middle" }} />Target vacuum |B_0|</span>
          <span><span style={{ display: "inline-block", width: 12, height: 2, background: "#c5050c", marginRight: 4, verticalAlign: "middle" }} />Optimized coils</span>
          <span><span style={{ display: "inline-block", width: 12, height: 2, background: "#94a3b8", marginRight: 4, verticalAlign: "middle" }} />Initial circles</span>
        </div>
      </div>

      <div>
        <div style={{ marginBottom: "0.45rem", fontFamily: "var(--display)", fontSize: "0.96rem", fontWeight: 500 }}>
          Modular Coil Curvature kappa(s) [1/m]
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block", background: "#faf9f6" }}>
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
            target kappa_max = {res.maxCurvatureTarget.toFixed(1)} /m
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
                strokeWidth="1.5"
                points={pts}
              />
            );
          })}
          <text x={pL + pw * 0.5} y={H - 6} textAnchor="middle" fontSize="9" fontFamily="ui-monospace, monospace" fill="#5a616d">
            Coil arclength parameter s / L (base coils 1 to {res.coilsPerHalfPeriod})
          </text>
        </svg>
        <div style={{ marginTop: "0.35rem", fontSize: "0.75rem", color: "var(--ink-muted)" }}>
          Peak curvature across all {res.totalCoils} coils: <span className="mono">{res.maxCurvature.toFixed(2)} m^-1</span> · Mean perimeter: <span className="mono">{res.meanCoilLength.toFixed(2)} m</span>
        </div>
      </div>
    </div>
  );
}

export default function CoilSolverStudio({ baseUrl }: CoilSolverStudioProps) {
  const base = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  const [entries, setEntries] = useState<NearaxDatabaseEntry[]>([]);
  const [builderSurface, setBuilderSurface] = useState<SavedBuilderSurface | null>(null);
  const [sourceId, setSourceId] = useState<string>("precise-qa");
  const [method, setMethod] = useState<"field-jet" | "regcoil">("field-jet");
  const [loadError, setLoadError] = useState<string | null>(null);

  // Shared & Mode A (Field-Jet) controls
  const [coilsPerHalfPeriod, setCoilsPerHalfPeriod] = useState<number>(4);
  const [coilRadius, setCoilRadius] = useState<number>(0.34);
  const [fourierOrder, setFourierOrder] = useState<number>(4);
  const [maxCurvatureTarget, setMaxCurvatureTarget] = useState<number>(6.0);
  const [curvatureWeight, setCurvatureWeight] = useState<number>(0.6);
  const [clearanceWeight, setClearanceWeight] = useState<number>(1.0);

  // Mode B (REGCOIL) controls
  const [coilDistance, setCoilDistance] = useState<number>(0.24);
  const [log10Lambda, setLog10Lambda] = useState<number>(-16.0);
  const [potentialOrder, setPotentialOrder] = useState<number>(4);

  const [acceptedFj, setAcceptedFj] =
    useState<AcceptedCoilWorkerResult<FieldJetCoilResult> | null>(null);
  const [acceptedReg, setAcceptedReg] =
    useState<AcceptedCoilWorkerResult<CoilSolveResult> | null>(null);
  const [copyStatus, setCopyStatus] = useState<string | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const reqIdRef = useRef<number>(0);
  const reqKeyMapRef = useRef<Map<number, string>>(new Map());

  useEffect(() => {
    let active = true;
    try {
      const raw = sessionStorage.getItem(LIVE_BUILDER_SURFACE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as SavedBuilderSurface;
        if (parsed && parsed.boundary && Array.isArray(parsed.boundary.modes)) {
          setBuilderSurface(parsed);
        }
      }
    } catch {
      // Ignore unavailable sessionStorage
    }

    fetch(`${base}data/nearax-db-v1/catalog.json`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<{ entries: NearaxDatabaseEntry[] }>;
      })
      .then((data) => {
        if (!active) return;
        setEntries(data.entries);
        const params = new URLSearchParams(window.location.search);
        const srcParam = params.get("source");
        const nearaxParam = params.get("nearax");
        if (srcParam === "builder") {
          setSourceId("live-builder");
        } else if (nearaxParam && data.entries.some((e) => e.slug === nearaxParam)) {
          setSourceId(nearaxParam);
          const hit = data.entries.find((e) => e.slug === nearaxParam);
          if (hit && hit.nfp === 1) setCoilsPerHalfPeriod(6);
        }
      })
      .catch((err) => {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : "Failed to load plasma catalog");
      });

    return () => {
      active = false;
    };
  }, [base]);

  const activePlasma = useMemo(() => {
    if (sourceId === "live-builder" && builderSurface) {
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
          I2: builderSurface.I2 ?? builderSurface.scriptSpec?.I2 ?? 0.0,
          p2: builderSurface.p2 ?? builderSurface.scriptSpec?.p2 ?? 0.0,
          plasmaRadius: s.plasmaRadius,
          plasmaBoundary: builderSurface.boundary,
        };
      }
      return {
        name: builderSurface.name,
        slug: builderSurface.slug,
        nfp: builderSurface.nfp,
        B0: builderSurface.B0,
        B0Vals: builderSurface.B0Vals ?? builderSurface.scriptSpec?.B0_vals,
        axisG0: builderSurface.G0,
        I2: builderSurface.I2 ?? builderSurface.scriptSpec?.I2 ?? 0.0,
        p2: builderSurface.p2 ?? builderSurface.scriptSpec?.p2 ?? 0.0,
        boundary: builderSurface.boundary,
        boozer: null as BoozerHeatmap | null,
        fieldJetTarget: fj,
        scriptSpec: builderSurface.scriptSpec ?? null,
      };
    }
    const found = entries.find((e) => e.slug === sourceId) ?? entries[0] ?? null;
    if (!found) return null;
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
      B0: found.inputs.B0 ?? found.inputs.B0_vals?.[0] ?? 1.0,
      B0Vals: found.inputs.B0_vals,
      axisG0: found.metrics.G0,
      I2: found.inputs.I2 ?? 0.0,
      p2: found.inputs.p2 ?? 0.0,
      boundary: found.vmec_boundary,
      boozer,
      fieldJetTarget: entryToFieldJetTarget(found),
      scriptSpec: entryToSpec(found),
    };
  }, [sourceId, builderSurface, entries]);

  const plasmaMesh = useMemo(() => {
    if (!activePlasma) return null;
    return buildVmecFluxSurfaceMesh(activePlasma.boundary, activePlasma.nfp, activePlasma.boozer, 40, 32);
  }, [activePlasma]);

  const boundaryCheck = activePlasma ? validateVmecBoundary(activePlasma.boundary, 0.02) : null;
  const boundaryValid = Boolean(boundaryCheck?.ok);
  const boundaryErrorReason = boundaryCheck && !boundaryCheck.ok ? boundaryCheck.reason : null;

  const vacCheck = activePlasma
    ? isVacuumZeroCurrentZeroPressure(activePlasma.I2, activePlasma.p2)
    : { ok: true, hasCurrent: false, hasPressure: false };
  const hasCurrent = vacCheck.hasCurrent;
  const hasPressure = vacCheck.hasPressure;
  const fjBlockedReason =
    method === "field-jet" && activePlasma
      ? !vacCheck.ok
        ? `Vacuum on-axis field-jet filament optimization requires a vacuum equilibrium (I2 = 0 and p2 = 0), while ${activePlasma.name} has ${[
            hasCurrent ? `I2 = ${(activePlasma.I2 ?? 0).toPrecision(4)}` : "",
            hasPressure ? `p2 = ${(activePlasma.p2 ?? 0).toExponential(2)} Pa/m^2` : "",
          ]
            .filter(Boolean)
            .join(" and ")}. Switch to Winding-Surface (REGCOIL) mode or choose a vacuum stellarator.`
        : !activePlasma.fieldJetTarget
          ? `No near-axis field-jet target is available for ${activePlasma.name}. Switch to Winding-Surface (REGCOIL) mode.`
          : null
      : null;
  const regBlockedReason =
    method === "regcoil" && activePlasma && boundaryErrorReason
      ? `Winding-surface (REGCOIL) mode blocked because the stored VMEC boundary exceeds the 2% surface fit limit: ${boundaryErrorReason} Use Near-Axis Field-Jet mode (axis-only) or reduce minor radius in the Live Builder.`
      : null;
  const activeBlockedReason = fjBlockedReason ?? regBlockedReason;

  const currentRequestKey = activePlasma
    ? JSON.stringify(
        method === "field-jet"
          ? [
              "field-jet",
              sourceId,
              activePlasma.slug,
              coilsPerHalfPeriod,
              coilRadius,
              fourierOrder,
              maxCurvatureTarget,
              curvatureWeight,
              clearanceWeight,
              activePlasma.I2 ?? 0,
            ]
          : [
              "regcoil",
              sourceId,
              activePlasma.slug,
              coilsPerHalfPeriod,
              coilDistance,
              log10Lambda,
              potentialOrder,
              activePlasma.B0,
            ]
      )
    : "";

  useEffect(() => {
    const w = new Worker(new URL("../workers/coilSolver.worker.ts", import.meta.url), {
      type: "module",
    });
    workerRef.current = w;
    w.onmessage = (
      ev: MessageEvent<{
        requestId: number;
        method: "field-jet" | "regcoil";
        result: CoilSolveResult | FieldJetCoilResult;
      }>
    ) => {
      if (ev.data.requestId !== reqIdRef.current) return;
      const reqKey = reqKeyMapRef.current.get(ev.data.requestId);
      reqKeyMapRef.current.clear();
      if (!reqKey) return;
      if (ev.data.method === "field-jet") {
        setAcceptedFj({
          requestId: ev.data.requestId,
          key: reqKey,
          method: "field-jet",
          result: ev.data.result as FieldJetCoilResult,
        });
      } else {
        setAcceptedReg({
          requestId: ev.data.requestId,
          key: reqKey,
          method: "regcoil",
          result: ev.data.result as CoilSolveResult,
        });
      }
    };
    return () => {
      w.terminate();
      workerRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!activePlasma || !workerRef.current || !currentRequestKey) return;
    if (activeBlockedReason) {
      reqIdRef.current += 1;
      reqKeyMapRef.current.clear();
      return;
    }
    const id = ++reqIdRef.current;
    reqKeyMapRef.current.set(id, currentRequestKey);

    if (method === "field-jet" && activePlasma.fieldJetTarget) {
      const fieldJetInput: FieldJetCoilInput = {
        target: activePlasma.fieldJetTarget,
        coilsPerHalfPeriod,
        coilRadius,
        fourierOrder,
        maxCurvatureTarget,
        curvatureWeight,
        clearanceWeight,
        maxIterations: 260,
      };
      workerRef.current.postMessage({ requestId: id, method: "field-jet", fieldJetInput });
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
    };
    workerRef.current.postMessage({ requestId: id, method: "regcoil", input });
  }, [
    activePlasma,
    method,
    activeBlockedReason,
    currentRequestKey,
    coilsPerHalfPeriod,
    coilRadius,
    fourierOrder,
    maxCurvatureTarget,
    curvatureWeight,
    clearanceWeight,
    coilDistance,
    log10Lambda,
    potentialOrder,
  ]);

  const notifyCopy = (label: string, ok: boolean) => {
    setCopyStatus(ok ? `Copied ${label}.` : `Clipboard unavailable for ${label}.`);
    setTimeout(() => setCopyStatus(null), 2400);
  };

  if (loadError) {
    return <div className="alert-banner">Could not load coil solver presets: {loadError}</div>;
  }

  const fjReconciled = selectCurrentCoilResult(acceptedFj, currentRequestKey, "field-jet");
  const regReconciled = selectCurrentCoilResult(acceptedReg, currentRequestKey, "regcoil");
  const isSolving =
    !activeBlockedReason && (method === "field-jet" ? fjReconciled.isSolving : regReconciled.isSolving);
  const validFj =
    method === "field-jet" && !activeBlockedReason && fjReconciled.canExport
      ? fjReconciled.currentResult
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
      ? fjReconciled.currentResult.reason || "Field-jet coil optimization failed."
      : method === "regcoil" &&
          regReconciled.isCurrent &&
          regReconciled.currentResult?.status === "infeasible"
        ? regReconciled.currentResult.reason || "REGCOIL winding-surface solve failed."
        : null);
  const activeCoils = validFj ? validFj.coils : validReg ? validReg.coils : null;

  const bnOverlay = validFj && validFj.plasmaBnOverBGrid.length > 0
    ? {
        values: validFj.plasmaBnOverBGrid,
        nTheta: validFj.plasmaGridNTheta,
        nPhiPerPeriod: validFj.plasmaGridNPhiPerPeriod,
        nfp: validFj.nfp,
      }
    : validReg
      ? {
          values: validReg.plasmaBnOverB,
          nTheta: validReg.plasmaGridNTheta,
          nPhiPerPeriod: validReg.plasmaGridNPhiPerPeriod,
          nfp: validReg.nfp,
        }
      : null;

  const makegridText = (): string | null => {
    if (!activePlasma) return null;
    if (validReg) return formatMakegridCoilsFile(validReg, activePlasma.slug);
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
          coilBnOverB: validFj.plasmaBnOverB ?? 0,
          coilBnOverBRms: 0,
          coilBnOverBMax: 0,
          fB: 0,
          fK: 0,
          minCoilPlasmaDistance: validFj.minCoilPlasmaDistance,
          minCoilCoilDistance: validFj.minCoilCoilDistance,
          meanCoilLength: validFj.meanCoilLength,
          islandLoopCount: 0,
          fallbackLoopCount: 0,
          warnings: [],
          numPotentialModes: 0,
          runtimeMs: validFj.runtimeMs,
          windingBoundary: activePlasma.boundary,
          coils: validFj.coils,
          plasmaBnOverB: validFj.plasmaBnOverBGrid,
          plasmaGridNTheta: validFj.plasmaGridNTheta,
          plasmaGridNPhiPerPeriod: validFj.plasmaGridNPhiPerPeriod,
        },
        activePlasma.slug
      );
    }
    return null;
  };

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
        <div className="btn-row" role="tablist" aria-label="Coil design method">
          <button
            type="button"
            role="tab"
            aria-selected={method === "field-jet"}
            className={`btn btn-sm ${method === "field-jet" ? "btn-active" : ""}`}
            onClick={() => setMethod("field-jet")}
          >
            Near-Axis Field-Jet Filaments (L-BFGS)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={method === "regcoil"}
            className={`btn btn-sm ${method === "regcoil" ? "btn-active" : ""}`}
            onClick={() => setMethod("regcoil")}
          >
            Winding-Surface Current Potential (REGCOIL)
          </button>
        </div>

        <span className="mono" style={{ fontSize: "0.78rem", color: "var(--ink-muted)" }}>
          {solveErrorMsg
            ? "Unavailable"
            : validFj
              ? `${validFj.totalCoils} coils · ${validFj.iterations} L-BFGS iters · ${validFj.runtimeMs.toFixed(0)} ms${validFj.converged ? "" : validFj.warnings.length > 0 && validFj.warnings.every((w) => w.startsWith("L-BFGS ")) ? " (note)" : " (check warnings)"}`
              : validReg
                ? `${validReg.totalCoils} coils · Cholesky · ${validReg.runtimeMs.toFixed(0)} ms`
                : "Solving..."}
        </span>
      </div>

      <div className="panel-split">
        <aside className="studio-rail">
          <div className="card" style={{ paddingTop: 0 }}>
            <strong style={{ fontSize: "0.86rem", display: "block", marginBottom: "0.4rem" }}>
              Target Near-Axis Stellarator
            </strong>
            <select
              className="select-sm"
              style={{ width: "100%", marginBottom: "0.5rem" }}
              value={sourceId}
              onChange={(e) => {
                const next = e.target.value;
                setSourceId(next);
                const hit = entries.find((item) => item.slug === next);
                if (hit && hit.nfp === 1 && coilsPerHalfPeriod < 6) setCoilsPerHalfPeriod(6);
                else if (hit && hit.nfp >= 4 && coilsPerHalfPeriod > 4) setCoilsPerHalfPeriod(3);
              }}
            >
              {builderSurface && (
                <option value="live-builder">
                  Live Builder: {builderSurface.name} (nfp={builderSurface.nfp})
                </option>
              )}
              {entries.map((e) => (
                <option key={e.slug} value={e.slug}>
                  [{e.family} {e.order}] {e.name}
                </option>
              ))}
            </select>

            <p style={{ margin: "0 0 0.85rem", fontSize: "0.78rem", color: "var(--ink-muted)" }}>
              Design a custom vacuum plasma in the <a href={`${base}explore/`}>Live Builder</a> and click Build Coils to optimize directly for its vacuum on-axis field (B_0, grad B_0).
            </p>

            <strong style={{ fontSize: "0.86rem", display: "block", marginBottom: "0.5rem" }}>
              {method === "field-jet" ? "Field-Jet Filament Controls" : "REGCOIL Winding-Surface Controls"}
            </strong>

            <div className="slider-row">
              <span>Coils / hp</span>
              <input
                type="range"
                min={2}
                max={8}
                step={1}
                value={coilsPerHalfPeriod}
                onChange={(e) => setCoilsPerHalfPeriod(Number(e.target.value))}
              />
              <span className="mono">
                {coilsPerHalfPeriod} ({activePlasma ? 2 * activePlasma.nfp * coilsPerHalfPeriod : 0})
              </span>
            </div>

            {method === "field-jet" ? (
              <>
                <div className="slider-row">
                  <span>Coil radius</span>
                  <input
                    type="range"
                    min={0.18}
                    max={0.52}
                    step={0.01}
                    value={coilRadius}
                    onChange={(e) => setCoilRadius(Number(e.target.value))}
                  />
                  <span className="mono">{coilRadius.toFixed(2)} m</span>
                </div>
                <div className="slider-row">
                  <span>Fourier M</span>
                  <input
                    type="range"
                    min={2}
                    max={6}
                    step={1}
                    value={fourierOrder}
                    onChange={(e) => setFourierOrder(Number(e.target.value))}
                  />
                  <span className="mono">{fourierOrder}</span>
                </div>
                <div className="slider-row">
                  <span>kappa_max</span>
                  <input
                    type="range"
                    min={2.5}
                    max={12.0}
                    step={0.5}
                    value={maxCurvatureTarget}
                    onChange={(e) => setMaxCurvatureTarget(Number(e.target.value))}
                  />
                  <span className="mono">{maxCurvatureTarget.toFixed(1)} /m</span>
                </div>
                <div className="slider-row">
                  <span>Curv. wt</span>
                  <input
                    type="range"
                    min={0.0}
                    max={4.0}
                    step={0.1}
                    value={curvatureWeight}
                    onChange={(e) => setCurvatureWeight(Number(e.target.value))}
                  />
                  <span className="mono">{curvatureWeight.toFixed(1)}</span>
                </div>
                <div className="slider-row">
                  <span>Clear. wt</span>
                  <input
                    type="range"
                    min={0.0}
                    max={4.0}
                    step={0.1}
                    value={clearanceWeight}
                    onChange={(e) => setClearanceWeight(Number(e.target.value))}
                  />
                  <span className="mono">{clearanceWeight.toFixed(1)}</span>
                </div>
              </>
            ) : (
              <>
                <div className="slider-row">
                  <span>Distance</span>
                  <input
                    type="range"
                    min={0.12}
                    max={0.48}
                    step={0.01}
                    value={coilDistance}
                    onChange={(e) => setCoilDistance(Number(e.target.value))}
                  />
                  <span className="mono">{coilDistance.toFixed(2)} m</span>
                </div>
                <div className="slider-row">
                  <span>log10(lam)</span>
                  <input
                    type="range"
                    min={-18.0}
                    max={-11.5}
                    step={0.25}
                    value={log10Lambda}
                    onChange={(e) => setLog10Lambda(Number(e.target.value))}
                  />
                  <span className="mono">1e{log10Lambda.toFixed(1)}</span>
                </div>
                <div className="slider-row">
                  <span>Phi modes</span>
                  <select
                    className="select-sm"
                    value={potentialOrder}
                    onChange={(e) => setPotentialOrder(Number(e.target.value))}
                  >
                    <option value={3}>3 x 3 (24 modes)</option>
                    <option value={4}>4 x 4 (40 modes)</option>
                    <option value={5}>5 x 5 (60 modes)</option>
                  </select>
                  <span className="mono">Cholesky</span>
                </div>
              </>
            )}
          </div>

          <div className="card">
            <strong style={{ fontSize: "0.86rem", display: "block", marginBottom: "0.45rem" }}>
              Coil &amp; Script Exports
            </strong>
            <div className="btn-row" style={{ marginBottom: "0.4rem" }}>
              <button
                type="button"
                className="btn btn-sm btn-primary"
                disabled={!activeCoils || !activePlasma}
                onClick={() => {
                  const txt = makegridText();
                  if (!txt || !activePlasma) return;
                  triggerTextDownload(`coils.${activePlasma.slug}`, txt, "text/plain");
                }}
              >
                Download coils.*
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!activeCoils || !activePlasma}
                onClick={async () => {
                  const txt = makegridText();
                  if (!txt || !activePlasma) return;
                  notifyCopy(`coils.${activePlasma.slug}`, await copyTextToClipboard(txt));
                }}
              >
                Copy coils.*
              </button>
            </div>

            <div className="btn-row" style={{ marginBottom: "0.4rem" }}>
              {method === "field-jet" ? (
                <>
                  <button
                    type="button"
                    className="btn btn-sm btn-accent"
                    disabled={!validFj || !activePlasma?.scriptSpec}
                    onClick={() => {
                      if (!validFj || !activePlasma?.scriptSpec) return;
                      triggerTextDownload(
                        `essos_fieldjet_${activePlasma.slug}.py`,
                        buildNearaxEssosFieldJetScript(activePlasma.scriptSpec, validFj),
                        "text/x-python"
                      );
                    }}
                  >
                    NEARAX + ESSOS .py
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!validFj || !activePlasma?.scriptSpec}
                    onClick={async () => {
                      if (!validFj || !activePlasma?.scriptSpec) return;
                      notifyCopy(
                        "NEARAX + ESSOS script",
                        await copyTextToClipboard(
                          buildNearaxEssosFieldJetScript(activePlasma.scriptSpec, validFj)
                        )
                      );
                    }}
                  >
                    Copy script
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
                        `refine_essos_${activePlasma.slug}.py`,
                        buildEssosVmexCoilScript(activePlasma.name, activePlasma.slug, validReg),
                        "text/x-python"
                      );
                    }}
                  >
                    ESSOS Refine .py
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
                          buildEssosVmexCoilScript(activePlasma.name, activePlasma.slug, validReg)
                        )
                      );
                    }}
                  >
                    Copy script
                  </button>
                </>
              )}
            </div>

            <div className="btn-row">
              <button
                type="button"
                className="btn btn-sm"
                disabled={!activePlasma || !boundaryValid}
                onClick={() => {
                  if (!activePlasma || !boundaryValid) return;
                  triggerTextDownload(
                    `input.${activePlasma.slug}`,
                    formatVmecInputNamelist(activePlasma.boundary, activePlasma.nfp, activePlasma.name),
                    "text/plain"
                  );
                }}
              >
                VMEC input.*
              </button>
            </div>
            {copyStatus && (
              <p style={{ margin: "0.35rem 0 0", fontSize: "0.78rem", color: "var(--ok)" }}>
                {copyStatus}
              </p>
            )}
          </div>

          {(validFj || validReg) && (
            <div className="card" style={{ fontSize: "0.8rem", color: "var(--ink-muted)" }}>
              <strong style={{ color: "var(--ink)", display: "block", marginBottom: "0.3rem" }}>
                Engineering Readout
              </strong>
              {validFj && (
                <>
                  <div>
                    Axis |B| err:{" "}
                    <span className="mono">
                      {(100 * validFj.initialBRelError).toFixed(2)}% &rarr; {(100 * validFj.finalBRelError).toFixed(2)}%
                    </span>
                  </div>
                  <div>
                    Axis grad B err:{" "}
                    <span className="mono">
                      {(100 * validFj.initialGradBRelError).toFixed(1)}% &rarr; {(100 * validFj.finalGradBRelError).toFixed(1)}%
                    </span>
                  </div>
                  {validFj.plasmaBnOverB !== null && (
                    <div>
                      Surface &lt;|B.n|&gt;/&lt;|B|&gt;:{" "}
                      <span className="mono">{(100 * validFj.plasmaBnOverB).toFixed(2)}%</span>
                    </div>
                  )}
                  <div>
                    Current / coil:{" "}
                    <span className="mono">{(Math.abs(validFj.coilCurrentA) / 1e6).toFixed(3)} MA</span>
                  </div>
                  <div>
                    Min coil-coil gap:{" "}
                    <span className="mono">{validFj.minCoilCoilDistance.toFixed(3)} m</span>
                  </div>
                </>
              )}
              {validReg && (
                <>
                  <div>
                    Planar baseline:{" "}
                    <span className="mono">{(100 * validReg.baselineBnOverB).toFixed(2)}%</span>
                  </div>
                  <div>
                    Continuous sheet:{" "}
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
                    Min coil-coil gap:{" "}
                    <span className="mono">{validReg.minCoilCoilDistance.toFixed(3)} m</span>
                  </div>
                </>
              )}
            </div>
          )}
        </aside>

        <div style={{ display: "flex", flexDirection: "column", gap: "1rem", minWidth: 0 }}>
          {solveErrorMsg && (
            <div className="alert-banner">{solveErrorMsg}</div>
          )}
          {!solveErrorMsg && method === "field-jet" && boundaryErrorReason && (
            <div
              className="alert-banner"
              style={{ borderLeftColor: "var(--warn)", background: "#fdf7ee", color: "#6b3b09" }}
            >
              <strong>Stored VMEC boundary note:</strong> {boundaryErrorReason} VMEC download and
              REGCOIL are disabled for this entry, while axis-only Field-Jet optimization remains valid.
            </div>
          )}
          {validFj && (!validFj.converged || validFj.warnings.length > 0) && (() => {
            const isPlateauOnly =
              validFj.warnings.length > 0 &&
              validFj.warnings.every((w) => w.startsWith("L-BFGS "));
            return (
              <div
                className="alert-banner"
                style={
                  isPlateauOnly
                    ? { borderLeftColor: "var(--ink-muted)", background: "#f6f5f0", color: "var(--ink-soft)" }
                    : { borderLeftColor: "var(--warn)", background: "#fdf7ee", color: "#6b3b09" }
                }
              >
                <strong>{isPlateauOnly ? "Optimization note:" : "Coil quality warning:"}</strong>{" "}
                {validFj.warnings.length > 0
                  ? validFj.warnings.join(" ")
                  : "L-BFGS reached its iteration limit before full gradient convergence."}
              </div>
            );
          })()}
          {validReg && validReg.warnings.length > 0 && (
            <div
              className="alert-banner"
              style={{ borderLeftColor: "var(--warn)", background: "#fdf7ee", color: "#6b3b09" }}
            >
              <strong>REGCOIL quality warning:</strong> {validReg.warnings.join(" ")}
            </div>
          )}
          {validFj && (
            <div
              className="grid-4"
              style={{ opacity: isSolving ? 0.65 : 1, transition: "opacity 120ms ease" }}
            >
              <div className="stat-card">
                <div className="stat-label">On-Axis |B| Error</div>
                <div className="stat-value">{(100 * validFj.finalBRelError).toFixed(2)}%</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">On-Axis grad B Error</div>
                <div className="stat-value">{(100 * validFj.finalGradBRelError).toFixed(1)}%</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Peak Curvature</div>
                <div className="stat-value">{validFj.maxCurvature.toFixed(2)} /m</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Min Coil-Plasma Gap</div>
                <div className="stat-value">{validFj.minCoilPlasmaDistance.toFixed(3)} m</div>
              </div>
            </div>
          )}

          {validReg && (
            <div
              className="grid-4"
              style={{ opacity: isSolving ? 0.65 : 1, transition: "opacity 120ms ease" }}
            >
              <div className="stat-card">
                <div className="stat-label">Discrete &lt;|B.n|&gt; / &lt;|B|&gt;</div>
                <div className="stat-value">{(100 * validReg.coilBnOverB).toFixed(2)}%</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Reduction vs Planar</div>
                <div className="stat-value">
                  {(validReg.baselineBnOverB / Math.max(validReg.coilBnOverB, 1e-6)).toFixed(1)}x
                </div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Min Coil-Plasma Gap</div>
                <div className="stat-value">{validReg.minCoilPlasmaDistance.toFixed(3)} m</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Solve Time</div>
                <div className="stat-value">{validReg.runtimeMs.toFixed(0)} ms</div>
              </div>
            </div>
          )}

          <div style={{ opacity: isSolving && activeCoils ? 0.7 : 1, transition: "opacity 120ms ease" }}>
            <FluxSurface3D
              mesh={plasmaMesh}
              height={520}
              title={
                activePlasma
                  ? `${activePlasma.name} · ${activeCoils ? `${activeCoils.length} Modular Coils` : "Optimizing..."}`
                  : "Modular Coil Set"
              }
              coils={activeCoils}
              windingBoundary={validReg?.windingBoundary ?? null}
              windingNfp={activePlasma?.nfp ?? 2}
              bnOverlay={bnOverlay}
            />
          </div>

          {validFj && <FieldJetDiagnosticsPlots res={validFj} />}
        </div>
      </div>
    </div>
  );
}
