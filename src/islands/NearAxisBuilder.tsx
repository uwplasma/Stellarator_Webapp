import { useEffect, useRef, useState } from "react";
import { fetchCatalogMeta, fetchFullRowById, type CatalogRow } from "../lib/binaryCatalog";
import {
  buildBuilderExportRecord,
  buildNearaxPythonScript,
  rowToJson,
  rowsToCsv,
  triggerTextDownload,
} from "../lib/exportFormats";
import {
  builderSolveInputKey,
  selectCurrentBuilderResult,
  type AcceptedWorkerResult,
} from "../lib/builderWorkerState";
import DiagnosticChart from "./DiagnosticChart";
import FluxSurface3D from "./FluxSurface3D";

interface NearAxisBuilderProps {
  baseUrl: string;
}

interface PresetSpec {
  slug: string;
  label: string;
  id: number;
  nfp: number;
  rc1: number;
  rc2: number;
  rc3: number;
  zs1: number;
  zs2: number;
  zs3: number;
  etabar: number;
  B2c: number;
  p2: number;
  openingRadius: number;
  axis_length: number;
  min_R0: number;
  iota: number;
  max_elongation: number;
  min_L_grad_B: number;
  r_singularity: number;
  L_grad_grad_B: number;
  B20_variation: number;
  beta: number;
  DMerc_times_r2: number;
}

// Four real XGStels.db configurations across nfp = 2, 3, 4, 5 with exact full-precision DB values.
const PRESETS: PresetSpec[] = [
  {
    slug: "xgstels-149171",
    label: "XGStels #149171 (2-period)",
    id: 149171,
    nfp: 2,
    rc1: -0.625766,
    rc2: -0.05896673,
    rc3: 0.009872502,
    zs1: -0.5113231,
    zs2: -0.04337693,
    zs3: -0.00015678958,
    etabar: -0.9619252,
    B2c: -2.559401,
    p2: -164601.75,
    openingRadius: 0.06,
    axis_length: 9.960510893380729,
    min_R0: 0.3251397926360367,
    iota: -1.591320253493148,
    max_elongation: 4.121615789709928,
    min_L_grad_B: 0.2880419743883769,
    r_singularity: 0.1901995182347874,
    L_grad_grad_B: 0.1917945569736486,
    B20_variation: 3.2993203588129845,
    beta: 0.0074827827661995,
    DMerc_times_r2: 0.0990219798374636,
  },
  {
    slug: "xgstels-102598",
    label: "XGStels #102598 (3-period)",
    id: 102598,
    nfp: 3,
    rc1: -0.6502829,
    rc2: -8.08686e-05,
    rc3: -0.0066359364,
    zs1: 0.69714487,
    zs2: 0.0066246637,
    zs3: 0.008999409,
    etabar: -1.073991,
    B2c: -0.31223068,
    p2: -20361.812,
    openingRadius: 0.06,
    axis_length: 14.4108966483021,
    min_R0: 0.3430002755485474,
    iota: 2.2016737592554314,
    max_elongation: 4.225812838163005,
    min_L_grad_B: 0.523395559671166,
    r_singularity: 0.2490248670087377,
    L_grad_grad_B: 0.3355587281338257,
    B20_variation: 0.4411171737346815,
    beta: 0.0015867617817995,
    DMerc_times_r2: 0.0177111988049295,
  },
  {
    slug: "xgstels-61083",
    label: "XGStels #61083 (4-period)",
    id: 61083,
    nfp: 4,
    rc1: -0.6554299,
    rc2: 0.05173871,
    rc3: 0.007905093,
    zs1: -0.6775354,
    zs2: 0.048601277,
    zs3: 0.009957209,
    etabar: -1.2233214,
    B2c: -0.017525554,
    p2: -16714.875,
    openingRadius: 0.06,
    axis_length: 18.125580067333743,
    min_R0: 0.4042139025405047,
    iota: -2.88909994636907,
    max_elongation: 3.333983156743708,
    min_L_grad_B: 0.5853113697024543,
    r_singularity: 0.345750045480913,
    L_grad_grad_B: 0.400655435803441,
    B20_variation: 0.2313221055258492,
    beta: 0.0025109466707982,
    DMerc_times_r2: 0.0062340949633536,
  },
  {
    slug: "xgstels-112264",
    label: "XGStels #112264 (5-period)",
    id: 112264,
    nfp: 5,
    rc1: 0.5004145,
    rc2: 0.018009815,
    rc3: -0.0021894362,
    zs1: -0.51292974,
    zs2: -0.01789916,
    zs3: 0.0014470604,
    etabar: -1.6550002,
    B2c: -0.65041685,
    p2: -92464.91,
    openingRadius: 0.06,
    axis_length: 17.226548765012232,
    min_R0: 0.5197847608942538,
    iota: 3.485932071571564,
    max_elongation: 2.4141020413937566,
    min_L_grad_B: 0.4945426550313852,
    r_singularity: 0.2956139358885185,
    L_grad_grad_B: 0.3515789869736877,
    B20_variation: 0.5143918826811444,
    beta: 0.0101539870524068,
    DMerc_times_r2: 0.0256181310229097,
  },
];

// Legacy preset slug mapping so older links keep working.
const LEGACY_PRESET_MAP: Record<string, string> = {
  "qa-example": "xgstels-149171",
  "qa-landreman-paul": "xgstels-149171",
  "three-period-example": "xgstels-102598",
  "ncsx-like-three-period": "xgstels-102598",
  "qh-example": "xgstels-61083",
  "qh-hsx-like": "xgstels-61083",
  "five-period-example": "xgstels-112264",
  "w7x-like-five-period": "xgstels-112264",
};

function presetToCatalogRow(p: PresetSpec): CatalogRow {
  return {
    id: p.id,
    nfp: p.nfp,
    iota: p.iota,
    beta: p.beta,
    r_singularity: p.r_singularity,
    max_elongation: p.max_elongation,
    B20_variation: p.B20_variation,
    DMerc_times_r2: p.DMerc_times_r2,
    min_L_grad_B: p.min_L_grad_B,
    rc1: p.rc1,
    rc2: p.rc2,
    rc3: p.rc3,
    zs1: p.zs1,
    zs2: p.zs2,
    zs3: p.zs3,
    etabar: p.etabar,
    B2c: p.B2c,
    p2: p.p2,
    axis_length: p.axis_length,
    min_R0: p.min_R0,
    L_grad_grad_B: p.L_grad_grad_B,
  };
}

interface BuilderSolution {
  order: "r1";
  nfp: number;
  helicity: number;
  axis_length: number;
  min_R0: number;
  iota: number;
  max_elongation: number;
  min_L_grad_B: number;
  geometricMaxRadius: number;
  phi: Float64Array;
  R0: Float64Array;
  Z0: Float64Array;
  curvature: Float64Array;
  torsion: Float64Array;
  sigma: Float64Array;
  elongation: Float64Array;
  L_grad_B: Float64Array;
}

function clampSlider(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

export default function NearAxisBuilder({ baseUrl }: NearAxisBuilderProps) {
  const [nfp, setNfp] = useState(PRESETS[0].nfp);
  const [rc1, setRc1] = useState(PRESETS[0].rc1);
  const [rc2, setRc2] = useState(PRESETS[0].rc2);
  const [rc3, setRc3] = useState(PRESETS[0].rc3);
  const [zs1, setZs1] = useState(PRESETS[0].zs1);
  const [zs2, setZs2] = useState(PRESETS[0].zs2);
  const [zs3, setZs3] = useState(PRESETS[0].zs3);
  const [etabar, setEtabar] = useState(PRESETS[0].etabar);
  const [B2c, setB2c] = useState(PRESETS[0].B2c);
  const [p2, setP2] = useState(PRESETS[0].p2);
  const [radius, setRadius] = useState(PRESETS[0].openingRadius);
  const [loadedNote, setLoadedNote] = useState<string>(`Preset: ${PRESETS[0].label}`);
  const [loadedCatalogRow, setLoadedCatalogRow] = useState<CatalogRow | null>(() =>
    presetToCatalogRow(PRESETS[0])
  );
  const [catalogModified, setCatalogModified] = useState(false);

  const [accepted, setAccepted] = useState<AcceptedWorkerResult<BuilderSolution> | null>(null);
  const [runtimeMs, setRuntimeMs] = useState(0);
  const reqKeyByIdRef = useRef<Map<number, string>>(new Map());

  const workerRef = useRef<Worker | null>(null);
  const reqIdRef = useRef(0);
  const boozerCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const markEdited = () => {
    if (loadedCatalogRow) setCatalogModified(true);
  };

  const applyPreset = (p: PresetSpec) => {
    setNfp(p.nfp);
    setRc1(p.rc1);
    setRc2(p.rc2);
    setRc3(p.rc3);
    setZs1(p.zs1);
    setZs2(p.zs2);
    setZs3(p.zs3);
    setEtabar(p.etabar);
    setB2c(p.B2c);
    setP2(p.p2);
    setRadius(p.openingRadius);
    setLoadedCatalogRow(presetToCatalogRow(p));
    setCatalogModified(false);
    setLoadedNote(`Preset: ${p.label}`);
  };

  // Handle URL import (?preset=<slug> or ?id=<catalogId>) with FULL numeric precision.
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const rawSlug = params.get("preset");
    if (rawSlug) {
      const resolvedSlug = LEGACY_PRESET_MAP[rawSlug] ?? rawSlug;
      const match = PRESETS.find((p) => p.slug === resolvedSlug);
      if (match) applyPreset(match);
      return;
    }
    const rawId = params.get("id");
    const parsedId = rawId ? Number(rawId) : NaN;
    if (Number.isInteger(parsedId) && parsedId >= 1 && parsedId <= 245028) {
      fetchCatalogMeta(baseUrl)
        .then((meta) => fetchFullRowById(baseUrl, meta, parsedId))
        .then((row) => {
          setNfp(row.nfp);
          setRc1(row.rc1 ?? 0);
          setRc2(row.rc2 ?? 0);
          setRc3(row.rc3 ?? 0);
          setZs1(row.zs1 ?? 0);
          setZs2(row.zs2 ?? 0);
          setZs3(row.zs3 ?? 0);
          setEtabar(row.etabar ?? 1);
          setB2c(row.B2c ?? 0);
          setP2(row.p2 ?? 0);
          setRadius(Number(Math.min(0.06, 0.6 * row.r_singularity).toFixed(4)));
          setLoadedCatalogRow(row);
          setCatalogModified(false);
          setLoadedNote(`Loaded XGStels Configuration #${row.id} (exact Float32 parameters)`);
        })
        .catch(() => {});
    }
  }, [baseUrl]);

  useEffect(() => {
    const w = new Worker(new URL("../workers/nearAxisPhysics.worker.ts", import.meta.url), {
      type: "module",
    });
    workerRef.current = w;
    w.onmessage = (ev: MessageEvent) => {
      const msg = ev.data;
      const reqKey = reqKeyByIdRef.current.get(msg.requestId);
      reqKeyByIdRef.current.delete(msg.requestId);
      if (msg.requestId !== reqIdRef.current || !reqKey) return;
      setRuntimeMs(msg.runtimeMs ?? 0);
      if (msg.status === "ok") {
        setAccepted({
          key: reqKey,
          status: "ok",
          solution: msg.solution,
          mesh: msg.mesh,
          boozer: msg.boozer ?? null,
          reason: null,
        });
      } else {
        setAccepted({
          key: reqKey,
          status: "error",
          solution: null,
          mesh: null,
          boozer: null,
          reason: msg.reason || "Parameters produced an infeasible near-axis geometry.",
        });
      }
    };
    return () => w.terminate();
  }, []);

  const currentSolveKey = builderSolveInputKey({
    nfp,
    rc1,
    rc2,
    rc3,
    zs1,
    zs2,
    zs3,
    etabar,
  });
  const {
    isCurrent,
    isComputing,
    exportSolution,
    solution,
    mesh,
    boozer,
    infeasibleReason,
  } = selectCurrentBuilderResult(accepted, currentSolveKey);

  const activeCatalog = loadedCatalogRow && !catalogModified ? loadedCatalogRow : null;
  const maxRadius = activeCatalog
    ? 0.85 * activeCatalog.r_singularity
    : Math.max(0.025, solution?.geometricMaxRadius ?? 0.15);
  const minRadius = Math.min(0.02, 0.5 * maxRadius);
  const displayRadius = Math.max(minRadius, Math.min(radius, maxRadius));

  useEffect(() => {
    if (!workerRef.current) return;
    const reqId = ++reqIdRef.current;
    reqKeyByIdRef.current.set(reqId, currentSolveKey);
    workerRef.current.postMessage({
      requestId: reqId,
      input: {
        rc: [1.0, rc1, rc2, rc3],
        zs: [0.0, zs1, zs2, zs3],
        nfp,
        etabar,
        nphi: 71,
      },
      requestedRadius: displayRadius,
      maxRadiusOverride: activeCatalog ? 0.85 * activeCatalog.r_singularity : undefined,
      includeBoozer: true,
    });
  }, [nfp, rc1, rc2, rc3, zs1, zs2, zs3, etabar, displayRadius, activeCatalog, currentSolveKey]);

  // Render 1st-order Boozer |B|(theta_B, varphi) heatmap canvas, or clear stale pixels on error.
  useEffect(() => {
    const canvas = boozerCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    if (!boozer) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }

    const W = boozer.nPhi;
    const H = boozer.nTheta;
    canvas.width = W;
    canvas.height = H;
    const img = ctx.createImageData(W, H);
    const span = Math.max(1e-6, boozer.bMax - boozer.bMin);

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const val = boozer.values[(H - 1 - y) * W + x];
        const t = Math.max(0, Math.min(1, (val - boozer.bMin) / span));
        const off = (y * W + x) * 4;
        img.data[off] = Math.round(30 + 215 * t);
        img.data[off + 1] = Math.round(50 + 185 * Math.sin(t * Math.PI * 0.85));
        img.data[off + 2] = Math.round(145 * (1 - t) + 35);
        img.data[off + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [boozer]);

  const exportRecord = buildBuilderExportRecord(exportSolution, activeCatalog, {
    nfp,
    rc1,
    rc2,
    rc3,
    zs1,
    zs2,
    zs3,
    etabar,
    B2c,
    p2,
  });
  const canExport = isCurrent && exportRecord !== null && !infeasibleReason;

  const renderControl = (
    id: string,
    label: string,
    value: number,
    min: number,
    max: number,
    step: number,
    setter: (v: number) => void
  ) => (
    <div className="slider-row" key={id}>
      <label htmlFor={id}>{label}</label>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={clampSlider(value, min, max)}
        onChange={(e) => {
          markEdited();
          setter(Number(e.target.value));
        }}
      />
      <input
        type="number"
        step="any"
        aria-label={`${label} numeric value`}
        className="input-sm"
        value={Number.isFinite(value) ? value : 0}
        onChange={(e) => {
          const parsed = Number(e.target.value);
          if (Number.isFinite(parsed)) {
            markEdited();
            setter(parsed);
          }
        }}
      />
    </div>
  );

  return (
    <div>
      {/* Presets and Exports Bar */}
      <div className="card" style={{ marginBottom: "1rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.6rem" }}>
          <div className="btn-row">
            {PRESETS.map((p) => (
              <button key={p.slug} type="button" className="btn btn-sm" onClick={() => applyPreset(p)}>
                {p.label}
              </button>
            ))}
          </div>
          <div className="btn-row">
            <button
              type="button"
              className="btn btn-sm btn-primary"
              disabled={!canExport}
              onClick={() => {
                if (!exportRecord) return;
                triggerTextDownload(
                  activeCatalog ? `nearax_xgstels_${activeCatalog.id}.py` : "nearax_custom.py",
                  buildNearaxPythonScript(exportRecord.row),
                  "text/x-python"
                );
              }}
            >
              Export NEARAX .py
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!canExport}
              onClick={() => {
                if (!exportRecord) return;
                triggerTextDownload(
                  activeCatalog ? `xgstels_${activeCatalog.id}.json` : "near_axis_custom.json",
                  rowToJson(exportRecord.row, exportRecord.source),
                  "application/json"
                );
              }}
            >
              Export JSON
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!canExport}
              onClick={() => {
                if (!exportRecord) return;
                triggerTextDownload(
                  activeCatalog ? `xgstels_${activeCatalog.id}.csv` : "near_axis_custom.csv",
                  rowsToCsv([exportRecord.row]),
                  "text/csv"
                );
              }}
            >
              Export CSV
            </button>
          </div>
        </div>
        <div
          style={{
            position: "relative",
            fontSize: "0.8rem",
            color: "var(--ink-muted)",
            marginTop: "0.45rem",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: "0.5rem",
          }}
        >
          <span>
            {loadedNote}
            {catalogModified ? " (edited locally)" : ""} / 1st-order solve: <span className="mono">{runtimeMs.toFixed(1)} ms</span>
          </span>
          <span
            aria-hidden={!isComputing}
            style={{
              fontSize: "0.78rem",
              fontWeight: 600,
              color: "var(--accent)",
              visibility: isComputing ? "visible" : "hidden",
            }}
          >
            Updating (exports paused)
          </span>
          <span
            role="status"
            aria-live="polite"
            style={{
              position: "absolute",
              width: 1,
              height: 1,
              padding: 0,
              margin: -1,
              overflow: "hidden",
              clip: "rect(0, 0, 0, 0)",
              whiteSpace: "nowrap",
              border: 0,
            }}
          >
            {isComputing ? "Updating 1st-order solution. Exports are disabled until computation finishes." : ""}
          </span>
        </div>
      </div>

      {/* Main Builder Split */}
      <div className="panel-split">
        <aside className="card" aria-label="Near-axis parameters">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.65rem" }}>
            <strong>1st-Order Axis &amp; Field Controls</strong>
            <span className="badge badge-accent">r1 exact</span>
          </div>

          <div className="slider-row">
            <label htmlFor="sl-nfp">nfp</label>
            <input
              id="sl-nfp"
              type="range"
              min={1}
              max={6}
              step={1}
              value={nfp}
              onChange={(e) => {
                markEdited();
                setNfp(Number(e.target.value));
              }}
            />
            <span className="mono">{nfp}</span>
          </div>

          {renderControl("sl-rc1", "rc1", rc1, -0.85, 0.85, 0.005, setRc1)}
          {renderControl("sl-rc2", "rc2", rc2, -0.65, 0.65, 0.002, setRc2)}
          {renderControl("sl-rc3", "rc3", rc3, -0.2, 0.2, 0.001, setRc3)}
          {renderControl("sl-zs1", "zs1", zs1, -1.15, 1.15, 0.005, setZs1)}
          {renderControl("sl-zs2", "zs2", zs2, -0.8, 0.8, 0.002, setZs2)}
          {renderControl("sl-zs3", "zs3", zs3, -0.2, 0.2, 0.001, setZs3)}
          {renderControl("sl-eta", "etabar", etabar, -3.5, 3.5, 0.02, setEtabar)}

          <div className="slider-row">
            <label htmlFor="sl-rad">Radius r</label>
            <input
              id="sl-rad"
              type="range"
              min={Number(minRadius.toFixed(4))}
              max={Number(maxRadius.toFixed(4))}
              step={0.002}
              value={displayRadius}
              onChange={(e) => setRadius(Number(e.target.value))}
            />
            <span className="mono">{displayRadius.toFixed(3)} m</span>
          </div>
          <div style={{ fontSize: "0.74rem", color: "var(--ink-muted)", marginBottom: "0.7rem" }}>
            {activeCatalog
              ? `Display radius capped at 0.85 * stored r_singularity (${activeCatalog.r_singularity.toFixed(3)} m).`
              : `Display limit (${maxRadius.toFixed(3)} m). True r_singularity is not known until NEARAX is run.`}
          </div>

          <div style={{ marginTop: "0.7rem", paddingTop: "0.65rem", borderTop: "1px solid var(--border-soft)" }}>
            <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: "0.2rem" }}>
              2nd-Order NEARAX Export Inputs
            </div>
            <p style={{ fontSize: "0.74rem", color: "var(--ink-muted)", margin: "0 0 0.5rem" }}>
              Included in exported NEARAX Python, JSON, and CSV files. They do not change the 1st-order browser render.
            </p>
            {renderControl("sl-b2c", "B2c", B2c, -7.5, 3.5, 0.05, setB2c)}
            {renderControl("sl-p2", "p2 (Pa/m^2)", p2, -3500000, 0, 5000, setP2)}
          </div>

          {/* Boozer Heatmap */}
          <div style={{ marginTop: "0.85rem", paddingTop: "0.65rem", borderTop: "1px solid var(--border-soft)" }}>
            <div style={{ fontSize: "0.82rem", fontWeight: 600, marginBottom: "0.3rem" }}>
              Boozer |B|(theta, varphi) 1st-Order Contours
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "18px minmax(0, 1fr)", gap: "0.3rem", alignItems: "center" }}>
              <div
                style={{
                  fontSize: "0.7rem",
                  color: "var(--ink-muted)",
                  writingMode: "vertical-rl",
                  transform: "rotate(180deg)",
                  textAlign: "center",
                }}
              >
                theta (0..2pi)
              </div>
              <div
                className="canvas-box"
                style={{
                  height: 150,
                  position: "relative",
                  opacity: isComputing && boozer ? 0.6 : 1,
                  transition: "opacity 120ms ease",
                }}
              >
                <canvas
                  ref={boozerCanvasRef}
                  style={{ width: "100%", height: "100%", display: "block", imageRendering: "auto" }}
                  aria-label="Boozer magnetic field strength contour heatmap with varphi on the horizontal axis and theta on the vertical axis"
                />
                {!boozer && infeasibleReason && (
                  <div
                    style={{
                      position: "absolute",
                      inset: 0,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      padding: "0.5rem",
                      textAlign: "center",
                      fontSize: "0.76rem",
                      color: "#cbd5e1",
                      background: "rgba(11, 18, 32, 0.85)",
                    }}
                  >
                    Heatmap cleared for infeasible inputs
                  </div>
                )}
              </div>
            </div>
            <div style={{ textAlign: "center", fontSize: "0.7rem", color: "var(--ink-muted)", marginTop: "0.15rem" }}>
              varphi (one field period, 0..2pi/nfp)
            </div>
            {solution && (
              <div style={{ fontSize: "0.74rem", color: "var(--ink-muted)", marginTop: "0.25rem" }}>
                {solution.helicity === 0
                  ? "QA (N = 0): straight horizontal bands show that |B| depends on poloidal angle theta and is independent of toroidal angle varphi."
                  : `QH (N = ${solution.helicity}): straight diagonal bands show helical quasisymmetry along theta - N varphi.`}
              </div>
            )}
          </div>
        </aside>

        <div style={{ display: "flex", flexDirection: "column", gap: "1rem", minWidth: 0 }}>
          {infeasibleReason && (
            <div className="alert-banner">
              Infeasible geometry: {infeasibleReason} Results cleared and exports disabled until inputs are valid.
            </div>
          )}

          {solution && (
            <div
              style={{
                position: "relative",
                opacity: isComputing ? 0.6 : 1,
                transition: "opacity 120ms ease",
              }}
            >
              <div className="grid-4">
                <div className="stat-card">
                  <div className="stat-label">Signed iota (1st order)</div>
                  <div className="stat-value">{solution.iota.toFixed(4)}</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Max Elongation</div>
                  <div className="stat-value">{solution.max_elongation.toFixed(3)}</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">min L_grad_B (m)</div>
                  <div className="stat-value">{solution.min_L_grad_B.toFixed(4)}</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Helicity N / Axis (m)</div>
                  <div className="stat-value">
                    {`${solution.helicity} / ${solution.axis_length.toFixed(2)}`}
                  </div>
                </div>
              </div>
              <p style={{ margin: "0.55rem 0 0", fontSize: "0.78rem", color: "var(--ink-muted)" }}>
                Browser 1st-order elongation can differ from stored XGStels values by up to 1% due to angular grid resolution (nphi).
              </p>
            </div>
          )}

          {activeCatalog && solution && (
            <div className="card">
              <strong style={{ fontSize: "0.9rem" }}>
                Stored 2nd-Order Catalog Diagnostics (XGStels #{activeCatalog.id})
              </strong>
              <p style={{ margin: "0.2rem 0 0.6rem", fontSize: "0.8rem", color: "var(--ink-muted)" }}>
                Precomputed 2nd-order values from XGStels.db. Editing any parameter clears this panel until you run NEARAX locally.
              </p>
              <div className="grid-4">
                <div className="stat-card">
                  <div className="stat-label">r_singularity</div>
                  <div className="stat-value">{activeCatalog.r_singularity.toFixed(4)} m</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">B20_variation</div>
                  <div className="stat-value">{activeCatalog.B20_variation.toFixed(4)} T</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">beta</div>
                  <div className="stat-value">{activeCatalog.beta.toExponential(2)}</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">DMerc * r^2</div>
                  <div className="stat-value">{activeCatalog.DMerc_times_r2.toExponential(2)}</div>
                </div>
              </div>
            </div>
          )}

          <div
            className="card"
            style={{
              opacity: isComputing && mesh ? 0.6 : 1,
              transition: "opacity 120ms ease",
            }}
          >
            {infeasibleReason ? (
              <div
                style={{
                  height: 400,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  color: "var(--ink-muted)",
                  fontSize: "0.9rem",
                  textAlign: "center",
                  padding: "1rem",
                }}
              >
                3D flux surface cleared because the current inputs do not form a valid near-axis configuration.
              </div>
            ) : (
              <FluxSurface3D
                mesh={mesh}
                height={400}
                title="Interactive 1st-Order 3D Flux Surface"
              />
            )}
          </div>

          {solution && mesh && (
            <div style={{ opacity: isComputing ? 0.6 : 1, transition: "opacity 120ms ease" }}>
              <DiagnosticChart series={solution} crossSections={mesh.crossSections} />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
