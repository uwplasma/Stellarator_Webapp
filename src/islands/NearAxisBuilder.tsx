import { useEffect, useRef, useState } from "react";
import { fetchCatalogMeta, fetchFullRowById, type CatalogRow } from "../lib/binaryCatalog";
import {
  buildNearaxPythonScript,
  rowToJson,
  rowsToCsv,
  triggerTextDownload,
} from "../lib/exportFormats";
import type { BoozerHeatmap, FluxSurfaceMesh } from "../lib/nearAxisMath";
import DiagnosticChart from "./DiagnosticChart";
import FluxSurface3D from "./FluxSurface3D";

interface NearAxisBuilderProps {
  baseUrl: string;
}

interface PresetSpec {
  slug: string;
  label: string;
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
}

const PRESETS: PresetSpec[] = [
  {
    slug: "qa-example",
    label: "QA example (2-period)",
    nfp: 2,
    rc1: 0.17,
    rc2: 0.015,
    rc3: 0.0,
    zs1: 0.15,
    zs2: 0.01,
    zs3: 0.0,
    etabar: 0.9,
    B2c: -0.6,
    p2: -10000,
  },
  {
    slug: "qh-example",
    label: "QH example (4-period)",
    nfp: 4,
    rc1: 0.19,
    rc2: 0.02,
    rc3: 0.002,
    zs1: 0.18,
    zs2: 0.018,
    zs3: 0.002,
    etabar: 1.35,
    B2c: -1.2,
    p2: -25000,
  },
  {
    slug: "five-period-example",
    label: "5-period example",
    nfp: 5,
    rc1: 0.095,
    rc2: 0.012,
    rc3: 0.001,
    zs1: 0.09,
    zs2: 0.01,
    zs3: 0.0,
    etabar: 1.05,
    B2c: -0.8,
    p2: -15000,
  },
  {
    slug: "three-period-example",
    label: "3-period example",
    nfp: 3,
    rc1: 0.145,
    rc2: 0.018,
    rc3: 0.002,
    zs1: 0.135,
    zs2: 0.014,
    zs3: 0.001,
    etabar: 1.15,
    B2c: -0.95,
    p2: -20000,
  },
];

// Legacy preset slug mapping so older links keep working.
const LEGACY_PRESET_MAP: Record<string, string> = {
  "qa-landreman-paul": "qa-example",
  "qh-hsx-like": "qh-example",
  "w7x-like-five-period": "five-period-example",
  "ncsx-like-three-period": "three-period-example",
};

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
  const [radius, setRadius] = useState(0.08);
  const [loadedNote, setLoadedNote] = useState<string>("Preset: QA example (2-period)");
  const [loadedCatalogRow, setLoadedCatalogRow] = useState<CatalogRow | null>(null);
  const [catalogModified, setCatalogModified] = useState(false);

  const [solution, setSolution] = useState<BuilderSolution | null>(null);
  const [mesh, setMesh] = useState<FluxSurfaceMesh | null>(null);
  const [boozer, setBoozer] = useState<BoozerHeatmap | null>(null);
  const [runtimeMs, setRuntimeMs] = useState(0);
  const [infeasibleReason, setInfeasibleReason] = useState<string | null>(null);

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
    setLoadedCatalogRow(null);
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
          setRadius(Math.max(0.02, Math.min(0.08, 0.5 * row.r_singularity)));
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
      if (msg.requestId !== reqIdRef.current) return;
      setRuntimeMs(msg.runtimeMs ?? 0);
      if (msg.status === "ok") {
        setInfeasibleReason(null);
        setSolution(msg.solution);
        setMesh(msg.mesh);
        setBoozer(msg.boozer);
      } else {
        setInfeasibleReason(msg.reason || "Parameters produced an infeasible near-axis geometry.");
      }
    };
    return () => w.terminate();
  }, []);

  const activeCatalog = loadedCatalogRow && !catalogModified ? loadedCatalogRow : null;
  const maxRadius = activeCatalog
    ? Math.max(0.025, 0.85 * activeCatalog.r_singularity)
    : Math.max(0.025, solution?.geometricMaxRadius ?? 0.15);

  useEffect(() => {
    if (!workerRef.current) return;
    const reqId = ++reqIdRef.current;
    workerRef.current.postMessage({
      requestId: reqId,
      input: {
        rc: [1.0, rc1, rc2, rc3],
        zs: [0.0, zs1, zs2, zs3],
        nfp,
        etabar,
        nphi: 71,
      },
      requestedRadius: radius,
      maxRadiusOverride: activeCatalog ? 0.85 * activeCatalog.r_singularity : undefined,
      includeBoozer: true,
    });
  }, [nfp, rc1, rc2, rc3, zs1, zs2, zs3, etabar, radius, activeCatalog]);

  // Render 1st-order Boozer |B|(theta_B, varphi) heatmap canvas.
  useEffect(() => {
    const canvas = boozerCanvasRef.current;
    if (!canvas || !boozer) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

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

  const exportRow: CatalogRow = {
    id: activeCatalog ? activeCatalog.id : 0,
    nfp,
    iota: solution?.iota ?? activeCatalog?.iota ?? 0,
    beta: activeCatalog ? activeCatalog.beta : Number.NaN,
    r_singularity: activeCatalog ? activeCatalog.r_singularity : Number.NaN,
    max_elongation: solution?.max_elongation ?? 1,
    B20_variation: activeCatalog ? activeCatalog.B20_variation : Number.NaN,
    DMerc_times_r2: activeCatalog ? activeCatalog.DMerc_times_r2 : Number.NaN,
    min_L_grad_B: solution?.min_L_grad_B ?? 0,
    rc1,
    rc2,
    rc3,
    zs1,
    zs2,
    zs3,
    etabar,
    B2c,
    p2,
    axis_length: solution?.axis_length,
    min_R0: solution?.min_R0,
  };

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
              onClick={() =>
                triggerTextDownload(
                  activeCatalog ? `nearax_xgstels_${activeCatalog.id}.py` : "nearax_custom.py",
                  buildNearaxPythonScript(exportRow),
                  "text/x-python"
                )
              }
            >
              Export NEARAX .py
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() =>
                triggerTextDownload(
                  activeCatalog ? `xgstels_${activeCatalog.id}.json` : "near_axis_custom.json",
                  rowToJson(exportRow),
                  "application/json"
                )
              }
            >
              Export JSON
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() =>
                triggerTextDownload(
                  activeCatalog ? `xgstels_${activeCatalog.id}.csv` : "near_axis_custom.csv",
                  rowsToCsv([exportRow]),
                  "text/csv"
                )
              }
            >
              Export CSV
            </button>
          </div>
        </div>
        <div style={{ fontSize: "0.8rem", color: "var(--ink-muted)", marginTop: "0.45rem" }}>
          {loadedNote}
          {catalogModified ? " (edited locally)" : ""} / 1st-order solve: <span className="mono">{runtimeMs.toFixed(1)} ms</span>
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
              min={0.02}
              max={Number(maxRadius.toFixed(4))}
              step={0.002}
              value={Math.min(radius, maxRadius)}
              onChange={(e) => setRadius(Number(e.target.value))}
            />
            <span className="mono">{Math.min(radius, maxRadius).toFixed(3)} m</span>
          </div>
          <div style={{ fontSize: "0.74rem", color: "var(--ink-muted)", marginBottom: "0.7rem" }}>
            {activeCatalog
              ? `Display radius capped at 0.85 * stored r_singularity (${activeCatalog.r_singularity.toFixed(3)} m).`
              : `Display radius capped at a conservative 1st-order geometric bound (${maxRadius.toFixed(3)} m).`}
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
              <div className="canvas-box" style={{ height: 150 }}>
                <canvas
                  ref={boozerCanvasRef}
                  style={{ width: "100%", height: "100%", display: "block", imageRendering: "auto" }}
                  aria-label="Boozer magnetic field strength contour heatmap with varphi on the horizontal axis and theta on the vertical axis"
                />
              </div>
            </div>
            <div style={{ textAlign: "center", fontSize: "0.7rem", color: "var(--ink-muted)", marginTop: "0.15rem" }}>
              varphi (one field period, 0..2pi/nfp)
            </div>
            <div style={{ fontSize: "0.74rem", color: "var(--ink-muted)", marginTop: "0.25rem" }}>
              {solution?.helicity === 0
                ? "QA (N = 0): straight horizontal bands show that |B| depends on poloidal angle theta and is independent of toroidal angle varphi."
                : `QH (N = ${solution?.helicity ?? 0}): straight diagonal bands show helical quasisymmetry along theta - N varphi.`}
            </div>
          </div>
        </aside>

        <div style={{ display: "flex", flexDirection: "column", gap: "1rem", minWidth: 0 }}>
          {infeasibleReason && <div className="alert-banner">Infeasible geometry: {infeasibleReason}</div>}

          <div className="grid-4">
            <div className="stat-card">
              <div className="stat-label">Signed iota (1st order)</div>
              <div className="stat-value">{solution ? solution.iota.toFixed(4) : "..."}</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Max Elongation</div>
              <div className="stat-value">{solution ? solution.max_elongation.toFixed(3) : "..."}</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">min L_grad_B (m)</div>
              <div className="stat-value">{solution ? solution.min_L_grad_B.toFixed(4) : "..."}</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Helicity N / Axis (m)</div>
              <div className="stat-value">
                {solution ? `${solution.helicity} / ${solution.axis_length.toFixed(2)}` : "..."}
              </div>
            </div>
          </div>

          {activeCatalog && (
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

          <div className="card">
            <FluxSurface3D
              mesh={mesh}
              height={400}
              title="Interactive 1st-Order 3D Flux Surface"
            />
          </div>

          {solution && mesh && (
            <DiagnosticChart series={solution} crossSections={mesh.crossSections} />
          )}
        </div>
      </div>
    </div>
  );
}
