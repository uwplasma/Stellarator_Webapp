import { useEffect, useRef, useState } from "react";
import { fetchCatalogMeta, fetchFullRowById, type CatalogRow } from "../lib/binaryCatalog";
import {
  buildEssosPythonScript,
  buildNearaxPythonScript,
  buildVmexInputFile,
  triggerTextDownload,
} from "../lib/exportFormats";
import type { BoozerHeatmap, FluxSurfaceMesh, FourierBoundary } from "../lib/nearAxisMath";
import DiagnosticChart from "./DiagnosticChart";
import FluxSurface3D, { type RibbonOverlay } from "./FluxSurface3D";
import OrbitPoincareLab from "./OrbitPoincareLab";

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
    slug: "qa-landreman-paul",
    label: "QA (Landreman-Paul)",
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
    slug: "qh-hsx-like",
    label: "QH (HSX-like)",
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
    slug: "w7x-like-five-period",
    label: "W7-X-like (5-period)",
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
    slug: "ncsx-like-three-period",
    label: "NCSX-like (3-period QA)",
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

const COLAB_NEARAX =
  "https://colab.research.google.com/github/uwplasma/Stellarator_Webapp/blob/main/notebooks/nearax_quickstart.ipynb";

interface BuilderSolution {
  order: "r1" | "r2";
  nfp: number;
  helicity: number;
  axis_length: number;
  min_R0: number;
  iota: number;
  max_elongation: number;
  min_L_grad_B: number;
  r_singularity: number;
  B20_variation: number;
  phi: Float64Array;
  R0: Float64Array;
  Z0: Float64Array;
  curvature: Float64Array;
  torsion: Float64Array;
  sigma: Float64Array;
  elongation: Float64Array;
  L_grad_B: Float64Array;
  B20: Float64Array;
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
  const [order, setOrder] = useState<"r1" | "r2">("r2");
  const [radius, setRadius] = useState(0.08);
  const [showOrbitRibbons, setShowOrbitRibbons] = useState(true);
  const [loadedNote, setLoadedNote] = useState<string>("Preset: QA (Landreman-Paul)");

  const [solution, setSolution] = useState<BuilderSolution | null>(null);
  const [mesh, setMesh] = useState<FluxSurfaceMesh | null>(null);
  const [boozer, setBoozer] = useState<BoozerHeatmap | null>(null);
  const [fourier, setFourier] = useState<FourierBoundary | null>(null);
  const [runtimeMs, setRuntimeMs] = useState(0);
  const [infeasibleReason, setInfeasibleReason] = useState<string | null>(null);
  const [ribbons, setRibbons] = useState<RibbonOverlay[]>([]);

  const workerRef = useRef<Worker | null>(null);
  const reqIdRef = useRef(0);
  const boozerCanvasRef = useRef<HTMLCanvasElement | null>(null);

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
    setLoadedNote(`Preset: ${p.label}`);
  };

  // Handle URL import (?preset=<slug> or ?id=<catalogId>).
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const presetSlug = params.get("preset");
    if (presetSlug) {
      const match = PRESETS.find((p) => p.slug === presetSlug);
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
          setRc1(Number((row.rc1 ?? 0).toFixed(4)));
          setRc2(Number((row.rc2 ?? 0).toFixed(4)));
          setRc3(Number((row.rc3 ?? 0).toFixed(4)));
          setZs1(Number((row.zs1 ?? 0).toFixed(4)));
          setZs2(Number((row.zs2 ?? 0).toFixed(4)));
          setZs3(Number((row.zs3 ?? 0).toFixed(4)));
          setEtabar(Number((row.etabar ?? 1).toFixed(4)));
          setB2c(Number((row.B2c ?? 0).toFixed(4)));
          setP2(Math.round(row.p2 ?? -10000));
          setRadius(Number(Math.min(0.08, 0.5 * row.r_singularity).toFixed(3)));
          setLoadedNote(`Loaded XGStels Configuration #${row.id}`);
        })
        .catch(() => {});
    }
  }, [baseUrl]);

  // Spawn dedicated near-axis Web Worker.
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
        setFourier(msg.fourier);
      } else {
        setInfeasibleReason(msg.reason || "Parameters produced an infeasible near-axis geometry.");
      }
    };
    return () => w.terminate();
  }, []);

  // Post updated parameters to Web Worker.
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
        B2c,
        p2,
        order,
        nphi: 71,
      },
      requestedRadius: radius,
      includeBoozer: true,
      includeFourier: true,
    });
  }, [nfp, rc1, rc2, rc3, zs1, zs2, zs3, etabar, B2c, p2, order, radius]);

  // Render Boozer |B|(theta, varphi) heatmap canvas.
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
    id: 0,
    nfp,
    iota: solution?.iota ?? 0,
    beta: Math.abs(p2) * 4e-7 * Math.PI * 0.01,
    r_singularity: solution?.r_singularity ?? 0.1,
    max_elongation: solution?.max_elongation ?? 1,
    B20_variation: solution?.B20_variation ?? 0,
    DMerc_times_r2: 0,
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
  };

  const maxRadius = Math.max(0.03, Math.min(0.2, 0.8 * (solution?.r_singularity ?? 0.15)));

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
                triggerTextDownload("nearax_custom.py", buildNearaxPythonScript(exportRow), "text/x-python")
              }
            >
              Export NEARAX .py
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!fourier}
              onClick={() => {
                if (fourier) {
                  triggerTextDownload("input.nearax_custom", buildVmexInputFile(exportRow, fourier), "text/plain");
                }
              }}
            >
              Export VMEX input
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() =>
                triggerTextDownload("essos_custom.py", buildEssosPythonScript(exportRow), "text/x-python")
              }
            >
              Export ESSOS .py
            </button>
            <a className="btn btn-sm btn-accent" href={COLAB_NEARAX} target="_blank" rel="noopener noreferrer">
              Open in Colab
            </a>
          </div>
        </div>
        <div style={{ fontSize: "0.8rem", color: "var(--ink-muted)", marginTop: "0.45rem" }}>
          {loadedNote} / Web Worker solve time: <span className="mono">{runtimeMs.toFixed(1)} ms</span>
        </div>
      </div>

      {/* Main Builder Split */}
      <div className="panel-split">
        <aside className="card" aria-label="Near-axis parameters">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.65rem" }}>
            <strong>Near-Axis Controls</strong>
            <div className="btn-row">
              <button
                type="button"
                className={`btn btn-sm ${order === "r1" ? "btn-active" : ""}`}
                onClick={() => setOrder("r1")}
              >
                r1
              </button>
              <button
                type="button"
                className={`btn btn-sm ${order === "r2" ? "btn-active" : ""}`}
                onClick={() => setOrder("r2")}
              >
                r2
              </button>
            </div>
          </div>

          <div className="slider-row">
            <label htmlFor="sl-nfp">nfp</label>
            <input id="sl-nfp" type="range" min={1} max={6} step={1} value={nfp} onChange={(e) => setNfp(Number(e.target.value))} />
            <span className="mono">{nfp}</span>
          </div>
          <div className="slider-row">
            <label htmlFor="sl-rc1">rc1</label>
            <input id="sl-rc1" type="range" min={-0.35} max={0.35} step={0.005} value={rc1} onChange={(e) => setRc1(Number(e.target.value))} />
            <span className="mono">{rc1.toFixed(3)}</span>
          </div>
          <div className="slider-row">
            <label htmlFor="sl-rc2">rc2</label>
            <input id="sl-rc2" type="range" min={-0.12} max={0.12} step={0.002} value={rc2} onChange={(e) => setRc2(Number(e.target.value))} />
            <span className="mono">{rc2.toFixed(3)}</span>
          </div>
          <div className="slider-row">
            <label htmlFor="sl-zs1">zs1</label>
            <input id="sl-zs1" type="range" min={-0.35} max={0.35} step={0.005} value={zs1} onChange={(e) => setZs1(Number(e.target.value))} />
            <span className="mono">{zs1.toFixed(3)}</span>
          </div>
          <div className="slider-row">
            <label htmlFor="sl-zs2">zs2</label>
            <input id="sl-zs2" type="range" min={-0.12} max={0.12} step={0.002} value={zs2} onChange={(e) => setZs2(Number(e.target.value))} />
            <span className="mono">{zs2.toFixed(3)}</span>
          </div>
          <div className="slider-row">
            <label htmlFor="sl-eta">etabar</label>
            <input id="sl-eta" type="range" min={-2.5} max={2.5} step={0.02} value={etabar} onChange={(e) => setEtabar(Number(e.target.value))} />
            <span className="mono">{etabar.toFixed(2)}</span>
          </div>
          <div className="slider-row">
            <label htmlFor="sl-b2c">B2c (r2)</label>
            <input id="sl-b2c" type="range" min={-4.0} max={2.5} step={0.05} value={B2c} disabled={order === "r1"} onChange={(e) => setB2c(Number(e.target.value))} />
            <span className="mono">{B2c.toFixed(2)}</span>
          </div>
          <div className="slider-row">
            <label htmlFor="sl-p2">p2 (Pa/m^2)</label>
            <input id="sl-p2" type="range" min={-150000} max={0} step={2000} value={p2} disabled={order === "r1"} onChange={(e) => setP2(Number(e.target.value))} />
            <span className="mono">{(p2 / 1000).toFixed(0)}k</span>
          </div>
          <div className="slider-row">
            <label htmlFor="sl-rad">Radius r</label>
            <input
              id="sl-rad"
              type="range"
              min={0.02}
              max={Number(maxRadius.toFixed(3))}
              step={0.002}
              value={Math.min(radius, maxRadius)}
              onChange={(e) => setRadius(Number(e.target.value))}
            />
            <span className="mono">{Math.min(radius, maxRadius).toFixed(3)} m</span>
          </div>

          <div style={{ marginTop: "0.75rem", paddingTop: "0.65rem", borderTop: "1px solid var(--border-soft)" }}>
            <label style={{ display: "flex", alignItems: "center", gap: "0.45rem", fontSize: "0.84rem" }}>
              <input
                type="checkbox"
                checked={showOrbitRibbons}
                onChange={(e) => setShowOrbitRibbons(e.target.checked)}
              />
              Overlay 3D traced field-line ribbons
            </label>
          </div>

          {/* Boozer Heatmap */}
          <div style={{ marginTop: "0.85rem" }}>
            <div style={{ fontSize: "0.82rem", fontWeight: 600, marginBottom: "0.3rem" }}>
              Boozer |B|(theta, varphi) Quasisymmetry Contours
            </div>
            <div className="canvas-box" style={{ height: 150 }}>
              <canvas
                ref={boozerCanvasRef}
                style={{ width: "100%", height: "100%", display: "block", imageRendering: "auto" }}
                aria-label="Boozer magnetic field strength contour heatmap"
              />
            </div>
            <div style={{ fontSize: "0.74rem", color: "var(--ink-muted)", marginTop: "0.25rem" }}>
              {solution?.helicity === 0
                ? "QA (M = 0): straight vertical bands indicate toroidal symmetry."
                : `QH (M = ${solution?.helicity ?? 0}): straight helical bands indicate quasihelical symmetry.`}
            </div>
          </div>
        </aside>

        <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
          {infeasibleReason && <div className="alert-banner">Infeasible geometry: {infeasibleReason}</div>}

          <div className="grid-4">
            <div className="stat-card">
              <div className="stat-label">Signed iota</div>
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
              <div className="stat-label">r_singularity / M</div>
              <div className="stat-value">
                {solution ? `${solution.r_singularity.toFixed(3)} / ${solution.helicity}` : "..."}
              </div>
            </div>
          </div>

          <div className="card">
            <FluxSurface3D
              mesh={mesh}
              ribbons={showOrbitRibbons ? ribbons : []}
              height={390}
              title={`Interactive Near-Axis Flux Surface (nfp = ${nfp}, order = ${order})`}
            />
          </div>

          {solution && mesh && (
            <DiagnosticChart series={solution} crossSections={mesh.crossSections} />
          )}
        </div>
      </div>

      {/* Linked Field-Line Poincare & Guiding-Center Orbit Lab */}
      <OrbitPoincareLab
        nfp={nfp}
        iota={solution?.iota ?? 0.62}
        rc1={rc1}
        zs1={zs1}
        onRibbonsChange={setRibbons}
      />
    </div>
  );
}
