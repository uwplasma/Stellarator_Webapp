import { useEffect, useRef, useState } from "react";
import type { FieldLineTraceResult } from "../lib/fieldLineStepper";
import type { RibbonOverlay } from "./FluxSurface3D";

interface OrbitPoincareLabProps {
  nfp: number;
  iota: number;
  rc1: number;
  zs1: number;
  onRibbonsChange?: (ribbons: RibbonOverlay[]) => void;
}

const LINE_PALETTE = [
  "#38bdf8",
  "#22c55e",
  "#facc15",
  "#f97316",
  "#f472b6",
  "#a78bfa",
  "#2dd4bf",
  "#fb7185",
  "#60a5fa",
  "#4ade80",
  "#fde047",
  "#fb923c",
];

const COLAB_ESSOS =
  "https://colab.research.google.com/github/uwplasma/Stellarator_Webapp/blob/main/notebooks/essos_tracing_quickstart.ipynb";

export default function OrbitPoincareLab({
  nfp,
  iota,
  rc1,
  zs1,
  onRibbonsChange,
}: OrbitPoincareLabProps) {
  const [mode, setMode] = useState<"modular_coils" | "near_axis">("modular_coils");
  const [traceKind, setTraceKind] = useState<"field_line" | "guiding_center">("field_line");
  const [perturbation, setPerturbation] = useState(0.0);
  const [pitchLambda, setPitchLambda] = useState(0.45);
  const [nStarts, setNStarts] = useState(8);
  const [nTransits, setNTransits] = useState(40);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<FieldLineTraceResult | null>(null);
  const [timedOut, setTimedOut] = useState(false);

  const workerRef = useRef<Worker | null>(null);
  const reqIdRef = useRef(0);
  const timerRef = useRef<number | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const spawnWorker = () => {
    const w = new Worker(new URL("../workers/orbitTracer.worker.ts", import.meta.url), {
      type: "module",
    });
    w.onmessage = (ev: MessageEvent) => {
      const { requestId, result: res } = ev.data as {
        requestId: number;
        result: FieldLineTraceResult;
      };
      if (requestId !== reqIdRef.current) return;
      if (timerRef.current !== null) {
        clearTimeout(timerRef.current);
        timerRef.current = null;
      }
      setRunning(false);
      setTimedOut(false);
      setResult(res);
      if (onRibbonsChange) {
        onRibbonsChange(
          res.ribbons.map((rib, idx) => ({
            points: rib.points,
            color: LINE_PALETTE[idx % LINE_PALETTE.length],
          }))
        );
      }
    };
    workerRef.current = w;
  };

  useEffect(() => {
    spawnWorker();
    return () => {
      if (timerRef.current !== null) clearTimeout(timerRef.current);
      workerRef.current?.terminate();
    };
  }, []);

  useEffect(() => {
    if (!workerRef.current) return;
    const reqId = ++reqIdRef.current;
    setRunning(true);
    setTimedOut(false);

    if (timerRef.current !== null) clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => {
      workerRef.current?.terminate();
      spawnWorker();
      setRunning(false);
      setTimedOut(true);
    }, 3000);

    const safeIota = Number.isFinite(iota) && Math.abs(iota) > 0.05 ? iota : 0.62;
    workerRef.current.postMessage({
      requestId: reqId,
      request: {
        mode,
        nfp,
        iota: safeIota,
        axisR0: 1.0,
        rc1,
        zs1,
        perturbation,
        traceKind,
        pitchLambda,
        nStarts,
        nTransits,
        stepsPerPeriod: 20,
        maxSteps: 30000,
        wallRadius: 0.28,
      },
    });
  }, [mode, traceKind, nfp, iota, rc1, zs1, perturbation, pitchLambda, nStarts, nTransits]);

  // Draw Poincare cross-section canvas.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = canvas.clientWidth || 520;
    const H = 340;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, W, H);

    if (!result) return;

    const rCenter = result.axisR0;
    const span = result.wallRadius * 2.25;
    const padL = 52;
    const padR = 16;
    const padT = 18;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const scale = Math.min(plotW, plotH) / span;
    const cx = padL + plotW / 2;
    const cy = padT + plotH / 2;

    const mapR = (R: number) => cx + (R - rCenter) * scale;
    const mapZ = (Z: number) => cy - Z * scale;

    // Stopping wall circle
    ctx.strokeStyle = "rgba(248,113,113,0.45)";
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(mapR(rCenter), mapZ(0), result.wallRadius * scale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Axes crosshairs
    ctx.strokeStyle = "rgba(148,163,184,0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, cy);
    ctx.lineTo(W - padR, cy);
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, H - padB);
    ctx.stroke();

    // Poincare puncture points
    for (const pt of result.punctures) {
      ctx.fillStyle = LINE_PALETTE[pt.lineIndex % LINE_PALETTE.length];
      ctx.fillRect(mapR(pt.R) - 1.2, mapZ(pt.Z) - 1.2, 2.4, 2.4);
    }

    // Magnetic axis marker
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(mapR(rCenter), mapZ(0), 3.2, 0, Math.PI * 2);
    ctx.fill();

    // Labels
    ctx.strokeStyle = "#475569";
    ctx.strokeRect(padL, padT, plotW, plotH);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "11px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText(`R (m) at phi = 0 mod 2pi/${nfp}`, padL + plotW / 2, H - 10);
    ctx.save();
    ctx.translate(15, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Z (m)", 0, 0);
    ctx.restore();
  }, [result, nfp]);

  return (
    <section className="card" style={{ marginTop: "1.25rem" }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "0.6rem",
          marginBottom: "0.75rem",
        }}
      >
        <div>
          <h2 style={{ margin: 0, fontSize: "1.25rem" }}>
            Field-Line Poincare &amp; Guiding-Center Orbit Lab (Web Worker)
          </h2>
          <p style={{ margin: "0.2rem 0 0", fontSize: "0.86rem", color: "var(--ink-muted)" }}>
            Bounded RK4 integration inside a dedicated browser worker (step cap 30,000, particle cap 16, 3 s watchdog).
          </p>
        </div>
        <div className="btn-row">
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              setMode("modular_coils");
              setTraceKind("field_line");
              setPerturbation(0.0);
            }}
          >
            Preset: Nested Surfaces
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              setMode("modular_coils");
              setTraceKind("field_line");
              setPerturbation(0.045);
            }}
          >
            Preset: Magnetic Islands
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              setTraceKind("guiding_center");
              setPitchLambda(0.65);
            }}
          >
            Preset: Illustrative Drift
          </button>
          <a
            className="btn btn-sm btn-accent"
            href={COLAB_ESSOS}
            target="_blank"
            rel="noopener noreferrer"
          >
            Full ESSOS Run in Colab
          </a>
        </div>
      </div>

      <div className="panel-split">
        <div>
          <div style={{ marginBottom: "0.65rem" }}>
            <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: "0.25rem" }}>Field Model</div>
            <div className="btn-row">
              <button
                type="button"
                className={`btn btn-sm ${mode === "modular_coils" ? "btn-active" : ""}`}
                onClick={() => setMode("modular_coils")}
              >
                Modular Coils
              </button>
              <button
                type="button"
                className={`btn btn-sm ${mode === "near_axis" ? "btn-active" : ""}`}
                onClick={() => setMode("near_axis")}
              >
                Active Near-Axis
              </button>
            </div>
          </div>

          <div style={{ marginBottom: "0.65rem" }}>
            <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: "0.25rem" }}>Trajectory Physics</div>
            <div className="btn-row">
              <button
                type="button"
                className={`btn btn-sm ${traceKind === "field_line" ? "btn-active" : ""}`}
                onClick={() => setTraceKind("field_line")}
              >
                Field Lines
              </button>
              <button
                type="button"
                className={`btn btn-sm ${traceKind === "guiding_center" ? "btn-active" : ""}`}
                onClick={() => setTraceKind("guiding_center")}
              >
                Illustrative Drift
              </button>
            </div>
          </div>

          <div className="slider-row">
            <label htmlFor="coil-pert">Coil perturb</label>
            <input
              id="coil-pert"
              type="range"
              min={0}
              max={0.1}
              step={0.005}
              value={perturbation}
              onChange={(e) => setPerturbation(Number(e.target.value))}
            />
            <span className="mono">{perturbation.toFixed(3)}</span>
          </div>

          {traceKind === "guiding_center" && (
            <div className="slider-row">
              <label htmlFor="gc-pitch">Pitch lambda</label>
              <input
                id="gc-pitch"
                type="range"
                min={0}
                max={0.9}
                step={0.05}
                value={pitchLambda}
                onChange={(e) => setPitchLambda(Number(e.target.value))}
              />
              <span className="mono">{pitchLambda.toFixed(2)}</span>
            </div>
          )}

          <div className="slider-row">
            <label htmlFor="n-starts">Start lines</label>
            <input
              id="n-starts"
              type="range"
              min={3}
              max={16}
              step={1}
              value={nStarts}
              onChange={(e) => setNStarts(Number(e.target.value))}
            />
            <span className="mono">{nStarts}</span>
          </div>

          <div className="slider-row">
            <label htmlFor="n-transits">Transits</label>
            <input
              id="n-transits"
              type="range"
              min={10}
              max={80}
              step={5}
              value={nTransits}
              onChange={(e) => setNTransits(Number(e.target.value))}
            />
            <span className="mono">{nTransits}</span>
          </div>

          {result && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "0.45rem", marginTop: "0.75rem" }}>
              <div className="stat-card">
                <div className="stat-label">Stayed inside ({nTransits} transits)</div>
                <div className="stat-value" style={{ color: "var(--ok)" }}>
                  {result.counts.confined}
                </div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Lost</div>
                <div className="stat-value" style={{ color: "var(--bad)" }}>
                  {result.counts.lost}
                </div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Unresolved</div>
                <div className="stat-value" style={{ color: "var(--warn)" }}>
                  {result.counts.unresolved}
                </div>
              </div>
            </div>
          )}

          <div style={{ fontSize: "0.78rem", color: "var(--ink-muted)", marginTop: "0.6rem" }}>
            {timedOut ? (
              <span className="badge badge-bad">Worker watchdog triggered at 3 s (reset cleanly)</span>
            ) : running ? (
              <span className="badge">Tracing in Web Worker...</span>
            ) : result ? (
              <span>
                {result.punctures.length.toLocaleString()} Poincare punctures in {result.runtimeMs.toFixed(1)} ms ({result.stepsTaken.toLocaleString()} RK4 steps). Red dashed ring marks stopping wall r = {result.wallRadius.toFixed(2)} m.
              </span>
            ) : null}
          </div>
        </div>

        <div className="canvas-box">
          <canvas
            ref={canvasRef}
            style={{ width: "100%", height: 340, display: "block" }}
            aria-label="Poincare cross section of magnetic field lines"
          />
        </div>
      </div>
    </section>
  );
}
