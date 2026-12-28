import { useEffect, useRef, useState } from "react";
import {
  fetchCatalogMeta,
  fetchFullRowById,
  joinBase,
  type CatalogRow,
} from "../lib/binaryCatalog";
import {
  buildEssosPythonScript,
  buildNearaxPythonScript,
  buildVmexInputFile,
  rowsToCsv,
  rowToTxt,
  triggerTextDownload,
} from "../lib/exportFormats";
import type { FluxSurfaceMesh, FourierBoundary } from "../lib/nearAxisMath";
import DiagnosticChart from "./DiagnosticChart";
import FluxSurface3D from "./FluxSurface3D";

interface ConfigDetailProps {
  baseUrl: string;
}

interface WorkerSolution {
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

const COLAB_NEARAX =
  "https://colab.research.google.com/github/uwplasma/Stellarator_Webapp/blob/main/notebooks/nearax_quickstart.ipynb";

export default function ConfigDetail({ baseUrl }: ConfigDetailProps) {
  const [configId, setConfigId] = useState<number | null>(null);
  const [invalidMsg, setInvalidMsg] = useState<string | null>(null);
  const [row, setRow] = useState<CatalogRow | null>(null);
  const [order, setOrder] = useState<"r1" | "r2">("r2");
  const [radius, setRadius] = useState<number>(0.06);
  const [solution, setSolution] = useState<WorkerSolution | null>(null);
  const [mesh, setMesh] = useState<FluxSurfaceMesh | null>(null);
  const [fourier, setFourier] = useState<FourierBoundary | null>(null);
  const [solveError, setSolveError] = useState<string | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const reqRef = useRef(0);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const rawId = params.get("id");
    const cat = params.get("catalog") ?? "xg";
    if (cat !== "xg" && cat !== "xgstels") {
      setInvalidMsg(`Unknown catalog "${cat}". Expected catalog=xg.`);
      return;
    }
    const parsed = rawId ? Number(rawId) : NaN;
    if (!Number.isInteger(parsed) || parsed < 1 || parsed > 245028) {
      setInvalidMsg("Provide a valid integer configuration ID between 1 and 245,028.");
      return;
    }
    setConfigId(parsed);
  }, []);

  useEffect(() => {
    if (!configId) return;
    let cancelled = false;
    (async () => {
      try {
        const meta = await fetchCatalogMeta(baseUrl);
        const full = await fetchFullRowById(baseUrl, meta, configId);
        if (cancelled) return;
        setRow(full);
        const safeDefault = Math.max(0.02, Math.min(0.1, 0.5 * full.r_singularity));
        setRadius(Number(safeDefault.toFixed(4)));
      } catch (err) {
        if (!cancelled) setInvalidMsg(err instanceof Error ? err.message : String(err));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [configId, baseUrl]);

  useEffect(() => {
    const w = new Worker(new URL("../workers/nearAxisPhysics.worker.ts", import.meta.url), {
      type: "module",
    });
    workerRef.current = w;
    w.onmessage = (ev: MessageEvent) => {
      const msg = ev.data;
      if (msg.requestId !== reqRef.current) return;
      if (msg.status === "ok") {
        setSolution(msg.solution);
        setMesh(msg.mesh);
        setFourier(msg.fourier);
        setSolveError(null);
      } else {
        setSolveError(msg.reason || "Near-axis solve failed");
      }
    };
    return () => w.terminate();
  }, []);

  useEffect(() => {
    if (!row || !workerRef.current) return;
    const reqId = ++reqRef.current;
    workerRef.current.postMessage({
      requestId: reqId,
      input: {
        rc: [1.0, row.rc1 ?? 0, row.rc2 ?? 0, row.rc3 ?? 0],
        zs: [0.0, row.zs1 ?? 0, row.zs2 ?? 0, row.zs3 ?? 0],
        nfp: row.nfp,
        etabar: row.etabar ?? 1.0,
        B2c: row.B2c ?? 0.0,
        p2: row.p2 ?? 0.0,
        order,
        nphi: 71,
      },
      requestedRadius: radius,
      includeFourier: true,
    });
  }, [row, order, radius]);

  if (invalidMsg) {
    return (
      <div className="card">
        <h2>Configuration Not Found</h2>
        <p>{invalidMsg}</p>
        <a className="btn btn-primary" href={joinBase(baseUrl, "catalog/")}>
          Return to Stellarator Catalog
        </a>
      </div>
    );
  }

  if (!row) {
    return <div className="card">Loading configuration #{configId ?? "..."} from binary catalog...</div>;
  }

  const maxSafeRadius = Math.max(0.025, 0.85 * row.r_singularity);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.65rem" }}>
          <div>
            <h1 style={{ margin: 0, fontSize: "1.6rem" }}>XGStels Configuration #{row.id}</h1>
            <div className="mono" style={{ fontSize: "0.84rem", color: "var(--ink-muted)", marginTop: "0.2rem" }}>
              nfp = {row.nfp} / helicity M = {solution ? solution.helicity : "..."} / stored iota = {row.iota.toFixed(6)}
            </div>
          </div>
          <div className="btn-row">
            <a className="btn btn-sm" href={joinBase(baseUrl, "catalog/")}>
              Back to Catalog
            </a>
            <a className="btn btn-sm btn-primary" href={`${joinBase(baseUrl, "explore/")}?id=${row.id}`}>
              Open in Builder &amp; Poincare
            </a>
            <a className="btn btn-sm btn-accent" href={COLAB_NEARAX} target="_blank" rel="noopener noreferrer">
              Open in Colab
            </a>
          </div>
        </div>
      </div>

      {/* Controls & 3D Flux Surface */}
      <div className="card">
        <div style={{ display: "flex", flexWrap: "wrap", gap: "1rem", alignItems: "center", marginBottom: "0.75rem" }}>
          <div className="btn-row">
            <button type="button" className={`btn btn-sm ${order === "r1" ? "btn-active" : ""}`} onClick={() => setOrder("r1")}>
              1st Order (r1)
            </button>
            <button type="button" className={`btn btn-sm ${order === "r2" ? "btn-active" : ""}`} onClick={() => setOrder("r2")}>
              2nd Order (r2)
            </button>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flex: 1, minWidth: 240 }}>
            <label htmlFor="cfg-r" style={{ fontSize: "0.84rem", whiteSpace: "nowrap" }}>
              Surface radius r (clamped &lt; 0.85 r_sing):
            </label>
            <input
              id="cfg-r"
              type="range"
              min={0.02}
              max={Number(maxSafeRadius.toFixed(4))}
              step={0.002}
              value={Math.min(radius, maxSafeRadius)}
              onChange={(e) => setRadius(Number(e.target.value))}
              style={{ flex: 1, accentColor: "var(--uw-red)" }}
            />
            <span className="mono" style={{ fontSize: "0.84rem" }}>
              {Math.min(radius, maxSafeRadius).toFixed(3)} m
            </span>
          </div>
        </div>

        {solveError ? (
          <div className="alert-banner">{solveError}</div>
        ) : (
          <FluxSurface3D mesh={mesh} height={410} title={`Configuration #${row.id} 3D Flux Surface`} />
        )}
      </div>

      {/* Exports */}
      <div className="card">
        <strong style={{ display: "block", marginBottom: "0.55rem" }}>
          Export Solver Inputs &amp; Data (Generated Locally in Browser)
        </strong>
        <div className="btn-row">
          <button
            type="button"
            className="btn btn-sm btn-primary"
            onClick={() =>
              triggerTextDownload(`nearax_xg_${row.id}.py`, buildNearaxPythonScript(row), "text/x-python")
            }
          >
            Download NEARAX Python (.py)
          </button>
          <button
            type="button"
            className="btn btn-sm btn-accent"
            disabled={!fourier}
            onClick={() => {
              if (fourier) {
                triggerTextDownload(`input.xg_${row.id}`, buildVmexInputFile(row, fourier), "text/plain");
              }
            }}
          >
            Download VMEX / VMEC Input
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() =>
              triggerTextDownload(`essos_xg_${row.id}.py`, buildEssosPythonScript(row), "text/x-python")
            }
          >
            Download ESSOS Tracing (.py)
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => triggerTextDownload(`xgstels_${row.id}.json`, JSON.stringify(row, null, 2), "application/json")}
          >
            JSON
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => triggerTextDownload(`xgstels_${row.id}.csv`, rowsToCsv([row]), "text/csv")}
          >
            CSV
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => triggerTextDownload(`xgstels_${row.id}.txt`, rowToTxt(row), "text/plain")}
          >
            TXT
          </button>
        </div>
      </div>

      {/* Stored vs Browser-Recomputed Table */}
      <div className="grid-2">
        <div className="card">
          <strong>Stored XGStels.db vs Browser Solver ({order})</strong>
          <div className="table-wrap" style={{ marginTop: "0.55rem" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Quantity</th>
                  <th>Stored XGStels.db</th>
                  <th>Browser Solver</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>iota (signed)</td>
                  <td className="mono">{row.iota.toFixed(6)}</td>
                  <td className="mono">{solution ? solution.iota.toFixed(6) : "..."}</td>
                </tr>
                <tr>
                  <td>axis_length (m)</td>
                  <td className="mono">{(row.axis_length ?? 0).toFixed(6)}</td>
                  <td className="mono">{solution ? solution.axis_length.toFixed(6) : "..."}</td>
                </tr>
                <tr>
                  <td>max_elongation</td>
                  <td className="mono">{row.max_elongation.toFixed(5)}</td>
                  <td className="mono">{solution ? solution.max_elongation.toFixed(5) : "..."}</td>
                </tr>
                <tr>
                  <td>min_L_grad_B (m)</td>
                  <td className="mono">{row.min_L_grad_B.toFixed(5)}</td>
                  <td className="mono">{solution ? solution.min_L_grad_B.toFixed(5) : "..."}</td>
                </tr>
                <tr>
                  <td>min_R0 (m)</td>
                  <td className="mono">{(row.min_R0 ?? 0).toFixed(5)}</td>
                  <td className="mono">{solution ? solution.min_R0.toFixed(5) : "..."}</td>
                </tr>
                <tr>
                  <td>r_singularity (m)</td>
                  <td className="mono">{row.r_singularity.toFixed(5)}</td>
                  <td className="mono">{solution ? solution.r_singularity.toFixed(5) : "..."}</td>
                </tr>
                <tr>
                  <td>B20_variation</td>
                  <td className="mono">{row.B20_variation.toFixed(5)}</td>
                  <td className="mono">{solution ? solution.B20_variation.toFixed(5) : "..."}</td>
                </tr>
                <tr>
                  <td>beta</td>
                  <td className="mono">{row.beta.toExponential(4)}</td>
                  <td className="mono">from stored p2</td>
                </tr>
                <tr>
                  <td>DMerc_times_r2</td>
                  <td className="mono">{row.DMerc_times_r2.toExponential(4)}</td>
                  <td className="mono">stored 2nd order</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <strong>Exact Physics Inputs (Float32)</strong>
          <div className="table-wrap" style={{ marginTop: "0.55rem" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Parameter</th>
                  <th>Value</th>
                  <th>Parameter</th>
                  <th>Value</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>rc1</td>
                  <td className="mono">{(row.rc1 ?? 0).toPrecision(7)}</td>
                  <td>zs1</td>
                  <td className="mono">{(row.zs1 ?? 0).toPrecision(7)}</td>
                </tr>
                <tr>
                  <td>rc2</td>
                  <td className="mono">{(row.rc2 ?? 0).toPrecision(7)}</td>
                  <td>zs2</td>
                  <td className="mono">{(row.zs2 ?? 0).toPrecision(7)}</td>
                </tr>
                <tr>
                  <td>rc3</td>
                  <td className="mono">{(row.rc3 ?? 0).toPrecision(7)}</td>
                  <td>zs3</td>
                  <td className="mono">{(row.zs3 ?? 0).toPrecision(7)}</td>
                </tr>
                <tr>
                  <td>etabar</td>
                  <td className="mono">{(row.etabar ?? 0).toPrecision(7)}</td>
                  <td>B2c</td>
                  <td className="mono">{(row.B2c ?? 0).toPrecision(7)}</td>
                </tr>
                <tr>
                  <td>p2 (Pa/m^2)</td>
                  <td className="mono">{(row.p2 ?? 0).toExponential(5)}</td>
                  <td>L_grad_grad_B</td>
                  <td className="mono">{(row.L_grad_grad_B ?? 0).toFixed(5)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* 1D Diagnostics + Cross-Sections */}
      {solution && mesh && (
        <DiagnosticChart series={solution} crossSections={mesh.crossSections} />
      )}
    </div>
  );
}
