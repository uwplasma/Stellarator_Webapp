import { useEffect, useRef, useState } from "react";
import {
  fetchCatalogMeta,
  fetchFullRowById,
  joinBase,
  type CatalogRow,
} from "../lib/binaryCatalog";
import {
  buildNearaxPythonScript,
  rowToJson,
  rowsToCsv,
  triggerTextDownload,
} from "../lib/exportFormats";
import type { FluxSurfaceMesh } from "../lib/nearAxisMath";
import DiagnosticChart from "./DiagnosticChart";
import FluxSurface3D from "./FluxSurface3D";

interface ConfigDetailProps {
  baseUrl: string;
}

interface LiveSolution {
  order: "r1";
  nfp: number;
  helicity: number;
  axis_length: number;
  min_R0: number;
  iota: number;
  max_elongation: number;
  min_L_grad_B: number;
  phi: Float64Array;
  R0: Float64Array;
  Z0: Float64Array;
  curvature: Float64Array;
  torsion: Float64Array;
  sigma: Float64Array;
  elongation: Float64Array;
  L_grad_B: Float64Array;
}

export default function ConfigDetail({ baseUrl }: ConfigDetailProps) {
  const [configId, setConfigId] = useState<number | null>(null);
  const [row, setRow] = useState<CatalogRow | null>(null);
  const [invalidMsg, setInvalidMsg] = useState<string | null>(null);
  const [radius, setRadius] = useState<number>(0.08);
  const [solution, setSolution] = useState<LiveSolution | null>(null);
  const [mesh, setMesh] = useState<FluxSurfaceMesh | null>(null);
  const [solveError, setSolveError] = useState<string | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const reqRef = useRef(0);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const rawId = params.get("id");
    const parsed = rawId ? Number(rawId) : NaN;
    if (!Number.isInteger(parsed) || parsed < 1 || parsed > 245028) {
      setInvalidMsg("Provide a valid configuration ID between 1 and 245,028 (e.g. ?catalog=xg&v=1&id=60052).");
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
        const safeDefault = Math.min(0.06, 0.6 * full.r_singularity);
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
        setSolveError(null);
      } else {
        setSolution(null);
        setMesh(null);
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
        nphi: 71,
      },
      requestedRadius: radius,
      maxRadiusOverride: 0.85 * row.r_singularity,
    });
  }, [row, radius]);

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
    return <div className="card">Loading configuration #{configId ?? "..."} from catalog...</div>;
  }

  const maxSafeRadius = 0.85 * row.r_singularity;
  const minSafeRadius = Math.min(0.02, 0.5 * maxSafeRadius);
  const clampedRadius = Math.max(minSafeRadius, Math.min(radius, maxSafeRadius));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.65rem" }}>
          <div>
            <h1 style={{ margin: 0, fontSize: "1.6rem" }}>XGStels Configuration #{row.id}</h1>
            <div className="mono" style={{ fontSize: "0.84rem", color: "var(--ink-muted)", marginTop: "0.2rem" }}>
              nfp = {row.nfp} / helicity N = {solution ? solution.helicity : "..."} / stored iota = {row.iota.toFixed(6)}
            </div>
          </div>
          <div className="btn-row">
            <a className="btn btn-sm" href={joinBase(baseUrl, "catalog/")}>
              Back to Catalog
            </a>
            <a className="btn btn-sm btn-primary" href={`${joinBase(baseUrl, "explore/")}?id=${row.id}`}>
              Open in Near-Axis Builder
            </a>
          </div>
        </div>
      </div>

      {/* Controls & 3D 1st-Order Flux Surface */}
      <div className="card">
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem", alignItems: "center", marginBottom: "0.75rem" }}>
          <span className="badge badge-accent">1st-Order Flux Surface</span>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flex: 1, minWidth: 0, flexWrap: "wrap" }}>
            <label htmlFor="cfg-r" style={{ fontSize: "0.84rem" }}>
              Surface radius r (capped at 0.85 * stored r_singularity):
            </label>
            <input
              id="cfg-r"
              type="range"
              min={Number(minSafeRadius.toFixed(4))}
              max={Number(maxSafeRadius.toFixed(4))}
              step={0.002}
              value={clampedRadius}
              onChange={(e) => setRadius(Number(e.target.value))}
              style={{ flex: 1, minWidth: 120, accentColor: "var(--uw-red)" }}
            />
            <span className="mono" style={{ fontSize: "0.84rem" }}>
              {clampedRadius.toFixed(3)} m
            </span>
          </div>
        </div>

        {solveError ? (
          <div className="alert-banner">{solveError}</div>
        ) : (
          <FluxSurface3D
            mesh={mesh}
            height={410}
            title={`Configuration #${row.id} 1st-Order 3D Flux Surface`}
          />
        )}
      </div>

      {/* Exports */}
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.65rem" }}>
          <strong>Download Configuration</strong>
          <div className="btn-row">
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={() =>
                triggerTextDownload(
                  `nearax_xgstels_${row.id}.py`,
                  buildNearaxPythonScript(row),
                  "text/x-python"
                )
              }
            >
              NEARAX Python (.py)
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() =>
                triggerTextDownload(`xgstels_${row.id}.json`, rowToJson(row), "application/json")
              }
            >
              Parameters (.json)
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() =>
                triggerTextDownload(`xgstels_${row.id}.csv`, rowsToCsv([row]), "text/csv")
              }
            >
              Row (.csv)
            </button>
          </div>
        </div>
        <p style={{ margin: "0.5rem 0 0", fontSize: "0.82rem", color: "var(--ink-muted)" }}>
          The NEARAX script runs the full 2nd-order expansion locally in JAX (install via{" "}
          <code>pip install git+https://github.com/uwplasma/NEARAX.git</code>).
        </p>
      </div>

      {/* Diagnostics Tables */}
      <div className="grid-2">
        <div className="card">
          <strong>1st-Order Browser Check vs Stored XGStels.db</strong>
          <div className="table-wrap" style={{ marginTop: "0.55rem" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>1st-Order Quantity</th>
                  <th>Stored XGStels.db</th>
                  <th>Browser 1st Order</th>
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
              </tbody>
            </table>
          </div>
          <p style={{ margin: "0.45rem 0 0", fontSize: "0.78rem", color: "var(--ink-muted)" }}>
            Browser 1st-order elongation can differ from stored XGStels values by up to 1% due to angular grid resolution (nphi).
          </p>

          <strong style={{ display: "block", marginTop: "1rem" }}>Stored 2nd-Order Catalog Quantities (XGStels.db)</strong>
          <p style={{ margin: "0.25rem 0 0.5rem", fontSize: "0.8rem", color: "var(--ink-muted)" }}>
            Precomputed 2nd-order near-axis quantities stored in XGStels.db (not recomputed in the browser).
          </p>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>2nd-Order Quantity</th>
                  <th>Stored Value</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>r_singularity (m)</td>
                  <td className="mono">{row.r_singularity.toFixed(5)}</td>
                </tr>
                <tr>
                  <td>B20_variation (T/m^2)</td>
                  <td className="mono">{row.B20_variation.toFixed(5)}</td>
                </tr>
                <tr>
                  <td>beta</td>
                  <td className="mono">{row.beta.toExponential(4)}</td>
                </tr>
                <tr>
                  <td>DMerc_times_r2</td>
                  <td className="mono">{row.DMerc_times_r2.toExponential(4)}</td>
                </tr>
                <tr>
                  <td>L_grad_grad_B (m)</td>
                  <td className="mono">{(row.L_grad_grad_B ?? 0).toFixed(5)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <strong>Near-Axis Input Parameters (Float32)</strong>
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
                  <td>B2c (2nd order)</td>
                  <td className="mono">{(row.B2c ?? 0).toPrecision(7)}</td>
                </tr>
                <tr>
                  <td>p2 (Pa/m^2, 2nd order)</td>
                  <td className="mono">{(row.p2 ?? 0).toExponential(5)}</td>
                  <td>nfp</td>
                  <td className="mono">{row.nfp}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* 1D Diagnostics + Frenet Normal-Plane Cross-Sections */}
      {solution && mesh && (
        <DiagnosticChart series={solution} crossSections={mesh.crossSections} />
      )}
    </div>
  );
}
