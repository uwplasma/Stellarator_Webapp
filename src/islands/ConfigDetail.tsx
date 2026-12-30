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
import type { NearAxisFieldJetTarget } from "../lib/fieldJetCoilSolver";
import type { BoozerHeatmap, FluxSurfaceMesh } from "../lib/nearAxisMath";
import type { VmecBoundaryData } from "../lib/vmecSurface";
import {
  buildEssosQuickScriptFromSpec,
  type NearaxScriptSpec,
} from "../lib/wave2Exports";
import { BUILDER_HANDOFF_SCHEMA_VERSION } from "../lib/builderWorkerState";
import { LIVE_BUILDER_SURFACE_KEY } from "./CoilSolverStudio";
import DiagnosticChart from "./DiagnosticChart";
import FluxSurface3D from "./FluxSurface3D";

interface ConfigDetailProps {
  baseUrl: string;
}

interface LiveSolution {
  order: "r1" | "r2";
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
  B0Profile?: Float64Array;
  bSurfOut?: Float64Array;
  bSurfIn?: Float64Array;
  r2?: {
    B20: Float64Array;
    B20_mean: number;
    B20_variation: number;
    d2_volume_d_psi2: number;
    DWell_times_r2: number;
    DMerc_times_r2: number;
    r_singularity: number;
    r_singularity_vs_varphi: Float64Array;
  } | null;
}

export default function ConfigDetail({ baseUrl }: ConfigDetailProps) {
  const [configId, setConfigId] = useState<number | null>(null);
  const [row, setRow] = useState<CatalogRow | null>(null);
  const [invalidMsg, setInvalidMsg] = useState<string | null>(null);
  const [radius, setRadius] = useState<number>(0.05);
  const [solution, setSolution] = useState<LiveSolution | null>(null);
  const [mesh, setMesh] = useState<FluxSurfaceMesh | null>(null);
  const [boozer, setBoozer] = useState<BoozerHeatmap | null>(null);
  const [vmecBoundary, setVmecBoundary] = useState<VmecBoundaryData | null>(null);
  const [fieldJetTarget, setFieldJetTarget] = useState<NearAxisFieldJetTarget | null>(null);
  const [solveError, setSolveError] = useState<string | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const reqRef = useRef(0);
  const fallbackAttemptedRef = useRef(false);
  const rowRef = useRef<CatalogRow | null>(null);
  const radiusRef = useRef<number>(0.05);
  rowRef.current = row;
  radiusRef.current = radius;

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const rawId = params.get("id");
    if (!rawId || !/^\d{1,7}$/.test(rawId)) {
      setInvalidMsg(
        "Provide a valid configuration ID between 1 and 245,028 (for example, ?catalog=xg&v=1&id=60052)."
      );
      return;
    }
    const parsed = Number(rawId);
    if (!Number.isInteger(parsed) || parsed < 1 || parsed > 245028) {
      setInvalidMsg(
        "Provide a valid configuration ID between 1 and 245,028 (for example, ?catalog=xg&v=1&id=60052)."
      );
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
        const safeDefault = Math.min(0.05, 0.5 * full.r_singularity);
        setRadius(Number(Math.max(0.008, safeDefault).toFixed(4)));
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
        setBoozer(msg.boozer ?? null);
        setVmecBoundary(msg.vmecBoundary ?? null);
        setFieldJetTarget(msg.fieldJetTarget ?? null);
        setSolveError(null);
      } else if (!fallbackAttemptedRef.current && rowRef.current) {
        // Fall back gracefully to 1st-order solve if 2nd-order solve fails for an edge configuration
        fallbackAttemptedRef.current = true;
        const r = rowRef.current;
        const reqId = ++reqRef.current;
        w.postMessage({
          requestId: reqId,
          mode: "qs",
          order: "r1",
          input: {
            rc: [1.0, r.rc1 ?? 0, r.rc2 ?? 0, r.rc3 ?? 0],
            zs: [0.0, r.zs1 ?? 0, r.zs2 ?? 0, r.zs3 ?? 0],
            nfp: r.nfp,
            etabar: r.etabar ?? 1.0,
            nphi: 71,
          },
          requestedRadius: radiusRef.current,
          maxRadiusOverride: 0.85 * r.r_singularity,
          includeBoozer: true,
          includeVmecBoundary: true,
        });
      } else {
        setSolution(null);
        setMesh(null);
        setBoozer(null);
        setVmecBoundary(null);
        setFieldJetTarget(null);
        setSolveError(msg.reason || "Near-axis solve failed");
      }
    };
    return () => w.terminate();
  }, []);

  useEffect(() => {
    if (!row || !workerRef.current) return;
    fallbackAttemptedRef.current = false;
    const reqId = ++reqRef.current;
    workerRef.current.postMessage({
      requestId: reqId,
      mode: "qs",
      order: "r2",
      input: {
        rc: [1.0, row.rc1 ?? 0, row.rc2 ?? 0, row.rc3 ?? 0],
        zs: [0.0, row.zs1 ?? 0, row.zs2 ?? 0, row.zs3 ?? 0],
        nfp: row.nfp,
        etabar: row.etabar ?? 1.0,
        B0: 1.0,
        I2: 0.0,
        B2c: row.B2c ?? 0.0,
        B2s: 0.0,
        p2: row.p2 ?? 0.0,
        sigma0: 0.0,
        nphi: 51,
      },
      requestedRadius: radius,
      maxRadiusOverride: 0.85 * row.r_singularity,
      includeBoozer: true,
      includeVmecBoundary: true,
    });
  }, [row, radius]);

  if (invalidMsg) {
    return (
      <div className="card">
        <h2>Configuration Not Found</h2>
        <p>{invalidMsg}</p>
        <a className="btn btn-primary" href={joinBase(baseUrl, "catalog/")}>
          Return to Stellarator Database
        </a>
      </div>
    );
  }

  if (!row) {
    return <div className="card">Loading configuration #{configId ?? "..."} from the UWPlasma Stellarator Database...</div>;
  }

  const maxSafeRadius = Math.max(0.015, 0.85 * row.r_singularity);
  const minSafeRadius = Math.min(0.01, 0.4 * maxSafeRadius);
  const clampedRadius = Math.max(minSafeRadius, Math.min(radius, maxSafeRadius));

  const specForExports: NearaxScriptSpec = {
    title: `Database Configuration #${row.id}`,
    slug: `uwplasma_config_${row.id}`,
    mode: "qs",
    order: "r2",
    nfp: row.nfp,
    rc: [1.0, row.rc1 ?? 0, row.rc2 ?? 0, row.rc3 ?? 0],
    zs: [0.0, row.zs1 ?? 0, row.zs2 ?? 0, row.zs3 ?? 0],
    evalRadius: mesh?.rEval ?? clampedRadius,
    nphi: 71,
    etabar: row.etabar ?? 1.0,
    B0: 1.0,
    I2: 0.0,
    p2: row.p2 ?? 0.0,
    B2c: row.B2c ?? 0.0,
    B2s: 0.0,
    sigma0: 0.0,
  };

  const handleDesignCoils = () => {
    if (!vmecBoundary) {
      window.location.href = `${joinBase(baseUrl, "explore/")}?id=${row.id}`;
      return;
    }
    const handoffId = `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
    try {
      sessionStorage.setItem(
        LIVE_BUILDER_SURFACE_KEY,
        JSON.stringify({
          schemaVersion: BUILDER_HANDOFF_SCHEMA_VERSION,
          handoffId,
          createdAt: Date.now(),
          name: `Database Configuration #${row.id}`,
          slug: `uwplasma_config_${row.id}`,
          nfp: row.nfp,
          B0: 1.0,
          I2: 0.0,
          p2: row.p2 ?? 0.0,
          boundary: vmecBoundary,
          scriptSpec: specForExports,
          fieldJetTarget: fieldJetTarget
            ? {
                ...fieldJetTarget,
                name: `Database Configuration #${row.id}`,
                slug: `uwplasma_config_${row.id}`,
                phi: Array.from(fieldJetTarget.phi),
                axisPoints: Array.from(fieldJetTarget.axisPoints),
                axisNormals: Array.from(fieldJetTarget.axisNormals),
                axisBinormals: Array.from(fieldJetTarget.axisBinormals),
                BTarget: Array.from(fieldJetTarget.BTarget),
                gradBTarget: Array.from(fieldJetTarget.gradBTarget),
              }
            : null,
        })
      );
    } catch {
      window.location.href = `${joinBase(baseUrl, "explore/")}?id=${row.id}`;
      return;
    }
    window.location.href = `${joinBase(baseUrl, "coils/")}?source=builder&handoff=${encodeURIComponent(handoffId)}`;
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
      <div className="card" style={{ paddingTop: 0 }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: "0.75rem",
          }}
        >
          <div>
            <p className="page-kicker" style={{ marginBottom: "0.25rem" }}>
              UWPlasma Stellarator Database · Near-Axis Survey
            </p>
            <h1 style={{ margin: 0, fontSize: "1.75rem" }}>
              Stellarator Configuration #{row.id}
            </h1>
            <div className="mono" style={{ fontSize: "0.84rem", color: "var(--ink-muted)", marginTop: "0.25rem" }}>
              nfp = {row.nfp} · helicity N = {solution ? solution.helicity : "..."} · stored iota = {row.iota.toFixed(6)}
            </div>
          </div>
          <div className="btn-row">
            <a className="btn btn-sm" href={joinBase(baseUrl, "catalog/")}>
              &larr; Back to Database
            </a>
            <a className="btn btn-sm btn-accent" href={`${joinBase(baseUrl, "explore/")}?id=${row.id}`}>
              Edit in Live Builder
            </a>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={handleDesignCoils}
            >
              Build Modular Coils &rarr;
            </button>
          </div>
        </div>
      </div>

      {/* Headline Metrics */}
      <div className="grid-4">
        <div className="stat-card">
          <div className="stat-label">Rotational Transform iota</div>
          <div className="stat-value">{row.iota.toFixed(4)}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Max Elongation</div>
          <div className="stat-value">{row.max_elongation.toFixed(3)}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Singularity Radius r_sing</div>
          <div className="stat-value">{row.r_singularity.toFixed(4)} m</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">B20 Variation / beta</div>
          <div className="stat-value" style={{ fontSize: "1.05rem" }}>
            {row.B20_variation.toFixed(3)} · {row.beta.toExponential(1)}
          </div>
        </div>
      </div>

      {/* Controls & 3D Flux Surface */}
      <div className="card">
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem", alignItems: "center", marginBottom: "0.75rem" }}>
          <span className="badge badge-accent">
            {solution?.order === "r2" ? "2nd-Order 3D Flux Surface" : "1st-Order 3D Flux Surface"}
          </span>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flex: 1, minWidth: 0, flexWrap: "wrap" }}>
            <label htmlFor="cfg-r" style={{ fontSize: "0.84rem" }}>
              Surface minor radius r (capped at 0.85 &times; r_sing):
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
            height={440}
            title={`Configuration #${row.id} · ${solution?.order === "r2" ? "2nd-Order" : "1st-Order"} Flux Surface`}
          />
        )}
      </div>

      {/* Immediate Multi-Plot Physics Grid (all key charts shown side by side) */}
      {solution && mesh && (
        <DiagnosticChart
          series={solution}
          crossSections={mesh.crossSections}
          activeRadius={mesh.rEval}
          boozer={{
            heatmap: boozer,
            nfp: row.nfp,
            iota: solution.iota,
            caption:
              solution.helicity === 0
                ? "Horizontal contours indicate quasiaxisymmetry along the toroidal Boozer angle."
                : `Diagonal contours follow helical quasisymmetry (helicity N = ${solution.helicity}).`,
          }}
        />
      )}

      {/* Exports */}
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.65rem" }}>
          <strong>Download Configuration &amp; Scripts</strong>
          <div className="btn-row">
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={() =>
                triggerTextDownload(
                  `nearax_config_${row.id}.py`,
                  buildNearaxPythonScript(row),
                  "text/x-python"
                )
              }
            >
              NEARAX Python (.py)
            </button>
            <button
              type="button"
              className="btn btn-sm btn-accent"
              onClick={() =>
                triggerTextDownload(
                  `essos_coils_${row.id}.py`,
                  buildEssosQuickScriptFromSpec(specForExports),
                  "text/x-python"
                )
              }
            >
              ESSOS Coils (.py)
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() =>
                triggerTextDownload(`uwplasma_config_${row.id}.json`, rowToJson(row), "application/json")
              }
            >
              Parameters (.json)
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() =>
                triggerTextDownload(`uwplasma_config_${row.id}.csv`, rowsToCsv([row]), "text/csv")
              }
            >
              Row (.csv)
            </button>
          </div>
        </div>
        <p style={{ margin: "0.5rem 0 0", fontSize: "0.82rem", color: "var(--ink-muted)" }}>
          Run the exported scripts locally in JAX with{" "}
          <code>pip install git+https://github.com/uwplasma/NEARAX.git</code> and{" "}
          <code>pip install git+https://github.com/uwplasma/ESSOS.git</code>.
        </p>
      </div>

      {/* Diagnostics Tables */}
      <div className="grid-2">
        <div className="card">
          <strong>Live Browser Check vs Stored Database</strong>
          <div className="table-wrap" style={{ marginTop: "0.55rem" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>1st-Order Quantity</th>
                  <th>Stored Database</th>
                  <th>Live Browser Solve</th>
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
            Live elongation can differ from stored database values by up to ~1% due to angular grid resolution (nphi).
          </p>

          <strong style={{ display: "block", marginTop: "1rem" }}>Stored 2nd-Order Database Quantities</strong>
          <div className="table-wrap" style={{ marginTop: "0.45rem" }}>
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
          <strong>Near-Axis Input Parameters</strong>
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
    </div>
  );
}
