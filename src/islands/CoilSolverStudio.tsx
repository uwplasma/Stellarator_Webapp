import { useEffect, useMemo, useRef, useState } from "react";
import type { CoilSolveInput, CoilSolveResult } from "../lib/coilSolver";
import type { BoozerHeatmap } from "../lib/nearAxisMath";
import { buildVmecFluxSurfaceMesh, type VmecBoundaryData } from "../lib/vmecSurface";
import { triggerTextDownload } from "../lib/exportFormats";
import {
  buildEssosVmexCoilScript,
  copyTextToClipboard,
  formatMakegridCoilsFile,
  formatVmecInputNamelist,
  type NearaxDatabaseEntry,
} from "../lib/wave2Exports";
import FluxSurface3D from "./FluxSurface3D";

export const LIVE_BUILDER_SURFACE_KEY = "uwplasma_wave2_live_surface_v1";

interface SavedBuilderSurface {
  name: string;
  slug: string;
  nfp: number;
  B0: number;
  boundary: VmecBoundaryData;
}

interface CoilSolverStudioProps {
  baseUrl: string;
}

export default function CoilSolverStudio({ baseUrl }: CoilSolverStudioProps) {
  const base = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  const [entries, setEntries] = useState<NearaxDatabaseEntry[]>([]);
  const [builderSurface, setBuilderSurface] = useState<SavedBuilderSurface | null>(null);
  const [sourceId, setSourceId] = useState<string>("precise-qa");
  const [loadError, setLoadError] = useState<string | null>(null);

  const [coilDistance, setCoilDistance] = useState<number>(0.24);
  const [coilsPerHalfPeriod, setCoilsPerHalfPeriod] = useState<number>(4);
  const [log10Lambda, setLog10Lambda] = useState<number>(-16.0);
  const [potentialOrder, setPotentialOrder] = useState<number>(4);

  const [coilResult, setCoilResult] = useState<CoilSolveResult | null>(null);
  const [isSolving, setIsSolving] = useState<boolean>(false);
  const [copyStatus, setCopyStatus] = useState<string | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const reqIdRef = useRef<number>(0);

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
          if (hit && hit.nfp === 1) setCoilsPerHalfPeriod(7);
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
      return {
        name: builderSurface.name,
        slug: builderSurface.slug,
        nfp: builderSurface.nfp,
        B0: builderSurface.B0,
        boundary: builderSurface.boundary,
        boozer: null as BoozerHeatmap | null,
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
      boundary: found.vmec_boundary,
      boozer,
    };
  }, [sourceId, builderSurface, entries]);

  const plasmaMesh = useMemo(() => {
    if (!activePlasma) return null;
    return buildVmecFluxSurfaceMesh(activePlasma.boundary, activePlasma.nfp, activePlasma.boozer, 40, 32);
  }, [activePlasma]);

  // Spawn dedicated coil solver web worker
  useEffect(() => {
    const w = new Worker(new URL("../workers/coilSolver.worker.ts", import.meta.url), {
      type: "module",
    });
    workerRef.current = w;
    w.onmessage = (ev: MessageEvent<{ requestId: number; result: CoilSolveResult }>) => {
      if (ev.data.requestId !== reqIdRef.current) return;
      setCoilResult(ev.data.result);
      setIsSolving(false);
    };
    return () => {
      w.terminate();
      workerRef.current = null;
    };
  }, []);

  // Dispatch REGCOIL solve whenever plasma or coil parameters change
  useEffect(() => {
    if (!activePlasma || !workerRef.current) return;
    const id = ++reqIdRef.current;
    setIsSolving(true);
    const input: CoilSolveInput = {
      plasmaBoundary: activePlasma.boundary,
      nfp: activePlasma.nfp,
      coilDistance,
      coilsPerHalfPeriod,
      lambda: Math.pow(10, log10Lambda),
      B0: activePlasma.B0,
      mpolPhi: potentialOrder,
      ntorPhi: potentialOrder,
      nSegments: 64,
    };
    workerRef.current.postMessage({ requestId: id, input });
  }, [activePlasma, coilDistance, coilsPerHalfPeriod, log10Lambda, potentialOrder]);

  const notifyCopy = (label: string, ok: boolean) => {
    setCopyStatus(ok ? `Copied ${label} to clipboard.` : `Clipboard copy unavailable for ${label}.`);
    setTimeout(() => setCopyStatus(null), 2600);
  };

  if (loadError) {
    return <div className="alert-banner">Could not load coil solver presets: {loadError}</div>;
  }

  const validResult = coilResult && coilResult.status === "ok" ? coilResult : null;
  const reductionFactor =
    validResult && validResult.coilBnOverB > 0
      ? validResult.baselineBnOverB / validResult.coilBnOverB
      : null;

  const bnOverlay = validResult
    ? {
        values: validResult.plasmaBnOverB,
        nTheta: validResult.plasmaGridNTheta,
        nPhiPerPeriod: validResult.plasmaGridNPhiPerPeriod,
        nfp: validResult.nfp,
      }
    : null;

  return (
    <div className="panel-split">
      <aside style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
        <div className="card">
          <strong style={{ fontSize: "0.95rem", display: "block", marginBottom: "0.45rem" }}>
            Target Plasma Surface
          </strong>
          <select
            className="select-sm"
            style={{ width: "100%", marginBottom: "0.55rem" }}
            value={sourceId}
            onChange={(e) => {
              const next = e.target.value;
              setSourceId(next);
              const hit = entries.find((item) => item.slug === next);
              if (hit && hit.nfp === 1 && coilsPerHalfPeriod < 6) {
                setCoilsPerHalfPeriod(7);
              } else if (hit && hit.nfp >= 3 && coilsPerHalfPeriod > 5) {
                setCoilsPerHalfPeriod(4);
              }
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

          <p style={{ margin: "0 0 0.75rem", fontSize: "0.78rem", color: "var(--ink-muted)" }}>
            Need a custom plasma? Shape one in the{" "}
            <a href={`${base}explore/`}>Live Near-Axis Builder</a> and click Design Modular Coils.
          </p>

          <strong style={{ fontSize: "0.9rem", display: "block", marginBottom: "0.5rem" }}>
            REGCOIL Winding-Surface Controls
          </strong>

          <div className="slider-row">
            <span>Distance (m)</span>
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
              {coilsPerHalfPeriod} ({activePlasma ? 2 * activePlasma.nfp * coilsPerHalfPeriod : 0} tot)
            </span>
          </div>

          <div className="slider-row">
            <span>log10(lambda)</span>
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
        </div>

        <div className="card">
          <strong style={{ fontSize: "0.9rem", display: "block", marginBottom: "0.5rem" }}>
            Coil and Script Exports
          </strong>
          <div className="btn-row" style={{ marginBottom: "0.45rem" }}>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              disabled={!validResult || !activePlasma}
              onClick={() => {
                if (!validResult || !activePlasma) return;
                triggerTextDownload(
                  `coils.${activePlasma.slug}`,
                  formatMakegridCoilsFile(validResult, activePlasma.slug),
                  "text/plain"
                );
              }}
            >
              Download coils.*
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!validResult || !activePlasma}
              onClick={async () => {
                if (!validResult || !activePlasma) return;
                notifyCopy(
                  `coils.${activePlasma.slug}`,
                  await copyTextToClipboard(formatMakegridCoilsFile(validResult, activePlasma.slug))
                );
              }}
            >
              Copy coils.*
            </button>
          </div>

          <div className="btn-row" style={{ marginBottom: "0.45rem" }}>
            <button
              type="button"
              className="btn btn-sm btn-accent"
              disabled={!validResult || !activePlasma}
              onClick={() => {
                if (!validResult || !activePlasma) return;
                triggerTextDownload(
                  `refine_essos_${activePlasma.slug}.py`,
                  buildEssosVmexCoilScript(activePlasma.name, activePlasma.slug, validResult),
                  "text/x-python"
                );
              }}
            >
              ESSOS + VMEX .py
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!validResult || !activePlasma}
              onClick={async () => {
                if (!validResult || !activePlasma) return;
                notifyCopy(
                  "ESSOS + VMEX script",
                  await copyTextToClipboard(
                    buildEssosVmexCoilScript(activePlasma.name, activePlasma.slug, validResult)
                  )
                );
              }}
            >
              Copy script
            </button>
          </div>

          <div className="btn-row">
            <button
              type="button"
              className="btn btn-sm"
              disabled={!activePlasma}
              onClick={() => {
                if (!activePlasma) return;
                triggerTextDownload(
                  `input.${activePlasma.slug}`,
                  formatVmecInputNamelist(activePlasma.boundary, activePlasma.nfp, activePlasma.name),
                  "text/plain"
                );
              }}
            >
              Download VMEC input.*
            </button>
          </div>

          {copyStatus && (
            <p style={{ margin: "0.45rem 0 0", fontSize: "0.78rem", color: "var(--ok)" }}>
              {copyStatus}
            </p>
          )}
        </div>

        {validResult && (
          <div className="card" style={{ fontSize: "0.8rem", color: "var(--ink-muted)" }}>
            <strong style={{ color: "var(--ink)", display: "block", marginBottom: "0.3rem" }}>
              Solver Diagnostics
            </strong>
            <div>
              Planar baseline &lt;|B.n|&gt;/&lt;|B|&gt;:{" "}
              <span className="mono">{(100 * validResult.baselineBnOverB).toFixed(2)}%</span>
            </div>
            <div>
              Continuous sheet &lt;|B.n|&gt;/&lt;|B|&gt;:{" "}
              <span className="mono">{(100 * validResult.sheetBnOverB).toFixed(2)}%</span>
            </div>
            <div>
              Discrete RMS B.n/&lt;|B|&gt;:{" "}
              <span className="mono">{(100 * validResult.coilBnOverBRms).toFixed(2)}%</span>
            </div>
            <div>
              Current per coil:{" "}
              <span className="mono">{(validResult.coilCurrentA / 1e6).toFixed(3)} MA</span>
            </div>
            <div>
              Mean coil perimeter:{" "}
              <span className="mono">{validResult.meanCoilLength.toFixed(2)} m</span>
            </div>
            <div>
              Min coil-coil spacing:{" "}
              <span className="mono">{validResult.minCoilCoilDistance.toFixed(3)} m</span>
            </div>
            {validResult.islandLoopCount > 0 && (
              <div style={{ color: "var(--warn)", marginTop: "0.25rem" }}>
                Note: {validResult.islandLoopCount} small island loop(s) omitted. Increase lambda for smoother contours.
              </div>
            )}
          </div>
        )}
      </aside>

      <div style={{ display: "flex", flexDirection: "column", gap: "1rem", minWidth: 0 }}>
        {coilResult && coilResult.status === "infeasible" && (
          <div className="alert-banner">
            Coil solve failed: {coilResult.reason}
          </div>
        )}

        {validResult && (
          <div
            className="grid-4"
            style={{ opacity: isSolving ? 0.65 : 1, transition: "opacity 120ms ease" }}
          >
            <div className="stat-card">
              <div className="stat-label">Discrete &lt;|B.n|&gt; / &lt;|B|&gt;</div>
              <div className="stat-value">{(100 * validResult.coilBnOverB).toFixed(2)}%</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Reduction vs Planar</div>
              <div className="stat-value">
                {reductionFactor ? `${reductionFactor.toFixed(1)}x` : "n/a"}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Min Coil-Plasma Gap</div>
              <div className="stat-value">{validResult.minCoilPlasmaDistance.toFixed(3)} m</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Browser Solve Time</div>
              <div className="stat-value">{validResult.runtimeMs.toFixed(0)} ms</div>
            </div>
          </div>
        )}

        <div
          className="card"
          style={{ opacity: isSolving && validResult ? 0.7 : 1, transition: "opacity 120ms ease" }}
        >
          <FluxSurface3D
            mesh={plasmaMesh}
            height={470}
            title={
              activePlasma
                ? `${activePlasma.name} — ${validResult ? `${validResult.totalCoils} Modular Coils` : "Computing Coils..."}`
                : "Modular Coil Set"
            }
            coils={validResult?.coils ?? null}
            windingBoundary={validResult?.windingBoundary ?? null}
            windingNfp={activePlasma?.nfp ?? 2}
            bnOverlay={bnOverlay}
          />
        </div>

        <p style={{ margin: 0, fontSize: "0.78rem", color: "var(--ink-muted)" }}>
          Regularized current-potential solver (Landreman 2017) minimizing surface-integrated (B.n)^2 + lambda |K|^2 via dense Cholesky in a client-side Web Worker, with Marching Squares closed filament extraction and discrete Biot-Savart verification.
        </p>
      </div>
    </div>
  );
}
