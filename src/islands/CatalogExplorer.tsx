import { useEffect, useMemo, useRef, useState } from "react";
import {
  fetchCatalogMeta,
  fetchDecodedColumn,
  fetchFullRowById,
  fetchPreviewData,
  joinBase,
  TIER1_COLUMNS,
  type CatalogMeta,
  type CatalogRow,
} from "../lib/binaryCatalog";
import type { IotaMode, NumericRange } from "../lib/catalogFilterKernel";
import {
  buildEssosPythonScript,
  buildNearaxPythonScript,
  buildVmexInputFile,
  rowsToCsv,
  triggerTextDownload,
} from "../lib/exportFormats";
import type { FluxSurfaceMesh, FourierBoundary } from "../lib/nearAxisMath";
import FluxSurface3D from "./FluxSurface3D";
import MagneticTwistCompare from "./MagneticTwistCompare";
import ParetoScatter, { type ScatterBuffers } from "./ParetoScatter";

interface CatalogExplorerProps {
  baseUrl: string;
}

interface CuratedBenchmark {
  slug: string;
  name: string;
  family: string;
  method_badge: string;
  provenance: string;
  license: string;
  nfp: number;
  rc: number[];
  zs: number[];
  etabar: number;
  B2c: number;
  p2: number;
  summary: string;
}

const AXIS_OPTIONS = [
  { key: "beta", label: "beta" },
  { key: "iota", label: "iota" },
  { key: "r_singularity", label: "r_singularity (m)" },
  { key: "max_elongation", label: "max_elongation" },
  { key: "B20_variation", label: "B20_variation" },
  { key: "DMerc_times_r2", label: "DMerc_times_r2" },
  { key: "min_L_grad_B", label: "min_L_grad_B (m)" },
];

const TIER2_FILTERS = ["rc1", "rc2", "zs1", "zs2", "etabar", "B2c"] as const;

export default function CatalogExplorer({ baseUrl }: CatalogExplorerProps) {
  const [activeTab, setActiveTab] = useState<"xgstels" | "curated">("xgstels");
  const [meta, setMeta] = useState<CatalogMeta | null>(null);
  const [loadPhase, setLoadPhase] = useState<"loading" | "preview" | "full" | "error">("loading");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [curated, setCurated] = useState<CuratedBenchmark[]>([]);
  const [curatedPolicy, setCuratedPolicy] = useState<string>("");

  // Filter state
  const [nfps, setNfps] = useState<number[]>([1, 2, 3, 4, 5, 6]);
  const [iotaMode, setIotaMode] = useState<IotaMode>("abs");
  const [idLookup, setIdLookup] = useState<string>("");
  const [ranges, setRanges] = useState<Record<string, NumericRange>>({});
  const [showTier2, setShowTier2] = useState(false);
  const [loadedTier2Cols, setLoadedTier2Cols] = useState<Record<string, boolean>>({});
  const [sortBy, setSortBy] = useState<string>("id");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("asc");
  const [page, setPage] = useState(0);
  const pageSize = 25;

  // Scatter state
  const [xAxis, setXAxis] = useState("beta");
  const [yAxis, setYAxis] = useState("iota");
  const [colorAxis, setColorAxis] = useState("nfp");
  const [logX, setLogX] = useState(true);
  const [logY, setLogY] = useState(false);
  const [showPareto, setShowPareto] = useState(false);
  const [facetByNfp, setFacetByNfp] = useState(false);

  // Results from filter worker
  const [totalMatched, setTotalMatched] = useState(0);
  const [nfpCounts, setNfpCounts] = useState<Record<number, number>>({ 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0 });
  const [pageRows, setPageRows] = useState<CatalogRow[]>([]);
  const [scatterData, setScatterData] = useState<ScatterBuffers | null>(null);
  const [filterMs, setFilterMs] = useState<number>(0);

  // Selected row, quick 3D inspect, and compare tray
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [selectedFullRow, setSelectedFullRow] = useState<CatalogRow | null>(null);
  const [quickMesh, setQuickMesh] = useState<FluxSurfaceMesh | null>(null);
  const [quickFourier, setQuickFourier] = useState<FourierBoundary | null>(null);
  const [quickError, setQuickError] = useState<string | null>(null);
  const [pinnedRows, setPinnedRows] = useState<CatalogRow[]>([]);

  const filterWorkerRef = useRef<Worker | null>(null);
  const physicsWorkerRef = useRef<Worker | null>(null);
  const reqIdRef = useRef(0);
  const physReqRef = useRef(0);

  // Initialize workers and stream preview -> full Tier 1 binary columns.
  useEffect(() => {
    let cancelled = false;
    const fw = new Worker(new URL("../workers/catalogFilter.worker.ts", import.meta.url), {
      type: "module",
    });
    const pw = new Worker(new URL("../workers/nearAxisPhysics.worker.ts", import.meta.url), {
      type: "module",
    });
    filterWorkerRef.current = fw;
    physicsWorkerRef.current = pw;

    fw.onmessage = (ev: MessageEvent) => {
      const msg = ev.data;
      if (msg.type === "filtered" && msg.requestId === reqIdRef.current) {
        setTotalMatched(msg.totalMatched);
        setNfpCounts(msg.nfpCounts);
        setPageRows(msg.pageRows);
        setFilterMs(msg.elapsedMs);
        setScatterData({
          x: msg.scatterX,
          y: msg.scatterY,
          c: msg.scatterC,
          nfp: msg.scatterNfp,
          ids: msg.scatterIds,
          paretoX: msg.paretoX,
          paretoY: msg.paretoY,
        });
      }
    };

    pw.onmessage = (ev: MessageEvent) => {
      const msg = ev.data;
      if (msg.requestId !== physReqRef.current) return;
      if (msg.status === "ok") {
        setQuickMesh(msg.mesh);
        setQuickFourier(msg.fourier);
        setQuickError(null);
      } else {
        setQuickMesh(null);
        setQuickError(msg.reason || "Near-axis surface evaluation failed");
      }
    };

    async function boot() {
      try {
        const m = await fetchCatalogMeta(baseUrl);
        if (cancelled) return;
        setMeta(m);

        // Step 1: Instant preview (< 200 KB gzipped)
        const preview = await fetchPreviewData(baseUrl, m);
        if (cancelled) return;
        const pCount = preview.sample_rows;
        const previewCols: Record<string, Float32Array> = {};
        for (const col of TIER1_COLUMNS) {
          if (col === "nfp") continue;
          previewCols[col] = Float32Array.from(preview.columns[col]);
        }
        fw.postMessage({
          type: "init",
          rowCount: pCount,
          ids: Int32Array.from(preview.columns.id),
          nfp: Uint8Array.from(preview.columns.nfp),
          columns: previewCols,
        });
        setLoadPhase("preview");

        // Load curated manifest in parallel
        fetch(joinBase(baseUrl, "data/curated-v1/manifest.json"))
          .then((r) => (r.ok ? r.json() : null))
          .then((pack) => {
            if (!cancelled && pack) {
              setCurated(pack.benchmarks ?? []);
              setCuratedPolicy(pack.license_policy ?? "");
            }
          })
          .catch(() => {});

        // Step 2: Background progressive load of all 245,028 rows (Tier 1 binary columns)
        const decoded = await Promise.all(
          TIER1_COLUMNS.map(async (col) => [col, await fetchDecodedColumn(baseUrl, m, col)] as const)
        );
        if (cancelled) return;

        let nfpArr: Uint8Array | null = null;
        const fullCols: Record<string, Float32Array> = {};
        for (const [col, arr] of decoded) {
          if (col === "nfp") nfpArr = arr as Uint8Array;
          else fullCols[col] = arr as Float32Array;
        }
        if (nfpArr) {
          fw.postMessage({
            type: "init",
            rowCount: m.row_count,
            nfp: nfpArr,
            columns: fullCols,
          });
          setLoadPhase("full");
        }
      } catch (err) {
        if (!cancelled) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
          setLoadPhase("error");
        }
      }
    }

    boot();

    return () => {
      cancelled = true;
      fw.terminate();
      pw.terminate();
    };
  }, [baseUrl]);

  // Trigger filter worker whenever query or load phase changes.
  useEffect(() => {
    if (loadPhase !== "preview" && loadPhase !== "full") return;
    const fw = filterWorkerRef.current;
    if (!fw) return;

    const idNum = idLookup.trim() === "" ? null : Number(idLookup.trim());
    const idExact = idNum !== null && Number.isInteger(idNum) && idNum > 0 ? idNum : null;

    const reqId = ++reqIdRef.current;
    fw.postMessage({
      type: "filter",
      requestId: reqId,
      query: {
        nfps,
        iotaMode,
        idExact,
        ranges,
        sortBy,
        sortDir,
      },
      xAxis,
      yAxis,
      colorAxis,
      showPareto,
      paretoMaxX: true,
      paretoMaxY: true,
      page,
      pageSize,
    });
  }, [
    loadPhase,
    nfps,
    iotaMode,
    idLookup,
    ranges,
    sortBy,
    sortDir,
    xAxis,
    yAxis,
    colorAxis,
    showPareto,
    page,
    loadedTier2Cols,
  ]);

  // Lazy-fetch Tier 2 axis columns only when user expands the Axis Shape drawer.
  useEffect(() => {
    if (!showTier2 || !meta || loadPhase !== "full") return;
    let cancelled = false;
    (async () => {
      for (const col of TIER2_FILTERS) {
        if (loadedTier2Cols[col]) continue;
        const arr = (await fetchDecodedColumn(baseUrl, meta, col)) as Float32Array;
        if (cancelled) return;
        filterWorkerRef.current?.postMessage({ type: "add_column", name: col, data: arr });
        setLoadedTier2Cols((prev) => ({ ...prev, [col]: true }));
      }
    })().catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [showTier2, meta, loadPhase, baseUrl, loadedTier2Cols]);

  // Load full row and render 3D quick-inspect when selectedId changes.
  useEffect(() => {
    if (!selectedId || !meta) return;
    let cancelled = false;
    setQuickMesh(null);
    setQuickFourier(null);
    setQuickError(null);
    fetchFullRowById(baseUrl, meta, selectedId)
      .then((row) => {
        if (cancelled) return;
        setSelectedFullRow(row);
        const reqId = ++physReqRef.current;
        physicsWorkerRef.current?.postMessage({
          requestId: reqId,
          input: {
            rc: [1.0, row.rc1 ?? 0, row.rc2 ?? 0, row.rc3 ?? 0],
            zs: [0.0, row.zs1 ?? 0, row.zs2 ?? 0, row.zs3 ?? 0],
            nfp: row.nfp,
            etabar: row.etabar ?? 1.0,
            B2c: row.B2c ?? 0.0,
            p2: row.p2 ?? 0.0,
            order: "r2",
            nphi: 71,
          },
          includeFourier: true,
        });
      })
      .catch((err) => {
        if (!cancelled) setQuickError(String(err));
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId, meta, baseUrl]);

  const toggleNfp = (k: number) => {
    setPage(0);
    setNfps((prev) => (prev.includes(k) ? prev.filter((x) => x !== k) : [...prev, k].sort()));
  };

  const setRangeBound = (key: string, bound: "min" | "max", val: string) => {
    setPage(0);
    setRanges((prev) => {
      const next = { ...prev };
      const cur = { ...(next[key] ?? {}) };
      if (val.trim() === "") {
        delete cur[bound];
      } else {
        const num = Number(val);
        if (Number.isFinite(num)) cur[bound] = num;
      }
      if (cur.min === undefined && cur.max === undefined) delete next[key];
      else next[key] = cur;
      return next;
    });
  };

  const resetFilters = () => {
    setNfps([1, 2, 3, 4, 5, 6]);
    setIotaMode("abs");
    setIdLookup("");
    setRanges({});
    setPage(0);
  };

  const pinRow = (row: CatalogRow) => {
    setPinnedRows((prev) => {
      if (prev.some((r) => r.id === row.id)) return prev.filter((r) => r.id !== row.id);
      if (prev.length >= 4) return [...prev.slice(1), row];
      return [...prev, row];
    });
  };

  const totalPages = Math.max(1, Math.ceil(totalMatched / pageSize));
  const xLabel = useMemo(
    () => (xAxis === "iota" && iotaMode === "abs" ? "|iota|" : xAxis),
    [xAxis, iotaMode]
  );
  const yLabel = useMemo(
    () => (yAxis === "iota" && iotaMode === "abs" ? "|iota|" : yAxis),
    [yAxis, iotaMode]
  );

  return (
    <div>
      <MagneticTwistCompare />

      <div className="tabs-bar">
        <button
          type="button"
          className={`btn btn-sm ${activeTab === "xgstels" ? "btn-active" : ""}`}
          onClick={() => setActiveTab("xgstels")}
        >
          XGStels Near-Axis QS Catalog (245,028)
        </button>
        <button
          type="button"
          className={`btn btn-sm ${activeTab === "curated" ? "btn-active" : ""}`}
          onClick={() => setActiveTab("curated")}
        >
          Curated Reference Benchmarks ({curated.length})
        </button>

        <div style={{ marginLeft: "auto", display: "flex", gap: "0.45rem", alignItems: "center", flexWrap: "wrap" }}>
          {loadPhase === "loading" && <span className="badge">Loading preview...</span>}
          {loadPhase === "preview" && (
            <span className="badge badge-warn">
              Preview sample (6,164 of 245,028) streaming full catalog...
            </span>
          )}
          {loadPhase === "full" && (
            <span className="badge badge-ok">
              Full catalog active: 245,028 rows ({filterMs.toFixed(1)} ms scan)
            </span>
          )}
          {loadPhase === "error" && <span className="badge badge-bad">Error: {errorMsg}</span>}
        </div>
      </div>

      {activeTab === "curated" ? (
        <div>
          <p style={{ color: "var(--ink-muted)", fontSize: "0.9rem", marginTop: 0 }}>
            {curatedPolicy}
          </p>
          <div className="grid-2">
            {curated.map((b) => {
              const exploreHref = `${joinBase(baseUrl, "explore/")}?preset=${encodeURIComponent(b.slug)}`;
              return (
                <div key={b.slug} className="card">
                  <div style={{ display: "flex", justifyContent: "space-between", gap: "0.5rem", flexWrap: "wrap" }}>
                    <h3 style={{ margin: 0 }}>{b.name}</h3>
                    <span className="badge badge-accent">{b.method_badge}</span>
                  </div>
                  <p style={{ fontSize: "0.86rem", color: "var(--ink-muted)", margin: "0.4rem 0" }}>
                    {b.family} / nfp = {b.nfp} / etabar = {b.etabar}
                  </p>
                  <p style={{ fontSize: "0.9rem" }}>{b.summary}</p>
                  <div style={{ fontSize: "0.78rem", color: "var(--ink-muted)", marginBottom: "0.7rem" }}>
                    <div>Provenance: {b.provenance}</div>
                    <div>License: {b.license}</div>
                  </div>
                  <a className="btn btn-sm btn-primary" href={exploreHref}>
                    Open in Builder &amp; Poincare Lab
                  </a>
                </div>
              );
            })}
          </div>
        </div>
      ) : (
        <div className="panel-split">
          {/* Left Filter Rail */}
          <aside className="card" aria-label="Catalog filters">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.65rem" }}>
              <strong>Filters</strong>
              <button type="button" className="btn btn-sm" onClick={resetFilters}>
                Reset
              </button>
            </div>

            <div style={{ marginBottom: "0.85rem" }}>
              <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: "0.35rem" }}>
                Field Periods (nfp = 1..6)
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "0.35rem" }}>
                {[1, 2, 3, 4, 5, 6].map((k) => {
                  const active = nfps.includes(k);
                  return (
                    <button
                      key={k}
                      type="button"
                      className={`btn btn-sm ${active ? "btn-active" : ""}`}
                      onClick={() => toggleNfp(k)}
                      style={{ flexDirection: "column", gap: "0.05rem", padding: "0.3rem" }}
                    >
                      <span>nfp {k}</span>
                      <span className="mono" style={{ fontSize: "0.7rem", opacity: 0.85 }}>
                        {(nfpCounts[k] ?? 0).toLocaleString()}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div style={{ marginBottom: "0.85rem" }}>
              <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: "0.35rem" }}>
                Rotational Transform Mode
              </div>
              <div className="btn-row">
                <button
                  type="button"
                  className={`btn btn-sm ${iotaMode === "abs" ? "btn-active" : ""}`}
                  onClick={() => {
                    setIotaMode("abs");
                    setPage(0);
                  }}
                >
                  |iota| magnitude
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${iotaMode === "signed" ? "btn-active" : ""}`}
                  onClick={() => {
                    setIotaMode("signed");
                    setPage(0);
                  }}
                >
                  signed iota
                </button>
              </div>
            </div>

            <div style={{ marginBottom: "0.85rem" }}>
              <label htmlFor="id-lookup" style={{ fontSize: "0.8rem", fontWeight: 600, display: "block", marginBottom: "0.25rem" }}>
                Exact Config ID (1..245028)
              </label>
              <input
                id="id-lookup"
                className="input-sm"
                type="number"
                min={1}
                max={245028}
                placeholder="e.g. 12345"
                value={idLookup}
                onChange={(e) => {
                  setIdLookup(e.target.value);
                  setPage(0);
                }}
              />
            </div>

            <div>
              <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: "0.35rem" }}>
                Physics &amp; Stability Ranges (Tier 1)
              </div>
              {AXIS_OPTIONS.map((opt) => {
                const label = opt.key === "iota" ? (iotaMode === "abs" ? "|iota|" : "signed iota") : opt.label;
                return (
                  <div key={opt.key} style={{ marginBottom: "0.55rem" }}>
                    <div style={{ fontSize: "0.78rem", color: "var(--ink-muted)", marginBottom: "0.2rem" }}>
                      {label}
                    </div>
                    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.35rem" }}>
                      <input
                        className="input-sm"
                        type="number"
                        step="any"
                        placeholder="min"
                        aria-label={`${label} min`}
                        value={ranges[opt.key]?.min ?? ""}
                        onChange={(e) => setRangeBound(opt.key, "min", e.target.value)}
                      />
                      <input
                        className="input-sm"
                        type="number"
                        step="any"
                        placeholder="max"
                        aria-label={`${label} max`}
                        value={ranges[opt.key]?.max ?? ""}
                        onChange={(e) => setRangeBound(opt.key, "max", e.target.value)}
                      />
                    </div>
                  </div>
                );
              })}
            </div>

            <div style={{ borderTop: "1px solid var(--border-soft)", paddingTop: "0.65rem", marginTop: "0.65rem" }}>
              <button
                type="button"
                className="btn btn-sm"
                style={{ width: "100%" }}
                onClick={() => setShowTier2((v) => !v)}
              >
                {showTier2 ? "Hide Axis Shape Filters (Tier 2)" : "Axis Shape Filters (Tier 2 lazy load)"}
              </button>
              {showTier2 && (
                <div style={{ marginTop: "0.6rem" }}>
                  {TIER2_FILTERS.map((col) => (
                    <div key={col} style={{ marginBottom: "0.45rem" }}>
                      <div style={{ fontSize: "0.78rem", color: "var(--ink-muted)", marginBottom: "0.15rem" }}>
                        {col} {loadedTier2Cols[col] ? "" : "(loading...)"}
                      </div>
                      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.35rem" }}>
                        <input
                          className="input-sm"
                          type="number"
                          step="any"
                          placeholder="min"
                          aria-label={`${col} min`}
                          value={ranges[col]?.min ?? ""}
                          onChange={(e) => setRangeBound(col, "min", e.target.value)}
                        />
                        <input
                          className="input-sm"
                          type="number"
                          step="any"
                          placeholder="max"
                          aria-label={`${col} max`}
                          value={ranges[col]?.max ?? ""}
                          onChange={(e) => setRangeBound(col, "max", e.target.value)}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </aside>

          {/* Main Workspace */}
          <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
            {/* Scatter Card */}
            <section className="card">
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  flexWrap: "wrap",
                  gap: "0.5rem",
                  marginBottom: "0.65rem",
                }}
              >
                <div>
                  <strong>2D Pareto Scatter</strong>
                  <span className="mono" style={{ fontSize: "0.82rem", color: "var(--ink-muted)", marginLeft: "0.6rem" }}>
                    {totalMatched.toLocaleString()} matches
                  </span>
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem", alignItems: "center" }}>
                  <label style={{ fontSize: "0.78rem" }}>
                    X:{" "}
                    <select className="select-sm" value={xAxis} onChange={(e) => setXAxis(e.target.value)}>
                      {AXIS_OPTIONS.map((o) => (
                        <option key={o.key} value={o.key}>
                          {o.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label style={{ fontSize: "0.78rem" }}>
                    Y:{" "}
                    <select className="select-sm" value={yAxis} onChange={(e) => setYAxis(e.target.value)}>
                      {AXIS_OPTIONS.map((o) => (
                        <option key={o.key} value={o.key}>
                          {o.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label style={{ fontSize: "0.78rem" }}>
                    Color:{" "}
                    <select className="select-sm" value={colorAxis} onChange={(e) => setColorAxis(e.target.value)}>
                      <option value="nfp">nfp</option>
                      {AXIS_OPTIONS.map((o) => (
                        <option key={o.key} value={o.key}>
                          {o.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <button type="button" className={`btn btn-sm ${logX ? "btn-active" : ""}`} onClick={() => setLogX((v) => !v)}>
                    Log X
                  </button>
                  <button type="button" className={`btn btn-sm ${logY ? "btn-active" : ""}`} onClick={() => setLogY((v) => !v)}>
                    Log Y
                  </button>
                  <button
                    type="button"
                    className={`btn btn-sm ${showPareto ? "btn-active" : ""}`}
                    onClick={() => setShowPareto((v) => !v)}
                  >
                    Pareto
                  </button>
                  <button
                    type="button"
                    className={`btn btn-sm ${facetByNfp ? "btn-active" : ""}`}
                    onClick={() => setFacetByNfp((v) => !v)}
                  >
                    Facet nfp 1..6
                  </button>
                </div>
              </div>

              <ParetoScatter
                data={scatterData}
                xLabel={xLabel}
                yLabel={yLabel}
                colorAxis={colorAxis}
                logX={logX}
                logY={logY}
                facetByNfp={facetByNfp}
                selectedId={selectedId}
                onSelectId={(id) => setSelectedId(id)}
              />
              <div style={{ fontSize: "0.78rem", color: "var(--ink-muted)", marginTop: "0.35rem" }}>
                Click any point in the scatter plot or any table row below to inspect its 3D near-axis flux surface and export solver inputs.
              </div>
            </section>

            {/* Quick 3D Inspector */}
            {selectedId !== null && (
              <section className="card">
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    flexWrap: "wrap",
                    gap: "0.5rem",
                    marginBottom: "0.7rem",
                  }}
                >
                  <div>
                    <strong>Quick 3D Inspector: Configuration #{selectedId}</strong>
                    {selectedFullRow && (
                      <span className="mono" style={{ fontSize: "0.82rem", color: "var(--ink-muted)", marginLeft: "0.6rem" }}>
                        nfp={selectedFullRow.nfp}, iota={selectedFullRow.iota.toFixed(4)}, beta={selectedFullRow.beta.toExponential(2)}
                      </span>
                    )}
                  </div>
                  <div className="btn-row">
                    <a
                      className="btn btn-sm btn-primary"
                      href={`${joinBase(baseUrl, "config/")}?catalog=xg&v=1&id=${selectedId}`}
                    >
                      Full Diagnostics Page
                    </a>
                    <a
                      className="btn btn-sm btn-accent"
                      href={`${joinBase(baseUrl, "explore/")}?id=${selectedId}`}
                    >
                      Open in Builder
                    </a>
                    {selectedFullRow && (
                      <>
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() =>
                            triggerTextDownload(
                              `nearax_xg_${selectedFullRow.id}.py`,
                              buildNearaxPythonScript(selectedFullRow),
                              "text/x-python"
                            )
                          }
                        >
                          NEARAX .py
                        </button>
                        {quickFourier && (
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() =>
                              triggerTextDownload(
                                `input.xg_${selectedFullRow.id}`,
                                buildVmexInputFile(selectedFullRow, quickFourier),
                                "text/plain"
                              )
                            }
                          >
                            VMEX input
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() =>
                            triggerTextDownload(
                              `essos_xg_${selectedFullRow.id}.py`,
                              buildEssosPythonScript(selectedFullRow),
                              "text/x-python"
                            )
                          }
                        >
                          ESSOS .py
                        </button>
                      </>
                    )}
                    <button type="button" className="btn btn-sm" onClick={() => setSelectedId(null)}>
                      Close
                    </button>
                  </div>
                </div>

                {quickError ? (
                  <div className="alert-banner">{quickError}</div>
                ) : (
                  <FluxSurface3D
                    mesh={quickMesh}
                    height={300}
                    title={`XGStels #${selectedId} 3D Flux Surface`}
                  />
                )}
              </section>
            )}

            {/* Compare Tray */}
            {pinnedRows.length > 0 && (
              <section className="card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.5rem" }}>
                  <strong>Compare Tray ({pinnedRows.length} / 4 pinned)</strong>
                  <div className="btn-row">
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() =>
                        triggerTextDownload("xgstels_pinned.csv", rowsToCsv(pinnedRows), "text/csv")
                      }
                    >
                      Export Pinned CSV
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() =>
                        triggerTextDownload(
                          "xgstels_pinned.json",
                          JSON.stringify(pinnedRows, null, 2),
                          "application/json"
                        )
                      }
                    >
                      Export Pinned JSON
                    </button>
                    <button type="button" className="btn btn-sm" onClick={() => setPinnedRows([])}>
                      Clear
                    </button>
                  </div>
                </div>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>ID</th>
                        <th>nfp</th>
                        <th>iota</th>
                        <th>beta</th>
                        <th>r_sing</th>
                        <th>max_elong</th>
                        <th>B20_var</th>
                        <th>min_L_grad_B</th>
                        <th>Actions</th>
                      </tr>
                    </thead>
                    <tbody>
                      {pinnedRows.map((r) => (
                        <tr key={r.id}>
                          <td className="mono">#{r.id}</td>
                          <td className="mono">{r.nfp}</td>
                          <td className="mono">{r.iota.toFixed(4)}</td>
                          <td className="mono">{r.beta.toExponential(2)}</td>
                          <td className="mono">{r.r_singularity.toFixed(4)}</td>
                          <td className="mono">{r.max_elongation.toFixed(3)}</td>
                          <td className="mono">{r.B20_variation.toFixed(3)}</td>
                          <td className="mono">{r.min_L_grad_B.toFixed(4)}</td>
                          <td>
                            <button type="button" className="btn btn-sm" onClick={() => setSelectedId(r.id)}>
                              3D
                            </button>{" "}
                            <button type="button" className="btn btn-sm" onClick={() => pinRow(r)}>
                              Unpin
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}

            {/* Results Table */}
            <section className="card">
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  flexWrap: "wrap",
                  gap: "0.5rem",
                  marginBottom: "0.6rem",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
                  <strong>Configurations Table</strong>
                  <label style={{ fontSize: "0.8rem" }}>
                    Sort:{" "}
                    <select
                      className="select-sm"
                      value={sortBy}
                      onChange={(e) => {
                        setSortBy(e.target.value);
                        setPage(0);
                      }}
                    >
                      <option value="id">ID</option>
                      <option value="nfp">nfp</option>
                      {AXIS_OPTIONS.map((o) => (
                        <option key={o.key} value={o.key}>
                          {o.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setSortDir((d) => (d === "asc" ? "desc" : "asc"))}
                  >
                    {sortDir === "asc" ? "Asc" : "Desc"}
                  </button>
                </div>

                <div className="btn-row">
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={pageRows.length === 0}
                    onClick={() =>
                      triggerTextDownload(`xgstels_page_${page + 1}.csv`, rowsToCsv(pageRows), "text/csv")
                    }
                  >
                    Export Page CSV
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={page === 0}
                    onClick={() => setPage((p) => Math.max(0, p - 1))}
                  >
                    Prev
                  </button>
                  <span className="mono" style={{ fontSize: "0.82rem", alignSelf: "center" }}>
                    Page {page + 1} / {totalPages.toLocaleString()}
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={page + 1 >= totalPages}
                    onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                  >
                    Next
                  </button>
                </div>
              </div>

              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>nfp</th>
                      <th>iota (signed)</th>
                      <th>beta</th>
                      <th>r_sing (m)</th>
                      <th>max_elong</th>
                      <th>B20_var</th>
                      <th>DMerc*r^2</th>
                      <th>min_L_grad_B</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {pageRows.map((row) => {
                      const isPinned = pinnedRows.some((p) => p.id === row.id);
                      return (
                        <tr
                          key={row.id}
                          className={selectedId === row.id ? "selected" : ""}
                          onClick={() => setSelectedId(row.id)}
                          style={{ cursor: "pointer" }}
                        >
                          <td className="mono">
                            <a
                              href={`${joinBase(baseUrl, "config/")}?catalog=xg&v=1&id=${row.id}`}
                              onClick={(e) => e.stopPropagation()}
                            >
                              #{row.id}
                            </a>
                          </td>
                          <td className="mono">{row.nfp}</td>
                          <td className="mono">{row.iota.toFixed(4)}</td>
                          <td className="mono">{row.beta.toExponential(2)}</td>
                          <td className="mono">{row.r_singularity.toFixed(4)}</td>
                          <td className="mono">{row.max_elongation.toFixed(3)}</td>
                          <td className="mono">{row.B20_variation.toFixed(3)}</td>
                          <td className="mono">{row.DMerc_times_r2.toExponential(2)}</td>
                          <td className="mono">{row.min_L_grad_B.toFixed(4)}</td>
                          <td onClick={(e) => e.stopPropagation()}>
                            <button type="button" className="btn btn-sm" onClick={() => setSelectedId(row.id)}>
                              3D
                            </button>{" "}
                            <button
                              type="button"
                              className={`btn btn-sm ${isPinned ? "btn-active" : ""}`}
                              onClick={() => pinRow(row)}
                            >
                              {isPinned ? "Pinned" : "Compare"}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                    {pageRows.length === 0 && (
                      <tr>
                        <td colSpan={10} style={{ textAlign: "center", padding: "1.25rem", color: "var(--ink-muted)" }}>
                          No configurations match these filter bounds.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        </div>
      )}
    </div>
  );
}
