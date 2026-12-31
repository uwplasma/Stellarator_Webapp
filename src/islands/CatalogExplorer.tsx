import { plainName } from "../lib/resultText";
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
  buildNearaxPythonScript,
  rowToJson,
  rowsToCsv,
  triggerTextDownload,
} from "../lib/exportFormats";
import type { FluxSurfaceMesh } from "../lib/nearAxisMath";
import FluxSurface3D from "./FluxSurface3D";
import VmexDesigns from "./VmexDesigns";
import MagneticTwistCompare from "./MagneticTwistCompare";
import ParetoScatter, { type ScatterBuffers } from "./ParetoScatter";

interface CatalogExplorerProps {
  baseUrl: string;
}

interface StarterExample {
  slug: string;
  xgstels_id?: number;
  name: string;
  family: string;
  method_badge: string;
  provenance: string;
  nfp: number;
  rc: number[];
  zs: number[];
  etabar: number;
  B2c: number;
  p2: number;
  opening_radius?: number;
  summary: string;
}

const AXIS_OPTIONS = [
  { key: "beta", label: "beta", defaultMax: true },
  { key: "iota", label: "iota", defaultMax: true },
  { key: "r_singularity", label: plainName("r_singularity"), defaultMax: true },
  { key: "max_elongation", label: plainName("max_elongation"), defaultMax: false },
  { key: "B20_variation", label: plainName("B20_variation"), defaultMax: false },
  { key: "DMerc_times_r2", label: plainName("DMerc_times_r2"), defaultMax: true },
  { key: "min_L_grad_B", label: plainName("min_L_grad_B"), defaultMax: true },
];

const DEFAULT_PARETO_MAX: Record<string, boolean> = Object.fromEntries(
  AXIS_OPTIONS.map((o) => [o.key, o.defaultMax])
);

const SHAPE_FILTERS = ["rc1", "rc2", "zs1", "zs2", "etabar", "B2c"] as const;

export default function CatalogExplorer({ baseUrl }: CatalogExplorerProps) {
  const [activeTab, setActiveTab] = useState<"xgstels" | "examples" | "vmex">("xgstels");

  // ?show=vmex opens the VMEX equilibria directly, so they can be linked to.
  useEffect(() => {
    if (new URLSearchParams(window.location.search).get("show") === "vmex") setActiveTab("vmex");
  }, []);
  const [meta, setMeta] = useState<CatalogMeta | null>(null);
  const [loadPhase, setLoadPhase] = useState<"loading" | "preview" | "full" | "error">("loading");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [examples, setExamples] = useState<StarterExample[]>([]);
  const [examplesPolicy, setExamplesPolicy] = useState<string>("");

  // Filter state
  const [nfps, setNfps] = useState<number[]>([1, 2, 3, 4, 5, 6]);
  const [iotaMode, setIotaMode] = useState<IotaMode>("abs");
  const [idLookup, setIdLookup] = useState<string>("");
  const [ranges, setRanges] = useState<Record<string, NumericRange>>({});
  const [showShapeFilters, setShowShapeFilters] = useState(false);
  const [loadedShapeCols, setLoadedShapeCols] = useState<Record<string, boolean>>({});
  const [sortBy, setSortBy] = useState<string>("id");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("asc");
  const [page, setPage] = useState(0);
  const pageSize = 25;

  // Scatter and Pareto state
  const [xAxis, setXAxis] = useState("beta");
  const [yAxis, setYAxis] = useState("iota");
  const [colorAxis, setColorAxis] = useState("nfp");
  const [logX, setLogX] = useState(true);
  const [logY, setLogY] = useState(false);
  const [showPareto, setShowPareto] = useState(false);
  const [paretoMaxX, setParetoMaxX] = useState<boolean>(DEFAULT_PARETO_MAX["beta"]);
  const [paretoMaxY, setParetoMaxY] = useState<boolean>(DEFAULT_PARETO_MAX["iota"]);
  const [facetByNfp, setFacetByNfp] = useState(false);

  // Results from filter worker
  const [totalMatched, setTotalMatched] = useState(0);
  const [nfpCounts, setNfpCounts] = useState<Record<number, number>>({ 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0 });
  const [pageRows, setPageRows] = useState<CatalogRow[]>([]);
  const [scatterData, setScatterData] = useState<ScatterBuffers | null>(null);

  // Selected row, quick 3D inspect, and compare tray
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [selectedFullRow, setSelectedFullRow] = useState<CatalogRow | null>(null);
  const [quickMesh, setQuickMesh] = useState<FluxSurfaceMesh | null>(null);
  const [quickError, setQuickError] = useState<string | null>(null);
  const [pinnedRows, setPinnedRows] = useState<CatalogRow[]>([]);

  const filterWorkerRef = useRef<Worker | null>(null);
  const physicsWorkerRef = useRef<Worker | null>(null);
  const reqIdRef = useRef(0);
  const physReqRef = useRef(0);
  const viewerRef = useRef<HTMLElement | null>(null);
  const [viewerRequest, setViewerRequest] = useState(0);

  useEffect(() => {
    if (viewerRequest) viewerRef.current?.scrollIntoView({ block: "start" });
  }, [viewerRequest]);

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
        setQuickError(null);
      } else {
        setQuickError(msg.reason || "Near-axis solve failed");
      }
    };

    fetch(joinBase(baseUrl, "data/curated-v1/manifest.json"))
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!cancelled && data) {
          setExamples(data.benchmarks || []);
          setExamplesPolicy(data.license_policy || "");
        }
      })
      .catch(() => {});

    async function boot() {
      try {
        const m = await fetchCatalogMeta(baseUrl);
        if (cancelled) return;
        setMeta(m);

        const prev = await fetchPreviewData(baseUrl, m);
        if (cancelled) return;
        const nPrev = prev.sample_rows;
        const prevCols: Record<string, Float32Array> = {
          iota: Float32Array.from(prev.columns.iota),
          beta: Float32Array.from(prev.columns.beta),
          r_singularity: Float32Array.from(prev.columns.r_singularity),
          max_elongation: Float32Array.from(prev.columns.max_elongation),
          B20_variation: Float32Array.from(prev.columns.B20_variation),
          DMerc_times_r2: Float32Array.from(prev.columns.DMerc_times_r2),
          min_L_grad_B: Float32Array.from(prev.columns.min_L_grad_B),
        };
        fw.postMessage({
          type: "init",
          rowCount: nPrev,
          ids: Int32Array.from(prev.columns.id),
          nfp: Uint8Array.from(prev.columns.nfp),
          columns: prevCols,
        });
        setLoadPhase("preview");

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
      paretoMaxX,
      paretoMaxY,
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
    paretoMaxX,
    paretoMaxY,
    page,
    loadedShapeCols,
  ]);

  useEffect(() => {
    if (!showShapeFilters || !meta || loadPhase !== "full") return;
    let cancelled = false;
    (async () => {
      for (const col of SHAPE_FILTERS) {
        if (loadedShapeCols[col]) continue;
        const arr = (await fetchDecodedColumn(baseUrl, meta, col)) as Float32Array;
        if (cancelled) return;
        filterWorkerRef.current?.postMessage({ type: "add_column", name: col, data: arr });
        setLoadedShapeCols((prev) => ({ ...prev, [col]: true }));
      }
    })().catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [showShapeFilters, meta, loadPhase, baseUrl, loadedShapeCols]);

  // Fetch single <= 60 KB row chunk and render 1st-order 3D flux surface clamped below 0.85 * stored r_singularity.
  useEffect(() => {
    if (!selectedId || !meta) return;
    let cancelled = false;
    setQuickMesh(null);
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
            nphi: 71,
          },
          requestedRadius: Math.min(0.06, 0.6 * row.r_singularity),
          maxRadiusOverride: 0.85 * row.r_singularity,
        });
      })
      .catch((err) => {
        if (!cancelled) setQuickError(String(err));
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId, meta, baseUrl]);

  const handleXAxisChange = (next: string) => {
    setXAxis(next);
    setParetoMaxX(DEFAULT_PARETO_MAX[next] ?? true);
  };

  const handleYAxisChange = (next: string) => {
    setYAxis(next);
    setParetoMaxY(DEFAULT_PARETO_MAX[next] ?? true);
  };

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
    () => (xAxis === "iota" && iotaMode === "abs" ? "|iota|" : plainName(xAxis)),
    [xAxis, iotaMode]
  );
  const yLabel = useMemo(
    () => (yAxis === "iota" && iotaMode === "abs" ? "|iota|" : plainName(yAxis)),
    [yAxis, iotaMode]
  );

  return (
    <div className="explorer-root">
      <div>{activeTab !== "vmex" && <MagneticTwistCompare />}</div>

      <div className="tabs-bar">
        <button
          type="button"
          className={`btn btn-sm ${activeTab === "xgstels" ? "btn-active" : ""}`}
          aria-pressed={activeTab === "xgstels"}
          onClick={() => setActiveTab("xgstels")}
        >
          Near-Axis QS Designs (245,028)
        </button>
        <button
          type="button"
          className={`btn btn-sm ${activeTab === "examples" ? "btn-active" : ""}`}
          aria-pressed={activeTab === "examples"}
          onClick={() => setActiveTab("examples")}
        >
          Starter Examples ({examples.length})
        </button>
        <button
          type="button"
          className={`btn btn-sm ${activeTab === "vmex" ? "btn-active" : ""}`}
          aria-pressed={activeTab === "vmex"}
          onClick={() => setActiveTab("vmex")}
        >
          VMEX equilibria
        </button>
        <a className="btn btn-sm" href={joinBase(baseUrl, "nearax/")}>
          QA / QH / QI designs (20) &rarr;
        </a>

        <div
          aria-live="polite"
          hidden={activeTab === "vmex"}
          style={{ marginLeft: "auto", display: activeTab === "vmex" ? "none" : "flex", gap: "0.45rem", alignItems: "center", flexWrap: "wrap" }}
        >
          {loadPhase === "loading" && <span className="badge">Loading a first set...</span>}
          {loadPhase === "preview" && (
            <span className="badge badge-warn">
              Showing 6,164 of 245,028 while the rest loads...
            </span>
          )}
          {loadPhase === "full" && (
            <span className="badge badge-ok">
              All 245,028 designs loaded
            </span>
          )}
          {loadPhase === "error" && <span className="badge badge-bad">Error: {errorMsg}</span>}
        </div>
      </div>

      {activeTab === "vmex" ? (
        <VmexDesigns baseUrl={baseUrl} />
      ) : activeTab === "examples" ? (
        <div>
          <p style={{ color: "var(--ink-muted)", fontSize: "0.9rem", marginTop: 0 }}>
            {examplesPolicy}
          </p>
          <div className="grid-2">
            {examples.map((b) => {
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
                    <div>Source: {b.provenance}</div>
                  </div>
                  <div className="btn-row">
                    <a className="btn btn-sm btn-primary" href={exploreHref}>
                      Open in Near-Axis Builder
                    </a>
                    {b.xgstels_id && (
                      <a
                        className="btn btn-sm"
                        href={`${joinBase(baseUrl, "config/")}?catalog=xg&v=1&id=${b.xgstels_id}`}
                      >
                        All details
                      </a>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      ) : (
        <div className="panel-split">
          <aside className="studio-rail" aria-label="Database filters">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.65rem" }}>
              <strong>Filters</strong>
              <button type="button" className="btn btn-sm" onClick={resetFilters}>
                Reset
              </button>
            </div>

            <div style={{ marginBottom: "0.85rem" }}>
              <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: "0.35rem" }}>
                Field Periods (1 to 6)
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: "0.35rem" }}>
                {[1, 2, 3, 4, 5, 6].map((k) => {
                  const active = nfps.includes(k);
                  return (
                    <button
                      key={k}
                      type="button"
                      className={`btn btn-sm ${active ? "btn-active" : ""}`}
                      aria-pressed={active}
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
              <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: "0.3rem" }}>
                Rotational Transform (iota) Mode
              </div>
              <div className="btn-row">
                <button
                  type="button"
                  className={`btn btn-sm ${iotaMode === "abs" ? "btn-active" : ""}`}
                  aria-pressed={iotaMode === "abs"}
                  onClick={() => setIotaMode("abs")}
                >
                  |iota| magnitude
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${iotaMode === "signed" ? "btn-active" : ""}`}
                  aria-pressed={iotaMode === "signed"}
                  onClick={() => setIotaMode("signed")}
                >
                  signed iota
                </button>
              </div>
            </div>

            <div style={{ marginBottom: "0.8rem" }}>
              <label htmlFor="flt-id" style={{ fontSize: "0.8rem", fontWeight: 600, display: "block", marginBottom: "0.25rem" }}>
                Design number (1 to 245028)
              </label>
              <input
                id="flt-id"
                className="input-sm"
                type="number"
                min={1}
                max={245028}
                placeholder="e.g. 60052"
                value={idLookup}
                onChange={(e) => {
                  setPage(0);
                  setIdLookup(e.target.value);
                }}
              />
            </div>

            {[
              { key: "iota", label: iotaMode === "abs" ? "|iota|" : "signed iota" },
              { key: "beta", label: "beta (2nd order)" },
              { key: "r_singularity", label: plainName("r_singularity") },
              { key: "max_elongation", label: plainName("max_elongation") },
              { key: "B20_variation", label: plainName("B20_variation") },
              { key: "DMerc_times_r2", label: plainName("DMerc_times_r2") },
              { key: "min_L_grad_B", label: plainName("min_L_grad_B") },
            ].map((item) => (
              <div key={item.key} style={{ marginBottom: "0.55rem" }}>
                <div style={{ fontSize: "0.78rem", fontWeight: 600, marginBottom: "0.2rem" }}>{item.label}</div>
                <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)", gap: "0.35rem" }}>
                  <input
                    className="input-sm"
                    type="number"
                    step="any"
                    aria-label={`${item.label} minimum`}
                    placeholder="min"
                    value={ranges[item.key]?.min ?? ""}
                    onChange={(e) => setRangeBound(item.key, "min", e.target.value)}
                  />
                  <input
                    className="input-sm"
                    type="number"
                    step="any"
                    aria-label={`${item.label} maximum`}
                    placeholder="max"
                    value={ranges[item.key]?.max ?? ""}
                    onChange={(e) => setRangeBound(item.key, "max", e.target.value)}
                  />
                </div>
              </div>
            ))}

            <div style={{ marginTop: "0.75rem", paddingTop: "0.65rem", borderTop: "1px solid var(--border-soft)" }}>
              <button
                type="button"
                className={`btn btn-sm ${showShapeFilters ? "btn-active" : ""}`}
                aria-pressed={showShapeFilters}
                onClick={() => setShowShapeFilters((v) => !v)}
                style={{ width: "100%" }}
              >
                {showShapeFilters ? "Hide Axis Shape Filters" : "Filter by axis shape, etabar and B2c"}
              </button>
              {showShapeFilters && (
                <div style={{ marginTop: "0.65rem" }}>
                  {SHAPE_FILTERS.map((col) => (
                    <div key={col} style={{ marginBottom: "0.5rem" }}>
                      <div style={{ fontSize: "0.78rem", fontWeight: 600, marginBottom: "0.2rem" }}>
                        {plainName(col)} {!loadedShapeCols[col] && <span style={{ color: "var(--ink-muted)" }}>(loading...)</span>}
                      </div>
                      <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)", gap: "0.35rem" }}>
                        <input
                          className="input-sm"
                          type="number"
                          step="any"
                          aria-label={`${plainName(col)} minimum`}
                          placeholder="min"
                          value={ranges[col]?.min ?? ""}
                          onChange={(e) => setRangeBound(col, "min", e.target.value)}
                        />
                        <input
                          className="input-sm"
                          type="number"
                          step="any"
                          aria-label={`${plainName(col)} maximum`}
                          placeholder="max"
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

          {/* Main Right Column */}
          <div style={{ display: "flex", flexDirection: "column", gap: "1rem", minWidth: 0 }}>
            {/* Scatter & Pareto Card */}
            <section className="card scatter-card">
              <div className="scatter-controls" style={{ display: "flex", flexWrap: "wrap", gap: "0.55rem", alignItems: "center", marginBottom: "0.65rem" }}>
                <label style={{ fontSize: "0.82rem", display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
                  X:
                  <select className="select-sm" value={xAxis} onChange={(e) => handleXAxisChange(e.target.value)}>
                    {AXIS_OPTIONS.map((o) => (
                      <option key={o.key} value={o.key}>{o.label}</option>
                    ))}
                  </select>
                </label>
                <label style={{ fontSize: "0.82rem", display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
                  Y:
                  <select className="select-sm" value={yAxis} onChange={(e) => handleYAxisChange(e.target.value)}>
                    {AXIS_OPTIONS.map((o) => (
                      <option key={o.key} value={o.key}>{o.label}</option>
                    ))}
                  </select>
                </label>
                <label style={{ fontSize: "0.82rem", display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
                  Color:
                  <select className="select-sm" value={colorAxis} onChange={(e) => setColorAxis(e.target.value)}>
                    <option value="nfp">nfp (1 to 6)</option>
                    {AXIS_OPTIONS.map((o) => (
                      <option key={o.key} value={o.key}>{o.label}</option>
                    ))}
                  </select>
                </label>

                <button
                  type="button"
                  className={`btn btn-sm ${logX ? "btn-active" : ""}`}
                  aria-pressed={logX}
                  onClick={() => setLogX((v) => !v)}
                >
                  Log X
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${logY ? "btn-active" : ""}`}
                  aria-pressed={logY}
                  onClick={() => setLogY((v) => !v)}
                >
                  Log Y
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${showPareto ? "btn-active" : ""}`}
                  aria-pressed={showPareto}
                  onClick={() => setShowPareto((v) => !v)}
                >
                  Best trade-offs
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${facetByNfp ? "btn-active" : ""}`}
                  aria-pressed={facetByNfp}
                  onClick={() => setFacetByNfp((v) => !v)}
                >
                  One plot per nfp (1 to 6)
                </button>
              </div>

              {showPareto && !facetByNfp && (
                <div
                  className="scatter-controls"
                  style={{
                    display: "flex",
                    flexWrap: "wrap",
                    alignItems: "center",
                    gap: "0.5rem",
                    marginBottom: "0.55rem",
                    fontSize: "0.8rem",
                    color: "var(--ink-muted)",
                  }}
                >
                  <span>Which way is better:</span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    aria-pressed={paretoMaxX}
                    onClick={() => setParetoMaxX((v) => !v)}
                  >
                    {paretoMaxX ? "Maximize" : "Minimize"} {xLabel}
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    aria-pressed={paretoMaxY}
                    onClick={() => setParetoMaxY((v) => !v)}
                  >
                    {paretoMaxY ? "Maximize" : "Minimize"} {yLabel}
                  </button>
                  {scatterData && (
                    <span className="mono">({scatterData.paretoX.length} points that no other matching design beats on both)</span>
                  )}
                </div>
              )}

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

              <div
                aria-live="polite"
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  flexWrap: "wrap",
                  gap: "0.5rem",
                  marginTop: "0.45rem",
                  fontSize: "0.8rem",
                  color: "var(--ink-muted)",
                }}
              >
                <span>
                  <strong className="mono">{totalMatched.toLocaleString()}</strong> matching designs
                  {loadPhase === "preview" ? " in the sample" : " in the full set"}
                </span>
                <span>
                  {facetByNfp
                    ? "Turn off One plot per nfp to click single points, or click any table row to see its 3D flux surface"
                    : "Click any scatter point or table row to inspect its 3D flux surface"}
                </span>
              </div>
            </section>

            {/* Quick 3D Inspect Drawer */}
            {selectedId !== null && (
              <section className="card" ref={viewerRef}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.65rem" }}>
                  <div>
                    <strong>Quick look: design #{selectedId}</strong>
                    {selectedFullRow && (
                      <span className="mono" style={{ marginLeft: "0.6rem", fontSize: "0.82rem", color: "var(--ink-muted)" }}>
                        nfp={selectedFullRow.nfp} / iota={selectedFullRow.iota.toFixed(4)} / database r_sing={selectedFullRow.r_singularity.toFixed(4)} m
                      </span>
                    )}
                  </div>
                  <div className="btn-row">
                    <a
                      className="btn btn-sm btn-primary"
                      href={`${joinBase(baseUrl, "config/")}?catalog=xg&v=1&id=${selectedId}`}
                    >
                      Full details page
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
                              `nearax_config_${selectedFullRow.id}.py`,
                              buildNearaxPythonScript(selectedFullRow),
                              "text/x-python"
                            )
                          }
                        >
                          NEARAX .py
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() =>
                            triggerTextDownload(
                              `uwplasma_config_${selectedFullRow.id}.json`,
                              rowToJson(selectedFullRow),
                              "application/json"
                            )
                          }
                        >
                          JSON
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
                    title={`Design #${selectedId} (1st-order flux surface)`}
                  />
                )}
              </section>
            )}

            {/* Pinned Compare Tray */}
            {pinnedRows.length > 0 && (
              <section className="card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.5rem" }}>
                  <strong>Compare Tray ({pinnedRows.length} / 4 pinned)</strong>
                  <div className="btn-row">
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => triggerTextDownload("uwplasma_compare.csv", rowsToCsv(pinnedRows), "text/csv")}
                    >
                      Export Pinned CSV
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
                        <th>r_sing (m)</th>
                        <th>Max elong.</th>
                        <th>B20 variation</th>
                        <th></th>
                      </tr>
                    </thead>
                    <tbody>
                      {pinnedRows.map((r) => (
                        <tr key={r.id}>
                          <td className="mono">
                            <a href={`${joinBase(baseUrl, "config/")}?catalog=xg&v=1&id=${r.id}`}>#{r.id}</a>
                          </td>
                          <td className="mono">{r.nfp}</td>
                          <td className="mono">{r.iota.toFixed(4)}</td>
                          <td className="mono">{r.beta.toExponential(2)}</td>
                          <td className="mono">{r.r_singularity.toFixed(4)}</td>
                          <td className="mono">{r.max_elongation.toFixed(3)}</td>
                          <td className="mono">{r.B20_variation.toFixed(3)}</td>
                          <td>
                            <button type="button" className="btn btn-sm" onClick={() => pinRow(r)}>
                              Remove
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}

            {/* Paginated Data Table */}
            <section className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.65rem" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", flexWrap: "wrap" }}>
                  <label style={{ fontSize: "0.82rem", display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
                    Sort by:
                    <select
                      className="select-sm"
                      value={sortBy}
                      onChange={(e) => {
                        setPage(0);
                        setSortBy(e.target.value);
                      }}
                    >
                      <option value="id">ID</option>
                      <option value="nfp">nfp</option>
                      {AXIS_OPTIONS.map((o) => (
                        <option key={o.key} value={o.key}>{o.label}</option>
                      ))}
                    </select>
                  </label>
                  <button
                    type="button"
                    className="btn btn-sm"
                    aria-pressed={sortDir === "desc"}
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
                      triggerTextDownload(`uwplasma_database_page_${page + 1}.csv`, rowsToCsv(pageRows), "text/csv")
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
                      <th>Max elong.</th>
                      <th>B20 variation</th>
                      <th>Mercier DMerc r^2</th>
                      <th>Min. gradient length (m)</th>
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
                            <button
                              type="button"
                              className={`btn btn-sm ${selectedId === row.id ? "btn-active" : ""}`}
                              aria-pressed={selectedId === row.id}
                              onClick={() => {
                                setSelectedId(row.id);
                                setViewerRequest((n) => n + 1);
                              }}
                            >
                              3D
                            </button>{" "}
                            <button
                              type="button"
                              className={`btn btn-sm ${isPinned ? "btn-active" : ""}`}
                              aria-pressed={isPinned}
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
                          No designs match these filters.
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
