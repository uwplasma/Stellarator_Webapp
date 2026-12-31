import { boundaryFitProblem, mercierText, plainName, plasmaNotes, wellText } from "../lib/resultText";
import { useEffect, useMemo, useState } from "react";
import type { BoozerHeatmap } from "../lib/nearAxisMath";
import { buildVmecFluxSurfaceMesh, validateVmecBoundary } from "../lib/vmecSurface";
import { triggerTextDownload } from "../lib/exportFormats";
import {
  buildEssosQuickScriptFromSpec,
  buildNearaxWave2Script,
  buildVmexPythonScript,
  copyTextToClipboard,
  formatVmecInputNamelist,
  type NearaxDatabaseEntry,
  type NearaxScriptSpec,
} from "../lib/wave2Exports";
import BoozerContourCanvas from "./BoozerContourCanvas";
import { PoloidalCrossSectionsCard, type CrossSectionSlice } from "./DiagnosticChart";
import FluxSurface3D from "./FluxSurface3D";

interface NearaxDatabaseProps {
  baseUrl: string;
}

interface CatalogPayload {
  schema_version: number;
  pack_id: string;
  license: string;
  attribution: string;
  count: number;
  entries: NearaxDatabaseEntry[];
}

function entryToScriptSpec(e: NearaxDatabaseEntry): NearaxScriptSpec {
  return {
    title: e.name,
    slug: e.slug,
    mode: e.mode,
    order: e.order,
    nfp: e.nfp,
    rc: e.inputs.rc,
    zs: e.inputs.zs,
    evalRadius: e.metrics.eval_radius,
    nphi: e.inputs.nphi,
    etabar: e.inputs.etabar,
    B0: e.inputs.B0,
    I2: e.inputs.I2,
    p2: e.inputs.p2,
    B2c: e.inputs.B2c,
    B2s: e.inputs.B2s,
    sigma0: e.inputs.sigma0,
    B0_vals: e.inputs.B0_vals,
    d_over_curvature: e.inputs.d_over_curvature,
    d_svals: e.inputs.d_svals,
    omn_method: e.inputs.omn_method,
    k_buffer: e.inputs.k_buffer,
    p_buffer: e.inputs.p_buffer,
    delta: e.inputs.delta,
    vmecMpol: e.vmec_boundary.mpol,
    vmecNtor: e.vmec_boundary.ntor,
  };
}

export default function NearaxDatabase({ baseUrl }: NearaxDatabaseProps) {
  const base = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  const [payload, setPayload] = useState<CatalogPayload | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [familyFilter, setFamilyFilter] = useState<"ALL" | "QA" | "QH" | "QI">("ALL");
  const [nfpFilter, setNfpFilter] = useState<number | "ALL">("ALL");
  const [orderFilter, setOrderFilter] = useState<"ALL" | "r1" | "r2" | "r3">("ALL");
  const [wellOnly, setWellOnly] = useState(false);
  const [selectedSlug, setSelectedSlug] = useState<string>("precise-qa");
  const [copyStatus, setCopyStatus] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetch(`${base}data/nearax-db-v1/catalog.json`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<CatalogPayload>;
      })
      .then((data) => {
        if (!active) return;
        setPayload(data);
        const params = new URLSearchParams(window.location.search);
        const slugParam = params.get("slug");
        if (slugParam && /^[a-z0-9_-]{1,64}$/i.test(slugParam) && data.entries.some((e) => e.slug === slugParam)) {
          setSelectedSlug(slugParam);
        } else if (data.entries.length > 0 && !data.entries.some((e) => e.slug === selectedSlug)) {
          setSelectedSlug(data.entries[0].slug);
        }
      })
      .catch((err) => {
        if (!active) return;
        setLoadError(err instanceof Error ? err.message : "Failed to load NEARAX database");
      });
    return () => {
      active = false;
    };
  }, [base]);

  const filtered = useMemo(() => {
    if (!payload) return [];
    return payload.entries.filter((e) => {
      if (familyFilter !== "ALL" && e.family !== familyFilter) return false;
      if (nfpFilter !== "ALL" && e.nfp !== nfpFilter) return false;
      if (orderFilter !== "ALL" && e.order !== orderFilter) return false;
      if (wellOnly && !(e.metrics.d2_volume_d_psi2 !== null && e.metrics.d2_volume_d_psi2 < 0)) {
        return false;
      }
      return true;
    });
  }, [payload, familyFilter, nfpFilter, orderFilter, wellOnly]);

  const selected = useMemo(() => {
    if (!payload) return null;
    return (
      filtered.find((e) => e.slug === selectedSlug) ??
      payload.entries.find((e) => e.slug === selectedSlug) ??
      filtered[0] ??
      null
    );
  }, [payload, filtered, selectedSlug]);

  const boozerHeatmap: BoozerHeatmap | null = useMemo(() => {
    if (!selected) return null;
    return {
      nPhi: selected.boozer_b.nPhi,
      nTheta: selected.boozer_b.nTheta,
      bMin: selected.boozer_b.bMin,
      bMax: selected.boozer_b.bMax,
      values: Float32Array.from(selected.boozer_b.values),
    };
  }, [selected]);

  const mesh = useMemo(() => {
    if (!selected) return null;
    return buildVmecFluxSurfaceMesh(selected.vmec_boundary, selected.nfp, boozerHeatmap, 44, 36);
  }, [selected, boozerHeatmap]);

  const crossSections: CrossSectionSlice[] = useMemo(() => {
    if (!selected) return [];
    const b = selected.vmec_boundary;
    const nfp = selected.nfp;
    const nT = 65;
    const cuts = [
      { phiLabel: "phi = 0", phi: 0.0 },
      { phiLabel: `phi = pi/${2 * nfp}`, phi: Math.PI / (2 * nfp) },
      { phiLabel: `phi = pi/${nfp}`, phi: Math.PI / nfp },
    ];
    return cuts.map((cut) => {
      const R = new Float64Array(nT);
      const Z = new Float64Array(nT);
      let rSum = 0;
      let zSum = 0;
      for (let it = 0; it < nT; it++) {
        const th = (2 * Math.PI * it) / (nT - 1);
        let rVal = 0;
        let zVal = 0;
        for (let k = 0; k < b.modes.length; k++) {
          const row = b.modes[k];
          const ang = row[0] * th - row[1] * nfp * cut.phi;
          rVal += row[2] * Math.cos(ang);
          zVal += row[3] * Math.sin(ang);
        }
        R[it] = rVal;
        Z[it] = zVal;
        if (it < nT - 1) {
          rSum += rVal;
          zSum += zVal;
        }
      }
      return {
        phiLabel: cut.phiLabel,
        phi: cut.phi,
        R,
        Z,
        R0: rSum / (nT - 1),
        Z0: zSum / (nT - 1),
      };
    });
  }, [selected]);

  // On narrow screens the plot sits above the table, so bring it into view.
  const showEntry = (slug: string) => {
    setSelectedSlug(slug);
    if (window.matchMedia("(max-width: 640px)").matches) {
      document.querySelector(".bench-layout .panel-split")?.scrollIntoView({ block: "start" });
    }
  };

  const notifyCopy = (label: string, ok: boolean) => {
    setCopyStatus(ok ? `Copied ${label} to clipboard.` : `Clipboard copy unavailable for ${label}.`);
    setTimeout(() => setCopyStatus(null), 2600);
  };

  if (loadError) {
    return <div className="alert-banner">Could not load NEARAX catalog: {loadError}</div>;
  }

  if (!payload) {
    return <div className="card">Loading NEARAX QA, QH, and smooth QI database...</div>;
  }

  const selectedBoundaryCheck = selected
    ? validateVmecBoundary(selected.vmec_boundary, 0.02)
    : null;
  const canExportVmecSelected = Boolean(selected && selectedBoundaryCheck?.ok);

  const handleDownloadVmec = () => {
    if (!selected || !canExportVmecSelected) return;
    const text = formatVmecInputNamelist(selected.vmec_boundary, selected.nfp, selected.name);
    triggerTextDownload(`input.${selected.slug}`, text, "text/plain");
  };

  const handleCopyVmec = async () => {
    if (!selected || !canExportVmecSelected) return;
    const text = formatVmecInputNamelist(selected.vmec_boundary, selected.nfp, selected.name);
    notifyCopy(`VMEC input.${selected.slug}`, await copyTextToClipboard(text));
  };

  const handleDownloadVmex = () => {
    if (!selected || !canExportVmecSelected) return;
    const text = buildVmexPythonScript(entryToScriptSpec(selected));
    triggerTextDownload(`vmex_${selected.slug}.py`, text, "text/x-python");
  };

  const handleCopyVmex = async () => {
    if (!selected || !canExportVmecSelected) return;
    const text = buildVmexPythonScript(entryToScriptSpec(selected));
    notifyCopy(`VMEX script (${selected.slug})`, await copyTextToClipboard(text));
  };

  const handleDownloadNearax = () => {
    if (!selected) return;
    const text = buildNearaxWave2Script(entryToScriptSpec(selected));
    triggerTextDownload(`nearax_${selected.slug}.py`, text, "text/x-python");
  };

  const handleCopyNearax = async () => {
    if (!selected) return;
    const text = buildNearaxWave2Script(entryToScriptSpec(selected));
    notifyCopy(`NEARAX script (${selected.slug})`, await copyTextToClipboard(text));
  };

  return (
    <div className="bench-layout" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <div className="card bench-table">
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: "0.75rem",
            alignItems: "center",
            justifyContent: "space-between",
          }}
        >
          <div className="btn-row" role="group" aria-label="Filter by symmetry family">
            {(["ALL", "QA", "QH", "QI"] as const).map((fam) => (
              <button
                key={fam}
                type="button"
                className={`btn btn-sm ${familyFilter === fam ? "btn-active" : ""}`}
                onClick={() => setFamilyFilter(fam)}
              >
                {fam === "ALL" ? `All (${payload.count})` : fam === "QI" ? "Smooth QI" : fam}
              </button>
            ))}
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem", alignItems: "center" }}>
            <label style={{ fontSize: "0.82rem", color: "var(--ink-muted)" }}>
              nfp{" "}
              <select
                className="select-sm"
                value={String(nfpFilter)}
                onChange={(e) =>
                  setNfpFilter(e.target.value === "ALL" ? "ALL" : Number(e.target.value))
                }
              >
                <option value="ALL">1 to 5</option>
                {[1, 2, 3, 4, 5].map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </label>

            <label style={{ fontSize: "0.82rem", color: "var(--ink-muted)" }}>
              Order{" "}
              <select
                className="select-sm"
                value={orderFilter}
                onChange={(e) => setOrderFilter(e.target.value as "ALL" | "r1" | "r2" | "r3")}
              >
                <option value="ALL">All</option>
                <option value="r1">r1</option>
                <option value="r2">r2</option>
                <option value="r3">r3</option>
              </select>
            </label>

            <label style={{ fontSize: "0.82rem", display: "inline-flex", alignItems: "center", gap: "0.3rem" }}>
              <input
                type="checkbox"
                checked={wellOnly}
                onChange={(e) => setWellOnly(e.target.checked)}
              />
              Magnetic well only
            </label>
          </div>
        </div>

        <div style={{ overflowX: "auto", marginTop: "0.85rem" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Configuration</th>
                <th>Family</th>
                <th>Order</th>
                <th>nfp</th>
                <th>iota</th>
                <th>Max Elong.</th>
                <th>Min. gradient length (m)</th>
                <th>d2V/dpsi2 (Well)</th>
                <th>r_sing (m)</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((e) => {
                const isSel = selected?.slug === e.slug;
                const d2v = e.metrics.d2_volume_d_psi2;
                return (
                  <tr
                    key={e.slug}
                    className={isSel ? "selected" : ""}
                    style={{ cursor: "pointer" }}
                    onClick={() => showEntry(e.slug)}
                  >
                    <td>
                      <button
                        type="button"
                        aria-pressed={isSel}
                        onClick={(ev) => {
                          ev.stopPropagation();
                          showEntry(e.slug);
                        }}
                        style={{
                          background: "transparent",
                          border: "none",
                          padding: 0,
                          margin: 0,
                          font: "inherit",
                          fontWeight: 600,
                          color: isSel ? "var(--accent)" : "var(--ink)",
                          cursor: "pointer",
                          textAlign: "left",
                        }}
                      >
                        {e.name}
                      </button>
                    </td>
                    <td>{e.family}</td>
                    <td className="mono">{e.order}</td>
                    <td className="mono">{e.nfp}</td>
                    <td className="mono">{e.metrics.iota.toFixed(4)}</td>
                    <td className="mono">{e.metrics.max_elongation.toFixed(2)}</td>
                    <td className="mono">{e.metrics.min_L_grad_B.toFixed(4)}</td>
                    <td
                      className="mono"
                      style={{
                        color:
                          d2v === null
                            ? "var(--ink-muted)"
                            : d2v < 0
                              ? "var(--ok)"
                              : "var(--warn)",
                      }}
                    >
                      {d2v === null ? "n/a (r1)" : `${d2v.toExponential(2)} (${d2v < 0 ? "well" : "hill"})`}
                    </td>
                    <td className="mono">
                      {e.metrics.r_singularity !== null ? e.metrics.r_singularity.toFixed(4) : "n/a"}
                    </td>
                  </tr>
                );
              })}
              {filtered.length === 0 && (
                <tr>
                  <td colSpan={9} style={{ textAlign: "center", color: "var(--ink-muted)" }}>
                    No configurations match the active filters.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {selected && (
        <div className="panel-split">
          <aside className="studio-rail">
            <div className="card" style={{ paddingTop: 0 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: "0.5rem" }}>
                <h2 style={{ margin: "0 0 0.25rem", fontSize: "1.12rem" }}>{selected.name}</h2>
                <span className="mono" style={{ fontSize: "0.78rem", color: "var(--accent)" }}>
                  {selected.family} / {selected.order} / nfp={selected.nfp}
                </span>
              </div>
              <p style={{ margin: "0 0 0.55rem", fontSize: "0.86rem", color: "var(--ink-muted)" }}>
                {selected.summary}
              </p>
              <p style={{ margin: "0 0 0.75rem", fontSize: "0.78rem", color: "var(--ink-muted)" }}>
                <strong>Reference:</strong> {selected.reference}
              </p>

              <div className="btn-row" style={{ marginBottom: "0.65rem" }}>
                <a className="btn btn-sm btn-accent" href={`${base}explore/?nearax=${selected.slug}`}>
                  Open in Live Builder
                </a>
                <a className="btn btn-sm btn-primary" href={`${base}coils/?nearax=${selected.slug}`}>
                  Design Coils
                </a>
              </div>

              <div style={{ borderTop: "1px solid var(--border-soft)", paddingTop: "0.65rem" }}>
                <strong style={{ fontSize: "0.82rem", display: "block", marginBottom: "0.4rem" }}>
                  1-Click Code and Boundary Exports
                </strong>
                {boundaryFitProblem(selected.vmec_boundary) && (
                  <p style={{ margin: "0 0 0.45rem", fontSize: "0.78rem", color: "var(--warn)" }}>
                    {boundaryFitProblem(selected.vmec_boundary)} VMEC and VMEX export is off.
                  </p>
                )}
                <div className="btn-row" style={{ marginBottom: "0.4rem" }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!canExportVmecSelected}
                    onClick={handleDownloadVmec}
                  >
                    VMEC input.*
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!canExportVmecSelected}
                    onClick={handleCopyVmec}
                  >
                    Copy VMEC
                  </button>
                </div>
                <div className="btn-row" style={{ marginBottom: "0.4rem" }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!canExportVmecSelected}
                    onClick={handleDownloadVmex}
                  >
                    VMEX .py
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!canExportVmecSelected}
                    onClick={handleCopyVmex}
                  >
                    Copy VMEX
                  </button>
                </div>
                <div className="btn-row" style={{ marginBottom: "0.4rem" }}>
                  <button type="button" className="btn btn-sm" onClick={handleDownloadNearax}>
                    NEARAX .py
                  </button>
                  <button type="button" className="btn btn-sm" onClick={handleCopyNearax}>
                    Copy NEARAX
                  </button>
                </div>
                <div className="btn-row">
                  <button
                    type="button"
                    className="btn btn-sm btn-accent"
                    onClick={() => {
                      if (!selected) return;
                      triggerTextDownload(
                        `essos_coils_${selected.slug}.py`,
                        buildEssosQuickScriptFromSpec(entryToScriptSpec(selected)),
                        "text/x-python"
                      );
                    }}
                  >
                    ESSOS Coils .py
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={async () => {
                      if (!selected) return;
                      notifyCopy(
                        `ESSOS coil script (${selected.slug})`,
                        await copyTextToClipboard(buildEssosQuickScriptFromSpec(entryToScriptSpec(selected)))
                      );
                    }}
                  >
                    Copy ESSOS
                  </button>
                </div>
                {copyStatus && (
                  <p style={{ margin: "0.45rem 0 0", fontSize: "0.78rem", color: "var(--ok)" }}>
                    {copyStatus}
                  </p>
                )}
              </div>
            </div>
          </aside>

          <div style={{ display: "flex", flexDirection: "column", gap: "1rem", minWidth: 0 }}>
            {plasmaNotes(selected.inputs.I2, selected.order === "r1" ? null : selected.inputs.p2).length > 0 && (
              <p className="msg-first" style={{ margin: 0, fontSize: "0.86rem" }}>
                {plasmaNotes(selected.inputs.I2, selected.order === "r1" ? null : selected.inputs.p2).join(" ")}
              </p>
            )}

            <div className="grid-4">
              <div className="stat-card">
                <div className="stat-label">Rotational Transform iota</div>
                <div className="stat-value">{selected.metrics.iota.toFixed(4)}</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Max Elongation</div>
                <div className="stat-value">{selected.metrics.max_elongation.toFixed(3)}</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">{plainName("min_L_grad_B")}</div>
                <div className="stat-value">{selected.metrics.min_L_grad_B.toFixed(4)}</div>
              </div>
              <div className="stat-card">
                <div className="stat-label">Magnetic well or hill (d2V/dpsi2)</div>
                <div className="stat-value" style={{ fontSize: "1.05rem" }}>
                  {selected.metrics.d2_volume_d_psi2 !== null
                    ? wellText(selected.metrics.d2_volume_d_psi2)
                    : "n/a (r1)"}
                </div>
              </div>
            </div>

            {selected.order !== "r1" && (
              <div className="grid-4">
                <div className="stat-card">
                  <div className="stat-label">r_singularity (m)</div>
                  <div className="stat-value">
                    {selected.metrics.r_singularity !== null
                      ? selected.metrics.r_singularity.toFixed(4)
                      : "n/a"}
                  </div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">{plainName("B20_variation")}</div>
                  <div className="stat-value">
                    {selected.metrics.B20_variation !== null
                      ? selected.metrics.B20_variation.toFixed(4)
                      : "n/a"}
                  </div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">DMerc * r^2</div>
                  <div className="stat-value">
                    {selected.metrics.DMerc_times_r2 !== null
                      ? mercierText(selected.inputs.p2, selected.metrics.DMerc_times_r2)
                      : "n/a"}
                  </div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Axis Length (m)</div>
                  <div className="stat-value">{selected.metrics.axis_length.toFixed(3)}</div>
                </div>
              </div>
            )}

            {(() => {
              const b = selected.vmec_boundary;
              const maxErr =
                b.max_reconstruction_error ??
                Math.hypot(b.max_R_error ?? 0, b.max_Z_error ?? 0);
              const relErr =
                b.rel_reconstruction_error ?? (b.r > 0 ? maxErr / b.r : 0);
              const highErr = relErr > 0.02;
              return (
                <>
                  {highErr && (
                    <div
                      className="alert-banner msg-first"
                      style={{
                        borderLeftColor: "var(--warn)",
                        background: "#fdf7ee",
                        color: "#6b3b09",
                      }}
                    >
                      <strong>Inaccurate plasma boundary.</strong> {boundaryFitProblem(b)} The 3D
                      surface and cross-sections below show this boundary, so do not rely on their
                      shape. VMEC and VMEX export is off.{" "}
                      {selected.slug === "qh-nfp5-r2"
                        ? "The exported NEARAX .py script writes the VMEC boundary at r = 0.04 m with MPOL = 12, NTOR = 30 for < 2% surface error."
                        : selected.slug === "qi-nfp1-jorge-sf" || selected.slug === "qi-nfp1-jorge-nzs"
                          ? "The exported NEARAX .py script uses MPOL = 12, NTOR = 60, and nphi = 151 to achieve < 2% surface error."
                          : "The exported NEARAX .py script uses MPOL = 12, NTOR = 30 to regenerate this boundary with < 2% surface error."}
                    </div>
                  )}
                  <div className="card plot-first">
                    <FluxSurface3D
                      mesh={mesh}
                      height={500}
                      title={`${selected.name} · ${selected.order.toUpperCase()} VMEC Surface (${b.modes.length} modes, max pointwise fit err ${(100 * relErr).toFixed(2)}% of r)`}
                    />
                  </div>
                  <section aria-label="Benchmark diagnostic plots">
                    <div className="multiplot-grid">
                      <PoloidalCrossSectionsCard crossSections={crossSections} />
                      <div className="plot-card">
                        <div className="plot-card-header">
                          <span className="plot-card-title">
                            Boozer |B| Contours (r = {selected.metrics.eval_radius.toFixed(3)} m)
                          </span>
                          <span className="plot-card-sub">{selected.family} symmetry</span>
                        </div>
                        <BoozerContourCanvas
                          heatmap={boozerHeatmap}
                          nfp={selected.nfp}
                          iota={selected.metrics.iota}
                          height={186}
                          caption={
                            selected.family === "QA"
                              ? "Horizontal contours reflect quasiaxisymmetry along the toroidal Boozer angle."
                              : selected.family === "QH"
                                ? "Diagonal contours follow helical quasisymmetry along theta_B - N varphi."
                                : "Poloidally closed contours reflect smooth quasi-isodynamic confinement."
                          }
                        />
                      </div>
                    </div>
                  </section>
                </>
              );
            })()}

            <p style={{ margin: 0, fontSize: "0.78rem", color: "var(--ink-muted)" }}>
              Data license: {payload.license}. {payload.attribution}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
