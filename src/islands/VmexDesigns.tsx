import { useEffect, useMemo, useState } from "react";
import { buildVmecFluxSurfaceMesh, type VmecBoundaryData } from "../lib/vmecSurface";
import {
  designToShow,
  errorText,
  loadDesign,
  percent,
  rippleText,
  toHeatmap,
  vmexWellText,
  type VmexDesign,
  type VmexFamily,
  type VmexIndex,
} from "../lib/vmexDesigns";
import BoozerContourCanvas from "./BoozerContourCanvas";
import { PoloidalCrossSectionsCard, type CrossSectionSlice } from "./DiagnosticChart";
import FluxSurface3D from "./FluxSurface3D";

const FAMILIES: VmexFamily[] = ["QA", "QH", "QI", "Tokamak"];

function toBoundary(d: VmexDesign): VmecBoundaryData {
  return {
    r: d.metrics.minor_radius,
    mpol: d.solve.mpol,
    ntor: d.solve.ntor,
    lasym: false,
    phiedge: 0,
    curtor: 0,
    pressure_axis: 0,
    raxis_cc: d.boundary.raxis_cc,
    zaxis_cs: d.boundary.zaxis_cs,
    modes: d.boundary.modes,
  };
}

/** The 3D viewer is drawn for a major radius of about one, so larger designs are scaled to it. */
function toViewBoundary(d: VmexDesign): VmecBoundaryData {
  const k = 1 / d.metrics.major_radius;
  return {
    ...toBoundary(d),
    raxis_cc: d.boundary.raxis_cc.map((v) => v * k),
    zaxis_cs: d.boundary.zaxis_cs.map((v) => v * k),
    modes: d.boundary.modes.map(([m, n, r, z]) => [m, n, r * k, z * k]),
  };
}

function crossSections(d: VmexDesign): CrossSectionSlice[] {
  const nfp = d.metrics.nfp;
  const nT = 97;
  const axisymmetric = d.family === "Tokamak";
  const cuts = axisymmetric
    ? [{ phiLabel: "any phi", phi: 0 }]
    : [
        { phiLabel: "phi = 0", phi: 0 },
        { phiLabel: `phi = pi/${2 * nfp}`, phi: Math.PI / (2 * nfp) },
        { phiLabel: `phi = pi/${nfp}`, phi: Math.PI / nfp },
      ];
  return cuts.map(({ phiLabel, phi }) => {
    const R = new Float64Array(nT);
    const Z = new Float64Array(nT);
    let rSum = 0;
    let zSum = 0;
    for (let it = 0; it < nT; it++) {
      const theta = (2 * Math.PI * it) / (nT - 1);
      for (const [m, n, rc, zs] of d.boundary.modes) {
        const angle = m * theta - n * nfp * phi;
        R[it] += rc * Math.cos(angle);
        Z[it] += zs * Math.sin(angle);
      }
      if (it < nT - 1) {
        rSum += R[it];
        zSum += Z[it];
      }
    }
    return { phiLabel, phi, R, Z, R0: rSum / (nT - 1), Z0: zSum / (nT - 1) };
  });
}

function TransformPlot({ iota }: { iota: VmexDesign["iota"] }) {
  const w = 320;
  const h = 186;
  const left = 46;
  const bottom = 30;
  let lo = Math.min(...iota.values);
  let hi = Math.max(...iota.values);
  const pad = Math.max(0.08 * (hi - lo), 0.02);
  lo -= pad;
  hi += pad;
  const x = (s: number) => left + s * (w - left - 10);
  const y = (v: number) => 10 + ((hi - v) / (hi - lo)) * (h - bottom - 10);
  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      style={{ width: "100%", height: "auto" }}
      role="img"
      aria-label={`Rotational transform from ${iota.values[0]} on the axis to ${iota.values[iota.values.length - 1]} at the edge`}
    >
      <path d={`M${left} 10V${h - bottom}H${w - 10}`} fill="none" stroke="var(--rule)" />
      {[lo + pad, hi - pad].map((v, i) => (
        <text key={i} x={left - 6} y={y(v) + 4} textAnchor="end" fontSize="11" fill="var(--ink-muted)">
          {v.toFixed(3)}
        </text>
      ))}
      {[0, 0.5, 1].map((s) => (
        <text key={s} x={x(s)} y={h - bottom + 14} textAnchor="middle" fontSize="11" fill="var(--ink-muted)">
          {s}
        </text>
      ))}
      <text x={x(0.5)} y={h - 3} textAnchor="middle" fontSize="11" fill="var(--ink-muted)">
        toroidal flux, axis to edge
      </text>
      <polyline
        points={iota.s.map((s, i) => `${x(s)},${y(iota.values[i])}`).join(" ")}
        fill="none"
        stroke="var(--accent)"
        strokeWidth="2"
      />
    </svg>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="stat-card">
      <div className="stat-label">{label}</div>
      <div className="stat-value" style={{ fontSize: "1.15rem" }}>{value}</div>
    </div>
  );
}

export default function VmexDesigns({ baseUrl }: { baseUrl: string }) {
  const base = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  const root = `${base}data/vmex-db-v1/`;
  const [index, setIndex] = useState<VmexIndex | null>(null);
  const [design, setDesign] = useState<VmexDesign | null>(null);
  const [slug, setSlug] = useState<string | null>(null);
  const [family, setFamily] = useState<VmexFamily | "ALL">("ALL");
  const [periods, setPeriods] = useState<number | "ALL">("ALL");
  const [error, setError] = useState<string | null>(null);
  const [failed, setFailed] = useState<string | null>(null); // the design whose file did not load

  useEffect(() => {
    let active = true;
    fetch(`${root}index.json`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json() as Promise<VmexIndex>;
      })
      .then((data) => {
        if (!active) return;
        setIndex(data);
        const wanted = new URLSearchParams(window.location.search).get("design");
        const first = data.designs.find((d) => d.slug === wanted) ?? data.designs.find((d) => d.family === "QI") ?? data.designs[0];
        setSlug(first?.slug ?? null);
      })
      .catch((e: Error) => active && setError(e.message));
    return () => {
      active = false;
    };
  }, [root]);

  useEffect(() => {
    if (!slug) return;
    let active = true;
    setFailed(null);
    loadDesign(`${root}${slug}.json`, slug)
      .then((data) => active && setDesign(data))
      .catch(() => active && setFailed(slug));
    return () => {
      active = false;
    };
  }, [root, slug]);

  const shown = designToShow(design, slug);
  const mesh = useMemo(
    () =>
      shown
        ? buildVmecFluxSurfaceMesh(toViewBoundary(shown), shown.metrics.nfp, toHeatmap(shown.surface_b), 44, 36)
        : null,
    [shown]
  );
  const sections = useMemo(() => (shown ? crossSections(shown) : []), [shown]);
  const contour = useMemo(() => (shown ? toHeatmap(shown.boozer_b) : null), [shown]);

  if (!index) {
    return error ? (
      <div className="alert-banner">Could not load the VMEX equilibria: {error}</div>
    ) : (
      <div className="card">Loading VMEX equilibria...</div>
    );
  }

  const rows = index.designs.filter(
    (d) => (family === "ALL" || d.family === family) && (periods === "ALL" || d.nfp === periods)
  );
  const allPeriods = [...new Set(index.designs.map((d) => d.nfp))].sort((a, b) => a - b);

  const show = (next: string) => {
    setSlug(next);
    if (window.matchMedia("(max-width: 640px)").matches) {
      document.getElementById("vmex-design")?.scrollIntoView({ block: "start" });
    }
  };

  const m = shown?.metrics;
  const wantedName = index.designs.find((d) => d.slug === slug)?.name;

  return (
    <div className="bench-layout" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <p style={{ margin: 0, color: "var(--ink-muted)", fontSize: "0.9rem" }}>
        Full 3D equilibria solved with VMEX. Each one has its input file, so you can solve it again.
      </p>

      <div className="card bench-table">
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem", justifyContent: "space-between" }}>
          <div className="btn-row" role="group" aria-label="Filter by type">
            {(["ALL", ...FAMILIES] as const).map((f) => (
              <button
                key={f}
                type="button"
                className={`btn btn-sm ${family === f ? "btn-active" : ""}`}
                aria-pressed={family === f}
                onClick={() => setFamily(f)}
              >
                {f === "ALL" ? `All (${index.count})` : f}
              </button>
            ))}
          </div>
          <label style={{ fontSize: "0.82rem", color: "var(--ink-muted)" }}>
            Field periods{" "}
            <select
              className="select-sm"
              value={String(periods)}
              onChange={(e) => setPeriods(e.target.value === "ALL" ? "ALL" : Number(e.target.value))}
            >
              <option value="ALL">All</option>
              {allPeriods.map((n) => (
                <option key={n} value={n}>{n}</option>
              ))}
            </select>
          </label>
        </div>

        <div style={{ overflowX: "auto", marginTop: "0.85rem" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Design</th>
                <th>Type</th>
                <th>Periods</th>
                <th>Aspect</th>
                <th>Beta</th>
                <th title="Rotational transform">
                  Iota,<br />lowest to highest
                </th>
                <th>Magnetic well</th>
                <th>Symmetry error</th>
                <th>
                  Ripple to the power 3/2,<br />at half the magnetic flux
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map((d) => (
                <tr key={d.slug} className={d.slug === slug ? "selected" : ""} style={{ cursor: "pointer" }} onClick={() => show(d.slug)}>
                  <td>
                    <button
                      type="button"
                      aria-pressed={d.slug === slug}
                      onClick={(e) => {
                        e.stopPropagation();
                        show(d.slug);
                      }}
                      style={{
                        background: "transparent",
                        border: "none",
                        padding: 0,
                        font: "inherit",
                        fontWeight: 600,
                        color: d.slug === slug ? "var(--accent)" : "var(--ink)",
                        cursor: "pointer",
                        textAlign: "left",
                      }}
                    >
                      {d.name}
                    </button>
                  </td>
                  <td>{d.family}</td>
                  <td className="mono">{d.nfp}</td>
                  <td className="mono">{d.aspect.toFixed(2)}</td>
                  <td className="mono">{percent(d.beta)}</td>
                  <td className="mono">{d.iota_min.toFixed(3)} to {d.iota_max.toFixed(3)}</td>
                  <td className="mono">{vmexWellText(d.magnetic_well)}</td>
                  <td className="mono">{errorText(d.family, d.symmetry_error)}</td>
                  <td className="mono">{rippleText(d.family, d.effective_ripple)}</td>
                </tr>
              ))}
              {rows.length === 0 && (
                <tr>
                  <td colSpan={9} style={{ textAlign: "center", color: "var(--ink-muted)" }}>
                    No designs match these filters.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <div id="vmex-design">
        {!shown &&
          (failed === slug ? (
            <div className="alert-banner" role="alert">
              Could not load {wantedName}. Choose another design, or reload the page.
            </div>
          ) : (
            <div className="card">Loading {wantedName}...</div>
          ))}
        {shown && m && (
          <div className="panel-split">
            <aside className="studio-rail">
              <div className="card" style={{ paddingTop: 0 }}>
                <h2 style={{ margin: "0 0 0.25rem", fontSize: "1.12rem" }}>{shown.name}</h2>
                <p style={{ margin: "0 0 0.55rem", fontSize: "0.86rem", color: "var(--ink-muted)" }}>{shown.summary}</p>
                {shown.reference && (
                  <p style={{ margin: "0 0 0.55rem", fontSize: "0.78rem", color: "var(--ink-muted)" }}>
                    <strong>Paper:</strong> {shown.reference}
                  </p>
                )}
                <p style={{ margin: "0 0 0.75rem", fontSize: "0.78rem", color: "var(--ink-muted)", overflowWrap: "anywhere" }}>
                  <strong>From:</strong>{" "}
                  <a href={shown.source.url} target="_blank" rel="noopener noreferrer">{shown.source.label}</a>
                  {shown.change && ` ${shown.change}`}
                </p>
                <div className="btn-row" style={{ marginBottom: "0.6rem" }}>
                  <a className="btn btn-sm btn-primary" href={`${root}${shown.input_file}`} download={`input.${shown.slug}`}>
                    Input file
                  </a>
                  {shown.near_axis_file && (
                    <a className="btn btn-sm" href={`${root}${shown.near_axis_file}`} download>
                      Near-axis inputs
                    </a>
                  )}
                  <a className="btn btn-sm" href={`${root}${shown.slug}.json`} download={`${shown.slug}.json`}>
                    All numbers (JSON)
                  </a>
                </div>
                <pre className="mono" style={{ fontSize: "0.76rem", margin: 0, overflowX: "auto" }}>
                  {`pip install vmex==${shown.vmex_version}\nvmex input.${shown.slug}`}
                </pre>
                <p style={{ margin: "0.75rem 0 0", fontSize: "0.78rem", color: "var(--ink-muted)" }}>
                  Solved with VMEX {shown.vmex_version}: {shown.solve.ns} flux surfaces, mpol {shown.solve.mpol}, ntor{" "}
                  {shown.solve.ntor}. Force residuals {shown.solve.fsqr.toExponential(1)},{" "}
                  {shown.solve.fsqz.toExponential(1)} and {shown.solve.fsql.toExponential(1)} (tolerance{" "}
                  {shown.solve.ftol.toExponential(0)}).
                </p>
              </div>
            </aside>

            <div style={{ display: "flex", flexDirection: "column", gap: "1rem", minWidth: 0 }}>
              <div className="card plot-first">
                <FluxSurface3D mesh={mesh} height={440} title={`${shown.name}: plasma surface coloured by |B|`} />
              </div>

              <div className="grid-4">
                <Stat label="Aspect ratio" value={m.aspect.toFixed(2)} />
                <Stat label="Volume-averaged beta" value={percent(m.beta)} />
                <Stat label="Magnetic well or hill" value={vmexWellText(m.magnetic_well)} />
                <Stat label="Field periods" value={String(m.nfp)} />
              </div>
              <div className="grid-4">
                <Stat label="Major radius (m)" value={m.major_radius.toFixed(3)} />
                <Stat label="Minor radius (m)" value={m.minor_radius.toFixed(3)} />
                <Stat
                  label={shown.family === "QI" ? "QI error" : "Symmetry error"}
                  value={errorText(shown.family, m.symmetry_error?.value ?? null)}
                />
                <Stat
                  label="Effective ripple to the power 3/2, at half the magnetic flux"
                  value={rippleText(shown.family, m.effective_ripple?.values[1] ?? null)}
                />
              </div>

              <div className="multiplot-grid">
                <PoloidalCrossSectionsCard crossSections={sections} />
                <div className="plot-card">
                  <div className="plot-card-header">
                    <span className="plot-card-title">|B| contours near the edge</span>
                    <span className="plot-card-sub">Boozer angles, one field period</span>
                  </div>
                  <BoozerContourCanvas heatmap={contour} nfp={m.nfp} height={186} />
                </div>
                <div className="plot-card">
                  <div className="plot-card-header">
                    <span className="plot-card-title">Rotational transform</span>
                  </div>
                  <TransformPlot iota={shown.iota} />
                </div>
              </div>

              <details style={{ fontSize: "0.84rem", color: "var(--ink-muted)" }}>
                <summary>How these numbers are computed</summary>
                <p>
                  All numbers come from the VMEX solve of the input file. Aspect ratio, beta, radii and rotational
                  transform (iota) are VMEX outputs. The table gives its lowest and highest value between the axis and the edge. The magnetic well is (V'(0) - V'(1)) / V'(0), where V' is the volume per
                  unit flux, so a positive value is a well.
                </p>
                <p>
                  The symmetry error for QA and QH measures how far the field strength is from the symmetry. VMEX takes
                  the average of the squared error on each of ten surfaces, and the number shown is the sum of the ten. The
                  QI error is the constructed quasi-isodynamic residual of VMEX on six surfaces. The two measures are
                  different and cannot be compared with each other.
                </p>
                <p>
                  The effective ripple is shown to the power 3/2 (epsilon_eff^(3/2)) at half the magnetic flux, computed with
                  NEO_JAX. It is shown only when it no longer changes by more than 10% with resolution. "Not given" means that
                  was not reached.
                </p>
                <p>
                  Data licence: {index.license}.{" "}
                  {shown.input_licence
                    ? `The input file of this design comes from VMEX, which has the ${shown.input_licence} licence.`
                    : "The input file of this design comes from VMEX."}
                  {shown.boundary_from && ` Its boundary comes from ${shown.boundary_from}.`}
                </p>
              </details>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
