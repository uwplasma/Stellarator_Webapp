import { useState } from "react";
import type { BoozerHeatmap } from "../lib/nearAxisMath";
import BoozerContourCanvas from "./BoozerContourCanvas";

export interface DiagnosticSeries {
  phi: Float64Array;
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
    r_singularity: number;
    r_singularity_vs_varphi: Float64Array;
  } | null;
}

export interface CrossSectionSlice {
  phiLabel: string;
  phi: number;
  R: Float64Array;
  Z: Float64Array;
  R0: number;
  Z0: number;
}

export interface DiagnosticBoozerPanel {
  heatmap: BoozerHeatmap | null;
  nfp: number;
  iota?: number;
  caption?: string;
}

interface DiagnosticChartProps {
  series: DiagnosticSeries;
  crossSections: CrossSectionSlice[];
  activeRadius?: number;
  boozer?: DiagnosticBoozerPanel;
}

type CurveSpec = { values: Float64Array; color: string; label: string; dash?: string };

const SLICE_COLORS = ["#c5050c", "#1d3e6a", "#1b6b3a"];

/** Format SVG y-axis tick labels, snapping near-zero floating-point noise (e.g. 1.1e-15) cleanly to "0". */
export function formatAxisTick(val: number, span: number): string {
  const zeroTol = Math.max(1e-12, 1e-9 * Math.abs(span));
  if (Math.abs(val) <= zeroTol) return "0";
  if (Math.abs(val) >= 100 || Math.abs(val) < 0.01) return val.toExponential(1);
  return val.toFixed(2);
}

function LinePlotCard({
  title,
  subtitle,
  phi,
  curves,
  yLabel,
  refLine = null,
}: {
  title: string;
  subtitle?: string;
  phi: Float64Array;
  curves: CurveSpec[];
  yLabel: string;
  refLine?: { value: number; label: string } | null;
}) {
  const n = phi.length;
  const phiMax = n > 0 ? phi[n - 1] : 1;

  let yMin = Number.POSITIVE_INFINITY;
  let yMax = Number.NEGATIVE_INFINITY;
  for (const c of curves) {
    for (let i = 0; i < c.values.length; i++) {
      const v = c.values[i];
      if (!Number.isFinite(v)) continue;
      if (v < yMin) yMin = v;
      if (v > yMax) yMax = v;
    }
  }
  if (refLine && Number.isFinite(refLine.value)) {
    yMin = Math.min(yMin, refLine.value);
    yMax = Math.max(yMax, refLine.value);
  }
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
    yMin = 0;
    yMax = 1;
  }
  if (Math.abs(yMax - yMin) < 1e-9) {
    yMin -= 0.1;
    yMax += 0.1;
  }
  const padY = 0.08 * (yMax - yMin);
  yMin -= padY;
  yMax += padY;

  const W = 420;
  const H = 198;
  const pL = 64;
  const pR = 12;
  const pT = 12;
  const pB = 28;
  const pw = W - pL - pR;
  const ph = H - pT - pB;

  const mapX = (x: number) => pL + (phiMax > 0 ? (x / phiMax) * pw : 0);
  const mapY = (y: number) => pT + ph - ((y - yMin) / (yMax - yMin)) * ph;

  return (
    <div className="plot-card">
      <div className="plot-card-header">
        <span className="plot-card-title">{title}</span>
        {subtitle && <span className="plot-card-sub">{subtitle}</span>}
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        style={{ width: "100%", height: "auto", display: "block", background: "#faf9f6", borderRadius: 3 }}
        role="img"
        aria-label={`Toroidal profile plot: ${title}`}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const yVal = yMin + frac * (yMax - yMin);
          const yPos = mapY(yVal);
          return (
            <g key={frac}>
              <line x1={pL} y1={yPos} x2={W - pR} y2={yPos} stroke="#e5e3dc" strokeWidth="1" />
              <text
                x={pL - 6}
                y={yPos + 3}
                textAnchor="end"
                fontSize="9"
                fontFamily="ui-monospace, monospace"
                fill="#5a616d"
              >
                {formatAxisTick(yVal, yMax - yMin)}
              </text>
            </g>
          );
        })}
        <rect x={pL} y={pT} width={pw} height={ph} fill="none" stroke="#cfccc2" strokeWidth="1" />

        {refLine && Number.isFinite(refLine.value) && (
          <g>
            <line
              x1={pL}
              y1={mapY(refLine.value)}
              x2={W - pR}
              y2={mapY(refLine.value)}
              stroke="#5a616d"
              strokeWidth="1.15"
              strokeDasharray="4 3"
            />
            <text
              x={W - pR - 4}
              y={Math.max(pT + 10, mapY(refLine.value) - 4)}
              textAnchor="end"
              fontSize="8.5"
              fontFamily="ui-monospace, monospace"
              fill="#5a616d"
            >
              {refLine.label}
            </text>
          </g>
        )}

        {curves.map((c) => {
          const pts: string[] = [];
          for (let i = 0; i < Math.min(n, c.values.length); i++) {
            const v = c.values[i];
            if (!Number.isFinite(v)) continue;
            pts.push(`${mapX(phi[i]).toFixed(1)},${mapY(v).toFixed(1)}`);
          }
          return (
            <polyline
              key={c.label}
              fill="none"
              stroke={c.color}
              strokeWidth="1.8"
              strokeDasharray={c.dash}
              points={pts.join(" ")}
            />
          );
        })}

        <text
          x={pL + pw * 0.5}
          y={H - 6}
          textAnchor="middle"
          fontSize="9"
          fontFamily="ui-monospace, monospace"
          fill="#5a616d"
        >
          Toroidal angle phi [0, 2pi/nfp]
        </text>
        <text
          transform={`translate(10 ${pT + ph * 0.5}) rotate(-90)`}
          textAnchor="middle"
          fontSize="9"
          fontFamily="ui-monospace, monospace"
          fill="#5a616d"
        >
          {yLabel}
        </text>
      </svg>

      <div className="plot-legend">
        {curves.map((c) => (
          <span key={c.label} className="plot-legend-item">
            <span
              style={{
                display: "inline-block",
                width: 12,
                height: 2.5,
                background: c.color,
              }}
            />
            {c.label}
          </span>
        ))}
      </div>
    </div>
  );
}

export function PoloidalCrossSectionsCard({
  crossSections,
}: {
  crossSections: CrossSectionSlice[];
}) {
  const [csCentered, setCsCentered] = useState<boolean>(true);

  let xMin = Number.POSITIVE_INFINITY;
  let xMax = Number.NEGATIVE_INFINITY;
  let zMin = Number.POSITIVE_INFINITY;
  let zMax = Number.NEGATIVE_INFINITY;
  for (const cs of crossSections) {
    const rOff = csCentered ? cs.R0 : 0;
    const zOff = csCentered ? cs.Z0 : 0;
    for (let i = 0; i < cs.R.length; i++) {
      const rx = cs.R[i] - rOff;
      const zx = cs.Z[i] - zOff;
      if (rx < xMin) xMin = rx;
      if (rx > xMax) xMax = rx;
      if (zx < zMin) zMin = zx;
      if (zx > zMax) zMax = zx;
    }
  }
  if (!Number.isFinite(xMin) || !Number.isFinite(xMax)) {
    xMin = -0.1;
    xMax = 0.1;
    zMin = -0.1;
    zMax = 0.1;
  }
  if (csCentered) {
    const halfMax =
      Math.max(1e-4, Math.abs(xMin), Math.abs(xMax), Math.abs(zMin), Math.abs(zMax)) * 1.18;
    xMin = -halfMax;
    xMax = halfMax;
    zMin = -halfMax;
    zMax = halfMax;
  }
  const spanRZ = Math.max(1e-4, xMax - xMin, zMax - zMin) * (csCentered ? 1.0 : 1.18);
  const rMid = 0.5 * (xMin + xMax);
  const zMid = 0.5 * (zMin + zMax);
  const CSW = 360;
  const CSH = 198;
  const csPadT = 12;
  const csPadB = 28;
  const csSize = CSH - csPadT - csPadB;
  const csLeft = (CSW - csSize) * 0.5;
  const csX = (r: number) => csLeft + ((r - (rMid - spanRZ * 0.5)) / spanRZ) * csSize;
  const csY = (z: number) => csPadT + csSize - ((z - (zMid - spanRZ * 0.5)) / spanRZ) * csSize;

  return (
    <div className="plot-card">
      <div className="plot-card-header">
        <span className="plot-card-title">Poloidal Cross-Sections</span>
        <div className="btn-row" role="group" aria-label="Cross-section frame">
          <button
            type="button"
            className={`btn btn-xs ${csCentered ? "btn-active" : ""}`}
            aria-pressed={csCentered}
            onClick={() => setCsCentered(true)}
          >
            Axis-Centered
          </button>
          <button
            type="button"
            className={`btn btn-xs ${!csCentered ? "btn-active" : ""}`}
            aria-pressed={!csCentered}
            onClick={() => setCsCentered(false)}
          >
            Lab (R, Z)
          </button>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${CSW} ${CSH}`}
        style={{ width: "100%", height: "auto", display: "block", background: "#faf9f6", borderRadius: 3 }}
        role="img"
        aria-label="Poloidal cross-section cuts at multiple toroidal angles"
      >
        <rect
          x={csLeft}
          y={csPadT}
          width={csSize}
          height={csSize}
          fill="none"
          stroke="#cfccc2"
          strokeWidth="1"
        />
        {csCentered && (
          <g>
            <line
              x1={csLeft}
              y1={csY(0)}
              x2={csLeft + csSize}
              y2={csY(0)}
              stroke="#e5e3dc"
              strokeWidth="1"
            />
            <line
              x1={csX(0)}
              y1={csPadT}
              x2={csX(0)}
              y2={csPadT + csSize}
              stroke="#e5e3dc"
              strokeWidth="1"
            />
          </g>
        )}
        <text
          x={csLeft - 5}
          y={csPadT + 8}
          textAnchor="end"
          fontSize="8.5"
          fontFamily="ui-monospace, monospace"
          fill="#5a616d"
        >
          {(zMid + 0.5 * spanRZ).toFixed(2)}
        </text>
        <text
          x={csLeft - 5}
          y={csPadT + csSize}
          textAnchor="end"
          fontSize="8.5"
          fontFamily="ui-monospace, monospace"
          fill="#5a616d"
        >
          {(zMid - 0.5 * spanRZ).toFixed(2)}
        </text>
        {crossSections.map((cs, idx) => {
          const rOff = csCentered ? cs.R0 : 0;
          const zOff = csCentered ? cs.Z0 : 0;
          const pts: string[] = [];
          for (let i = 0; i < cs.R.length; i++) {
            pts.push(`${csX(cs.R[i] - rOff).toFixed(1)},${csY(cs.Z[i] - zOff).toFixed(1)}`);
          }
          const col = SLICE_COLORS[idx % SLICE_COLORS.length];
          return (
            <g key={cs.phiLabel}>
              <polyline fill="none" stroke={col} strokeWidth="2.0" points={pts.join(" ")} />
              <circle cx={csX(cs.R0 - rOff)} cy={csY(cs.Z0 - zOff)} r="2.5" fill={col} />
            </g>
          );
        })}
        <text
          x={CSW * 0.5}
          y={CSH - 6}
          textAnchor="middle"
          fontSize="9"
          fontFamily="ui-monospace, monospace"
          fill="#5a616d"
        >
          {csCentered ? "dR [m] vs dZ [m] (equal aspect)" : "R [m] vs Z [m] (equal aspect)"}
        </text>
      </svg>

      <div className="plot-legend">
        {crossSections.map((cs, idx) => (
          <span key={cs.phiLabel} className="plot-legend-item">
            <span
              style={{
                display: "inline-block",
                width: 10,
                height: 2.5,
                background: SLICE_COLORS[idx % SLICE_COLORS.length],
              }}
            />
            <span className="mono">{cs.phiLabel}</span>
          </span>
        ))}
      </div>
    </div>
  );
}

export default function DiagnosticChart({
  series,
  crossSections,
  activeRadius,
  boozer,
}: DiagnosticChartProps) {
  const hasR2 = Boolean(series.r2 && series.r2.B20.length > 0);
  const hasBCuts = Boolean(series.B0Profile && series.bSurfOut && series.bSurfIn);

  return (
    <section
      aria-label="Stellarator diagnostic multi-plot grid"
      style={{ paddingTop: "1.15rem", borderTop: "1px solid var(--rule)" }}
    >
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "baseline",
          gap: "0.4rem 0.75rem",
          marginBottom: "0.85rem",
        }}
      >
        <h2 style={{ margin: 0, fontSize: "1.08rem", fontWeight: 600 }}>
          Physics Diagnostics Overview (1 Field Period)
        </h2>
        <span style={{ fontSize: "0.8rem", color: "var(--ink-muted)" }}>
          All key cross-sections, field profiles, and geometric diagnostics shown side by side
        </span>
      </div>

      <div className="multiplot-grid">
        <PoloidalCrossSectionsCard crossSections={crossSections} />

        {boozer && boozer.heatmap ? (
          <div className="plot-card">
            <div className="plot-card-header">
              <span className="plot-card-title">Boozer |B| Contours</span>
              <span className="plot-card-sub">Confinement symmetry map</span>
            </div>
            <BoozerContourCanvas
              heatmap={boozer.heatmap}
              nfp={boozer.nfp}
              iota={boozer.iota}
              height={186}
              caption={boozer.caption}
            />
          </div>
        ) : hasBCuts && series.B0Profile && series.bSurfOut && series.bSurfIn ? (
          <LinePlotCard
            title="Magnetic Field Strength |B|(phi)"
            subtitle="Axis & surface cuts"
            phi={series.phi}
            yLabel="|B| (T)"
            curves={[
              { values: series.B0Profile, color: "#17191c", label: "Axis B0(phi)" },
              { values: series.bSurfOut, color: "#c5050c", label: "Outboard (theta=0)", dash: "4 2" },
              { values: series.bSurfIn, color: "#1d3e6a", label: "Inboard (theta=pi)", dash: "2 2" },
            ]}
          />
        ) : null}

        {boozer && boozer.heatmap && hasBCuts && series.B0Profile && series.bSurfOut && series.bSurfIn && (
          <LinePlotCard
            title="Magnetic Field Strength |B|(phi)"
            subtitle="Axis & surface cuts"
            phi={series.phi}
            yLabel="|B| (T)"
            curves={[
              { values: series.B0Profile, color: "#17191c", label: "Axis B0(phi)" },
              { values: series.bSurfOut, color: "#c5050c", label: "Outboard (theta=0)", dash: "4 2" },
              { values: series.bSurfIn, color: "#1d3e6a", label: "Inboard (theta=pi)", dash: "2 2" },
            ]}
          />
        )}

        <LinePlotCard
          title="Flux-Surface Elongation"
          yLabel="Elongation"
          subtitle="Cross-section shaping"
          phi={series.phi}
          curves={[{ values: series.elongation, color: "#c5050c", label: "Elongation" }]}
        />

        <LinePlotCard
          title="Axis Curvature & Torsion"
          subtitle="Magnetic axis geometry"
          phi={series.phi}
          yLabel="kappa, tau (1/m)"
          curves={[
            { values: series.curvature, color: "#c5050c", label: "Curvature kappa" },
            { values: series.torsion, color: "#1d3e6a", label: "Torsion tau", dash: "4 3" },
          ]}
        />

        <LinePlotCard
          title="Field-Gradient Length"
          subtitle="Coil complexity indicator"
          phi={series.phi}
          yLabel="L_grad_B (m)"
          curves={[{ values: series.L_grad_B, color: "#1b6b3a", label: "Field-gradient length" }]}
        />

        <LinePlotCard
          title="Shaping Twist sigma(phi)"
          yLabel="sigma"
          subtitle="Flux-surface rotation"
          phi={series.phi}
          curves={[{ values: series.sigma, color: "#1d3e6a", label: "sigma(phi)" }]}
        />

        {hasR2 && series.r2 && (
          <>
            <LinePlotCard
              title="2nd-Order Field Uniformity B20(phi)"
              subtitle={`variation ${series.r2.B20_variation.toFixed(4)} T/m^2`}
              phi={series.phi}
              yLabel="B20 (T/m^2)"
              curves={[{ values: series.r2.B20, color: "#c5050c", label: "B20(phi)" }]}
              refLine={{
                value: series.r2.B20_mean,
                label: `mean ${series.r2.B20_mean.toFixed(3)} T/m^2`,
              }}
            />
            <LinePlotCard
              title="Singularity Radius r_sing(phi)"
              subtitle={`min ${series.r2.r_singularity.toFixed(4)} m`}
              phi={series.phi}
              yLabel="r_sing (m)"
              curves={[
                { values: series.r2.r_singularity_vs_varphi, color: "#1d3e6a", label: "r_sing(phi)" },
              ]}
              refLine={
                activeRadius !== undefined
                  ? { value: activeRadius, label: `active r = ${activeRadius.toFixed(3)} m` }
                  : null
              }
            />
          </>
        )}
      </div>
    </section>
  );
}
