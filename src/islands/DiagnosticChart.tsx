import { useState } from "react";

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

interface DiagnosticChartProps {
  series: DiagnosticSeries;
  crossSections: CrossSectionSlice[];
  activeRadius?: number;
}

type PlotKey =
  | "elongation"
  | "bcuts"
  | "sigma"
  | "curvature_torsion"
  | "L_grad_B"
  | "B20"
  | "r_sing";

const SLICE_COLORS = ["#c5050c", "#1d3e6a", "#1b6b3a"];

export default function DiagnosticChart({
  series,
  crossSections,
  activeRadius,
}: DiagnosticChartProps) {
  const hasR2 = Boolean(series.r2 && series.r2.B20.length > 0);
  const [plotKey, setPlotKey] = useState<PlotKey>(hasR2 ? "B20" : "elongation");
  const [csCentered, setCsCentered] = useState<boolean>(true);

  const effectiveKey: PlotKey =
    (plotKey === "B20" || plotKey === "r_sing") && !hasR2 ? "elongation" : plotKey;

  const tabs: Array<{ key: PlotKey; label: string }> = [
    { key: "elongation", label: "Elongation" },
    { key: "bcuts", label: "|B|(phi)" },
    { key: "sigma", label: "sigma" },
    { key: "curvature_torsion", label: "kappa & tau" },
    { key: "L_grad_B", label: "L_grad_B" },
    ...(hasR2
      ? [
          { key: "B20" as PlotKey, label: "B20 (r2)" },
          { key: "r_sing" as PlotKey, label: "r_sing (r2)" },
        ]
      : []),
  ];

  const phi = series.phi;
  const n = phi.length;
  const phiMax = n > 0 ? phi[n - 1] : 1;

  type CurveSpec = { values: Float64Array; color: string; label: string; dash?: string };
  let curves: CurveSpec[] = [];
  let yUnit = "";
  let refLine: { value: number; label: string } | null = null;

  if (effectiveKey === "elongation") {
    curves = [{ values: series.elongation, color: "#c5050c", label: "Elongation" }];
  } else if (effectiveKey === "sigma") {
    curves = [{ values: series.sigma, color: "#1d3e6a", label: "sigma(phi)" }];
  } else if (effectiveKey === "L_grad_B") {
    curves = [{ values: series.L_grad_B, color: "#1b6b3a", label: "L_grad_B" }];
    yUnit = "m";
  } else if (effectiveKey === "curvature_torsion") {
    curves = [
      { values: series.curvature, color: "#c5050c", label: "Curvature kappa" },
      { values: series.torsion, color: "#1d3e6a", label: "Torsion tau", dash: "4 3" },
    ];
    yUnit = "1/m";
  } else if (effectiveKey === "bcuts" && series.B0Profile && series.bSurfOut && series.bSurfIn) {
    curves = [
      { values: series.B0Profile, color: "#17191c", label: "Axis B0(phi)" },
      { values: series.bSurfOut, color: "#c5050c", label: "Surface |B| (theta=0)", dash: "4 2" },
      { values: series.bSurfIn, color: "#1d3e6a", label: "Surface |B| (theta=pi)", dash: "2 2" },
    ];
    yUnit = "T";
  } else if (effectiveKey === "B20" && series.r2) {
    curves = [{ values: series.r2.B20, color: "#c5050c", label: "B20(phi)" }];
    refLine = { value: series.r2.B20_mean, label: `mean ${series.r2.B20_mean.toFixed(3)} T/m^2` };
    yUnit = "T/m^2";
  } else if (effectiveKey === "r_sing" && series.r2) {
    curves = [{ values: series.r2.r_singularity_vs_varphi, color: "#1d3e6a", label: "r_sing(phi)" }];
    if (activeRadius !== undefined) {
      refLine = { value: activeRadius, label: `active r = ${activeRadius.toFixed(3)} m` };
    }
    yUnit = "m";
  } else {
    curves = [{ values: series.elongation, color: "#c5050c", label: "Elongation" }];
  }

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

  const W = 440;
  const H = 225;
  const pL = 52;
  const pR = 14;
  const pT = 14;
  const pB = 30;
  const pw = W - pL - pR;
  const ph = H - pT - pB;

  const mapX = (x: number) => pL + (phiMax > 0 ? (x / phiMax) * pw : 0);
  const mapY = (y: number) => pT + ph - ((y - yMin) / (yMax - yMin)) * ph;

  // Cross-section bounding box (equal aspect), centered on local axis (R-R0, Z-Z0) or lab (R, Z)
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
  if (csCentered) {
    const halfMax = Math.max(
      1e-4,
      Math.abs(xMin),
      Math.abs(xMax),
      Math.abs(zMin),
      Math.abs(zMax)
    ) * 1.18;
    xMin = -halfMax;
    xMax = halfMax;
    zMin = -halfMax;
    zMax = halfMax;
  }
  const spanRZ = Math.max(1e-4, xMax - xMin, zMax - zMin) * (csCentered ? 1.0 : 1.18);
  const rMid = 0.5 * (xMin + xMax);
  const zMid = 0.5 * (zMin + zMax);
  const CSW = 300;
  const CSH = 225;
  const csPadT = 14;
  const csPadB = 30;
  const csSize = CSH - csPadT - csPadB;
  const csLeft = (CSW - csSize) * 0.5;
  const csX = (r: number) => csLeft + ((r - (rMid - spanRZ * 0.5)) / spanRZ) * csSize;
  const csY = (z: number) => csPadT + csSize - ((z - (zMid - spanRZ * 0.5)) / spanRZ) * csSize;

  return (
    <div
      className="grid-2"
      style={{
        alignItems: "start",
        paddingTop: "1.25rem",
        borderTop: "1px solid var(--rule)",
      }}
    >
      <div>
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            justifyContent: "space-between",
            alignItems: "baseline",
            gap: "0.45rem 0.75rem",
            marginBottom: "0.55rem",
          }}
        >
          <span style={{ fontFamily: "var(--display)", fontSize: "0.98rem", fontWeight: 500 }}>
            Toroidal Profile (1 field period)
          </span>
        </div>

        <div
          role="tablist"
          aria-label="Diagnostic profile quantity"
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: "0.35rem 0.85rem",
            marginBottom: "0.55rem",
            borderBottom: "1px solid var(--rule)",
            paddingBottom: "0.35rem",
          }}
        >
          {tabs.map((t) => {
            const active = t.key === effectiveKey;
            return (
              <button
                key={t.key}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setPlotKey(t.key)}
                style={{
                  background: "none",
                  border: "none",
                  padding: "0.1rem 0 0.25rem",
                  cursor: "pointer",
                  fontFamily: "var(--sans)",
                  fontSize: "0.78rem",
                  color: active ? "var(--ink)" : "var(--ink-muted)",
                  fontWeight: active ? 600 : 400,
                  borderBottom: active ? "2px solid var(--accent)" : "2px solid transparent",
                  marginBottom: "-0.38rem",
                }}
              >
                {t.label}
              </button>
            );
          })}
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          style={{ width: "100%", height: "auto", display: "block", background: "#faf9f6" }}
          role="img"
          aria-label={`Toroidal profile plot of ${effectiveKey}`}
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
                  {Math.abs(yVal) >= 100 || (Math.abs(yVal) > 0 && Math.abs(yVal) < 0.01)
                    ? yVal.toExponential(1)
                    : yVal.toFixed(2)}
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
                strokeWidth="1.1"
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
                strokeWidth="1.75"
                strokeDasharray={c.dash}
                points={pts.join(" ")}
              />
            );
          })}

          <text
            x={pL + pw * 0.5}
            y={H - 6}
            textAnchor="middle"
            fontSize="9.5"
            fontFamily="ui-monospace, monospace"
            fill="#5a616d"
          >
            Toroidal angle phi [0, 2pi/nfp]{yUnit ? ` (${yUnit})` : ""}
          </text>
        </svg>

        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: "0.9rem",
            marginTop: "0.4rem",
            fontSize: "0.76rem",
            color: "var(--ink-muted)",
          }}
        >
          {curves.map((c) => (
            <span key={c.label} style={{ display: "inline-flex", alignItems: "center", gap: "0.3rem" }}>
              <span
                style={{
                  display: "inline-block",
                  width: 12,
                  height: 2,
                  background: c.color,
                }}
              />
              {c.label}
            </span>
          ))}
        </div>
      </div>

      <div>
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            justifyContent: "space-between",
            alignItems: "baseline",
            gap: "0.5rem",
            marginBottom: "0.55rem",
          }}
        >
          <span style={{ fontFamily: "var(--display)", fontSize: "0.98rem", fontWeight: 500 }}>
            Poloidal Cross-Sections
          </span>
        </div>

        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: "0.85rem",
            marginBottom: "0.55rem",
            borderBottom: "1px solid var(--rule)",
            paddingBottom: "0.35rem",
          }}
        >
          <button
            type="button"
            onClick={() => setCsCentered(true)}
            style={{
              background: "none",
              border: "none",
              padding: "0.1rem 0 0.25rem",
              cursor: "pointer",
              fontFamily: "var(--sans)",
              fontSize: "0.78rem",
              color: csCentered ? "var(--ink)" : "var(--ink-muted)",
              fontWeight: csCentered ? 600 : 400,
              borderBottom: csCentered ? "2px solid var(--accent)" : "2px solid transparent",
              marginBottom: "-0.38rem",
            }}
          >
            Axis-Centered (R - R0, Z - Z0)
          </button>
          <button
            type="button"
            onClick={() => setCsCentered(false)}
            style={{
              background: "none",
              border: "none",
              padding: "0.1rem 0 0.25rem",
              cursor: "pointer",
              fontFamily: "var(--sans)",
              fontSize: "0.78rem",
              color: !csCentered ? "var(--ink)" : "var(--ink-muted)",
              fontWeight: !csCentered ? 600 : 400,
              borderBottom: !csCentered ? "2px solid var(--accent)" : "2px solid transparent",
              marginBottom: "-0.38rem",
            }}
          >
            Lab Frame (R, Z)
          </button>
        </div>

        <svg
          viewBox={`0 0 ${CSW} ${CSH}`}
          style={{ width: "100%", height: "auto", display: "block", background: "#faf9f6" }}
          role="img"
          aria-label="Poloidal cross-section cuts at three toroidal angles"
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
                <polyline fill="none" stroke={col} strokeWidth="1.9" points={pts.join(" ")} />
                <circle cx={csX(cs.R0 - rOff)} cy={csY(cs.Z0 - zOff)} r="2.4" fill={col} />
              </g>
            );
          })}
          <text
            x={CSW * 0.5}
            y={CSH - 6}
            textAnchor="middle"
            fontSize="9.5"
            fontFamily="ui-monospace, monospace"
            fill="#5a616d"
          >
            {csCentered ? "dR [m] vs dZ [m] (equal aspect)" : "R [m] vs Z [m] (equal aspect)"}
          </text>
        </svg>

        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: "0.85rem",
            marginTop: "0.4rem",
            fontSize: "0.76rem",
            color: "var(--ink-muted)",
          }}
        >
          {crossSections.map((cs, idx) => (
            <span key={cs.phiLabel} style={{ display: "inline-flex", alignItems: "center", gap: "0.3rem" }}>
              <span
                style={{
                  display: "inline-block",
                  width: 10,
                  height: 2,
                  background: SLICE_COLORS[idx % SLICE_COLORS.length],
                }}
              />
              <span className="mono">{cs.phiLabel}</span>
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
