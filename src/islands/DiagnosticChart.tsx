import { useState } from "react";

interface DiagnosticSeries {
  phi: Float64Array;
  R0: Float64Array;
  Z0: Float64Array;
  curvature: Float64Array;
  torsion: Float64Array;
  sigma: Float64Array;
  elongation: Float64Array;
  L_grad_B: Float64Array;
}

interface CrossSectionSlice {
  phiLabel: string;
  R: Float64Array;
  Z: Float64Array;
  R0: number;
  Z0: number;
}

interface DiagnosticChartProps {
  series: DiagnosticSeries;
  crossSections?: CrossSectionSlice[];
}

const METRICS: Array<{ key: keyof Omit<DiagnosticSeries, "phi">; label: string; unit: string }> = [
  { key: "elongation", label: "Elongation", unit: "1" },
  { key: "L_grad_B", label: "L_grad_B", unit: "m" },
  { key: "curvature", label: "Curvature kappa", unit: "1/m" },
  { key: "torsion", label: "Torsion tau", unit: "1/m" },
  { key: "sigma", label: "Sigma(phi)", unit: "1" },
  { key: "R0", label: "Axis R0(phi)", unit: "m" },
  { key: "Z0", label: "Axis Z0(phi)", unit: "m" },
];

export default function DiagnosticChart({ series, crossSections = [] }: DiagnosticChartProps) {
  const [selected, setSelected] = useState<keyof Omit<DiagnosticSeries, "phi">>("elongation");
  const [logY, setLogY] = useState(false);

  const rawVals = series[selected];
  const phi = series.phi;
  const n = Math.min(phi.length, rawVals.length);

  const canLog = Array.from(rawVals).every((v) => Number.isFinite(v) && v > 0);
  const useLog = logY && canLog;

  const yVals = Array.from(rawVals.subarray(0, n)).map((v) => (useLog ? Math.log10(v) : v));
  const yMin = Math.min(...yVals);
  const yMax = Math.max(...yVals);
  const ySpan = Math.max(1e-9, yMax - yMin);
  const xMin = phi[0] ?? 0;
  const xMax = phi[n - 1] ?? 1;
  const xSpan = Math.max(1e-9, xMax - xMin);

  const W = 540;
  const H = 210;
  const padL = 56;
  const padR = 16;
  const padT = 16;
  const padB = 34;

  const pts = yVals
    .map((y, i) => {
      const px = padL + ((phi[i] - xMin) / xSpan) * (W - padL - padR);
      const py = padT + (1 - (y - yMin) / ySpan) * (H - padT - padB);
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(" ");

  const activeMeta = METRICS.find((m) => m.key === selected) ?? METRICS[0];

  return (
    <div className="grid-2" style={{ alignItems: "start" }}>
      <div className="card">
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: "0.5rem",
            flexWrap: "wrap",
            marginBottom: "0.6rem",
          }}
        >
          <strong style={{ fontSize: "0.92rem" }}>1st-Order Profile Along Axis Angle (1 Period)</strong>
          <div style={{ display: "flex", gap: "0.45rem", alignItems: "center" }}>
            <label htmlFor="diag-quantity" style={{ fontSize: "0.78rem", color: "var(--ink-muted)" }}>
              Quantity
            </label>
            <select
              id="diag-quantity"
              className="select-sm"
              aria-label="Diagnostic quantity"
              value={selected}
              onChange={(e) => setSelected(e.target.value as keyof Omit<DiagnosticSeries, "phi">)}
            >
              {METRICS.map((m) => (
                <option key={m.key} value={m.key}>
                  {m.label} ({m.unit})
                </option>
              ))}
            </select>
            <button
              type="button"
              className={`btn btn-sm ${useLog ? "btn-active" : ""}`}
              aria-pressed={useLog}
              disabled={!canLog}
              onClick={() => setLogY((v) => !v)}
              title={canLog ? "Toggle log10 Y scale" : "Requires strictly positive values"}
            >
              {useLog ? "Log Y" : "Lin Y"}
            </button>
          </div>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          style={{ width: "100%", height: "auto", display: "block" }}
          role="img"
          aria-label={`${activeMeta.label} along magnetic axis angle`}
        >
          <rect x={padL} y={padT} width={W - padL - padR} height={H - padT - padB} fill="#f8fafc" stroke="#cbd5e1" />
          <polyline fill="none" stroke="#c5050c" strokeWidth="2.2" points={pts} />
          <text x={padL - 6} y={padT + 10} textAnchor="end" fontSize="11" fill="#475569" fontFamily="monospace">
            {(useLog ? Math.pow(10, yMax) : yMax).toPrecision(3)}
          </text>
          <text x={padL - 6} y={H - padB} textAnchor="end" fontSize="11" fill="#475569" fontFamily="monospace">
            {(useLog ? Math.pow(10, yMin) : yMin).toPrecision(3)}
          </text>
          <text x={padL} y={H - 10} fontSize="11" fill="#475569" fontFamily="monospace">
            0
          </text>
          <text x={W - padR} y={H - 10} textAnchor="end" fontSize="11" fill="#475569" fontFamily="monospace">
            phi = {xMax.toFixed(2)} rad
          </text>
        </svg>
      </div>

      {crossSections.length > 0 && (
        <div className="card">
          <strong style={{ fontSize: "0.92rem", display: "block", marginBottom: "0.55rem" }}>
            Frenet Normal-Plane Cross-Sections (Projected R, Z)
          </strong>
          {(() => {
            let rMin = Infinity;
            let rMax = -Infinity;
            let zMin = Infinity;
            let zMax = -Infinity;
            for (const cs of crossSections) {
              for (let i = 0; i < cs.R.length; i++) {
                if (cs.R[i] < rMin) rMin = cs.R[i];
                if (cs.R[i] > rMax) rMax = cs.R[i];
                if (cs.Z[i] < zMin) zMin = cs.Z[i];
                if (cs.Z[i] > zMax) zMax = cs.Z[i];
              }
            }
            const span = Math.max(1e-4, Math.max(rMax - rMin, zMax - zMin) * 1.18);
            const rMid = 0.5 * (rMin + rMax);
            const zMid = 0.5 * (zMin + zMax);
            const S = 220;
            const pad = 26;
            const mapR = (r: number) => pad + ((r - (rMid - span / 2)) / span) * (S - 2 * pad);
            const mapZ = (z: number) => S - pad - ((z - (zMid - span / 2)) / span) * (S - 2 * pad);
            const palette = ["#c5050c", "#0369a1", "#15803d"];

            return (
              <div style={{ display: "flex", gap: "1rem", alignItems: "center", flexWrap: "wrap" }}>
                <svg
                  viewBox={`0 0 ${S} ${S}`}
                  style={{ width: 210, maxWidth: "100%", height: "auto", flexShrink: 0 }}
                  role="img"
                  aria-label="Frenet normal-plane flux-surface cross-sections projected to cylindrical R and Z"
                >
                  <rect x={pad} y={pad} width={S - 2 * pad} height={S - 2 * pad} fill="#f8fafc" stroke="#cbd5e1" />
                  {crossSections.map((cs, idx) => {
                    const poly = Array.from(cs.R)
                      .map((r, j) => `${mapR(r).toFixed(1)},${mapZ(cs.Z[j]).toFixed(1)}`)
                      .join(" ");
                    const col = palette[idx % palette.length];
                    return (
                      <g key={cs.phiLabel}>
                        <polyline fill="none" stroke={col} strokeWidth="2.1" points={poly} />
                        <circle cx={mapR(cs.R0)} cy={mapZ(cs.Z0)} r="3" fill={col} />
                      </g>
                    );
                  })}
                  <text x={S / 2} y={S - 6} textAnchor="middle" fontSize="11" fill="#475569">
                    R (m)
                  </text>
                  <text x="12" y={S / 2} fontSize="11" fill="#475569" transform={`rotate(-90 12 ${S / 2})`}>
                    Z (m)
                  </text>
                </svg>
                <div style={{ fontSize: "0.84rem", flex: 1, minWidth: 160 }}>
                  {crossSections.map((cs, idx) => (
                    <div key={cs.phiLabel} style={{ display: "flex", alignItems: "center", gap: "0.45rem", marginBottom: "0.35rem" }}>
                      <span
                        style={{
                          width: 12,
                          height: 12,
                          borderRadius: 3,
                          background: palette[idx % palette.length],
                          display: "inline-block",
                        }}
                      />
                      <span className="mono">{cs.phiLabel}</span>
                    </div>
                  ))}
                  <p style={{ color: "var(--ink-muted)", fontSize: "0.8rem", marginTop: "0.6rem" }}>
                    First-order elliptical flux-surface cross-sections in the Frenet plane perpendicular to the magnetic axis, projected onto cylindrical (R, Z).
                  </p>
                </div>
              </div>
            );
          })()}
        </div>
      )}
    </div>
  );
}
