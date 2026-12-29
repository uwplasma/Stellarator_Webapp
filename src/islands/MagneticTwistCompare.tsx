import { useState } from "react";

export default function MagneticTwistCompare() {
  const [open, setOpen] = useState(false);
  const [phiFrac, setPhiFrac] = useState(0.25);

  const phiRad = phiFrac * 2 * Math.PI;
  const nTheta = 64;

  const tokPoints: string[] = [];
  for (let i = 0; i <= nTheta; i++) {
    const t = (2 * Math.PI * i) / nTheta;
    const R = 1.0 + 0.32 * Math.cos(t + 0.35 * Math.sin(t));
    const Z = 0.48 * Math.sin(t);
    const x = 110 + (R - 1.0) * 140;
    const y = 100 - Z * 140;
    tokPoints.push(`${x.toFixed(1)},${y.toFixed(1)}`);
  }

  const stelPoints: string[] = [];
  const rot = 0.5 * phiRad;
  const shiftR = 0.12 * Math.cos(phiRad);
  const shiftZ = 0.1 * Math.sin(phiRad);
  for (let i = 0; i <= nTheta; i++) {
    const t = (2 * Math.PI * i) / nTheta;
    const u = 0.44 * Math.cos(t) - 0.08 * Math.cos(2 * t) * Math.cos(phiRad);
    const v = 0.2 * Math.sin(t);
    const dR = u * Math.cos(rot) - v * Math.sin(rot) + shiftR;
    const dZ = u * Math.sin(rot) + v * Math.cos(rot) + shiftZ;
    const x = 110 + dR * 140;
    const y = 100 - dZ * 140;
    stelPoints.push(`${x.toFixed(1)},${y.toFixed(1)}`);
  }

  const axX = 110 + shiftR * 140;
  const axY = 100 - shiftZ * 140;

  return (
    <div className="card" style={{ marginBottom: "1rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
        <div>
          <strong>Magnetic Twist Primer: Tokamak vs Stellarator</strong>
          <span style={{ color: "var(--ink-muted)", fontSize: "0.86rem", marginLeft: "0.6rem" }}>
            How 3D boundary shaping creates rotational transform iota without a large ohmic current
          </span>
        </div>
        <button
          type="button"
          className={`btn btn-sm ${open ? "btn-active" : ""}`}
          aria-pressed={open}
          onClick={() => setOpen((v) => !v)}
        >
          {open ? "Hide Interactive Primer" : "Show Interactive Primer"}
        </button>
      </div>

      {open && (
        <div style={{ marginTop: "0.9rem" }}>
          <div className="slider-row" style={{ maxWidth: 520 }}>
            <label htmlFor="twist-phi">Toroidal angle</label>
            <input
              id="twist-phi"
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={phiFrac}
              onChange={(e) => setPhiFrac(Number(e.target.value))}
            />
            <span className="mono">{(phiFrac * 360).toFixed(0)} deg</span>
          </div>

          <div className="grid-2" style={{ marginTop: "0.75rem" }}>
            <div className="stat-card" style={{ display: "flex", gap: "1rem", alignItems: "center", flexWrap: "wrap" }}>
              <svg viewBox="0 0 220 200" style={{ width: 170, maxWidth: "100%", height: "auto", flexShrink: 0 }} role="img" aria-label="Axisymmetric tokamak cross-section">
                <rect x="6" y="6" width="208" height="188" rx="8" fill="#0f172a" />
                <polygon points={tokPoints.join(" ")} fill="rgba(56,189,248,0.22)" stroke="#38bdf8" strokeWidth="2.5" />
                <circle cx="110" cy="100" r="4" fill="#f8fafc" />
                <text x="110" y="184" textAnchor="middle" fill="#cbd5e1" fontSize="11">
                  Tokamak (axisymmetric + plasma current)
                </text>
              </svg>
              <div style={{ fontSize: "0.86rem", flex: 1, minWidth: 160 }}>
                <strong>Tokamak Cross-Section</strong>
                <p style={{ margin: "0.35rem 0 0", color: "var(--ink-muted)" }}>
                  The shape is identical at every toroidal angle. Rotational transform comes from driving a large toroidal current through the plasma.
                </p>
              </div>
            </div>

            <div className="stat-card" style={{ display: "flex", gap: "1rem", alignItems: "center", flexWrap: "wrap" }}>
              <svg viewBox="0 0 220 200" style={{ width: 170, maxWidth: "100%", height: "auto", flexShrink: 0 }} role="img" aria-label="Rotating 3D stellarator cross-section">
                <rect x="6" y="6" width="208" height="188" rx="8" fill="#0f172a" />
                <polygon points={stelPoints.join(" ")} fill="rgba(248,113,113,0.24)" stroke="#f87171" strokeWidth="2.5" />
                <circle cx={axX} cy={axY} r="4" fill="#facc15" />
                <text x="110" y="184" textAnchor="middle" fill="#cbd5e1" fontSize="11">
                  Stellarator (3D rotating shaping)
                </text>
              </svg>
              <div style={{ fontSize: "0.86rem", flex: 1, minWidth: 160 }}>
                <strong>Stellarator Cross-Section</strong>
                <p style={{ margin: "0.35rem 0 0", color: "var(--ink-muted)" }}>
                  Both the magnetic axis and the elongated flux surface rotate across each field period, twisting field lines with external 3D coils.
                </p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
