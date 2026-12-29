import { useEffect, useRef } from "react";
import type { BoozerHeatmap } from "../lib/nearAxisMath";

interface BoozerContourCanvasProps {
  heatmap: BoozerHeatmap | null;
  nfp: number;
  iota?: number;
  height?: number;
  caption?: string;
}

function viridisRgb(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  if (x < 0.33) {
    const u = x / 0.33;
    return [Math.round((0.16 + 0.04 * u) * 255), Math.round((0.14 + 0.34 * u) * 255), Math.round((0.48 + 0.14 * u) * 255)];
  }
  if (x < 0.66) {
    const u = (x - 0.33) / 0.33;
    return [Math.round((0.2 + 0.32 * u) * 255), Math.round((0.48 + 0.27 * u) * 255), Math.round((0.62 - 0.2 * u) * 255)];
  }
  const u = (x - 0.66) / 0.34;
  return [Math.round((0.52 + 0.46 * u) * 255), Math.round((0.75 + 0.16 * u) * 255), Math.round((0.42 - 0.28 * u) * 255)];
}

export default function BoozerContourCanvas({
  heatmap,
  nfp,
  iota,
  height = 200,
  caption,
}: BoozerContourCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !heatmap) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const W = 320;
    const H = height;
    canvas.width = W;
    canvas.height = H;

    const padL = 34;
    const padR = 12;
    const padT = 10;
    const padB = 24;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, W, H);

    // Draw pixel heatmap into offscreen canvas then scale smoothly
    const off = document.createElement("canvas");
    off.width = heatmap.nPhi;
    off.height = heatmap.nTheta;
    const offCtx = off.getContext("2d");
    if (!offCtx) return;

    const img = offCtx.createImageData(heatmap.nPhi, heatmap.nTheta);
    const span = Math.max(1e-6, heatmap.bMax - heatmap.bMin);
    for (let it = 0; it < heatmap.nTheta; it++) {
      const yRow = heatmap.nTheta - 1 - it; // theta = 0 at bottom
      for (let ip = 0; ip < heatmap.nPhi; ip++) {
        const val = heatmap.values[it * heatmap.nPhi + ip];
        const [r, g, b] = viridisRgb((val - heatmap.bMin) / span);
        const p = (yRow * heatmap.nPhi + ip) * 4;
        img.data[p] = r;
        img.data[p + 1] = g;
        img.data[p + 2] = b;
        img.data[p + 3] = 255;
      }
    }
    offCtx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, padL, padT, plotW, plotH);

    // Draw crisp iso-|B| contour lines via marching segments
    const nLevels = 9;
    ctx.strokeStyle = "rgba(15, 23, 42, 0.58)";
    ctx.lineWidth = 0.9;
    const nP = heatmap.nPhi;
    const nT = heatmap.nTheta;
    const dx = plotW / nP;
    const dy = plotH / nT;

    for (let lv = 1; lv < nLevels; lv++) {
      const level = heatmap.bMin + (lv / nLevels) * span;
      ctx.beginPath();
      for (let it = 0; it < nT - 1; it++) {
        for (let ip = 0; ip < nP - 1; ip++) {
          const v00 = heatmap.values[it * nP + ip];
          const v10 = heatmap.values[it * nP + (ip + 1)];
          const v11 = heatmap.values[(it + 1) * nP + (ip + 1)];
          const v01 = heatmap.values[(it + 1) * nP + ip];
          const pts: Array<[number, number]> = [];
          const interp = (a: number, b: number) => (level - a) / (b - a);
          if ((v00 < level) !== (v10 < level)) {
            pts.push([padL + (ip + interp(v00, v10)) * dx, padT + (nT - 1 - it) * dy]);
          }
          if ((v10 < level) !== (v11 < level)) {
            pts.push([padL + (ip + 1) * dx, padT + (nT - 1 - (it + interp(v10, v11))) * dy]);
          }
          if ((v01 < level) !== (v11 < level)) {
            pts.push([padL + (ip + interp(v01, v11)) * dx, padT + (nT - 1 - (it + 1)) * dy]);
          }
          if ((v00 < level) !== (v01 < level)) {
            pts.push([padL + ip * dx, padT + (nT - 1 - (it + interp(v00, v01))) * dy]);
          }
          if (pts.length >= 2) {
            ctx.moveTo(pts[0][0], pts[0][1]);
            ctx.lineTo(pts[1][0], pts[1][1]);
          }
        }
      }
      ctx.stroke();
    }

    // Optional field-line trajectory overlay (slope = iota)
    if (iota !== undefined && Number.isFinite(iota)) {
      const period = (2 * Math.PI) / nfp;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      let started = false;
      let prevTh = 0;
      for (let k = 0; k <= 80; k++) {
        const u = k / 80;
        const vp = u * period;
        let th = (Math.PI + iota * (vp - 0.5 * period)) % (2 * Math.PI);
        if (th < 0) th += 2 * Math.PI;
        const x = padL + u * plotW;
        const y = padT + (1 - th / (2 * Math.PI)) * plotH;
        if (!started || Math.abs(th - prevTh) > Math.PI) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
        prevTh = th;
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Axes frame and labels
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);

    ctx.fillStyle = "#cbd5e1";
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText("0", padL, H - 8);
    ctx.fillText(`pi/${nfp}`, padL + plotW * 0.5, H - 8);
    ctx.fillText(`2pi/${nfp}`, padL + plotW - 10, H - 8);
    ctx.textAlign = "right";
    ctx.fillText("2pi", padL - 4, padT + 9);
    ctx.fillText("pi", padL - 4, padT + plotH * 0.5 + 3);
    ctx.fillText("0", padL - 4, padT + plotH);
  }, [heatmap, nfp, iota, height]);

  return (
    <div>
      <canvas
        ref={canvasRef}
        style={{ width: "100%", height, display: "block", borderRadius: 6 }}
        aria-label="Boozer magnetic field strength contours over one field period"
      />
      {heatmap && (
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            fontSize: "0.74rem",
            color: "var(--ink-muted)",
            marginTop: "0.3rem",
          }}
        >
          <span className="mono">{heatmap.bMin.toFixed(3)} T</span>
          <span>Boozer |B|(theta_B, varphi)</span>
          <span className="mono">{heatmap.bMax.toFixed(3)} T</span>
        </div>
      )}
      {caption && (
        <p style={{ margin: "0.25rem 0 0", fontSize: "0.76rem", color: "var(--ink-muted)" }}>
          {caption}
        </p>
      )}
    </div>
  );
}
