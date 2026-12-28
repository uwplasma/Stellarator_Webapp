import { useEffect, useRef, type MouseEvent } from "react";

export interface ScatterBuffers {
  x: Float32Array;
  y: Float32Array;
  c: Float32Array;
  nfp: Uint8Array;
  ids: Int32Array;
  paretoX: Float32Array;
  paretoY: Float32Array;
}

interface ParetoScatterProps {
  data: ScatterBuffers | null;
  xLabel: string;
  yLabel: string;
  colorAxis: string;
  logX: boolean;
  logY: boolean;
  facetByNfp: boolean;
  selectedId: number | null;
  onSelectId: (id: number) => void;
}

const NFP_COLORS: Record<number, [number, number, number]> = {
  1: [239, 68, 68],
  2: [245, 158, 11],
  3: [56, 189, 248],
  4: [34, 197, 94],
  5: [168, 85, 247],
  6: [244, 114, 182],
};

function scalarToRgb(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  if (x < 0.5) {
    const u = x * 2;
    return [Math.round(56 + 10 * u), Math.round(130 + 70 * u), Math.round(246 - 90 * u)];
  }
  const u = (x - 0.5) * 2;
  return [Math.round(66 + 184 * u), Math.round(200 - 40 * u), Math.round(156 - 120 * u)];
}

export default function ParetoScatter({
  data,
  xLabel,
  yLabel,
  colorAxis,
  logX,
  logY,
  facetByNfp,
  selectedId,
  onSelectId,
}: ParetoScatterProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const boundsRef = useRef({
    xMin: 0,
    xMax: 1,
    yMin: 0,
    yMax: 1,
    useLogX: false,
    useLogY: false,
    padL: 58,
    padR: 18,
    padT: 18,
    padB: 40,
    width: 680,
    height: 360,
  });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = canvas.clientWidth || 680;
    const height = facetByNfp ? 440 : 360;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, width, height);

    if (!data || data.x.length === 0) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "13px system-ui, sans-serif";
      ctx.fillText("No configurations match the current filter range.", 24, 42);
      return;
    }

    const n = data.x.length;
    let xMinRaw = Infinity;
    let xMaxRaw = -Infinity;
    let yMinRaw = Infinity;
    let yMaxRaw = -Infinity;
    let cMin = Infinity;
    let cMax = -Infinity;

    for (let i = 0; i < n; i++) {
      const xv = data.x[i];
      const yv = data.y[i];
      const cv = data.c[i];
      if (Number.isFinite(xv)) {
        if (xv < xMinRaw) xMinRaw = xv;
        if (xv > xMaxRaw) xMaxRaw = xv;
      }
      if (Number.isFinite(yv)) {
        if (yv < yMinRaw) yMinRaw = yv;
        if (yv > yMaxRaw) yMaxRaw = yv;
      }
      if (Number.isFinite(cv)) {
        if (cv < cMin) cMin = cv;
        if (cv > cMax) cMax = cv;
      }
    }

    const useLogX = logX && xMinRaw > 0;
    const useLogY = logY && yMinRaw > 0;
    const xMin = useLogX ? Math.log10(xMinRaw) : xMinRaw;
    const xMax = useLogX ? Math.log10(xMaxRaw) : xMaxRaw;
    const yMin = useLogY ? Math.log10(yMinRaw) : yMinRaw;
    const yMax = useLogY ? Math.log10(yMaxRaw) : yMaxRaw;
    const xSpan = Math.max(1e-9, xMax - xMin);
    const ySpan = Math.max(1e-9, yMax - yMin);
    const cSpan = Math.max(1e-9, cMax - cMin);

    if (!facetByNfp) {
      const padL = 58;
      const padR = 18;
      const padT = 18;
      const padB = 40;
      const plotW = width - padL - padR;
      const plotH = height - padT - padB;
      boundsRef.current = { xMin, xMax, yMin, yMax, useLogX, useLogY, padL, padR, padT, padB, width, height };

      // Grid lines
      ctx.strokeStyle = "rgba(148,163,184,0.18)";
      ctx.lineWidth = 1;
      for (let g = 0; g <= 4; g++) {
        const gx = padL + (g / 4) * plotW;
        const gy = padT + (g / 4) * plotH;
        ctx.beginPath();
        ctx.moveTo(gx, padT);
        ctx.lineTo(gx, padT + plotH);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(padL, gy);
        ctx.lineTo(padL + plotW, gy);
        ctx.stroke();
      }

      // Fast pixel plotting into an offscreen ImageData for smooth 245k point rendering.
      const imgW = Math.max(1, Math.round(plotW));
      const imgH = Math.max(1, Math.round(plotH));
      const img = ctx.createImageData(imgW, imgH);
      const buf = img.data;
      const radius = n > 25000 ? 0 : 1;

      for (let i = 0; i < n; i++) {
        const xv = useLogX ? Math.log10(data.x[i]) : data.x[i];
        const yv = useLogY ? Math.log10(data.y[i]) : data.y[i];
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
        const px = Math.round(((xv - xMin) / xSpan) * (imgW - 1));
        const py = Math.round((1 - (yv - yMin) / ySpan) * (imgH - 1));
        if (px < 0 || px >= imgW || py < 0 || py >= imgH) continue;

        const [r, g, b] =
          colorAxis === "nfp"
            ? NFP_COLORS[data.nfp[i]] ?? [226, 232, 240]
            : scalarToRgb((data.c[i] - cMin) / cSpan);

        for (let dy = -radius; dy <= radius; dy++) {
          const yy = py + dy;
          if (yy < 0 || yy >= imgH) continue;
          for (let dx = -radius; dx <= radius; dx++) {
            const xx = px + dx;
            if (xx < 0 || xx >= imgW) continue;
            const off = (yy * imgW + xx) * 4;
            buf[off] = r;
            buf[off + 1] = g;
            buf[off + 2] = b;
            buf[off + 3] = 225;
          }
        }
      }

      const tmp = document.createElement("canvas");
      tmp.width = imgW;
      tmp.height = imgH;
      tmp.getContext("2d")?.putImageData(img, 0, 0);
      ctx.drawImage(tmp, padL, padT, plotW, plotH);

      // Pareto frontier overlay
      if (data.paretoX.length > 1) {
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        for (let i = 0; i < data.paretoX.length; i++) {
          const xv = useLogX ? Math.log10(data.paretoX[i]) : data.paretoX[i];
          const yv = useLogY ? Math.log10(data.paretoY[i]) : data.paretoY[i];
          const px = padL + ((xv - xMin) / xSpan) * plotW;
          const py = padT + (1 - (yv - yMin) / ySpan) * plotH;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }

      // Highlight selected ID
      if (selectedId !== null) {
        for (let i = 0; i < n; i++) {
          if (data.ids[i] === selectedId) {
            const xv = useLogX ? Math.log10(data.x[i]) : data.x[i];
            const yv = useLogY ? Math.log10(data.y[i]) : data.y[i];
            const px = padL + ((xv - xMin) / xSpan) * plotW;
            const py = padT + (1 - (yv - yMin) / ySpan) * plotH;
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 2.5;
            ctx.beginPath();
            ctx.arc(px, py, 6, 0, Math.PI * 2);
            ctx.stroke();
            break;
          }
        }
      }

      // Axes frame and labels
      ctx.strokeStyle = "#64748b";
      ctx.lineWidth = 1;
      ctx.strokeRect(padL, padT, plotW, plotH);

      ctx.fillStyle = "#cbd5e1";
      ctx.font = "11px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.fillText((useLogY ? Math.pow(10, yMax) : yMax).toPrecision(3), padL - 6, padT + 10);
      ctx.fillText((useLogY ? Math.pow(10, yMin) : yMin).toPrecision(3), padL - 6, padT + plotH);

      ctx.textAlign = "left";
      ctx.fillText((useLogX ? Math.pow(10, xMin) : xMin).toPrecision(3), padL, height - 18);
      ctx.textAlign = "right";
      ctx.fillText((useLogX ? Math.pow(10, xMax) : xMax).toPrecision(3), padL + plotW, height - 18);

      ctx.textAlign = "center";
      ctx.font = "12px system-ui, sans-serif";
      ctx.fillText(`${xLabel}${useLogX ? " (log10)" : ""}`, padL + plotW / 2, height - 6);
      ctx.save();
      ctx.translate(15, padT + plotH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(`${yLabel}${useLogY ? " (log10)" : ""}`, 0, 0);
      ctx.restore();
    } else {
      // 6-panel NFP facet view (includes nfp = 1..6).
      const cols = 3;
      const rows = 2;
      const cellW = width / cols;
      const cellH = height / rows;
      const pad = 26;

      for (let k = 1; k <= 6; k++) {
        const col = (k - 1) % cols;
        const row = Math.floor((k - 1) / cols);
        const ox = col * cellW + pad;
        const oy = row * cellH + pad;
        const pw = cellW - pad - 12;
        const ph = cellH - pad - 14;

        ctx.strokeStyle = "#334155";
        ctx.strokeRect(ox, oy, pw, ph);

        const [r, g, b] = NFP_COLORS[k];
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        let countK = 0;
        const stride = n > 60000 ? 3 : 1;
        for (let i = 0; i < n; i += stride) {
          if (data.nfp[i] !== k) continue;
          countK++;
          const xv = useLogX ? Math.log10(data.x[i]) : data.x[i];
          const yv = useLogY ? Math.log10(data.y[i]) : data.y[i];
          if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
          const px = ox + ((xv - xMin) / xSpan) * pw;
          const py = oy + (1 - (yv - yMin) / ySpan) * ph;
          ctx.fillRect(px, py, 2, 2);
        }
        ctx.fillStyle = "#e2e8f0";
        ctx.font = "12px ui-monospace, monospace";
        ctx.fillText(`nfp = ${k} (${stride > 1 ? "~" : ""}${countK * stride})`, ox + 6, oy + 14);
      }
    }
  }, [data, xLabel, yLabel, colorAxis, logX, logY, facetByNfp, selectedId]);

  const handleClick = (e: MouseEvent<HTMLCanvasElement>) => {
    if (!data || data.x.length === 0 || facetByNfp) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    const b = boundsRef.current;
    const plotW = b.width - b.padL - b.padR;
    const plotH = b.height - b.padT - b.padB;
    const xSpan = Math.max(1e-9, b.xMax - b.xMin);
    const ySpan = Math.max(1e-9, b.yMax - b.yMin);

    let bestDist = Infinity;
    let bestId = -1;
    const n = data.x.length;
    const step = n > 60000 ? Math.ceil(n / 60000) : 1;

    for (let i = 0; i < n; i += step) {
      const xv = b.useLogX ? Math.log10(data.x[i]) : data.x[i];
      const yv = b.useLogY ? Math.log10(data.y[i]) : data.y[i];
      const px = b.padL + ((xv - b.xMin) / xSpan) * plotW;
      const py = b.padT + (1 - (yv - b.yMin) / ySpan) * plotH;
      const d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
      if (d2 < bestDist) {
        bestDist = d2;
        bestId = data.ids[i];
      }
    }
    if (bestId > 0 && bestDist < 900) {
      onSelectId(bestId);
    }
  };

  return (
    <div className="canvas-box">
      <canvas
        ref={canvasRef}
        onClick={handleClick}
        style={{
          width: "100%",
          height: facetByNfp ? 440 : 360,
          display: "block",
          cursor: facetByNfp ? "default" : "crosshair",
        }}
        aria-label={`2D scatter plot of ${yLabel} versus ${xLabel}`}
      />
    </div>
  );
}
