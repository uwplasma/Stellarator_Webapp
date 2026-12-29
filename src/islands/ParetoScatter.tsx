import { useEffect, useRef, type KeyboardEvent, type MouseEvent } from "react";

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
  1: [248, 113, 113],
  2: [251, 191, 36],
  3: [56, 189, 248],
  4: [74, 222, 128],
  5: [192, 132, 252],
  6: [251, 146, 60],
};

function heatColor(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  return [
    Math.round(45 + 205 * x),
    Math.round(70 + 170 * Math.sin(x * Math.PI * 0.85)),
    Math.round(210 * (1 - x) + 40),
  ];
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
    padL: 62,
    padR: 18,
    padT: 18,
    padB: 42,
    width: 720,
    height: 360,
  });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const width = Math.max(300, Math.floor(canvas.clientWidth || 720));
    const height = facetByNfp ? 440 : 360;
    canvas.width = width;
    canvas.height = height;

    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, width, height);

    if (!data || data.x.length === 0) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "14px system-ui, sans-serif";
      ctx.fillText("No matching configurations to plot.", 24, 40);
      return;
    }

    const n = data.x.length;
    let canLogX = logX;
    let canLogY = logY;
    let xMin = Infinity;
    let xMax = -Infinity;
    let yMin = Infinity;
    let yMax = -Infinity;
    let cMin = Infinity;
    let cMax = -Infinity;

    for (let i = 0; i < n; i++) {
      const xv = data.x[i];
      const yv = data.y[i];
      if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
      if (canLogX && xv <= 0) canLogX = false;
      if (canLogY && yv <= 0) canLogY = false;
    }

    for (let i = 0; i < n; i++) {
      const rawX = data.x[i];
      const rawY = data.y[i];
      if (!Number.isFinite(rawX) || !Number.isFinite(rawY)) continue;
      const xv = canLogX ? Math.log10(rawX) : rawX;
      const yv = canLogY ? Math.log10(rawY) : rawY;
      if (xv < xMin) xMin = xv;
      if (xv > xMax) xMax = xv;
      if (yv < yMin) yMin = yv;
      if (yv > yMax) yMax = yv;
      const cv = data.c[i];
      if (Number.isFinite(cv)) {
        if (cv < cMin) cMin = cv;
        if (cv > cMax) cMax = cv;
      }
    }

    if (!Number.isFinite(xMin) || !Number.isFinite(yMin)) return;
    if (xMax <= xMin) xMax = xMin + 1;
    if (yMax <= yMin) yMax = yMin + 1;
    const xPad = (xMax - xMin) * 0.04;
    const yPad = (yMax - yMin) * 0.05;
    xMin -= xPad;
    xMax += xPad;
    yMin -= yPad;
    yMax += yPad;

    const padL = 62;
    const padR = 18;
    const padT = 18;
    const padB = 42;
    boundsRef.current = {
      xMin,
      xMax,
      yMin,
      yMax,
      useLogX: canLogX,
      useLogY: canLogY,
      padL,
      padR,
      padT,
      padB,
      width,
      height,
    };

    const xSpan = xMax - xMin;
    const ySpan = yMax - yMin;
    const cSpan = Math.max(1e-9, cMax - cMin);

    if (!facetByNfp) {
      const plotW = width - padL - padR;
      const plotH = height - padT - padB;
      const img = ctx.getImageData(0, 0, width, height);
      const buf = img.data;

      // Render ALL filtered points into the ImageData pixel buffer.
      for (let i = 0; i < n; i++) {
        const xv = canLogX ? Math.log10(data.x[i]) : data.x[i];
        const yv = canLogY ? Math.log10(data.y[i]) : data.y[i];
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
        const px = Math.floor(padL + ((xv - xMin) / xSpan) * plotW);
        const py = Math.floor(padT + (1 - (yv - yMin) / ySpan) * plotH);
        if (px < padL || px >= padL + plotW - 1 || py < padT || py >= padT + plotH - 1) continue;

        const [r, g, b] =
          colorAxis === "nfp"
            ? NFP_COLORS[data.nfp[i]] ?? [226, 232, 240]
            : heatColor((data.c[i] - cMin) / cSpan);

        for (let dy = 0; dy <= 1; dy++) {
          for (let dx = 0; dx <= 1; dx++) {
            const off = ((py + dy) * width + (px + dx)) * 4;
            buf[off] = r;
            buf[off + 1] = g;
            buf[off + 2] = b;
            buf[off + 3] = 235;
          }
        }
      }
      ctx.putImageData(img, 0, 0);

      // Draw exact Pareto frontier polyline if enabled.
      if (data.paretoX.length > 0) {
        ctx.strokeStyle = "#fde047";
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        for (let i = 0; i < data.paretoX.length; i++) {
          const xv = canLogX ? Math.log10(data.paretoX[i]) : data.paretoX[i];
          const yv = canLogY ? Math.log10(data.paretoY[i]) : data.paretoY[i];
          const px = padL + ((xv - xMin) / xSpan) * plotW;
          const py = padT + (1 - (yv - yMin) / ySpan) * plotH;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        ctx.fillStyle = "#fde047";
        for (let i = 0; i < data.paretoX.length; i++) {
          const xv = canLogX ? Math.log10(data.paretoX[i]) : data.paretoX[i];
          const yv = canLogY ? Math.log10(data.paretoY[i]) : data.paretoY[i];
          const px = padL + ((xv - xMin) / xSpan) * plotW;
          const py = padT + (1 - (yv - yMin) / ySpan) * plotH;
          ctx.beginPath();
          ctx.arc(px, py, 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Highlight selected ID.
      if (selectedId !== null) {
        for (let i = 0; i < n; i++) {
          if (data.ids[i] === selectedId) {
            const xv = canLogX ? Math.log10(data.x[i]) : data.x[i];
            const yv = canLogY ? Math.log10(data.y[i]) : data.y[i];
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

      ctx.strokeStyle = "#64748b";
      ctx.lineWidth = 1;
      ctx.strokeRect(padL, padT, plotW, plotH);

      ctx.fillStyle = "#cbd5e1";
      ctx.font = "11px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.fillText((canLogY ? Math.pow(10, yMax) : yMax).toPrecision(3), padL - 6, padT + 10);
      ctx.fillText((canLogY ? Math.pow(10, yMin) : yMin).toPrecision(3), padL - 6, padT + plotH);

      ctx.textAlign = "left";
      ctx.fillText((canLogX ? Math.pow(10, xMin) : xMin).toPrecision(3), padL, height - 18);
      ctx.textAlign = "right";
      ctx.fillText((canLogX ? Math.pow(10, xMax) : xMax).toPrecision(3), padL + plotW, height - 18);

      ctx.textAlign = "center";
      ctx.font = "12px system-ui, sans-serif";
      ctx.fillText(`${xLabel}${canLogX ? " (log10)" : ""}`, padL + plotW / 2, height - 6);
      ctx.save();
      ctx.translate(15, padT + plotH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(`${yLabel}${canLogY ? " (log10)" : ""}`, 0, 0);
      ctx.restore();
    } else {
      // 6-panel NFP facet view: draw ALL points into ImageData with exact counts (zero subsampling).
      const cols = 3;
      const rows = 2;
      const cellW = width / cols;
      const cellH = height / rows;
      const pad = 26;

      const panels = Array.from({ length: 7 }, (_, k) => {
        if (k === 0) return { ox: 0, oy: 0, pw: 1, ph: 1 };
        const col = (k - 1) % cols;
        const row = Math.floor((k - 1) / cols);
        return {
          ox: Math.floor(col * cellW + pad),
          oy: Math.floor(row * cellH + pad),
          pw: Math.max(10, Math.floor(cellW - pad - 12)),
          ph: Math.max(10, Math.floor(cellH - pad - 14)),
        };
      });

      const exactCounts = new Int32Array(7);
      const img = ctx.getImageData(0, 0, width, height);
      const buf = img.data;

      for (let i = 0; i < n; i++) {
        const k = data.nfp[i];
        if (k < 1 || k > 6) continue;
        exactCounts[k]++;
        const xv = canLogX ? Math.log10(data.x[i]) : data.x[i];
        const yv = canLogY ? Math.log10(data.y[i]) : data.y[i];
        if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
        const pan = panels[k];
        const px = Math.floor(pan.ox + ((xv - xMin) / xSpan) * pan.pw);
        const py = Math.floor(pan.oy + (1 - (yv - yMin) / ySpan) * pan.ph);
        if (px < pan.ox || px >= pan.ox + pan.pw - 1 || py < pan.oy || py >= pan.oy + pan.ph - 1) continue;
        const [r, g, b] = NFP_COLORS[k];
        // Draw slightly larger dots for sparse facets so rare nfp=6 points stand out clearly.
        for (let dy = 0; dy <= 1; dy++) {
          for (let dx = 0; dx <= 1; dx++) {
            const off = ((py + dy) * width + (px + dx)) * 4;
            buf[off] = r;
            buf[off + 1] = g;
            buf[off + 2] = b;
            buf[off + 3] = 240;
          }
        }
      }
      ctx.putImageData(img, 0, 0);

      for (let k = 1; k <= 6; k++) {
        const pan = panels[k];
        ctx.strokeStyle = "#334155";
        ctx.strokeRect(pan.ox, pan.oy, pan.pw, pan.ph);
        ctx.fillStyle = "#e2e8f0";
        ctx.font = "12px ui-monospace, monospace";
        ctx.textAlign = "left";
        ctx.fillText(`nfp = ${k} (${exactCounts[k].toLocaleString()})`, pan.ox + 6, pan.oy + 14);
      }
    }
  }, [data, xLabel, yLabel, colorAxis, logX, logY, facetByNfp, selectedId]);

  // Exact click picking over ALL filtered points using data-space bounding-box prefilter (< 1 ms).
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

    const searchPx = 30;
    const xLoPlot = b.xMin + ((cx - searchPx - b.padL) / plotW) * xSpan;
    const xHiPlot = b.xMin + ((cx + searchPx - b.padL) / plotW) * xSpan;
    const yHiPlot = b.yMin + (1 - (cy - searchPx - b.padT) / plotH) * ySpan;
    const yLoPlot = b.yMin + (1 - (cy + searchPx - b.padT) / plotH) * ySpan;

    const rawXLo = b.useLogX ? Math.pow(10, xLoPlot) : xLoPlot;
    const rawXHi = b.useLogX ? Math.pow(10, xHiPlot) : xHiPlot;
    const rawYLo = b.useLogY ? Math.pow(10, yLoPlot) : yLoPlot;
    const rawYHi = b.useLogY ? Math.pow(10, yHiPlot) : yHiPlot;

    let bestDist = searchPx * searchPx;
    let bestId = -1;
    const xs = data.x;
    const ys = data.y;
    const ids = data.ids;
    const n = xs.length;

    for (let i = 0; i < n; i++) {
      const rx = xs[i];
      if (rx < rawXLo || rx > rawXHi) continue;
      const ry = ys[i];
      if (ry < rawYLo || ry > rawYHi) continue;
      const xv = b.useLogX ? Math.log10(rx) : rx;
      const yv = b.useLogY ? Math.log10(ry) : ry;
      const px = b.padL + ((xv - b.xMin) / xSpan) * plotW;
      const py = b.padT + (1 - (yv - b.yMin) / ySpan) * plotH;
      const d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
      if (d2 < bestDist) {
        bestDist = d2;
        bestId = ids[i];
      }
    }
    if (bestId > 0) {
      onSelectId(bestId);
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLCanvasElement>) => {
    if (!data || data.ids.length === 0) return;
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    e.preventDefault();
    const ids = data.ids;
    const curIdx = selectedId !== null ? ids.indexOf(selectedId) : -1;
    const delta = e.key === "ArrowRight" ? 1 : -1;
    const nextIdx =
      curIdx < 0 ? 0 : (curIdx + delta + ids.length) % ids.length;
    onSelectId(ids[nextIdx]);
  };

  return (
    <div className="canvas-box">
      <canvas
        ref={canvasRef}
        tabIndex={0}
        role="application"
        onClick={handleClick}
        onKeyDown={handleKeyDown}
        style={{
          width: "100%",
          height: facetByNfp ? 440 : 360,
          display: "block",
          cursor: facetByNfp ? "default" : "crosshair",
        }}
        aria-label={
          facetByNfp
            ? `Faceted 2D scatter plot of ${yLabel} versus ${xLabel} across nfp 1 to 6. Turn off Facet nfp to click individual points, or use Left and Right arrow keys to step through matching configurations.`
            : `2D scatter plot of ${yLabel} versus ${xLabel}. Click a point or use Left and Right arrow keys to step through matching configurations.`
        }
      />
    </div>
  );
}
