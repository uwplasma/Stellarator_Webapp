import { useState } from "react";
import { COIL_TERMS, type CoilTermId } from "../lib/coilObjectives";
import type { CoilPurpose, CoilRunPoint } from "../lib/fieldJetCoilSolver";

interface Series {
  label: string;
  color: string;
  values: (number | null)[];
}

const COLORS = ["#c5050c", "#2a78d6", "#1baf7a", "#6a4ce2"];
/** One fixed color for each limit, so that it keeps its color when others are switched off. */
const LIMIT_COLORS: Partial<Record<CoilTermId, string>> = {
  length: "#257de0",
  curvature: "#f47230",
  coilDistance: "#00b894",
  plasmaDistance: "#f2a600",
  meanSquaredCurvature: "#ee7fac",
  force: "#008a17",
  normalField: "#6a4ce2",
};

const W = 420, H = 190, LEFT = 46, RIGHT = 12, TOP = 10, BOTTOM = 28;
const TEXT = { fontSize: 9, fontFamily: "ui-monospace, monospace", fill: "#5a616d" };

/** Lines against the step number on a logarithmic axis. */
function RunChart(props: {
  title: string;
  note: string;
  steps: number[];
  series: Series[];
  /** Horizontal line with a name. */
  mark?: { value: number; label: string };
  format: (v: number) => string;
}) {
  const { title, note, steps, series, mark, format } = props;
  const [hover, setHover] = useState<number | null>(null);
  const all = series.flatMap((s) => s.values).filter((v): v is number => v !== null && v > 0 && Number.isFinite(v));
  if (steps.length < 2 || all.length === 0) return null;
  const low = Math.log10(Math.min(...all, mark?.value ?? Infinity) * 0.9);
  const high = Math.log10(Math.max(...all, mark?.value ?? 0) * 1.1);
  const last = steps[steps.length - 1];
  const x = (step: number) => LEFT + ((step - steps[0]) / Math.max(1, last - steps[0])) * (W - LEFT - RIGHT);
  const y = (v: number) => TOP + ((high - Math.log10(v)) / (high - low)) * (H - TOP - BOTTOM);
  const shown = hover === null ? steps.length - 1 : Math.min(hover, steps.length - 1);

  return (
    <div className="plot-card">
      <div className="plot-card-header">
        <span className="plot-card-title">{title}</span>
        <span className="plot-card-sub">{note}</span>
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={title}
        style={{ width: "100%", height: "auto", display: "block", background: "#faf9f6", borderRadius: 3 }}
        onPointerMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          const at = (((e.clientX - box.left) / box.width) * W - LEFT) / (W - LEFT - RIGHT);
          setHover(Math.max(0, Math.min(steps.length - 1, Math.round(at * (steps.length - 1)))));
        }}
        onPointerLeave={() => setHover(null)}
      >
        {[0, 0.5, 1].map((f) => {
          const v = 10 ** (low + f * (high - low));
          return (
            <g key={f}>
              <line x1={LEFT} x2={W - RIGHT} y1={y(v)} y2={y(v)} stroke="#e5e3dc" />
              <text x={LEFT - 5} y={y(v) + 3} textAnchor="end" {...TEXT}>
                {format(v)}
              </text>
            </g>
          );
        })}
        {mark && (
          <>
            <line x1={LEFT} x2={W - RIGHT} y1={y(mark.value)} y2={y(mark.value)} stroke="#5a616d" strokeDasharray="4 3" />
            <text x={W - RIGHT - 3} y={y(mark.value) - 4} textAnchor="end" {...TEXT}>
              {mark.label}
            </text>
          </>
        )}
        {series.map((s) => (
          <polyline
            key={s.label}
            fill="none"
            stroke={s.color}
            strokeWidth="2"
            strokeLinejoin="round"
            points={s.values
              .flatMap((v, i) => (v !== null && v > 0 && Number.isFinite(v) ? [`${x(steps[i]).toFixed(1)},${y(v).toFixed(1)}`] : []))
              .join(" ")}
          />
        ))}
        {hover !== null && (
          <line x1={x(steps[shown])} x2={x(steps[shown])} y1={TOP} y2={H - BOTTOM} stroke="#5a616d" strokeWidth="1" />
        )}
        <text x={(LEFT + W - RIGHT) / 2} y={H - 8} textAnchor="middle" {...TEXT}>
          {hover === null ? `Step (last ${last})` : `Step ${steps[shown]}`}
        </text>
      </svg>
      <div className="plot-legend">
        {series.map((s) => (
          <span key={s.label} className="plot-legend-item">
            <span style={{ display: "inline-block", width: 12, height: 2.5, background: s.color }} />
            {s.label} {s.values[shown] === null ? "" : format(s.values[shown] as number)}
          </span>
        ))}
      </div>
    </div>
  );
}

export default function CoilRunPlot({ history, purpose }: { history: CoilRunPoint[]; purpose: CoilPurpose }) {
  // A long run has far more points than the plot has pixels
  const every = Math.ceil(history.length / 300);
  const points = history.filter((_, i) => i % every === 0 || i === history.length - 1);
  const steps = points.map((p) => p.iteration);
  const limits = COIL_TERMS.filter(({ id }) => points.some((p) => p.limitUse[id] !== undefined));
  const onAxis = purpose === "axis";
  const errors: Series[] = [
    { label: "B·n/B on the surface", color: COLORS[0], values: points.map((p) => p.bnOverB) },
    { label: "Field on the axis", color: COLORS[1], values: points.map((p) => (onAxis ? p.axisField : null)) },
    { label: "Gradient on the axis", color: COLORS[2], values: points.map((p) => (onAxis ? p.axisGradient : null)) },
    { label: "Second derivatives on the axis", color: COLORS[3], values: points.map((p) => p.axisSecond) },
  ].filter((s) => s.values.some((v) => v !== null));

  return (
    <div className="multiplot-grid" style={{ paddingTop: "1.25rem", borderTop: "1px solid var(--rule)" }}>
      <RunChart
        title="Errors during the run"
        note="relative, log scale"
        steps={steps}
        series={errors}
        format={(v) => `${Number((100 * v).toPrecision(2))}%`}
      />
      <RunChart
        title="Use of each limit"
        note="above 1: broken"
        steps={steps}
        series={limits.map(({ id, label }) => ({
          label,
          color: LIMIT_COLORS[id] ?? "#17191c",
          values: points.map((p) => p.limitUse[id] ?? null),
        }))}
        mark={{ value: 1, label: "limit" }}
        format={(v) => v.toFixed(2)}
      />
    </div>
  );
}
