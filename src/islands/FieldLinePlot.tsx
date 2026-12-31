import { useEffect, useRef, useState } from "react";
import { closedRadius, type FieldLine, type FieldLineRequest, type FieldLineSetup } from "../lib/fieldLines";
import type { FieldLineMessage } from "../workers/fieldLines.worker";

const LINE = "#2a78d6";
const LOST = "#a9afb9";
const PLASMA = "#c5050c";
const TEXT = { fontSize: 10, fontFamily: "ui-monospace, monospace", fill: "#5a616d" };
const SIZE = 260;

/** Points of the field lines in one plane, with the plasma edge and the axis on top. */
function Section(props: {
  title: string;
  lines: FieldLine[];
  plane: "start" | "middle";
  setup: FieldLineSetup;
}) {
  const { title, lines, plane, setup } = props;
  const plasma = setup.plasma[plane];
  const [R, Z] = [0, 1].map((k) => plasma.filter((_, i) => i % 2 === k));
  const middle = [R, Z].map((v) => (Math.max(...v) + Math.min(...v)) / 2);
  const half = 0.75 * Math.max(...[R, Z].map((v) => Math.max(...v) - Math.min(...v)));
  const x = (r: number) => SIZE * (0.5 + (r - middle[0]) / (2 * half));
  const y = (z: number) => SIZE * (0.5 - (z - middle[1]) / (2 * half));
  const path = (p: Float64Array, first: string, next: string, last = "") => {
    let d = "";
    for (let i = 0; i < p.length; i += 2) d += `${i ? next : first}${x(p[i]).toFixed(1)} ${y(p[i + 1]).toFixed(1)}${last}`;
    return d;
  };
  const axis = setup.axis?.[plane];
  const bar = 10 ** Math.floor(Math.log10(half));
  return (
    <figure>
      <svg viewBox={`0 0 ${SIZE} ${SIZE}`} role="img" aria-label={`Field line points, ${title}`}>
        {lines.map((line, k) => (
          <path
            key={k}
            d={path(line[plane], "M", "M", "h0")}
            stroke={line.closed ? LINE : LOST}
            strokeWidth="1.3"
            strokeLinecap="round"
            fill="none"
          />
        ))}
        <path d={`${path(plasma, "M", "L")}Z`} stroke={PLASMA} strokeWidth="1.8" fill="none" />
        {axis && <circle cx={x(axis[0])} cy={y(axis[1])} r="2.6" fill="#14181f" />}
        <path d={`M12 ${SIZE - 12}h${(SIZE * bar) / (2 * half)}`} stroke="#14181f" strokeWidth="1.5" />
        <text x="12" y={SIZE - 18} {...TEXT}>
          {bar >= 0.1 ? `${bar} m` : `${Math.round(100 * bar)} cm`}
        </text>
      </svg>
      <figcaption>{title}</figcaption>
    </figure>
  );
}

/** Rotational transform of the closed lines against their mean radius. */
function TransformProfile({ lines, plasmaRadius }: { lines: FieldLine[]; plasmaRadius: number }) {
  const closed = lines.filter((line) => line.closed).sort((a, b) => a.radius - b.radius);
  if (closed.length < 2) return null;
  const [left, bottom] = [44, SIZE - 34];
  const values = closed.map((line) => Math.abs(line.iota));
  const spread = Math.max(Math.max(...values) - Math.min(...values), 0.02);
  const low = Math.min(...values) - 0.2 * spread;
  const high = Math.max(...values) + 0.2 * spread;
  const widest = 1.05 * Math.max(plasmaRadius, closed[closed.length - 1].radius);
  const x = (r: number) => left + (r / widest) * (SIZE - left - 8);
  const y = (v: number) => bottom - ((v - low) / (high - low)) * (bottom - 10);
  return (
    <figure>
      <svg viewBox={`0 0 ${SIZE} ${SIZE}`} role="img" aria-label="Rotational transform against mean radius">
        {[0, 0.5, 1].map((f) => {
          const v = low + f * (high - low);
          return (
            <g key={f}>
              <line x1={left} x2={SIZE - 8} y1={y(v)} y2={y(v)} stroke="#e5e3dc" />
              <text x={left - 5} y={y(v) + 3} textAnchor="end" {...TEXT}>{v.toFixed(3)}</text>
            </g>
          );
        })}
        <line x1={x(plasmaRadius)} x2={x(plasmaRadius)} y1="10" y2={bottom} stroke={PLASMA} strokeWidth="1.4" />
        <polyline points={closed.map((line, k) => `${x(line.radius)},${y(values[k])}`).join(" ")} fill="none" stroke={LINE} strokeWidth="1.2" />
        {closed.map((line, k) => (
          <circle key={k} cx={x(line.radius)} cy={y(values[k])} r="2.6" fill={LINE} />
        ))}
        {[0, plasmaRadius].map((r) => (
          <text key={r} x={x(r)} y={bottom + 14} textAnchor="middle" {...TEXT}>{(100 * r).toFixed(r ? 1 : 0)}</text>
        ))}
        <text x={(left + SIZE) / 2} y={SIZE - 4} textAnchor="middle" {...TEXT}>mean radius (cm)</text>
      </svg>
      <figcaption>Rotational transform</figcaption>
    </figure>
  );
}

/** Follows field lines of the coils in a worker and draws them as they arrive. */
export default function FieldLinePlot(props: {
  request: FieldLineRequest;
  /** Called at the end with the radius out to which the lines close, or null if none does. */
  onDone: (closed: number | null, plasmaRadius: number) => void;
}) {
  const { request, onDone } = props;
  const [setup, setSetup] = useState<FieldLineSetup | null>(null);
  const [lines, setLines] = useState<FieldLine[]>([]);
  const [state, setState] = useState<"running" | "stopped" | "failed" | number>("running");
  const [round, setRound] = useState(0);
  const worker = useRef<Worker | null>(null);

  useEffect(() => {
    setSetup(null);
    setLines([]);
    setState("running");
    const w = new Worker(new URL("../workers/fieldLines.worker.ts", import.meta.url), { type: "module" });
    worker.current = w;
    const found: FieldLine[] = [];
    let plasmaRadius = 0;
    w.onmessage = ({ data }: MessageEvent<FieldLineMessage>) => {
      if (data.kind === "setup") {
        plasmaRadius = data.setup.plasmaRadius;
        setSetup(data.setup);
      } else if (data.kind === "line") {
        found.push(data.line);
        setLines([...found]);
      } else {
        setState(data.ms);
        onDone(closedRadius(found), plasmaRadius);
      }
    };
    w.onerror = () => setState("failed");
    w.postMessage(request);
    return () => w.terminate();
  }, [request, round]);

  const stop = () => {
    worker.current?.terminate();
    setState("stopped");
  };
  const reach = closedRadius(lines);
  const cm = (r: number) => `${(100 * r).toFixed(1)} cm`;

  return (
    <section className="field-lines" aria-labelledby="field-lines-title">
      <header>
        <h3 id="field-lines-title">Do the field lines close?</h3>
        {state === "running" ? (
          <button type="button" className="btn" onClick={stop}>Stop</button>
        ) : (
          <button type="button" className="btn" onClick={() => setRound(round + 1)}>Follow again</button>
        )}
      </header>
      <p>
        Each dot is a place where a field line of the coils crosses the plane.
        {setup && ` Each line is followed for ${setup.turns} turns around the torus.`} We call the field lines closed out to a
        radius when every line that starts inside it stays near the plasma for all these turns. This is the field of the
        coils alone, in vacuum.
      </p>
      {setup?.axis && (
        <>
          <div className="field-line-plots">
            <Section title="Start of a field period" plane="start" lines={lines} setup={setup} />
            <Section title="Middle of a field period" plane="middle" lines={lines} setup={setup} />
            <TransformProfile lines={lines} plasmaRadius={setup.plasmaRadius} />
          </div>
          <p className="field-line-key">
            <span style={{ color: LINE }}>●</span> line that stays <span style={{ color: LOST }}>●</span> line that leaves{" "}
            <span style={{ color: PLASMA }}>●</span> plasma edge <span>●</span> magnetic axis of the coils
          </p>
        </>
      )}
      <p role="status">
        {state === "failed"
          ? "The field lines could not be followed in this browser."
          : setup && !setup.axis
            ? "The coils make no magnetic axis near the plasma, so no field line closes there."
            : setup && lines.length > 0
              ? reach === null
                ? "Even the line closest to the axis leaves."
                : `All lines out to a mean radius of ${cm(reach)} stay. The plasma has ${cm(setup.plasmaRadius)}.`
              : state === "running"
                ? "Computing the field of the coils."
                : ""}
        {typeof state === "number" &&
          setup?.axis &&
          ` ${lines.length} lines in ${(state / 1000).toFixed(1)} s. The interpolated field differs from the full sum by at most ${(100 * setup.fieldError).toPrecision(1)}%.`}
      </p>
    </section>
  );
}
