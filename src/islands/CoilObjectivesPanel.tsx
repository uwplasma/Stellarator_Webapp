import type { CoilPurpose } from "../lib/fieldJetCoilSolver";
import { useEffect, useState } from "react";
import {
  COIL_TERMS,
  type CoilMethod,
  type CoilObjectives,
  type CoilTermId,
  type CoilTermInfo,
  type CoilTermSetting,
} from "../lib/coilObjectives";

const toNumber = (text: string): number => (text.trim() === "" ? Number.NaN : Number(text.replace(",", ".")));
const isValid = (v: number): boolean => Number.isFinite(v) && v > 0;

/** Text box for a positive number. Keeps the text as typed and passes on only valid values. */
function NumberBox(props: { label: string; value: number; onChange: (v: number) => void; onValid: (ok: boolean) => void }) {
  const { label, value, onChange, onValid } = props;
  const [text, setText] = useState(String(Number(value.toPrecision(3))));
  const [typed, setTyped] = useState(value);
  // A value that did not come from this box, for example after a reset
  useEffect(() => {
    if (Math.abs(value - typed) <= 1e-9 * Math.abs(value)) return;
    setText(String(Number(value.toPrecision(3))));
    setTyped(value);
    onValid(true);
  }, [value]);
  return (
    <input
      type="text"
      inputMode="decimal"
      className="coil-number"
      aria-label={label}
      aria-invalid={!isValid(toNumber(text))}
      value={text}
      onChange={(e) => {
        const v = toNumber(e.target.value);
        setText(e.target.value);
        onValid(isValid(v));
        if (!isValid(v)) return;
        setTyped(v);
        onChange(v);
      }}
    />
  );
}

/** One objective: switch, weight, limit and what it means. */
function TermRow(props: {
  term: CoilTermInfo;
  setting: CoilTermSetting;
  method: CoilMethod;
  hasSurface: boolean;
  /** Why the design has no second derivatives, or null if it has them. */
  noSecond: string | null;
  onChange: (change: Partial<CoilTermSetting>) => void;
}) {
  const { term, setting, method, hasSurface, noSecond, onChange } = props;
  const { id, label, help, unit, scale, kind, isMinimum } = term;
  const [weightOk, setWeightOk] = useState(true);
  const [limitOk, setLimitOk] = useState(true);
  const missing = (id === "normalField" && !hasSurface) || (id === "axisSecond" && noSecond !== null);
  const canLimit = id === "normalField" && method === "augmented" && !missing;
  const hasLimit = kind === "limit" || (canLimit && setting.asLimit === true);
  return (
    <div className="coil-term">
      <label className="coil-term-name">
        <input
          type="checkbox"
          checked={setting.on && !missing}
          disabled={missing}
          onChange={(e) => onChange({ on: e.target.checked })}
        />
        <span>{label}</span>
      </label>
      <NumberBox
        label={`${label}, weight`}
        value={setting.weight}
        onChange={(weight) => onChange({ weight })}
        onValid={setWeightOk}
      />
      {hasLimit ? (
        <span className="coil-limit">
          <NumberBox
            label={`${label}, ${isMinimum ? "smallest" : "largest"} value in ${unit}`}
            value={setting.limit * scale}
            onChange={(v) => onChange({ limit: v / scale })}
            onValid={setLimitOk}
          />
          <small>{unit}</small>
        </span>
      ) : (
        <span />
      )}
      {(!weightOk || (hasLimit && !limitOk)) && (
        <p className="coil-term-bad" role="alert">
          Type a number above 0. Until then the last valid number is used.
        </p>
      )}
      <p className="coil-term-help">
        {help}
        {missing &&
          (id === "normalField"
            ? " Off, because this design has no valid surface."
            : ` ${noSecond}`)}
      </p>
      {canLimit && (
        <label className="coil-term-extra">
          <input
            type="checkbox"
            checked={setting.asLimit === true}
            onChange={(e) => onChange({ asLimit: e.target.checked })}
          />
          <span>Hold below a limit</span>
        </label>
      )}
    </div>
  );
}

/** On the axis page the surface is only an option, because it is approximate. */
const APPROXIMATE_SURFACE = {
  label: "B·n on the approximate surface",
  help: "Optional. Often gives a wider region of closed field lines, but the field on the axis gets less exact.",
};

/** The objectives of a page, in its own order. */
function termsFor(purpose: CoilPurpose): CoilTermInfo[] {
  if (purpose === "surface") return COIL_TERMS.filter(({ id }) => !id.startsWith("axis"));
  const surface = COIL_TERMS.find(({ id }) => id === "normalField")!;
  return [...COIL_TERMS.filter((term) => term !== surface), { ...surface, ...APPROXIMATE_SURFACE }];
}

/** Switches, weights and limits of the coil objectives, and the way the limits are used. */
export default function CoilObjectivesPanel(props: {
  objectives: CoilObjectives;
  /** Changes when the defaults come back, to clear what was typed. */
  resets: number;
  method: CoilMethod;
  purpose: CoilPurpose;
  hasSurface: boolean;
  /** Why the design has no second derivatives, or null if it has them. */
  noSecond: string | null;
  onChange: (id: CoilTermId, change: Partial<CoilTermSetting>) => void;
  onMethod: (method: CoilMethod) => void;
}) {
  const { objectives, resets, method, purpose, hasSurface, noSecond, onChange, onMethod } = props;
  const terms = termsFor(purpose);
  return (
    <section id="coil-objectives" className="coil-objectives">
      <h3>Objectives, weights and limits</h3>
      <p className="coil-term-help">
        Weight: how much an objective counts compared with the others. Limit: the largest value allowed, or the smallest for
        a distance.
      </p>
      {(["field", "limit"] as const).map((kind) => (
        <div key={kind} className="coil-terms">
          <h4>{kind === "field" ? "What the coils must do" : "Limits"}</h4>
          <span className="coil-terms-head">Weight</span>
          <span className="coil-terms-head">{(kind === "limit" || method === "augmented") && "Limit"}</span>
          {terms
            .filter((term) => term.kind === kind)
            .map((term) => (
              <TermRow
                key={`${term.id} ${resets}`}
                term={term}
                setting={objectives[term.id]}
                method={method}
                hasSurface={hasSurface}
                noSecond={noSecond}
                onChange={(change) => onChange(term.id, change)}
              />
            ))}
        </div>
      ))}
      <fieldset className="coil-method">
        <legend>Method</legend>
        <label>
          <input type="radio" name="coil-method" checked={method === "weighted"} onChange={() => onMethod("weighted")} />
          <span>Weighted sum. A limit can be broken a little if that lowers another term. Fast.</span>
        </label>
        <label>
          <input type="radio" name="coil-method" checked={method === "augmented"} onChange={() => onMethod("augmented")} />
          <span>Augmented Lagrangian. Limits are met, or the page says that they cannot be met. Takes longer.</span>
        </label>
      </fieldset>
    </section>
  );
}
