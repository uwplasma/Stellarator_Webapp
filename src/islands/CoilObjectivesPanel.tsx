import { useEffect, useState } from "react";
import {
  COIL_TERMS,
  type CoilMethod,
  type CoilObjectives,
  type CoilTermId,
  type CoilTermSetting,
} from "../lib/coilObjectives";

/** Text box for a positive number. Keeps what the user types and passes on only valid values. */
function NumberBox({ label, value, onChange }: { label: string; value: number; onChange: (v: number) => void }) {
  const shown = String(Number(value.toPrecision(3)));
  const [text, setText] = useState(shown);
  useEffect(() => setText(shown), [shown]);
  return (
    <input
      type="text"
      inputMode="decimal"
      className="coil-number"
      aria-label={label}
      value={text}
      onChange={(e) => {
        setText(e.target.value);
        const v = Number(e.target.value.replace(",", "."));
        if (e.target.value.trim() !== "" && Number.isFinite(v) && v > 0) onChange(v);
      }}
      onBlur={() => setText(shown)}
    />
  );
}

/** Switches, weights and limits of the coil objectives, and the way the limits are used. */
export default function CoilObjectivesPanel(props: {
  objectives: CoilObjectives;
  method: CoilMethod;
  hasSurface: boolean;
  onChange: (id: CoilTermId, change: Partial<CoilTermSetting>) => void;
  onMethod: (method: CoilMethod) => void;
}) {
  const { objectives, method, hasSurface, onChange, onMethod } = props;
  return (
    <details id="coil-objectives" className="coil-objectives">
      <summary>Objectives, weights and limits</summary>
      <div className="coil-terms">
        <span />
        <span className="coil-terms-head">Weight</span>
        <span className="coil-terms-head">Limit</span>
        {COIL_TERMS.map(({ id, label, unit, scale, kind, isMinimum }) => {
          const setting = objectives[id];
          const missing = id === "normalField" && !hasSurface;
          const canLimit = id === "normalField" && method === "augmented" && !missing;
          const hasLimit = kind === "limit" || (canLimit && setting.asLimit === true);
          return (
            <div key={id} className="coil-term">
              <label className="coil-term-name">
                <input
                  type="checkbox"
                  checked={setting.on && !missing}
                  disabled={missing}
                  onChange={(e) => onChange(id, { on: e.target.checked })}
                />
                <span>
                  {label}
                  {missing && " (no valid surface)"}
                </span>
              </label>
              <NumberBox label={`${label}, weight`} value={setting.weight} onChange={(weight) => onChange(id, { weight })} />
              {hasLimit ? (
                <span className="coil-limit">
                  <NumberBox
                    label={`${label}, ${isMinimum ? "smallest" : "largest"} value in ${unit}`}
                    value={setting.limit * scale}
                    onChange={(v) => onChange(id, { limit: v / scale })}
                  />
                  <small>{unit}</small>
                </span>
              ) : (
                <span />
              )}
              {canLimit && (
                <label className="coil-term-extra">
                  <input
                    type="checkbox"
                    checked={setting.asLimit === true}
                    onChange={(e) => onChange(id, { asLimit: e.target.checked })}
                  />
                  <span>Hold below a limit</span>
                </label>
              )}
            </div>
          );
        })}
      </div>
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
    </details>
  );
}
