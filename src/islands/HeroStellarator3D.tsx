import { useEffect, useMemo, useState } from "react";
import type { CoilFilament } from "../lib/coilSolver";
import { buildFieldJetTargetFromNearAxis } from "../lib/fieldJetCoilSolver";
import type { BoozerHeatmap } from "../lib/nearAxisMath";
import { solveNearAxis } from "../lib/nearAxisMath";
import { solveNearAxisQi } from "../lib/nearAxisQi";
import { buildVmecFluxSurfaceMesh } from "../lib/vmecSurface";
import type { NearaxDatabaseEntry } from "../lib/wave2Exports";
import FluxSurface3D from "./FluxSurface3D";

interface HeroStellarator3DProps {
  baseUrl: string;
}

const HERO_CHOICES = [
  { slug: "precise-qa", label: "Precise QA (nfp = 2)", nHp: 4, radius: 0.34, kMax: 5.5 },
  { slug: "precise-qh", label: "Precise QH (nfp = 4)", nHp: 3, radius: 0.30, kMax: 6.0 },
  { slug: "qi-nfp2-smooth", label: "Smooth QI (nfp = 2)", nHp: 4, radius: 0.32, kMax: 6.0 },
];

export default function HeroStellarator3D({ baseUrl }: HeroStellarator3DProps) {
  const base = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  const [entries, setEntries] = useState<NearaxDatabaseEntry[]>([]);
  const [choiceIdx, setChoiceIdx] = useState(0);
  const [coils, setCoils] = useState<CoilFilament[] | null>(null);
  const [showCoils, setShowCoils] = useState(true);

  useEffect(() => {
    let active = true;
    fetch(`${base}data/nearax-db-v1/catalog.json`)
      .then((r) => (r.ok ? (r.json() as Promise<{ entries: NearaxDatabaseEntry[] }>) : null))
      .then((data) => {
        if (!active || !data) return;
        setEntries(data.entries);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [base]);

  const choice = HERO_CHOICES[choiceIdx];
  const activeEntry = useMemo(
    () => entries.find((e) => e.slug === choice.slug) ?? null,
    [entries, choice.slug]
  );

  const mesh = useMemo(() => {
    if (!activeEntry) return null;
    const boozer: BoozerHeatmap = {
      nPhi: activeEntry.boozer_b.nPhi,
      nTheta: activeEntry.boozer_b.nTheta,
      bMin: activeEntry.boozer_b.bMin,
      bMax: activeEntry.boozer_b.bMax,
      values: Float32Array.from(activeEntry.boozer_b.values),
    };
    return buildVmecFluxSurfaceMesh(activeEntry.vmec_boundary, activeEntry.nfp, boozer, 44, 34);
  }, [activeEntry]);

  useEffect(() => {
    if (!activeEntry) return;
    let active = true;
    setCoils(null);

    const target = (() => {
      if (activeEntry.mode === "qi") {
        const sol = solveNearAxisQi({
          nfp: activeEntry.nfp,
          rc: activeEntry.inputs.rc,
          zs: activeEntry.inputs.zs,
          B0_vals: activeEntry.inputs.B0_vals ?? [1.0, 0.14],
          d_over_curvature: activeEntry.inputs.d_over_curvature ?? 0.6,
          d_svals: activeEntry.inputs.d_svals ?? [0.0],
          omn_method: activeEntry.inputs.omn_method ?? "simple-fourier",
          k_buffer: activeEntry.inputs.k_buffer ?? 4,
          p_buffer: activeEntry.inputs.p_buffer ?? 5,
          delta: activeEntry.inputs.delta,
          nphi: 51,
        });
        if (sol.status !== "ok") return null;
        return buildFieldJetTargetFromNearAxis(sol, {
          name: activeEntry.name,
          slug: activeEntry.slug,
          I2: activeEntry.inputs.I2 ?? 0.0,
          plasmaRadius: activeEntry.metrics.eval_radius,
          nEval: 18,
        });
      }
      const sol = solveNearAxis({
        nfp: activeEntry.nfp,
        rc: activeEntry.inputs.rc,
        zs: activeEntry.inputs.zs,
        etabar: activeEntry.inputs.etabar ?? 1.0,
        B0: activeEntry.inputs.B0 ?? 1.0,
        I2: activeEntry.inputs.I2 ?? 0.0,
        nphi: 51,
      });
      if (sol.status !== "ok") return null;
      return buildFieldJetTargetFromNearAxis(sol, {
        name: activeEntry.name,
        slug: activeEntry.slug,
        B0: activeEntry.inputs.B0 ?? 1.0,
        etabar: activeEntry.inputs.etabar ?? 1.0,
        I2: activeEntry.inputs.I2 ?? 0.0,
        plasmaRadius: activeEntry.metrics.eval_radius,
        nEval: 18,
      });
    })();

    if (!target) return;

    const worker = new Worker(new URL("../workers/coilSolver.worker.ts", import.meta.url), {
      type: "module",
    });
    worker.onmessage = (
      ev: MessageEvent<{ result?: { status?: string; coils?: CoilFilament[] } }>
    ) => {
      if (!active) return;
      if (ev.data.result?.status === "ok" && ev.data.result.coils) {
        setCoils(ev.data.result.coils);
      }
      worker.terminate();
    };
    worker.postMessage({
      requestId: 1,
      method: "field-jet",
      fieldJetInput: {
        target,
        coilsPerHalfPeriod: choice.nHp,
        coilRadius: choice.radius,
        fourierOrder: 4,
        maxCurvatureTarget: choice.kMax,
        curvatureWeight: 0.9,
        clearanceWeight: 1.2,
        maxIterations: 180,
      },
    });
    return () => {
      active = false;
      worker.terminate();
    };
  }, [activeEntry, choice.nHp, choice.radius, choice.kMax]);

  return (
    <div>
      <FluxSurface3D
        mesh={mesh}
        coils={showCoils ? coils : null}
        height={440}
        title={choice.label}
        canvasBg="white"
        minimal
      />
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.75rem",
          paddingTop: "0.65rem",
          borderTop: "1px solid var(--rule)",
          fontSize: "0.8rem",
          color: "var(--ink-muted)",
        }}
      >
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.9rem" }}>
          {HERO_CHOICES.map((c, idx) => (
            <button
              key={c.slug}
              type="button"
              onClick={() => setChoiceIdx(idx)}
              style={{
                background: "none",
                border: "none",
                padding: "0 0 2px",
                cursor: "pointer",
                fontFamily: "var(--sans)",
                fontSize: "0.8rem",
                color: idx === choiceIdx ? "var(--ink)" : "var(--ink-muted)",
                fontWeight: idx === choiceIdx ? 500 : 400,
                borderBottom: idx === choiceIdx ? "1.5px solid var(--accent)" : "1.5px solid transparent",
              }}
            >
              {c.label}
            </button>
          ))}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "0.85rem" }}>
          <button
            type="button"
            onClick={() => setShowCoils((v) => !v)}
            style={{
              background: "none",
              border: "none",
              padding: 0,
              cursor: "pointer",
              fontFamily: "var(--sans)",
              fontSize: "0.8rem",
              color: "var(--accent-link)",
            }}
          >
            {showCoils ? "Hide coils" : "Show coils"}
          </button>
          <span>Drag to rotate</span>
        </div>
      </div>
    </div>
  );
}
