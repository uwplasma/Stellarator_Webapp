import { useEffect, useMemo, useState } from "react";
import type { CoilFilament } from "../lib/coilSolver";
import type { BoozerHeatmap } from "../lib/nearAxisMath";
import { buildVmecFluxSurfaceMesh } from "../lib/vmecSurface";
import type { NearaxDatabaseEntry } from "../lib/wave2Exports";
import FluxSurface3D from "./FluxSurface3D";

interface HeroStellarator3DProps {
  baseUrl: string;
}

const HERO_CHOICES = [
  { slug: "precise-qh", label: "Precise QH (nfp = 4)", nHp: 3, dist: 0.22 },
  { slug: "precise-qa", label: "Precise QA (nfp = 2)", nHp: 4, dist: 0.25 },
  { slug: "qi-nfp2-smooth", label: "Smooth QI (nfp = 2)", nHp: 4, dist: 0.22 },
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
    const worker = new Worker(new URL("../workers/coilSolver.worker.ts", import.meta.url), {
      type: "module",
    });
    worker.onmessage = (ev: MessageEvent<{ result?: { status?: string; coils?: CoilFilament[] } }>) => {
      if (!active) return;
      if (ev.data.result?.status === "ok" && ev.data.result.coils) {
        setCoils(ev.data.result.coils);
      }
      worker.terminate();
    };
    worker.postMessage({
      requestId: 1,
      input: {
        plasmaBoundary: activeEntry.vmec_boundary,
        nfp: activeEntry.nfp,
        coilDistance: choice.dist,
        coilsPerHalfPeriod: choice.nHp,
        lambda: 1e-16,
        B0: activeEntry.inputs.B0 ?? 1.0,
        mpolPhi: 4,
        ntorPhi: 4,
        nSegments: 64,
      },
    });
    return () => {
      active = false;
      worker.terminate();
    };
  }, [activeEntry, choice.dist, choice.nHp]);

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
