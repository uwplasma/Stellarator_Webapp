import { useEffect, useRef, useState } from "react";
import { fetchCatalogMeta, fetchFullRowById, type CatalogRow } from "../lib/binaryCatalog";
import {
  builderSpecToCsv,
  builderSpecToJson,
  triggerTextDownload,
} from "../lib/exportFormats";
import {
  BUILDER_HANDOFF_SCHEMA_VERSION,
  builderWorkerPayloadKey,
  extractFullNearaxBuilderInputs,
  mergeQsAxisHarmonics,
  resolveBuilderModeSwitchMetadata,
  selectCurrentBuilderResult,
  type AcceptedWorkerResult,
} from "../lib/builderWorkerState";
import type { BoozerHeatmap, FluxSurfaceMesh } from "../lib/nearAxisMath";
import type { QiOmnMethod } from "../lib/nearAxisQi";
import type { NearAxisFieldJetTarget } from "../lib/fieldJetCoilSolver";
import type { VmecBoundaryData } from "../lib/vmecSurface";
import {
  buildEssosQuickScriptFromSpec,
  buildNearaxWave2Script,
  buildVmexPythonScript,
  copyTextToClipboard,
  formatVmecInputNamelist,
  type NearaxDatabaseEntry,
  type NearaxScriptSpec,
} from "../lib/wave2Exports";
import { LIVE_BUILDER_SURFACE_KEY } from "./CoilSolverStudio";
import {
  QS_BUILDER_PRESETS,
  QI_BUILDER_PRESETS,
  type PresetSpec,
  type QiPresetSpec,
} from "../lib/builderPresets";
export { QS_BUILDER_PRESETS, QI_BUILDER_PRESETS };
import { hasUsableRadius, mercierText, plainName, plasmaNotes, wellText } from "../lib/resultText";
import BoozerContourCanvas from "./BoozerContourCanvas";
import DiagnosticChart from "./DiagnosticChart";
import FluxSurface3D from "./FluxSurface3D";

interface NearAxisBuilderProps {
  baseUrl: string;
}

interface WorkerR2Data {
  B20: Float64Array;
  B20_mean: number;
  B20_variation: number;
  d2_volume_d_psi2: number;
  DWell_times_r2: number;
  DMerc_times_r2: number;
  r_singularity: number;
  r_singularity_vs_varphi: Float64Array;
}

interface WorkerSolution {
  mode?: "qs" | "qi";
  order: "r1" | "r2";
  nfp: number;
  helicity: number;
  axis_length: number;
  min_R0: number;
  iota: number;
  iotaN: number;
  max_elongation: number;
  min_L_grad_B: number;
  geometricMaxRadius: number;
  phi: Float64Array;
  R0: Float64Array;
  Z0: Float64Array;
  curvature: Float64Array;
  torsion: Float64Array;
  sigma: Float64Array;
  elongation: Float64Array;
  L_grad_B: Float64Array;
  B0Profile?: Float64Array;
  bSurfOut?: Float64Array;
  bSurfIn?: Float64Array;
  r2?: WorkerR2Data | null;
  effectiveRc?: number[];
  effectiveZs?: number[];
  omn_method?: QiOmnMethod;
  G0?: number;
}

const PRESETS = QS_BUILDER_PRESETS;
const QI_PRESETS = QI_BUILDER_PRESETS;

const LEGACY_PRESET_MAP: Record<string, string> = {
  "qa-example": "xgstels-149171",
  "qa-landreman-paul": "xgstels-149171",
  "three-period-example": "xgstels-102598",
  "ncsx-like-three-period": "xgstels-102598",
  "qh-example": "xgstels-61083",
  "qh-hsx-like": "xgstels-61083",
  "five-period-example": "xgstels-112264",
  "w7x-like-five-period": "xgstels-112264",
};

function presetToCatalogRow(p: PresetSpec): CatalogRow | null {
  if (p.id === null) return null;
  return {
    id: p.id,
    nfp: p.nfp,
    iota: p.iota,
    beta: p.beta,
    r_singularity: p.r_singularity,
    max_elongation: p.max_elongation,
    B20_variation: p.B20_variation,
    DMerc_times_r2: p.DMerc_times_r2,
    min_L_grad_B: p.min_L_grad_B,
    rc1: p.rc1,
    rc2: p.rc2,
    rc3: p.rc3,
    zs1: p.zs1,
    zs2: p.zs2,
    zs3: p.zs3,
    etabar: p.etabar,
    B2c: p.B2c,
    p2: p.p2,
    axis_length: p.axis_length,
    min_R0: p.min_R0,
    L_grad_grad_B: p.L_grad_grad_B,
  };
}

export default function NearAxisBuilder({ baseUrl }: NearAxisBuilderProps) {
  const base = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  const [mode, setMode] = useState<"qs" | "qi">("qs");
  const [qsOrder, setQsOrder] = useState<"r1" | "r2">("r2");

  // Default to Precise QH (nfp=4) — iconic, clean 3D shape framed with generous margin
  const defaultPreset = PRESETS[1];

  // QS state (preserving full untruncated rc/zs harmonics + B0, I2, B2s, sigma0)
  const [activePresetSlug, setActivePresetSlug] = useState<string | null>(defaultPreset.slug);
  const [nfp, setNfp] = useState(defaultPreset.nfp);
  const [qsRcBase, setQsRcBase] = useState<number[]>(() => [...defaultPreset.rc]);
  const [qsZsBase, setQsZsBase] = useState<number[]>(() => [...defaultPreset.zs]);
  const [rc1, setRc1] = useState(defaultPreset.rc1);
  const [rc2, setRc2] = useState(defaultPreset.rc2);
  const [rc3, setRc3] = useState(defaultPreset.rc3);
  const [zs1, setZs1] = useState(defaultPreset.zs1);
  const [zs2, setZs2] = useState(defaultPreset.zs2);
  const [zs3, setZs3] = useState(defaultPreset.zs3);
  const [etabar, setEtabar] = useState(defaultPreset.etabar);
  const [qsB0, setQsB0] = useState(defaultPreset.B0);
  const [qsI2, setQsI2] = useState(defaultPreset.I2);
  const [B2c, setB2c] = useState(defaultPreset.B2c);
  const [qsB2s, setQsB2s] = useState(defaultPreset.B2s);
  const [p2, setP2] = useState(defaultPreset.p2);
  const [qsSigma0, setQsSigma0] = useState(defaultPreset.sigma0);
  const [minorRadius, setMinorRadius] = useState(defaultPreset.openingRadius);
  const [activeCatalog, setActiveCatalog] = useState<CatalogRow | null>(() =>
    presetToCatalogRow(defaultPreset)
  );
  const [activeName, setActiveName] = useState<string>(defaultPreset.label);

  // Smooth QI state (1st-order r1 only, preserving full rc/zs, B0_vals, I2, sigma0, p_buffer, delta)
  const defaultQiPreset = QI_PRESETS.find((p) => p.slug === "qi-nfp2-smooth") ?? QI_PRESETS[0];
  const [qiNfp, setQiNfp] = useState<number>(defaultQiPreset.nfp);
  const [qiZs2, setQiZs2] = useState<number>(defaultQiPreset.zs[2] ?? 0.14);
  const [qiZs4, setQiZs4] = useState<number>(defaultQiPreset.zs[4] ?? 0.0);
  const [qiRc4, setQiRc4] = useState<number>(defaultQiPreset.rc[4] ?? 0.0);
  const [qiRcExtra, setQiRcExtra] = useState<number[]>(defaultQiPreset.rc);
  const [qiZsExtra, setQiZsExtra] = useState<number[]>(defaultQiPreset.zs);
  const [qiB00, setQiB00] = useState<number>(1.0);
  const [qiB01, setQiB01] = useState<number>(defaultQiPreset.B0_1);
  const [qiI2, setQiI2] = useState<number>(0.0);
  const [qiSigma0, setQiSigma0] = useState<number>(0.0);
  const [qiDBar, setQiDBar] = useState<number>(defaultQiPreset.d_over_curvature);
  const [qiDSvals, setQiDSvals] = useState<number[]>(defaultQiPreset.d_svals);
  const [qiOmnMethod, setQiOmnMethod] = useState<QiOmnMethod>(defaultQiPreset.omn_method);
  const [qiKBuffer, setQiKBuffer] = useState<number>(defaultQiPreset.k_buffer);
  const [qiPBuffer, setQiPBuffer] = useState<number>(defaultQiPreset.p_buffer);
  const [qiDelta, setQiDelta] = useState<number>((0.2 * Math.PI) / defaultQiPreset.nfp);
  const [qiRadius, setQiRadius] = useState<number>(defaultQiPreset.radius);

  const [acceptedResult, setAcceptedResult] =
    useState<AcceptedWorkerResult<WorkerSolution> | null>(null);
  const [acceptedAux, setAcceptedAux] = useState<{
    key: string;
    vmecBoundary: VmecBoundaryData | null;
    vmecBoundaryError: string | null;
    validityWarnings: string[];
    fieldJetTarget: NearAxisFieldJetTarget | null;
  } | null>(null);
  const [runtimeMs, setRuntimeMs] = useState<number | null>(null);
  const [copyStatus, setCopyStatus] = useState<string | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const requestIdRef = useRef(0);
  const requestKeyMapRef = useRef<Map<number, string>>(new Map());

  const applyPreset = (p: PresetSpec) => {
    setMode("qs");
    setActivePresetSlug(p.slug);
    setNfp(p.nfp);
    setQsRcBase([...p.rc]);
    setQsZsBase([...p.zs]);
    setRc1(p.rc1);
    setRc2(p.rc2);
    setRc3(p.rc3);
    setZs1(p.zs1);
    setZs2(p.zs2);
    setZs3(p.zs3);
    setEtabar(p.etabar);
    setQsB0(p.B0);
    setQsI2(p.I2);
    setB2c(p.B2c);
    setQsB2s(p.B2s);
    setP2(p.p2);
    setQsSigma0(p.sigma0);
    setMinorRadius(p.openingRadius);
    setActiveCatalog(presetToCatalogRow(p));
    setActiveName(p.label);
  };

  const applyQiPreset = (p: QiPresetSpec) => {
    setMode("qi");
    setActivePresetSlug(p.slug);
    setQiNfp(p.nfp);
    setQiRcExtra([...p.rc]);
    setQiZsExtra([...p.zs]);
    setQiZs2(p.zs[2] ?? 0.14);
    setQiZs4(p.zs[4] ?? 0.0);
    setQiRc4(p.rc[4] ?? 0.0);
    setQiB00(1.0);
    setQiB01(p.B0_1);
    setQiI2(0.0);
    setQiSigma0(0.0);
    setQiDBar(p.d_over_curvature);
    setQiDSvals([...p.d_svals]);
    setQiOmnMethod(p.omn_method);
    setQiKBuffer(p.k_buffer);
    setQiPBuffer(p.p_buffer);
    setQiDelta(p.delta ?? (0.2 * Math.PI) / p.nfp);
    setQiRadius(p.radius);
    setActiveCatalog(null);
    setActiveName(p.label);
  };

  // Load initial configuration from ?id=, ?preset=, or ?nearax=
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const nearaxSlug = params.get("nearax");
    if (nearaxSlug && /^[a-z0-9_-]{1,64}$/i.test(nearaxSlug)) {
      fetch(`${base}data/nearax-db-v1/catalog.json`)
        .then((r) => (r.ok ? (r.json() as Promise<{ entries: NearaxDatabaseEntry[] }>) : null))
        .then((data) => {
          const hit = data?.entries.find((e) => e.slug === nearaxSlug);
          if (!hit) return;
          const full = extractFullNearaxBuilderInputs(hit);
          setActivePresetSlug(hit.slug);
          if (full.mode === "qi") {
            setMode("qi");
            setQiNfp(full.nfp);
            setQiRcExtra(full.rc);
            setQiZsExtra(full.zs);
            setQiZs2(full.zs[2] ?? 0.14);
            setQiZs4(full.zs[4] ?? 0.0);
            setQiRc4(full.rc[4] ?? 0.0);
            setQiB00(full.B0_vals[0] ?? 1.0);
            setQiB01(full.B0_vals[1] ?? 0.12);
            setQiI2(full.I2);
            setQiSigma0(full.sigma0);
            setQiDBar(full.d_over_curvature);
            setQiDSvals(full.d_svals);
            setQiOmnMethod(full.omn_method);
            setQiKBuffer(full.k_buffer);
            setQiPBuffer(full.p_buffer);
            setQiDelta(full.delta);
            setQiRadius(full.evalRadius);
            setActiveCatalog(null);
            setActiveName(hit.name);
          } else {
            setMode("qs");
            setQsOrder(full.order);
            setNfp(full.nfp);
            setQsRcBase(full.rc);
            setQsZsBase(full.zs);
            setRc1(full.rc[1] ?? 0.0);
            setRc2(full.rc[2] ?? 0.0);
            setRc3(full.rc[3] ?? 0.0);
            setZs1(full.zs[1] ?? 0.0);
            setZs2(full.zs[2] ?? 0.0);
            setZs3(full.zs[3] ?? 0.0);
            setEtabar(full.etabar);
            setQsB0(full.B0);
            setQsI2(full.I2);
            setB2c(full.B2c);
            setQsB2s(full.B2s);
            setP2(full.p2);
            setQsSigma0(full.sigma0);
            setMinorRadius(full.evalRadius);
            setActiveCatalog(null);
            setActiveName(hit.name);
          }
        })
        .catch(() => {});
      return;
    }

    const rawId = params.get("id");
    const idParam = rawId && /^\d{1,7}$/.test(rawId) ? Number(rawId) : NaN;
    if (Number.isInteger(idParam) && idParam >= 1 && idParam <= 245028) {
      fetchCatalogMeta(base)
        .then((meta) => fetchFullRowById(base, meta, idParam))
        .then((row) => {
          if (!row) return;
          setMode("qs");
          setActivePresetSlug(`xgstels-${row.id}`);
          setNfp(row.nfp);
          setQsRcBase([1.0, row.rc1 ?? 0, row.rc2 ?? 0, row.rc3 ?? 0]);
          setQsZsBase([0.0, row.zs1 ?? 0, row.zs2 ?? 0, row.zs3 ?? 0]);
          setRc1(row.rc1 ?? 0);
          setRc2(row.rc2 ?? 0);
          setRc3(row.rc3 ?? 0);
          setZs1(row.zs1 ?? 0);
          setZs2(row.zs2 ?? 0);
          setZs3(row.zs3 ?? 0);
          setEtabar(row.etabar ?? 1);
          setQsB0(1.0);
          setQsI2(0.0);
          setB2c(row.B2c ?? 0);
          setQsB2s(0.0);
          setP2(row.p2 ?? 0);
          setQsSigma0(0.0);
          setMinorRadius(Math.min(0.04, 0.35 * row.r_singularity));
          setActiveCatalog(row);
          setActiveName(`Database #${row.id}`);
        })
        .catch(() => {});
      return;
    }

    const presetParam = params.get("preset");
    if (presetParam && /^[a-z0-9_-]{1,64}$/i.test(presetParam)) {
      const resolvedSlug = LEGACY_PRESET_MAP[presetParam] ?? presetParam;
      const found = PRESETS.find((p) => p.slug === resolvedSlug);
      if (found) applyPreset(found);
      const foundQi = QI_PRESETS.find((p) => p.slug === presetParam);
      if (foundQi) applyQiPreset(foundQi);
    }
  }, [base]);

  const effectiveQsRc = mergeQsAxisHarmonics(qsRcBase, rc1, rc2, rc3, 1.0);
  const effectiveQsZs = mergeQsAxisHarmonics(qsZsBase, zs1, zs2, zs3, 0.0);

  const effectiveQiRc = (() => {
    const arr = [...qiRcExtra];
    while (arr.length < 5) arr.push(0.0);
    if (!Number.isFinite(arr[0]) || arr[0] <= 0) arr[0] = 1.0;
    arr[4] = qiRc4;
    return arr;
  })();
  const effectiveQiZs = (() => {
    const arr = [...qiZsExtra];
    while (arr.length < 5) arr.push(0.0);
    arr[0] = 0.0;
    arr[2] = qiZs2;
    arr[4] = qiZs4;
    return arr;
  })();

  const maxCap =
    mode === "qs" && activeCatalog && Number.isFinite(activeCatalog.r_singularity)
      ? 0.85 * activeCatalog.r_singularity
      : undefined;

  const workerPayload =
    mode === "qi"
      ? {
          mode: "qi" as const,
          order: "r1" as const,
          input: { rc: [1.0], zs: [0.0], nfp: qiNfp, etabar: 1.0 },
          qiInput: {
            nfp: qiNfp,
            rc: effectiveQiRc,
            zs: effectiveQiZs,
            B0_vals: [qiB00, qiB01],
            d_over_curvature: qiDBar,
            d_svals: qiDSvals,
            omn_method: qiOmnMethod,
            k_buffer: qiKBuffer,
            p_buffer: qiPBuffer,
            delta: qiDelta,
            sigma0: qiSigma0,
            I2: qiI2,
            nphi: 61,
          },
          requestedRadius: qiRadius,
          includeBoozer: true,
          includeVmecBoundary: true,
        }
      : {
          mode: "qs" as const,
          order: qsOrder,
          input: {
            rc: effectiveQsRc,
            zs: effectiveQsZs,
            nfp,
            etabar,
            B0: qsB0,
            I2: qsI2,
            B2c,
            B2s: qsB2s,
            p2,
            sigma0: qsSigma0,
            nphi: qsOrder === "r2" ? 51 : 71,
          },
          requestedRadius: minorRadius,
          maxRadiusOverride: maxCap,
          includeBoozer: true,
          includeVmecBoundary: true,
        };

  const currentSolveKey = builderWorkerPayloadKey(workerPayload);

  useEffect(() => {
    const worker = new Worker(new URL("../workers/nearAxisPhysics.worker.ts", import.meta.url), {
      type: "module",
    });
    workerRef.current = worker;

    worker.onmessage = (
      ev: MessageEvent<{
        requestId: number;
        status: "ok" | "infeasible";
        reason?: string;
        runtimeMs?: number;
        solution?: WorkerSolution;
        mesh?: FluxSurfaceMesh;
        boozer?: BoozerHeatmap | null;
        vmecBoundary?: VmecBoundaryData | null;
        vmecBoundaryError?: string | null;
        validityWarnings?: string[];
        fieldJetTarget?: NearAxisFieldJetTarget | null;
      }>
    ) => {
      const msg = ev.data;
      if (msg.requestId !== requestIdRef.current) return;
      const reqKey = requestKeyMapRef.current.get(msg.requestId);
      requestKeyMapRef.current.clear();
      if (!reqKey) return;

      if (typeof msg.runtimeMs === "number") setRuntimeMs(msg.runtimeMs);

      if (msg.status !== "ok" || !msg.solution || !msg.mesh) {
        setAcceptedResult({
          key: reqKey,
          status: "error",
          solution: null,
          mesh: null,
          boozer: null,
          reason: msg.reason || "These inputs do not give a near-axis design",
        });
        setAcceptedAux({
          key: reqKey,
          vmecBoundary: null,
          vmecBoundaryError: null,
          validityWarnings: [],
          fieldJetTarget: null,
        });
        return;
      }

      setAcceptedResult({
        key: reqKey,
        status: "ok",
        solution: msg.solution,
        mesh: msg.mesh,
        boozer: msg.boozer ?? null,
        reason: null,
      });
      setAcceptedAux({
        key: reqKey,
        vmecBoundary: msg.vmecBoundary ?? null,
        vmecBoundaryError: msg.vmecBoundaryError ?? null,
        validityWarnings: msg.validityWarnings ?? [],
        fieldJetTarget: msg.fieldJetTarget ?? null,
      });
    };

    return () => {
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  useEffect(() => {
    const worker = workerRef.current;
    if (!worker) return;
    const reqId = ++requestIdRef.current;
    requestKeyMapRef.current.set(reqId, currentSolveKey);
    worker.postMessage({ requestId: reqId, ...workerPayload });
  }, [currentSolveKey]);

  const reconciled = selectCurrentBuilderResult(acceptedResult, currentSolveKey);
  const { solution, exportSolution, mesh, boozer, infeasibleReason, isComputing, isCurrent } =
    reconciled;
  const auxCurrent = acceptedAux && acceptedAux.key === currentSolveKey ? acceptedAux : null;
  const vmecBoundary = isCurrent && auxCurrent ? auxCurrent.vmecBoundary : null;
  const vmecBoundaryError = isCurrent && auxCurrent ? auxCurrent.vmecBoundaryError : null;
  const validityWarnings = isCurrent && auxCurrent ? auxCurrent.validityWarnings : [];
  const fieldJetTarget = isCurrent && auxCurrent ? auxCurrent.fieldJetTarget : null;
  const canExport = isCurrent && exportSolution !== null;
  const canExportVmec = canExport && vmecBoundary !== null;
  const activeNfp = mode === "qi" ? qiNfp : nfp;
  const activeRadius = mesh?.rEval ?? (mode === "qi" ? qiRadius : minorRadius);

  const editQs = (setter: (v: number) => void) => (v: number) => {
    setActiveCatalog(null);
    setActivePresetSlug(null);
    setActiveName("Custom QS design");
    setter(v);
  };

  const editQi = (setter: (v: number) => void) => (v: number) => {
    setActiveCatalog(null);
    setActivePresetSlug(null);
    setActiveName("Custom Smooth QI design");
    setter(v);
  };

  const currentScriptSpec = (): NearaxScriptSpec => {
    if (mode === "qi") {
      return {
        title: activeName,
        slug: activePresetSlug ?? `custom_qi_nfp${qiNfp}`,
        mode: "qi",
        order: "r1",
        nfp: qiNfp,
        rc: solution?.effectiveRc ?? effectiveQiRc,
        zs: solution?.effectiveZs ?? effectiveQiZs,
        evalRadius: activeRadius,
        nphi: 99,
        B0_vals: [qiB00, qiB01],
        d_over_curvature: qiDBar,
        d_svals: qiDSvals,
        omn_method: qiOmnMethod,
        k_buffer: qiKBuffer,
        p_buffer: qiPBuffer,
        delta: qiDelta,
        sigma0: qiSigma0,
        I2: qiI2,
        vmecMpol: vmecBoundary?.mpol ?? 12,
        vmecNtor: vmecBoundary?.ntor ?? 30,
      };
    }
    return {
      title: activeName,
      slug: activeCatalog
        ? `xgstels_${activeCatalog.id}`
        : activePresetSlug ?? `custom_qs_nfp${nfp}`,
      mode: "qs",
      order: qsOrder === "r2" ? "r2" : "r1",
      nfp,
      rc: effectiveQsRc,
      zs: effectiveQsZs,
      evalRadius: activeRadius,
      nphi: 71,
      etabar,
      B0: qsB0,
      I2: qsI2,
      p2,
      B2c,
      B2s: qsB2s,
      sigma0: qsSigma0,
      vmecMpol: vmecBoundary?.mpol ?? 12,
      vmecNtor: vmecBoundary?.ntor ?? 30,
    };
  };

  const notifyCopy = (label: string, ok: boolean) => {
    setCopyStatus(ok ? `Copied ${label}.` : `Clipboard unavailable for ${label}.`);
    setTimeout(() => setCopyStatus(null), 2400);
  };

  const handleOpenCoilSolver = () => {
    if (!canExportVmec || !vmecBoundary) return;
    const spec = currentScriptSpec();
    const handoffId = `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
    try {
      sessionStorage.setItem(
        LIVE_BUILDER_SURFACE_KEY,
        JSON.stringify({
          schemaVersion: BUILDER_HANDOFF_SCHEMA_VERSION,
          handoffId,
          createdAt: Date.now(),
          name: activeName,
          slug: spec.slug,
          nfp: activeNfp,
          B0: mode === "qi" ? qiB00 : qsB0,
          B0Vals: mode === "qi" ? [qiB00, qiB01] : undefined,
          G0: mode === "qi" ? solution?.G0 : undefined,
          minR0: solution?.min_R0,
          minLGradB: solution?.min_L_grad_B,
          I2: mode === "qi" ? qiI2 : qsI2,
          p2: mode === "qi" ? 0.0 : p2,
          boundary: vmecBoundary,
          scriptSpec: spec,
          fieldJetTarget: fieldJetTarget
            ? {
                ...fieldJetTarget,
                name: activeName,
                slug: spec.slug,
                phi: Array.from(fieldJetTarget.phi),
                axisPoints: Array.from(fieldJetTarget.axisPoints),
                axisNormals: Array.from(fieldJetTarget.axisNormals),
                axisBinormals: Array.from(fieldJetTarget.axisBinormals),
                BTarget: Array.from(fieldJetTarget.BTarget),
                gradBTarget: Array.from(fieldJetTarget.gradBTarget),
              }
            : null,
        })
      );
    } catch {
      setCopyStatus("Could not save the design in this browser tab. Enable session storage or export VMEC/NEARAX files instead.");
      return;
    }
    window.location.href = `${base}coils/axis/?source=builder&handoff=${encodeURIComponent(handoffId)}`;
  };

  // Full-fidelity JSON/CSV exports use currentScriptSpec() + exportSolution directly

  const r2Data = solution?.r2 ?? null;
  const noRadius = Boolean(mesh) && !hasUsableRadius(activeRadius);
  const notes = solution
    ? plasmaNotes(mode === "qi" ? qiI2 : qsI2, mode === "qs" && r2Data ? p2 : null)
    : [];

  const handleSwitchMode = (nextMode: "qs" | "qi") => {
    if (nextMode === mode) return;
    const nextMeta = resolveBuilderModeSwitchMetadata(nextMode, nextMode === "qi" ? qiNfp : nfp);
    setMode(nextMode);
    setActivePresetSlug(nextMeta.activePresetSlug);
    setActiveCatalog(nextMeta.activeCatalog);
    setActiveName(nextMeta.activeName);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.75rem",
          paddingBottom: "0.85rem",
          borderBottom: "1px solid var(--rule)",
        }}
      >
        <div className="btn-row" role="tablist" aria-label="Near-axis solver mode">
          <button
            type="button"
            role="tab"
            aria-selected={mode === "qs"}
            className={`btn btn-sm ${mode === "qs" ? "btn-active" : ""}`}
            onClick={() => handleSwitchMode("qs")}
          >
            Quasisymmetric (Qsc)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "qi"}
            className={`btn btn-sm ${mode === "qi" ? "btn-active" : ""}`}
            onClick={() => handleSwitchMode("qi")}
          >
            Smooth Quasi-Isodynamic (Qic · r1 only)
          </button>
          {mode === "qs" && (
            <>
              <span className="builder-tab-sep" aria-hidden="true" />
              <button
                type="button"
                className={`btn btn-sm ${qsOrder === "r1" ? "btn-active" : ""}`}
                onClick={() => setQsOrder("r1")}
              >
                1st order (r1)
              </button>
              <button
                type="button"
                className={`btn btn-sm ${qsOrder === "r2" ? "btn-active" : ""}`}
                onClick={() => setQsOrder("r2")}
              >
                2nd order (r2)
              </button>
            </>
          )}
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "0.75rem" }}>
          {runtimeMs !== null && (
            <span className="mono" style={{ fontSize: "0.78rem", color: "var(--ok)" }}>
              {runtimeMs.toFixed(1)} ms
            </span>
          )}
          <button
            type="button"
            className="btn btn-sm btn-primary"
            disabled={!canExportVmec}
            onClick={handleOpenCoilSolver}
          >
            Build Coils for This Stellarator &rarr;
          </button>
        </div>
      </div>

      <div className="panel-split">
        <aside className="studio-rail">
          <div className="card" style={{ paddingTop: 0 }}>
            <strong style={{ fontSize: "0.86rem", display: "block", marginBottom: "0.45rem" }}>
              {mode === "qs" ? "QS starting designs" : "Smooth QI starting designs (1 to 5 periods)"}
            </strong>
            <div className="btn-row" style={{ marginBottom: "0.85rem" }}>
              {mode === "qs"
                ? PRESETS.map((p) => (
                    <button
                      key={p.slug}
                      type="button"
                      className={`btn btn-sm ${activePresetSlug === p.slug ? "btn-active" : ""}`}
                      onClick={() => applyPreset(p)}
                    >
                      {p.label}
                    </button>
                  ))
                : QI_PRESETS.map((p) => (
                    <button
                      key={p.slug}
                      type="button"
                      className={`btn btn-sm ${activePresetSlug === p.slug ? "btn-active" : ""}`}
                      onClick={() => applyQiPreset(p)}
                    >
                      {p.label}
                    </button>
                  ))}
            </div>

            {mode === "qs" ? (
              <div>
                <div className="slider-row">
                  <span>nfp</span>
                  <input
                    aria-label="Field periods nfp"
                    type="range"
                    min={1}
                    max={6}
                    step={1}
                    value={nfp}
                    onChange={(e) => editQs(setNfp)(Number(e.target.value))}
                  />
                  <span className="mono">{nfp}</span>
                </div>
                <div className="slider-row">
                  <span>{plainName("rc1")}</span>
                  <input
                    aria-label={plainName("rc1")}
                    type="range"
                    min={-0.75}
                    max={0.75}
                    step={0.005}
                    value={rc1}
                    onChange={(e) => editQs(setRc1)(Number(e.target.value))}
                  />
                  <input
                    aria-label={plainName("rc1")}
                    className="input-sm"
                    type="number"
                    step="0.005"
                    value={rc1}
                    onChange={(e) => editQs(setRc1)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>{plainName("rc2")}</span>
                  <input
                    aria-label={plainName("rc2")}
                    type="range"
                    min={-0.25}
                    max={0.25}
                    step={0.002}
                    value={rc2}
                    onChange={(e) => editQs(setRc2)(Number(e.target.value))}
                  />
                  <input
                    aria-label={plainName("rc2")}
                    className="input-sm"
                    type="number"
                    step="0.002"
                    value={rc2}
                    onChange={(e) => editQs(setRc2)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>{plainName("rc3")}</span>
                  <input
                    aria-label={plainName("rc3")}
                    type="range"
                    min={-0.08}
                    max={0.08}
                    step={0.001}
                    value={rc3}
                    onChange={(e) => editQs(setRc3)(Number(e.target.value))}
                  />
                  <input
                    aria-label={plainName("rc3")}
                    className="input-sm"
                    type="number"
                    step="0.001"
                    value={rc3}
                    onChange={(e) => editQs(setRc3)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>{plainName("zs1")}</span>
                  <input
                    aria-label={plainName("zs1")}
                    type="range"
                    min={-0.75}
                    max={0.75}
                    step={0.005}
                    value={zs1}
                    onChange={(e) => editQs(setZs1)(Number(e.target.value))}
                  />
                  <input
                    aria-label={plainName("zs1")}
                    className="input-sm"
                    type="number"
                    step="0.005"
                    value={zs1}
                    onChange={(e) => editQs(setZs1)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>{plainName("zs2")}</span>
                  <input
                    aria-label={plainName("zs2")}
                    type="range"
                    min={-0.25}
                    max={0.25}
                    step={0.002}
                    value={zs2}
                    onChange={(e) => editQs(setZs2)(Number(e.target.value))}
                  />
                  <input
                    aria-label={plainName("zs2")}
                    className="input-sm"
                    type="number"
                    step="0.002"
                    value={zs2}
                    onChange={(e) => editQs(setZs2)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>{plainName("zs3")}</span>
                  <input
                    aria-label={plainName("zs3")}
                    type="range"
                    min={-0.08}
                    max={0.08}
                    step={0.001}
                    value={zs3}
                    onChange={(e) => editQs(setZs3)(Number(e.target.value))}
                  />
                  <input
                    aria-label={plainName("zs3")}
                    className="input-sm"
                    type="number"
                    step="0.001"
                    value={zs3}
                    onChange={(e) => editQs(setZs3)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>etabar</span>
                  <input
                    aria-label="etabar"
                    type="range"
                    min={-2.5}
                    max={2.5}
                    step={0.02}
                    value={etabar}
                    onChange={(e) => editQs(setEtabar)(Number(e.target.value))}
                  />
                  <input
                    aria-label="etabar"
                    className="input-sm"
                    type="number"
                    step="0.02"
                    value={etabar}
                    onChange={(e) => editQs(setEtabar)(Number(e.target.value))}
                  />
                </div>
                {qsOrder === "r2" && (
                  <>
                    <div className="slider-row">
                      <span>B2c</span>
                      <input
                        aria-label="B2c"
                        type="range"
                        min={-3.0}
                        max={3.0}
                        step={0.02}
                        value={B2c}
                        onChange={(e) => editQs(setB2c)(Number(e.target.value))}
                      />
                      <input
                        aria-label="B2c"
                        className="input-sm"
                        type="number"
                        step="0.02"
                        value={B2c}
                        onChange={(e) => editQs(setB2c)(Number(e.target.value))}
                      />
                    </div>
                    <div className="slider-row">
                      <span>p2 (kPa/m2)</span>
                      <input
                        aria-label="Pressure p2 in kPa per m^2"
                        type="range"
                        min={-2000}
                        max={0}
                        step={10}
                        value={Math.round(p2 / 1000)}
                        onChange={(e) => editQs(setP2)(Number(e.target.value) * 1000)}
                      />
                      <span className="mono">{(p2 / 1000).toFixed(0)}</span>
                    </div>
                  </>
                )}
                <div className="slider-row">
                  <span>radius r</span>
                  <input
                    aria-label="Minor radius r in m"
                    type="range"
                    min={0.01}
                    max={0.14}
                    step={0.001}
                    value={minorRadius}
                    onChange={(e) => setMinorRadius(Number(e.target.value))}
                  />
                  <span className="mono">{noRadius ? "none" : `${activeRadius.toFixed(3)} m`}</span>
                </div>
              </div>
            ) : (
              <div>
                <div className="slider-row">
                  <span>nfp</span>
                  <input
                    aria-label="Field periods nfp"
                    type="range"
                    min={1}
                    max={5}
                    step={1}
                    value={qiNfp}
                    onChange={(e) => {
                      const nextNfp = Number(e.target.value);
                      const matching = QI_PRESETS.find((p) => p.nfp === nextNfp);
                      if (matching) applyQiPreset(matching);
                      else editQi(setQiNfp)(nextNfp);
                    }}
                  />
                  <span className="mono">{qiNfp}</span>
                </div>
                <div className="slider-row">
                  <span>{plainName("zs2")}</span>
                  <input
                    aria-label={plainName("zs2")}
                    type="range"
                    min={-0.38}
                    max={0.38}
                    step={0.005}
                    value={qiZs2}
                    onChange={(e) => editQi(setQiZs2)(Number(e.target.value))}
                  />
                  <input
                    aria-label={plainName("zs2")}
                    className="input-sm"
                    type="number"
                    step="0.005"
                    value={qiZs2}
                    onChange={(e) => editQi(setQiZs2)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>{plainName("zs4")}</span>
                  <input
                    aria-label={plainName("zs4")}
                    type="range"
                    min={-0.1}
                    max={0.1}
                    step={0.002}
                    value={qiZs4}
                    onChange={(e) => editQi(setQiZs4)(Number(e.target.value))}
                  />
                  <input
                    aria-label={plainName("zs4")}
                    className="input-sm"
                    type="number"
                    step="0.002"
                    value={qiZs4}
                    onChange={(e) => editQi(setQiZs4)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>{plainName("rc4")}</span>
                  <input
                    aria-label={plainName("rc4")}
                    type="range"
                    min={-0.1}
                    max={0.1}
                    step={0.002}
                    value={qiRc4}
                    onChange={(e) => editQi(setQiRc4)(Number(e.target.value))}
                  />
                  <input
                    aria-label={plainName("rc4")}
                    className="input-sm"
                    type="number"
                    step="0.002"
                    value={qiRc4}
                    onChange={(e) => editQi(setQiRc4)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>B0_1 (mod)</span>
                  <input
                    aria-label="Field modulation B0_1 in T"
                    type="range"
                    min={0.03}
                    max={0.3}
                    step={0.005}
                    value={qiB01}
                    onChange={(e) => editQi(setQiB01)(Number(e.target.value))}
                  />
                  <span className="mono">{qiB01.toFixed(3)} T</span>
                </div>
                <div className="slider-row">
                  <span>d / kappa</span>
                  <input
                    aria-label="d / kappa"
                    type="range"
                    min={0.0}
                    max={1.4}
                    step={0.02}
                    value={qiDBar}
                    onChange={(e) => editQi(setQiDBar)(Number(e.target.value))}
                  />
                  <span className="mono">{qiDBar.toFixed(2)}</span>
                </div>
                <div className="slider-row">
                  <span>QI label</span>
                  <select
                    aria-label="QI label"
                    className="select-sm"
                    value={qiOmnMethod}
                    onChange={(e) => setQiOmnMethod(e.target.value as QiOmnMethod)}
                  >
                    <option value="simple-fourier">simple-fourier</option>
                    <option value="non-zone-smoother">non-zone-smoother</option>
                    <option value="non-zone">non-zone</option>
                    <option value="non-zone-fourier">non-zone-fourier</option>
                    <option value="buffer">buffer (C2 quartic)</option>
                  </select>
                  <span className="mono">k={qiKBuffer}</span>
                </div>
                <div className="slider-row">
                  <span>k_buffer</span>
                  <input
                    aria-label="k_buffer"
                    type="range"
                    min={2}
                    max={7}
                    step={1}
                    value={qiKBuffer}
                    onChange={(e) => {
                      const k = Number(e.target.value);
                      setQiKBuffer(k);
                      setQiPBuffer(k + 1);
                    }}
                  />
                  <span className="mono">{qiKBuffer}</span>
                </div>
                <div className="slider-row">
                  <span>radius r</span>
                  <input
                    aria-label="Minor radius r in m"
                    type="range"
                    min={0.01}
                    max={0.08}
                    step={0.001}
                    value={qiRadius}
                    onChange={(e) => setQiRadius(Number(e.target.value))}
                  />
                  <span className="mono">{noRadius ? "none" : `${activeRadius.toFixed(3)} m`}</span>
                </div>
                {solution?.effectiveRc && (
                  <p style={{ margin: "0.4rem 0 0", fontSize: "0.75rem", color: "var(--ink-muted)" }}>
                    Inflection-enforced rc2 ={" "}
                    <span className="mono">{(solution.effectiveRc[2] ?? 0).toFixed(5)}</span>.
                  </p>
                )}
              </div>
            )}
          </div>

          <div className="card">
            <strong style={{ fontSize: "0.86rem", display: "block", marginBottom: "0.45rem" }}>
              VMEX, VMEC, NEARAX &amp; ESSOS Exports
            </strong>
            <div className="btn-row" style={{ marginBottom: "0.4rem" }}>
              <button
                type="button"
                className="btn btn-sm btn-accent"
                disabled={!canExportVmec}
                onClick={() => {
                  const spec = currentScriptSpec();
                  triggerTextDownload(`vmex_${spec.slug}.py`, buildVmexPythonScript(spec), "text/x-python");
                }}
              >
                VMEX ({mode === "qi" ? "r1" : qsOrder}) .py
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!canExportVmec}
                onClick={async () => {
                  notifyCopy(
                    `VMEX (${mode === "qi" ? "r1" : qsOrder}) .py`,
                    await copyTextToClipboard(buildVmexPythonScript(currentScriptSpec()))
                  );
                }}
              >
                Copy VMEX
              </button>
            </div>
            <div className="btn-row" style={{ marginBottom: "0.4rem" }}>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!canExportVmec}
                onClick={() => {
                  if (!vmecBoundary) return;
                  const spec = currentScriptSpec();
                  triggerTextDownload(
                    `input.${spec.slug}`,
                    formatVmecInputNamelist(vmecBoundary, activeNfp, spec.title),
                    "text/plain"
                  );
                }}
              >
                VMEC input.*
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!canExport}
                onClick={() => {
                  const spec = currentScriptSpec();
                  triggerTextDownload(
                    `nearax_${spec.slug}.py`,
                    buildNearaxWave2Script(spec),
                    "text/x-python"
                  );
                }}
              >
                NEARAX .py
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!canExport}
                onClick={() => {
                  const spec = currentScriptSpec();
                  triggerTextDownload(
                    `essos_coils_${spec.slug}.py`,
                    buildEssosQuickScriptFromSpec(spec),
                    "text/x-python"
                  );
                }}
              >
                ESSOS Coils .py
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!canExport}
                onClick={() => {
                  if (!exportSolution) return;
                  triggerTextDownload(
                    "nearaxis_config.json",
                    builderSpecToJson(currentScriptSpec(), exportSolution, activeCatalog),
                    "application/json"
                  );
                }}
              >
                JSON
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!canExport}
                onClick={() => {
                  if (!exportSolution) return;
                  triggerTextDownload(
                    "nearaxis_config.csv",
                    builderSpecToCsv(currentScriptSpec(), exportSolution, activeCatalog),
                    "text/csv"
                  );
                }}
              >
                CSV
              </button>
            </div>
            {copyStatus && (
              <p style={{ margin: "0.35rem 0 0", fontSize: "0.78rem", color: "var(--ok)" }}>
                {copyStatus}
              </p>
            )}
          </div>

          {!noRadius && (
            <div className="card">
              <strong style={{ fontSize: "0.86rem", display: "block", marginBottom: "0.45rem" }}>
                Boozer |B| Contours
              </strong>
              <BoozerContourCanvas
                heatmap={boozer}
                nfp={activeNfp}
                iota={solution?.iota}
                height={195}
                caption={
                  mode === "qi"
                    ? "Poloidally closed contours of smooth quasi-isodynamic |B|."
                    : solution?.helicity === 0
                      ? "Horizontal bands show quasiaxisymmetry along toroidal angle varphi."
                      : `Diagonal bands follow helical symmetry (N = ${solution?.helicity ?? 0}).`
                }
              />
            </div>
          )}
        </aside>

        <div style={{ display: "flex", flexDirection: "column", gap: "1rem", minWidth: 0 }}>
          {infeasibleReason && (
            <div className="alert-banner msg-first">
              Infeasible geometry: {infeasibleReason}. Results cleared and exports disabled until inputs are valid.
            </div>
          )}
          {!infeasibleReason && !noRadius && vmecBoundaryError && (
            <div className="alert-banner msg-first">
              VMEC / VMEX / coil export blocked: {vmecBoundaryError}
            </div>
          )}
          {!infeasibleReason && validityWarnings.length > 0 && (
            <div
              className="alert-banner msg-first"
              style={{ borderLeftColor: "var(--warn)", background: "#fdf7ee", color: "#6b3b09" }}
            >
              <strong>Expansion validity warning:</strong> {validityWarnings.join(" ")}
            </div>
          )}

          {notes.length > 0 && (
            <p className="msg-first" style={{ margin: 0, fontSize: "0.86rem" }}>
              {notes.join(" ")}
            </p>
          )}

          {solution && (
            <div style={{ opacity: isComputing ? 0.6 : 1, transition: "opacity 120ms ease" }}>
              <div className="grid-4">
                <div className="stat-card">
                  <div className="stat-label">iota / iota_N</div>
                  <div className="stat-value">
                    {solution.iota.toFixed(4)}
                    <span style={{ fontSize: "0.8rem", color: "var(--ink-muted)", marginLeft: "0.35rem" }}>
                      ({solution.iotaN.toFixed(2)})
                    </span>
                  </div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Max Elongation</div>
                  <div className="stat-value">{solution.max_elongation.toFixed(3)}</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">{plainName("min_L_grad_B")}</div>
                  <div className="stat-value">{solution.min_L_grad_B.toFixed(4)} m</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Axis / Helicity N (turns)</div>
                  <div className="stat-value">
                    {`${solution.axis_length.toFixed(2)} m / ${mode === "qi" ? -solution.helicity * solution.nfp : solution.helicity}`}
                  </div>
                </div>
              </div>

              {r2Data && mode === "qs" && (
                <div className="grid-4" style={{ borderTop: "none" }}>
                  <div className="stat-card">
                    <div className="stat-label">Singularity radius (r / r_sing)</div>
                    <div className="stat-value">
                      {noRadius ? (
                        "not defined"
                      ) : (
                        <>
                          {r2Data.r_singularity.toFixed(4)} m
                          <span style={{ fontSize: "0.78rem", color: "var(--ink-muted)", marginLeft: "0.3rem" }}>
                            ({(activeRadius / Math.max(r2Data.r_singularity, 1e-6)).toFixed(2)})
                          </span>
                        </>
                      )}
                    </div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">{plainName("B20_variation")}</div>
                    <div className="stat-value">
                      {noRadius ? "not defined" : `${r2Data.B20_variation.toFixed(4)} T/m²`}
                    </div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">Magnetic well or hill (d2V/dpsi2)</div>
                    <div
                      className="stat-value"
                      style={{ color: !noRadius && r2Data.d2_volume_d_psi2 < 0 ? "var(--ok)" : "var(--ink)" }}
                    >
                      {noRadius ? "not defined" : wellText(r2Data.d2_volume_d_psi2)}
                    </div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">DMerc * r^2</div>
                    <div className="stat-value">
                      {noRadius ? "not defined" : mercierText(p2, r2Data.DMerc_times_r2)}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          <div
            className="plot-first"
            style={{ opacity: isComputing && mesh ? 0.6 : 1, transition: "opacity 120ms ease" }}
          >
            {infeasibleReason || noRadius ? (
              <div
                style={{
                  height: 500,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  color: "var(--ink-muted)",
                  fontSize: "0.9rem",
                  textAlign: "center",
                  padding: "1rem",
                  background: "var(--paper-soft)",
                }}
              >
                {noRadius
                  ? "No flux surface to show. These inputs leave no usable radius."
                  : "3D flux surface cleared because the current inputs do not form a valid near-axis design."}
              </div>
            ) : (
              <FluxSurface3D
                mesh={mesh}
                height={500}
                title={`${mode === "qi" ? "Smooth QI (r1)" : `QS (${solution?.order ?? qsOrder})`} Flux Surface · r = ${activeRadius.toFixed(3)} m`}
              />
            )}
          </div>

          {solution && mesh && !noRadius && (
            <div style={{ opacity: isComputing ? 0.6 : 1, transition: "opacity 120ms ease" }}>
              <DiagnosticChart
                series={solution}
                crossSections={mesh.crossSections}
                activeRadius={activeRadius}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
