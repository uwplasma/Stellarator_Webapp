import { useEffect, useRef, useState } from "react";
import { fetchCatalogMeta, fetchFullRowById, type CatalogRow } from "../lib/binaryCatalog";
import {
  buildBuilderExportRecord,
  rowToJson,
  rowsToCsv,
  triggerTextDownload,
} from "../lib/exportFormats";
import {
  builderSolveInputKey,
  selectCurrentBuilderResult,
  type AcceptedWorkerResult,
} from "../lib/builderWorkerState";
import type { BoozerHeatmap, FluxSurfaceMesh } from "../lib/nearAxisMath";
import type { QiOmnMethod } from "../lib/nearAxisQi";
import type { NearAxisFieldJetTarget } from "../lib/fieldJetCoilSolver";
import type { VmecBoundaryData } from "../lib/vmecSurface";
import {
  buildNearaxWave2Script,
  buildVmexPythonScript,
  copyTextToClipboard,
  formatVmecInputNamelist,
  type NearaxDatabaseEntry,
  type NearaxScriptSpec,
} from "../lib/wave2Exports";
import { LIVE_BUILDER_SURFACE_KEY } from "./CoilSolverStudio";
import BoozerContourCanvas from "./BoozerContourCanvas";
import DiagnosticChart from "./DiagnosticChart";
import FluxSurface3D from "./FluxSurface3D";

interface NearAxisBuilderProps {
  baseUrl: string;
}

interface PresetSpec {
  slug: string;
  label: string;
  id: number;
  nfp: number;
  rc1: number;
  rc2: number;
  rc3: number;
  zs1: number;
  zs2: number;
  zs3: number;
  etabar: number;
  B2c: number;
  p2: number;
  openingRadius: number;
  axis_length: number;
  min_R0: number;
  iota: number;
  max_elongation: number;
  min_L_grad_B: number;
  r_singularity: number;
  L_grad_grad_B: number;
  B20_variation: number;
  beta: number;
  DMerc_times_r2: number;
}

interface QiPresetSpec {
  slug: string;
  label: string;
  nfp: number;
  rc: number[];
  zs: number[];
  B0_1: number;
  d_over_curvature: number;
  d_svals: number[];
  omn_method: QiOmnMethod;
  k_buffer: number;
  p_buffer: number;
  radius: number;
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
}

const PRESETS: PresetSpec[] = [
  {
    slug: "xgstels-149171",
    label: "2-Period QH (#149171)",
    id: 149171,
    nfp: 2,
    rc1: -0.625766,
    rc2: -0.05896673,
    rc3: 0.009872502,
    zs1: -0.5113231,
    zs2: -0.04337693,
    zs3: -0.00015678958,
    etabar: -0.9619252,
    B2c: -2.559401,
    p2: -164601.75,
    openingRadius: 0.06,
    axis_length: 9.960510893380729,
    min_R0: 0.3251397926360367,
    iota: -1.591320253493148,
    max_elongation: 4.121615789709928,
    min_L_grad_B: 0.2880419743883769,
    r_singularity: 0.1901995182347874,
    L_grad_grad_B: 0.1917945569736486,
    B20_variation: 3.2993203588129845,
    beta: 0.0074827827661995,
    DMerc_times_r2: 0.0990219798374636,
  },
  {
    slug: "xgstels-102598",
    label: "3-Period QH (#102598)",
    id: 102598,
    nfp: 3,
    rc1: -0.6502829,
    rc2: -8.08686e-05,
    rc3: -0.0066359364,
    zs1: 0.69714487,
    zs2: 0.0066246637,
    zs3: 0.008999409,
    etabar: -1.073991,
    B2c: -0.31223068,
    p2: -20361.812,
    openingRadius: 0.06,
    axis_length: 14.4108966483021,
    min_R0: 0.3430002755485474,
    iota: 2.2016737592554314,
    max_elongation: 4.225812838163005,
    min_L_grad_B: 0.523395559671166,
    r_singularity: 0.2490248670087377,
    L_grad_grad_B: 0.3355587281338257,
    B20_variation: 0.4411171737346815,
    beta: 0.0015867617817995,
    DMerc_times_r2: 0.0177111988049295,
  },
  {
    slug: "xgstels-61083",
    label: "4-Period QH (#61083)",
    id: 61083,
    nfp: 4,
    rc1: -0.6554299,
    rc2: 0.05173871,
    rc3: 0.007905093,
    zs1: -0.6775354,
    zs2: 0.048601277,
    zs3: 0.009957209,
    etabar: -1.2233214,
    B2c: -0.017525554,
    p2: -16714.875,
    openingRadius: 0.06,
    axis_length: 18.125580067333743,
    min_R0: 0.4042139025405047,
    iota: -2.88909994636907,
    max_elongation: 3.333983156743708,
    min_L_grad_B: 0.5853113697024543,
    r_singularity: 0.345750045480913,
    L_grad_grad_B: 0.400655435803441,
    B20_variation: 0.2313221055258492,
    beta: 0.0025109466707982,
    DMerc_times_r2: 0.0062340949633536,
  },
  {
    slug: "xgstels-112264",
    label: "5-Period QH (#112264)",
    id: 112264,
    nfp: 5,
    rc1: 0.5004145,
    rc2: 0.018009815,
    rc3: -0.0021894362,
    zs1: -0.51292974,
    zs2: -0.01789916,
    zs3: 0.0014470604,
    etabar: -1.6550002,
    B2c: -0.65041685,
    p2: -92464.91,
    openingRadius: 0.06,
    axis_length: 17.226548765012232,
    min_R0: 0.5197847608942538,
    iota: 3.485932071571564,
    max_elongation: 2.4141020413937566,
    min_L_grad_B: 0.4945426550313852,
    r_singularity: 0.2956139358885185,
    L_grad_grad_B: 0.3515789869736877,
    B20_variation: 0.5143918826811444,
    beta: 0.0101539870524068,
    DMerc_times_r2: 0.0256181310229097,
  },
];

const QI_PRESETS: QiPresetSpec[] = [
  {
    slug: "qi-nfp1-jorge-sf",
    label: "QI nfp=1 (Jorge)",
    nfp: 1,
    rc: [1.0, 0.0, -0.40566229, 0.0, 0.07747378, 0.0, -0.00780386],
    zs: [0.0, 0.0, -0.24769666, 0.0, 0.06767352, 0.0, -0.00698062],
    B0_1: 0.169155,
    d_over_curvature: 0.518378,
    d_svals: [0.0, 0.003563],
    omn_method: "simple-fourier",
    k_buffer: 5,
    p_buffer: 6,
    radius: 0.035,
  },
  {
    slug: "qi-nfp1-plh-buffer",
    label: "QI nfp=1 (PLH buffer)",
    nfp: 1,
    rc: [1.0, 0.0, -0.2],
    zs: [0.0, 0.0, 0.35],
    B0_1: 0.1,
    d_over_curvature: 0.0,
    d_svals: [0.0, 1.08, 0.26, 0.46],
    omn_method: "buffer",
    k_buffer: 3,
    p_buffer: 4,
    radius: 0.04,
  },
  {
    slug: "qi-nfp2-smooth",
    label: "QI nfp=2",
    nfp: 2,
    rc: [1.0, 0.0, 0.0],
    zs: [0.0, 0.0, 0.14],
    B0_1: 0.14,
    d_over_curvature: 0.6,
    d_svals: [0.0],
    omn_method: "simple-fourier",
    k_buffer: 4,
    p_buffer: 5,
    radius: 0.035,
  },
  {
    slug: "qi-nfp3-smooth",
    label: "QI nfp=3",
    nfp: 3,
    rc: [1.0, 0.0, 0.0],
    zs: [0.0, 0.0, 0.08],
    B0_1: 0.12,
    d_over_curvature: 0.65,
    d_svals: [0.0],
    omn_method: "simple-fourier",
    k_buffer: 4,
    p_buffer: 5,
    radius: 0.03,
  },
  {
    slug: "qi-nfp4-smooth",
    label: "QI nfp=4",
    nfp: 4,
    rc: [1.0, 0.0, 0.0],
    zs: [0.0, 0.0, 0.05],
    B0_1: 0.11,
    d_over_curvature: 0.7,
    d_svals: [0.0],
    omn_method: "simple-fourier",
    k_buffer: 4,
    p_buffer: 5,
    radius: 0.025,
  },
  {
    slug: "qi-nfp5-smooth",
    label: "QI nfp=5",
    nfp: 5,
    rc: [1.0, 0.0, 0.0],
    zs: [0.0, 0.0, 0.035],
    B0_1: 0.1,
    d_over_curvature: 0.72,
    d_svals: [0.0],
    omn_method: "simple-fourier",
    k_buffer: 4,
    p_buffer: 5,
    radius: 0.022,
  },
];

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

function presetToCatalogRow(p: PresetSpec): CatalogRow {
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

  // QS state
  const [nfp, setNfp] = useState(PRESETS[2].nfp);
  const [rc1, setRc1] = useState(PRESETS[2].rc1);
  const [rc2, setRc2] = useState(PRESETS[2].rc2);
  const [rc3, setRc3] = useState(PRESETS[2].rc3);
  const [zs1, setZs1] = useState(PRESETS[2].zs1);
  const [zs2, setZs2] = useState(PRESETS[2].zs2);
  const [zs3, setZs3] = useState(PRESETS[2].zs3);
  const [etabar, setEtabar] = useState(PRESETS[2].etabar);
  const [B2c, setB2c] = useState(PRESETS[2].B2c);
  const [p2, setP2] = useState(PRESETS[2].p2);
  const [minorRadius, setMinorRadius] = useState(PRESETS[2].openingRadius);
  const [activeCatalog, setActiveCatalog] = useState<CatalogRow | null>(() =>
    presetToCatalogRow(PRESETS[2])
  );
  const [activeName, setActiveName] = useState<string>(PRESETS[2].label);

  // Smooth QI state
  const [qiNfp, setQiNfp] = useState<number>(QI_PRESETS[2].nfp);
  const [qiZs2, setQiZs2] = useState<number>(QI_PRESETS[2].zs[2] ?? 0.14);
  const [qiZs4, setQiZs4] = useState<number>(QI_PRESETS[2].zs[4] ?? 0.0);
  const [qiRc4, setQiRc4] = useState<number>(QI_PRESETS[2].rc[4] ?? 0.0);
  const [qiRcExtra, setQiRcExtra] = useState<number[]>(QI_PRESETS[2].rc);
  const [qiZsExtra, setQiZsExtra] = useState<number[]>(QI_PRESETS[2].zs);
  const [qiB01, setQiB01] = useState<number>(QI_PRESETS[2].B0_1);
  const [qiDBar, setQiDBar] = useState<number>(QI_PRESETS[2].d_over_curvature);
  const [qiDSvals, setQiDSvals] = useState<number[]>(QI_PRESETS[2].d_svals);
  const [qiOmnMethod, setQiOmnMethod] = useState<QiOmnMethod>(QI_PRESETS[2].omn_method);
  const [qiKBuffer, setQiKBuffer] = useState<number>(QI_PRESETS[2].k_buffer);
  const [qiPBuffer, setQiPBuffer] = useState<number>(QI_PRESETS[2].p_buffer);
  const [qiRadius, setQiRadius] = useState<number>(QI_PRESETS[2].radius);

  const [acceptedResult, setAcceptedResult] =
    useState<AcceptedWorkerResult<WorkerSolution> | null>(null);
  const [vmecBoundary, setVmecBoundary] = useState<VmecBoundaryData | null>(null);
  const [fieldJetTarget, setFieldJetTarget] = useState<NearAxisFieldJetTarget | null>(null);
  const [runtimeMs, setRuntimeMs] = useState<number | null>(null);
  const [copyStatus, setCopyStatus] = useState<string | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const requestIdRef = useRef(0);
  const requestKeyMapRef = useRef<Map<number, string>>(new Map());

  const applyPreset = (p: PresetSpec) => {
    setMode("qs");
    setNfp(p.nfp);
    setRc1(p.rc1);
    setRc2(p.rc2);
    setRc3(p.rc3);
    setZs1(p.zs1);
    setZs2(p.zs2);
    setZs3(p.zs3);
    setEtabar(p.etabar);
    setB2c(p.B2c);
    setP2(p.p2);
    setMinorRadius(p.openingRadius);
    setActiveCatalog(presetToCatalogRow(p));
    setActiveName(p.label);
  };

  const applyQiPreset = (p: QiPresetSpec) => {
    setMode("qi");
    setQiNfp(p.nfp);
    setQiRcExtra([...p.rc]);
    setQiZsExtra([...p.zs]);
    setQiZs2(p.zs[2] ?? 0.14);
    setQiZs4(p.zs[4] ?? 0.0);
    setQiRc4(p.rc[4] ?? 0.0);
    setQiB01(p.B0_1);
    setQiDBar(p.d_over_curvature);
    setQiDSvals([...p.d_svals]);
    setQiOmnMethod(p.omn_method);
    setQiKBuffer(p.k_buffer);
    setQiPBuffer(p.p_buffer);
    setQiRadius(p.radius);
    setActiveCatalog(null);
    setActiveName(p.label);
  };

  // Load initial configuration from ?id=, ?preset=, or ?nearax=
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const nearaxSlug = params.get("nearax");
    if (nearaxSlug) {
      fetch(`${base}data/nearax-db-v1/catalog.json`)
        .then((r) => (r.ok ? (r.json() as Promise<{ entries: NearaxDatabaseEntry[] }>) : null))
        .then((data) => {
          const hit = data?.entries.find((e) => e.slug === nearaxSlug);
          if (!hit) return;
          if (hit.mode === "qi") {
            const inp = hit.inputs;
            setMode("qi");
            setQiNfp(hit.nfp);
            setQiRcExtra([...inp.rc]);
            setQiZsExtra([...inp.zs]);
            setQiZs2(inp.zs[2] ?? 0.14);
            setQiZs4(inp.zs[4] ?? 0.0);
            setQiRc4(inp.rc[4] ?? 0.0);
            setQiB01(inp.B0_vals?.[1] ?? 0.12);
            setQiDBar(inp.d_over_curvature ?? 0.6);
            setQiDSvals(inp.d_svals ?? [0.0]);
            setQiOmnMethod(inp.omn_method ?? "simple-fourier");
            setQiKBuffer(inp.k_buffer ?? 4);
            setQiPBuffer(inp.p_buffer ?? 5);
            setQiRadius(hit.metrics.eval_radius);
            setActiveCatalog(null);
            setActiveName(hit.name);
          } else {
            const inp = hit.inputs;
            setMode("qs");
            setQsOrder(hit.order === "r1" ? "r1" : "r2");
            setNfp(hit.nfp);
            setRc1(inp.rc[1] ?? 0.0);
            setRc2(inp.rc[2] ?? 0.0);
            setRc3(inp.rc[3] ?? 0.0);
            setZs1(inp.zs[1] ?? 0.0);
            setZs2(inp.zs[2] ?? 0.0);
            setZs3(inp.zs[3] ?? 0.0);
            setEtabar(inp.etabar ?? 1.0);
            setB2c(inp.B2c ?? 0.0);
            setP2(inp.p2 ?? 0.0);
            setMinorRadius(hit.metrics.eval_radius);
            setActiveCatalog(null);
            setActiveName(hit.name);
          }
        })
        .catch(() => {});
      return;
    }

    const idParam = Number(params.get("id"));
    if (Number.isInteger(idParam) && idParam > 0) {
      fetchCatalogMeta(base)
        .then((meta) => fetchFullRowById(base, meta, idParam))
        .then((row) => {
          if (!row) return;
          setMode("qs");
          setNfp(row.nfp);
          setRc1(row.rc1 ?? 0);
          setRc2(row.rc2 ?? 0);
          setRc3(row.rc3 ?? 0);
          setZs1(row.zs1 ?? 0);
          setZs2(row.zs2 ?? 0);
          setZs3(row.zs3 ?? 0);
          setEtabar(row.etabar ?? 1);
          setB2c(row.B2c ?? 0);
          setP2(row.p2 ?? 0);
          setMinorRadius(Math.min(0.08, 0.5 * row.r_singularity));
          setActiveCatalog(row);
          setActiveName(`XGStels #${row.id}`);
        })
        .catch(() => {});
      return;
    }

    const presetParam = params.get("preset");
    if (presetParam) {
      const resolvedSlug = LEGACY_PRESET_MAP[presetParam] ?? presetParam;
      const found = PRESETS.find((p) => p.slug === resolvedSlug);
      if (found) applyPreset(found);
      const foundQi = QI_PRESETS.find((p) => p.slug === presetParam);
      if (foundQi) applyQiPreset(foundQi);
    }
  }, [base]);

  const effectiveQiRc = (() => {
    const arr = [...qiRcExtra];
    while (arr.length < 5) arr.push(0.0);
    arr[0] = 1.0;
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

  const currentSolveKey =
    mode === "qs"
      ? `${builderSolveInputKey({ nfp, rc1, rc2, rc3, zs1, zs2, zs3, etabar })}:ord=${qsOrder}:B2c=${B2c.toFixed(4)}:p2=${p2.toFixed(0)}:r=${minorRadius.toFixed(4)}`
      : JSON.stringify([
          "qi",
          qiNfp,
          effectiveQiRc,
          effectiveQiZs,
          qiB01,
          qiDBar,
          qiDSvals,
          qiOmnMethod,
          qiKBuffer,
          qiPBuffer,
          qiRadius.toFixed(4),
        ]);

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
          reason: msg.reason || "Infeasible near-axis configuration",
        });
        setVmecBoundary(null);
        setFieldJetTarget(null);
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
      setVmecBoundary(msg.vmecBoundary ?? null);
      setFieldJetTarget(msg.fieldJetTarget ?? null);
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

    if (mode === "qi") {
      worker.postMessage({
        requestId: reqId,
        mode: "qi",
        order: "r1",
        input: { rc: [1.0], zs: [0.0], nfp: qiNfp, etabar: 1.0 },
        qiInput: {
          nfp: qiNfp,
          rc: effectiveQiRc,
          zs: effectiveQiZs,
          B0_vals: [1.0, qiB01],
          d_over_curvature: qiDBar,
          d_svals: qiDSvals,
          omn_method: qiOmnMethod,
          k_buffer: qiKBuffer,
          p_buffer: qiPBuffer,
          delta: (0.2 * Math.PI) / qiNfp,
          nphi: 61,
        },
        requestedRadius: qiRadius,
        includeBoozer: true,
        includeVmecBoundary: true,
      });
      return;
    }

    const maxCap =
      activeCatalog && Number.isFinite(activeCatalog.r_singularity)
        ? 0.85 * activeCatalog.r_singularity
        : undefined;

    worker.postMessage({
      requestId: reqId,
      mode: "qs",
      order: qsOrder,
      input: {
        rc: [1.0, rc1, rc2, rc3],
        zs: [0.0, zs1, zs2, zs3],
        nfp,
        etabar,
        B2c,
        p2,
        nphi: qsOrder === "r2" ? 51 : 71,
      },
      requestedRadius: minorRadius,
      maxRadiusOverride: maxCap,
      includeBoozer: true,
      includeVmecBoundary: true,
    });
  }, [
    mode,
    qsOrder,
    nfp,
    rc1,
    rc2,
    rc3,
    zs1,
    zs2,
    zs3,
    etabar,
    B2c,
    p2,
    minorRadius,
    activeCatalog,
    qiNfp,
    qiZs2,
    qiZs4,
    qiRc4,
    qiB01,
    qiDBar,
    qiOmnMethod,
    qiKBuffer,
    qiPBuffer,
    qiRadius,
    currentSolveKey,
  ]);

  const reconciled = selectCurrentBuilderResult(acceptedResult, currentSolveKey);
  const { solution, exportSolution, mesh, boozer, infeasibleReason, isComputing, isCurrent } =
    reconciled;
  const canExport = isCurrent && exportSolution !== null;
  const activeNfp = mode === "qi" ? qiNfp : nfp;
  const activeRadius = mesh?.rEval ?? (mode === "qi" ? qiRadius : minorRadius);

  const editQs = (setter: (v: number) => void) => (v: number) => {
    setActiveCatalog(null);
    setActiveName("Custom QS configuration");
    setter(v);
  };

  const editQi = (setter: (v: number) => void) => (v: number) => {
    setActiveCatalog(null);
    setActiveName("Custom Smooth QI configuration");
    setter(v);
  };

  const currentScriptSpec = (): NearaxScriptSpec => {
    if (mode === "qi") {
      return {
        title: activeName,
        slug: `custom_qi_nfp${qiNfp}`,
        mode: "qi",
        order: "r1",
        nfp: qiNfp,
        rc: solution?.effectiveRc ?? effectiveQiRc,
        zs: solution?.effectiveZs ?? effectiveQiZs,
        evalRadius: activeRadius,
        nphi: 99,
        B0_vals: [1.0, qiB01],
        d_over_curvature: qiDBar,
        d_svals: qiDSvals,
        omn_method: qiOmnMethod,
        k_buffer: qiKBuffer,
        p_buffer: qiPBuffer,
        delta: (0.2 * Math.PI) / qiNfp,
      };
    }
    return {
      title: activeName,
      slug: activeCatalog ? `xgstels_${activeCatalog.id}` : `custom_qs_nfp${nfp}`,
      mode: "qs",
      order: qsOrder === "r2" ? "r2" : "r1",
      nfp,
      rc: [1.0, rc1, rc2, rc3],
      zs: [0.0, zs1, zs2, zs3],
      evalRadius: activeRadius,
      nphi: 71,
      etabar,
      B0: 1.0,
      I2: 0.0,
      p2,
      B2c,
    };
  };

  const notifyCopy = (label: string, ok: boolean) => {
    setCopyStatus(ok ? `Copied ${label}.` : `Clipboard unavailable for ${label}.`);
    setTimeout(() => setCopyStatus(null), 2400);
  };

  const handleOpenCoilSolver = () => {
    if (!vmecBoundary) return;
    const spec = currentScriptSpec();
    try {
      sessionStorage.setItem(
        LIVE_BUILDER_SURFACE_KEY,
        JSON.stringify({
          name: activeName,
          slug: spec.slug,
          nfp: activeNfp,
          B0: 1.0,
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
      // Fall back to direct navigation
    }
    window.location.href = `${base}coils/?source=builder`;
  };

  const exportPayload =
    mode === "qs" && exportSolution
      ? buildBuilderExportRecord(
          { ...exportSolution, order: "r1" },
          activeCatalog,
          { nfp, rc1, rc2, rc3, zs1, zs2, zs3, etabar, B2c, p2 }
        )
      : null;

  const r2Data = solution?.r2 ?? null;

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
            onClick={() => setMode("qs")}
          >
            Quasisymmetric (Qsc)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "qi"}
            className={`btn btn-sm ${mode === "qi" ? "btn-active" : ""}`}
            onClick={() => setMode("qi")}
          >
            Smooth Quasi-Isodynamic (Qic)
          </button>
          {mode === "qs" && (
            <>
              <span style={{ borderLeft: "1px solid var(--rule-strong)", margin: "0 0.25rem" }} />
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
            disabled={!canExport || !vmecBoundary}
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
              {mode === "qs" ? "QS Presets" : "Smooth QI Presets (nfp = 1..5)"}
            </strong>
            <div className="btn-row" style={{ marginBottom: "0.85rem" }}>
              {mode === "qs"
                ? PRESETS.map((p) => (
                    <button
                      key={p.slug}
                      type="button"
                      className="btn btn-sm"
                      onClick={() => applyPreset(p)}
                    >
                      {p.label}
                    </button>
                  ))
                : QI_PRESETS.map((p) => (
                    <button
                      key={p.slug}
                      type="button"
                      className="btn btn-sm"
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
                  <span>rc1</span>
                  <input
                    type="range"
                    min={-0.75}
                    max={0.75}
                    step={0.005}
                    value={rc1}
                    onChange={(e) => editQs(setRc1)(Number(e.target.value))}
                  />
                  <input
                    className="input-sm"
                    type="number"
                    step="0.005"
                    value={rc1}
                    onChange={(e) => editQs(setRc1)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>rc2</span>
                  <input
                    type="range"
                    min={-0.25}
                    max={0.25}
                    step={0.002}
                    value={rc2}
                    onChange={(e) => editQs(setRc2)(Number(e.target.value))}
                  />
                  <input
                    className="input-sm"
                    type="number"
                    step="0.002"
                    value={rc2}
                    onChange={(e) => editQs(setRc2)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>rc3</span>
                  <input
                    type="range"
                    min={-0.08}
                    max={0.08}
                    step={0.001}
                    value={rc3}
                    onChange={(e) => editQs(setRc3)(Number(e.target.value))}
                  />
                  <input
                    className="input-sm"
                    type="number"
                    step="0.001"
                    value={rc3}
                    onChange={(e) => editQs(setRc3)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>zs1</span>
                  <input
                    type="range"
                    min={-0.75}
                    max={0.75}
                    step={0.005}
                    value={zs1}
                    onChange={(e) => editQs(setZs1)(Number(e.target.value))}
                  />
                  <input
                    className="input-sm"
                    type="number"
                    step="0.005"
                    value={zs1}
                    onChange={(e) => editQs(setZs1)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>zs2</span>
                  <input
                    type="range"
                    min={-0.25}
                    max={0.25}
                    step={0.002}
                    value={zs2}
                    onChange={(e) => editQs(setZs2)(Number(e.target.value))}
                  />
                  <input
                    className="input-sm"
                    type="number"
                    step="0.002"
                    value={zs2}
                    onChange={(e) => editQs(setZs2)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>zs3</span>
                  <input
                    type="range"
                    min={-0.08}
                    max={0.08}
                    step={0.001}
                    value={zs3}
                    onChange={(e) => editQs(setZs3)(Number(e.target.value))}
                  />
                  <input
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
                    type="range"
                    min={-2.5}
                    max={2.5}
                    step={0.02}
                    value={etabar}
                    onChange={(e) => editQs(setEtabar)(Number(e.target.value))}
                  />
                  <input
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
                        type="range"
                        min={-3.0}
                        max={3.0}
                        step={0.02}
                        value={B2c}
                        onChange={(e) => editQs(setB2c)(Number(e.target.value))}
                      />
                      <input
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
                    type="range"
                    min={0.02}
                    max={0.14}
                    step={0.004}
                    value={minorRadius}
                    onChange={(e) => setMinorRadius(Number(e.target.value))}
                  />
                  <span className="mono">{activeRadius.toFixed(3)} m</span>
                </div>
              </div>
            ) : (
              <div>
                <div className="slider-row">
                  <span>nfp</span>
                  <input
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
                  <span>zs2</span>
                  <input
                    type="range"
                    min={-0.38}
                    max={0.38}
                    step={0.005}
                    value={qiZs2}
                    onChange={(e) => editQi(setQiZs2)(Number(e.target.value))}
                  />
                  <input
                    className="input-sm"
                    type="number"
                    step="0.005"
                    value={qiZs2}
                    onChange={(e) => editQi(setQiZs2)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>zs4</span>
                  <input
                    type="range"
                    min={-0.1}
                    max={0.1}
                    step={0.002}
                    value={qiZs4}
                    onChange={(e) => editQi(setQiZs4)(Number(e.target.value))}
                  />
                  <input
                    className="input-sm"
                    type="number"
                    step="0.002"
                    value={qiZs4}
                    onChange={(e) => editQi(setQiZs4)(Number(e.target.value))}
                  />
                </div>
                <div className="slider-row">
                  <span>rc4</span>
                  <input
                    type="range"
                    min={-0.1}
                    max={0.1}
                    step={0.002}
                    value={qiRc4}
                    onChange={(e) => editQi(setQiRc4)(Number(e.target.value))}
                  />
                  <input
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
                    type="range"
                    min={0.015}
                    max={0.08}
                    step={0.002}
                    value={qiRadius}
                    onChange={(e) => setQiRadius(Number(e.target.value))}
                  />
                  <span className="mono">{activeRadius.toFixed(3)} m</span>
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
              VMEX, VMEC &amp; NEARAX Exports
            </strong>
            <div className="btn-row" style={{ marginBottom: "0.4rem" }}>
              <button
                type="button"
                className="btn btn-sm btn-accent"
                disabled={!canExport}
                onClick={() => {
                  const spec = currentScriptSpec();
                  triggerTextDownload(`vmex_${spec.slug}.py`, buildVmexPythonScript(spec), "text/x-python");
                }}
              >
                VMEX (r3) .py
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!canExport}
                onClick={async () => {
                  notifyCopy(
                    "VMEX (r3) .py",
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
                disabled={!canExport || !vmecBoundary}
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
              {mode === "qs" && (
                <>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!canExport || !exportPayload}
                    onClick={() => {
                      if (!exportPayload) return;
                      triggerTextDownload(
                        "nearaxis_config.json",
                        rowToJson(exportPayload.row, exportPayload.source),
                        "application/json"
                      );
                    }}
                  >
                    JSON
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!canExport || !exportPayload}
                    onClick={() => {
                      if (!exportPayload) return;
                      triggerTextDownload(
                        "nearaxis_config.csv",
                        rowsToCsv([exportPayload.row]),
                        "text/csv"
                      );
                    }}
                  >
                    CSV
                  </button>
                </>
              )}
            </div>
            {copyStatus && (
              <p style={{ margin: "0.35rem 0 0", fontSize: "0.78rem", color: "var(--ok)" }}>
                {copyStatus}
              </p>
            )}
          </div>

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
        </aside>

        <div style={{ display: "flex", flexDirection: "column", gap: "1rem", minWidth: 0 }}>
          {infeasibleReason && (
            <div className="alert-banner">
              Infeasible geometry: {infeasibleReason}. Results cleared and exports disabled until inputs are valid.
            </div>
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
                  <div className="stat-label">min L_grad_B</div>
                  <div className="stat-value">{solution.min_L_grad_B.toFixed(4)} m</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Axis / Helicity</div>
                  <div className="stat-value">
                    {`${solution.axis_length.toFixed(2)} m / ${solution.helicity}`}
                  </div>
                </div>
              </div>

              {r2Data && mode === "qs" && (
                <div className="grid-4" style={{ borderTop: "none" }}>
                  <div className="stat-card">
                    <div className="stat-label">r_sing (r / r_sing)</div>
                    <div className="stat-value">
                      {r2Data.r_singularity.toFixed(4)} m
                      <span style={{ fontSize: "0.78rem", color: "var(--ink-muted)", marginLeft: "0.3rem" }}>
                        ({(activeRadius / Math.max(r2Data.r_singularity, 1e-6)).toFixed(2)})
                      </span>
                    </div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">B20 Variation</div>
                    <div className="stat-value">{r2Data.B20_variation.toFixed(4)} T</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">Magnetic Well d2V/dpsi2</div>
                    <div
                      className="stat-value"
                      style={{ color: r2Data.d2_volume_d_psi2 < 0 ? "var(--ok)" : "var(--ink)" }}
                    >
                      {r2Data.d2_volume_d_psi2.toExponential(2)}
                    </div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">DMerc * r^2</div>
                    <div className="stat-value">{r2Data.DMerc_times_r2.toExponential(2)}</div>
                  </div>
                </div>
              )}
            </div>
          )}

          <div
            style={{ opacity: isComputing && mesh ? 0.6 : 1, transition: "opacity 120ms ease" }}
          >
            {infeasibleReason ? (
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
                3D flux surface cleared because the current inputs do not form a valid near-axis configuration.
              </div>
            ) : (
              <FluxSurface3D
                mesh={mesh}
                height={500}
                title={`${mode === "qi" ? "Smooth QI (r1)" : `QS (${solution?.order ?? qsOrder})`} Flux Surface · r = ${activeRadius.toFixed(3)} m`}
              />
            )}
          </div>

          {solution && mesh && (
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
