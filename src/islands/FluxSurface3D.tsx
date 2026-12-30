import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import * as THREE from "three";
import type { FluxSurfaceMesh } from "../lib/nearAxisMath";
import type { CoilFilament } from "../lib/coilSolver";
import { buildVmecFluxSurfaceMesh, type VmecBoundaryData } from "../lib/vmecSurface";

export interface BnOverlayData {
  values: Float32Array;
  nTheta: number;
  nPhiPerPeriod: number;
  nfp: number;
}

interface FluxSurface3DProps {
  mesh: FluxSurfaceMesh | null;
  height?: number;
  title?: string;
  coils?: CoilFilament[] | null;
  windingBoundary?: VmecBoundaryData | null;
  windingNfp?: number;
  bnOverlay?: BnOverlayData | null;
  /** When true, suppress the plasma flux-surface mesh (e.g. rejected boundary fit) and render magnetic axis + coils only. */
  hideSurface?: boolean;
  /** Optional Cartesian full-torus magnetic axis polyline (N*3) used when mesh is omitted or surface is hidden. */
  axisPositionsOverride?: Float32Array | null;
  canvasBg?: "light" | "white";
  minimal?: boolean;
}

/** Viridis-inspired RGB colormap for |B| scalar values in [0, 1]. */
function viridisColor(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  if (x < 0.33) {
    const u = x / 0.33;
    return [0.16 + 0.04 * u, 0.14 + 0.34 * u, 0.48 + 0.14 * u];
  }
  if (x < 0.66) {
    const u = (x - 0.33) / 0.33;
    return [0.2 + 0.32 * u, 0.48 + 0.27 * u, 0.62 - 0.2 * u];
  }
  const u = (x - 0.66) / 0.34;
  return [0.52 + 0.46 * u, 0.75 + 0.16 * u, 0.42 - 0.28 * u];
}

/** Diverging blue-white-red colormap for signed B.n / <|B|> in [-1, 1]. */
function divergingBnColor(normVal: number): [number, number, number] {
  const x = Math.max(-1, Math.min(1, normVal));
  if (x < 0) {
    const u = -x;
    return [0.95 - 0.78 * u, 0.96 - 0.56 * u, 0.98 - 0.16 * u];
  }
  const u = x;
  return [0.95 - 0.12 * u, 0.96 - 0.78 * u, 0.98 - 0.8 * u];
}

const COIL_PALETTE_LIGHT = [0xb45309, 0x1d4ed8, 0x9b1c2c, 0x0f766e, 0x475569, 0x92400e, 0x1e3a8a, 0x7c2d12];
const COIL_PALETTE_DARK = [0xf59e0b, 0x38bdf8, 0xfb7185, 0x34d399, 0xa78bfa, 0xfbbf24, 0x60a5fa, 0xf472b6];

export default function FluxSurface3D({
  mesh,
  height = 460,
  title = "3D Flux Surface",
  coils = null,
  windingBoundary = null,
  windingNfp = 2,
  bnOverlay = null,
  hideSurface = false,
  axisPositionsOverride = null,
  canvasBg = "light",
  minimal = false,
}: FluxSurface3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [wireframe, setWireframe] = useState(false);
  const [showAxis, setShowAxis] = useState(true);
  const [showCoils, setShowCoils] = useState(true);
  const [showWinding, setShowWinding] = useState(false);
  const [darkCanvas, setDarkCanvas] = useState(false);
  const [colorMode, setColorMode] = useState<"bmag" | "bn">("bmag");
  const [autoRotate, setAutoRotate] = useState(false);
  const [webglError, setWebglError] = useState<string | null>(null);

  const renderSurface = Boolean(mesh && !hideSurface);
  const hasCoils = Boolean(coils && coils.length > 0);
  const activeAxisPositions = axisPositionsOverride ?? mesh?.axisPositions ?? null;
  const hasRenderableScene = renderSurface || hasCoils || Boolean(activeAxisPositions && activeAxisPositions.length >= 6);
  const hasBn = Boolean(renderSurface && bnOverlay && bnOverlay.values.length > 0);
  const effectiveColorMode = colorMode === "bn" && hasBn ? "bn" : "bmag";

  const userZoomedRef = useRef(false);
  const stateRef = useRef({
    theta: 0.72,
    phi: 0.48,
    radius: hasCoils ? (minimal ? 4.05 : 3.9) : 3.05,
    dragging: false,
    lastX: 0,
    lastY: 0,
    autoRotate: false,
  });

  useEffect(() => {
    if (!userZoomedRef.current) {
      stateRef.current.radius = hasCoils ? (minimal ? 4.05 : 3.9) : 3.05;
    }
  }, [hasCoils, minimal]);

  useEffect(() => {
    const reduced =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (!reduced) {
      setAutoRotate(true);
      stateRef.current.autoRotate = true;
    }
  }, []);

  useEffect(() => {
    stateRef.current.autoRotate = autoRotate;
  }, [autoRotate]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || !hasRenderableScene) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "default" });
    } catch {
      setWebglError("WebGL is unavailable in this browser context.");
      return;
    }

    setWebglError(null);
    const width = container.clientWidth || 640;
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    const clearHex = darkCanvas ? 0x132030 : canvasBg === "white" ? 0xffffff : 0xfaf9f6;
    renderer.setClearColor(clearHex, 1);

    const dom = renderer.domElement;
    dom.style.touchAction = "none";
    dom.style.display = "block";
    container.replaceChildren();
    container.appendChild(dom);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, width / height, 0.05, 50);

    // Balanced studio lighting for crisp 3D depth on light editorial paper
    const hemi = new THREE.HemisphereLight(0xffffff, darkCanvas ? 0x1e293b : 0xd8d4c8, darkCanvas ? 0.72 : 0.92);
    scene.add(hemi);
    const keyLight = new THREE.DirectionalLight(0xfffaf0, 0.95);
    keyLight.position.set(4.5, 6, 5.5);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.42);
    fillLight.position.set(-4.5, 1.5, -3.5);
    scene.add(fillLight);
    const rimLight = new THREE.DirectionalLight(0xffffff, 0.3);
    rimLight.position.set(0, -5, -4);
    scene.add(rimLight);

    const extraGeoms: THREE.BufferGeometry[] = [];
    const extraMats: THREE.Material[] = [];
    let maxBoundR2 = 0.25;

    const expandBound = (arr: Float32Array | null | undefined) => {
      if (!arr) return;
      for (let i = 0; i + 2 < arr.length; i += 3) {
        const r2 = arr[i] * arr[i] + arr[i + 1] * arr[i + 1] + arr[i + 2] * arr[i + 2];
        if (Number.isFinite(r2) && r2 > maxBoundR2) maxBoundR2 = r2;
      }
    };

    if (renderSurface && mesh) {
      expandBound(mesh.positions);
      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.BufferAttribute(mesh.positions, 3));
      geom.setIndex(new THREE.BufferAttribute(mesh.indices, 1));

      const colors = new Float32Array(mesh.bMag.length * 3);
      if (effectiveColorMode === "bn" && bnOverlay) {
        let maxAbs = 1e-4;
        for (let i = 0; i < bnOverlay.values.length; i++) {
          const a = Math.abs(bnOverlay.values[i]);
          if (a > maxAbs) maxAbs = a;
        }
        const nPhiPerP = Math.max(1, Math.round(mesh.nPhiTotal / bnOverlay.nfp));
        for (let ip = 0; ip < mesh.nPhiTotal; ip++) {
          const pFrac = (ip % nPhiPerP) / nPhiPerP;
          const bp = Math.floor(pFrac * bnOverlay.nPhiPerPeriod) % bnOverlay.nPhiPerPeriod;
          for (let it = 0; it < mesh.nTheta; it++) {
            const bt = Math.floor((it / mesh.nTheta) * bnOverlay.nTheta) % bnOverlay.nTheta;
            const val = bnOverlay.values[bp * bnOverlay.nTheta + bt];
            const [r, g, b] = divergingBnColor(val / maxAbs);
            const idx = ip * mesh.nTheta + it;
            colors[idx * 3] = r;
            colors[idx * 3 + 1] = g;
            colors[idx * 3 + 2] = b;
          }
        }
      } else {
        const span = Math.max(1e-6, mesh.bMax - mesh.bMin);
        for (let i = 0; i < mesh.bMag.length; i++) {
          const [r, g, b] = viridisColor((mesh.bMag[i] - mesh.bMin) / span);
          colors[i * 3] = r;
          colors[i * 3 + 1] = g;
          colors[i * 3 + 2] = b;
        }
      }
      geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      geom.computeVertexNormals();

      const mat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.38,
        metalness: 0.06,
        wireframe,
        side: THREE.DoubleSide,
      });
      const surface = new THREE.Mesh(geom, mat);
      surface.rotation.x = -Math.PI / 2;
      scene.add(surface);
      extraGeoms.push(geom);
      extraMats.push(mat);
    }

    if ((showAxis || !renderSurface) && !minimal && activeAxisPositions && activeAxisPositions.length >= 6) {
      expandBound(activeAxisPositions);
      const axGeom = new THREE.BufferGeometry();
      axGeom.setAttribute("position", new THREE.BufferAttribute(activeAxisPositions, 3));
      const axMat = new THREE.LineBasicMaterial({ color: darkCanvas ? 0xf8fafc : 0x1e293b });
      const axLine = new THREE.Line(axGeom, axMat);
      axLine.rotation.x = -Math.PI / 2;
      scene.add(axLine);
      extraGeoms.push(axGeom);
      extraMats.push(axMat);
    }

    if (showCoils && coils && coils.length > 0) {
      const palette = darkCanvas ? COIL_PALETTE_DARK : COIL_PALETTE_LIGHT;
      const matCache = new Map<number, THREE.MeshStandardMaterial>();
      const tubeRadius = 0.015;
      for (const coil of coils) {
        expandBound(coil.points);
        const n = coil.points.length / 3;
        const pts: THREE.Vector3[] = [];
        for (let i = 0; i < n; i++) {
          pts.push(new THREE.Vector3(coil.points[i * 3], coil.points[i * 3 + 1], coil.points[i * 3 + 2]));
        }
        const curve = new THREE.CatmullRomCurve3(pts, true, "centripetal");
        const tubeGeom = new THREE.TubeGeometry(curve, n, tubeRadius, 8, true);
        const colorHex = palette[coil.baseIndex % palette.length];
        let cMat = matCache.get(colorHex);
        if (!cMat) {
          cMat = new THREE.MeshStandardMaterial({
            color: colorHex,
            roughness: 0.34,
            metalness: 0.42,
          });
          matCache.set(colorHex, cMat);
          extraMats.push(cMat);
        }
        const coilMesh = new THREE.Mesh(tubeGeom, cMat);
        coilMesh.rotation.x = -Math.PI / 2;
        scene.add(coilMesh);
        extraGeoms.push(tubeGeom);
      }
    }

    if (showWinding && windingBoundary) {
      const wMeshData = buildVmecFluxSurfaceMesh(windingBoundary, windingNfp, null, 24, 20);
      expandBound(wMeshData.positions);
      const wGeom = new THREE.BufferGeometry();
      wGeom.setAttribute("position", new THREE.BufferAttribute(wMeshData.positions, 3));
      wGeom.setIndex(new THREE.BufferAttribute(wMeshData.indices, 1));
      const wMat = new THREE.MeshBasicMaterial({
        color: darkCanvas ? 0x94a3b8 : 0x64748b,
        wireframe: true,
        transparent: true,
        opacity: 0.2,
      });
      const wMesh = new THREE.Mesh(wGeom, wMat);
      wMesh.rotation.x = -Math.PI / 2;
      scene.add(wMesh);
      extraGeoms.push(wGeom);
      extraMats.push(wMat);
    }

    const boundRadius = Math.sqrt(maxBoundR2);
    const fitDistanceForAspect = (aspect: number) => {
      const vFov = (camera.fov * Math.PI) / 180;
      const hFov = 2 * Math.atan(Math.tan(vFov / 2) * Math.max(0.4, aspect));
      const minFov = Math.min(vFov, hFov);
      return Math.max(2.0, Math.min(11.0, (boundRadius / Math.sin(minFov / 2)) * 1.12));
    };

    if (!userZoomedRef.current) {
      stateRef.current.radius = fitDistanceForAspect(width / height);
    }

    const updateCamera = () => {
      const s = stateRef.current;
      const clampedPhi = Math.max(-1.45, Math.min(1.45, s.phi));
      s.phi = clampedPhi;
      camera.position.set(
        s.radius * Math.cos(clampedPhi) * Math.cos(s.theta),
        s.radius * Math.sin(clampedPhi),
        s.radius * Math.cos(clampedPhi) * Math.sin(s.theta)
      );
      camera.lookAt(0, 0, 0);
    };
    updateCamera();

    const onPointerDown = (e: PointerEvent) => {
      stateRef.current.dragging = true;
      stateRef.current.lastX = e.clientX;
      stateRef.current.lastY = e.clientY;
      dom.setPointerCapture(e.pointerId);
    };
    const onPointerMove = (e: PointerEvent) => {
      if (!stateRef.current.dragging) return;
      const dx = e.clientX - stateRef.current.lastX;
      const dy = e.clientY - stateRef.current.lastY;
      stateRef.current.lastX = e.clientX;
      stateRef.current.lastY = e.clientY;
      stateRef.current.theta += dx * 0.009;
      stateRef.current.phi += dy * 0.009;
      updateCamera();
    };
    const onPointerUp = (e: PointerEvent) => {
      stateRef.current.dragging = false;
      if (dom.hasPointerCapture(e.pointerId)) {
        dom.releasePointerCapture(e.pointerId);
      }
    };
    const onWheel = (e: WheelEvent) => {
      if (!e.shiftKey && !e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      userZoomedRef.current = true;
      stateRef.current.radius = Math.max(1.4, Math.min(8.5, stateRef.current.radius + e.deltaY * 0.002));
      updateCamera();
    };

    dom.addEventListener("pointerdown", onPointerDown);
    dom.addEventListener("pointermove", onPointerMove);
    dom.addEventListener("pointerup", onPointerUp);
    dom.addEventListener("pointercancel", onPointerUp);
    dom.addEventListener("wheel", onWheel, { passive: false });

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth || 640;
      camera.aspect = w / height;
      camera.updateProjectionMatrix();
      if (!userZoomedRef.current) {
        stateRef.current.radius = fitDistanceForAspect(w / height);
        updateCamera();
      }
      renderer.setSize(w, height);
    };
    window.addEventListener("resize", onResize);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      if (stateRef.current.autoRotate && !stateRef.current.dragging) {
        stateRef.current.theta += 0.004;
        updateCamera();
      }
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", onResize);
      dom.removeEventListener("pointerdown", onPointerDown);
      dom.removeEventListener("pointermove", onPointerMove);
      dom.removeEventListener("pointerup", onPointerUp);
      dom.removeEventListener("pointercancel", onPointerUp);
      dom.removeEventListener("wheel", onWheel);
      for (const g of extraGeoms) g.dispose();
      for (const m of extraMats) m.dispose();
      renderer.dispose();
    };
  }, [
    mesh,
    hasRenderableScene,
    renderSurface,
    activeAxisPositions,
    height,
    wireframe,
    showAxis,
    showCoils,
    showWinding,
    coils,
    windingBoundary,
    windingNfp,
    effectiveColorMode,
    bnOverlay,
    darkCanvas,
    canvasBg,
    minimal,
  ]);

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const s = stateRef.current;
    if (e.key === "ArrowLeft") {
      s.theta -= 0.12;
      e.preventDefault();
    } else if (e.key === "ArrowRight") {
      s.theta += 0.12;
      e.preventDefault();
    } else if (e.key === "ArrowUp") {
      s.phi = Math.min(1.45, s.phi + 0.1);
      e.preventDefault();
    } else if (e.key === "ArrowDown") {
      s.phi = Math.max(-1.45, s.phi - 0.1);
      e.preventDefault();
    } else if (e.key === "+" || e.key === "=") {
      userZoomedRef.current = true;
      s.radius = Math.max(1.4, s.radius - 0.25);
      e.preventDefault();
    } else if (e.key === "-") {
      userZoomedRef.current = true;
      s.radius = Math.min(8.5, s.radius + 0.25);
      e.preventDefault();
    }
  };

  const bgCss = darkCanvas ? "#132030" : canvasBg === "white" ? "#ffffff" : "#faf9f6";

  return (
    <div>
      {!minimal && (
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            justifyContent: "space-between",
            alignItems: "center",
            gap: "0.5rem",
            marginBottom: "0.65rem",
          }}
        >
          <span
            style={{
              fontFamily: "var(--serif)",
              fontSize: "1.08rem",
              fontWeight: 500,
              color: "var(--ink)",
            }}
          >
            {title}
          </span>
          <div className="btn-row">
            {hasCoils && (
              <button
                type="button"
                className={`btn btn-sm ${showCoils ? "btn-active" : ""}`}
                onClick={() => setShowCoils((v) => !v)}
              >
                {showCoils ? "Coils" : "Show Coils"}
              </button>
            )}
            {windingBoundary && (
              <button
                type="button"
                className={`btn btn-sm ${showWinding ? "btn-active" : ""}`}
                onClick={() => setShowWinding((v) => !v)}
              >
                Winding
              </button>
            )}
            {hasBn && (
              <button
                type="button"
                className={`btn btn-sm ${effectiveColorMode === "bn" ? "btn-active" : ""}`}
                onClick={() => setColorMode((m) => (m === "bmag" ? "bn" : "bmag"))}
              >
                {effectiveColorMode === "bn" ? "B.n / |B|" : "|B|"}
              </button>
            )}
            {renderSurface && (
              <button
                type="button"
                className={`btn btn-sm ${wireframe ? "btn-active" : ""}`}
                onClick={() => setWireframe((v) => !v)}
              >
                Mesh
              </button>
            )}
            {renderSurface && (
              <button
                type="button"
                className={`btn btn-sm ${showAxis ? "btn-active" : ""}`}
                onClick={() => setShowAxis((v) => !v)}
              >
                Axis
              </button>
            )}
            <button
              type="button"
              className={`btn btn-sm ${darkCanvas ? "btn-active" : ""}`}
              onClick={() => setDarkCanvas((v) => !v)}
            >
              {darkCanvas ? "Light" : "Dark"}
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setAutoRotate((v) => !v)}
            >
              {autoRotate ? "Pause" : "Rotate"}
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                userZoomedRef.current = true;
                stateRef.current.radius = Math.max(1.4, stateRef.current.radius - 0.35);
              }}
              aria-label="Zoom in"
            >
              +
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                userZoomedRef.current = true;
                stateRef.current.radius = Math.min(8.5, stateRef.current.radius + 0.35);
              }}
              aria-label="Zoom out"
            >
              -
            </button>
          </div>
        </div>
      )}

      <div
        className="canvas-box"
        tabIndex={0}
        role="region"
        aria-label={`${title}. Use drag or arrow keys to rotate and plus or minus to zoom.`}
        onKeyDown={handleKeyDown}
        style={{ height, background: bgCss }}
      >
        {webglError ? (
          <div
            style={{
              color: "var(--ink-muted)",
              height: "100%",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              padding: "1rem",
              textAlign: "center",
              fontSize: "0.9rem",
            }}
          >
            {webglError}
          </div>
        ) : !hasRenderableScene ? (
          <div
            style={{
              color: "var(--ink-muted)",
              height: "100%",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              fontSize: "0.9rem",
            }}
          >
            Computing 3D flux surface...
          </div>
        ) : (
          <div ref={containerRef} style={{ width: "100%", height: "100%", cursor: "grab" }} />
        )}
      </div>

      {hasRenderableScene && !minimal && (
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: "0.7rem",
            marginTop: "0.55rem",
            fontSize: "0.78rem",
            color: "var(--ink-muted)",
          }}
        >
          {renderSurface && mesh ? (
            effectiveColorMode === "bn" ? (
              <>
                <span className="mono">-max B.n/|B|</span>
                <span
                  style={{
                    display: "inline-block",
                    width: 110,
                    height: 8,
                    borderRadius: 2,
                    background: "linear-gradient(90deg, #2b67d1, #f2f5fa, #c93333)",
                  }}
                />
                <span className="mono">+max B.n/|B|</span>
              </>
            ) : (
              <>
                <span className="mono">{mesh.bMin.toFixed(3)} T</span>
                <span
                  style={{
                    display: "inline-block",
                    width: 110,
                    height: 8,
                    borderRadius: 2,
                    background: "linear-gradient(90deg, #29247a, #337a9e, #84bf6b, #fae824)",
                  }}
                />
                <span className="mono">{mesh.bMax.toFixed(3)} T</span>
              </>
            )
          ) : (
            <span className="mono">Axis-only view (plasma surface hidden)</span>
          )}
          <span>Drag to rotate · Use + / - or Shift+scroll to zoom</span>
        </div>
      )}
    </div>
  );
}
