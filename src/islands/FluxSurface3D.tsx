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
    return [0.95 - 0.8 * u, 0.96 - 0.55 * u, 0.98 - 0.1 * u];
  }
  const u = x;
  return [0.95 - 0.05 * u, 0.96 - 0.76 * u, 0.98 - 0.8 * u];
}

const COIL_PALETTE = [0xf59e0b, 0x38bdf8, 0xfb7185, 0x34d399, 0xa78bfa, 0xfbbf24, 0x60a5fa, 0xf472b6];

export default function FluxSurface3D({
  mesh,
  height = 380,
  title = "3D Flux Surface colored by |B|",
  coils = null,
  windingBoundary = null,
  windingNfp = 2,
  bnOverlay = null,
}: FluxSurface3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [wireframe, setWireframe] = useState(false);
  const [showAxis, setShowAxis] = useState(true);
  const [showCoils, setShowCoils] = useState(true);
  const [showWinding, setShowWinding] = useState(false);
  const [colorMode, setColorMode] = useState<"bmag" | "bn">("bmag");
  const [autoRotate, setAutoRotate] = useState(false);
  const [webglError, setWebglError] = useState<string | null>(null);

  const hasCoils = Boolean(coils && coils.length > 0);
  const hasBn = Boolean(bnOverlay && bnOverlay.values.length > 0);
  const effectiveColorMode = colorMode === "bn" && hasBn ? "bn" : "bmag";

  const stateRef = useRef({
    theta: 0.7,
    phi: 0.52,
    radius: hasCoils ? 3.5 : 3.1,
    dragging: false,
    lastX: 0,
    lastY: 0,
    autoRotate: false,
  });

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
    if (!container || !mesh) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "default" });
    } catch {
      setWebglError("WebGL is unavailable in this browser context.");
      return;
    }

    setWebglError(null);
    const width = container.clientWidth || 560;
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x0b1220, 1);

    const dom = renderer.domElement;
    dom.style.touchAction = "none";
    dom.style.display = "block";
    container.innerHTML = "";
    container.appendChild(dom);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 50);

    const amb = new THREE.AmbientLight(0xffffff, 0.7);
    scene.add(amb);
    const dir1 = new THREE.DirectionalLight(0xffffff, 0.8);
    dir1.position.set(4, 5, 6);
    scene.add(dir1);
    const dir2 = new THREE.DirectionalLight(0x93c5fd, 0.35);
    dir2.position.set(-4, -3, -4);
    scene.add(dir2);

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
      roughness: 0.42,
      metalness: 0.08,
      wireframe,
      side: THREE.DoubleSide,
    });
    const surface = new THREE.Mesh(geom, mat);
    surface.rotation.x = -Math.PI / 2;
    scene.add(surface);

    const extraGeoms: THREE.BufferGeometry[] = [geom];
    const extraMats: THREE.Material[] = [mat];

    if (showAxis) {
      const axGeom = new THREE.BufferGeometry();
      axGeom.setAttribute("position", new THREE.BufferAttribute(mesh.axisPositions, 3));
      const axMat = new THREE.LineBasicMaterial({ color: 0xf8fafc });
      const axLine = new THREE.Line(axGeom, axMat);
      axLine.rotation.x = -Math.PI / 2;
      scene.add(axLine);
      extraGeoms.push(axGeom);
      extraMats.push(axMat);
    }

    if (showCoils && coils && coils.length > 0) {
      const matCache = new Map<number, THREE.MeshStandardMaterial>();
      const tubeRadius = Math.max(0.01, Math.min(0.022, 0.016));
      for (const coil of coils) {
        const n = coil.points.length / 3;
        const pts: THREE.Vector3[] = [];
        for (let i = 0; i < n; i++) {
          pts.push(new THREE.Vector3(coil.points[i * 3], coil.points[i * 3 + 1], coil.points[i * 3 + 2]));
        }
        const curve = new THREE.CatmullRomCurve3(pts, true, "centripetal");
        const tubeGeom = new THREE.TubeGeometry(curve, n, tubeRadius, 7, true);
        const colorHex = COIL_PALETTE[coil.baseIndex % COIL_PALETTE.length];
        let cMat = matCache.get(colorHex);
        if (!cMat) {
          cMat = new THREE.MeshStandardMaterial({
            color: colorHex,
            roughness: 0.32,
            metalness: 0.45,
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
      const wGeom = new THREE.BufferGeometry();
      wGeom.setAttribute("position", new THREE.BufferAttribute(wMeshData.positions, 3));
      wGeom.setIndex(new THREE.BufferAttribute(wMeshData.indices, 1));
      const wMat = new THREE.MeshBasicMaterial({
        color: 0x94a3b8,
        wireframe: true,
        transparent: true,
        opacity: 0.22,
      });
      const wMesh = new THREE.Mesh(wGeom, wMat);
      wMesh.rotation.x = -Math.PI / 2;
      scene.add(wMesh);
      extraGeoms.push(wGeom);
      extraMats.push(wMat);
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
      const w = container.clientWidth || 560;
      camera.aspect = w / height;
      camera.updateProjectionMatrix();
      renderer.setSize(w, height);
    };
    window.addEventListener("resize", onResize);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      if (stateRef.current.autoRotate && !stateRef.current.dragging) {
        stateRef.current.theta += 0.0045;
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
  }, [mesh, height, wireframe, showAxis, showCoils, showWinding, coils, windingBoundary, windingNfp, effectiveColorMode, bnOverlay]);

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
      s.radius = Math.max(1.4, s.radius - 0.25);
      e.preventDefault();
    } else if (e.key === "-") {
      s.radius = Math.min(8.5, s.radius + 0.25);
      e.preventDefault();
    }
  };

  return (
    <div>
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.5rem",
          marginBottom: "0.5rem",
        }}
      >
        <strong style={{ fontSize: "0.95rem" }}>{title}</strong>
        <div className="btn-row">
          {hasCoils && (
            <button
              type="button"
              className={`btn btn-sm ${showCoils ? "btn-active" : ""}`}
              onClick={() => setShowCoils((v) => !v)}
            >
              {showCoils ? "Hide Coils" : "Show Coils"}
            </button>
          )}
          {windingBoundary && (
            <button
              type="button"
              className={`btn btn-sm ${showWinding ? "btn-active" : ""}`}
              onClick={() => setShowWinding((v) => !v)}
            >
              {showWinding ? "Hide Winding" : "Winding Surface"}
            </button>
          )}
          {hasBn && (
            <button
              type="button"
              className={`btn btn-sm ${effectiveColorMode === "bn" ? "btn-active" : ""}`}
              onClick={() => setColorMode((m) => (m === "bmag" ? "bn" : "bmag"))}
            >
              {effectiveColorMode === "bn" ? "Color: B.n / |B|" : "Color: |B|"}
            </button>
          )}
          <button
            type="button"
            className={`btn btn-sm ${wireframe ? "btn-active" : ""}`}
            onClick={() => setWireframe((v) => !v)}
          >
            Wireframe
          </button>
          <button
            type="button"
            className={`btn btn-sm ${showAxis ? "btn-active" : ""}`}
            onClick={() => setShowAxis((v) => !v)}
          >
            Axis
          </button>
          <button
            type="button"
            className={`btn btn-sm ${autoRotate ? "btn-active" : ""}`}
            onClick={() => setAutoRotate((v) => !v)}
          >
            {autoRotate ? "Pause" : "Rotate"}
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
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
              stateRef.current.radius = Math.min(8.5, stateRef.current.radius + 0.35);
            }}
            aria-label="Zoom out"
          >
            -
          </button>
        </div>
      </div>

      <div
        className="canvas-box"
        tabIndex={0}
        role="region"
        aria-label={`${title}. Use drag or arrow keys to rotate and plus or minus to zoom.`}
        onKeyDown={handleKeyDown}
        style={{ height }}
      >
        {webglError ? (
          <div
            style={{
              color: "#e2e8f0",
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
        ) : !mesh ? (
          <div
            style={{
              color: "#94a3b8",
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
          <div ref={containerRef} style={{ width: "100%", height: "100%" }} />
        )}
      </div>

      {mesh && (
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: "0.65rem",
            marginTop: "0.45rem",
            fontSize: "0.78rem",
            color: "var(--ink-muted)",
          }}
        >
          {effectiveColorMode === "bn" ? (
            <>
              <span className="mono">-max B.n/|B|</span>
              <span
                style={{
                  display: "inline-block",
                  width: 120,
                  height: 10,
                  borderRadius: 4,
                  background: "linear-gradient(90deg, #2669e0, #f2f5fa, #e63333)",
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
                  width: 120,
                  height: 10,
                  borderRadius: 4,
                  background: "linear-gradient(90deg, #29247a, #337a9e, #84bf6b, #fae824)",
                }}
              />
              <span className="mono">{mesh.bMax.toFixed(3)} T</span>
            </>
          )}
          <span>Drag to orbit, Shift+scroll or +/- to zoom, arrow keys when focused</span>
        </div>
      )}
    </div>
  );
}
