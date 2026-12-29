import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import * as THREE from "three";
import type { FluxSurfaceMesh } from "../lib/nearAxisMath";

interface FluxSurface3DProps {
  mesh: FluxSurfaceMesh | null;
  height?: number;
  title?: string;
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

export default function FluxSurface3D({
  mesh,
  height = 380,
  title = "3D Flux Surface colored by |B|",
}: FluxSurface3DProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [wireframe, setWireframe] = useState(false);
  const [showAxis, setShowAxis] = useState(true);
  const [autoRotate, setAutoRotate] = useState(false);
  const [webglError, setWebglError] = useState<string | null>(null);

  const stateRef = useRef({
    theta: 0.7,
    phi: 0.55,
    radius: 3.1,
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

    const amb = new THREE.AmbientLight(0xffffff, 0.65);
    scene.add(amb);
    const dir1 = new THREE.DirectionalLight(0xffffff, 0.75);
    dir1.position.set(4, 5, 6);
    scene.add(dir1);
    const dir2 = new THREE.DirectionalLight(0x93c5fd, 0.35);
    dir2.position.set(-4, -3, -4);
    scene.add(dir2);

    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(mesh.positions, 3));
    geom.setIndex(new THREE.BufferAttribute(mesh.indices, 1));

    const colors = new Float32Array(mesh.bMag.length * 3);
    const span = Math.max(1e-6, mesh.bMax - mesh.bMin);
    for (let i = 0; i < mesh.bMag.length; i++) {
      const [r, g, b] = viridisColor((mesh.bMag[i] - mesh.bMin) / span);
      colors[i * 3] = r;
      colors[i * 3 + 1] = g;
      colors[i * 3 + 2] = b;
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
      stateRef.current.phi += dy * 0.008;
    };
    const onPointerUp = (e: PointerEvent) => {
      stateRef.current.dragging = false;
      try {
        dom.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore release errors when pointer left element.
      }
    };
    const onWheel = (e: WheelEvent) => {
      // Allow normal page scrolling unless a modifier key is held.
      if (!e.shiftKey && !e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      stateRef.current.radius = Math.max(
        1.2,
        Math.min(7.5, stateRef.current.radius + e.deltaY * 0.0025)
      );
    };
    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth || 560;
      camera.aspect = w / height;
      camera.updateProjectionMatrix();
      renderer.setSize(w, height);
    };

    dom.addEventListener("pointerdown", onPointerDown);
    dom.addEventListener("pointermove", onPointerMove);
    dom.addEventListener("pointerup", onPointerUp);
    dom.addEventListener("wheel", onWheel, { passive: false });
    window.addEventListener("resize", onResize);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      if (stateRef.current.autoRotate && !stateRef.current.dragging) {
        stateRef.current.theta += 0.005;
      }
      updateCamera();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      dom.removeEventListener("pointerdown", onPointerDown);
      dom.removeEventListener("pointermove", onPointerMove);
      dom.removeEventListener("pointerup", onPointerUp);
      dom.removeEventListener("wheel", onWheel);
      window.removeEventListener("resize", onResize);
      for (const g of extraGeoms) g.dispose();
      for (const m of extraMats) m.dispose();
      renderer.dispose();
    };
  }, [mesh, wireframe, showAxis, height]);

  const resetView = () => {
    stateRef.current.theta = 0.7;
    stateRef.current.phi = 0.55;
    stateRef.current.radius = 3.1;
  };

  const adjustZoom = (delta: number) => {
    stateRef.current.radius = Math.max(1.2, Math.min(7.5, stateRef.current.radius + delta));
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      stateRef.current.theta -= 0.15;
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      stateRef.current.theta += 0.15;
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      stateRef.current.phi = Math.min(1.45, stateRef.current.phi + 0.12);
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      stateRef.current.phi = Math.max(-1.45, stateRef.current.phi - 0.12);
    } else if (e.key === "+" || e.key === "=") {
      e.preventDefault();
      adjustZoom(-0.35);
    } else if (e.key === "-" || e.key === "_") {
      e.preventDefault();
      adjustZoom(0.35);
    } else if (e.key === "r" || e.key === "R") {
      e.preventDefault();
      resetView();
    }
  };

  return (
    <div>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "0.5rem",
          marginBottom: "0.45rem",
        }}
      >
        <div style={{ fontSize: "0.86rem", fontWeight: 600 }}>
          {title}{" "}
          {mesh && (
            <span className="mono" style={{ fontWeight: 400, color: "var(--ink-muted)" }}>
              (r = {mesh.rEval.toFixed(3)} m, |B| in [{mesh.bMin.toFixed(3)}, {mesh.bMax.toFixed(3)}] T)
            </span>
          )}
        </div>
        <div className="btn-row">
          <button
            type="button"
            className={`btn btn-sm ${autoRotate ? "btn-active" : ""}`}
            aria-pressed={autoRotate}
            onClick={() => setAutoRotate((v) => !v)}
          >
            {autoRotate ? "Pause Rotate" : "Auto-Rotate"}
          </button>
          <button
            type="button"
            className={`btn btn-sm ${wireframe ? "btn-active" : ""}`}
            aria-pressed={wireframe}
            onClick={() => setWireframe((v) => !v)}
          >
            Wireframe
          </button>
          <button
            type="button"
            className={`btn btn-sm ${showAxis ? "btn-active" : ""}`}
            aria-pressed={showAxis}
            onClick={() => setShowAxis((v) => !v)}
          >
            Axis
          </button>
          <button
            type="button"
            className="btn btn-sm"
            aria-label="Zoom in 3D view"
            onClick={() => adjustZoom(-0.35)}
          >
            +
          </button>
          <button
            type="button"
            className="btn btn-sm"
            aria-label="Zoom out 3D view"
            onClick={() => adjustZoom(0.35)}
          >
            -
          </button>
          <button type="button" className="btn btn-sm" onClick={resetView}>
            Reset View
          </button>
        </div>
      </div>

      <div className="canvas-box" style={{ height }}>
        {webglError ? (
          <div style={{ color: "#e2e8f0", padding: "1.25rem", fontSize: "0.9rem" }}>
            {webglError} Cross-sections and diagnostic curves below remain available.
          </div>
        ) : !mesh ? (
          <div style={{ color: "#94a3b8", padding: "1.25rem", fontSize: "0.9rem" }}>
            Computing 3D near-axis flux surface...
          </div>
        ) : (
          <div
            ref={containerRef}
            tabIndex={0}
            role="application"
            onKeyDown={handleKeyDown}
            style={{ width: "100%", height: "100%", cursor: "grab", touchAction: "none" }}
            aria-label={`${title}. Use arrow keys to orbit, plus and minus to zoom, R to reset.`}
          />
        )}
      </div>

      {mesh && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            flexWrap: "wrap",
            gap: "0.5rem",
            marginTop: "0.4rem",
            fontSize: "0.76rem",
            color: "var(--ink-muted)",
          }}
        >
          <span className="mono">{mesh.bMin.toFixed(3)} T</span>
          <div
            style={{
              flex: 1,
              minWidth: 100,
              height: "8px",
              borderRadius: "4px",
              background: "linear-gradient(90deg, #29247a, #337a9e, #84bf6b, #fae824)",
            }}
          />
          <span className="mono">{mesh.bMax.toFixed(3)} T</span>
          <span>Drag to orbit, Shift+scroll or +/- to zoom, arrow keys when focused</span>
        </div>
      )}
    </div>
  );
}
