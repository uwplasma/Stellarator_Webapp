/**
 * Draws the front page pictures from the site's own designs and coil solvers.
 *
 *   npm install --no-save playwright-core
 *   CHROME=/path/to/chrome npx vite-node scripts/render_front_pictures.mjs
 *
 * Writes public/images/front/*.webp. Run it again after a change to a coil solver or its defaults.
 */
import * as THREE from "three";
import { solveRegcoilCoils } from "../src/lib/coilSolver";
import {
  buildFieldJetTargetFromNearAxis,
  getRecommendedCoilDefaults,
  solveFieldJetCoils,
} from "../src/lib/fieldJetCoilSolver";
import { solveNearAxis } from "../src/lib/nearAxisMath";
import { buildVmecFluxSurfaceMesh } from "../src/lib/vmecSurface";

const COPPER = 0xb4642d;

function fieldColor(t) {
  const stops = [
    [0.16, 0.14, 0.48],
    [0.2, 0.48, 0.62],
    [0.52, 0.75, 0.42],
    [0.98, 0.91, 0.14],
  ];
  const x = Math.max(0, Math.min(0.9999, t)) * 3;
  const i = Math.floor(x);
  return stops[i].map((c, k) => c + (stops[i + 1][k] - c) * (x - i));
}

function geometry(mesh, keep) {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(mesh.positions, 3));
  geom.setIndex(new THREE.BufferAttribute(mesh.indices, 1));
  geom.computeVertexNormals();
  if (keep) {
    const p = mesh.positions;
    const kept = [];
    for (let i = 0; i < mesh.indices.length; i += 3) {
      const v = mesh.indices[i] * 3;
      if (keep(Math.atan2(p[v + 1], p[v]))) kept.push(...mesh.indices.slice(i, i + 3));
    }
    geom.setIndex(kept);
  }
  return geom;
}

function filamentCoils(e) {
  const d = getRecommendedCoilDefaults(e.nfp, e.metrics.min_R0, e.metrics.eval_radius, e.metrics.min_L_grad_B);
  const { rc, zs, etabar = 1, B0 = 1, I2 = 0, p2 = 0 } = e.inputs;
  const target = buildFieldJetTargetFromNearAxis(
    solveNearAxis({ nfp: e.nfp, rc, zs, etabar, B0, I2, nphi: 51 }),
    { name: e.name, slug: e.slug, B0, etabar, I2, p2, plasmaRadius: e.metrics.eval_radius, nEval: 18 }
  );
  return solveFieldJetCoils({ target, ...d, maxIterations: 180, allowVacuumApproximation: true });
}

function windingCoils(e) {
  const d = getRecommendedCoilDefaults(e.nfp, e.metrics.min_R0, e.metrics.eval_radius, e.metrics.min_L_grad_B);
  return solveRegcoilCoils({
    plasmaBoundary: e.vmec_boundary,
    nfp: e.nfp,
    coilDistance: d.regcoilDistance,
    coilsPerHalfPeriod: d.coilsPerHalfPeriod,
    lambda: 10 ** d.regcoilLog10Lambda,
    B0: e.inputs.B0 ?? 1,
    axisG0: e.metrics.G0,
    mpolPhi: 4,
    ntorPhi: 4,
    nSegments: 64,
  });
}

/** Draws one design and returns it as WebP data URLs, one per width. */
function draw(e, { kind, width, height, widths = [width], theta = 0.72, phi = 0.62, zoom = 1, quality = 0.8 }) {
  const scale = 2;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setSize(width * scale, height * scale);
  renderer.setClearColor(0, 0);
  const scene = new THREE.Scene();
  const world = new THREE.Group();
  world.rotation.x = -Math.PI / 2;
  scene.add(world);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xb9b4a6, 1.25));
  for (const [color, power, at] of [[0xfffaf0, 1.7, [4.5, 6, 5.5]], [0xdbeafe, 0.6, [-4.5, 1.5, -3.5]]]) {
    const light = new THREE.DirectionalLight(color, power);
    light.position.set(...at);
    scene.add(light);
  }

  const boozer = { ...e.boozer_b, values: Float32Array.from(e.boozer_b.values) };
  const plasma = buildVmecFluxSurfaceMesh(e.vmec_boundary, e.nfp, boozer, 96, 72);
  const geom = geometry(plasma);
  const colors = new Float32Array(plasma.bMag.length * 3);
  plasma.bMag.forEach((b, i) => colors.set(fieldColor((b - plasma.bMin) / (plasma.bMax - plasma.bMin)), i * 3));
  geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  world.add(
    new THREE.Mesh(geom, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.42, side: THREE.DoubleSide }))
  );

  const result = kind === "filament" ? filamentCoils(e) : kind === "winding" ? windingCoils(e) : null;
  if (result && result.status !== "ok") throw new Error(`${e.slug} ${kind}: ${result.reason}`);
  if (result) console.log(`${e.slug} ${kind}: coil gap ${result.minCoilCoilDistance.toFixed(3)} m`, ...result.warnings);
  for (const coil of result?.coils ?? []) {
    const points = [];
    for (let i = 0; i < coil.points.length; i += 3) points.push(new THREE.Vector3(...coil.points.slice(i, i + 3)));
    const tube = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points, true, "centripetal"), 240, 0.017, 12, true);
    world.add(new THREE.Mesh(tube, new THREE.MeshStandardMaterial({ color: COPPER, roughness: 0.36, metalness: 0.25 })));
  }
  if (kind === "winding") {
    const winding = buildVmecFluxSurfaceMesh(result.windingBoundary, e.nfp, null, 96, 72);
    const cut = (angle) => Math.cos(angle + 0.72) < 0.45;
    world.add(
      new THREE.Mesh(
        geometry(winding, cut),
        new THREE.MeshStandardMaterial({
          color: 0xaebccb, roughness: 0.7, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false,
        })
      )
    );
  }

  // Fit the camera to the projected scene, so every picture fills its frame.
  const camera = new THREE.PerspectiveCamera(28, width / height, 0.05, 50);
  camera.position.set(6 * Math.cos(phi) * Math.cos(theta), 6 * Math.sin(phi), 6 * Math.cos(phi) * Math.sin(theta));
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  world.updateMatrixWorld(true);
  const lo = [9, 9];
  const hi = [-9, -9];
  world.traverse((o) => {
    if (!o.isMesh) return;
    const pos = o.geometry.getAttribute("position");
    for (let i = 0; i < pos.count; i += 3) {
      const v = new THREE.Vector3().fromBufferAttribute(pos, i).applyMatrix4(o.matrixWorld).project(camera);
      lo[0] = Math.min(lo[0], v.x); hi[0] = Math.max(hi[0], v.x);
      lo[1] = Math.min(lo[1], v.y); hi[1] = Math.max(hi[1], v.y);
    }
  });
  const span = (Math.max(hi[0] - lo[0], hi[1] - lo[1]) * 1.03) / zoom;
  const [W, H] = [width * scale, height * scale];
  camera.setViewOffset(
    W, H,
    (W * ((lo[0] + hi[0]) / 2 + 1 - span / 2)) / 2,
    (H * (1 - (lo[1] + hi[1]) / 2 - span / 2)) / 2,
    (W * span) / 2, (H * span) / 2
  );
  renderer.render(scene, camera);

  const urls = widths.map((w) => {
    const out = document.createElement("canvas");
    out.width = w;
    out.height = Math.round((w * height) / width);
    const ctx = out.getContext("2d");
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(renderer.domElement, 0, 0, out.width, out.height);
    return out.toDataURL("image/webp", quality);
  });
  renderer.dispose();
  renderer.forceContextLoss();
  return urls;
}

/** Draws rotational transform (0 to 5) against elongation (2 to 10) for a sample of the database. */
function drawDatabase({ iota, max_elongation }, { width, height, widths }) {
  return widths.map((w) => {
    const out = document.createElement("canvas");
    out.width = w;
    out.height = Math.round((w * height) / width);
    const ctx = out.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, out.width, out.height);
    ctx.fillStyle = "rgba(46, 92, 138, 0.5)";
    iota.forEach((x, i) => {
      ctx.beginPath();
      ctx.arc((Math.abs(x) / 5) * w, (1 - (max_elongation[i] - 2) / 8) * out.height, 0.0028 * w, 0, 7);
      ctx.fill();
    });
    return out.toDataURL("image/webp", 0.4);
  });
}

const LARGE = { width: 1280, height: 880, widths: [1280, 720] };
const SMALL = { width: 480, height: 330 };
const PICTURES = [
  ["hero", "precise-qh", { kind: "winding", ...LARGE }],
  ["shape", "precise-qa", { kind: "shape", ...LARGE }],
  ["filament-coils", "precise-qa", { kind: "filament", ...LARGE }],
  ["winding-surface-coils", "precise-qa", { kind: "winding", ...LARGE }],
  ...["qi-nfp2-smooth", "precise-qh", "r1-section-5-1", "2022-qh-nfp2", "qi-nfp3-smooth", "2022-qh-nfp3-vacuum", "precise-qa", "r1-section-5-2"]
    .map((slug) => [`design-${slug}`, slug, { kind: "shape", ...SMALL }]),
];

if (typeof window !== "undefined") {
  window.drawPicture = draw;
  window.drawDatabase = drawDatabase;
} else {
  const { build } = await import("esbuild");
  const { chromium } = await import("playwright-core");
  const { mkdir, readFile, writeFile } = await import("node:fs/promises");
  const here = new URL(".", import.meta.url).pathname;
  const outDir = `${here}../public/images/front`;
  const { entries } = JSON.parse(await readFile(`${here}../public/data/nearax-db-v1/catalog.json`, "utf8"));
  const bundle = await build({
    entryPoints: [`${here}render_front_pictures.mjs`],
    bundle: true, write: false, format: "esm", target: "es2022",
    external: ["esbuild", "playwright-core", "node:*"],
  });
  const browser = await chromium.launch({ executablePath: process.env.CHROME, args: ["--enable-unsafe-swiftshader"] });
  const page = await browser.newPage();
  page.on("console", (m) => m.type() === "log" && console.log(m.text()));
  await page.addScriptTag({ type: "module", content: bundle.outputFiles[0].text });
  await page.waitForFunction(() => window.drawPicture);
  await mkdir(outDir, { recursive: true });
  const only = process.argv.slice(2);
  const sample = JSON.parse(await readFile(`${here}../public/data/xgstels-v1/scatter_preview.json`, "utf8")).columns;
  for (const [name, slug, options] of [...PICTURES, ["database", null, LARGE]]) {
    if (only.length && !only.includes(name)) continue;
    const urls = slug
      ? await page.evaluate(([e, o]) => window.drawPicture(e, o), [entries.find((e) => e.slug === slug), options])
      : await page.evaluate(([s, o]) => window.drawDatabase(s, o), [sample, options]);
    for (const [i, url] of urls.entries()) {
      const bytes = Buffer.from(url.split(",")[1], "base64");
      const file = `${name}${i ? "-small" : ""}.webp`;
      await writeFile(`${outDir}/${file}`, bytes);
      console.log(file, `${(bytes.length / 1024).toFixed(0)} kB`);
    }
  }
  await browser.close();
}
