import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

/**
 * Scheme A (Light Swiss Scientific Studio, #ECEEF0) Three.js WebGL2 Stage.
 * Clean, neutral 3-point lighting with subtle directional contrast so pure
 * discrete voxel faces read with architectural clarity and zero neon clutter.
 */
export function createStudio(canvas, overlayEl) {
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.04;
  renderer.localClippingEnabled = true;
  renderer.setClearColor(0xf1f3f5, 1);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf1f3f5);

  // Balanced neutral studio lighting (makes discrete voxel facets & AO pop cleanly)
  scene.add(new THREE.HemisphereLight(0xffffff, 0xcbd5e1, 1.05));
  const key = new THREE.DirectionalLight(0xffffff, 1.15);
  key.position.set(1.2, 1.8, 1.4);
  scene.add(key);

  const fill = new THREE.DirectionalLight(0xe0f2fe, 0.45);
  fill.position.set(-1.5, 0.6, -1.0);
  scene.add(fill);

  const camera = new THREE.PerspectiveCamera(34, 1, 0.5, 2000);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.19;
  controls.rotateSpeed = 0.72;
  controls.zoomSpeed = 0.95;
  controls.panSpeed = 0.85;

  let currentBounds = { L: 200, H: 200, W: 200 };

  function fit(L, H, W, preset = 'iso') {
    currentBounds = { L, H, W };
    const diag = Math.hypot(L, H, W);
    const dist = diag * (preset==='iso'?1.91:1.40) * Math.max(1,0.98/camera.aspect);
    controls.minDistance = diag * 0.53;
    controls.maxDistance = diag * 5.5;
    controls.enableDamping = false;
    controls.update();
    controls.enableDamping = true;
    controls.target.set(0, 0, 0);
    if (preset === 'front') {
      camera.position.set(0, 0, dist * 1.05);
    } else if (preset === 'top') {
      camera.position.set(0, dist * 1.05, 0.001);
    } else if (preset === 'side') {
      camera.position.set(dist * 1.05, 0, 0);
    } else {
      camera.position.set(dist * 0.53, dist * 0.39, dist * 0.79);
    }
    camera.near = Math.max(0.2, diag * 0.004);
    camera.far = Math.max(1000, diag * 12);
    camera.updateProjectionMatrix();
    controls.update();
  }

  // Optional live 3D -> 2D CAD SVG overlay updater
  let overlayUpdater = null;
  function setOverlayUpdater(fn) {
    overlayUpdater = fn;
  }

  // Optional 3D -> 2D projected overlay callouts
  const pins = [];
  const proj = new THREE.Vector3();
  function pinLabel(el, getPos) {
    pins.push({ el, getPos });
  }
  function clearPins() {
    pins.length = 0;
  }

  function resize() {
    const rect = canvas.parentElement?.getBoundingClientRect() || canvas.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    renderer.setSize(w, h, false);
    // Shift projection a few pixels upward to reserve the V4 legend strip.
    camera.setViewOffset(w,h,0,Math.min(17,h*.027),w,h);
    camera.updateProjectionMatrix();
  }
  const ro = new ResizeObserver(resize);
  if (canvas.parentElement) ro.observe(canvas.parentElement);
  resize();

  function render() {
    controls.update();
    renderer.render(scene, camera);
    if (overlayUpdater) {
      const rect = canvas.getBoundingClientRect();
      if (rect.width > 1 && rect.height > 1) overlayUpdater(camera, rect.width, rect.height);
    }
    if (overlayEl && pins.length) {
      const rect = canvas.getBoundingClientRect();
      const padX = Math.min(68, rect.width * 0.16);
      const padY = 20;
      for (const p of pins) {
        const pos = typeof p.getPos === 'function' ? p.getPos() : p.getPos;
        if (!pos) { p.el.style.display = 'none'; continue; }
        proj.copy(pos).project(camera);
        if (proj.z < -1 || proj.z > 1) { p.el.style.display = 'none'; continue; }
        const rawX = (proj.x * 0.5 + 0.5) * rect.width;
        const rawY = (-proj.y * 0.5 + 0.5) * rect.height;
        const sx = Math.max(padX, Math.min(rect.width - padX, rawX));
        const sy = Math.max(padY, Math.min(rect.height - padY, rawY));
        p.el.style.display = '';
        p.el.style.transform = `translate(${sx.toFixed(1)}px, ${sy.toFixed(1)}px) translate(-50%, -50%)`;
      }
    }
  }

  return {
    scene,
    camera,
    renderer,
    controls,
    get bounds() { return currentBounds; },
    fit,
    setOverlayUpdater,
    pinLabel,
    clearPins,
    resize,
    render,
  };
}
