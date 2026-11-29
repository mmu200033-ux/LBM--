import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

/**
 * Dual-theme Scientific Studio WebGL2 Stage (following `threejs-skills` PBR & lighting norms):
 *  - Default: Light Swiss Scientific Studio (#ECEEF0) — high-clarity contrast for dark
 *    carbon fibers, matte MPL, gold Pt, and frosted PEM (matches Scheme A).
 *  - Toggleable: Matte Dark Charcoal Workstation (#141820) — ideal for nanoscale CL
 *    ionomer Fresnel highlights, volumetric gas clouds, and reaction hotspots (matches Scheme B).
 */
export function createStudioScene(canvas, overlayEl) {
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.localClippingEnabled = true;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const scene = new THREE.Scene();

  // Procedural softbox studio environment maps (one for Light Studio, one for Dark Workstation)
  const pmrem = new THREE.PMREMGenerator(renderer);
  function makeStudioEnv(bgHex, panels) {
    const es = new THREE.Scene();
    es.background = new THREE.Color(bgHex);
    for (const p of panels) {
      const m = new THREE.Mesh(
        new THREE.PlaneGeometry(1, 1),
        new THREE.MeshBasicMaterial({ color: new THREE.Color(p.c).multiplyScalar(p.i), side: THREE.DoubleSide }),
      );
      m.position.set(...p.pos);
      m.scale.set(...p.scale);
      m.lookAt(0, 0, 0);
      es.add(m);
    }
    return pmrem.fromScene(es, 0.035).texture;
  }

  const lightEnv = makeStudioEnv(0xe2e6ea, [
    { pos: [28, 42, 30], scale: [46, 26, 1], c: 0xffffff, i: 2.1 },
    { pos: [-35, 22, 18], scale: [38, 22, 1], c: 0xf1f5f9, i: 1.45 },
    { pos: [0, -28, 12], scale: [50, 40, 1], c: 0xd8dee6, i: 0.9 },
    { pos: [20, 12, -36], scale: [32, 18, 1], c: 0xfffbeb, i: 1.25 },
  ]);

  const darkEnv = makeStudioEnv(0x161b24, [
    { pos: [24, 34, 24], scale: [36, 18, 1], c: 0xe0f2fe, i: 2.0 },
    { pos: [-30, 18, -16], scale: [30, 16, 1], c: 0xbae6fd, i: 1.35 },
    { pos: [0, -25, 10], scale: [40, 28, 1], c: 0x1e293b, i: 0.65 },
    { pos: [24, 10, -28], scale: [22, 14, 1], c: 0xfef3c7, i: 1.2 },
  ]);
  pmrem.dispose();

  // Studio 3-point lighting with soft contact shadows on floor
  const hemiLight = new THREE.HemisphereLight(0xffffff, 0xcbd5e1, 1.05);
  scene.add(hemiLight);

  const keyLight = new THREE.DirectionalLight(0xffffff, 1.75);
  keyLight.position.set(62, 85, 70);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 10;
  keyLight.shadow.camera.far = 280;
  const sd = 82;
  keyLight.shadow.camera.left = -sd;
  keyLight.shadow.camera.right = sd;
  keyLight.shadow.camera.top = sd;
  keyLight.shadow.camera.bottom = -sd;
  keyLight.shadow.bias = -0.0005;
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.72);
  fillLight.position.set(-65, 32, 42);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(0xfef3c7, 0.52);
  rimLight.position.set(12, 24, -68);
  scene.add(rimLight);

  // Subtle shadow-catching studio floor plane (gives floating 3D electrode realistic grounded depth!)
  const shadowFloor = new THREE.Mesh(
    new THREE.PlaneGeometry(420, 420),
    new THREE.ShadowMaterial({ opacity: 0.14 }),
  );
  shadowFloor.rotation.x = -Math.PI / 2;
  shadowFloor.position.y = -24.5;
  shadowFloor.receiveShadow = true;
  scene.add(shadowFloor);

  let currentTheme = 'light';
  function setTheme(theme) {
    currentTheme = theme === 'dark' ? 'dark' : 'light';
    if (currentTheme === 'light') {
      renderer.setClearColor(0xeceef0, 1);
      scene.background = new THREE.Color(0xeceef0);
      scene.fog = new THREE.FogExp2(0xeceef0, 0.0012);
      scene.environment = lightEnv;
      hemiLight.color.setHex(0xffffff);
      hemiLight.groundColor.setHex(0xcbd5e1);
      hemiLight.intensity = 1.05;
      keyLight.intensity = 1.75;
      shadowFloor.material.opacity = 0.13;
    } else {
      renderer.setClearColor(0x141820, 1);
      scene.background = new THREE.Color(0x141820);
      scene.fog = new THREE.FogExp2(0x141820, 0.0016);
      scene.environment = darkEnv;
      hemiLight.color.setHex(0xdbeafe);
      hemiLight.groundColor.setHex(0x0f172a);
      hemiLight.intensity = 0.85;
      keyLight.intensity = 1.65;
      shadowFloor.material.opacity = 0.24;
    }
  }
  setTheme('light');

  const camera = new THREE.PerspectiveCamera(34, 1, 0.2, 1200);
  camera.position.set(28, 30, 148);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.075;
  controls.rotateSpeed = 0.72;
  controls.zoomSpeed = 0.95;
  controls.panSpeed = 0.85;
  controls.minDistance = 6;
  controls.maxDistance = 360;
  controls.target.set(0, 0, 0);

  let flyTween = null;
  function flyTo(position, target, durationMs = 680) {
    flyTween = {
      start: performance.now(),
      duration: durationMs,
      fromPos: camera.position.clone(),
      toPos: new THREE.Vector3(...position),
      fromTarget: controls.target.clone(),
      toTarget: new THREE.Vector3(...target),
    };
  }
  controls.addEventListener('start', () => { flyTween = null; });

  const pinnedLabels = [];
  const projVec = new THREE.Vector3();
  function pinLabel(el, getPosition) {
    pinnedLabels.push({ el, getPosition });
  }

  function resize() {
    const rect = canvas.parentElement?.getBoundingClientRect() || canvas.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  const ro = new ResizeObserver(resize);
  if (canvas.parentElement) ro.observe(canvas.parentElement);
  resize();

  function update(now = performance.now()) {
    if (flyTween) {
      const raw = Math.min(1, (now - flyTween.start) / flyTween.duration);
      const ease = 1 - Math.pow(1 - raw, 3);
      camera.position.lerpVectors(flyTween.fromPos, flyTween.toPos, ease);
      controls.target.lerpVectors(flyTween.fromTarget, flyTween.toTarget, ease);
      if (raw >= 1) flyTween = null;
    }
    controls.update();

    if (overlayEl) {
      const rect = canvas.getBoundingClientRect();
      for (const item of pinnedLabels) {
        const pos = typeof item.getPosition === 'function' ? item.getPosition() : item.getPosition;
        if (!pos) {
          item.el.style.display = 'none';
          continue;
        }
        projVec.copy(pos).project(camera);
        if (projVec.z > 1 || projVec.z < -1) {
          item.el.style.display = 'none';
          continue;
        }
        const sx = (projVec.x * 0.5 + 0.5) * rect.width;
        const sy = (-projVec.y * 0.5 + 0.5) * rect.height;
        item.el.style.display = '';
        item.el.style.transform = `translate(${sx.toFixed(1)}px, ${sy.toFixed(1)}px) translate(-50%, -50%)`;
      }
    }
  }

  function render() {
    renderer.render(scene, camera);
  }

  return {
    scene,
    camera,
    renderer,
    controls,
    shadowFloor,
    get theme() { return currentTheme; },
    setTheme,
    flyTo,
    pinLabel,
    resize,
    update,
    render,
  };
}
