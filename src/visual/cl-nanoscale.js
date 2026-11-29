import * as THREE from 'three';
import { CL_PHASE } from '../engine/phases.js';
import { buildSmoothIsosurface, blurField3D } from './marching-cubes.js';
import { sampleColormap, buildLutBytes, FIELD_META } from './colormaps.js';

/**
 * Photorealistic 200 nm x 120 nm x 120 nm Catalyst Layer (CL) Nanoscale RVE View
 * (matching Reference Render 2):
 *   - Smooth matte dark-graphite carbon sphere aggregates (from reconstruct-cl.js)
 *   - True-ratio (~1/9th diameter) gleaming gold Pt nanoparticles snapped cleanly
 *     onto their supporting carbon sphere surfaces
 *   - Continuous silky-smooth translucent ice-blue conformal Nafion ionomer skin
 *     generated via Surface Nets isosurface extraction (buildSmoothIsosurface)
 *   - Crisp glass-edge RVE bounding box + optional LBM field slice, volumetric O2
 *     plume, and restrained warm-amber Butler-Volmer reaction hotspots.
 */
export function createCLNanoscaleView(studio, structure) {
  const { cl, H, W } = structure;
  const L = cl.L;
  const N = L * H * W;
  const scale = 1.45; // Comfortable world scale centered at (0, 0, 0)
  const halfL = L / 2;
  const halfH = H / 2;
  const halfW = W / 2;

  const root = new THREE.Group();
  root.scale.setScalar(scale);
  root.visible = false;
  studio.scene.add(root);

  const allClipMats = [];
  const regMat = (m) => { allClipMats.push(m); return m; };

  // =========================================================================
  // 1. CARBON SUPPORT SPHERE AGGREGATES (smooth matte graphite PBR)
  // =========================================================================
  const carbonGeo = new THREE.SphereGeometry(1, 20, 16);
  const carbonMat = regMat(new THREE.MeshStandardMaterial({
    color: 0x2c333d,
    roughness: 0.62,
    metalness: 0.16,
  }));
  const spheres = cl.spheres || [];
  const carbonMesh = new THREE.InstancedMesh(carbonGeo, carbonMat, Math.max(1, spheres.length));
  carbonMesh.castShadow = true;
  carbonMesh.receiveShadow = true;

  const m4 = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const posV = new THREE.Vector3();
  const scV = new THREE.Vector3();
  const col = new THREE.Color();

  spheres.forEach((s, i) => {
    m4.compose(
      posV.set(s.x + 0.5 - halfL, s.y + 0.5 - halfH, s.z + 0.5 - halfW),
      quat.identity(),
      scV.setScalar(s.r * 0.96),
    );
    carbonMesh.setMatrixAt(i, m4);
    const shade = 0.80 + 0.24 * ((i * 11) % 9) / 8;
    col.setRGB(0.18 * shade, 0.21 * shade, 0.25 * shade);
    carbonMesh.setColorAt(i, col);
  });
  carbonMesh.instanceMatrix.needsUpdate = true;
  if (carbonMesh.instanceColor) carbonMesh.instanceColor.needsUpdate = true;
  root.add(carbonMesh);

  // =========================================================================
  // 2. TRUE-RATIO METALLIC GOLD Pt NANOPARTICLES (~1/9th diameter of Carbon!)
  // =========================================================================
  // Snap each Pt site cleanly onto the outer surface of its nearest carbon sphere
  // so no particle floats artificially in empty space.
  const ptGeo = new THREE.SphereGeometry(0.38, 12, 10);
  const ptMat = regMat(new THREE.MeshStandardMaterial({
    color: 0xf4b93a,
    emissive: 0x78350f,
    emissiveIntensity: 0.22,
    metalness: 0.94,
    roughness: 0.15,
  }));
  const ptSites = cl.ptSites || [];
  const ptMesh = new THREE.InstancedMesh(ptGeo, ptMat, Math.max(1, ptSites.length));
  ptSites.forEach((pt, i) => {
    let px = pt.x + 0.5;
    let py = pt.y + 0.5;
    let pz = pt.z + 0.5;
    // Snap to closest carbon sphere surface
    let bestD2 = Infinity;
    let bestS = null;
    for (let j = 0; j < spheres.length; j += 1) {
      const s = spheres[j];
      const dx = px - (s.x + 0.5);
      const dy = py - (s.y + 0.5);
      const dz = pz - (s.z + 0.5);
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < bestD2) { bestD2 = d2; bestS = s; }
    }
    if (bestS && bestD2 > 1e-4) {
      const d = Math.sqrt(bestD2);
      const targetR = bestS.r * 0.98;
      px = (bestS.x + 0.5) + ((px - (bestS.x + 0.5)) / d) * targetR;
      py = (bestS.y + 0.5) + ((py - (bestS.y + 0.5)) / d) * targetR;
      pz = (bestS.z + 0.5) + ((pz - (bestS.z + 0.5)) / d) * targetR;
    }
    m4.makeTranslation(px - halfL, py - halfH, pz - halfW);
    ptMesh.setMatrixAt(i, m4);
  });
  ptMesh.instanceMatrix.needsUpdate = true;
  root.add(ptMesh);

  // =========================================================================
  // 3. CONTINUOUS SMOOTH TRANSLUCENT IONOMER SKIN (Surface Nets Isosurface!)
  // =========================================================================
  // Build scalar field over interior active CL region [x0..x1) where solid+ionomer = 1, pore = 0
  const rawField = new Float32Array(N);
  for (let i = 0; i < N; i += 1) {
    const p = cl.phase[i];
    if (p === CL_PHASE.IONOMER) rawField[i] = 1.0;
    else if (p === CL_PHASE.CARBON || p === CL_PHASE.PT) rawField[i] = 0.85;
    else rawField[i] = 0.0;
  }
  const smoothField = blurField3D(rawField, L, H, W, 2);
  const ionGeo = buildSmoothIsosurface(smoothField, L, H, W, 0.44, 3);
  ionGeo.translate(-halfL + 0.5, -halfH + 0.5, -halfW + 0.5);

  const ionMat = regMat(new THREE.MeshPhysicalMaterial({
    color: 0xbae6fd,
    emissive: 0x0c4a6e,
    emissiveIntensity: 0.08,
    roughness: 0.12,
    metalness: 0.02,
    clearcoat: 1.0,
    clearcoatRoughness: 0.08,
    reflectivity: 0.9,
    transparent: true,
    opacity: 0.34,
    depthWrite: false,
    side: THREE.FrontSide,
  }));
  const ionMesh = new THREE.Mesh(ionGeo, ionMat);
  ionMesh.renderOrder = 3;
  root.add(ionMesh);

  // =========================================================================
  // 4. CRISP RVE GLASS CUTAWAY BOUNDING BOX (200 nm x 120 nm x 120 nm)
  // =========================================================================
  const innerLen = cl.x1 - cl.x0;
  const rveCenterX = (cl.x0 + cl.x1) / 2 - halfL;
  const rveFrame = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(innerLen, H, W)),
    new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.42 }),
  );
  rveFrame.position.x = rveCenterX;
  root.add(rveFrame);

  // =========================================================================
  // 5. LBM FIELD SLICE + VOLUMETRIC O2 CLOUD + REACTION HOTSPOTS INSIDE CL
  // =========================================================================
  let currentField = 'geo'; // 'geo' | 'o2' | 'phiM' | 'phiS' | 'eta' | 'rxn'
  const lutTex = new THREE.DataTexture(buildLutBytes('o2'), 256, 1, THREE.RGBAFormat);
  lutTex.minFilter = lutTex.magFilter = THREE.LinearFilter;
  lutTex.needsUpdate = true;

  // WebGL2 3D Volume Raymarcher for CL O2/Potential/Reaction cloud
  const volTex = new THREE.Data3DTexture(new Uint8Array(N), L, H, W);
  const phTex = new THREE.Data3DTexture(new Uint8Array(cl.phase), L, H, W);
  for (const t of [volTex, phTex]) {
    t.format = THREE.RedFormat; t.type = THREE.UnsignedByteType; t.unpackAlignment = 1; t.internalFormat = 'R8';
  }
  volTex.minFilter = volTex.magFilter = THREE.LinearFilter;
  phTex.minFilter = phTex.magFilter = THREE.NearestFilter; phTex.needsUpdate = true;

  const volUniforms = {
    uField: { value: volTex },
    uPhase: { value: phTex },
    uLut: { value: lutTex },
    uSize: { value: new THREE.Vector3(L, H, W) },
    uOpacity: { value: 0.55 },
  };
  const volMat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: volUniforms,
    vertexShader: `
      out vec3 vPos; out vec3 vOrigin;
      void main() {
        vPos = position;
        vOrigin = (inverse(modelMatrix) * vec4(cameraPosition, 1.0)).xyz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      precision highp float; precision highp sampler3D;
      in vec3 vPos; in vec3 vOrigin; out vec4 fragColor;
      uniform sampler3D uField, uPhase; uniform sampler2D uLut;
      uniform vec3 uSize; uniform float uOpacity;
      void main() {
        vec3 dir = normalize(vPos - vOrigin);
        vec3 invD = 1.0 / (dir + vec3(1e-7));
        vec3 hs = uSize * 0.5;
        vec3 a = (-hs - vOrigin) * invD, b = (hs - vOrigin) * invD;
        vec3 lo = min(a, b), hi = max(a, b);
        float enter = max(0.0, max(lo.x, max(lo.y, lo.z)));
        float leave = min(hi.x, min(hi.y, hi.z));
        if (enter >= leave) discard;
        vec4 acc = vec4(0.0);
        float d = enter + 0.05;
        for (int s = 0; s < 120; s++) {
          if (d >= leave || acc.a >= 0.88) break;
          float ds = min(0.55, leave - d);
          vec3 uv = (vOrigin + dir * (d + 0.5 * ds)) / uSize + 0.5;
          float ph = texture(uPhase, uv).r * 255.0;
          if (ph < 1.5) {
            float v = texture(uField, uv).r;
            if (v > 0.04) {
              vec3 rgb = texture(uLut, vec2(v, 0.5)).rgb;
              float dens = (0.015 + 0.13 * pow(v, 1.5)) * uOpacity;
              float al = 1.0 - pow(1.0 - dens, ds);
              acc.rgb += (1.0 - acc.a) * al * rgb;
              acc.a += (1.0 - acc.a) * al;
            }
          }
          d += ds;
        }
        if (acc.a < 0.005) discard;
        fragColor = vec4(acc.rgb / max(acc.a, 1e-4), acc.a);
      }
    `,
    side: THREE.BackSide,
    transparent: true,
    depthWrite: false,
  });
  const volMesh = new THREE.Mesh(new THREE.BoxGeometry(L, H, W), volMat);
  volMesh.renderOrder = 5;
  volMesh.visible = false;
  root.add(volMesh);

  // Interactive Slice Plane inside CL
  const sliceTex = new THREE.DataTexture(new Uint8Array(L * W * 4), L, W, THREE.RGBAFormat);
  sliceTex.minFilter = sliceTex.magFilter = THREE.LinearFilter;
  sliceTex.colorSpace = THREE.SRGBColorSpace;
  const sliceMat = new THREE.MeshBasicMaterial({ map: sliceTex, side: THREE.DoubleSide, transparent: true, opacity: 0.92 });
  const sliceMesh = new THREE.Mesh(new THREE.PlaneGeometry(L, W), sliceMat);
  sliceMesh.rotation.x = -Math.PI / 2;
  sliceMesh.renderOrder = 6;
  sliceMesh.visible = false;
  root.add(sliceMesh);

  // Restrained warm-amber Butler-Volmer reaction hotspots
  const glowCanvas = document.createElement('canvas');
  glowCanvas.width = 64; glowCanvas.height = 64;
  const gctx = glowCanvas.getContext('2d');
  const grad = gctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  grad.addColorStop(0, 'rgba(255,248,210,1)');
  grad.addColorStop(0.35, 'rgba(245,158,11,0.72)');
  grad.addColorStop(1, 'rgba(0,0,0,0)');
  gctx.fillStyle = grad; gctx.fillRect(0, 0, 64, 64);
  const glowTex = new THREE.CanvasTexture(glowCanvas);
  glowTex.colorSpace = THREE.SRGBColorSpace;

  const MAX_HS = 2400;
  const hsPos = new Float32Array(MAX_HS * 3);
  const hsCol = new Float32Array(MAX_HS * 3);
  const hsData = new Float32Array(MAX_HS * 4);
  let hsCount = 0;
  const hsGeo = new THREE.BufferGeometry();
  hsGeo.setAttribute('position', new THREE.BufferAttribute(hsPos, 3));
  hsGeo.setAttribute('color', new THREE.BufferAttribute(hsCol, 3));
  hsGeo.setDrawRange(0, 0);
  const hsMat = new THREE.PointsMaterial({
    size: 2.0,
    map: glowTex,
    vertexColors: true,
    transparent: true,
    opacity: 0.85,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    sizeAttenuation: true,
  });
  const hsPoints = new THREE.Points(hsGeo, hsMat);
  hsPoints.renderOrder = 8;
  root.add(hsPoints);

  let sliceEnabled = false;
  let sliceAxis = 'y';
  let sliceIndex = Math.floor(H / 2);
  let showHotspots = true;
  let lastSnap = null;

  function getFieldBytes(snap) {
    if (!snap) return null;
    if (currentField === 'phiM') return snap.clPhiM;
    if (currentField === 'phiS') return snap.clPhiS;
    if (currentField === 'eta') return snap.clEta;
    if (currentField === 'rxn') return snap.clRxn;
    return snap.clO2;
  }

  function paintSlice(snap) {
    if (!sliceEnabled || !snap) return;
    const bytes = getFieldBytes(snap);
    const cmap = FIELD_META[currentField === 'geo' ? 'o2' : currentField]?.cmap || 'o2';
    const dimV = sliceAxis === 'y' ? W : H;
    const rgba = new Uint8Array(L * dimV * 4);
    for (let v = 0; v < dimV; v += 1) {
      for (let x = 0; x < L; x += 1) {
        const y = sliceAxis === 'y' ? sliceIndex : v;
        const z = sliceAxis === 'y' ? (W - 1 - v) : sliceIndex;
        const i = x + L * (y + H * z);
        const p = cl.phase[i];
        const o = 4 * (x + L * v);
        if (p === CL_PHASE.CARBON && currentField !== 'phiS') {
          rgba[o] = 40; rgba[o + 1] = 46; rgba[o + 2] = 56; rgba[o + 3] = 225;
        } else if (p === CL_PHASE.PT && currentField !== 'phiS') {
          rgba[o] = 240; rgba[o + 1] = 178; rgba[o + 2] = 42; rgba[o + 3] = 240;
        } else if (p === CL_PHASE.WALL) {
          rgba[o] = 20; rgba[o + 1] = 25; rgba[o + 2] = 35; rgba[o + 3] = 200;
        } else {
          const val = bytes[i] / 255;
          const [r, g, b] = sampleColormap(cmap, val);
          rgba[o] = Math.round(r); rgba[o + 1] = Math.round(g); rgba[o + 2] = Math.round(b);
          rgba[o + 3] = 235;
        }
      }
    }
    if (sliceTex.image.width !== L || sliceTex.image.height !== dimV) sliceTex.dispose();
    sliceTex.image = { data: rgba, width: L, height: dimV };
    sliceTex.needsUpdate = true;

    const targetH = sliceAxis === 'y' ? W : H;
    if (sliceMesh.geometry.parameters.height !== targetH) {
      sliceMesh.geometry.dispose();
      sliceMesh.geometry = new THREE.PlaneGeometry(L, targetH);
    }
    if (sliceAxis === 'y') {
      sliceMesh.rotation.set(-Math.PI / 2, 0, 0);
      sliceMesh.position.set(0, sliceIndex + 0.5 - halfH, 0);
    } else {
      sliceMesh.rotation.set(0, 0, 0);
      sliceMesh.position.set(0, 0, sliceIndex + 0.5 - halfW);
    }
  }

  function updateSnapshot(snap) {
    lastSnap = snap;
    if (!snap) return;
    if (currentField !== 'geo') {
      const bytes = getFieldBytes(snap);
      if (bytes) {
        volTex.image.data.set(bytes);
        volTex.needsUpdate = true;
      }
    }
    paintSlice(snap);
    hsCount = Math.min(MAX_HS, snap.hotspotCount || 0);
    if (hsCount > 0 && snap.hotspots) hsData.set(snap.hotspots.subarray(0, hsCount * 4));
    hsGeo.setDrawRange(0, hsCount);
  }

  function animate(elapsedSec) {
    hsPoints.visible = root.visible && showHotspots && hsCount > 0 && (currentField === 'rxn' || currentField === 'geo' || currentField === 'o2');
    if (!hsPoints.visible) return;
    const boost = currentField === 'rxn' ? 1.15 : 0.65;
    for (let i = 0; i < hsCount; i += 1) {
      const x = hsData[i * 4];
      const y = hsData[i * 4 + 1];
      const z = hsData[i * 4 + 2];
      const inten = hsData[i * 4 + 3];
      const pulse = 0.72 + 0.28 * Math.sin(elapsedSec * 4.2 + x * 0.4 + y * 0.7 + z * 0.5);
      const g = Math.min(1, inten * pulse * boost);
      hsPos[i * 3] = x + 0.5 - halfL;
      hsPos[i * 3 + 1] = y + 0.5 - halfH;
      hsPos[i * 3 + 2] = z + 0.5 - halfW;
      hsCol[i * 3] = 1.0 * g;
      hsCol[i * 3 + 1] = (0.48 + 0.44 * inten) * g;
      hsCol[i * 3 + 2] = 0.14 * g;
    }
    hsGeo.attributes.position.needsUpdate = true;
    hsGeo.attributes.color.needsUpdate = true;
  }

  function setOptions(opts = {}) {
    if (opts.field !== undefined) {
      currentField = opts.field;
      const showVol = currentField !== 'geo' && currentField !== 'vel';
      volMesh.visible = showVol;
      if (showVol) {
        const cmap = FIELD_META[currentField]?.cmap || 'o2';
        lutTex.image.data.set(buildLutBytes(cmap));
        lutTex.needsUpdate = true;
      }
    }
    if (opts.sliceEnabled !== undefined) {
      sliceEnabled = !!opts.sliceEnabled;
      sliceMesh.visible = sliceEnabled;
    }
    if (opts.sliceAxis) sliceAxis = opts.sliceAxis;
    if (opts.sliceIndex !== undefined) sliceIndex = opts.sliceIndex;
    if (opts.ionomerOpacity !== undefined) {
      ionMat.opacity = opts.ionomerOpacity;
      ionMesh.visible = opts.ionomerOpacity > 0.02;
    }
    if (opts.showHotspots !== undefined) showHotspots = !!opts.showHotspots;
    if (opts.clBuild !== undefined) {
      const p = Math.max(0, Math.min(1, opts.clBuild));
      carbonMesh.count = Math.round(spheres.length * Math.min(1, p / 0.50));
      ptMesh.count = Math.round(ptSites.length * Math.max(0, Math.min(1, (p - 0.50) / 0.25)));
      ionMesh.visible = p > 0.75 && ionMat.opacity > 0.02;
    }
    if (lastSnap) updateSnapshot(lastSnap);
  }

  const clipPlanes = [];
  const yClip = new THREE.Plane(new THREE.Vector3(0, -1, 0), halfH * scale + 2);
  const zClip = new THREE.Plane(new THREE.Vector3(0, 0, -1), halfW * scale + 2);
  function setCutaway({ yFrac = 1, zFrac = 1 } = {}) {
    clipPlanes.length = 0;
    if (yFrac < 0.995) { yClip.constant = (-halfH + yFrac * H) * scale; clipPlanes.push(yClip); }
    if (zFrac < 0.995) { zClip.constant = (-halfW + zFrac * W) * scale; clipPlanes.push(zClip); }
    for (const m of allClipMats) { m.clippingPlanes = clipPlanes; m.needsUpdate = true; }
  }

  function setMicroDimmed(dimmed) {
    carbonMat.transparent = dimmed;
    carbonMat.opacity = dimmed ? 0.14 : 1.0;
    carbonMat.depthWrite = !dimmed;
    carbonMat.needsUpdate = true;
    ptMat.transparent = dimmed;
    ptMat.opacity = dimmed ? 0.25 : 1.0;
    ptMat.needsUpdate = true;
    ionMesh.visible = !dimmed && ionMat.opacity > 0.02;
    volMesh.visible = !dimmed && currentField !== 'geo' && currentField !== 'vel';
    sliceMesh.visible = !dimmed && sliceEnabled;
    if (dimmed) hsPoints.visible = false;
  }

  function voxelToWorld(x, y, z) {
    return new THREE.Vector3((x + 0.5 - halfL) * scale, (y + 0.5 - halfH) * scale, (z + 0.5 - halfW) * scale);
  }

  function setVisible(v) { root.visible = !!v; }

  function dispose() {
    studio.scene.remove(root);
    lutTex.dispose();
    volTex.dispose();
    phTex.dispose();
    sliceTex.dispose();
    glowTex.dispose();
    root.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) {
        if (Array.isArray(o.material)) o.material.forEach((m) => m.dispose());
        else o.material.dispose();
      }
    });
  }

  return {
    root,
    scale,
    updateSnapshot,
    animate,
    setOptions,
    setCutaway,
    setMicroDimmed,
    voxelToWorld,
    setVisible,
    dispose,
  };
}
