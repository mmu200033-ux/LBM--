import * as THREE from 'three';
import { CL_PHASE } from '../engine/phases.js';

/**
 * High-realism PBR 3D builders for the 5-layer PEMFC electrode stack:
 *   1. Flow Channel + Machined Metallic Bipolar Plate Ribs
 *   2. GDL Smooth Cylindrical Carbon Fibers (from gdl（xin）.c exact segments)
 *   3. MPL Carbon-Black Agglomerate Spheres (from MPL重构.cu)
 *   4. CL 4-Phase Microstructure:
 *      - Smooth Carbon Support Spheres
 *      - Gleaming Metallic Gold Pt Nanoparticles
 *      - Translucent Glassy/Gel Ionomer Thin Film
 *   5. Translucent Frosted Nafion PEM Membrane
 *
 * Supports smooth Exploded View separation, per-layer visibility toggles,
 * 3-axis cutaway clipping planes, and interactive CL build-stage reveal.
 */
export function createLayerMeshes(studio, structure) {
  const { dims, H, W, gdl, mpl, cl } = structure;
  const { LxCh, LxGdl, LxMpl, LxCl, LxPem, ribHeight, Ltotal } = dims;

  const root = new THREE.Group();
  studio.scene.add(root);

  const halfTotal = Ltotal / 2;
  const halfH = H / 2;
  const halfW = W / 2;

  // Base x origins of each layer in world space (centered around x = 0)
  const baseOffsets = {
    channel: -halfTotal,
    gdl: -halfTotal + LxCh,
    mpl: -halfTotal + LxCh + LxGdl,
    cl: -halfTotal + LxCh + LxGdl + LxMpl,
    pem: -halfTotal + LxCh + LxGdl + LxMpl + LxCl,
  };

  // Dedicated group for each functional layer (allows clean exploded-view translation!)
  const groups = {
    channel: new THREE.Group(),
    gdl: new THREE.Group(),
    mpl: new THREE.Group(),
    cl: new THREE.Group(),
    pem: new THREE.Group(),
  };
  for (const key of Object.keys(groups)) {
    root.add(groups[key]);
  }

  // Shared clipping planes controlled by cutaway sliders
  const clipPlanes = [];
  const allMaterials = [];
  const registerMat = (mat) => {
    allMaterials.push(mat);
    return mat;
  };

  // =========================================================================
  // 1. FLOW CHANNEL + BIPOLAR PLATE RIBS
  // =========================================================================
  const ribMat = registerMat(new THREE.MeshStandardMaterial({
    color: 0x334155,
    metalness: 0.65,
    roughness: 0.34,
  }));
  const ribEdgeMat = registerMat(new THREE.LineBasicMaterial({
    color: 0x64748b,
    transparent: true,
    opacity: 0.45,
  }));

  function addRibBox(sx, sy, sz, px, py, pz) {
    const geo = new THREE.BoxGeometry(sx, sy, sz);
    const mesh = new THREE.Mesh(geo, ribMat);
    mesh.position.set(px, py, pz);
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo), ribEdgeMat);
    mesh.add(edges);
    groups.channel.add(mesh);
  }

  // Back plate (x: 0..1)
  addRibBox(1.2, H, W, 0.6, 0, 0);
  // Bottom rib (y: 0..ribHeight)
  addRibBox(LxCh - 1, ribHeight, W, 1 + (LxCh - 1) / 2, -halfH + ribHeight / 2, 0);
  // Top rib (y: H-ribHeight..H)
  addRibBox(LxCh - 1, ribHeight, W, 1 + (LxCh - 1) / 2, halfH - ribHeight / 2, 0);

  // Subtle translucent glass frame outlining the open flow channel
  const chHeight = H - 2 * ribHeight;
  const chGlassGeo = new THREE.BoxGeometry(LxCh - 1.1, chHeight - 0.1, W);
  const chFrame = new THREE.LineSegments(
    new THREE.EdgesGeometry(chGlassGeo),
    registerMat(new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.35 })),
  );
  chFrame.position.set(1 + (LxCh - 1) / 2, 0, 0);
  groups.channel.add(chFrame);

  // Subtle glowing inlet ring at z = -halfW
  const inletRing = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.PlaneGeometry(LxCh - 1.2, chHeight - 0.2)),
    registerMat(new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.85 })),
  );
  inletRing.position.set(1 + (LxCh - 1) / 2, 0, -halfW - 0.05);
  groups.channel.add(inletRing);

  // =========================================================================
  // 2. GDL — REAL SMOOTH 3D CYLINDRICAL CARBON FIBERS (gdl（xin）.c)
  // =========================================================================
  const fiberGeo = new THREE.CylinderGeometry(1, 1, 1, 12, 1, false);
  const fiberMat = registerMat(new THREE.MeshStandardMaterial({
    color: 0x5c6878,
    metalness: 0.38,
    roughness: 0.44,
  }));
  const fiberMesh = new THREE.InstancedMesh(fiberGeo, fiberMat, Math.max(1, gdl.fibers.length));
  const upVec = new THREE.Vector3(0, 1, 0);
  const pA = new THREE.Vector3();
  const pB = new THREE.Vector3();
  const dirVec = new THREE.Vector3();
  const midVec = new THREE.Vector3();
  const quat = new THREE.Quaternion();
  const scaleVec = new THREE.Vector3();
  const mat4 = new THREE.Matrix4();
  const col = new THREE.Color();

  gdl.fibers.forEach((f, i) => {
    pA.set(f.x0, f.y0 - halfH, f.z0 - halfW);
    pB.set(f.x1, f.y1 - halfH, f.z1 - halfW);
    dirVec.subVectors(pB, pA);
    const len = Math.max(0.1, dirVec.length());
    midVec.addVectors(pA, pB).multiplyScalar(0.5);
    quat.setFromUnitVectors(upVec, dirVec.clone().normalize());
    scaleVec.set(f.radius, len, f.radius);
    mat4.compose(midVec, quat, scaleVec);
    fiberMesh.setMatrixAt(i, mat4);
    // Subtle graphite shade variation per fiber for visual depth
    const shade = 0.72 + 0.28 * ((i * 19) % 11) / 10;
    col.setRGB(0.36 * shade, 0.42 * shade, 0.49 * shade);
    fiberMesh.setColorAt(i, col);
  });
  fiberMesh.instanceMatrix.needsUpdate = true;
  if (fiberMesh.instanceColor) fiberMesh.instanceColor.needsUpdate = true;
  groups.gdl.add(fiberMesh);

  // Clean bounding wireframe for GDL
  const gdlBox = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(LxGdl, H, W)),
    registerMat(new THREE.LineBasicMaterial({ color: 0x475569, transparent: true, opacity: 0.25 })),
  );
  gdlBox.position.set(LxGdl / 2, 0, 0);
  groups.gdl.add(gdlBox);

  // =========================================================================
  // 3. MPL — FINE HYDROPHOBIC CARBON-BLACK CLUSTERS (MPL重构.cu)
  // =========================================================================
  const mplSphereGeo = new THREE.SphereGeometry(1, 12, 10);
  const mplMat = registerMat(new THREE.MeshStandardMaterial({
    color: 0x3b4454,
    metalness: 0.16,
    roughness: 0.78,
  }));
  const mplMesh = new THREE.InstancedMesh(mplSphereGeo, mplMat, Math.max(1, mpl.spheres.length));
  mpl.spheres.forEach((s, i) => {
    mat4.compose(
      midVec.set(s.x + 0.5, s.y - halfH + 0.5, s.z - halfW + 0.5),
      quat.identity(),
      scaleVec.setScalar(s.r),
    );
    mplMesh.setMatrixAt(i, mat4);
    const shade = 0.75 + 0.25 * ((i * 13) % 9) / 8;
    col.setRGB(0.24 * shade, 0.28 * shade, 0.34 * shade);
    mplMesh.setColorAt(i, col);
  });
  mplMesh.instanceMatrix.needsUpdate = true;
  if (mplMesh.instanceColor) mplMesh.instanceColor.needsUpdate = true;
  groups.mpl.add(mplMesh);

  const mplBox = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(LxMpl, H, W)),
    registerMat(new THREE.LineBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.28 })),
  );
  mplBox.position.set(LxMpl / 2, 0, 0);
  groups.mpl.add(mplBox);

  // =========================================================================
  // 4. CL — 4-PHASE CATALYST LAYER (Carbon spheres + Metallic Pt + Glassy Ionomer)
  // =========================================================================
  // 4a. Carbon Support Spheres (smooth spheres from real carbon.c cluster centers!)
  const clCarbonGeo = new THREE.SphereGeometry(1, 16, 12);
  const clCarbonMat = registerMat(new THREE.MeshStandardMaterial({
    color: 0x475569,
    metalness: 0.22,
    roughness: 0.62,
  }));
  const clCarbonMesh = new THREE.InstancedMesh(clCarbonGeo, clCarbonMat, Math.max(1, cl.spheres.length));
  cl.spheres.forEach((s, i) => {
    mat4.compose(
      midVec.set(s.x + 0.5, s.y - halfH + 0.5, s.z - halfW + 0.5),
      quat.identity(),
      scaleVec.setScalar(s.r * 0.94),
    );
    clCarbonMesh.setMatrixAt(i, mat4);
    const shade = 0.76 + 0.24 * ((i * 7) % 10) / 9;
    col.setRGB(0.27 * shade, 0.32 * shade, 0.38 * shade);
    clCarbonMesh.setColorAt(i, col);
  });
  clCarbonMesh.instanceMatrix.needsUpdate = true;
  if (clCarbonMesh.instanceColor) clCarbonMesh.instanceColor.needsUpdate = true;
  groups.cl.add(clCarbonMesh);

  // 4b. Pt Nanoparticles (gleaming metallic gold spheres at exact Pt sites!)
  const ptGeo = new THREE.SphereGeometry(0.62, 12, 10);
  const ptMat = registerMat(new THREE.MeshStandardMaterial({
    color: 0xfbbf24,
    emissive: 0x92400e,
    emissiveIntensity: 0.32,
    metalness: 0.92,
    roughness: 0.16,
  }));
  const ptList = cl.ptSites || [];
  const clPtMesh = new THREE.InstancedMesh(ptGeo, ptMat, Math.max(1, ptList.length));
  ptList.forEach((p, i) => {
    mat4.makeTranslation(p.x + 0.5, p.y - halfH + 0.5, p.z - halfW + 0.5);
    clPtMesh.setMatrixAt(i, mat4);
  });
  clPtMesh.instanceMatrix.needsUpdate = true;
  groups.cl.add(clPtMesh);

  // 4c. Ionomer Thin Film (translucent glassy cyan spheres wrapping Carbon & Pt!)
  const ionVoxels = [];
  const clN = cl.L * H * W;
  for (let i = 0; i < clN; i += 1) {
    if (cl.phase[i] === CL_PHASE.IONOMER) {
      const x = i % cl.L;
      const yz = (i - x) / cl.L;
      const y = yz % H;
      const z = Math.floor(yz / H);
      ionVoxels.push({ i, x, y, z, order: cl.order[i] });
    }
  }
  ionVoxels.sort((a, b) => a.order - b.order);

  const ionGeo = new THREE.SphereGeometry(0.68, 10, 8);
  const ionMat = registerMat(new THREE.MeshPhysicalMaterial({
    color: 0x38bdf8,
    emissive: 0x0369a1,
    emissiveIntensity: 0.15,
    metalness: 0.05,
    roughness: 0.18,
    clearcoat: 0.85,
    clearcoatRoughness: 0.15,
    transparent: true,
    opacity: 0.28,
    depthWrite: false,
  }));
  const clIonMesh = new THREE.InstancedMesh(ionGeo, ionMat, Math.max(1, ionVoxels.length));
  ionVoxels.forEach((v, idx) => {
    mat4.makeTranslation(v.x + 0.5, v.y - halfH + 0.5, v.z - halfW + 0.5);
    clIonMesh.setMatrixAt(idx, mat4);
  });
  clIonMesh.instanceMatrix.needsUpdate = true;
  clIonMesh.renderOrder = 3;
  groups.cl.add(clIonMesh);

  const clBox = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(LxCl, H, W)),
    registerMat(new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.34 })),
  );
  clBox.position.set(LxCl / 2, 0, 0);
  groups.cl.add(clBox);

  // =========================================================================
  // 5. PEM — TRANSLUCENT NAFION PROTON EXCHANGE MEMBRANE
  // =========================================================================
  const pemGeo = new THREE.BoxGeometry(LxPem, H, W);
  const pemMat = registerMat(new THREE.MeshPhysicalMaterial({
    color: 0x0ea5e9,
    emissive: 0x0c4a6e,
    emissiveIntensity: 0.22,
    metalness: 0.05,
    roughness: 0.22,
    transparent: true,
    opacity: 0.32,
    depthWrite: false,
  }));
  const pemMesh = new THREE.Mesh(pemGeo, pemMat);
  pemMesh.position.set(LxPem / 2, 0, 0);
  const pemEdges = new THREE.LineSegments(
    new THREE.EdgesGeometry(pemGeo),
    registerMat(new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.55 })),
  );
  pemMesh.add(pemEdges);
  groups.pem.add(pemMesh);

  // =========================================================================
  // EXPLODED VIEW & LAYER TRANSFORMS
  // =========================================================================
  let explodeFactor = 0; // 0 = assembled, 1 = fully exploded
  const explodeGaps = 14; // max world units between adjacent layers
  const currentOffsets = { ...baseOffsets };

  function setExplode(factor) {
    explodeFactor = Math.max(0, Math.min(1, factor));
    const g = explodeFactor * explodeGaps;
    // Center the exploded stack symmetrically around x = 0
    const shift = -2 * g;
    currentOffsets.channel = baseOffsets.channel + shift;
    currentOffsets.gdl = baseOffsets.gdl + shift + g;
    currentOffsets.mpl = baseOffsets.mpl + shift + 2 * g;
    currentOffsets.cl = baseOffsets.cl + shift + 3 * g;
    currentOffsets.pem = baseOffsets.pem + shift + 4 * g;

    groups.channel.position.x = currentOffsets.channel;
    groups.gdl.position.x = currentOffsets.gdl;
    groups.mpl.position.x = currentOffsets.mpl;
    groups.cl.position.x = currentOffsets.cl;
    groups.pem.position.x = currentOffsets.pem;
  }

  // Interactive CL microstructure build stage reveal (0..1)
  function setCLBuildProgress(progress) {
    const p = Math.max(0, Math.min(1, progress));
    // 0.00-0.45 Carbon spheres, 0.45-0.70 Pt deposition, 0.70-1.00 Ionomer film
    const cFrac = Math.min(1, p / 0.45);
    const ptFrac = Math.max(0, Math.min(1, (p - 0.45) / 0.25));
    const iFrac = Math.max(0, Math.min(1, (p - 0.70) / 0.30));
    clCarbonMesh.count = Math.round(cl.spheres.length * cFrac);
    clPtMesh.count = Math.round(ptList.length * ptFrac);
    clIonMesh.count = Math.round(ionVoxels.length * iFrac);
  }

  // 3-Axis Cutaway Clipping (reveals internal cross-section cleanly!)
  const yClipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), halfH + 1);
  const zClipPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), halfW + 1);
  function setCutaway({ yFrac = 1, zFrac = 1 } = {}) {
    clipPlanes.length = 0;
    if (yFrac < 0.995) {
      yClipPlane.constant = -halfH + yFrac * H;
      clipPlanes.push(yClipPlane);
    }
    if (zFrac < 0.995) {
      zClipPlane.constant = -halfW + zFrac * W;
      clipPlanes.push(zClipPlane);
    }
    for (const mat of allMaterials) {
      mat.clippingPlanes = clipPlanes;
      mat.needsUpdate = true;
    }
  }

  function setVisibility(vis = {}) {
    if (vis.channel !== undefined) groups.channel.visible = vis.channel;
    if (vis.gdl !== undefined) groups.gdl.visible = vis.gdl;
    if (vis.mpl !== undefined) groups.mpl.visible = vis.mpl;
    if (vis.clCarbon !== undefined) clCarbonMesh.visible = vis.clCarbon;
    if (vis.clPt !== undefined) clPtMesh.visible = vis.clPt;
    if (vis.clIonomer !== undefined) clIonMesh.visible = vis.clIonomer;
    if (vis.pem !== undefined) groups.pem.visible = vis.pem;
  }

  function setMicroFocusMode(active) {
    // Dim & hide non-CL layers cleanly when inspecting the 5x5x5 micro LBM block
    groups.channel.visible = !active;
    groups.gdl.visible = !active;
    groups.mpl.visible = !active;
    groups.pem.visible = !active;
    clCarbonMat.opacity = active ? 0.14 : 1.0;
    clCarbonMat.transparent = active;
    clCarbonMat.depthWrite = !active;
    clCarbonMat.needsUpdate = true;
    ionMat.opacity = active ? 0.08 : 0.28;
    ionMat.needsUpdate = true;
    ptMat.opacity = active ? 0.22 : 1.0;
    ptMat.transparent = active;
    ptMat.needsUpdate = true;
  }

  function getZoneCenterWorld(key) {
    const lens = { channel: LxCh, gdl: LxGdl, mpl: LxMpl, cl: LxCl, pem: LxPem };
    return new THREE.Vector3(currentOffsets[key] + lens[key] / 2, halfH + 3.2, 0);
  }

  function clVoxelToWorld(x, y, z) {
    return new THREE.Vector3(currentOffsets.cl + x + 0.5, y - halfH + 0.5, z - halfW + 0.5);
  }

  setExplode(0.18);
  setCLBuildProgress(1.0);

  function dispose() {
    studio.scene.remove(root);
    root.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
    });
  }

  return {
    root,
    groups,
    currentOffsets,
    setExplode,
    setCLBuildProgress,
    setCutaway,
    setVisibility,
    setMicroFocusMode,
    getZoneCenterWorld,
    clVoxelToWorld,
    dispose,
  };
}
