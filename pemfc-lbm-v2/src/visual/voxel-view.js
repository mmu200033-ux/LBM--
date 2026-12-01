import * as THREE from 'three';
import { createStudio } from './studio.js';
import { createMicroBlockView } from './micro-block.js';
import { createBoundarySlabs3D, disposeBoundarySlabs3D, mountCadCallouts } from './boundary-pins.js';
import { PHASE_STYLES, CL_PHASE, OVERVIEW_PHASE } from '../engine/phases.js';

// 6 cube faces: normal, 4 corners (CCW outward), tangent axes for baked corner AO, directional shade
const FACES = [
  {
    n: [1, 0, 0], shade: 0.96, u: [0, 1, 0], v: [0, 0, 1],
    verts: [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]],
    aoSign: [[-1, -1], [1, -1], [1, 1], [-1, 1]],
  },
  {
    n: [-1, 0, 0], shade: 0.90, u: [0, 1, 0], v: [0, 0, 1],
    verts: [[0, 0, 1], [0, 1, 1], [0, 1, 0], [0, 0, 0]],
    aoSign: [[-1, 1], [1, 1], [1, -1], [-1, -1]],
  },
  {
    n: [0, 1, 0], shade: 1.04, u: [1, 0, 0], v: [0, 0, 1],
    verts: [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]],
    aoSign: [[-1, -1], [-1, 1], [1, 1], [1, -1]],
  },
  {
    n: [0, -1, 0], shade: 0.80, u: [1, 0, 0], v: [0, 0, 1],
    verts: [[0, 0, 1], [0, 0, 0], [1, 0, 0], [1, 0, 1]],
    aoSign: [[-1, 1], [-1, -1], [1, -1], [1, 1]],
  },
  {
    n: [0, 0, 1], shade: 0.98, u: [1, 0, 0], v: [0, 1, 0],
    verts: [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    aoSign: [[-1, -1], [1, -1], [1, 1], [-1, 1]],
  },
  {
    n: [0, 0, -1], shade: 0.88, u: [1, 0, 0], v: [0, 1, 0],
    verts: [[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]],
    aoSign: [[1, -1], [-1, -1], [-1, 1], [1, 1]],
  },
];

// Teal colormap for CL tau visualization stage
function tauToRGB(tauVal) {
  const t = Math.max(0, Math.min(1, (tauVal - 0.5) / 1.3));
  // Soft pale teal -> rich deep scientific teal (#0F766E)
  return [
    (218 + (15 - 218) * t) / 255,
    (242 + (118 - 242) * t) / 255,
    (238 + (110 - 238) * t) / 255,
  ];
}

/**
 * High-performance Culled-Face Discrete Voxel Renderer (Section 01):
 *  - Renders pure discrete LBM voxel blocks with baked vertex Ambient Occlusion (AO)
 *    and subtle face shading so fine grids (up to 2.27M voxels) stay sharp at 60 FPS.
 *  - Buckets emitted quads by voxel creation `order` so Build Animation (`构建`)
 *    scrubs via instant `setDrawRange` with zero geometry rebuild!
 *  - Supports 3-axis cutaway clipping (X, Y, Z) and O(1) raycast voxel picking.
 */
export function createVoxelView(canvas, overlayEl) {
  const studio = createStudio(canvas, overlayEl);
  const { scene, camera } = studio;

  const modelRoot = new THREE.Group();
  scene.add(modelRoot);
  const microBlock = createMicroBlockView(scene);
  let viewMode = 'build'; // 'build' | 'step'

  // Wireframe bounding box + cutaway frame + selected voxel marker
  const boxMat = new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.55 });
  const clipFrameMat = new THREE.LineDashedMaterial({ color: 0x0f766e, dashSize: 2.0, gapSize: 1.2 });
  const selMat = new THREE.LineBasicMaterial({ color: 0xd97706, depthTest: false });

  let domainBox = null;
  let clipFrame = null;
  let labelsGroup = null;
  const selBox = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(1.08, 1.08, 1.08)), selMat);
  selBox.renderOrder = 20;
  selBox.visible = false;
  scene.add(selBox);

  // 6 clipping planes for X/Y/Z cutaway box
  const clipPlanes = [
    new THREE.Plane(new THREE.Vector3(1, 0, 0), 1e6),
    new THREE.Plane(new THREE.Vector3(-1, 0, 0), 1e6),
    new THREE.Plane(new THREE.Vector3(0, 1, 0), 1e6),
    new THREE.Plane(new THREE.Vector3(0, -1, 0), 1e6),
    new THREE.Plane(new THREE.Vector3(0, 0, 1), 1e6),
    new THREE.Plane(new THREE.Vector3(0, 0, -1), 1e6),
  ];

  const opaqueMat = new THREE.MeshLambertMaterial({
    vertexColors: true,
    clippingPlanes: clipPlanes,
  });
  const translucentMat = new THREE.MeshLambertMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.44,
    depthWrite: false,
    clippingPlanes: clipPlanes,
  });
  const tauPointMat = new THREE.PointsMaterial({
    size: 1.35,
    sizeAttenuation: true,
    vertexColors: true,
    transparent: true,
    opacity: 0.72,
    clippingPlanes: clipPlanes,
  });

  let structure = null;
  let opaqueMesh = null;
  let translucentMesh = null;
  let tauPoints = null;
  let opaqueOrderThresholds = null;
  let transOrderThresholds = null;
  let hiddenPhases = new Set();
  let clipState = { x0: 0, x1: 1, y0: 0, y1: 1, z0: 0, z1: 1 };
  let pickCallback = null;
  let stats = { totalVoxels: 0, opaqueQuads: 0, transQuads: 0 };

  function clearCurrentMeshes() {
    if (labelsGroup) {
      modelRoot.remove(labelsGroup);
      disposeBoundarySlabs3D(labelsGroup);
      labelsGroup = null;
    }
    while (modelRoot.children.length) {
      const child = modelRoot.children[0];
      modelRoot.remove(child);
      if (child.geometry) child.geometry.dispose();
    }
    opaqueMesh = null;
    translucentMesh = null;
    tauPoints = null;
    domainBox = null;
    clipFrame = null;
    opaqueOrderThresholds = null;
    transOrderThresholds = null;
  }

  /**
   * Build culled-face BufferGeometries bucketed by creation `order` (for instant 60 FPS build reveal).
   */
  function buildVoxelMeshes(struct) {
    clearCurrentMeshes();
    const { L, H, W, phase, order, modelId } = struct;
    const styles = PHASE_STYLES[modelId];
    const halfL = L / 2;
    const halfH = H / 2;
    const halfW = W / 2;
    const idx = (x, y, z) => x + L * (y + H * z);

    // Precompute phase lookup arrays for blazing-fast inner loop
    const maxCode = 8;
    const isSolidArr = new Uint8Array(maxCode);
    const isTransArr = new Uint8Array(maxCode);
    const rgbR = new Float32Array(maxCode);
    const rgbG = new Float32Array(maxCode);
    const rgbB = new Float32Array(maxCode);
    const tmpC = new THREE.Color();

    for (const [codeStr, meta] of Object.entries(styles)) {
      const c = Number(codeStr);
      if (hiddenPhases.has(c)) continue;
      if (meta.solid) {
        isSolidArr[c] = 1;
        if (meta.translucent) isTransArr[c] = 1;
        tmpC.setHex(meta.color);
        rgbR[c] = tmpC.r;
        rgbG[c] = tmpC.g;
        rgbB[c] = tmpC.b;
      }
    }

    // Determine max order for bucket-sorting quads (128 buckets => O(N) linear ordering!)
    let maxOrder = 1;
    for (let i = 0; i < phase.length; i += 1) {
      if (order[i] > maxOrder) maxOrder = order[i];
    }
    const BUCKETS = 128;
    const opqBuckets = Array.from({ length: BUCKETS }, () => []);
    const trnBuckets = Array.from({ length: BUCKETS }, () => []);

    const isOpaqueSolidAt = (x, y, z) => {
      if (x < 0 || x >= L || y < 0 || y >= H || z < 0 || z >= W) return false;
      const p = phase[idx(x, y, z)];
      return isSolidArr[p] === 1 && isTransArr[p] === 0;
    };

    // Pass 1: collect exposed faces into order buckets
    let opqQuadTotal = 0;
    let trnQuadTotal = 0;

    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        for (let x = 0; x < L; x += 1) {
          const i = idx(x, y, z);
          const p = phase[i];
          if (!isSolidArr[p]) continue;
          const trans = isTransArr[p] === 1;
          const ord = order[i] >= 0 ? order[i] : 0;
          const bIdx = Math.min(BUCKETS - 1, Math.floor((ord / (maxOrder + 1)) * BUCKETS));

          for (let f = 0; f < 6; f += 1) {
            const face = FACES[f];
            const nx = x + face.n[0];
            const ny = y + face.n[1];
            const nz = z + face.n[2];
            if (nx >= 0 && nx < L && ny >= 0 && ny < H && nz >= 0 && nz < W) {
              const np = phase[idx(nx, ny, nz)];
              if (isSolidArr[np]) {
                // Cull internal faces only between same phase (keeps stage reveals watertight & cuts ~70% triangles!)
                if (!trans && !isTransArr[np] && np === p) continue;
                if (trans && np === p) continue;
                // Don't draw translucent face buried directly against opaque solid
                if (trans && !isTransArr[np]) continue;
              }
            }
            if (trans) {
              trnBuckets[bIdx].push(x, y, z, f, p);
              trnQuadTotal += 1;
            } else {
              opqBuckets[bIdx].push(x, y, z, f, p);
              opqQuadTotal += 1;
            }
          }
        }
      }
    }

    function assembleBucketGeometry(buckets, quadCount) {
      const pos = new Float32Array(quadCount * 4 * 3);
      const norm = new Float32Array(quadCount * 4 * 3);
      const col = new Float32Array(quadCount * 4 * 3);
      const indices = new Uint32Array(quadCount * 6);
      const bucketEndIndex = new Uint32Array(BUCKETS);

      let qPtr = 0;
      for (let b = 0; b < BUCKETS; b += 1) {
        const arr = buckets[b];
        for (let m = 0; m < arr.length; m += 5) {
          const x = arr[m];
          const y = arr[m + 1];
          const z = arr[m + 2];
          const f = arr[m + 3];
          const p = arr[m + 4];
          const face = FACES[f];
          const rBase = rgbR[p] * face.shade;
          const gBase = rgbG[p] * face.shade;
          const bBase = rgbB[p] * face.shade;

          const nx = x + face.n[0];
          const ny = y + face.n[1];
          const nz = z + face.n[2];
          const ux = face.u[0]; const uy = face.u[1]; const uz = face.u[2];
          const vx = face.v[0]; const vy = face.v[1]; const vz = face.v[2];

          const vBase = qPtr * 4;
          for (let c = 0; c < 4; c += 1) {
            const cv = face.verts[c];
            const vi = (vBase + c) * 3;
            pos[vi] = x + cv[0] - halfL;
            pos[vi + 1] = y + cv[1] - halfH;
            pos[vi + 2] = z + cv[2] - halfW;
            norm[vi] = face.n[0];
            norm[vi + 1] = face.n[1];
            norm[vi + 2] = face.n[2];

            // Baked Voxel Corner Ambient Occlusion (gives pure discrete cubes crisp depth!)
            const su = face.aoSign[c][0];
            const sv = face.aoSign[c][1];
            const s1 = isOpaqueSolidAt(nx + su * ux, ny + su * uy, nz + su * uz) ? 1 : 0;
            const s2 = isOpaqueSolidAt(nx + sv * vx, ny + sv * vy, nz + sv * vz) ? 1 : 0;
            const cr = (s1 && s2) ? 1 : (isOpaqueSolidAt(nx + su * ux + sv * vx, ny + su * uy + sv * vy, nz + su * uz + sv * vz) ? 1 : 0);
            const occ = s1 + s2 + cr;
            const ao = 1.0 - 0.145 * occ;

            col[vi] = Math.min(1, rBase * ao);
            col[vi + 1] = Math.min(1, gBase * ao);
            col[vi + 2] = Math.min(1, bBase * ao);
          }

          const iBase = qPtr * 6;
          indices[iBase] = vBase;
          indices[iBase + 1] = vBase + 1;
          indices[iBase + 2] = vBase + 2;
          indices[iBase + 3] = vBase;
          indices[iBase + 4] = vBase + 2;
          indices[iBase + 5] = vBase + 3;
          qPtr += 1;
        }
        bucketEndIndex[b] = qPtr * 6;
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      geo.setAttribute('normal', new THREE.BufferAttribute(norm, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
      geo.setIndex(new THREE.BufferAttribute(indices, 1));
      return { geo, bucketEndIndex, maxOrder };
    }

    const opq = assembleBucketGeometry(opqBuckets, opqQuadTotal);
    opaqueMesh = new THREE.Mesh(opq.geo, opaqueMat);
    modelRoot.add(opaqueMesh);
    opaqueOrderThresholds = opq;

    if (trnQuadTotal > 0) {
      const trn = assembleBucketGeometry(trnBuckets, trnQuadTotal);
      translucentMesh = new THREE.Mesh(trn.geo, translucentMat);
      translucentMesh.renderOrder = 4;
      modelRoot.add(translucentMesh);
      transOrderThresholds = trn;
    }

    // Optional CL pore tau point cloud (revealed on final CL "孔径与弛豫 τ" stage)
    if (struct.previewTau) {
      const pCoords = [];
      const pCols = [];
      for (let z = 0; z < W; z += 1) {
        for (let y = 0; y < H; y += 1) {
          for (let x = struct.x0; x < struct.x1; x += 1) {
            const i = idx(x, y, z);
            if (phase[i] !== CL_PHASE.PORE) continue;
            pCoords.push(x + 0.5 - halfL, y + 0.5 - halfH, z + 0.5 - halfW);
            const rgb = tauToRGB(struct.previewTau[i]);
            pCols.push(rgb[0], rgb[1], rgb[2]);
          }
        }
      }
      const ptGeo = new THREE.BufferGeometry();
      ptGeo.setAttribute('position', new THREE.Float32BufferAttribute(pCoords, 3));
      ptGeo.setAttribute('color', new THREE.Float32BufferAttribute(pCols, 3));
      tauPoints = new THREE.Points(ptGeo, tauPointMat);
      tauPoints.visible = false;
      modelRoot.add(tauPoints);
    }

    // Domain bounding box + cutaway frame
    domainBox = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(L, H, W)), boxMat);
    modelRoot.add(domainBox);

    clipFrame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(L, H, W)), clipFrameMat);
    clipFrame.computeLineDistances();
    clipFrame.visible = false;
    modelRoot.add(clipFrame);

    stats = { totalVoxels: L * H * W, opaqueQuads: opqQuadTotal, transQuads: trnQuadTotal };
  }

  function applyClipping() {
    if (!structure) return;
    const { L, H, W } = structure;
    const halfL = L / 2;
    const halfH = H / 2;
    const halfW = W / 2;
    const x0 = clipState.x0 * L;
    const x1 = clipState.x1 * L;
    const y0 = clipState.y0 * H;
    const y1 = clipState.y1 * H;
    const z0 = clipState.z0 * W;
    const z1 = clipState.z1 * W;

    clipPlanes[0].constant = -(x0 - halfL) + 0.01;
    clipPlanes[1].constant = (x1 - halfL) + 0.01;
    clipPlanes[2].constant = -(y0 - halfH) + 0.01;
    clipPlanes[3].constant = (y1 - halfH) + 0.01;
    clipPlanes[4].constant = -(z0 - halfW) + 0.01;
    clipPlanes[5].constant = (z1 - halfW) + 0.01;

    const active = clipState.x0 > 0.005 || clipState.x1 < 0.995 ||
      clipState.y0 > 0.005 || clipState.y1 < 0.995 ||
      clipState.z0 > 0.005 || clipState.z1 < 0.995;
    if (clipFrame) {
      clipFrame.visible = active;
      if (active) {
        const sx = Math.max(1, x1 - x0);
        const sy = Math.max(1, y1 - y0);
        const sz = Math.max(1, z1 - z0);
        clipFrame.geometry.dispose();
        clipFrame.geometry = new THREE.EdgesGeometry(new THREE.BoxGeometry(sx, sy, sz));
        clipFrame.position.set((x0 + x1) / 2 - halfL, (y0 + y1) / 2 - halfH, (z0 + z1) / 2 - halfW);
        clipFrame.computeLineDistances();
      }
    }
  }

  function attachBoundaryVisuals() {
    if (!structure) return;
    if (labelsGroup) {
      modelRoot.remove(labelsGroup);
      disposeBoundarySlabs3D(labelsGroup);
      labelsGroup = null;
    }
    labelsGroup = createBoundarySlabs3D({
      modelId: structure.modelId,
      L: structure.L,
      H: structure.H,
      W: structure.W,
      isTwoPhase: false,
      inFieldView: false,
    });
    modelRoot.add(labelsGroup);
    mountCadCallouts(studio, overlayEl, {
      modelId: structure.modelId,
      L: structure.L,
      H: structure.H,
      W: structure.W,
      dx: structure.dx,
      isTwoPhase: false,
      xMpl0: structure.zones?.xMpl0 ?? null,
      visibleFn: () => viewMode === 'build',
    });
  }

  function setStructure(nextStruct, { resetCamera = true } = {}) {
    structure = nextStruct;
    hiddenPhases = new Set();
    clipState = { x0: 0, x1: 1, y0: 0, y1: 1, z0: 0, z1: 1 };
    buildVoxelMeshes(structure);
    applyClipping();
    attachBoundaryVisuals();
    if (resetCamera) studio.fit(structure.L, structure.H, structure.W, 'iso');
  }

  function setRevealOrder(thresholdOrder) {
    if (!opaqueMesh || !opaqueOrderThresholds) return;
    const BUCKETS = opaqueOrderThresholds.bucketEndIndex.length;
    const maxOrd = opaqueOrderThresholds.maxOrder;
    const applyTo = (mesh, meta) => {
      if (!mesh || !meta) return;
      if (!Number.isFinite(thresholdOrder) || thresholdOrder >= maxOrd) {
        mesh.geometry.setDrawRange(0, meta.bucketEndIndex[BUCKETS - 1]);
      } else if (thresholdOrder <= 0) {
        mesh.geometry.setDrawRange(0, 0);
      } else {
        const b = Math.min(BUCKETS - 1, Math.floor((thresholdOrder / (maxOrd + 1)) * BUCKETS));
        mesh.geometry.setDrawRange(0, meta.bucketEndIndex[b]);
      }
    };
    applyTo(opaqueMesh, opaqueOrderThresholds);
    applyTo(translucentMesh, transOrderThresholds);
  }

  function setShowTau(show) {
    if (tauPoints) tauPoints.visible = !!show;
  }

  function setClip(next) {
    clipState = { ...clipState, ...next };
    applyClipping();
  }

  function setHiddenPhases(hiddenSet) {
    hiddenPhases = new Set(hiddenSet);
    if (structure) {
      buildVoxelMeshes(structure);
      applyClipping();
      attachBoundaryVisuals();
    }
  }

  function setSelection(x, y, z) {
    if (!structure) return;
    selBox.visible = viewMode === 'build';
    selBox.position.set(x + 0.5 - structure.L / 2, y + 0.5 - structure.H / 2, z + 0.5 - structure.W / 2);
  }

  function setViewMode(nextMode) {
    const mode = nextMode === 'step' ? 'step' : 'build';
    viewMode = mode;
    const isStep = mode === 'step';
    modelRoot.visible = !isStep;
    selBox.visible = !isStep && !!structure;
    microBlock.setVisible(isStep);
    if (isStep) {
      studio.fit(6.4, 6.4, 6.4, 'iso');
    } else if (structure) {
      studio.fit(structure.L, structure.H, structure.W, 'iso');
    }
  }

  function setMicroBlock(block, modelId, cMax = 7.354) {
    microBlock.setBlock(block, modelId, cMax);
  }

  function setMicroSubstep(substepName, progress = 1.0) {
    microBlock.updateBalls(substepName, progress);
  }

  // O(1) click-to-pick exact discrete voxel coordinate
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  let down = null;
  canvas.addEventListener('pointerdown', (e) => {
    down = e.button === 0 ? { x: e.clientX, y: e.clientY, moved: false } : null;
  });
  canvas.addEventListener('pointermove', (e) => {
    if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) down.moved = true;
  });
  canvas.addEventListener('pointerup', (e) => {
    const start = down;
    down = null;
    if (!structure || !start || start.moved || e.button !== 0) return;
    const rect = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
    const targets = [opaqueMesh, translucentMesh].filter(Boolean);
    const hits = raycaster.intersectObjects(targets, false);
    for (const hit of hits) {
      // Step slightly inward along face normal to land squarely inside the hit voxel
      const p = hit.point.clone().addScaledVector(hit.face.normal, -0.05);
      const vx = Math.floor(p.x + structure.L / 2);
      const vy = Math.floor(p.y + structure.H / 2);
      const vz = Math.floor(p.z + structure.W / 2);
      if (vx < 0 || vx >= structure.L || vy < 0 || vy >= structure.H || vz < 0 || vz >= structure.W) continue;
      // Respect clipping box
      if (vx < clipState.x0 * structure.L || vx > clipState.x1 * structure.L) continue;
      if (vy < clipState.y0 * structure.H || vy > clipState.y1 * structure.H) continue;
      if (vz < clipState.z0 * structure.W || vz > clipState.z1 * structure.W) continue;
      pickCallback?.(vx, vy, vz);
      break;
    }
  });

  return {
    studio,
    setStructure,
    setRevealOrder,
    setShowTau,
    setClip,
    setHiddenPhases,
    setSelection,
    setViewMode,
    setMicroBlock,
    setMicroSubstep,
    fitCamera(preset = 'iso') {
      if (viewMode === 'step') studio.fit(6.4, 6.4, 6.4, preset);
      else if (structure) studio.fit(structure.L, structure.H, structure.W, preset);
    },
    onPick(cb) { pickCallback = cb; },
    render() { studio.render(); },
    stats() { return { ...stats }; },
  };
}
