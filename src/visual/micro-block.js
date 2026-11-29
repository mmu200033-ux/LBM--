import * as THREE from 'three';
import { E7, OPP7 } from '../engine/cl-coupled-d3q7.js';
import { CL_PHASE } from '../engine/phases.js';

/**
 * 3D Microscopic LBM Anatomy View (5x5x5 local block inside the CL Nanoscale RVE).
 * Animates all 6 real D3Q7 MRT substeps:
 *   0: stream/conjugate, 1: bounce, 2: inlet, 3: macro, 4: B-V reaction, 5: MRT collide
 */
export function createMicroBlockView(studio, structure, clNano) {
  const { H, W } = structure;
  const SIZE = 5;
  const COUNT = SIZE * SIZE * SIZE;

  const group = new THREE.Group();
  group.visible = false;
  studio.scene.add(group);

  const s = clNano.scale;

  const cageMesh = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry((SIZE + 0.14) * s, (SIZE + 0.14) * s, (SIZE + 0.14) * s)),
    new THREE.LineBasicMaterial({ color: 0xd97706, transparent: true, opacity: 0.9 }),
  );
  group.add(cageMesh);

  const selMarker = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(1.08 * s, 1.08 * s, 1.08 * s)),
    new THREE.LineBasicMaterial({ color: 0x0f766e, depthTest: false }),
  );
  selMarker.renderOrder = 12;
  group.add(selMarker);

  const cellGeo = new THREE.BoxGeometry(0.84 * s, 0.84 * s, 0.84 * s);
  const solidMat = new THREE.MeshStandardMaterial({
    metalness: 0.32,
    roughness: 0.45,
    transparent: true,
    opacity: 0.78,
  });
  const solidMesh = new THREE.InstancedMesh(cellGeo, solidMat, COUNT);
  group.add(solidMesh);

  const frameGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(0.92 * s, 0.92 * s, 0.92 * s));
  const fluidFrames = new THREE.Group();
  group.add(fluidFrames);

  const pktGeo = new THREE.SphereGeometry(0.5 * s, 12, 10);
  const pktMat = new THREE.MeshStandardMaterial({
    roughness: 0.28,
    metalness: 0.12,
    transparent: true,
    opacity: 0.95,
  });
  const pktMesh = new THREE.InstancedMesh(pktGeo, pktMat, COUNT * 7);
  pktMesh.renderOrder = 10;
  group.add(pktMesh);

  const ringGeo = new THREE.TorusGeometry(0.36 * s, 0.06 * s, 10, 24);
  const ringMat = new THREE.MeshBasicMaterial({
    color: 0xd97706,
    transparent: true,
    opacity: 0.95,
    depthWrite: false,
  });
  const ringMesh = new THREE.InstancedMesh(ringGeo, ringMat, COUNT * 6);
  ringMesh.renderOrder = 11;
  group.add(ringMesh);

  const dirs = E7.map((d) => new THREE.Vector3(...d));
  const ringRots = dirs.map((d) => new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), d));
  const m4 = new THREE.Matrix4();
  const quat = new THREE.Quaternion();
  const scV = new THREE.Vector3();
  const posV = new THREE.Vector3();
  const posEnd = new THREE.Vector3();
  const col = new THREE.Color();

  let microData = null;
  let animProgress = 1;
  let animStart = 0;
  const ANIM_DUR = 640;

  const isFluid = (p) => p === CL_PHASE.PORE || p === CL_PHASE.IONOMER || p === CL_PHASE.BUFFER;
  const isConj = (a, b) =>
    ((a === CL_PHASE.PORE || a === CL_PHASE.BUFFER) && b === CL_PHASE.IONOMER) ||
    (a === CL_PHASE.IONOMER && (b === CL_PHASE.PORE || b === CL_PHASE.BUFFER));

  const localToWorld = (origin, dx, dy, dz) => clNano.voxelToWorld(origin.x + dx, origin.y + dy, origin.z + dz);

  function rebuildStatic(block, selected) {
    while (fluidFrames.children.length) fluidFrames.remove(fluidFrames.children[0]);
    const { origin, phase } = block;
    let sCount = 0;
    for (let dz = 0; dz < SIZE; dz += 1) {
      for (let dy = 0; dy < SIZE; dy += 1) {
        for (let dx = 0; dx < SIZE; dx += 1) {
          const o = dx + SIZE * (dy + SIZE * dz);
          const p = phase[o];
          const wPos = localToWorld(origin, dx, dy, dz);
          if (p === CL_PHASE.CARBON || p === CL_PHASE.PT || p === CL_PHASE.WALL) {
            m4.makeTranslation(wPos.x, wPos.y, wPos.z);
            solidMesh.setMatrixAt(sCount, m4);
            col.setHex(p === CL_PHASE.PT ? 0xe5a00d : p === CL_PHASE.CARBON ? 0x334155 : 0x0f172a);
            solidMesh.setColorAt(sCount, col);
            sCount += 1;
          } else {
            const lm = new THREE.LineSegments(
              frameGeo,
              new THREE.LineBasicMaterial({
                color: p === CL_PHASE.IONOMER ? 0x0284c7 : 0x64748b,
                transparent: true,
                opacity: p === CL_PHASE.IONOMER ? 0.45 : 0.22,
              }),
            );
            lm.position.copy(wPos);
            fluidFrames.add(lm);
          }
        }
      }
    }
    solidMesh.count = sCount;
    solidMesh.instanceMatrix.needsUpdate = true;
    if (solidMesh.instanceColor) solidMesh.instanceColor.needsUpdate = true;

    cageMesh.position.copy(localToWorld(origin, 2, 2, 2));
    selMarker.position.copy(clNano.voxelToWorld(selected.x, selected.y, selected.z));
  }

  function renderPackets(p) {
    if (!microData || !group.visible) return;
    const block = microData.history?.afterBlock || microData.block;
    const beforeBlock = microData.history?.beforeBlock || block;
    const sub = microData.history ? microData.history.subIndex : -1;
    const { origin, phase } = block;
    const q = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;

    let fRef = 1e-6;
    for (let i = 0; i < block.f.length; i += 1) if (block.f[i] > fRef) fRef = block.f[i];

    let pCount = 0;
    let rCount = 0;
    const oAt = (dx, dy, dz) => dx + SIZE * (dy + SIZE * dz);

    for (let dz = 0; dz < SIZE; dz += 1) {
      for (let dy = 0; dy < SIZE; dy += 1) {
        for (let dx = 0; dx < SIZE; dx += 1) {
          const o = oAt(dx, dy, dz);
          const ph = phase[o];
          if (!isFluid(ph)) continue;

          const baseW = localToWorld(origin, dx, dy, dz);
          const isSel = (origin.x + dx === microData.selected.x) &&
            (((origin.y + dy) % H + H) % H === microData.selected.y) &&
            (((origin.z + dz) % W + W) % W === microData.selected.z);

          if (sub === 4 && ph === CL_PHASE.IONOMER && block.src[o] > 0) {
            const pulse = Math.sin(Math.PI * p);
            for (let k = 1; k < 7; k += 1) {
              const nx = dx + E7[k][0]; const ny = dy + E7[k][1]; const nz = dz + E7[k][2];
              if (nx < 0 || nx >= SIZE || ny < 0 || ny >= SIZE || nz < 0 || nz >= SIZE) continue;
              if (phase[oAt(nx, ny, nz)] === CL_PHASE.PT) {
                posV.copy(baseW).addScaledVector(dirs[k], 0.48 * s);
                scV.setScalar(0.55 + 0.65 * pulse);
                m4.compose(posV, ringRots[k], scV);
                ringMesh.setMatrixAt(rCount++, m4);
              }
            }
          }

          for (let k = 0; k < 7; k += 1) {
            const pre = beforeBlock.f[k * COUNT + o];
            const post = block.f[k * COUNT + o];
            const val = pre + (post - pre) * q;
            const rad = (0.09 + 0.20 * Math.sqrt(Math.min(1, val / fRef))) * (isSel ? 1.45 : 1.0);

            posV.copy(baseW).addScaledVector(dirs[k], 0.30 * s);
            col.setHex(0x0f766e);

            if (sub === 0 && k > 0) {
              const nx = dx + E7[k][0]; const ny = dy + E7[k][1]; const nz = dz + E7[k][2];
              const inB = nx >= 0 && nx < SIZE && ny >= 0 && ny < SIZE && nz >= 0 && nz < SIZE;
              const nPh = inB ? phase[oAt(nx, ny, nz)] : CL_PHASE.PORE;
              if (!isFluid(nPh)) {
                posEnd.copy(baseW).addScaledVector(dirs[k], 0.48 * s);
                posV.lerp(posEnd, Math.min(1, q * 1.4));
                col.setHex(0xea580c);
              } else {
                posEnd.copy(baseW).addScaledVector(dirs[k], 0.70 * s);
                posV.lerp(posEnd, q);
                if (isConj(ph, nPh)) col.setHex(0x2563eb);
              }
            } else if (sub === 1 && k > 0) {
              const ox = dx - E7[k][0]; const oy = dy - E7[k][1]; const oz = dz - E7[k][2];
              const inB = ox >= 0 && ox < SIZE && oy >= 0 && oy < SIZE && oz >= 0 && oz < SIZE;
              if (inB && !isFluid(phase[oAt(ox, oy, oz)])) {
                posEnd.copy(posV);
                posV.copy(baseW).addScaledVector(dirs[OPP7[k]], 0.48 * s).lerp(posEnd, q);
                col.setHex(0xe11d48);
              }
            } else if (sub === 3) {
              const sp = p <= 0.5 ? 1 - p * 2 : (p - 0.5) * 2;
              posV.copy(baseW).addScaledVector(dirs[k], 0.30 * s * sp);
              col.setHex(0x059669);
            } else if (sub === 4 && block.src[o] > 0) {
              col.setHex(0xd97706);
            } else if (sub === 5) {
              col.setHex(0x7c3aed);
            }

            scV.setScalar(rad);
            m4.compose(posV, quat.identity(), scV);
            pktMesh.setMatrixAt(pCount, m4);
            pktMesh.setColorAt(pCount, col);
            pCount += 1;
          }
        }
      }
    }

    pktMesh.count = pCount;
    pktMesh.instanceMatrix.needsUpdate = true;
    if (pktMesh.instanceColor) pktMesh.instanceColor.needsUpdate = true;
    ringMesh.count = rCount;
    ringMesh.instanceMatrix.needsUpdate = true;
  }

  function setMicroData(data, triggerAnim = false) {
    microData = data;
    if (!data) return;
    rebuildStatic(data.block, data.selected);
    if (triggerAnim) { animProgress = 0; animStart = performance.now(); }
    else animProgress = 1;
    renderPackets(animProgress);
  }

  function animate(now) {
    if (!group.visible || !microData) return;
    if (animProgress < 1) {
      animProgress = Math.min(1, (now - animStart) / ANIM_DUR);
      renderPackets(animProgress);
    }
  }

  function setVisible(v) {
    group.visible = !!v;
    if (v && microData) { rebuildStatic(microData.block, microData.selected); renderPackets(animProgress); }
  }

  function getFocusTarget() {
    if (!microData) return new THREE.Vector3(0, 0, 0);
    return clNano.voxelToWorld(microData.selected.x, microData.selected.y, microData.selected.z);
  }

  function dispose() {
    studio.scene.remove(group);
    cellGeo.dispose(); solidMat.dispose();
    pktGeo.dispose(); pktMat.dispose();
    ringGeo.dispose(); ringMat.dispose();
    frameGeo.dispose();
  }

  return { setMicroData, animate, setVisible, getFocusTarget, dispose };
}
