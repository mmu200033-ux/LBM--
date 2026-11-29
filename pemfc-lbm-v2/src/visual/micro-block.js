import * as THREE from 'three';
import { E7, OPP7 } from '../engine/d3q7.js';
import { PHASE_STYLES, CL_PHASE, POROUS_PHASE } from '../engine/phases.js';

const VIRIDIS = [
  [68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142],
  [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37],
];

function viridisColor(t, out) {
  const c = Math.max(0, Math.min(1, t));
  const s = c * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(s));
  const f = s - i;
  const a = VIRIDIS[i];
  const b = VIRIDIS[i + 1];
  out.setRGB(
    (a[0] + (b[0] - a[0]) * f) / 255,
    (a[1] + (b[1] - a[1]) * f) / 255,
    (a[2] + (b[2] - a[2]) * f) / 255,
  );
  return out;
}

/**
 * Local 5×5×5 LBM 6-Substep Micro-Anatomy Renderer (Section 01 "时间步" mode).
 * Visualizes:
 *  - Discrete phase cubes inside the 5×5×5 neighborhood around the selected voxel
 *  - D3Q7 distribution balls (f₀..f₆) moving along E7 during streaming, rebounding
 *    in coral at solid walls, pulsing cyan across Pore↔Ionomer conjugate faces,
 *    and glowing amber during Butler-Volmer ORR reaction at Pt-adjacent ionomer sites.
 */
export function createMicroBlockView(scene) {
  const root = new THREE.Group();
  root.visible = false;
  scene.add(root);

  const solidGeo = new THREE.BoxGeometry(0.86, 0.86, 0.86);
  const transGeo = new THREE.BoxGeometry(0.92, 0.92, 0.92);
  const sphereGeo = new THREE.SphereGeometry(1, 14, 10);
  const ringGeo = new THREE.TorusGeometry(0.36, 0.045, 8, 24);
  const facePlaneGeo = new THREE.PlaneGeometry(0.76, 0.76);

  const solidMat = new THREE.MeshLambertMaterial({ color: 0xffffff });
  const transMat = new THREE.MeshLambertMaterial({ color: 0xffffff, transparent: true, opacity: 0.24, depthWrite: false });
  const ballMat = new THREE.MeshLambertMaterial({ color: 0xffffff });
  const conjMat = new THREE.MeshBasicMaterial({ color: 0x0284c7, transparent: true, opacity: 0.42, side: THREE.DoubleSide, depthWrite: false });
  const bounceMat = new THREE.MeshBasicMaterial({ color: 0xc2410c, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false });
  const rxnMat = new THREE.MeshBasicMaterial({ color: 0xd97706, transparent: true, opacity: 0.82 });

  const MAX_CELLS = 125;
  const MAX_BALLS = MAX_CELLS * 7;

  const solidInst = new THREE.InstancedMesh(solidGeo, solidMat, MAX_CELLS);
  const transInst = new THREE.InstancedMesh(transGeo, transMat, MAX_CELLS);
  const ballInst = new THREE.InstancedMesh(sphereGeo, ballMat, MAX_BALLS);
  ballInst.renderOrder = 8;

  const wireGroup = new THREE.Group();
  const effectGroup = new THREE.Group();
  effectGroup.renderOrder = 10;

  // Center focus voxel highlight frame
  const focusFrame = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(1.04, 1.04, 1.04)),
    new THREE.LineBasicMaterial({ color: 0xd97706 }),
  );
  focusFrame.renderOrder = 15;

  // Outer 5x5x5 block wireframe
  const outerFrame = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(5.06, 5.06, 5.06)),
    new THREE.LineBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.55 }),
  );

  root.add(solidInst, transInst, ballInst, wireGroup, effectGroup, focusFrame, outerFrame);

  let currentBlock = null;
  let currentModelId = 'cl';
  let currentCMax = 7.354;
  let animPhase = 'collide'; // 'stream' | 'bounce' | 'inlet' | 'macro' | 'reaction' | 'collide'
  let animT = 1.0;

  const dummy = new THREE.Object3D();
  const tmpColor = new THREE.Color();

  function clearGroup(grp) {
    while (grp.children.length) {
      const c = grp.children[0];
      grp.remove(c);
      if (c.geometry && c.geometry !== facePlaneGeo && c.geometry !== ringGeo) c.geometry.dispose();
    }
  }

  function isFluidPhase(modelId, p) {
    if (modelId === 'cl') return p === CL_PHASE.PORE || p === CL_PHASE.IONOMER || p === CL_PHASE.BUFFER;
    if (modelId === 'gdl' || modelId === 'mpl') return p === POROUS_PHASE.PORE;
    return false;
  }

  function setBlock(block, modelId, cMax = 7.354) {
    currentBlock = block;
    currentModelId = modelId;
    currentCMax = Math.max(1e-6, cMax);
    if (!block) return;

    const { size, phase } = block;
    const half = size / 2;
    const styles = PHASE_STYLES[modelId];
    const bIdx = (x, y, z) => x + size * (y + size * z);

    let sCount = 0;
    let tCount = 0;
    clearGroup(effectGroup);

    for (let z = 0; z < size; z += 1) {
      for (let y = 0; y < size; y += 1) {
        for (let x = 0; x < size; x += 1) {
          const o = bIdx(x, y, z);
          const p = phase[o];
          const meta = styles[p];
          const wx = x + 0.5 - half;
          const wy = y + 0.5 - half;
          const wz = z + 0.5 - half;

          if (meta?.solid) {
            dummy.position.set(wx, wy, wz);
            dummy.rotation.set(0, 0, 0);
            dummy.scale.set(1, 1, 1);
            dummy.updateMatrix();
            tmpColor.setHex(meta.color);
            if (meta.translucent) {
              transInst.setMatrixAt(tCount, dummy.matrix);
              transInst.setColorAt(tCount, tmpColor);
              tCount += 1;
            } else {
              solidInst.setMatrixAt(sCount, dummy.matrix);
              solidInst.setColorAt(sCount, tmpColor);
              sCount += 1;
            }
          }

          // Mark Pore <-> Ionomer conjugate interface faces & solid bounce faces
          if (isFluidPhase(modelId, p)) {
            for (let k = 1; k < 7; k += 1) {
              const nx = x + E7[k][0];
              const ny = y + E7[k][1];
              const nz = z + E7[k][2];
              if (nx < 0 || nx >= size || ny < 0 || ny >= size || nz < 0 || nz >= size) continue;
              const np = phase[bIdx(nx, ny, nz)];

              const isConj = modelId === 'cl' &&
                ((p === CL_PHASE.PORE || p === CL_PHASE.BUFFER) && np === CL_PHASE.IONOMER);
              const isBounce = !isFluidPhase(modelId, np) && (x === 2 && y === 2 && z === 2);

              if (isConj || isBounce) {
                const plane = new THREE.Mesh(facePlaneGeo, isConj ? conjMat : bounceMat);
                plane.position.set(wx + E7[k][0] * 0.49, wy + E7[k][1] * 0.49, wz + E7[k][2] * 0.49);
                if (E7[k][0] !== 0) plane.rotation.y = Math.PI / 2;
                else if (E7[k][1] !== 0) plane.rotation.x = Math.PI / 2;
                plane.userData = { kind: isConj ? 'conjugate' : 'bounce' };
                effectGroup.add(plane);
              }
            }

            // Reaction rings on reactive CL ionomer sites
            if (modelId === 'cl' && p === CL_PHASE.IONOMER && block.src[o] > 0) {
              const ring = new THREE.Mesh(ringGeo, rxnMat);
              ring.position.set(wx, wy, wz);
              ring.userData = { kind: 'reaction', strength: block.src[o] };
              effectGroup.add(ring);
            }
          }
        }
      }
    }

    solidInst.count = sCount;
    transInst.count = tCount;
    solidInst.instanceMatrix.needsUpdate = true;
    transInst.instanceMatrix.needsUpdate = true;
    if (solidInst.instanceColor) solidInst.instanceColor.needsUpdate = true;
    if (transInst.instanceColor) transInst.instanceColor.needsUpdate = true;

    // Position focus frame on center voxel (index 2,2,2 inside 5x5x5)
    focusFrame.position.set(0, 0, 0);
    updateBalls(animPhase, animT);
  }

  function updateBalls(substepName = 'collide', progress = 1.0) {
    animPhase = substepName;
    animT = Math.max(0, Math.min(1, progress));
    if (!currentBlock) {
      ballInst.count = 0;
      return;
    }

    const { size, phase, f } = currentBlock;
    const count = size * size * size;
    const half = size / 2;
    const bIdx = (x, y, z) => x + size * (y + size * z);

    let bPtr = 0;
    for (let z = 0; z < size; z += 1) {
      for (let y = 0; y < size; y += 1) {
        for (let x = 0; x < size; x += 1) {
          const o = bIdx(x, y, z);
          if (!isFluidPhase(currentModelId, phase[o])) continue;
          const wx = x + 0.5 - half;
          const wy = y + 0.5 - half;
          const wz = z + 0.5 - half;
          const isCenter = x === 2 && y === 2 && z === 2;

          for (let k = 0; k < 7; k += 1) {
            const val = f[k * count + o];
            const weightRef = k === 0 ? 0.25 : 0.125;
            const norm = Math.max(0, Math.min(1, val / (currentCMax * weightRef)));
            if (norm < 0.004 && !isCenter) continue;

            // Substep-aware radial displacement along direction E7[k]
            let offset = 0.28;
            if (k === 0) {
              offset = 0;
            } else if (animPhase === 'stream') {
              offset = 0.12 + 0.34 * animT;
            } else if (animPhase === 'bounce') {
              offset = 0.42 - 0.16 * animT;
            } else if (animPhase === 'macro') {
              offset = 0.28 * (1 - 0.72 * animT);
            } else if (animPhase === 'reaction') {
              offset = 0.10;
            } else if (animPhase === 'collide') {
              offset = 0.10 + 0.18 * animT;
            }

            const r = (k === 0 ? 0.075 : 0.055) + 0.095 * Math.sqrt(norm);
            const scaleBoost = isCenter ? 1.18 : 0.88;
            dummy.position.set(
              wx + E7[k][0] * offset,
              wy + E7[k][1] * offset,
              wz + E7[k][2] * offset,
            );
            dummy.scale.setScalar(r * scaleBoost);
            dummy.updateMatrix();
            ballInst.setMatrixAt(bPtr, dummy.matrix);

            // Highlight rebounding or reactive balls slightly during their active substep
            if (animPhase === 'bounce' && isCenter && k > 0) {
              const nx = x + E7[OPP7[k]][0];
              const ny = y + E7[OPP7[k]][1];
              const nz = z + E7[OPP7[k]][2];
              const hitWall = nx >= 0 && nx < size && ny >= 0 && ny < size && nz >= 0 && nz < size &&
                !isFluidPhase(currentModelId, phase[bIdx(nx, ny, nz)]);
              if (hitWall) tmpColor.setHex(0xea580c);
              else viridisColor(norm, tmpColor);
            } else {
              viridisColor(norm, tmpColor);
            }
            ballInst.setColorAt(bPtr, tmpColor);
            bPtr += 1;
          }
        }
      }
    }

    ballInst.count = bPtr;
    ballInst.instanceMatrix.needsUpdate = true;
    if (ballInst.instanceColor) ballInst.instanceColor.needsUpdate = true;

    // Emphasize matching physical effect planes/rings per substep
    for (const child of effectGroup.children) {
      const kind = child.userData?.kind;
      if (kind === 'conjugate') {
        child.visible = animPhase === 'stream' || animPhase === 'collide';
      } else if (kind === 'bounce') {
        child.visible = animPhase === 'bounce';
      } else if (kind === 'reaction') {
        child.visible = animPhase === 'reaction' || animPhase === 'collide';
        const pulse = animPhase === 'reaction' ? 0.85 + 0.3 * Math.sin(animT * Math.PI) : 0.72;
        child.scale.setScalar(pulse);
      }
    }
  }

  return {
    root,
    setVisible(v) { root.visible = !!v; },
    setBlock,
    updateBalls,
  };
}
