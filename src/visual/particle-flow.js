import * as THREE from 'three';
import { CL_PHASE, MACRO_PHASE } from '../engine/phases.js';

/**
 * Physics-Driven 3D Molecular Tracer Stream & Electrochemical Reaction Hotspots:
 *  1. ~1,300 luminous O2 molecular tracer particles flow through the open channel
 *     along the real D3Q19 velocity field, penetrate around real GDL carbon fibers
 *     and MPL pores along the real D3Q7 diffusive flux field, dissolve into CL
 *     ionomer, and trigger luminous reaction flashes at active Pt/Ionomer sites!
 *  2. Additive-blended glowing Reaction Hotspots placed directly on active
 *     Butler-Volmer triple-phase sites, pulsing with intensity proportional to
 *     real local volumetric current density i_loc(x,y,z).
 */
export function createParticleAndReactionView(studio, structure, layerMeshes) {
  const { dims, H, W, macroPhase, cl } = structure;
  const { LxCh, LxGdl, LxMpl, LxCl, Lmacro, ribHeight } = dims;
  const halfH = H / 2;
  const halfW = W / 2;

  const group = new THREE.Group();
  studio.scene.add(group);

  // Soft radial glow sprite texture generated procedurally via offscreen canvas
  function makeGlowTexture(innerRGBA, midRGBA) {
    const c = document.createElement('canvas');
    c.width = 64;
    c.height = 64;
    const ctx = c.getContext('2d');
    const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
    g.addColorStop(0, innerRGBA);
    g.addColorStop(0.35, midRGBA);
    g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 64, 64);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }

  const particleTex = makeGlowTexture('rgba(255,255,255,1)', 'rgba(56,226,248,0.65)');
  const hotspotTex = makeGlowTexture('rgba(255,250,210,1)', 'rgba(249,115,22,0.75)');

  // =========================================================================
  // 1. O2 MOLECULAR TRACER PARTICLES (Channel -> GDL -> MPL -> CL -> React!)
  // =========================================================================
  const COUNT = 1250;
  // Particle state in local logical space:
  // domain = 0 (Macro-Meso: x in [0, Lmacro)) or 1 (CL: x in [0, LxCl))
  const pDomain = new Uint8Array(COUNT);
  const px = new Float32Array(COUNT);
  const py = new Float32Array(COUNT);
  const pz = new Float32Array(COUNT);
  const pAge = new Float32Array(COUNT);
  const pFlash = new Float32Array(COUNT); // > 0 when undergoing ORR flash at Pt site

  const positions = new Float32Array(COUNT * 3);
  const colors = new Float32Array(COUNT * 3);

  function respawn(k, randomProgress = false) {
    pFlash[k] = 0;
    pAge[k] = Math.random() * 10;
    if (randomProgress && Math.random() < 0.62) {
      // Seed across all layers initially so user immediately sees whole-stack motion
      if (Math.random() < 0.55) {
        pDomain[k] = 0;
        px[k] = 1.2 + Math.random() * (Lmacro - 2.4);
        py[k] = 1 + Math.random() * (H - 2);
        pz[k] = 1 + Math.random() * (W - 2);
      } else {
        pDomain[k] = 1;
        px[k] = 1.5 + Math.random() * (LxCl - 5);
        py[k] = Math.random() * H;
        pz[k] = Math.random() * W;
      }
      return;
    }
    // Fresh O2 entering Flow Channel inlet (z near 0, inside channel height)
    pDomain[k] = 0;
    px[k] = 1.5 + Math.random() * (LxCh - 2.2);
    py[k] = ribHeight + 0.4 + Math.random() * (H - 2 * ribHeight - 0.8);
    pz[k] = 0.2 + Math.random() * 1.4;
  }

  for (let k = 0; k < COUNT; k += 1) respawn(k, true);

  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  pGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  const pMat = new THREE.PointsMaterial({
    size: 1.45,
    map: particleTex,
    vertexColors: true,
    transparent: true,
    opacity: 0.92,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    sizeAttenuation: true,
  });
  const particlePoints = new THREE.Points(pGeo, pMat);
  particlePoints.renderOrder = 8;
  group.add(particlePoints);

  // =========================================================================
  // 2. ELECTROCHEMICAL REACTION HOTSPOTS (Butler-Volmer active Pt/Ionomer)
  // =========================================================================
  const MAX_HOTSPOTS = 2400;
  const hPos = new Float32Array(MAX_HOTSPOTS * 3);
  const hCol = new Float32Array(MAX_HOTSPOTS * 3);
  const hLocal = new Float32Array(MAX_HOTSPOTS * 4); // x, y, z, intensity
  let hCount = 0;

  const hGeo = new THREE.BufferGeometry();
  hGeo.setAttribute('position', new THREE.BufferAttribute(hPos, 3));
  hGeo.setAttribute('color', new THREE.BufferAttribute(hCol, 3));
  hGeo.setDrawRange(0, 0);
  const hMat = new THREE.PointsMaterial({
    size: 2.35,
    map: hotspotTex,
    vertexColors: true,
    transparent: true,
    opacity: 0.88,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    sizeAttenuation: true,
  });
  const hotspotPoints = new THREE.Points(hGeo, hMat);
  hotspotPoints.renderOrder = 9;
  group.add(hotspotPoints);

  let latestSnap = null;
  let showParticles = true;
  let showHotspots = true;

  function updateSnapshot(snapshot) {
    latestSnap = snapshot;
    if (!snapshot) return;
    const count = Math.min(MAX_HOTSPOTS, snapshot.hotspotCount || 0);
    hCount = count;
    if (count > 0 && snapshot.hotspots) {
      hLocal.set(snapshot.hotspots.subarray(0, count * 4));
    }
    hGeo.setDrawRange(0, count);
  }

  const mIdx = (x, y, z) => x + Lmacro * (y + H * z);
  const cIdx = (x, y, z) => x + LxCl * (y + H * z);

  function mapMacroXToWorld(lx) {
    const off = layerMeshes.currentOffsets;
    if (lx < LxCh) return off.channel + lx;
    if (lx < LxCh + LxGdl) return off.gdl + (lx - LxCh);
    return off.mpl + (lx - LxCh - LxGdl);
  }

  function animate(dtSec, elapsedSec) {
    const dt = Math.min(0.05, Math.max(0.004, dtSec));
    const off = layerMeshes.currentOffsets;

    // 1. Update pulsing reaction hotspots
    hotspotPoints.visible = showHotspots && group.visible && hCount > 0;
    if (hotspotPoints.visible) {
      for (let i = 0; i < hCount; i += 1) {
        const x = hLocal[i * 4];
        const y = hLocal[i * 4 + 1];
        const z = hLocal[i * 4 + 2];
        const inten = hLocal[i * 4 + 3];
        const pulse = 0.72 + 0.28 * Math.sin(elapsedSec * 4.5 + x * 0.4 + y * 0.7 + z * 0.5);
        const glow = Math.min(1, inten * pulse);
        hPos[i * 3] = off.cl + x + 0.5;
        hPos[i * 3 + 1] = y - halfH + 0.5;
        hPos[i * 3 + 2] = z - halfW + 0.5;
        // Incandescent ember -> bright gold color ramp
        hCol[i * 3] = 1.0 * glow;
        hCol[i * 3 + 1] = (0.35 + 0.55 * inten) * glow;
        hCol[i * 3 + 2] = (0.06 + 0.22 * inten) * glow;
      }
      hGeo.attributes.position.needsUpdate = true;
      hGeo.attributes.color.needsUpdate = true;
    }

    // 2. Advect O2 molecular tracers along real LBM velocity & flux fields
    particlePoints.visible = showParticles && group.visible;
    if (!particlePoints.visible) return;

    const snap = latestSnap;
    const ux = snap?.macroUx;
    const uy = snap?.macroUy;
    const uz = snap?.macroUz;
    const mjx = snap?.macroJx;
    const mjy = snap?.macroJy;
    const mjz = snap?.macroJz;
    const cjx = snap?.clJx;
    const cjy = snap?.clJy;
    const cjz = snap?.clJz;
    const clRxn = snap?.clRxn;

    for (let k = 0; k < COUNT; k += 1) {
      pAge[k] += dt;

      // Reaction flash countdown before respawning at Flow Channel inlet
      if (pFlash[k] > 0) {
        pFlash[k] -= dt * 2.4;
        if (pFlash[k] <= 0) {
          respawn(k, false);
        } else {
          positions[k * 3] = off.cl + px[k];
          positions[k * 3 + 1] = py[k] - halfH;
          positions[k * 3 + 2] = pz[k] - halfW;
          const f = pFlash[k];
          colors[k * 3] = 1.0;
          colors[k * 3 + 1] = 0.78 * f + 0.2;
          colors[k * 3 + 2] = 0.15 * f;
          continue;
        }
      }

      if (pDomain[k] === 0) {
        // Macro-Meso domain (Flow Channel -> GDL -> MPL)
        const ix = Math.max(0, Math.min(Lmacro - 1, Math.floor(px[k])));
        const iy = Math.max(0, Math.min(H - 1, Math.floor(py[k])));
        const iz = Math.max(0, Math.min(W - 1, Math.floor(pz[k])));
        const i = mIdx(ix, iy, iz);

        let vx = 1.8;
        let vy = 0;
        let vz = ix < LxCh ? 10.5 : 0.4;
        if (ux && mjx) {
          const isChannel = ix < LxCh;
          // Combine D3Q19 convective velocity + D3Q7 diffusive flux vector
          vx = ux[i] * 85 + mjx[i] * 3.8 + (isChannel ? 1.6 : 2.3);
          vy = uy[i] * 85 + mjy[i] * 3.8;
          vz = uz[i] * 140 + mjz[i] * 3.2;
        }
        // Subtle Brownian thermal agitation (realistic gas diffusion)
        const jitter = ix < LxCh ? 1.4 : 3.2;
        const nx = px[k] + (vx + (Math.random() - 0.5) * jitter) * dt;
        const ny = py[k] + (vy + (Math.random() - 0.5) * jitter) * dt;
        const nz = pz[k] + (vz + (Math.random() - 0.5) * jitter) * dt;

        // Cross into CL when exiting MPL outlet face!
        if (nx >= Lmacro - 0.2) {
          pDomain[k] = 1;
          px[k] = 1.2;
          py[k] = Math.max(0.5, Math.min(H - 0.5, ny));
          pz[k] = Math.max(0.5, Math.min(W - 0.5, nz));
        } else if (nz >= W - 0.2 || nz < 0 || ny < 0 || ny >= H || nx < 0.8 || pAge[k] > 18) {
          respawn(k, false);
        } else {
          // Bounce softly off solid ribs, GDL fibers & MPL spheres
          const nxi = Math.max(0, Math.min(Lmacro - 1, Math.floor(nx)));
          const nyi = Math.max(0, Math.min(H - 1, Math.floor(ny)));
          const nzi = Math.max(0, Math.min(W - 1, Math.floor(nz)));
          if (macroPhase[mIdx(nxi, nyi, nzi)] === MACRO_PHASE.GAS) {
            px[k] = nx;
            py[k] = ny;
            pz[k] = nz;
          } else {
            // Deflect around obstacle
            py[k] = Math.max(0.5, Math.min(H - 0.5, py[k] + (Math.random() - 0.5) * 0.9));
            pz[k] = Math.max(0.5, Math.min(W - 0.5, pz[k] + (Math.random() - 0.5) * 0.9));
          }
        }

        positions[k * 3] = mapMacroXToWorld(px[k]);
        positions[k * 3 + 1] = py[k] - halfH;
        positions[k * 3 + 2] = pz[k] - halfW;

        // Color reflects local O2 concentration / zone: crisp sky-cyan in channel -> emerald-teal in GDL/MPL
        const cNorm = snap ? snap.macroO2[i] / 255 : 0.8;
        colors[k * 3] = 0.12 + 0.35 * cNorm;
        colors[k * 3 + 1] = 0.62 + 0.36 * cNorm;
        colors[k * 3 + 2] = 0.88 + 0.12 * cNorm;
      } else {
        // CL domain (Nanoporous Knudsen diffusion -> Ionomer dissolution -> Pt ORR consumption!)
        const ix = Math.max(1, Math.min(LxCl - 2, Math.floor(px[k])));
        const iy = ((Math.floor(py[k]) % H) + H) % H;
        const iz = ((Math.floor(pz[k]) % W) + W) % W;
        const i = cIdx(ix, iy, iz);
        const ph = cl.phase[i];

        // Trigger reaction flash if inside an active Pt-adjacent ionomer site!
        if (clRxn && clRxn[i] > 18 && Math.random() < (clRxn[i] / 255) * 0.38) {
          pFlash[k] = 1.0;
          continue;
        }

        let vx = 1.4;
        let vy = 0;
        let vz = 0;
        if (cjx) {
          vx = cjx[i] * 8.0 + 1.1;
          vy = cjy[i] * 8.0;
          vz = cjz[i] * 8.0;
        }
        const slow = ph === CL_PHASE.IONOMER ? 0.45 : 1.0; // Slower inside ionomer film
        const nx = px[k] + (vx + (Math.random() - 0.5) * 3.8) * slow * dt;
        const ny = (py[k] + (vy + (Math.random() - 0.5) * 3.8) * slow * dt + H) % H;
        const nz = (pz[k] + (vz + (Math.random() - 0.5) * 3.8) * slow * dt + W) % W;

        if (nx >= LxCl - 2.2 || nx < 0.8 || pAge[k] > 22) {
          respawn(k, false);
        } else {
          const nxi = Math.max(1, Math.min(LxCl - 2, Math.floor(nx)));
          const nph = cl.phase[cIdx(nxi, Math.floor(ny), Math.floor(nz))];
          if (nph === CL_PHASE.PORE || nph === CL_PHASE.IONOMER || nph === CL_PHASE.BUFFER) {
            px[k] = nx;
            py[k] = ny;
            pz[k] = nz;
          } else {
            // Bounce off Carbon / Pt solid surface
            px[k] = Math.max(1.2, px[k] - 0.35);
          }
        }

        positions[k * 3] = off.cl + px[k];
        positions[k * 3 + 1] = py[k] - halfH;
        positions[k * 3 + 2] = pz[k] - halfW;

        if (ph === CL_PHASE.IONOMER) {
          // Dissolved O2 in ionomer glows electric turquoise-emerald
          colors[k * 3] = 0.25;
          colors[k * 3 + 1] = 0.96;
          colors[k * 3 + 2] = 0.72;
        } else {
          const cNorm = snap ? snap.clO2[i] / 255 : 0.6;
          colors[k * 3] = 0.15 + 0.55 * cNorm;
          colors[k * 3 + 1] = 0.75 + 0.22 * cNorm;
          colors[k * 3 + 2] = 0.92;
        }
      }
    }

    pGeo.attributes.position.needsUpdate = true;
    pGeo.attributes.color.needsUpdate = true;
  }

  function setOptions(opts = {}) {
    if (opts.showParticles !== undefined) showParticles = !!opts.showParticles;
    if (opts.showHotspots !== undefined) showHotspots = !!opts.showHotspots;
  }

  function setVisible(visible) {
    group.visible = !!visible;
  }

  function dispose() {
    studio.scene.remove(group);
    pGeo.dispose();
    pMat.dispose();
    hGeo.dispose();
    hMat.dispose();
    particleTex.dispose();
    hotspotTex.dispose();
  }

  return {
    updateSnapshot,
    animate,
    setOptions,
    setVisible,
    dispose,
  };
}
