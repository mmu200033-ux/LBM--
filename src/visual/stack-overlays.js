import * as THREE from 'three';
import { MACRO_PHASE } from '../engine/phases.js';
import { sampleColormap, FIELD_META } from './colormaps.js';

/**
 * Aligned LBM Overlays for the True-Scale 5-Layer Stack:
 *  - Crisp movable Cross-Section Slice Plane mapped accurately to the true-scale
 *    world dimensions of Channel, GDL (200 μm), MPL (30 μm), and CL (10 μm),
 *    seamlessly tracking Exploded <-> Assembled spacing!
 *  - Physics-driven O2 molecular tracer stream flowing along the real D3Q19 velocity
 *    and D3Q7 diffusive flux fields from Flow Channel -> GDL -> MPL -> CL.
 */
export function createStackOverlays(studio, structure, stack) {
  const { dims, H, W, macroPhase } = structure;
  const { LxCh, LxGdl, LxMpl, Lmacro, ribHeight } = dims;
  const { THICK, WH, WW } = stack;
  const halfH = WH / 2;
  const halfW = WW / 2;

  const group = new THREE.Group();
  studio.scene.add(group);

  // ---- True-Scale Cross-Section Slices (Channel, GDL, MPL) ----
  function makeSlice(worldL, subVoxL) {
    const tex = new THREE.DataTexture(new Uint8Array(subVoxL * W * 4), subVoxL, W, THREE.RGBAFormat);
    tex.minFilter = tex.magFilter = THREE.LinearFilter;
    tex.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, transparent: true, opacity: 0.92 });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(worldL, WW), mat);
    mesh.renderOrder = 6;
    const border = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.PlaneGeometry(worldL, WW)),
      new THREE.LineBasicMaterial({ color: 0x0f766e, transparent: true, opacity: 0.55 }),
    );
    mesh.add(border);
    group.add(mesh);
    return { mesh, tex, border, worldL, subVoxL };
  }

  const slCh = makeSlice(THICK.channel, LxCh);
  const slGdl = makeSlice(THICK.gdl, LxGdl);
  const slMpl = makeSlice(THICK.mpl, LxMpl);
  const slices = [slCh, slGdl, slMpl];

  // ---- O2 Molecular Tracer Stream ----
  const pCanvas = document.createElement('canvas');
  pCanvas.width = 48; pCanvas.height = 48;
  const pctx = pCanvas.getContext('2d');
  const pg = pctx.createRadialGradient(24, 24, 2, 24, 24, 22);
  pg.addColorStop(0, 'rgba(15,118,110,1)');
  pg.addColorStop(0.45, 'rgba(14,165,233,0.75)');
  pg.addColorStop(1, 'rgba(14,165,233,0)');
  pctx.fillStyle = pg; pctx.fillRect(0, 0, 48, 48);
  const pTex = new THREE.CanvasTexture(pCanvas);
  pTex.colorSpace = THREE.SRGBColorSpace;

  const PCOUNT = 900;
  const px = new Float32Array(PCOUNT);
  const py = new Float32Array(PCOUNT);
  const pz = new Float32Array(PCOUNT);
  const pAge = new Float32Array(PCOUNT);
  const pPos = new Float32Array(PCOUNT * 3);
  const pCol = new Float32Array(PCOUNT * 3);

  function respawn(k, spread = false) {
    pAge[k] = Math.random() * 8;
    if (spread && Math.random() < 0.6) {
      px[k] = 2 + Math.random() * (Lmacro - 3);
      py[k] = 1 + Math.random() * (H - 2);
      pz[k] = 1 + Math.random() * (W - 2);
      return;
    }
    px[k] = 2 + Math.random() * (LxCh - 3);
    py[k] = ribHeight + 0.5 + Math.random() * (H - 2 * ribHeight - 1);
    pz[k] = 0.2 + Math.random() * 1.4;
  }
  for (let k = 0; k < PCOUNT; k += 1) respawn(k, true);

  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
  pGeo.setAttribute('color', new THREE.BufferAttribute(pCol, 3));
  const pMat = new THREE.PointsMaterial({
    size: 1.55,
    map: pTex,
    vertexColors: true,
    transparent: true,
    opacity: 0.85,
    depthWrite: false,
    sizeAttenuation: true,
  });
  const pPoints = new THREE.Points(pGeo, pMat);
  pPoints.renderOrder = 7;
  group.add(pPoints);

  let currentField = 'geo';
  let sliceEnabled = false;
  let sliceAxis = 'y';
  let sliceIndex = Math.floor(H / 2);
  let showParticles = false;
  let lastSnap = null;

  function syncPositions() {
    const off = stack.currentOffsets;
    const posOff = sliceAxis === 'y'
      ? ((sliceIndex + 0.5) / H) * WH - halfH
      : ((sliceIndex + 0.5) / W) * WW - halfW;
    const items = [
      [slCh, off.channel, THICK.channel],
      [slGdl, off.gdl, THICK.gdl],
      [slMpl, off.mpl, THICK.mpl],
    ];
    const show = sliceEnabled || currentField === 'o2' || currentField === 'vel';
    for (const [sl, xo, wl] of items) {
      sl.mesh.visible = show;
      if (sliceAxis === 'y') {
        sl.mesh.rotation.set(-Math.PI / 2, 0, 0);
        sl.mesh.position.set(xo + wl / 2, posOff, 0);
      } else {
        sl.mesh.rotation.set(0, 0, 0);
        sl.mesh.position.set(xo + wl / 2, 0, posOff);
      }
    }
  }

  function paintSlice(sl, bytes, xStart) {
    const subL = sl.subVoxL;
    const dimV = sliceAxis === 'y' ? W : H;
    const rgba = new Uint8Array(subL * dimV * 4);
    const cmap = currentField === 'vel' ? 'vel' : 'o2';
    for (let v = 0; v < dimV; v += 1) {
      for (let x = 0; x < subL; x += 1) {
        const gx = xStart + x;
        const y = sliceAxis === 'y' ? sliceIndex : v;
        const z = sliceAxis === 'y' ? (W - 1 - v) : sliceIndex;
        const i = gx + Lmacro * (y + H * z);
        const p = macroPhase[i];
        const o = 4 * (x + subL * v);
        if (p !== MACRO_PHASE.GAS) {
          const sh = p === MACRO_PHASE.RIB ? 46 : p === MACRO_PHASE.GDL_FIBER ? 62 : 34;
          rgba[o] = sh; rgba[o + 1] = sh + 4; rgba[o + 2] = sh + 10; rgba[o + 3] = 220;
        } else {
          const val = bytes[i] / 255;
          let [r, g, b] = sampleColormap(cmap, val);
          const contour = Math.abs(((val * 8) % 1) - 0.5);
          if (val > 0.05 && contour > 0.46) { r = Math.min(255, r + 26); g = Math.min(255, g + 26); b = Math.min(255, b + 26); }
          rgba[o] = Math.round(r); rgba[o + 1] = Math.round(g); rgba[o + 2] = Math.round(b); rgba[o + 3] = 232;
        }
      }
    }
    if (sl.tex.image.width !== subL || sl.tex.image.height !== dimV) sl.tex.dispose();
    sl.tex.image = { data: rgba, width: subL, height: dimV };
    sl.tex.needsUpdate = true;
  }

  function updateSnapshot(snap) {
    lastSnap = snap;
    if (!snap) return;
    if (!(sliceEnabled || currentField === 'o2' || currentField === 'vel')) return;
    let bytes = snap.macroO2;
    if (currentField === 'vel') {
      bytes = new Uint8Array(Lmacro * H * W);
      const scale = Math.max(0.02, snap.params?.inletVelocity || 0.08);
      for (let i = 0; i < bytes.length; i += 1) {
        const s = Math.hypot(snap.macroUx[i], snap.macroUy[i], snap.macroUz[i]);
        bytes[i] = Math.round(255 * Math.min(1, s / scale));
      }
    }
    paintSlice(slCh, bytes, 0);
    paintSlice(slGdl, bytes, LxCh);
    paintSlice(slMpl, bytes, LxCh + LxGdl);
  }

  function mapX(lx) {
    const off = stack.currentOffsets;
    if (lx < LxCh) return off.channel + (lx / LxCh) * THICK.channel;
    if (lx < LxCh + LxGdl) return off.gdl + ((lx - LxCh) / LxGdl) * THICK.gdl;
    return off.mpl + ((lx - LxCh - LxGdl) / LxMpl) * THICK.mpl;
  }

  const mIdx = (x, y, z) => x + Lmacro * (y + H * z);
  function animate(dtSec) {
    pPoints.visible = group.visible && showParticles;
    if (!pPoints.visible) return;
    const dt = Math.min(0.05, Math.max(0.004, dtSec));
    const snap = lastSnap;
    const isLight = studio.theme === 'light';

    for (let k = 0; k < PCOUNT; k += 1) {
      pAge[k] += dt;
      const ix = Math.max(0, Math.min(Lmacro - 1, Math.floor(px[k])));
      const iy = Math.max(0, Math.min(H - 1, Math.floor(py[k])));
      const iz = Math.max(0, Math.min(W - 1, Math.floor(pz[k])));
      const i = mIdx(ix, iy, iz);

      let vx = ix < LxCh ? 1.5 : 2.6;
      let vy = 0;
      let vz = ix < LxCh ? 11.0 : 0.4;
      if (snap?.macroUx) {
        vx = snap.macroUx[i] * 80 + snap.macroJx[i] * 3.5 + (ix < LxCh ? 1.4 : 2.2);
        vy = snap.macroUy[i] * 80 + snap.macroJy[i] * 3.5;
        vz = snap.macroUz[i] * 130 + snap.macroJz[i] * 3.0;
      }
      const jit = ix < LxCh ? 1.2 : 3.0;
      const nx = px[k] + (vx + (Math.random() - 0.5) * jit) * dt;
      const ny = py[k] + (vy + (Math.random() - 0.5) * jit) * dt;
      const nz = pz[k] + (vz + (Math.random() - 0.5) * jit) * dt;

      if (nx >= Lmacro - 0.3 || nz >= W - 0.3 || nz < 0 || ny < 0 || ny >= H || nx < 1 || pAge[k] > 16) {
        respawn(k, false);
      } else {
        const nxi = Math.max(0, Math.min(Lmacro - 1, Math.floor(nx)));
        const nyi = Math.max(0, Math.min(H - 1, Math.floor(ny)));
        const nzi = Math.max(0, Math.min(W - 1, Math.floor(nz)));
        if (macroPhase[mIdx(nxi, nyi, nzi)] === MACRO_PHASE.GAS) {
          px[k] = nx; py[k] = ny; pz[k] = nz;
        } else {
          py[k] = Math.max(0.5, Math.min(H - 0.5, py[k] + (Math.random() - 0.5) * 0.8));
          pz[k] = Math.max(0.5, Math.min(W - 0.5, pz[k] + (Math.random() - 0.5) * 0.8));
        }
      }

      pPos[k * 3] = mapX(px[k]);
      pPos[k * 3 + 1] = (py[k] / H) * WH - halfH;
      pPos[k * 3 + 2] = (pz[k] / W) * WW - halfW;

      const cNorm = snap ? snap.macroO2[i] / 255 : 0.8;
      if (isLight) {
        // High-contrast deep teal -> cobalt dots on light studio background
        pCol[k * 3] = 0.04 + 0.12 * (1 - cNorm);
        pCol[k * 3 + 1] = 0.42 + 0.25 * cNorm;
        pCol[k * 3 + 2] = 0.52 + 0.35 * cNorm;
      } else {
        pCol[k * 3] = 0.16 + 0.32 * cNorm;
        pCol[k * 3 + 1] = 0.72 + 0.25 * cNorm;
        pCol[k * 3 + 2] = 0.92;
      }
    }
    pGeo.attributes.position.needsUpdate = true;
    pGeo.attributes.color.needsUpdate = true;
  }

  function setOptions(opts = {}) {
    if (opts.field !== undefined) currentField = opts.field;
    if (opts.sliceEnabled !== undefined) sliceEnabled = !!opts.sliceEnabled;
    if (opts.sliceAxis) sliceAxis = opts.sliceAxis;
    if (opts.sliceIndex !== undefined) sliceIndex = opts.sliceIndex;
    if (opts.showParticles !== undefined) showParticles = !!opts.showParticles;
    syncPositions();
    if (lastSnap) updateSnapshot(lastSnap);
  }

  function setVisible(v) { group.visible = !!v; }

  function dispose() {
    studio.scene.remove(group);
    pTex.dispose();
    pGeo.dispose();
    pMat.dispose();
    for (const sl of slices) {
      sl.tex.dispose();
      sl.mesh.geometry.dispose();
      sl.mesh.material.dispose();
    }
  }

  syncPositions();

  return {
    syncPositions,
    updateSnapshot,
    animate,
    setOptions,
    setVisible,
    dispose,
  };
}
