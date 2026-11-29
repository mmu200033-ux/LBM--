import * as THREE from 'three';
import { CL_PHASE, MACRO_PHASE } from '../engine/phases.js';
import { buildLutBytes, sampleColormap, FIELD_META } from './colormaps.js';

/**
 * Dual-domain 3D Field Visualizer:
 *  - High-clarity movable Cross-Section Slice Planes spanning BOTH
 *    Macro-Meso (Channel/GDL/MPL) and CL domains, with solid phase masking
 *    and subtle iso-contour bands for publication-grade readability.
 *  - Luminous WebGL2 GLSL3 3D Volumetric Raymarching cloud (cleanly aligned
 *    to exploded layer positions, never muddy or gray).
 */
export function createFieldView(studio, structure, layerMeshes) {
  const { dims, H, W, macroPhase, cl } = structure;
  const { LxCh, LxGdl, LxMpl, LxCl, Lmacro } = dims;
  const halfH = H / 2;
  const halfW = W / 2;

  const group = new THREE.Group();
  studio.scene.add(group);

  // ---- Shared LUT Texture ----
  let currentField = 'o2';
  const lutTex = new THREE.DataTexture(buildLutBytes('o2'), 256, 1, THREE.RGBAFormat);
  lutTex.minFilter = THREE.LinearFilter;
  lutTex.magFilter = THREE.LinearFilter;
  lutTex.needsUpdate = true;

  // ---- Helper to build a WebGL2 3D Volume Raymarcher box ----
  function makeVolumeBox(L, phaseBytes, isCL) {
    const N = L * H * W;
    const valTex = new THREE.Data3DTexture(new Uint8Array(N), L, H, W);
    const phTex = new THREE.Data3DTexture(new Uint8Array(phaseBytes), L, H, W);
    for (const tex of [valTex, phTex]) {
      tex.format = THREE.RedFormat;
      tex.type = THREE.UnsignedByteType;
      tex.unpackAlignment = 1;
      tex.internalFormat = 'R8';
    }
    valTex.minFilter = valTex.magFilter = THREE.LinearFilter;
    phTex.minFilter = phTex.magFilter = THREE.NearestFilter;
    phTex.needsUpdate = true;

    const uniforms = {
      uField: { value: valTex },
      uPhase: { value: phTex },
      uLut: { value: lutTex },
      uSize: { value: new THREE.Vector3(L, H, W) },
      uIsCL: { value: isCL ? 1.0 : 0.0 },
      uOpacity: { value: 0.72 },
      uCutY: { value: 1.0 },
      uCutZ: { value: 1.0 },
    };

    const vertexShader = `
      out vec3 vPos;
      out vec3 vOrigin;
      void main() {
        vPos = position;
        vOrigin = (inverse(modelMatrix) * vec4(cameraPosition, 1.0)).xyz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `;

    const fragmentShader = `
      precision highp float;
      precision highp sampler3D;
      in vec3 vPos;
      in vec3 vOrigin;
      out vec4 fragColor;
      uniform sampler3D uField, uPhase;
      uniform sampler2D uLut;
      uniform vec3 uSize;
      uniform float uIsCL, uOpacity, uCutY, uCutZ;

      void main() {
        vec3 dir = normalize(vPos - vOrigin);
        vec3 invDir = 1.0 / (dir + vec3(1e-7));
        vec3 halfS = uSize * 0.5;
        vec3 a = (-halfS - vOrigin) * invDir;
        vec3 b = (halfS - vOrigin) * invDir;
        vec3 lo = min(a, b);
        vec3 hi = max(a, b);
        float enter = max(0.0, max(lo.x, max(lo.y, lo.z)));
        float leave = min(hi.x, min(hi.y, hi.z));
        if (enter >= leave) discard;

        vec4 acc = vec4(0.0);
        float dist = enter + 0.05;
        for (int s = 0; s < 140; s++) {
          if (dist >= leave || acc.a >= 0.92) break;
          float ds = min(0.65, leave - dist);
          vec3 p = vOrigin + dir * (dist + 0.5 * ds);
          vec3 uv = p / uSize + 0.5;
          if (uv.y <= uCutY && uv.z <= uCutZ) {
            float ph = texture(uPhase, uv).r * 255.0;
            bool isOpen = (uIsCL < 0.5) ? (ph < 0.5) : (ph < 1.5 || (ph > 3.5 && ph < 4.5));
            if (isOpen) {
              float v = texture(uField, uv).r;
              if (v > 0.03) {
                vec3 rgb = texture(uLut, vec2(v, 0.5)).rgb;
                float density = (0.018 + 0.14 * pow(v, 1.45)) * uOpacity;
                float alpha = 1.0 - pow(1.0 - density, ds);
                acc.rgb += (1.0 - acc.a) * alpha * rgb * 1.15;
                acc.a += (1.0 - acc.a) * alpha;
              }
            }
          }
          dist += ds;
        }
        if (acc.a < 0.004) discard;
        fragColor = vec4(acc.rgb / max(acc.a, 1e-4), acc.a);
      }
    `;

    const mat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms,
      vertexShader,
      fragmentShader,
      side: THREE.BackSide,
      transparent: true,
      depthWrite: false,
    });
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(L, H, W), mat);
    mesh.renderOrder = 5;
    group.add(mesh);
    return { mesh, valTex, uniforms };
  }

  // Separate volume segments for Channel, GDL, MPL (so they track exploded view seamlessly!) + CL
  const volChannel = makeVolumeBox(LxCh, sliceSubPhase(macroPhase, Lmacro, H, W, 0, LxCh), false);
  const volGdl = makeVolumeBox(LxGdl, sliceSubPhase(macroPhase, Lmacro, H, W, LxCh, LxGdl), false);
  const volMpl = makeVolumeBox(LxMpl, sliceSubPhase(macroPhase, Lmacro, H, W, LxCh + LxGdl, LxMpl), false);
  const volCl = makeVolumeBox(LxCl, cl.phase, true);

  function sliceSubPhase(src, fullL, h, w, xStart, subL) {
    const out = new Uint8Array(subL * h * w);
    for (let z = 0; z < w; z += 1) {
      for (let y = 0; y < h; y += 1) {
        for (let x = 0; x < subL; x += 1) {
          out[x + subL * (y + h * z)] = src[(xStart + x) + fullL * (y + h * z)];
        }
      }
    }
    return out;
  }

  // ---- Interactive High-Contrast Cross-Section Slice Planes (one per zone so exploded view works!) ----
  function makeSlicePlane(subL) {
    const tex = new THREE.DataTexture(new Uint8Array(subL * W * 4), subL, W, THREE.RGBAFormat);
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.MeshBasicMaterial({
      map: tex,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.94,
    });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(subL, W), mat);
    mesh.renderOrder = 6;
    const border = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.PlaneGeometry(subL, W)),
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.7 }),
    );
    mesh.add(border);
    group.add(mesh);
    return { mesh, tex, border, subL };
  }

  const sliceCh = makeSlicePlane(LxCh);
  const sliceGdl = makeSlicePlane(LxGdl);
  const sliceMpl = makeSlicePlane(LxMpl);
  const sliceCl = makeSlicePlane(LxCl);
  const allSlices = [sliceCh, sliceGdl, sliceMpl, sliceCl];

  let sliceEnabled = true;
  let volumeEnabled = true;
  let sliceAxis = 'y'; // 'y' (horizontal XZ cut) or 'z' (front-to-back XY cut)
  let sliceIndex = Math.floor(H / 2);
  let lastSnapshot = null;

  function syncPositions() {
    const off = layerMeshes.currentOffsets;
    volChannel.mesh.position.set(off.channel + LxCh / 2, 0, 0);
    volGdl.mesh.position.set(off.gdl + LxGdl / 2, 0, 0);
    volMpl.mesh.position.set(off.mpl + LxMpl / 2, 0, 0);
    volCl.mesh.position.set(off.cl + LxCl / 2, 0, 0);

    const posOffset = sliceAxis === 'y' ? (sliceIndex + 0.5 - halfH) : (sliceIndex + 0.5 - halfW);
    const specs = [
      [sliceCh, off.channel, LxCh],
      [sliceGdl, off.gdl, LxGdl],
      [sliceMpl, off.mpl, LxMpl],
      [sliceCl, off.cl, LxCl],
    ];
    for (const [sl, xOff, subL] of specs) {
      sl.mesh.visible = sliceEnabled;
      if (sliceAxis === 'y') {
        sl.mesh.rotation.set(-Math.PI / 2, 0, 0);
        sl.mesh.position.set(xOff + subL / 2, posOffset, 0);
      } else {
        sl.mesh.rotation.set(0, 0, 0);
        sl.mesh.position.set(xOff + subL / 2, 0, posOffset);
      }
    }
  }

  function getActiveArrays(snapshot) {
    if (!snapshot) return null;
    const macroN = Lmacro * H * W;
    let macroBytes = snapshot.macroO2;
    let clBytes = snapshot.clO2;

    if (currentField === 'vel') {
      macroBytes = new Uint8Array(macroN);
      const scale = Math.max(0.02, snapshot.params?.inletVelocity || 0.08);
      for (let i = 0; i < macroN; i += 1) {
        const spd = Math.hypot(snapshot.macroUx[i], snapshot.macroUy[i], snapshot.macroUz[i]);
        macroBytes[i] = Math.round(255 * Math.min(1, spd / scale));
      }
      clBytes = new Uint8Array(LxCl * H * W); // zero convection in nanoporous CL
    } else if (currentField === 'phiM') {
      macroBytes = new Uint8Array(macroN); // protons live in PEM + CL ionomer
      clBytes = snapshot.clPhiM;
    } else if (currentField === 'phiS') {
      macroBytes = new Uint8Array(macroN);
      clBytes = snapshot.clPhiS;
    } else if (currentField === 'eta') {
      macroBytes = new Uint8Array(macroN);
      clBytes = snapshot.clEta;
    } else if (currentField === 'rxn') {
      macroBytes = new Uint8Array(macroN);
      clBytes = snapshot.clRxn;
    }
    return { macroBytes, clBytes };
  }

  function copySubVolume(src, fullL, xStart, subL, dst) {
    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        const srcRow = xStart + fullL * (y + H * z);
        const dstRow = subL * (y + H * z);
        dst.set(src.subarray(srcRow, srcRow + subL), dstRow);
      }
    }
  }

  function paintSlice(sl, srcBytes, srcPhase, fullL, xStart, isCL) {
    const subL = sl.subL;
    const dimV = sliceAxis === 'y' ? W : H;
    const rgba = new Uint8Array(subL * dimV * 4);
    const cmap = FIELD_META[currentField]?.cmap || 'o2';

    for (let v = 0; v < dimV; v += 1) {
      for (let x = 0; x < subL; x += 1) {
        const gx = xStart + x;
        const y = sliceAxis === 'y' ? sliceIndex : v;
        const z = sliceAxis === 'y' ? (W - 1 - v) : sliceIndex;
        const i = gx + fullL * (y + H * z);
        const p = srcPhase[i];
        const outIdx = 4 * (x + subL * v);

        let isSolid = false;
        let solidRGB = [22, 30, 46];
        if (!isCL) {
          if (p === MACRO_PHASE.RIB) { isSolid = true; solidRGB = [30, 41, 59]; }
          else if (p === MACRO_PHASE.GDL_FIBER) { isSolid = true; solidRGB = [58, 69, 86]; }
          else if (p === MACRO_PHASE.MPL_SOLID) { isSolid = true; solidRGB = [40, 48, 62]; }
        } else {
          if (p === CL_PHASE.CARBON && currentField !== 'phiS') { isSolid = true; solidRGB = [42, 50, 64]; }
          else if (p === CL_PHASE.PT && currentField !== 'phiS') { isSolid = true; solidRGB = [245, 175, 35]; }
          else if (p === CL_PHASE.WALL) { isSolid = true; solidRGB = [15, 23, 42]; }
        }

        if (isSolid) {
          rgba[outIdx] = solidRGB[0];
          rgba[outIdx + 1] = solidRGB[1];
          rgba[outIdx + 2] = solidRGB[2];
          rgba[outIdx + 3] = 225;
        } else {
          const val = srcBytes[i] / 255;
          let [r, g, b] = sampleColormap(cmap, val);
          // Subtle crisp iso-contour lines every 0.125 step for immediate scientific legibility
          const contour = Math.abs(((val * 8) % 1) - 0.5);
          if (val > 0.04 && contour > 0.465) {
            r = Math.min(255, r + 32);
            g = Math.min(255, g + 32);
            b = Math.min(255, b + 32);
          }
          rgba[outIdx] = Math.round(r);
          rgba[outIdx + 1] = Math.round(g);
          rgba[outIdx + 2] = Math.round(b);
          rgba[outIdx + 3] = (val < 0.015 && currentField !== 'o2') ? 130 : 242;
        }
      }
    }

    if (sl.tex.image.width !== subL || sl.tex.image.height !== dimV) {
      sl.tex.dispose();
    }
    sl.tex.image = { data: rgba, width: subL, height: dimV };
    sl.tex.needsUpdate = true;

    // Resize plane geometry if axis switched between Y (W depth) and Z (H height)
    const targetH = sliceAxis === 'y' ? W : H;
    if (sl.mesh.geometry.parameters.height !== targetH) {
      sl.mesh.geometry.dispose();
      sl.mesh.geometry = new THREE.PlaneGeometry(subL, targetH);
      sl.border.geometry.dispose();
      sl.border.geometry = new THREE.EdgesGeometry(sl.mesh.geometry);
    }
  }

  function updateField(snapshot) {
    if (!snapshot) return;
    lastSnapshot = snapshot;
    const arrays = getActiveArrays(snapshot);
    if (!arrays) return;

    // Update 3D volume textures
    if (volumeEnabled) {
      copySubVolume(arrays.macroBytes, Lmacro, 0, LxCh, volChannel.valTex.image.data);
      copySubVolume(arrays.macroBytes, Lmacro, LxCh, LxGdl, volGdl.valTex.image.data);
      copySubVolume(arrays.macroBytes, Lmacro, LxCh + LxGdl, LxMpl, volMpl.valTex.image.data);
      volCl.valTex.image.data.set(arrays.clBytes);
      volChannel.valTex.needsUpdate = true;
      volGdl.valTex.needsUpdate = true;
      volMpl.valTex.needsUpdate = true;
      volCl.valTex.needsUpdate = true;
    }

    // Update cross-section slice textures
    if (sliceEnabled) {
      paintSlice(sliceCh, arrays.macroBytes, macroPhase, Lmacro, 0, false);
      paintSlice(sliceGdl, arrays.macroBytes, macroPhase, Lmacro, LxCh, false);
      paintSlice(sliceMpl, arrays.macroBytes, macroPhase, Lmacro, LxCh + LxGdl, false);
      paintSlice(sliceCl, arrays.clBytes, cl.phase, LxCl, 0, true);
    }
  }

  function setOptions(opts = {}) {
    if (opts.field && opts.field !== currentField) {
      currentField = opts.field;
      const cmap = FIELD_META[currentField]?.cmap || 'o2';
      lutTex.image.data.set(buildLutBytes(cmap));
      lutTex.needsUpdate = true;
    }
    if (opts.sliceEnabled !== undefined) sliceEnabled = !!opts.sliceEnabled;
    if (opts.volumeEnabled !== undefined) {
      volumeEnabled = !!opts.volumeEnabled;
      volChannel.mesh.visible = volumeEnabled;
      volGdl.mesh.visible = volumeEnabled;
      volMpl.mesh.visible = volumeEnabled;
      volCl.mesh.visible = volumeEnabled;
    }
    if (opts.sliceAxis) sliceAxis = opts.sliceAxis;
    if (opts.sliceIndex !== undefined) {
      const maxIdx = (sliceAxis === 'y' ? H : W) - 1;
      sliceIndex = Math.max(0, Math.min(maxIdx, Math.round(opts.sliceIndex)));
    }
    if (opts.volumeOpacity !== undefined) {
      for (const v of [volChannel, volGdl, volMpl, volCl]) {
        v.uniforms.uOpacity.value = opts.volumeOpacity;
      }
    }
    if (opts.cutY !== undefined || opts.cutZ !== undefined) {
      for (const v of [volChannel, volGdl, volMpl, volCl]) {
        if (opts.cutY !== undefined) v.uniforms.uCutY.value = opts.cutY;
        if (opts.cutZ !== undefined) v.uniforms.uCutZ.value = opts.cutZ;
      }
    }
    syncPositions();
    if (lastSnapshot) updateField(lastSnapshot);
  }

  function setVisible(visible) {
    group.visible = !!visible;
  }

  function dispose() {
    studio.scene.remove(group);
    lutTex.dispose();
    for (const v of [volChannel, volGdl, volMpl, volCl]) {
      v.valTex.dispose();
      v.uniforms.uPhase.value.dispose();
      v.mesh.geometry.dispose();
      v.mesh.material.dispose();
    }
    for (const sl of allSlices) {
      sl.tex.dispose();
      sl.mesh.geometry.dispose();
      sl.mesh.material.dispose();
    }
  }

  syncPositions();

  return {
    syncPositions,
    updateField,
    setOptions,
    setVisible,
    dispose,
  };
}
