import * as THREE from 'three';
import { createStudio } from './studio.js';
import { createBoundarySlabs3D, disposeBoundarySlabs3D, mountCadCallouts } from './boundary-pins.js';
import { PHASE_STYLES } from '../engine/phases.js';
import { getFieldSpec } from '../engine/fields/registry.js';

// Scientific multi-species LUTs (matching colorbar in main.js)
const SPECIES_LUTS = {
  o2: [ // Vivid high-contrast O2 diffusion ramp (deep indigo -> sapphire -> teal -> emerald -> lime -> gold -> amber-orange)
    [49, 46, 129], [37, 99, 235], [2, 132, 199], [13, 148, 136],
    [16, 185, 129], [132, 204, 22], [245, 158, 11], [234, 88, 12],
  ],
  h2o: [ // Airy cyan mist -> vivid azure -> deep cobalt -> flooded royal violet
    [56, 189, 248], [14, 165, 233], [2, 132, 199], [3, 105, 161],
    [29, 78, 216], [30, 64, 175], [67, 56, 202], [91, 33, 182],
  ],
  electron: [ // Mint-teal mist -> emerald teal -> deep cyan -> steel indigo -> royal navy
    [45, 212, 191], [20, 184, 166], [13, 148, 136], [15, 118, 110],
    [17, 94, 89], [21, 94, 117], [30, 64, 175], [30, 58, 138],
  ],
  proton: [ // Warm gold mist -> vivid orange -> rich amber -> burnt copper -> deep terracotta
    [251, 191, 36], [245, 158, 11], [217, 119, 6], [194, 65, 12],
    [180, 83, 9], [154, 52, 18], [124, 45, 18], [103, 30, 14],
  ],
};

const FLOW_DIRS = {
  o2: [1, 0, 0],
  h2o: [-1, 0, 0],
  electron: [1, 0, 0],
  proton: [-1, 0, 0],
};

function sampleSpeciesLut(fieldId, t) {
  const stops = SPECIES_LUTS[fieldId] || SPECIES_LUTS.o2;
  const c = Math.max(0, Math.min(1, t));
  const s = c * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(s));
  const f = s - i;
  const a = stops[i];
  const b = stops[i + 1];
  return [
    a[0] + (b[0] - a[0]) * f,
    a[1] + (b[1] - a[1]) * f,
    a[2] + (b[2] - a[2]) * f,
  ];
}

function buildLutTexture(fieldId) {
  const data = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i += 1) {
    const rgb = sampleSpeciesLut(fieldId, i / 255);
    data[i * 4] = Math.round(rgb[0]);
    data[i * 4 + 1] = Math.round(rgb[1]);
    data[i * 4 + 2] = Math.round(rgb[2]);
    data[i * 4 + 3] = 255;
  }
  const tex = new THREE.DataTexture(data, 256, 1, THREE.RGBAFormat);
  tex.minFilter = tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Fast separable 3D sliding-window box blur (O(N) regardless of radius).
 */
function boxBlur3D(src, dst, tmp, L, H, W, radius) {
  if (radius <= 0) {
    dst.set(src);
    return;
  }
  const win = 2 * radius + 1;
  const inv = 1.0 / win;
  const LH = L * H;

  for (let z = 0; z < W; z += 1) {
    const zOff = z * LH;
    for (let y = 0; y < H; y += 1) {
      const row = zOff + y * L;
      let acc = src[row] * (radius + 1);
      for (let r = 1; r <= radius; r += 1) acc += src[row + Math.min(L - 1, r)];
      tmp[row] = acc * inv;
      for (let x = 1; x < L; x += 1) {
        acc += src[row + Math.min(L - 1, x + radius)] - src[row + Math.max(0, x - radius - 1)];
        tmp[row + x] = acc * inv;
      }
    }
  }
  for (let z = 0; z < W; z += 1) {
    const zOff = z * LH;
    for (let x = 0; x < L; x += 1) {
      const col = zOff + x;
      let acc = tmp[col] * (radius + 1);
      for (let r = 1; r <= radius; r += 1) acc += tmp[col + Math.min(H - 1, r) * L];
      dst[col] = acc * inv;
      for (let y = 1; y < H; y += 1) {
        acc += tmp[col + Math.min(H - 1, y + radius) * L] - tmp[col + Math.max(0, y - radius - 1) * L];
        dst[col + y * L] = acc * inv;
      }
    }
  }
  for (let y = 0; y < H; y += 1) {
    const yOff = y * L;
    for (let x = 0; x < L; x += 1) {
      const col = yOff + x;
      let acc = dst[col] * (radius + 1);
      for (let r = 1; r <= radius; r += 1) acc += dst[col + Math.min(W - 1, r) * LH];
      tmp[col] = acc * inv;
      for (let z = 1; z < W; z += 1) {
        acc += dst[col + Math.min(W - 1, z + radius) * LH] - dst[col + Math.max(0, z - radius - 1) * LH];
        tmp[col + z * LH] = acc * inv;
      }
    }
  }
  dst.set(tmp);
}

function makeR8Tex3D(data, L, H, W) {
  const tex = new THREE.Data3DTexture(data, L, H, W);
  tex.format = THREE.RedFormat;
  tex.type = THREE.UnsignedByteType;
  tex.unpackAlignment = 1;
  tex.internalFormat = 'R8';
  tex.minFilter = tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Section 03 Dual-Mode WebGL2 GLSL3 Volumetric Raymarcher:
 *  1. Silky Volumetric Mist Mode (4-field O₂ / H₂O vapor / e⁻ / H⁺ steady & transient clouds)
 *  2. Glossy 3D Liquid Water Isosurface Mode (D3Q19 Shan-Chen two-phase breakthrough droplets &
 *     capillary fingers matching Ye Shengjie Fig. 3-2a & Fig. 4-2, with sub-voxel bisection,
 *     central-difference surface normals, Blinn-Phong + Fresnel glossy cyan highlights, and
 *     shaded translucent dark-gray GDL fiber / CL sphere skeleton).
 */
export function createFieldView(canvas, overlayEl = null) {
  const studio = createStudio(canvas, overlayEl);
  const { scene } = studio;

  const root = new THREE.Group();
  scene.add(root);

  let structure = null;
  let twoPhaseMeta = null; // Active two-phase scene metadata when in liquid droplet isosurface mode
  let activeDims = { L: 1, H: 1, W: 1 };
  let activeFieldId = 'o2';
  let showSolids = true;
  let showWater = true;
  let showO2Overlay = true;
  let solidOpacity = 0.35;
  let sliceEnabled = false;
  let sliceAxis = 'y';
  let slicePos = 20;
  let externalFieldBytes = null;

  let volMesh = null;
  let fieldTex = null;
  let solidTex = null;
  let envTex = null;
  let lutTex = null;
  let domainBox = null;
  let labelsGroup = null;
  let sliceMesh = null;
  let sliceTex = null;

  let cachedBytes = null;
  let cachedO2Bytes = null;
  let cachedMask = null;
  let activeWeightBlur = null;
  let blurA = null;
  let blurB = null;
  let blurTmp = null;
  let mistBytes = null;
  let mistRadius = 2;
  let uniforms = null;
  const startMs = performance.now();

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

    uniform sampler3D uField;
    uniform sampler3D uSolid;
    uniform sampler3D uEnv;
    uniform sampler2D uLut;
    uniform vec3 uSize;
    uniform vec3 uSliceNormal;
    uniform vec3 uFlowDir;
    uniform vec3 uLightDir;
    uniform vec3 uFillDir;
    uniform bool uShowSolid;
    uniform bool uShowWater;
    uniform bool uShowO2Overlay;
    uniform bool uIsoMode;
    uniform float uSolidDensity;
    uniform bool uSlice;
    uniform float uSlicePos;
    uniform float uTime;

    float hash12(vec2 p) {
      vec3 p3 = fract(vec3(p.xyx) * 0.1031);
      p3 += dot(p3, p3.yzx + 33.33);
      return fract((p3.x + p3.y) * p3.z);
    }

    float mistWisp(vec3 uv) {
      vec3 p1 = uv * vec3(5.2, 4.0, 4.0) - uFlowDir * (uTime * 0.36);
      float n1 = sin(p1.x * 2.1 + cos(p1.y * 2.4 + p1.z * 2.0)) * 0.5 + 0.5;
      vec3 p2 = uv * vec3(10.5, 8.2, 8.2) - uFlowDir * (uTime * 0.62) + vec3(1.7, -1.1, 2.3);
      float n2 = sin(p2.x * 1.8 - sin(p2.y * 2.2 - p2.z * 1.9)) * 0.5 + 0.5;
      return 0.80 + 0.34 * (0.68 * n1 + 0.32 * n2);
    }

    void main() {
      vec3 dir = normalize(vPos - vOrigin);
      vec3 invD = 1.0 / (dir + vec3(1e-7));
      vec3 hs = uSize * 0.5;
      vec3 a = (-hs - vOrigin) * invD;
      vec3 b = (hs - vOrigin) * invD;
      vec3 lo = min(a, b);
      vec3 hi = max(a, b);
      float enter = max(0.0, max(lo.x, max(lo.y, lo.z)));
      float leave = min(hi.x, min(hi.y, hi.z));
      if (enter >= leave) discard;

      if (uSlice) {
        float den = dot(dir, uSliceNormal);
        if (abs(den) > 0.00001) {
          float st = (uSlicePos - dot(vOrigin, uSliceNormal)) / den;
          if (st > enter && st < leave) leave = st;
        }
      }

      float maxDim = max(uSize.x, max(uSize.y, uSize.z));

      // =====================================================================
      // MODE A: GLOSSY 3D LIQUID WATER ISOSURFACE (Thesis Fig. 3-2a & Fig. 4-2)
      // =====================================================================
      if (uIsoMode) {
        float stepSize = max(0.32, maxDim / 250.0);
        float jitter = hash12(gl_FragCoord.xy) * 0.5;
        vec4 acc = vec4(0.0);
        float dist = enter + jitter * stepSize;
        float prevDist = enter;
        vec3 sLightStep = normalize(uLightDir) * (1.8 / maxDim);
        float isoLevel = 0.50;

        for (int i = 0; i < 320; i++) {
          if (dist >= leave || acc.a >= 0.985) break;
          float ds = min(stepSize, leave - dist);
          float sampleT = dist + 0.5 * ds;
          vec3 uv = (vOrigin + dir * sampleT) / uSize + 0.5;

          // Check liquid water isosurface crossing FIRST so solid doesn't bleed ahead of surface
          float liq = texture(uField, uv).r;
          if (uShowWater && liq >= isoLevel) {
            // Sub-voxel exact 6-step binary bisection for mirror-smooth curved droplets!
            float tLo = (i == 0) ? enter : prevDist;
            float tHi = sampleT;
            bool startedInside = (i == 0 && texture(uField, (vOrigin + dir * (enter + 0.02)) / uSize + 0.5).r >= isoLevel);
            vec3 N;
            vec3 hitUv;

            if (startedInside) {
              // Clean shaded cross-section where liquid meets the bounding box wall (like Fig. 3-2a!)
              vec3 pEnt = vOrigin + dir * (enter + 0.01);
              hitUv = pEnt / uSize + 0.5;
              vec3 rel = abs(pEnt) / hs;
              if (rel.x >= rel.y && rel.x >= rel.z) N = vec3(sign(pEnt.x), 0.0, 0.0);
              else if (rel.y >= rel.z) N = vec3(0.0, sign(pEnt.y), 0.0);
              else N = vec3(0.0, 0.0, sign(pEnt.z));
            } else {
              for (int k = 0; k < 6; k++) {
                float mid = 0.5 * (tLo + tHi);
                vec3 muv = (vOrigin + dir * mid) / uSize + 0.5;
                if (texture(uField, muv).r >= isoLevel) tHi = mid;
                else tLo = mid;
              }
              float tHit = 0.5 * (tLo + tHi);
              hitUv = (vOrigin + dir * tHit) / uSize + 0.5;
              vec3 eps = 1.45 / uSize;
              float gx = texture(uField, hitUv + vec3(eps.x, 0.0, 0.0)).r - texture(uField, hitUv - vec3(eps.x, 0.0, 0.0)).r;
              float gy = texture(uField, hitUv + vec3(0.0, eps.y, 0.0)).r - texture(uField, hitUv - vec3(0.0, eps.y, 0.0)).r;
              float gz = texture(uField, hitUv + vec3(0.0, 0.0, eps.z)).r - texture(uField, hitUv - vec3(0.0, 0.0, eps.z)).r;
              N = normalize(-vec3(gx, gy, gz) + vec3(1e-7));
              if (dot(N, -dir) < 0.0) N = -N;
            }

            // Glossy bright cyan water shading (Tecplot/ParaView aesthetic from Thesis Fig. 3-2a & 4-2)
            vec3 V = -dir;
            vec3 L1 = normalize(uLightDir);
            vec3 L2 = normalize(uFillDir);
            vec3 H1 = normalize(L1 + V);

            float diff1 = max(dot(N, L1), 0.0);
            float diff2 = max(dot(N, L2), 0.0);
            float spec  = pow(max(dot(N, H1), 0.0), 44.0);
            float fres  = pow(1.0 - max(dot(N, V), 0.0), 2.6);

            // Subtle ambient occlusion contact darkening against nearby fibers/spheres
            float nearSolid = texture(uSolid, clamp(hitUv + N * (1.8 / uSize), 0.0, 1.0)).r;
            float ao = 1.0 - 0.25 * nearSolid;

            vec3 deepTeal   = vec3(0.01, 0.35, 0.52);
            vec3 brightCyan = vec3(0.04, 0.80, 0.94);
            vec3 waterRgb = mix(deepTeal, brightCyan, 0.28 + 0.72 * diff1) * ao
                          + vec3(0.04, 0.32, 0.44) * diff2 * 0.45
                          + vec3(0.95, 0.99, 1.00) * spec * 0.76
                          + vec3(0.42, 0.92, 1.00) * fres * 0.22;
            waterRgb = clamp(waterRgb, 0.0, 1.0);

            acc.rgb += (1.0 - acc.a) * waterRgb;
            acc.a = 1.0;
            break;
          }

          float sVal = texture(uSolid, uv).r;
          float stepNorm = ds * (64.0 / maxDim);

          // Translucent shaded dark-gray GDL fibers / CL carbon spheres in front of liquid
          if (uShowSolid && uSolidDensity > 0.0005 && sVal > 0.28) {
            float sLit = clamp(0.66 + (sVal - texture(uSolid, clamp(uv + sLightStep, 0.0, 1.0)).r) * 1.5, 0.34, 1.08);
            vec3 solidCol = vec3(0.32, 0.35, 0.39) * sLit;
            float sAlpha = 1.0 - pow(1.0 - clamp(smoothstep(0.28, 0.85, sVal) * uSolidDensity, 0.0, 0.85), stepNorm);
            acc.rgb += (1.0 - acc.a) * sAlpha * solidCol;
            acc.a += (1.0 - acc.a) * sAlpha;
          }

          // Co-located volumetric O2 cloud inside dry open gas pores (shows both rich amber supply & indigo hypoxic wakes!)
          if (uShowO2Overlay && acc.a < 0.96 && liq < 0.46 && sVal < 0.42) {
            float o2v = texture(uEnv, uv).r;
            float dryMask = (1.0 - smoothstep(0.24, 0.46, liq)) * (1.0 - smoothstep(0.22, 0.42, sVal));
            if (dryMask > 0.05) {
              // Warm amber-orange (rich O2) -> emerald (mid O2) -> vivid deep indigo (flooded hypoxic wake)
              vec3 o2Col = texture(uLut, vec2(o2v, 0.5)).rgb;
              float wisp = mistWisp(uv);
              float baseDens = uShowWater ? 0.030 : 0.110;
              float emph = 0.56 + 0.66 * pow(o2v, 0.85) + 0.56 * pow(1.0 - o2v, 2.2);
              float dens = baseDens * emph * dryMask * wisp;
              float oAlpha = 1.0 - pow(1.0 - clamp(dens, 0.0, 0.72), stepNorm);
              acc.rgb += (1.0 - acc.a) * oAlpha * o2Col;
              acc.a += (1.0 - acc.a) * oAlpha;
            }
          }

          prevDist = sampleT;
          dist += ds;
        }

        if (acc.a < 0.004) discard;
        fragColor = vec4(acc.rgb / acc.a, acc.a);
        return;
      }

      // =====================================================================
      // MODE B: CRISP PORE-CONFINED VOLUMETRIC DIFFUSION + 3D-SHADED FIBERS
      // =====================================================================
      float stepSize = max(0.42, maxDim / 210.0);
      float jitter = hash12(gl_FragCoord.xy) * 0.65;
      vec4 acc = vec4(0.0);
      float dist = enter + jitter * stepSize;
      vec3 lightStep = normalize(uLightDir) * (2.6 / maxDim);
      vec3 sLightStep = normalize(uLightDir) * (1.7 / maxDim);

      for (int i = 0; i < 260; i++) {
        if (dist >= leave || acc.a >= 0.975) break;
        float ds = min(stepSize, leave - dist);
        vec3 uv = (vOrigin + dir * (dist + 0.5 * ds)) / uSize + 0.5;
        float stepNorm = ds * (64.0 / maxDim);

        // 1. Crisp 3D-shaded solid carbon fibers / carbon-black spheres (never blurred out by gas!)
        float sVal = texture(uSolid, uv).r;
        float poreMask = 1.0 - smoothstep(0.26, 0.62, sVal);

        if (uShowSolid && uSolidDensity > 0.0005 && sVal > 0.26) {
          float sLit = clamp(0.62 + (sVal - texture(uSolid, clamp(uv + sLightStep, 0.0, 1.0)).r) * 1.85, 0.32, 1.16);
          vec3 solidCol = vec3(0.31, 0.35, 0.41) * sLit;
          float sAlpha = 1.0 - pow(1.0 - clamp(smoothstep(0.26, 0.80, sVal) * uSolidDensity, 0.0, 0.86), stepNorm);
          if (sAlpha > 0.0005) {
            acc.rgb += (1.0 - acc.a) * sAlpha * solidCol;
            acc.a += (1.0 - acc.a) * sAlpha;
          }
        }

        // 2. Saturated, crystal-clear volumetric gas/species confined cleanly to active pores
        if (acc.a < 0.97 && poreMask > 0.02) {
          float rawV = texture(uField, uv).r;
          float env  = texture(uEnv, uv).r;
          float mCore = smoothstep(0.025, 0.94, rawV) * smoothstep(0.14, 0.62, env) * poreMask;

          if (mCore > 0.003) {
            float wisp = mistWisp(uv);
            float mistPerUnit = (0.048 + 0.142 * pow(mCore, 0.92)) * mCore * wisp;
            float mistAlpha = 1.0 - pow(1.0 - clamp(mistPerUnit, 0.0, 0.92), stepNorm);

            float vLit = texture(uField, clamp(uv + lightStep, 0.0, 1.0)).r;
            float scatter = clamp(0.55 + (rawV - vLit) * 2.2, 0.22, 1.0);
            vec3 lutCol = texture(uLut, vec2(rawV, 0.5)).rgb;
            vec3 mistRgb = clamp(lutCol * (0.84 + 0.26 * scatter), 0.0, 1.0);

            acc.rgb += (1.0 - acc.a) * mistAlpha * mistRgb;
            acc.a += (1.0 - acc.a) * mistAlpha;
          }
        }
        dist += ds;
      }

      if (acc.a < 0.004) discard;
      fragColor = vec4(acc.rgb / acc.a, acc.a);
    }
  `;

  function clear() {
    if (labelsGroup) {
      root.remove(labelsGroup);
      disposeBoundarySlabs3D(labelsGroup);
      labelsGroup = null;
    }
    while (root.children.length) {
      const c = root.children[0];
      root.remove(c);
      if (c.geometry) c.geometry.dispose();
      if (c.material) c.material.dispose();
    }
    if (fieldTex) { fieldTex.dispose(); fieldTex = null; }
    if (solidTex) { solidTex.dispose(); solidTex = null; }
    if (envTex) { envTex.dispose(); envTex = null; }
    if (lutTex) { lutTex.dispose(); lutTex = null; }
    if (sliceTex) { sliceTex.dispose(); sliceTex = null; }
    volMesh = null;
    domainBox = null;
    sliceMesh = null;
    uniforms = null;
  }

  function ensureBlurScratch(N) {
    if (!blurA || blurA.length !== N) {
      blurA = new Float32Array(N);
      blurB = new Float32Array(N);
      blurTmp = new Float32Array(N);
      activeWeightBlur = new Float32Array(N);
      mistBytes = new Uint8Array(N);
    }
  }

  function updateMistDisplayBytes(rawBytes) {
    if (!cachedMask || !activeWeightBlur) return;
    const { L, H, W } = activeDims;
    const N = L * H * W;

    for (let i = 0; i < N; i += 1) {
      blurA[i] = cachedMask[i] === 128 ? rawBytes[i] : 0;
    }
    boxBlur3D(blurA, blurB, blurTmp, L, H, W, mistRadius);
    for (let i = 0; i < N; i += 1) {
      const w = activeWeightBlur[i];
      // Preserve crisp pore-core concentration (55% exact + 45% gentle smooth) so gas never looks washed-out!
      const smoothV = w > 0.04 ? blurB[i] / w : 0;
      const v = cachedMask[i] === 128 ? (0.55 * rawBytes[i] + 0.45 * smoothV) : smoothV * 0.55;
      mistBytes[i] = v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v);
    }
  }

  /**
   * Gentle 1-voxel smoothing on liquid fraction phi = rho1/(rho1+rho2) for razor-smooth
   * glossy curved droplets while keeping solid walls strictly zeroed out (no solid bleed!).
   */
  function updateIsoDisplayBytes(rawLiquidBytes) {
    const { L, H, W } = activeDims;
    const N = L * H * W;
    for (let i = 0; i < N; i += 1) {
      blurA[i] = cachedMask[i] === 128 ? rawLiquidBytes[i] : 0;
    }
    boxBlur3D(blurA, blurB, blurTmp, L, H, W, 1);
    for (let i = 0; i < N; i += 1) {
      const v = cachedMask[i] === 128 ? blurB[i] : Math.min(blurB[i], 110);
      mistBytes[i] = v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v);
    }
  }

  function buildFieldAndMaskBuffers() {
    const { L, H, W, phase, modelId, previewTau, zones } = structure;
    const N = L * H * W;
    const spec = getFieldSpec(activeFieldId);
    const styles = PHASE_STYLES[modelId];
    const mask = new Uint8Array(N);
    const field = new Uint8Array(N);
    const idx = (x, y, z) => x + L * (y + H * z);

    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        for (let x = 0; x < L; x += 1) {
          const i = idx(x, y, z);
          const p = phase[i];
          const isActive = spec.isActiveVoxel(modelId, p);
          if (isActive) {
            mask[i] = 128;
            if (externalFieldBytes) {
              field[i] = externalFieldBytes[i];
            } else if (activeFieldId === 'o2') {
              let t = 1.0 - (x / Math.max(1, L - 1)) * 0.78;
              if (modelId === 'overview' && zones) {
                if (x >= zones.xGdl0 && y < zones.halfRibY) t *= 0.78;
                if (x >= zones.xCl0) t *= 0.55;
              } else if (modelId === 'cl' && p === 1) {
                t *= 0.62;
              } else if (previewTau && previewTau[i] > 0.5) {
                const tauBoost = Math.min(1, (previewTau[i] - 0.5) / 1.1);
                t = Math.min(1, t * (0.86 + 0.14 * tauBoost));
              }
              field[i] = Math.round(255 * Math.max(0.05, Math.min(1, t)));
            } else if (activeFieldId === 'proton') {
              field[i] = Math.round(255 * (0.25 + 0.75 * (x / Math.max(1, L - 1))));
            } else if (activeFieldId === 'electron') {
              field[i] = Math.round(255 * (0.92 - 0.45 * (x / Math.max(1, L - 1))));
            } else {
              field[i] = Math.round(255 * (0.22 + 0.75 * (x / Math.max(1, L - 1))));
            }
          } else if (styles[p]?.solid) {
            mask[i] = 255;
            field[i] = 0;
          } else {
            mask[i] = 0;
            field[i] = 0;
          }
        }
      }
    }
    return { field, mask };
  }

  function buildCommonMeshes(L, H, W, isIsoMode, orientation = 'horizontal') {
    const isVertX = orientation === 'vertical-x';
    root.rotation.set(0, 0, isVertX ? Math.PI / 2 : 0);
    root.updateMatrixWorld(true);

    // Transform world-space studio key & fill lights into object space so lighting is always top-left-front!
    const invQ = root.quaternion.clone().invert();
    const keyObj = new THREE.Vector3(-0.35, 0.80, 0.52).normalize().applyQuaternion(invQ).normalize();
    const fillObj = new THREE.Vector3(0.55, -0.30, 0.65).normalize().applyQuaternion(invQ).normalize();

    const fDir = (isIsoMode && twoPhaseMeta?.coupledO2) ? [1, 0, 0] : (FLOW_DIRS[activeFieldId] || [1, 0, 0]);
    uniforms = {
      uField: { value: fieldTex },
      uSolid: { value: solidTex },
      uEnv: { value: envTex },
      uLut: { value: lutTex },
      uSize: { value: new THREE.Vector3(L, H, W) },
      uSliceNormal: { value: new THREE.Vector3(0, 1, 0) },
      uFlowDir: { value: new THREE.Vector3(fDir[0], fDir[1], fDir[2]) },
      uLightDir: { value: keyObj },
      uFillDir: { value: fillObj },
      uShowSolid: { value: showSolids },
      uShowWater: { value: showWater },
      uShowO2Overlay: { value: isIsoMode && Boolean(twoPhaseMeta?.coupledO2) && showO2Overlay },
      uIsoMode: { value: isIsoMode },
      uSolidDensity: { value: solidOpacity * (isIsoMode ? 0.25 : 0.28) },
      uSlice: { value: sliceEnabled },
      uSlicePos: { value: 0 },
      uTime: { value: 0 },
    };

    const volMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms,
      vertexShader,
      fragmentShader,
      side: THREE.BackSide,
      transparent: true,
      depthWrite: false,
      depthTest: false,
    });
    volMesh = new THREE.Mesh(new THREE.BoxGeometry(L, H, W), volMat);
    volMesh.renderOrder = 2;
    root.add(volMesh);

    domainBox = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(L, H, W)),
      new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.65 }),
    );
    domainBox.renderOrder = 3;
    root.add(domainBox);

    // Helper to draw clean dashed cross-section interface rectangles (Channel|GDL and GDL|MPL)
    const addDividerRect = (xCoord, colorHex, opacity = 0.72) => {
      if (!(xCoord > 1 && xCoord < L - 1)) return;
      const xDiv = xCoord - L / 2;
      const halfH = H / 2;
      const halfW = W / 2;
      const pts = [
        new THREE.Vector3(xDiv, -halfH, -halfW),
        new THREE.Vector3(xDiv, halfH, -halfW),
        new THREE.Vector3(xDiv, halfH, halfW),
        new THREE.Vector3(xDiv, -halfH, halfW),
        new THREE.Vector3(xDiv, -halfH, -halfW),
      ];
      const divLine = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineDashedMaterial({ color: colorHex, dashSize: 2.2, gapSize: 1.6, transparent: true, opacity }),
      );
      divLine.computeLineDistances();
      divLine.renderOrder = 4;
      root.add(divLine);
    };

    if (isIsoMode && twoPhaseMeta) {
      addDividerRect(twoPhaseMeta.xBuf1, 0x0284c7, 0.78); // Left: Open Gas Channel | GDL
      if (twoPhaseMeta.xMpl0) addDividerRect(twoPhaseMeta.xMpl0, 0xd97706, 0.68); // Right: GDL | MPL
    } else if (!isIsoMode && structure?.modelId === 'ptl' && structure.zones?.xMpl0) {
      addDividerRect(structure.zones.xMpl0, 0xd97706, 0.70); // PTL steady/transient: GDL | MPL
    }

    sliceTex = new THREE.DataTexture(new Uint8Array(4), 1, 1, THREE.RGBAFormat);
    sliceTex.minFilter = sliceTex.magFilter = THREE.NearestFilter;
    sliceTex.colorSpace = THREE.SRGBColorSpace;
    sliceMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 1),
      new THREE.MeshBasicMaterial({ map: sliceTex, side: THREE.DoubleSide }),
    );
    sliceMesh.renderOrder = 1;
    sliceMesh.visible = false;
    root.add(sliceMesh);

    syncSlice();
  }

  function rebuild() {
    clear();
    if (!structure) return;
    twoPhaseMeta = null;
    const { L, H, W, modelId } = structure;
    activeDims = { L, H, W };
    const N = L * H * W;
    const { field, mask } = buildFieldAndMaskBuffers();
    cachedBytes = field;
    cachedMask = mask;
    ensureBlurScratch(N);

    const isPorousCloud = activeFieldId === 'o2' || activeFieldId === 'h2o';
    // Tight 1-voxel smoothing keeps gas strictly confined inside open pores so carbon fibers stay razor-sharp!
    mistRadius = (modelId === 'overview' && isPorousCloud) ? 2 : 1;

    for (let i = 0; i < N; i += 1) blurA[i] = mask[i] === 128 ? 1.0 : 0.0;
    boxBlur3D(blurA, activeWeightBlur, blurTmp, L, H, W, mistRadius);
    const envBytes = new Uint8Array(N);
    for (let i = 0; i < N; i += 1) {
      const v = mask[i] === 128 ? Math.max(0.75, activeWeightBlur[i]) : activeWeightBlur[i] * 0.45;
      envBytes[i] = Math.round(Math.min(1.0, v) * 255);
    }

    // Crisp softly-antialiased solid skeleton (68% exact voxel + 32% 1-vox smooth, identical to isosurface mode!)
    for (let i = 0; i < N; i += 1) blurA[i] = mask[i] === 255 ? 1.0 : 0.0;
    boxBlur3D(blurA, blurB, blurTmp, L, H, W, 1);
    const solidBytes = new Uint8Array(N);
    for (let i = 0; i < N; i += 1) {
      const v = (mask[i] === 255 ? 0.68 : 0.0) + 0.32 * blurB[i];
      solidBytes[i] = Math.round(Math.min(1, v) * 255);
    }

    updateMistDisplayBytes(field);
    fieldTex = makeR8Tex3D(mistBytes.slice(), L, H, W);
    solidTex = makeR8Tex3D(solidBytes, L, H, W);
    envTex = makeR8Tex3D(envBytes, L, H, W);
    lutTex = buildLutTexture(activeFieldId);

    buildCommonMeshes(L, H, W, false, 'horizontal');
    labelsGroup = createBoundarySlabs3D({
      modelId,
      L, H, W,
      isTwoPhase: false,
      inFieldView: true,
    });
    root.add(labelsGroup);
    mountCadCallouts(studio, overlayEl, {
      modelId,
      L, H, W,
      dx: structure.dx,
      isTwoPhase: false,
      xMpl0: structure.zones?.xMpl0 ?? null,
    });
  }

  /**
   * Enter Glossy 3D Liquid Water Isosurface Mode for a real Shan-Chen two-phase bundle
   * (GDL Fig. 3-2a, CL Fig. 4-2, or Overview half-rib/half-channel flooding).
   */
  function setTwoPhaseScene(bundle, initialFrameBytes, { fitCam = true, initialO2Bytes = null } = {}) {
    clear();
    twoPhaseMeta = bundle;
    const { L, H, W, solid, orientation } = bundle;
    activeDims = { L, H, W };
    const N = L * H * W;
    ensureBlurScratch(N);

    cachedMask = new Uint8Array(N);
    cachedBytes = new Uint8Array(N);
    cachedO2Bytes = bundle.coupledO2 ? new Uint8Array(N) : null;
    for (let i = 0; i < N; i += 1) {
      cachedMask[i] = solid[i] ? 255 : 128;
      cachedBytes[i] = initialFrameBytes ? initialFrameBytes[i] : 0;
      if (cachedO2Bytes && initialO2Bytes) cachedO2Bytes[i] = initialO2Bytes[i];
    }

    // Crisp softly-antialiased solid skeleton texture (exact fibers/spheres!)
    for (let i = 0; i < N; i += 1) blurA[i] = solid[i] ? 1.0 : 0.0;
    boxBlur3D(blurA, blurB, blurTmp, L, H, W, 1);
    const solidBytes = new Uint8Array(N);
    for (let i = 0; i < N; i += 1) {
      // Blend 55% exact solid + 45% blurred solid so fibers/spheres stay crisp AND smooth!
      const v = (solid[i] ? 0.55 : 0.0) + 0.45 * blurB[i];
      solidBytes[i] = Math.round(Math.min(1, v) * 255);
    }

    updateIsoDisplayBytes(cachedBytes);
    fieldTex = makeR8Tex3D(mistBytes.slice(), L, H, W);
    solidTex = makeR8Tex3D(solidBytes, L, H, W);
    envTex = makeR8Tex3D(cachedO2Bytes ? cachedO2Bytes.slice() : new Uint8Array(N).fill(255), L, H, W);
    // Warm-to-cool O2 LUT contrasts dramatically with bright cyan glossy liquid water!
    lutTex = buildLutTexture(bundle.coupledO2 ? 'o2' : 'h2o');

    buildCommonMeshes(L, H, W, true, orientation || 'horizontal');
    labelsGroup = createBoundarySlabs3D({
      modelId: bundle.modelId,
      L, H, W,
      isTwoPhase: true,
      inFieldView: true,
    });
    root.add(labelsGroup);
    mountCadCallouts(studio, overlayEl, {
      modelId: bundle.modelId,
      L, H, W,
      dx: bundle.dx,
      isTwoPhase: true,
      xBuf1: bundle.xBuf1 ?? null,
      xMpl0: bundle.xMpl0 ?? null,
    });

    if (fitCam) {
      if (orientation === 'vertical-x') studio.fit(H, L, W, 'iso');
      else studio.fit(L, H, W, 'iso');
    }
  }

  function setTwoPhaseFrame(frameBytes, o2Bytes = null) {
    if (!twoPhaseMeta || !fieldTex || !frameBytes) return;
    const N = activeDims.L * activeDims.H * activeDims.W;
    if (frameBytes.length !== N) return;
    cachedBytes.set(frameBytes);
    updateIsoDisplayBytes(frameBytes);
    fieldTex.image.data.set(mistBytes);
    fieldTex.needsUpdate = true;
    if (cachedO2Bytes && envTex && o2Bytes && o2Bytes.length === N) {
      cachedO2Bytes.set(o2Bytes);
      envTex.image.data.set(o2Bytes);
      envTex.needsUpdate = true;
    }
    syncSlice();
  }

  function exitTwoPhaseScene({ fitCam = true } = {}) {
    if (!twoPhaseMeta) return;
    twoPhaseMeta = null;
    rebuild();
    if (fitCam && structure) studio.fit(structure.L, structure.H, structure.W, 'iso');
  }

  function syncSlice() {
    if (!uniforms || !sliceMesh) return;
    const { L, H, W } = activeDims;
    const maxPos = (sliceAxis === 'x' ? L : sliceAxis === 'y' ? H : W) - 1;
    const pos = Math.max(0, Math.min(maxPos, Math.round(slicePos)));
    const dimLen = sliceAxis === 'x' ? L : sliceAxis === 'y' ? H : W;
    const worldPos = pos + 0.5 - dimLen / 2;

    const isIso = !!twoPhaseMeta;
    const hasCoupledO2 = isIso && Boolean(twoPhaseMeta?.coupledO2);
    uniforms.uShowSolid.value = showSolids;
    uniforms.uShowWater.value = showWater;
    uniforms.uShowO2Overlay.value = hasCoupledO2 && showO2Overlay;
    uniforms.uSolidDensity.value = solidOpacity * (isIso ? 0.25 : 0.28);
    uniforms.uSlice.value = sliceEnabled;
    uniforms.uSliceNormal.value.set(sliceAxis === 'x' ? 1 : 0, sliceAxis === 'y' ? 1 : 0, sliceAxis === 'z' ? 1 : 0);
    uniforms.uSlicePos.value = worldPos;

    sliceMesh.visible = sliceEnabled;
    if (!sliceEnabled || !cachedMask || !cachedBytes) return;

    const idx = (x, y, z) => x + L * (y + H * z);
    const width = sliceAxis === 'x' ? W : L;
    const height = sliceAxis === 'y' ? W : H;
    const rgba = new Uint8Array(width * height * 4);

    for (let v = 0; v < height; v += 1) {
      for (let u = 0; u < width; u += 1) {
        let x; let y; let z;
        if (sliceAxis === 'x') { x = pos; y = v; z = u; }
        else if (sliceAxis === 'y') { x = u; y = pos; z = height - 1 - v; }
        else { x = u; y = v; z = pos; }
        const i = idx(x, y, z);
        const m = cachedMask[i];
        const o = 4 * (u + width * v);
        if (m > 200) {
          rgba[o] = 74; rgba[o + 1] = 84; rgba[o + 2] = 98; rgba[o + 3] = 255;
        } else if (m > 64) {
          const t = cachedBytes[i] / 255;
          if (isIso) {
            if (showWater && t >= 0.5) {
              rgba[o] = 10; rgba[o + 1] = 188; rgba[o + 2] = 224;
            } else if (hasCoupledO2 && showO2Overlay && cachedO2Bytes) {
              const rgb = sampleSpeciesLut('o2', cachedO2Bytes[i] / 255);
              rgba[o] = Math.round(rgb[0]); rgba[o + 1] = Math.round(rgb[1]); rgba[o + 2] = Math.round(rgb[2]);
            } else {
              rgba[o] = 238; rgba[o + 1] = 243; rgba[o + 2] = 247;
            }
            rgba[o + 3] = 255;
          } else {
            const rgb = sampleSpeciesLut(activeFieldId, t);
            rgba[o] = Math.round(rgb[0]); rgba[o + 1] = Math.round(rgb[1]); rgba[o + 2] = Math.round(rgb[2]); rgba[o + 3] = 255;
          }
        } else {
          rgba[o] = 236; rgba[o + 1] = 238; rgba[o + 2] = 240; rgba[o + 3] = 255;
        }
      }
    }

    if (sliceTex.image.width !== width || sliceTex.image.height !== height) sliceTex.dispose();
    sliceTex.image = { data: rgba, width, height };
    sliceTex.needsUpdate = true;

    sliceMesh.geometry.dispose();
    if (sliceAxis === 'x') {
      sliceMesh.geometry = new THREE.PlaneGeometry(W, H);
      sliceMesh.rotation.set(0, Math.PI / 2, 0);
      sliceMesh.position.set(worldPos, 0, 0);
    } else if (sliceAxis === 'y') {
      sliceMesh.geometry = new THREE.PlaneGeometry(L, W);
      sliceMesh.rotation.set(-Math.PI / 2, 0, 0);
      sliceMesh.position.set(0, worldPos, 0);
    } else {
      sliceMesh.geometry = new THREE.PlaneGeometry(L, H);
      sliceMesh.rotation.set(0, 0, 0);
      sliceMesh.position.set(0, 0, worldPos);
    }
  }

  function setStructure(nextStruct) {
    structure = nextStruct;
    twoPhaseMeta = null;
    externalFieldBytes = null;
    slicePos = Math.floor((sliceAxis === 'x' ? structure.L : sliceAxis === 'y' ? structure.H : structure.W) / 2);
    rebuild();
    studio.fit(structure.L, structure.H, structure.W, 'iso');
  }

  function setFieldData(bytes) {
    if (twoPhaseMeta) return;
    externalFieldBytes = bytes;
    if (structure && fieldTex && bytes && bytes.length === structure.L * structure.H * structure.W) {
      cachedBytes.set(bytes);
      updateMistDisplayBytes(bytes);
      fieldTex.image.data.set(mistBytes);
      fieldTex.needsUpdate = true;
      syncSlice();
    }
  }

  function setOptions(opts = {}) {
    let needRebuild = false;
    if (opts.fieldId && opts.fieldId !== activeFieldId) {
      activeFieldId = opts.fieldId;
      externalFieldBytes = null;
      if (!twoPhaseMeta) needRebuild = true;
    }
    if (opts.showSolids !== undefined) showSolids = !!opts.showSolids;
    if (opts.showWater !== undefined) showWater = !!opts.showWater;
    if (opts.showO2Overlay !== undefined) showO2Overlay = !!opts.showO2Overlay;
    if (opts.solidOpacity !== undefined) solidOpacity = Math.max(0, Math.min(1, Number(opts.solidOpacity)));
    if (opts.sliceEnabled !== undefined) sliceEnabled = !!opts.sliceEnabled;
    if (opts.sliceAxis) sliceAxis = opts.sliceAxis;
    if (opts.slicePos !== undefined) slicePos = opts.slicePos;

    if (needRebuild && !twoPhaseMeta) rebuild();
    else syncSlice();
  }

  return {
    studio,
    setStructure,
    setFieldData,
    setTwoPhaseScene,
    setTwoPhaseFrame,
    exitTwoPhaseScene,
    isTwoPhase: () => !!twoPhaseMeta,
    setOptions,
    fitCamera(preset = 'iso') {
      if (twoPhaseMeta) {
        if (twoPhaseMeta.orientation === 'vertical-x') studio.fit(activeDims.H, activeDims.L, activeDims.W, preset);
        else studio.fit(activeDims.L, activeDims.H, activeDims.W, preset);
      } else if (structure) {
        studio.fit(structure.L, structure.H, structure.W, preset);
      }
    },
    render() {
      if (uniforms) uniforms.uTime.value = (performance.now() - startMs) * 0.001;
      studio.render();
    },
  };
}
