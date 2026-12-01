/**
 * Loads precomputed LBM / transient evolution caches, converged 4-field multi-physics caches,
 * and RTX 4070 GPU paper-scale structure proxies using native browser `DecompressionStream('gzip')`.
 * Includes LRU cache eviction so switching between large 90-frame GPU volumes stays well within browser RAM.
 */
import { computeCLPreviewTau } from '../engine/units.js';

async function gunzipToUint8Array(arrayBuffer) {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('Browser does not support DecompressionStream("gzip")');
  }
  const ds = new DecompressionStream('gzip');
  const stream = new Blob([arrayBuffer]).stream().pipeThrough(ds);
  const decompressed = await new Response(stream).arrayBuffer();
  return new Uint8Array(decompressed);
}

function lruSet(map, key, val, limit) {
  if (map.has(key)) map.delete(key);
  map.set(key, val);
  while (map.size > limit) {
    const oldest = map.keys().next().value;
    map.delete(oldest);
  }
}

function lruGet(map, key) {
  if (!map.has(key)) return undefined;
  const val = map.get(key);
  map.delete(key);
  map.set(key, val);
  return val;
}

const gpuStructCache = new Map();
const transientCache = new Map();
const multiphysicsCache = new Map();
const twoPhaseCache = new Map();

/**
 * Loads RTX 4070 GPU paper-scale 2x2x2 display structure proxy (`cache/gpu-<model>-struct.json` + `.bin.gz`)
 * carrying full GPU compute dimensions (`gpuL`, `gpuH`, `gpuW`, `gpuVoxels`, `gpuDx`).
 */
export async function loadGpuStructureCache(modelId) {
  if (!['overview', 'ptl', 'cl'].includes(modelId)) return null;
  const cached = lruGet(gpuStructCache, modelId);
  if (cached !== undefined) return cached;
  try {
    const metaResp = await fetch(`cache/gpu-${modelId}-struct.json`, { cache: 'no-cache' });
    if (!metaResp.ok) return null;
    const meta = await metaResp.json();
    const binResp = await fetch(`cache/${meta.binFile}`, { cache: 'no-cache' });
    if (!binResp.ok) return null;
    const rawGz = await binResp.arrayBuffer();
    const allBytes = await gunzipToUint8Array(rawGz);

    const N = meta.L * meta.H * meta.W;
    const phase = allBytes.slice(0, N);
    const ordBuf = allBytes.buffer.slice(allBytes.byteOffset + N, allBytes.byteOffset + N + 2 * N);
    const ordU16 = new Uint16Array(ordBuf);
    const order = new Int32Array(N);
    const maxOrd = Math.max(1, meta.orderScaleMax || 1);
    for (let i = 0; i < N; i += 1) {
      const v = ordU16[i];
      order[i] = v === 0 ? -1 : Math.round(((v - 1) / 65534) * maxOrd);
    }

    const struct = {
      ...meta,
      phase,
      order,
      poreSize: null,
    };
    if (modelId === 'cl') {
      const poreSize = new Float32Array(N);
      const avg = meta.avgPoreVox || 10.0;
      for (let i = 0; i < N; i += 1) {
        if (phase[i] === 0 || phase[i] === 4) poreSize[i] = avg;
      }
      struct.poreSize = poreSize;
      const preview = computeCLPreviewTau(struct);
      struct.previewTau = preview.tau;
      struct.previewD = preview.D;
    }
    lruSet(gpuStructCache, modelId, struct, 3);
    return struct;
  } catch (err) {
    console.warn(`[cache-loader] No GPU structure cache for ${modelId}:`, err);
    return null;
  }
}

/**
 * Loads real 3D D3Q19 Shan-Chen two-phase liquid water breakthrough caches
 * (`cache/[gpu-]<model>-twophase.json` + `.bin.gz`, containing `[solid(N), frame0(N), ...]`).
 */
export async function loadTwoPhaseCache(modelId, size = 'demo') {
  if (!['overview', 'ptl', 'gdl', 'mpl', 'cl'].includes(modelId)) return null;
  const effSize = size === 'gpu' ? 'gpu' : 'demo';
  const key = `${modelId}:${effSize}`;
  const cached = lruGet(twoPhaseCache, key);
  if (cached !== undefined) return cached;

  const prefix = effSize === 'gpu' ? 'gpu-' : '';
  try {
    const metaResp = await fetch(`cache/${prefix}${modelId}-twophase.json`, { cache: 'no-cache' });
    if (!metaResp.ok) {
      if (effSize === 'gpu') return loadTwoPhaseCache(modelId, 'demo');
      return null;
    }
    const meta = await metaResp.json();
    const binResp = await fetch(`cache/${meta.binFile}`, { cache: 'no-cache' });
    if (!binResp.ok) return null;
    const rawGz = await binResp.arrayBuffer();
    const allBytes = await gunzipToUint8Array(rawGz);

    const N = meta.L * meta.H * meta.W;
    const F = meta.frames.length;
    const solid = allBytes.subarray(0, N);
    const hasCoupledO2 = Boolean(
      meta.coupledO2
      && meta.encoding === 'gzip-solid-water-plus-o2-frames'
      && allBytes.length >= (1 + 2 * F) * N,
    );
    const frames = meta.frames.map((fr, idx) => ({
      ...fr,
      bytes: allBytes.subarray((1 + idx) * N, (2 + idx) * N),
      o2Bytes: hasCoupledO2
        ? allBytes.subarray((1 + F + idx) * N, (2 + F + idx) * N)
        : null,
    }));
    const bundle = { ...meta, coupledO2: hasCoupledO2, solid, frames };
    lruSet(twoPhaseCache, key, bundle, 1);
    return bundle;
  } catch (err) {
    console.warn(`[cache-loader] No two-phase cache for ${prefix}${modelId}:`, err);
    return effSize === 'gpu' ? loadTwoPhaseCache(modelId, 'demo') : null;
  }
}

/**
 * Loads transient evolution frames (`cache/[gpu-]<model>-<field>.json` + `.bin.gz`)
 * for O2, H2O, electron, or proton.
 */
export async function loadTransientCache(modelId, fieldId, size = 'demo', seed = 42) {
  if ((size !== 'demo' && size !== 'gpu') || Number(seed) !== 42) return null;
  const key = `${modelId}:${fieldId}:${size}:${seed}`;
  const cached = lruGet(transientCache, key);
  if (cached !== undefined) return cached;

  const prefix = size === 'gpu' ? 'gpu-' : '';
  try {
    const metaResp = await fetch(`cache/${prefix}${modelId}-${fieldId}.json`, { cache: 'no-cache' });
    if (!metaResp.ok) return null;
    const meta = await metaResp.json();
    if (meta.modelId !== modelId || meta.size !== size || Number(meta.seed) !== Number(seed)) {
      return null;
    }

    const binResp = await fetch(`cache/${meta.binFile}`, { cache: 'no-cache' });
    if (!binResp.ok) return null;
    const rawGz = await binResp.arrayBuffer();
    const allBytes = await gunzipToUint8Array(rawGz);

    const frameSize = meta.L * meta.H * meta.W;
    const frames = meta.frames.map((fr, idx) => ({
      ...fr,
      bytes: allBytes.subarray(idx * frameSize, (idx + 1) * frameSize),
    }));

    const bundle = {
      ...meta,
      fieldId,
      vMin: meta.vMin ?? 0,
      vMax: meta.vMax ?? meta.cMax ?? 7.354,
      unit: meta.unit ?? (fieldId === 'o2' ? 'mol/m³' : ''),
      frames,
    };
    lruSet(transientCache, key, bundle, 2);
    return bundle;
  } catch (err) {
    console.warn(`[cache-loader] No transient cache for ${prefix}${modelId}-${fieldId}:`, err);
    return null;
  }
}

export async function loadO2PlaybackCache(modelId, size = 'demo', seed = 42) {
  return loadTransientCache(modelId, 'o2', size, seed);
}

/**
 * Loads converged 4-field coupled caches (`cache/[gpu-]mp-<model>.json` + `.bin.gz`)
 * containing O2, H2O, e- (phi_s), H+ (phi_m) across polarization operating points.
 */
export async function loadMultiphysicsCache(modelId, size = 'demo', seed = 42) {
  if ((size !== 'demo' && size !== 'gpu') || Number(seed) !== 42) return null;
  const key = `${modelId}:${size}:${seed}`;
  const cached = lruGet(multiphysicsCache, key);
  if (cached !== undefined) return cached;

  const prefix = size === 'gpu' ? 'gpu-' : '';
  try {
    const metaResp = await fetch(`cache/${prefix}mp-${modelId}.json`, { cache: 'no-cache' });
    if (!metaResp.ok) return null;
    const meta = await metaResp.json();
    if (meta.modelId !== modelId || meta.size !== size || Number(meta.seed) !== Number(seed)) {
      return null;
    }

    const binResp = await fetch(`cache/${meta.binFile}`, { cache: 'no-cache' });
    if (!binResp.ok) return null;
    const rawGz = await binResp.arrayBuffer();
    const allBytes = await gunzipToUint8Array(rawGz);

    const N = meta.L * meta.H * meta.W;
    const fieldOrder = ['o2', 'h2o', 'electron', 'proton'];
    let offset = 0;

    const points = meta.points.map((pt) => {
      const fields = {};
      for (const fid of fieldOrder) {
        const bytes = allBytes.subarray(offset, offset + N);
        offset += N;
        fields[fid] = {
          ...pt.fields[fid],
          bytes,
        };
      }
      return { ...pt, fields };
    });

    const bundle = { ...meta, points };
    lruSet(multiphysicsCache, key, bundle, 2);
    return bundle;
  } catch (err) {
    console.warn(`[cache-loader] No multiphysics cache for ${prefix}${modelId}:`, err);
    return null;
  }
}
