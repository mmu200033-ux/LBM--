/**
 * Loads precomputed LBM / transient evolution caches & converged 4-field multi-physics
 * caches using native browser `DecompressionStream('gzip')` (zero external dependencies).
 */

async function gunzipToUint8Array(arrayBuffer) {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('Browser does not support DecompressionStream("gzip")');
  }
  const ds = new DecompressionStream('gzip');
  const stream = new Blob([arrayBuffer]).stream().pipeThrough(ds);
  const decompressed = await new Response(stream).arrayBuffer();
  return new Uint8Array(decompressed);
}

const transientCache = new Map();
const multiphysicsCache = new Map();
const twoPhaseCache = new Map();

/**
 * Loads real 3D D3Q19 Shan-Chen two-phase liquid water breakthrough caches
 * (`cache/<model>-twophase.json` + `.bin.gz`, containing `[solid(N), frame0(N), ...]`).
 */
export async function loadTwoPhaseCache(modelId) {
  if (!['overview', 'ptl', 'gdl', 'mpl', 'cl'].includes(modelId)) return null;
  if (twoPhaseCache.has(modelId)) return twoPhaseCache.get(modelId);
  try {
    const metaResp = await fetch(`cache/${modelId}-twophase.json`, { cache: 'no-cache' });
    if (!metaResp.ok) {
      twoPhaseCache.set(modelId, null);
      return null;
    }
    const meta = await metaResp.json();
    const binResp = await fetch(`cache/${meta.binFile}`, { cache: 'no-cache' });
    if (!binResp.ok) return null;
    const rawGz = await binResp.arrayBuffer();
    const allBytes = await gunzipToUint8Array(rawGz);

    const N = meta.L * meta.H * meta.W;
    const solid = allBytes.subarray(0, N);
    const frames = meta.frames.map((fr, idx) => ({
      ...fr,
      bytes: allBytes.subarray((1 + idx) * N, (2 + idx) * N),
    }));
    const bundle = { ...meta, solid, frames };
    twoPhaseCache.set(modelId, bundle);
    return bundle;
  } catch (err) {
    console.warn(`[cache-loader] No two-phase cache for ${modelId}:`, err);
    return null;
  }
}

/**
 * Loads transient evolution frames (`cache/<model>-<field>.json` + `.bin.gz`)
 * for O2, H2O, electron, or proton.
 */
export async function loadTransientCache(modelId, fieldId, size = 'demo', seed = 42) {
  if (size !== 'demo' || Number(seed) !== 42) return null;
  const key = `${modelId}:${fieldId}:${size}:${seed}`;
  if (transientCache.has(key)) return transientCache.get(key);

  try {
    const metaResp = await fetch(`cache/${modelId}-${fieldId}.json`, { cache: 'no-cache' });
    if (!metaResp.ok) {
      transientCache.set(key, null);
      return null;
    }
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
    transientCache.set(key, bundle);
    return bundle;
  } catch (err) {
    console.warn(`[cache-loader] No transient cache for ${modelId}-${fieldId}:`, err);
    return null;
  }
}

export async function loadO2PlaybackCache(modelId, size = 'demo', seed = 42) {
  return loadTransientCache(modelId, 'o2', size, seed);
}

/**
 * Loads converged 4-field coupled caches (`cache/mp-<model>.json` + `.bin.gz`)
 * containing O2, H2O, e- (phi_s), H+ (phi_m) across polarization operating points.
 */
export async function loadMultiphysicsCache(modelId, size = 'demo', seed = 42) {
  if (size !== 'demo' || Number(seed) !== 42) return null;
  const key = `${modelId}:${size}:${seed}`;
  if (multiphysicsCache.has(key)) return multiphysicsCache.get(key);

  try {
    const metaResp = await fetch(`cache/mp-${modelId}.json`, { cache: 'no-cache' });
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
    multiphysicsCache.set(key, bundle);
    return bundle;
  } catch (err) {
    console.warn(`[cache-loader] No multiphysics cache for ${modelId}:`, err);
    return null;
  }
}
