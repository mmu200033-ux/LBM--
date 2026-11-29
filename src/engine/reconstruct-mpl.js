import { mulberry32 } from './rng.js';
import { MACRO_PHASE } from './phases.js';

const wrap = (v, n) => ((v % n) + n) % n;

/**
 * Paper-faithful 3D Microporous Layer (MPL) reconstruction.
 * Based on `MPL重构.cu`: disjoint seed carbon-black spheres followed by
 * overlap-controlled agglomerate growth to target porosity (~0.45–0.52).
 */
export function reconstructMPL(params = {}) {
  const L = params.L ?? 12;
  const H = params.H ?? 24;
  const W = params.W ?? 24;
  const targetPorosity = Math.max(0.32, Math.min(0.75, params.porosity ?? 0.48));
  const sphereRadius = params.sphereRadius ?? 1.85;
  const seed = params.seed ?? 42;
  const rand = mulberry32(seed + 202);

  const N = L * H * W;
  const phase = new Uint8Array(N); // 0 = GAS
  const idx = (x, y, z) => x + L * (y + H * z);

  const targetSolid = Math.round((1 - targetPorosity) * N);
  const spheres = [];
  let solidCount = 0;
  const rInt = Math.ceil(sphereRadius);
  const r2 = sphereRadius * sphereRadius;

  function sphereCells(cx, cy, cz) {
    const cells = [];
    const xmin = Math.max(0, Math.floor(cx - rInt));
    const xmax = Math.min(L - 1, Math.ceil(cx + rInt));
    for (let x = xmin; x <= xmax; x += 1) {
      for (let oy = -rInt; oy <= rInt; oy += 1) {
        const y = wrap(Math.round(cy) + oy, H);
        for (let oz = -rInt; oz <= rInt; oz += 1) {
          const z = wrap(Math.round(cz) + oz, W);
          const dx = x - cx;
          if (dx * dx + oy * oy + oz * oz <= r2) {
            cells.push(idx(x, y, z));
          }
        }
      }
    }
    return cells;
  }

  function commitSphere(cx, cy, cz, cells, stage) {
    let added = 0;
    for (const i of cells) {
      if (phase[i] === MACRO_PHASE.GAS) {
        phase[i] = MACRO_PHASE.MPL_SOLID;
        added += 1;
      }
    }
    if (added > 0) {
      solidCount += added;
      spheres.push({ x: cx, y: cy, z: cz, r: sphereRadius * 0.9, stage });
    }
    return added;
  }

  // Stage 1: Initial non-overlapping carbon-black seeds (MPL重构.cu L412-430)
  const sphereVol = (4 / 3) * Math.PI * sphereRadius ** 3;
  const seedGoal = Math.max(12, Math.floor((targetSolid * 0.25) / sphereVol));
  for (let n = 0; n < seedGoal; n += 1) {
    for (let attempt = 0; attempt < 200; attempt += 1) {
      const cx = rand() * (L - 1);
      const cy = rand() * H;
      const cz = rand() * W;
      const cells = sphereCells(cx, cy, cz);
      let overlap = 0;
      for (const i of cells) if (phase[i] !== MACRO_PHASE.GAS) overlap += 1;
      if (overlap <= 1) {
        commitSphere(cx, cy, cz, cells, 'seed');
        break;
      }
    }
  }

  // Stage 2: Overlap-controlled agglomerate growth (MPL重构.cu L434-463)
  let attempts = 0;
  const maxAttempts = 8000;
  while (solidCount < targetSolid && attempts < maxAttempts) {
    attempts += 1;
    const cx = rand() * (L - 1);
    const cy = rand() * H;
    const cz = rand() * W;
    const cells = sphereCells(cx, cy, cz);
    if (!cells.length) continue;
    let overlap = 0;
    for (const i of cells) if (phase[i] !== MACRO_PHASE.GAS) overlap += 1;
    const ratio = overlap / cells.length;
    if (ratio >= 0.08 && ratio <= 0.45) {
      commitSphere(cx, cy, cz, cells, 'grow');
    }
  }

  return {
    L,
    H,
    W,
    phase,
    spheres,
    porosity: (N - solidCount) / N,
    targetPorosity,
  };
}
