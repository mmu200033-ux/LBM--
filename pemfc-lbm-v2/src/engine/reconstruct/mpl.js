import { mulberry32 } from '../rng.js';
import { POROUS_PHASE } from '../phases.js';
import { MODEL_SPECS } from '../units.js';

const wrap = (v, n) => ((v % n) + n) % n;

/**
 * Paper-faithful MPL 3D hydrophobic carbon-black agglomerate reconstruction (`MPL重构.cu`).
 * - Stage 1: Disjoint seed carbon-black spheres (`lap <= 1`).
 * - Stage 2: Overlap-controlled agglomerate growth (`overlapRatio in [0.08, 0.38]`)
 *   with y/z periodic wrapping until target porosity (~48%) is reached.
 */
export function reconstructMPL(options = {}) {
  const preset = MODEL_SPECS.mpl.presets[options.size || 'demo'] || MODEL_SPECS.mpl.presets.demo;
  const L = options.L ?? preset.L;
  const H = options.H ?? preset.H;
  const W = options.W ?? preset.W;
  const dx = options.dx ?? MODEL_SPECS.mpl.dxMeters;
  const radius = options.sphereRadiusVox ?? preset.sphereRadiusVox;
  const targetPorosity = Math.max(0.30, Math.min(0.75, options.porosity ?? preset.porosity));
  const seed = options.seed ?? 42;

  const rand = mulberry32(seed + 202);
  const N = L * H * W;
  const phase = new Uint8Array(N); // 0 = PORE
  const order = new Int32Array(N).fill(-1);
  const idx = (x, y, z) => x + L * (y + H * z);

  // Precompute spherical offset template for fast rasterization
  const rInt = Math.ceil(radius);
  const r2 = radius * radius;
  const offsets = [];
  for (let oz = -rInt; oz <= rInt; oz += 1) {
    for (let oy = -rInt; oy <= rInt; oy += 1) {
      for (let ox = -rInt; ox <= rInt; ox += 1) {
        if (ox * ox + oy * oy + oz * oz <= r2) offsets.push([ox, oy, oz]);
      }
    }
  }
  const sphereCellCount = offsets.length;
  const targetSolid = Math.round((1 - targetPorosity) * N);
  const stages = [{ name: 'empty', label: '空格点阵', start: 0, end: -1, cap: `初始化 ${L}×${H}×${W} 微孔层网格，格点间距 Δx = ${(dx * 1e9).toFixed(0)} nm。` }];

  let solidCount = 0;
  let seq = 0;
  const spheres = [];

  function testAndCommit(cx, cy, cz, minOverlap, maxOverlap, stageName) {
    let overlap = 0;
    let validCount = 0;
    for (let k = 0; k < sphereCellCount; k += 1) {
      const nx = cx + offsets[k][0];
      if (nx < 0 || nx >= L) continue;
      validCount += 1;
      const ny = wrap(cy + offsets[k][1], H);
      const nz = wrap(cz + offsets[k][2], W);
      if (phase[idx(nx, ny, nz)] !== POROUS_PHASE.PORE) overlap += 1;
    }
    if (validCount === 0) return 0;
    const ratio = overlap / validCount;
    if (ratio < minOverlap || ratio > maxOverlap) return 0;

    let added = 0;
    for (let k = 0; k < sphereCellCount; k += 1) {
      const nx = cx + offsets[k][0];
      if (nx < 0 || nx >= L) continue;
      const ny = wrap(cy + offsets[k][1], H);
      const nz = wrap(cz + offsets[k][2], W);
      const i = idx(nx, ny, nz);
      if (phase[i] === POROUS_PHASE.PORE) {
        phase[i] = POROUS_PHASE.SOLID;
        order[i] = seq++;
        added += 1;
      }
    }
    if (added > 0) {
      solidCount += added;
      spheres.push({ x: cx, y: cy, z: cz, r: radius, stage: stageName });
    }
    return added;
  }

  // Stage 1: Initial non-overlapping carbon-black seeds (MPL重构.cu L412-430)
  const seedStart = seq;
  const seedGoalSolid = Math.round(targetSolid * 0.25);
  let attempts = 0;
  while (solidCount < seedGoalSolid && attempts < 25000) {
    attempts += 1;
    const cx = Math.floor(rand() * L);
    const cy = Math.floor(rand() * H);
    const cz = Math.floor(rand() * W);
    testAndCommit(cx, cy, cz, 0, 0.02, 'seed');
  }
  stages.push({
    name: 'mpl-seed',
    label: '初始碳黑核',
    start: seedStart,
    end: seq - 1,
    cap: `按 MPL重构.cu 无重叠规则生成初始疏水碳黑粒子核（球径 ${(radius * 2 * dx * 1e9).toFixed(0)} nm）。`,
  });

  // Stage 2: Overlap-controlled agglomerate growth (MPL重构.cu L434-463)
  const growStart = seq;
  attempts = 0;
  const maxGrowAttempts = Math.max(40000, Math.round((targetSolid / Math.max(1, sphereCellCount)) * 45));
  while (solidCount < targetSolid && attempts < maxGrowAttempts) {
    attempts += 1;
    const cx = Math.floor(rand() * L);
    const cy = Math.floor(rand() * H);
    const cz = Math.floor(rand() * W);
    testAndCommit(cx, cy, cz, 0.08, 0.42, 'grow');
  }
  stages.push({
    name: 'mpl-grow',
    label: '聚集体生长',
    start: growStart,
    end: seq - 1,
    cap: `按受控重叠率生长碳黑聚集体（y/z 周期边界），最终孔隙率 ${(((N - solidCount) / N) * 100).toFixed(1)}%。`,
  });

  return {
    modelId: 'mpl',
    L, H, W, dx,
    phase,
    order,
    stages,
    spheres,
    poreSize: null,
    porosity: (N - solidCount) / N,
    targetPorosity,
    fractions: {
      pore: (N - solidCount) / N,
      solid: solidCount / N,
    },
  };
}
