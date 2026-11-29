import { mulberry32 } from '../rng.js';
import { POROUS_PHASE } from '../phases.js';
import { MODEL_SPECS } from '../units.js';

/**
 * Paper-faithful GDL 3D carbon-fiber discrete voxel reconstruction (`gdl（xin）.c`).
 * - Fibers lie predominantly in the in-plane (y-z) plane with weighted tilt distribution
 *   in the through-plane (x) direction.
 * - Uses exact orthogonal cylinder cross-section rasterization (matching `fill_cylinder`)
 *   until target porosity is reached.
 * - Records voxel creation `order` and `stages` for interactive build animation.
 */
export function reconstructGDL(options = {}) {
  const preset = MODEL_SPECS.gdl.presets[options.size || 'demo'] || MODEL_SPECS.gdl.presets.demo;
  const L = options.L ?? preset.L;
  const H = options.H ?? preset.H;
  const W = options.W ?? preset.W;
  const dx = options.dx ?? MODEL_SPECS.gdl.dxMeters;
  const fiberDiameter = options.fiberDiameterVox ?? preset.fiberDiameterVox;
  const targetPorosity = Math.max(0.45, Math.min(0.92, options.porosity ?? preset.porosity));
  const seed = options.seed ?? 42;

  const rand = mulberry32(seed + 101);
  const N = L * H * W;
  const phase = new Uint8Array(N); // 0 = PORE
  const order = new Int32Array(N).fill(-1);
  const idx = (x, y, z) => x + L * (y + H * z);

  // Tilt distribution matching `gdl（xin）.c` (weighted magnitude + symmetric sign)
  const tiltDegs = options.tiltDegs || [10.0, 20.0, 30.0];
  const tiltProbs = options.tiltProbs || [0.55, 0.35, 0.10];
  const sampleTiltRad = () => {
    const u = rand();
    let acc = 0;
    let deg = tiltDegs[0];
    for (let k = 0; k < tiltDegs.length; k += 1) {
      acc += tiltProbs[k];
      if (u <= acc) { deg = tiltDegs[k]; break; }
    }
    const sign = rand() < 0.5 ? 1 : -1;
    return (sign * deg * Math.PI) / 180;
  };

  function clipLineToBox(p0, d) {
    let tMin = -1e9;
    let tMax = 1e9;
    const bounds = [[0, L], [0, H], [0, W]];
    for (let a = 0; a < 3; a += 1) {
      const o = p0[a];
      const dir = d[a];
      const [lo, hi] = bounds[a];
      if (Math.abs(dir) < 1e-8) {
        if (o < lo || o > hi) return null;
      } else {
        let t1 = (lo - o) / dir;
        let t2 = (hi - o) / dir;
        if (t1 > t2) [t1, t2] = [t2, t1];
        tMin = Math.max(tMin, t1);
        tMax = Math.min(tMax, t2);
        if (tMin > tMax) return null;
      }
    }
    return [tMin, tMax];
  }

  const radius = fiberDiameter * 0.5;
  const r2 = radius * radius;
  const targetSolid = Math.round((1 - targetPorosity) * N);
  const stages = [{ name: 'empty', label: '空格点阵', start: 0, end: -1, cap: `初始化 ${L}×${H}×${W} 三维网格，格点间距 Δx = ${(dx * 1e6).toFixed(1)} μm。` }];
  const fibers = [];

  let solidCount = 0;
  let seq = 0;
  const halfGoal = Math.round(targetSolid * 0.5);
  let stage1End = -1;
  const maxAttempts = 6000;

  for (let attempt = 0; attempt < maxAttempts && solidCount < targetSolid; attempt += 1) {
    const cx = rand() * L;
    const cy = rand() * H;
    const cz = rand() * W;
    const yaw = rand() * Math.PI * 2;
    const tilt = sampleTiltRad();
    const cosT = Math.cos(tilt);
    const dirX = Math.sin(tilt);
    const dirY = cosT * Math.cos(yaw);
    const dirZ = cosT * Math.sin(yaw);

    const clipped = clipLineToBox([cx, cy, cz], [dirX, dirY, dirZ]);
    if (!clipped) continue;
    const [tMin, tMax] = clipped;
    if (tMax - tMin < Math.max(6, radius * 2)) continue;

    const x0 = cx + tMin * dirX;
    const y0 = cy + tMin * dirY;
    const z0 = cz + tMin * dirZ;
    const x1 = cx + tMax * dirX;
    const y1 = cy + tMax * dirY;
    const z1 = cz + tMax * dirZ;

    const vx = x1 - x0;
    const vy = y1 - y0;
    const vz = z1 - z0;
    const invLen2 = 1 / Math.max(1e-8, vx * vx + vy * vy + vz * vz);

    const minX = Math.max(0, Math.floor(Math.min(x0, x1) - radius));
    const maxX = Math.min(L - 1, Math.ceil(Math.max(x0, x1) + radius));
    const minY = Math.max(0, Math.floor(Math.min(y0, y1) - radius));
    const maxY = Math.min(H - 1, Math.ceil(Math.max(y0, y1) + radius));
    const minZ = Math.max(0, Math.floor(Math.min(z0, z1) - radius));
    const maxZ = Math.min(W - 1, Math.ceil(Math.max(z0, z1) + radius));

    let added = 0;
    for (let z = minZ; z <= maxZ; z += 1) {
      const pz = z + 0.5 - z0;
      for (let y = minY; y <= maxY; y += 1) {
        const py = y + 0.5 - y0;
        for (let x = minX; x <= maxX; x += 1) {
          const i = idx(x, y, z);
          if (phase[i] !== POROUS_PHASE.PORE) continue;
          const px = x + 0.5 - x0;
          let t = (px * vx + py * vy + pz * vz) * invLen2;
          if (t < 0) t = 0;
          else if (t > 1) t = 1;
          const rx = px - t * vx;
          const ry = py - t * vy;
          const rz = pz - t * vz;
          if (rx * rx + ry * ry + rz * rz <= r2) {
            phase[i] = POROUS_PHASE.SOLID;
            order[i] = seq++;
            added += 1;
          }
        }
      }
    }

    if (added > 0) {
      solidCount += added;
      fibers.push({ x0, y0, z0, x1, y1, z1, radius });
      if (stage1End < 0 && solidCount >= halfGoal) {
        stage1End = seq - 1;
      }
    }
  }

  const split = stage1End >= 0 ? stage1End : Math.max(0, Math.floor(seq / 2) - 1);
  stages.push({
    name: 'fiber-skeleton',
    label: '初始纤维骨架',
    start: 0,
    end: split,
    cap: `按 gdl（xin）.c 倾角分布（±10°/20°/30°）随机放置直径 ${fiberDiameter} 格的圆柱碳纤维，搭建主骨架。`,
  });
  stages.push({
    name: 'fiber-densify',
    label: '致密化至目标孔隙率',
    start: split + 1,
    end: seq - 1,
    cap: `继续填充交错纤维直至孔隙率收敛至 ${(((N - solidCount) / N) * 100).toFixed(1)}%（目标 ${(targetPorosity * 100).toFixed(0)}%）。`,
  });

  return {
    modelId: 'gdl',
    L, H, W, dx,
    phase,
    order,
    stages,
    fibers,
    poreSize: null,
    porosity: (N - solidCount) / N,
    targetPorosity,
    fractions: {
      pore: (N - solidCount) / N,
      solid: solidCount / N,
    },
  };
}
