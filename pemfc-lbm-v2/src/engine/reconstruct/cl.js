import { mulberry32, shuffleInPlace } from '../rng.js';
import { CL_PHASE } from '../phases.js';
import { MODEL_SPECS, computeCLPreviewTau } from '../units.js';

const NB6 = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
const DIRS13 = [
  [1, 0, 0], [0, 1, 0], [0, 0, 1],
  [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1],
  [0, 1, 1], [0, 1, -1], [1, 1, 1], [1, -1, 1], [1, 1, -1], [-1, 1, 1],
];

const wrap = (v, n) => ((v % n) + n) % n;

export function targetCLFractions(porosity, ptc, ic) {
  const rhoCarbon = 1800;
  const rhoPt = 21450;
  const rhoIonomer = 2000;
  const carbon = (1 - porosity) /
    (1 + (rhoCarbon * ptc) / rhoPt + (rhoCarbon * ic) / rhoIonomer);
  return {
    carbon,
    pt: (carbon * rhoCarbon * ptc) / rhoPt,
    ionomer: (carbon * rhoCarbon * ic) / rhoIonomer,
    pore: porosity,
  };
}

/**
 * Paper-faithful 4-phase Catalyst Layer (CL) 3D reconstruction (`carbon.c`, `pt.c`,
 * `ionomer.c`, `pore.c`; Li Xing PhD Thesis Ch. 2).
 * Uses surface-frontier queues so even large 160x80x80 (1M voxel) paper RVEs build cleanly.
 */
export function reconstructCL(options = {}) {
  const preset = MODEL_SPECS.cl.presets[options.size || 'demo'] || MODEL_SPECS.cl.presets.demo;
  const L = options.L ?? preset.L;
  const H = options.H ?? preset.H;
  const W = options.W ?? preset.W;
  const dx = options.dx ?? MODEL_SPECS.cl.dxMeters;
  const radius = options.radiusVox ?? preset.radiusVox;
  const porosity = Math.max(0.25, Math.min(0.65, options.porosity ?? preset.porosity));
  const ptc = Math.max(0.10, Math.min(1.20, options.ptc ?? preset.ptc));
  const ic = Math.max(0.15, Math.min(1.20, options.ic ?? preset.ic));
  const bufferLayers = options.bufferLayers ?? preset.bufferLayers ?? 3;
  const seed = options.seed ?? 42;

  const N = L * H * W;
  const idx = (x, y, z) => x + L * (y + H * z);
  const phase = new Uint8Array(N); // 0 = PORE
  const order = new Int32Array(N).fill(-1);
  const poreSize = new Float32Array(N);
  const rand = mulberry32(seed + 303);
  const ionRand = mulberry32(seed + 12345);

  const targets = targetCLFractions(porosity, ptc, ic);
  const x0 = Math.max(1, bufferLayers);
  const x1 = Math.min(L - 1, L - bufferLayers);
  const innerWidth = Math.max(1, x1 - x0);
  const innerCount = innerWidth * H * W;

  const targetCarbon = Math.round(targets.carbon * innerCount);
  const targetPt = Math.max(16, Math.round(targets.pt * innerCount));
  const targetIonomer = Math.round(targets.ionomer * innerCount);

  const sphereRadius = Math.max(1.5, radius - 0.8);
  const rInt = Math.ceil(sphereRadius);
  const r2 = sphereRadius * sphereRadius;
  const sphereOffsets = [];
  for (let oz = -rInt; oz <= rInt; oz += 1) {
    for (let oy = -rInt; oy <= rInt; oy += 1) {
      for (let ox = -rInt; ox <= rInt; ox += 1) {
        if (ox * ox + oy * oy + oz * oz <= r2) sphereOffsets.push([ox, oy, oz]);
      }
    }
  }
  const sphereLen = sphereOffsets.length;

  const stages = [{
    name: 'empty',
    label: '空格点阵',
    start: 0,
    end: -1,
    cap: `初始化 ${L}×${H}×${W} 催化层网格（Δx = ${(dx * 1e9).toFixed(0)} nm），每格点容纳孔隙、离聚物、碳或铂相。`,
  }];
  const spheres = [];
  let seq = 0;
  let carbonPlaced = 0;

  function trySphere(cx, cy, cz, minOverlap, maxOverlap, stageName) {
    let overlap = 0;
    let valid = 0;
    for (let k = 0; k < sphereLen; k += 1) {
      const nx = cx + sphereOffsets[k][0];
      if (nx < x0 || nx >= x1) continue;
      valid += 1;
      const ny = wrap(cy + sphereOffsets[k][1], H);
      const nz = wrap(cz + sphereOffsets[k][2], W);
      if (phase[idx(nx, ny, nz)] === CL_PHASE.CARBON) overlap += 1;
    }
    if (valid === 0) return 0;
    const ratio = overlap / valid;
    if (ratio < minOverlap || ratio > maxOverlap) return 0;

    let added = 0;
    for (let k = 0; k < sphereLen; k += 1) {
      const nx = cx + sphereOffsets[k][0];
      if (nx < x0 || nx >= x1) continue;
      const ny = wrap(cy + sphereOffsets[k][1], H);
      const nz = wrap(cz + sphereOffsets[k][2], W);
      const i = idx(nx, ny, nz);
      if (phase[i] === CL_PHASE.PORE) {
        phase[i] = CL_PHASE.CARBON;
        order[i] = seq++;
        added += 1;
        carbonPlaced += 1;
      }
    }
    if (added > 0) spheres.push({ x: cx, y: cy, z: cz, r: sphereRadius, stage: stageName });
    return added;
  }

  // Stage 1: Initial disjoint carbon spheres (`carbon.c`)
  const initStart = seq;
  const initGoal = Math.round(targetCarbon * 0.22);
  let attempts = 0;
  while (carbonPlaced < initGoal && attempts < 18000) {
    attempts += 1;
    const cx = x0 + Math.floor(rand() * innerWidth);
    const cy = Math.floor(rand() * H);
    const cz = Math.floor(rand() * W);
    trySphere(cx, cy, cz, 0, 0, 'carbon-init');
  }
  stages.push({
    name: 'carbon-init',
    label: '初始碳核',
    start: initStart,
    end: seq - 1,
    cap: `无重叠放置初始碳球核（球半径 ≈ ${sphereRadius.toFixed(1)} 格 = ${(sphereRadius * dx * 1e9).toFixed(0)} nm）。`,
  });

  // Stage 2: Overlapping carbon cluster growth
  const growStart = seq;
  attempts = 0;
  const maxGrow = Math.max(40000, Math.round((targetCarbon / Math.max(1, sphereLen)) * 60));
  while (carbonPlaced < targetCarbon && attempts < maxGrow) {
    attempts += 1;
    const cx = x0 + Math.floor(rand() * innerWidth);
    const cy = Math.floor(rand() * H);
    const cz = Math.floor(rand() * W);
    trySphere(cx, cy, cz, 0.03, 0.28, 'carbon-grow');
  }
  stages.push({
    name: 'carbon-grow',
    label: '碳骨架生长',
    start: growStart,
    end: seq - 1,
    cap: '按受控重叠率继续生长连通碳载体网络（y、z 方向周期边界）。',
  });

  // Stage 3: Pt deposition on carbon-adjacent pore voxels (`pt.c`)
  const ptStart = seq;
  const ptCandidates = [];
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = x0; x < x1; x += 1) {
        const i = idx(x, y, z);
        if (phase[i] !== CL_PHASE.PORE) continue;
        for (let d = 0; d < 6; d += 1) {
          const nx = x + NB6[d][0];
          if (nx < x0 || nx >= x1) continue;
          const j = idx(nx, wrap(y + NB6[d][1], H), wrap(z + NB6[d][2], W));
          if (phase[j] === CL_PHASE.CARBON) {
            ptCandidates.push(i);
            break;
          }
        }
      }
    }
  }
  shuffleInPlace(ptCandidates, rand);
  const ptSites = [];
  let ptPlaced = 0;
  for (let pass = 0; pass < 4 && ptPlaced < targetPt; pass += 1) {
    for (let k = 0; k < ptCandidates.length && ptPlaced < targetPt; k += 1) {
      const i = ptCandidates[k];
      if (phase[i] !== CL_PHASE.PORE) continue;
      if (pass < 3 && rand() >= 0.38) continue;
      phase[i] = CL_PHASE.PT;
      order[i] = seq++;
      ptPlaced += 1;
      const x = i % L;
      const yz = (i - x) / L;
      ptSites.push({ i, x, y: yz % H, z: Math.floor(yz / H) });
    }
  }
  stages.push({
    name: 'pt',
    label: '铂颗粒沉积',
    start: ptStart,
    end: seq - 1,
    cap: `在与碳载体相邻的孔隙表面随机沉积铂催化剂（共 ${ptPlaced} 个 Pt 体素，Pt/C = ${ptc.toFixed(2)}）。`,
  });

  // Stage 4: Fast frontier-based preferential ionomer growth (`ionomer.c`: Pt > Carbon > Ionomer)
  const ionStart = seq;
  // Candidate priority tier: 3 = Pt-adjacent, 2 = Carbon-adjacent, 1 = Ionomer-adjacent
  const tier = new Uint8Array(N);
  const frontier = [];
  const markCandidate = (j, tVal) => {
    if (phase[j] !== CL_PHASE.PORE) return;
    if (tier[j] === 0) frontier.push(j);
    if (tVal > tier[j]) tier[j] = tVal;
  };
  const markNeighbors = (i, tVal) => {
    const x = i % L;
    const yz = (i - x) / L;
    const y = yz % H;
    const z = Math.floor(yz / H);
    for (let d = 0; d < 6; d += 1) {
      const nx = x + NB6[d][0];
      if (nx < x0 || nx >= x1) continue;
      markCandidate(idx(nx, wrap(y + NB6[d][1], H), wrap(z + NB6[d][2], W)), tVal);
    }
  };

  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = x0; x < x1; x += 1) {
        const i = idx(x, y, z);
        if (phase[i] === CL_PHASE.CARBON) markNeighbors(i, 2);
        else if (phase[i] === CL_PHASE.PT) markNeighbors(i, 3);
      }
    }
  }

  // Acceptance probabilities preserving ionomer.c ratio (Pt 4x, Carbon 2x, Ionomer 1x)
  const tierProb = [0, 0.04, 0.08, 0.16];
  let ionPlaced = 0;
  let guard = 0;
  while (ionPlaced < targetIonomer && frontier.length > 0 && guard < 400) {
    guard += 1;
    const nextFrontier = [];
    for (let k = 0; k < frontier.length; k += 1) {
      const i = frontier[k];
      if (phase[i] !== CL_PHASE.PORE) continue;
      if (ionPlaced >= targetIonomer) break;
      if (ionRand() < tierProb[tier[i]]) {
        phase[i] = CL_PHASE.IONOMER;
        order[i] = seq++;
        ionPlaced += 1;
        // Expand frontier to neighbors of newly added ionomer
        const x = i % L;
        const yz = (i - x) / L;
        const y = yz % H;
        const z = Math.floor(yz / H);
        for (let d = 0; d < 6; d += 1) {
          const nx = x + NB6[d][0];
          if (nx < x0 || nx >= x1) continue;
          const j = idx(nx, wrap(y + NB6[d][1], H), wrap(z + NB6[d][2], W));
          if (phase[j] === CL_PHASE.PORE && tier[j] === 0) {
            tier[j] = 1;
            nextFrontier.push(j);
          }
        }
      } else {
        nextFrontier.push(i);
      }
    }
    frontier.length = 0;
    for (let k = 0; k < nextFrontier.length; k += 1) frontier.push(nextFrontier[k]);
  }
  stages.push({
    name: 'ionomer',
    label: '离聚物包覆',
    start: ionStart,
    end: seq - 1,
    cap: `按 Pt > 碳 > 已有离聚物 优先级吸附离聚物形成连续质子传导膜（I/C = ${ic.toFixed(2)}）。`,
  });

  // Stage 5: Buffer & Wall layers (`mass_transfer.cu` L145-174)
  const bdStart = seq;
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < L; x += 1) {
        const i = idx(x, y, z);
        if (x === 0 || x === L - 1) {
          phase[i] = CL_PHASE.WALL;
          order[i] = seq++;
        } else if (x < x0 || x >= x1) {
          phase[i] = CL_PHASE.BUFFER;
          order[i] = seq++;
        }
      }
    }
  }
  stages.push({
    name: 'buffer-wall',
    label: '缓冲与壁面',
    start: bdStart,
    end: seq - 1,
    cap: '两端各留 3 层缓冲与外侧壁面（x=1 恒浓度入口，x=L-1 零通量壁面，y/z 周期）。',
  });

  // Stage 6: 13-direction local pore diameter d_p (`pore.c`)
  const maxRay = Math.min(48, Math.max(L, H, W));
  let dpSum = 0;
  let dpCount = 0;
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = x0; x < x1; x += 1) {
        const cIdx = idx(x, y, z);
        if (phase[cIdx] !== CL_PHASE.PORE) continue;
        let total = 0;
        for (let d = 0; d < 13; d += 1) {
          const ox = DIRS13[d][0];
          const oy = DIRS13[d][1];
          const oz = DIRS13[d][2];
          let len = 1;
          for (let s = 1; s < maxRay; s += 1) {
            const nx = x + ox * s;
            if (nx < x0 || nx >= x1) break;
            if (phase[idx(nx, wrap(y + oy * s, H), wrap(z + oz * s, W))] !== CL_PHASE.PORE) break;
            len += 1;
          }
          for (let s = 1; s < maxRay; s += 1) {
            const nx = x - ox * s;
            if (nx < x0 || nx >= x1) break;
            if (phase[idx(nx, wrap(y - oy * s, H), wrap(z - oz * s, W))] !== CL_PHASE.PORE) break;
            len += 1;
          }
          total += len;
        }
        const dp = total / 13;
        poreSize[cIdx] = dp;
        dpSum += dp;
        dpCount += 1;
      }
    }
  }
  const avgPoreVox = dpCount > 0 ? dpSum / dpCount : 0;
  // Fill buffer poreSize with average pore size (matches mass_transfer.cu L199-218)
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = 1; x < x0; x += 1) poreSize[idx(x, y, z)] = avgPoreVox;
      for (let x = x1; x < L - 1; x += 1) poreSize[idx(x, y, z)] = avgPoreVox;
    }
  }

  stages.push({
    name: 'tau',
    label: '孔径与弛豫 τ',
    start: seq,
    end: seq - 1,
    cap: `完成 13 方向局部孔径计算（平均孔径 ${(avgPoreVox * dx * 1e9).toFixed(1)} nm），映射各孔隙/离聚物格点弛豫时间 τ。`,
  });

  // Compute actual volume fractions inside [x0, x1)
  const counts = [0, 0, 0, 0];
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = x0; x < x1; x += 1) {
        const p = phase[idx(x, y, z)];
        if (p <= 3) counts[p] += 1;
      }
    }
  }

  const out = {
    modelId: 'cl',
    L, H, W, dx,
    x0, x1,
    phase,
    order,
    poreSize,
    avgPoreVox,
    stages,
    spheres,
    ptSites,
    porosity: counts[0] / innerCount,
    targetPorosity: porosity,
    fractions: {
      pore: counts[0] / innerCount,
      ionomer: counts[1] / innerCount,
      carbon: counts[2] / innerCount,
      pt: counts[3] / innerCount,
    },
    targets,
  };
  const preview = computeCLPreviewTau(out);
  out.previewTau = preview.tau;
  out.previewD = preview.D;
  return out;
}
