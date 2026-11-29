import { mulberry32, shuffleInPlace } from './rng.js';
import { CL_PHASE } from './phases.js';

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
 * Paper-faithful 3D Catalyst Layer (CL) 4-phase reconstruction.
 * Strictly reproduces Li Xing PhD Thesis Chapter 2 (`carbon.c`, `pt.c`, `ionomer.c`, `pore.c`):
 *   1. Disjoint initial carbon support spheres + overlap-constrained carbon cluster growth
 *   2. Random Pt nanoparticle deposition on pore voxels adjacent to carbon
 *   3. Preferential ionomer film adsorption (Pt > Carbon > existing Ionomer) forming
 *      a percolated proton-conducting film
 *   4. MPL/PEM boundary buffer layers + wall boundaries
 *   5. 13-direction local pore diameter d_p(x,y,z) for Knudsen diffusion
 */
export function reconstructCL(params = {}) {
  const L = params.L ?? 40;
  const H = params.H ?? 24;
  const W = params.W ?? 24;
  const dx = params.dx ?? 5e-9; // 5 nm/voxel (mass_transfer.cu L20)
  const radius = params.radius ?? 4;
  const porosity = Math.max(0.25, Math.min(0.65, params.porosity ?? 0.40));
  const ptc = Math.max(0.1, Math.min(1.2, params.ptc ?? 0.60));
  const ic = Math.max(0.15, Math.min(1.2, params.ic ?? 0.45));
  const seed = params.seed ?? 42;
  const bufferLayers = params.bufferLayers ?? 3;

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
  const targetPt = Math.max(12, Math.round(targets.pt * innerCount));
  const targetIonomer = Math.round(targets.ionomer * innerCount);

  const sphereRadius = Math.max(1.5, radius - 0.65);
  const sphereRadius2 = sphereRadius * sphereRadius;
  const stages = [{ name: 'empty', label: '初始化格点', start: 0, end: -1 }];
  const spheres = [];
  let seq = 0;

  const coord = (i) => {
    const x = i % L;
    const yz = (i - x) / L;
    return [x, yz % H, Math.floor(yz / H)];
  };

  const neighbors6 = (i) => {
    const [x, y, z] = coord(i);
    const out = [];
    for (const [ox, oy, oz] of NB6) {
      const nx = x + ox;
      if (nx < x0 || nx >= x1) continue;
      out.push(idx(nx, wrap(y + oy, H), wrap(z + oz, W)));
    }
    return out;
  };

  const randomCenter = () => [
    x0 + Math.floor(rand() * innerWidth),
    Math.floor(rand() * H),
    Math.floor(rand() * W),
  ];

  const sphereVoxels = (cx, cy, cz) => {
    const cells = [];
    const rCeil = Math.ceil(sphereRadius);
    const xmin = Math.max(x0, cx - rCeil);
    const xmax = Math.min(x1 - 1, cx + rCeil);
    for (let x = xmin; x <= xmax; x += 1) {
      for (let oy = -rCeil; oy <= rCeil; oy += 1) {
        const y = wrap(cy + oy, H);
        for (let oz = -rCeil; oz <= rCeil; oz += 1) {
          const z = wrap(cz + oz, W);
          if ((x - cx) ** 2 + oy ** 2 + oz ** 2 <= sphereRadius2) {
            cells.push(idx(x, y, z));
          }
        }
      }
    }
    return cells;
  };

  let carbonPlaced = 0;
  const placeCarbon = (cells) => {
    let added = 0;
    for (const i of cells) {
      if (phase[i] === CL_PHASE.PORE) {
        phase[i] = CL_PHASE.CARBON;
        order[i] = seq++;
        added += 1;
        carbonPlaced += 1;
      }
    }
    return added;
  };

  // Stage 1a: Initial disjoint carbon spheres (carbon.c)
  const initStart = seq;
  const sphereVol = (4 / 3) * Math.PI * sphereRadius ** 3;
  const initialCount = Math.max(4, Math.floor((targetCarbon * 0.22) / sphereVol));
  for (let n = 0; n < initialCount; n += 1) {
    for (let attempt = 0; attempt < 400; attempt += 1) {
      const c = randomCenter();
      const cells = sphereVoxels(...c);
      if (cells.some((i) => phase[i] === CL_PHASE.CARBON)) continue;
      placeCarbon(cells);
      spheres.push({ x: c[0], y: c[1], z: c[2], r: sphereRadius, stage: 'carbon-init' });
      break;
    }
  }
  stages.push({ name: 'carbon-init', label: '初始碳核', start: initStart, end: seq - 1 });

  // Stage 1b: Overlapping carbon skeleton growth
  const growStart = seq;
  let attempts = 0;
  const maxAttempts = Math.max(15000, targetCarbon * 10);
  while (carbonPlaced < targetCarbon && attempts < maxAttempts) {
    attempts += 1;
    const c = randomCenter();
    const cells = sphereVoxels(...c);
    if (!cells.length) continue;
    let overlap = 0;
    for (const i of cells) if (phase[i] === CL_PHASE.CARBON) overlap += 1;
    const overlapRatio = overlap / cells.length;
    if (overlapRatio <= 0.04 || overlapRatio > 0.35) continue;
    const added = placeCarbon(cells);
    if (added > 0) {
      spheres.push({ x: c[0], y: c[1], z: c[2], r: sphereRadius, stage: 'carbon-grow' });
    }
  }
  stages.push({ name: 'carbon-grow', label: '碳骨架生长', start: growStart, end: seq - 1 });

  // Stage 2: Pt nanoparticle deposition on carbon-adjacent pore sites (pt.c)
  const ptStart = seq;
  const ptCandidates = [];
  for (let x = x0; x < x1; x += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let z = 0; z < W; z += 1) {
        const i = idx(x, y, z);
        if (phase[i] !== CL_PHASE.PORE) continue;
        if (neighbors6(i).some((j) => phase[j] === CL_PHASE.CARBON)) {
          ptCandidates.push(i);
        }
      }
    }
  }
  shuffleInPlace(ptCandidates, rand);
  const ptSites = [];
  let ptPlaced = 0;
  for (let pass = 0; pass < 4 && ptPlaced < targetPt; pass += 1) {
    for (const i of ptCandidates) {
      if (ptPlaced >= targetPt || phase[i] !== CL_PHASE.PORE) continue;
      if (pass < 3 && rand() >= 0.38) continue;
      phase[i] = CL_PHASE.PT;
      order[i] = seq++;
      ptPlaced += 1;
      const [px, py, pz] = coord(i);
      ptSites.push({ i, x: px, y: py, z: pz });
    }
  }
  stages.push({ name: 'pt', label: '铂催化剂沉积', start: ptStart, end: seq - 1 });

  // Stage 3: Preferential ionomer film adsorption (ionomer.c: Pt > Carbon > Ionomer)
  const ionStart = seq;
  const carbonSources = [];
  const ptSources = [];
  for (let x = x0; x < x1; x += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let z = 0; z < W; z += 1) {
        const i = idx(x, y, z);
        if (phase[i] === CL_PHASE.CARBON) carbonSources.push(i);
        else if (phase[i] === CL_PHASE.PT) ptSources.push(i);
      }
    }
  }

  let ionPlaced = 0;
  let frontierIonomer = [];
  const ionSites = [];
  const prob = new Int32Array(N);
  let passes = 0;
  while (ionPlaced < targetIonomer && passes < 4000) {
    passes += 1;
    prob.fill(-1);
    // Lower ceiling => higher probability (< 20): Pt (20/500) > Carbon (20/1000) > Ionomer (20/1800)
    for (const i of frontierIonomer) {
      for (const j of neighbors6(i)) {
        if (phase[j] === CL_PHASE.PORE) prob[j] = Math.floor(ionRand() * 1800);
      }
    }
    for (const i of carbonSources) {
      for (const j of neighbors6(i)) {
        if (phase[j] === CL_PHASE.PORE) prob[j] = Math.floor(ionRand() * 1000);
      }
    }
    for (const i of ptSources) {
      for (const j of neighbors6(i)) {
        if (phase[j] === CL_PHASE.PORE) prob[j] = Math.floor(ionRand() * 500);
      }
    }
    const nextFrontier = [];
    for (let x = x0; x < x1 && ionPlaced < targetIonomer; x += 1) {
      for (let y = 0; y < H && ionPlaced < targetIonomer; y += 1) {
        for (let z = 0; z < W && ionPlaced < targetIonomer; z += 1) {
          const i = idx(x, y, z);
          if (phase[i] !== CL_PHASE.PORE || prob[i] < 0 || prob[i] >= 20) continue;
          phase[i] = CL_PHASE.IONOMER;
          order[i] = seq++;
          ionPlaced += 1;
          nextFrontier.push(i);
          ionSites.push(i);
        }
      }
    }
    if (nextFrontier.length) frontierIonomer = nextFrontier;
    else if (passes % 40 === 0 && ionSites.length) frontierIonomer = ionSites;
  }
  stages.push({ name: 'ionomer', label: '离聚物包覆', start: ionStart, end: seq - 1 });

  // Stage 4: Boundary buffers & walls (mass_transfer.cu L140-175)
  const bdStart = seq;
  for (let x = 0; x < L; x += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let z = 0; z < W; z += 1) {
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
  stages.push({ name: 'buffer-wall', label: '边界与缓冲层', start: bdStart, end: seq - 1 });
  stages.push({ name: 'tau', label: '孔径与弛豫时间', start: seq, end: seq - 1 });

  // Stage 5: 13-direction local pore diameter d_p (pore.c)
  const isPore = (x, y, z) => {
    if (x < x0 || x >= x1) return false;
    return phase[idx(x, wrap(y, H), wrap(z, W))] === CL_PHASE.PORE;
  };
  const maxStep = Math.max(L, H, W);
  for (let x = x0; x < x1; x += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let z = 0; z < W; z += 1) {
        const cIdx = idx(x, y, z);
        if (phase[cIdx] !== CL_PHASE.PORE) continue;
        let sum = 0;
        for (const [ox, oy, oz] of DIRS13) {
          let len = 1;
          for (let d = 1; d < maxStep; d += 1) {
            if (!isPore(x + ox * d, y + oy * d, z + oz * d)) break;
            len += 1;
          }
          for (let d = 1; d < maxStep; d += 1) {
            if (!isPore(x - ox * d, y - oy * d, z - oz * d)) break;
            len += 1;
          }
          sum += len;
        }
        poreSize[cIdx] = sum / DIRS13.length;
      }
    }
  }

  // Count actual volume fractions inside [x0, x1)
  const counts = [0, 0, 0, 0];
  for (let x = x0; x < x1; x += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let z = 0; z < W; z += 1) {
        const p = phase[idx(x, y, z)];
        if (p <= 3) counts[p] += 1;
      }
    }
  }

  return {
    L,
    H,
    W,
    dx,
    x0,
    x1,
    phase,
    order,
    poreSize,
    stages,
    spheres,
    ptSites,
    fractions: {
      pore: counts[0] / innerCount,
      ionomer: counts[1] / innerCount,
      carbon: counts[2] / innerCount,
      pt: counts[3] / innerCount,
    },
    targets,
  };
}
