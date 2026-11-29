/**
 * Worker thread executing one real 3D D3Q19 Shan-Chen MCMP two-phase LBM scene (60 long frames):
 *   - 'gdl'      : Thesis Fig. 3-2(a) — bottom inlet -> hydrophobic carbon fibers -> top spherical droplets
 *   - 'mpl'      : Thesis Fig. 3-4(a) & 3-6(a) — dense hydrophobic carbon-black MPL + macro-cracks -> crack breakthrough droplets
 *   - 'cl'       : Thesis Fig. 4-2 — in-situ reaction nucleation in small pores -> coalescence -> front buffer breakthrough droplets
 *   - 'overview' : Half-rib / half-channel full-stack — CL water -> under-rib flooding -> open gas-channel droplet emergence
 */
import { parentPort, workerData } from 'node:worker_threads';
import fs from 'node:fs/promises';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { gzipSync } from 'node:zlib';

import { mulberry32 } from '../src/engine/rng.js';
import { CL_PHASE, PTL_PHASE } from '../src/engine/phases.js';
import { reconstructCL } from '../src/engine/reconstruct/cl.js';
import { reconstructPTL } from '../src/engine/reconstruct/ptl.js';
import { solveCLCoupled } from '../src/engine/coupled-solver.js';
import { createShanChenTwoPhaseSolver } from '../src/engine/twophase-sc.js';

const { sceneId, cacheDir } = workerData;

function placeCarbonFibers(solid, L, H, W, x0, x1, targetSolidFrac, fiberDiam, rand, yMin = 0, yMax = H) {
  const idx = (x, y, z) => x + L * (y + H * z);
  const r = fiberDiam * 0.5;
  const r2 = r * r;
  const vol = (x1 - x0) * (yMax - yMin) * W;
  const targetSolid = Math.round(targetSolidFrac * vol);
  const numLayers = Math.max(4, Math.floor((x1 - x0) / 3));
  const perLayerTarget = Math.ceil(targetSolid / numLayers);
  let placed = 0;

  for (let lay = 0; lay < numLayers; lay += 1) {
    const xCenter = x0 + 1.5 + lay * ((x1 - x0 - 3) / Math.max(1, numLayers - 1));
    let layPlaced = 0;
    for (let att = 0; att < 380 && layPlaced < perLayerTarget; att += 1) {
      const cy = yMin + rand() * (yMax - yMin);
      const cz = rand() * W;
      const ang = rand() * Math.PI;
      const dy = Math.cos(ang);
      const dz = Math.sin(ang);
      const tiltX = (rand() - 0.5) * 0.15;

      const steps = Math.ceil(Math.max(H, W) * 1.6);
      for (let s = -steps / 2; s <= steps / 2; s += 0.65) {
        const px = xCenter + s * tiltX;
        const py = ((cy + s * dy) % H + H) % H;
        const pz = ((cz + s * dz) % W + W) % W;
        if (py < yMin - 2 || py > yMax + 2) continue;
        const xa = Math.max(x0, Math.floor(px - r));
        const xb = Math.min(x1 - 1, Math.ceil(px + r));
        for (let x = xa; x <= xb; x += 1) {
          const dx = x + 0.5 - px;
          for (let oy = -2; oy <= 2; oy += 1) {
            const y = ((Math.floor(py) + oy) % H + H) % H;
            if (y < yMin || y >= yMax) continue;
            const ddy = Math.min(Math.abs(y + 0.5 - py), H - Math.abs(y + 0.5 - py));
            for (let oz = -2; oz <= 2; oz += 1) {
              const z = ((Math.floor(pz) + oz) % W + W) % W;
              const ddz = Math.min(Math.abs(z + 0.5 - pz), W - Math.abs(z + 0.5 - pz));
              if (dx * dx + ddy * ddy + ddz * ddz <= r2) {
                const i = idx(x, y, z);
                if (!solid[i]) {
                  solid[i] = 1;
                  layPlaced += 1;
                  placed += 1;
                }
              }
            }
          }
        }
      }
    }
  }
  return placed;
}

function buildGdlTwoPhaseGeometry(seed = 42) {
  // Unified horizontal layout matching Section 01 (100x60x60 -> aspect 1.67:1) & H2O transient (right -> left):
  //   x = 0..19  (26%, LEFT)   : Open Gas Channel / Buffer space for emerging spherical droplets
  //   x = 20..71 (68%, MIDDLE) : Hydrophobic GDL carbon fibers (theta = 120°, porosity ~0.70)
  //   x = 72..75 (6%, RIGHT)   : CL water supply face (right -> left flow, identical to vapor diffusion!)
  const L = 76; const H = 46; const W = 46;
  const solid = new Uint8Array(L * H * W);
  const rand = mulberry32(seed + 701);
  const xBuf0 = 0; const xBuf1 = 20;
  const xGdl0 = 20; const xGdl1 = 72;
  const placed = placeCarbonFibers(solid, L, H, W, xGdl0, xGdl1, 0.30, 3.0, rand);
  const gdlVol = (xGdl1 - xGdl0) * H * W;
  return { L, H, W, solid, xPorous0: xGdl0, xPorous1: xGdl1, xBuf0, xBuf1, porosity: 1 - placed / gdlVol };
}

function buildMplTwoPhaseGeometry(seed = 42) {
  // Unified horizontal layout matching Section 01 (80x52x52 -> aspect 1.54:1) & H2O transient (right -> left):
  //   x = 0..19  (26%, LEFT)   : Open Gas Channel / Buffer space for crack breakthrough droplets
  //   x = 20..71 (68%, MIDDLE) : Dense hydrophobic carbon-black MPL + 2 through-plane macro-cracks
  //   x = 72..75 (6%, RIGHT)   : CL water supply face (right -> left!)
  const L = 76; const H = 46; const W = 46;
  const N = L * H * W;
  const solid = new Uint8Array(N);
  const idx = (x, y, z) => x + L * (y + H * z);
  const rand = mulberry32(seed + 919);

  const xBuf0 = 0; const xBuf1 = 20;
  const xMpl0 = 20; const xMpl1 = 72;
  const mplVol = (xMpl1 - xMpl0) * H * W;
  const targetSolid = Math.round(0.49 * mplVol);
  let placed = 0;
  const centers = [];

  for (let att = 0; att < 7500 && placed < targetSolid; att += 1) {
    const rad = 2.1 + rand() * 1.1;
    let cx; let cy; let cz;
    if (centers.length < 44 || rand() < 0.28) {
      cx = xMpl0 + rad * 0.6 + rand() * (xMpl1 - xMpl0 - rad * 1.2);
      cy = rand() * H;
      cz = rand() * W;
    } else {
      const p = centers[Math.floor(rand() * centers.length)];
      const theta = rand() * Math.PI * 2;
      const phi = Math.acos(2 * rand() - 1);
      const dist = (p.r + rad) * (0.76 + rand() * 0.18);
      cx = p.x + dist * Math.sin(phi) * Math.cos(theta);
      cy = ((p.y + dist * Math.sin(phi) * Math.sin(theta)) % H + H) % H;
      cz = ((p.z + dist * Math.cos(phi)) % W + W) % W;
      if (cx < xMpl0 + 1 || cx > xMpl1 - 1) continue;
    }
    const rInt = Math.ceil(rad);
    const r2 = rad * rad;
    let added = 0;
    for (let oz = -rInt; oz <= rInt; oz += 1) {
      const z = ((Math.round(cz) + oz) % W + W) % W;
      for (let oy = -rInt; oy <= rInt; oy += 1) {
        const y = ((Math.round(cy) + oy) % H + H) % H;
        for (let ox = -rInt; ox <= rInt; ox += 1) {
          const x = Math.round(cx) + ox;
          if (x < xMpl0 || x >= xMpl1) continue;
          if (ox * ox + oy * oy + oz * oz <= r2) {
            const i = idx(x, y, z);
            if (!solid[i]) { solid[i] = 1; added += 1; placed += 1; }
          }
        }
      }
    }
    if (added > 0) centers.push({ x: cx, y: cy, z: cz, r: rad });
  }

  // Carve 2 authentic through-plane macro-cracks (running right -> left from xMpl1 to xMpl0)
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      const dCrack1 = Math.abs((y - 22) * 0.85 - (z - 23) * 0.52);
      const inSeg1 = y >= 10 && y <= 36 && z >= 10 && z <= 36;
      const dCrack2 = Math.abs((y - 30) * 0.45 + (z - 17) * 0.89);
      const inSeg2 = y >= 19 && y <= 39 && z >= 8 && z <= 27;
      const w1 = 1.9 + 0.35 * Math.sin(z * 0.16);
      const w2 = 1.7;
      if ((inSeg1 && dCrack1 <= w1) || (inSeg2 && dCrack2 <= w2)) {
        for (let x = xMpl0; x < xMpl1; x += 1) {
          const i = idx(x, y, z);
          if (solid[i]) { solid[i] = 0; placed -= 1; }
        }
      }
    }
  }

  return { L, H, W, solid, xPorous0: xMpl0, xPorous1: xMpl1, xBuf0, xBuf1, porosity: 1 - placed / mplVol };
}

function buildPtlTwoPhaseGeometry(seed = 42) {
  // Directly uses OUR project's `reconstructPTL` generator at exact GDL 200 μm : MPL 30 μm = 20 : 3 (Δx = 3.333 μm):
  //   x = 0..17  (18 vox, 60 μm, LEFT)   : Open Gas Channel (spherical droplets emerge ONLY here after exiting GDL!)
  //   x = 18..77 (60 vox, 200 μm, MIDDLE): Project GDL Carbon Fibers (solid=1, θ=120°)
  //   x = 78..86 (9 vox, 30 μm, RIGHT)   : Project Cracked MPL Carbon-Black Layer (solid=2, θ=135°)
  //   x = 87..89 (3 vox, FAR RIGHT)      : CL liquid water supply face (right -> left continuous transport!)
  const L = 90; const H = 44; const W = 44;
  const xBuf0 = 0; const xBuf1 = 18;
  const xGdl0 = 18; const xMpl0 = 78;
  const xMpl1 = 87;
  const ptl = reconstructPTL({
    L: xMpl1 - xGdl0, // 69 vox = 60 GDL + 9 MPL (exact 20:3)
    H, W,
    LxGdl: xMpl0 - xGdl0, // 60 vox
    fiberDiameterVox: 3.1,
    mplSphereRadiusVox: 1.5,
    porosityGdl: 0.72,
    porosityMpl: 0.48,
    seed,
  });

  const N = L * H * W;
  const solid = new Uint8Array(N);
  const idx = (x, y, z) => x + L * (y + H * z);
  const pIdx = (x, y, z) => x + ptl.L * (y + H * z);
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let px = 0; px < ptl.L; px += 1) {
        const p = ptl.phase[pIdx(px, y, z)];
        if (p === PTL_PHASE.GDL_FIBER) solid[idx(xGdl0 + px, y, z)] = 1;
        else if (p === PTL_PHASE.MPL_SOLID) solid[idx(xGdl0 + px, y, z)] = 2;
      }
    }
  }

  return {
    L, H, W, solid,
    xPorous0: xGdl0,
    xPorous1: xMpl1,
    xBuf0,
    xBuf1,
    xMpl0,
    porosity: ptl.porosity,
  };
}

function buildClTwoPhaseGeometry(seed = 42) {
  // Directly embeds OUR project's exact `reconstructCL({ size: 'demo', seed: 42 })` (80x40x40, Δx = 5 nm)
  // and drives in-situ water nucleation strictly from OUR project's converged 4-field `solveCLCoupled`
  // electrochemical ORR + electro-osmotic water generation source `rhsH2O` (highest on the right PEM side!):
  //   x = 0..20  (21 vox, LEFT)   : Open MPL exit buffer for emerging spherical droplets
  //   x = 21..94 (74 vox, MIDDLE) : Project exact CL microstructure (cl.x = 3..76, 97.6% pore connectivity)
  //   x = 95     (1 vox, RIGHT)   : Impermeable PEM membrane wall
  const cl = reconstructCL({ size: 'demo', seed });
  const coupled = solveCLCoupled(cl, { T: 348, RH: 0.90, P_atm: 1.40, phiMPem: 0.55, computeEffectiveProps: false });
  const rawSrc = coupled.fields.h2o.source;

  const xBuf1 = 21;
  const clSpan = cl.x1 - cl.x0; // 77 - 3 = 74 voxels
  const L = xBuf1 + clSpan + 1; // 96
  const H = cl.H; // 40
  const W = cl.W; // 40
  const N = L * H * W;
  const solid = new Uint8Array(N);
  const idx = (x, y, z) => x + L * (y + H * z);
  const clIdx = (x, y, z) => x + cl.L * (y + H * z);

  // Copy exact project CL solid matrix (carbon + Pt + ionomer = solid, gas pore = fluid) + right PEM wall
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      solid[idx(L - 1, y, z)] = 1; // Closed PEM membrane wall
      for (let cx = cl.x0; cx < cl.x1; cx += 1) {
        const p = cl.phase[clIdx(cx, y, z)];
        solid[idx(xBuf1 + (cx - cl.x0), y, z)] = p === CL_PHASE.PORE ? 0 : 1;
      }
    }
  }

  // Project real 4-field `solveCLCoupled` water generation source from active ionomer voxels into adjacent open CL pores
  const poreSrc = new Float64Array(N);
  const E6 = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let cx = cl.x0; cx < cl.x1; cx += 1) {
        const s = rawSrc[clIdx(cx, y, z)];
        if (s <= 0) continue;
        const x = xBuf1 + (cx - cl.x0);
        const adj = [];
        for (const [dx, dy, dz] of E6) {
          const nx = x + dx;
          if (nx < xBuf1 || nx >= L - 1) continue;
          const ny = (y + dy + H) % H;
          const nz = (z + dz + W) % W;
          const j = idx(nx, ny, nz);
          if (!solid[j]) adj.push(j);
        }
        if (adj.length === 0) {
          // If ionomer sits 1 voxel deeper than pore surface, desorb into nearest radius-2 open pore
          for (let oz = -2; oz <= 2; oz += 1) {
            for (let oy = -2; oy <= 2; oy += 1) {
              for (let ox = -2; ox <= 2; ox += 1) {
                const nx = x + ox;
                if (nx < xBuf1 || nx >= L - 1) continue;
                const ny = (y + oy + H) % H;
                const nz = (z + oz + W) % W;
                const j = idx(nx, ny, nz);
                if (!solid[j]) adj.push(j);
              }
            }
          }
        }
        if (adj.length > 0) {
          const share = s / adj.length;
          for (const j of adj) poreSrc[j] += share;
        }
      }
    }
  }

  // Compute 92nd percentile of non-zero real pore sources for clean, stable Shan-Chen lattice scaling
  const nonZero = [];
  for (let i = 0; i < N; i += 1) if (poreSrc[i] > 0) nonZero.push(poreSrc[i]);
  nonZero.sort((a, b) => a - b);
  const p92 = nonZero.length > 0 ? nonZero[Math.floor(nonZero.length * 0.92)] : 1.0;

  const sourceRate = new Float32Array(N);
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = xBuf1; x < L - 1; x += 1) {
        const i = idx(x, y, z);
        if (solid[i]) continue;
        // Real 4-field ORR + electro-osmotic source at project TPB sites (strongly PEM-side dominant: ~91% in right 40%)
        const norm = poreSrc[i] > 0 ? Math.min(1.6, Math.pow(poreSrc[i] / Math.max(1e-30, p92), 0.52)) : 0;
        // Gentle PEM-boundary electro-osmotic hydration on pores touching the right PEM wall
        const pemProx = x >= L - 8 ? 0.0014 * ((x - (L - 8)) / 7) : 0;
        sourceRate[i] = 0.0046 * norm + pemProx;
      }
    }
  }

  return {
    L, H, W, solid, sourceRate,
    xPorous0: xBuf1,
    xPorous1: L - 1,
    xBuf0: 0,
    xBuf1,
    porosity: cl.porosity,
  };
}

function buildOverviewTwoPhaseGeometry(seed = 42) {
  // Full-stack Half-Rib / Half-Channel two-phase cell (72 x 42 x 32):
  //   x = 0..21  : Bottom half (y < 21) = Solid Bipolar Plate Rib; Top half (y >= 21) = Open Gas Flow Channel
  //   x = 22..55 : Hydrophobic GDL carbon fibers (compressed slightly under Rib y < 21, open ~70% under Channel!)
  //   x = 56..63 : MPL + CL water generation / supply reservoir
  //   x = 64..71 : Solid PEM membrane wall
  const L = 72; const H = 42; const W = 32;
  const N = L * H * W;
  const solid = new Uint8Array(N);
  const idx = (x, y, z) => x + L * (y + H * z);
  const rand = mulberry32(seed + 557);

  const xGdl0 = 22;
  const xMpl0 = 56;
  const xPem0 = 64;
  const halfRibY = 21;

  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < xGdl0; x += 1) {
        if (y < halfRibY) solid[idx(x, y, z)] = 1; // Solid Bipolar Plate Rib
      }
      for (let x = xPem0; x < L; x += 1) {
        solid[idx(x, y, z)] = 1; // Impervious PEM membrane
      }
    }
  }

  // Reconstruct crisp straight hydrophobic GDL fibers across xGdl0..xMpl0 (slightly denser under clamped Rib!)
  placeCarbonFibers(solid, L, H, W, xGdl0, xMpl0, 0.34, 2.8, rand, 0, halfRibY);
  placeCarbonFibers(solid, L, H, W, xGdl0, xMpl0, 0.28, 2.8, rand, halfRibY, H);

  return { L, H, W, solid, xPorous0: xGdl0, xPorous1: xPem0, xBuf0: 0, xBuf1: xGdl0, xMpl0, halfRibY };
}

function measureBufferLiquidFrac(solver, x0, x1, yMin = 0, yMax = solver.H) {
  const { L, H, W, rho1, rho2, solid } = solver;
  const idx = (x, y, z) => x + L * (y + H * z);
  let tot = 0;
  let liq = 0;
  for (let z = 0; z < W; z += 1) {
    for (let y = yMin; y < yMax; y += 1) {
      for (let x = x0; x < x1; x += 1) {
        const i = idx(x, y, z);
        if (solid[i]) continue;
        tot += 1;
        if (rho1[i] > rho2[i]) liq += 1;
      }
    }
  }
  return tot > 0 ? liq / tot : 0;
}

async function runScene() {
  const t0 = performance.now();
  let geom;
  let solver;
  let maxSteps;
  let targetBufFrac;
  let contactAngleDeg;
  let orientation = 'horizontal';
  let scaleFactorLu = 150;
  let title = '';
  let subtitle = '';
  let dxMeters = 2.4e-6;
  let xSat0; let xSat1;
  let bufCheckFn;

  if (sceneId === 'ptl') {
    geom = buildPtlTwoPhaseGeometry(42);
    contactAngleDeg = 120; // GDL carbon fibers 120°, thin bonded MPL carbon-black 135°
    orientation = 'horizontal';
    dxMeters = 200e-6 / 60; // Exact GDL 200 μm (60 vox) : MPL 30 μm (9 vox) = 20 : 3
    scaleFactorLu = 150;
    title = 'GDL + MPL (PTL) 复合层连续排水与流道成滴（基于本项目微结构）';
    subtitle = '直接采用本项目 GDL (200μm, 120°) + MPL (30μm, 135°) 复合重构微结构 · 右侧 CL 进水 → MPL 薄层微裂缝 → 连续穿透 GDL 碳纤维 → 左侧流道突破成滴';
    xSat0 = geom.xPorous0;
    xSat1 = geom.xPorous1;
    solver = createShanChenTwoPhaseSolver({
      L: geom.L, H: geom.H, W: geom.W,
      solid: geom.solid,
      g12: 1.92,
      contactAngleDeg: 120,
      contactAngleDeg2: 135,
      periodicX: false, periodicY: true, periodicZ: true,
      bcX0: { type: 'outflow', rho1: 0.04, rho2: 0.96, preserveLiquid: true },
      bcXL: { type: 'dirichlet', rho1: 1.38, rho2: 0.02, ux: -0.028 },
      bodyForceX: -0.0044,
      bodyForceXRange: [geom.xBuf1 - 1, geom.L], // ZERO body force in left open channel -> pure spherical droplets ONLY outside GDL!
    });
    solver.initialize((x) => (x >= geom.xPorous1 - 2 ? [1.18, 0.02] : [0.04, 0.96]));
    maxSteps = 4500;
    targetBufFrac = 0.11;
    bufCheckFn = () => measureBufferLiquidFrac(solver, 2, geom.xBuf1 - 1);
  } else if (sceneId === 'gdl') {
    geom = buildGdlTwoPhaseGeometry(42);
    contactAngleDeg = 120;
    orientation = 'horizontal'; // Unified horizontal right->left matching Section 01 & vapor diffusion!
    dxMeters = 2.0e-6;
    scaleFactorLu = 150;
    title = 'GDL 液态水毛细突破与球形液滴（论文图 3-2a）';
    subtitle = 'D3Q19 Shan-Chen 两相流 · 接触角 120° · 右侧 CL 进水 → 纤维大孔指进 → 左侧流道缓冲层长出球形液滴';
    xSat0 = geom.xPorous0;
    xSat1 = geom.xPorous1;
    solver = createShanChenTwoPhaseSolver({
      L: geom.L, H: geom.H, W: geom.W,
      solid: geom.solid,
      g12: 1.92,
      contactAngleDeg,
      periodicX: false, periodicY: true, periodicZ: true,
      bcX0: { type: 'outflow', rho1: 0.04, rho2: 0.96, preserveLiquid: true },
      bcXL: { type: 'dirichlet', rho1: 1.32, rho2: 0.02, ux: -0.016 },
      bodyForceX: -0.00205,
      bodyForceXRange: [geom.xBuf1 - 1, geom.L], // ZERO force inside left open channel buffer -> pure spherical droplets!
    });
    solver.initialize((x) => (x >= geom.xPorous1 - 2 ? [1.18, 0.02] : [0.04, 0.96]));
    maxSteps = 2800;
    targetBufFrac = 0.145;
    bufCheckFn = () => measureBufferLiquidFrac(solver, 2, geom.xBuf1 - 1);
  } else if (sceneId === 'mpl') {
    geom = buildMplTwoPhaseGeometry(42);
    contactAngleDeg = 135;
    orientation = 'horizontal'; // Unified horizontal right->left matching Section 01 & vapor diffusion!
    dxMeters = 1.0e-6;
    scaleFactorLu = 150;
    title = 'MPL 微孔层裂缝导流与液滴突破（论文图 3-6a）';
    subtitle = 'D3Q19 Shan-Chen 两相流 · 接触角 135° · 右侧 CL 进水 → 致密微孔拒水 / 裂缝导流 → 左侧出口成滴突破';
    xSat0 = geom.xPorous0;
    xSat1 = geom.xPorous1;
    solver = createShanChenTwoPhaseSolver({
      L: geom.L, H: geom.H, W: geom.W,
      solid: geom.solid,
      g12: 1.92,
      contactAngleDeg,
      periodicX: false, periodicY: true, periodicZ: true,
      bcX0: { type: 'outflow', rho1: 0.04, rho2: 0.96, preserveLiquid: true },
      bcXL: { type: 'dirichlet', rho1: 1.32, rho2: 0.02, ux: -0.015 },
      bodyForceX: -0.00185,
      bodyForceXRange: [geom.xBuf1 - 1, geom.L],
    });
    solver.initialize((x) => (x >= geom.xPorous1 - 2 ? [1.18, 0.02] : [0.04, 0.96]));
    maxSteps = 2800;
    targetBufFrac = 0.115;
    bufCheckFn = () => measureBufferLiquidFrac(solver, 2, geom.xBuf1 - 1);
  } else if (sceneId === 'cl') {
    geom = buildClTwoPhaseGeometry(42);
    contactAngleDeg = 128; // Hydrophobic CL nanopores (128°) on exact project `reconstructCL` microstructure!
    orientation = 'horizontal';
    dxMeters = 5.0e-9;
    scaleFactorLu = 140;
    title = 'CL 液态水原位生水、聚并与 MPL 界面突破（基于本项目四场数据）';
    subtitle = '直接采用本项目 CL 重构微结构与四场耦合产水源项 S_water（PEM 侧高过电位优先积水 → 孔隙聚并向左传输 → MPL 界面突破成滴），采用 Shan-Chen 等值面可视化';
    xSat0 = geom.xPorous0;
    xSat1 = geom.xPorous1;
    solver = createShanChenTwoPhaseSolver({
      L: geom.L, H: geom.H, W: geom.W,
      solid: geom.solid,
      g12: 1.92,
      contactAngleDeg,
      periodicX: false, periodicY: true, periodicZ: true,
      bcX0: { type: 'outflow', rho1: 0.04, rho2: 0.96, preserveLiquid: true },
      bcXL: { type: 'wall' },
      sourceRate: geom.sourceRate,
      bodyForceX: -0.0032,
      bodyForceXRange: [geom.xPorous0 - 1, geom.xPorous1], // ZERO force in left MPL exit buffer -> smooth droplets!
    });
    solver.initialize(() => [0.04, 0.96]);
    maxSteps = 5400;
    targetBufFrac = 0.085;
    bufCheckFn = () => measureBufferLiquidFrac(solver, 2, geom.xBuf1 - 1);
  } else {
    geom = buildOverviewTwoPhaseGeometry(42);
    contactAngleDeg = 120;
    orientation = 'horizontal';
    dxMeters = 5.0e-6;
    scaleFactorLu = 150;
    title = '全栈半脊/半沟液态水淹与流道成滴';
    subtitle = 'D3Q19 Shan-Chen 两相流 · 接触角 120° · 右侧 CL 产水 → 下半区脊下积聚水淹 → 上半区流道口突破成滴 → 动态准稳态排水';
    xSat0 = geom.xPorous0;
    xSat1 = geom.xPorous1;
    const src = new Float32Array(geom.L * geom.H * geom.W);
    const idx = (x, y, z) => x + geom.L * (y + geom.H * z);
    for (let z = 0; z < geom.W; z += 1) {
      for (let y = 0; y < geom.H; y += 1) {
        for (let x = geom.xMpl0; x < geom.xPorous1; x += 1) {
          if (!geom.solid[idx(x, y, z)]) src[idx(x, y, z)] = 0.022;
        }
      }
    }
    solver = createShanChenTwoPhaseSolver({
      L: geom.L, H: geom.H, W: geom.W,
      solid: geom.solid,
      g12: 1.92,
      contactAngleDeg,
      periodicX: false, periodicY: false, periodicZ: true,
      bcX0: { type: 'outflow', rho1: 0.04, rho2: 0.96, preserveLiquid: true },
      bcXL: { type: 'wall' },
      sourceRate: src,
      bodyForceX: -0.00185,
      bodyForceXRange: [geom.xBuf1 - 1, geom.xPorous1], // ZERO force inside open gas channel -> pure spherical droplet!
    });
    solver.initialize((x) => (x >= geom.xMpl0 && x < geom.xPorous1 ? [1.22, 0.02] : [0.04, 0.96]));
    maxSteps = 3800;
    targetBufFrac = 0.11;
    bufCheckFn = () => measureBufferLiquidFrac(solver, 2, geom.xBuf1 - 1, geom.halfRibY, geom.H);
  }

  // Capture dense real LBM snapshots every 30 steps until true quasi-steady plateau (|ΔS_w| over 360 steps < 0.9%)!
  const rawSnapshots = [];
  const stride = 30;
  const plateauWindow = 12; // 12 * 30 = 360 LBM steps
  const plateauTol = 0.009; // < 0.9% porous saturation drift over 360 steps => dynamic quasi-steady plateau
  const maxBufCap = sceneId === 'cl' ? 0.22 : 0.24;
  const minSteadySteps = sceneId === 'cl' ? 2400 : 2100;
  const pushSnap = () => {
    const diag = solver.diagnostics(xSat0, xSat1);
    const bufFrac = bufCheckFn();
    const prevIdx = Math.max(0, rawSnapshots.length - plateauWindow);
    const satDrift = rawSnapshots.length >= plateauWindow
      ? Math.abs(diag.totalSaturation - rawSnapshots[prevIdx].totalSat)
      : 1.0;
    rawSnapshots.push({
      step: solver.t,
      totalSat: Number(diag.totalSaturation.toFixed(4)),
      gasLiquidRatio: Number(diag.gasLiquidAreaRatio.toFixed(4)),
      bufFrac: Number(bufFrac.toFixed(4)),
      satDrift: Number(satDrift.toFixed(4)),
      satAlongX: diag.satAlongX,
      bytes: solver.captureLiquidBytes(),
    });
    return { bufFrac, satDrift };
  };

  pushSnap();
  let reachedPlateau = false;
  for (let s = stride; s <= maxSteps; s += stride) {
    solver.step(stride);
    const { bufFrac: bf, satDrift } = pushSnap();
    if (s % 420 === 0) {
      const last = rawSnapshots[rawSnapshots.length - 1];
      parentPort.postMessage({
        log: `  [${sceneId}] step=${s} sat=${(last.totalSat * 100).toFixed(1)}% ΔS360=${(satDrift * 100).toFixed(2)}% bufDroplet=${(bf * 100).toFixed(2)}% (${((performance.now() - t0) / 1000).toFixed(1)}s)`,
      });
    }
    if (bf >= targetBufFrac && s >= minSteadySteps && satDrift < plateauTol) {
      reachedPlateau = true;
      break;
    }
    if (bf >= maxBufCap && s >= minSteadySteps) {
      reachedPlateau = satDrift < 0.018;
      break;
    }
  }

  // Sample 60 evenly spaced real LBM frames (~11.4s smooth evolution at 1.0x!)
  const targetFrames = Math.min(60, rawSnapshots.length);
  const chosen = [];
  for (let f = 0; f < targetFrames; f += 1) {
    const idxSnap = Math.round((f / Math.max(1, targetFrames - 1)) * (rawSnapshots.length - 1));
    chosen.push(rawSnapshots[idxSnap]);
  }

  const N = geom.L * geom.H * geom.W;
  const raw = new Uint8Array((1 + chosen.length) * N);
  raw.set(geom.solid, 0);
  for (let f = 0; f < chosen.length; f += 1) {
    raw.set(chosen[f].bytes, (1 + f) * N);
  }
  const gz = gzipSync(raw, { level: 6 });
  const binFile = `${sceneId}-twophase.bin.gz`;
  const metaFile = `${sceneId}-twophase.json`;
  await fs.writeFile(path.join(cacheDir, binFile), gz);

  const meta = {
    version: 2,
    modelId: sceneId,
    L: geom.L,
    H: geom.H,
    W: geom.W,
    dx: dxMeters,
    orientation,
    contactAngleDeg,
    gammaLu: 0.137,
    g12: 1.92,
    reachedPlateau,
    title,
    subtitle,
    xPorous0: geom.xPorous0,
    xPorous1: geom.xPorous1,
    xBuf0: geom.xBuf0,
    xBuf1: geom.xBuf1,
    xMpl0: geom.xMpl0 ?? null,
    halfRibY: geom.halfRibY ?? null,
    binFile,
    encoding: 'gzip-solid-plus-uint8-frames',
    wallMs: Math.round(performance.now() - t0),
    frames: chosen.map((sn) => ({
      step: sn.step,
      luLabel: `${(sn.step * scaleFactorLu).toLocaleString('en-US')} lu`,
      totalSat: sn.totalSat,
      gasLiquidRatio: sn.gasLiquidRatio,
      bufFrac: sn.bufFrac,
      satDrift: sn.satDrift,
      breakthrough: sn.bufFrac > 0.004,
      quasiSteady: sn.bufFrac > 0.004 && sn.step >= minSteadySteps && sn.satDrift < 0.015,
      primary: sn.satAlongX,
    })),
  };
  await fs.writeFile(path.join(cacheDir, metaFile), JSON.stringify(meta));
  const last = chosen[chosen.length - 1];
  parentPort.postMessage({
    done: true,
    sceneId,
    summary: `saved ${metaFile} + ${binFile} (${chosen.length} frames, steps=${last.step}, sat=${(last.totalSat * 100).toFixed(1)}%, ΔS360=${(last.satDrift * 100).toFixed(2)}%, bufDroplet=${(last.bufFrac * 100).toFixed(2)}%, plateau=${reachedPlateau}, ${(gz.length / 1024).toFixed(0)} KB gz, ${((performance.now() - t0) / 1000).toFixed(1)}s)`,
  });
}

runScene().catch((err) => {
  parentPort.postMessage({ error: String(err.stack || err) });
  process.exit(1);
});
