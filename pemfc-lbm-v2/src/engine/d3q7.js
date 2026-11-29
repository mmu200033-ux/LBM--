import { CL_PHASE, POROUS_PHASE, PTL_PHASE, OVERVIEW_PHASE } from './phases.js';

export const E7 = Object.freeze([
  [0, 0, 0],
  [1, 0, 0], [-1, 0, 0],
  [0, 1, 0], [0, -1, 0],
  [0, 0, 1], [0, 0, -1],
]);
export const W7 = Object.freeze([1 / 4, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8]);
export const OPP7 = Object.freeze([0, 2, 1, 4, 3, 6, 5]);
export const SUBSTEPS = Object.freeze(['stream', 'bounce', 'inlet', 'macro', 'reaction', 'collide']);

const R_GAS = 8.314;
const FARADAY = 96485;
const CS2 = 0.25;
const wrap = (v, n) => ((v % n) + n) % n;

/**
 * Paper-faithful D3Q7 MRT Oxygen Transport & Reaction Solver.
 * Supports three physically unified modes on the same 6-substep LBM kernel:
 *  1. `cl` (Δx = 5 nm, mass_transfer.cu):
 *     - Bosanquet Knudsen + molecular diffusivity in pores (`poreSize`)
 *     - Water-uptake diffusivity in ionomer (`RH`)
 *     - Exact Pore <-> Ionomer conjugate interface (`Hi`, `kis`)
 *     - Butler-Volmer O2 sink at Pt-adjacent ionomer sites (`eta`, `i0`, `cRef`)
 *     - Supports both reaction mode (`outletMode: 'zeroFlux'`) and Deff mode (`outletMode: 'dirichlet'`)
 *  2. `gdl` / `mpl` (pure porous diffusion for D_eff & 3D concentration field):
 *     - Constant pore diffusivity D0 -> chosen lattice tau (default ~1.0)
 *     - Bounce-back on solid fibers / carbon-black spheres
 *     - Dirichlet cIn at x=0 and cOut at x=L-1 to compute exact steady D_eff / D0
 *  3. `overview` (Δx = 2.5 μm, homogenized multi-layer stack):
 *     - Real voxelized GDL fibers (`D_gdl_pore`), homogenized MPL (`D_eff_mpl`),
 *       homogenized CL (`D_eff_cl` + volumetric ORR sink), zero-flux PEM & Bipolar Plate Ribs
 *     - Under-channel (y >= halfRibY) fixed cIn vs Under-rib (y < halfRibY) zero-flux at x = xGdl0!
 */
export function createD3Q7O2Solver(structure, options = {}) {
  const { L, H, W, dx, phase, modelId } = structure;
  const N = L * H * W;
  const idx = (x, y, z) => x + L * (y + H * z);

  const params = {
    dt: options.dt ?? (modelId === 'cl' ? 1e-11 : 1.0),
    T: options.T ?? 348.0,
    RH: options.RH ?? 1.0,
    cIn: options.cIn ?? 7.354,
    cOut: options.cOut ?? 0.0,
    eta: options.eta ?? 0.30,
    D0: options.D0 ?? 5.0e-5,
    bulkD: options.bulkD ?? 2.84e-5,
    kis: options.kis ?? 1.0e-2,
    Hi: options.Hi ?? 1.5,
    i0: options.i0 ?? 1.5e-3,
    cRef: options.cRef ?? 40.0,
    // SI molar mass of O2 = 0.032 kg/mol (note: mass_transfer.cu L356 wrote 32.0 g/mol; using SI 0.032 gives real D_Kn ~ 4e-6 m^2/s)
    molarMass: options.molarMass ?? 0.032,
    reactionEnabled: options.reactionEnabled ?? (modelId === 'cl' || modelId === 'overview'),
    outletMode: options.outletMode ?? (modelId === 'cl' || modelId === 'overview' ? 'zeroFlux' : 'dirichlet'),
    // Optional BGK comparison mode (when true, sets tau4 = tau so MRT === BGK exactly!)
    useBGK: options.useBGK ?? false,
    // For overview cross-scale coupling: dimensionless D_eff / D_bulk ratios from RVE runs
    dEffRatioMPL: options.dEffRatioMPL ?? 0.16,
    dEffRatioCL: options.dEffRatioCL ?? 0.10,
    overviewRxnRate: options.overviewRxnRate ?? 0.018, // lattice volumetric consumption rate in homogenized CL
    tauBulkPorous: options.tauBulkPorous ?? 1.05,
    clampNegative: options.clampNegative ?? true,
    linearInit: options.linearInit ?? false,
  };

  // 1. Identify fluid mask, active-node compact index list, and precomputed neighbors
  const fluid = new Uint8Array(N);
  const activeNodes = [];
  const solidNodes = [];
  const nbr = new Int32Array(7 * N).fill(-1);
  const ptCount = new Uint8Array(N);
  const reactiveNodes = [];

  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < L; x += 1) {
        const i = idx(x, y, z);
        const p = phase[i];
        let isF = false;
        if (modelId === 'cl') {
          isF = p === CL_PHASE.PORE || p === CL_PHASE.IONOMER || p === CL_PHASE.BUFFER;
        } else if (modelId === 'gdl' || modelId === 'mpl') {
          isF = p === POROUS_PHASE.PORE;
        } else if (modelId === 'ptl') {
          isF = p === PTL_PHASE.PORE;
        } else if (modelId === 'overview') {
          // V1: Flow channel is geometry-only; active O2 domain starts at GDL (x >= xGdl0) through MPL & CL!
          const inActiveX = x >= structure.zones.xGdl0 && x < structure.zones.xPem0;
          isF = inActiveX && (p === OVERVIEW_PHASE.PORE || p === OVERVIEW_PHASE.MPL_HOMOG || p === OVERVIEW_PHASE.CL_HOMOG);
        }
        fluid[i] = isF ? 1 : 0;
        if (isF) activeNodes.push(i);
        else solidNodes.push(i);

        for (let k = 0; k < 7; k += 1) {
          const nx = x + E7[k][0];
          if (nx < 0 || nx >= L) continue;
          // Overview uses zero-flux mirror y-boundaries (y=0, y=H-1) for half-rib/half-channel symmetry, periodic z;
          // RVE models use periodic y & z boundaries.
          let ny = y + E7[k][1];
          if (modelId === 'overview') {
            if (ny < 0 || ny >= H) continue;
          } else {
            ny = wrap(ny, H);
          }
          const nz = wrap(z + E7[k][2], W);
          nbr[k * N + i] = idx(nx, ny, nz);
        }
      }
    }
  }
  const activeIdx = Int32Array.from(activeNodes);
  const solidIdx = Int32Array.from(solidNodes);

  // Precompute active nodes sitting on open outer symmetry y-boundaries (Overview y=0 / y=H-1)
  const yBotActive = [];
  const yTopActive = [];
  if (modelId === 'overview') {
    for (let z = 0; z < W; z += 1) {
      for (let x = structure.zones.xGdl0; x < structure.zones.xPem0; x += 1) {
        const i0 = idx(x, 0, z);
        if (fluid[i0]) yBotActive.push(i0);
        const i1 = idx(x, H - 1, z);
        if (fluid[i1]) yTopActive.push(i1);
      }
    }
  }
  const yBotIdx = Int32Array.from(yBotActive);
  const yTopIdx = Int32Array.from(yTopActive);

  // Precompute transport properties D[i], tau[i], and reactive site list
  const D = new Float64Array(N);
  const tau = new Float64Array(N);
  const c = new Float64Array(N);
  const src = new Float64Array(N);
  const f = new Float64Array(7 * N);
  const g = new Float64Array(7 * N);

  const lam = 0.043 + 17.18 * params.RH - 39.85 * params.RH ** 2 + 36.0 * params.RH ** 3;
  const dIonomer = 1.14698e-10 * Math.pow(Math.max(0.05, lam), 0.708);

  if (modelId === 'cl') {
    const scale = params.dt / (dx * dx * CS2);
    for (let a = 0; a < activeIdx.length; a += 1) {
      const i = activeIdx[a];
      const p = phase[i];
      let diff = 0;
      if (p === CL_PHASE.PORE) {
        const dp = Math.max(1e-6, structure.poreSize?.[i] ?? 1);
        const dKn = (1 / 3) * Math.sqrt((8 * R_GAS * params.T) / (Math.PI * params.molarMass)) * dp * dx;
        diff = 1 / (1 / dKn + 1 / params.bulkD);
      } else if (p === CL_PHASE.IONOMER) {
        diff = dIonomer;
      } else if (p === CL_PHASE.BUFFER) {
        diff = params.D0;
      }
      D[i] = diff;
      tau[i] = Math.max(0.500001, 0.5 + diff * scale);

      if (p === CL_PHASE.IONOMER) {
        let cnt = 0;
        for (let k = 1; k < 7; k += 1) {
          const j = nbr[k * N + i];
          if (j >= 0 && phase[j] === CL_PHASE.PT) cnt += 1;
        }
        ptCount[i] = cnt;
        if (cnt > 0) reactiveNodes.push(i);
      }
    }
  } else if (modelId === 'gdl' || modelId === 'mpl') {
    const dLat = CS2 * (params.tauBulkPorous - 0.5);
    for (let a = 0; a < activeIdx.length; a += 1) {
      const i = activeIdx[a];
      D[i] = dLat;
      tau[i] = params.tauBulkPorous;
    }
  } else if (modelId === 'ptl') {
    const dBulkLat = CS2 * (params.tauBulkPorous - 0.5);
    const xMpl0 = structure.zones?.xMpl0 ?? Math.floor(L * 0.72);
    const mplFactor = options.ptlMplDiffRatio ?? 0.36;
    for (let a = 0; a < activeIdx.length; a += 1) {
      const i = activeIdx[a];
      const x = i % L;
      const dLat = x >= xMpl0 ? Math.max(0.025, dBulkLat * mplFactor) : dBulkLat;
      D[i] = dLat;
      tau[i] = Math.max(0.54, 0.5 + dLat / CS2);
    }
  } else if (modelId === 'overview') {
    const dBulkLat = CS2 * (params.tauBulkPorous - 0.5);
    for (let a = 0; a < activeIdx.length; a += 1) {
      const i = activeIdx[a];
      const p = phase[i];
      let dLat = dBulkLat;
      if (p === OVERVIEW_PHASE.MPL_HOMOG) dLat = Math.max(0.015, dBulkLat * params.dEffRatioMPL);
      else if (p === OVERVIEW_PHASE.CL_HOMOG) {
        dLat = Math.max(0.012, dBulkLat * params.dEffRatioCL);
        reactiveNodes.push(i);
      }
      D[i] = dLat;
      tau[i] = Math.max(0.51, 0.5 + dLat / CS2);
    }
  }
  const reactiveIdx = Int32Array.from(reactiveNodes);

  // Precompute inlet/outlet boundary voxel indices
  const inletX = modelId === 'cl' ? 1 : modelId === 'overview' ? structure.zones.xGdl0 : 0;
  const outletX = modelId === 'cl' ? L - 2 : modelId === 'overview' ? structure.zones.xPem0 - 1 : L - 1;
  const inletNodes = [];
  const outletNodes = [];
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      const iIn = idx(inletX, y, z);
      if (fluid[iIn]) {
        // Overview: under-channel (y >= halfRibY) gets Dirichlet cIn; under-rib (y < halfRibY) is zero-flux!
        if (modelId !== 'overview' || y >= structure.zones.halfRibY) {
          inletNodes.push(iIn);
        }
      }
      const iOut = idx(outletX, y, z);
      if (fluid[iOut]) outletNodes.push(iOut);
    }
  }
  const inletIdx = Int32Array.from(inletNodes);
  const outletIdx = Int32Array.from(outletNodes);

  // Precompute conjugate interface links for CL (avoids branch checks on non-interface nodes!)
  const isCL = modelId === 'cl';
  const interfaceTerm = (-1 / params.kis) * CS2 * (dx / params.dt);
  const invHi = 1 / params.Hi;
  const conjDenom = interfaceTerm - invHi - 1;
  const conjP2I_a = (interfaceTerm - invHi + 1) / conjDenom;
  const conjP2I_b = (-2 * invHi) / conjDenom;
  const conjI2P_a = (interfaceTerm + invHi - 1) / conjDenom;
  const conjI2P_b = -2 / conjDenom;

  let t = 0;
  let substep = 0;
  let lastSubstep = -1;
  let stepInletAdded = 0;
  let stepOutletRemoved = 0;
  let stepConsumed = 0;

  const currentBuffer = () => (substep === 0 ? f : g);

  function reset() {
    t = 0;
    substep = 0;
    lastSubstep = -1;
    stepInletAdded = 0;
    stepOutletRemoved = 0;
    stepConsumed = 0;
    f.fill(0);
    g.fill(0);
    c.fill(0);
    src.fill(0);

    // Optional linear concentration ramp warm-start (dramatically accelerates pure-diffusion D_eff convergence!)
    if (params.linearInit) {
      const span = Math.max(1, outletX - inletX);
      for (let a = 0; a < activeIdx.length; a += 1) {
        const i = activeIdx[a];
        const x = i % L;
        const frac = Math.max(0, Math.min(1, (x - inletX) / span));
        const c0 = params.cIn + (params.cOut - params.cIn) * frac;
        c[i] = c0;
        for (let k = 0; k < 7; k += 1) {
          f[k * N + i] = W7[k] * c0;
          g[k * N + i] = W7[k] * c0;
        }
      }
    }
    // For overview geometry-only flow channel (x < xGdl0, PORE): show constant inlet gas cIn for visual clarity
    if (modelId === 'overview') {
      const xGdl0 = structure.zones.xGdl0;
      for (let z = 0; z < W; z += 1) {
        for (let y = 0; y < H; y += 1) {
          for (let x = 0; x < xGdl0; x += 1) {
            const i = idx(x, y, z);
            if (phase[i] === OVERVIEW_PHASE.PORE) c[i] = params.cIn;
          }
        }
      }
    }
  }

  // ---- Substep 0: Streaming (+ exact Pore <-> Ionomer conjugate interface in CL) ----
  function stream() {
    g.fill(0);
    for (let a = 0; a < activeIdx.length; a += 1) {
      const i = activeIdx[a];
      g[i] = f[i];
      const pI = phase[i];
      for (let k = 1; k < 7; k += 1) {
        const j = nbr[k * N + i];
        if (j < 0) continue;
        let val = f[k * N + i];
        if (isCL) {
          const pJ = phase[j];
          if ((pI === CL_PHASE.PORE || pI === CL_PHASE.BUFFER) && pJ === CL_PHASE.IONOMER) {
            val = conjP2I_a * f[OPP7[k] * N + j] + conjP2I_b * val;
          } else if (pI === CL_PHASE.IONOMER && (pJ === CL_PHASE.PORE || pJ === CL_PHASE.BUFFER)) {
            val = conjI2P_a * f[OPP7[k] * N + j] + conjI2P_b * val;
          }
        }
        g[k * N + j] = val;
      }
    }
  }

  // ---- Substep 1: Bounce-Back on Solid & Non-Fluid Walls ----
  function bounce() {
    // Bounce from solid nodes back to neighboring active fluid nodes
    for (let s = 0; s < solidIdx.length; s += 1) {
      const i = solidIdx[s];
      for (let k = 1; k < 7; k += 1) {
        const srcNode = nbr[OPP7[k] * N + i];
        if (srcNode >= 0 && fluid[srcNode]) {
          g[OPP7[k] * N + srcNode] = g[k * N + i];
        }
      }
    }
    // Also bounce back domain outer x-edges if active fluid sits directly on x=0 or x=L-1 (e.g. GDL/MPL)
    if (inletX === 0 && params.outletMode === 'zeroFlux') {
      for (let o = 0; o < outletIdx.length; o += 1) {
        const i = outletIdx[o];
        g[2 * N + i] = f[1 * N + i];
      }
    }
    // Overview zero-flux symmetry planes at y=0 (k=4 -> k=3) and y=H-1 (k=3 -> k=4)
    for (let m = 0; m < yBotIdx.length; m += 1) {
      const i = yBotIdx[m];
      g[3 * N + i] = f[4 * N + i];
    }
    for (let m = 0; m < yTopIdx.length; m += 1) {
      const i = yTopIdx[m];
      g[4 * N + i] = f[3 * N + i];
    }
  }

  // ---- Substep 2: Inlet & Outlet Boundary Conditions (Anti-Bounce-Back Dirichlet) ----
  function inlet() {
    stepInletAdded = 0;
    stepOutletRemoved = 0;
    const twoW1Cin = 2 * W7[1] * params.cIn;
    for (let m = 0; m < inletIdx.length; m += 1) {
      const i = inletIdx[m];
      const before = g[1 * N + i];
      const after = twoW1Cin - g[2 * N + i];
      g[1 * N + i] = after;
      stepInletAdded += after - before;
    }
    if (params.outletMode === 'dirichlet') {
      const twoW2Cout = 2 * W7[2] * params.cOut;
      for (let m = 0; m < outletIdx.length; m += 1) {
        const i = outletIdx[m];
        const before = g[2 * N + i];
        const after = twoW2Cout - g[1 * N + i];
        g[2 * N + i] = after;
        stepOutletRemoved += before - after;
      }
    }
  }

  // ---- Substep 3: Macroscopic Concentration c = Σ g_k ----
  function macro() {
    for (let a = 0; a < activeIdx.length; a += 1) {
      const i = activeIdx[a];
      c[i] = g[i] + g[N + i] + g[2 * N + i] + g[3 * N + i] + g[4 * N + i] + g[5 * N + i] + g[6 * N + i];
    }
  }

  // ---- Substep 4: Butler-Volmer Electrochemical Reaction Sink ----
  function reaction() {
    src.fill(0);
    stepConsumed = 0;
    if (!params.reactionEnabled || reactiveIdx.length === 0) return;

    if (modelId === 'cl') {
      const kEta = (4 * 0.5 * FARADAY) / (R_GAS * params.T);
      const driving = Math.exp(kEta * params.eta) - Math.exp(-kEta * params.eta);
      const coeff = (params.i0 / (params.cRef * dx)) * driving;
      const dtOver4F = params.dt / (4 * FARADAY);

      for (let r = 0; r < reactiveIdx.length; r += 1) {
        const i = reactiveIdx[r];
        const ci = c[i];
        if (ci <= 0) continue;
        const current = coeff * ci * ptCount[i];
        const consumed = Math.min(ci, Math.max(0, current * dtOver4F));
        src[i] = consumed;
        stepConsumed += consumed;
      }
    } else if (modelId === 'overview') {
      const rate = params.overviewRxnRate;
      for (let r = 0; r < reactiveIdx.length; r += 1) {
        const i = reactiveIdx[r];
        const ci = c[i];
        if (ci <= 0) continue;
        const consumed = Math.min(ci * 0.35, ci * rate);
        src[i] = consumed;
        stepConsumed += consumed;
      }
    }
  }

  // ---- Substep 5: D3Q7 MRT Moment-Space Collision (reduces identically to BGK when useBGK=true!) ----
  function collide() {
    const useBGK = params.useBGK;
    const clamp = params.clampNegative;
    for (let a = 0; a < activeIdx.length; a += 1) {
      const i = activeIdx[a];
      const rho = c[i];
      const tauI = tau[i];
      const tau4 = useBGK ? tauI : (0.5 + 1 / (6 * (tauI - 0.5)));

      const p0 = g[i];
      const p1 = g[N + i];
      const p2 = g[2 * N + i];
      const p3 = g[3 * N + i];
      const p4 = g[4 * N + i];
      const p5 = g[5 * N + i];
      const p6 = g[6 * N + i];

      const M1 = p1 - p2;
      const M2 = p3 - p4;
      const M3 = p5 - p6;
      const M4 = 6 * p0 - p1 - p2 - p3 - p4 - p5 - p6;
      const M5 = 2 * p1 + 2 * p2 - p3 - p4 - p5 - p6;
      const M6 = p3 + p4 - p5 - p6;

      const consumed = src[i];
      const m0 = rho - consumed;
      const m1 = M1 - M1 / tauI;
      const m2 = M2 - M2 / tauI;
      const m3 = M3 - M3 / tauI;
      const m4 = M4 + (-M4 + 0.75 * rho) / tau4 - 1.5 * consumed;
      const m5 = M5 - M5 / tau4;
      const m6 = M6 - M6 / tau4;

      const v0 = m0 / 7 + m4 / 7;
      const v1 = m0 / 7 + 0.5 * m1 - m4 / 42 + m5 / 6;
      const v2 = m0 / 7 - 0.5 * m1 - m4 / 42 + m5 / 6;
      const v3 = m0 / 7 + 0.5 * m2 - m4 / 42 - m5 / 12 + 0.25 * m6;
      const v4 = m0 / 7 - 0.5 * m2 - m4 / 42 - m5 / 12 + 0.25 * m6;
      const v5 = m0 / 7 + 0.5 * m3 - m4 / 42 - m5 / 12 - 0.25 * m6;
      const v6 = m0 / 7 - 0.5 * m3 - m4 / 42 - m5 / 12 - 0.25 * m6;

      if (clamp) {
        f[i] = v0 > 0 ? v0 : 0;
        f[N + i] = v1 > 0 ? v1 : 0;
        f[2 * N + i] = v2 > 0 ? v2 : 0;
        f[3 * N + i] = v3 > 0 ? v3 : 0;
        f[4 * N + i] = v4 > 0 ? v4 : 0;
        f[5 * N + i] = v5 > 0 ? v5 : 0;
        f[6 * N + i] = v6 > 0 ? v6 : 0;
      } else {
        f[i] = v0;
        f[N + i] = v1;
        f[2 * N + i] = v2;
        f[3 * N + i] = v3;
        f[4 * N + i] = v4;
        f[5 * N + i] = v5;
        f[6 * N + i] = v6;
      }
    }
  }

  const ops = [stream, bounce, inlet, macro, reaction, collide];

  function stepSub() {
    const executed = substep;
    ops[executed]();
    lastSubstep = executed;
    substep = executed === 5 ? 0 : executed + 1;
    if (substep === 0) t += 1;
    return SUBSTEPS[executed];
  }

  function step(n = 1) {
    if (substep !== 0) while (substep !== 0) stepSub();
    for (let s = 0; s < n; s += 1) {
      stream();
      bounce();
      inlet();
      macro();
      reaction();
      collide();
      lastSubstep = 5;
      t += 1;
    }
  }

  function current(k, i) {
    return currentBuffer()[k * N + i];
  }

  function node(i) {
    return {
      phase: phase[i],
      fluid: fluid[i] === 1,
      c: c[i],
      tau: tau[i],
      D: D[i],
      src: src[i],
      ptCount: ptCount[i],
      f: Array.from({ length: 7 }, (_, k) => current(k, i)),
    };
  }

  // Plane-averaged diffusive flux across x-slice (lattice units: mol/m^3 * vox / step)
  function planeFluxX(xSlice) {
    let flux = 0;
    const xNext = Math.min(L - 1, xSlice + 1);
    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        const i = idx(xSlice, y, z);
        const j = idx(xNext, y, z);
        if (fluid[i] && fluid[j]) {
          flux += f[N + i] - f[2 * N + j];
        }
      }
    }
    return flux / (H * W);
  }

  function profileX() {
    const primary = new Float32Array(L);
    const secondary = new Float32Array(L);
    const pCnt = new Uint32Array(L);
    const sCnt = new Uint32Array(L);

    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        for (let x = 0; x < L; x += 1) {
          const i = idx(x, y, z);
          const p = phase[i];
          if (modelId === 'cl') {
            if (p === CL_PHASE.PORE || p === CL_PHASE.BUFFER) { primary[x] += c[i]; pCnt[x] += 1; }
            else if (p === CL_PHASE.IONOMER) { secondary[x] += c[i]; sCnt[x] += 1; }
          } else if (modelId === 'overview') {
            if (p === OVERVIEW_PHASE.PORE || p === OVERVIEW_PHASE.MPL_HOMOG || p === OVERVIEW_PHASE.CL_HOMOG) {
              if (y >= structure.zones.halfRibY) { primary[x] += c[i]; pCnt[x] += 1; }
              else { secondary[x] += c[i]; sCnt[x] += 1; }
            }
          } else if (fluid[i]) {
            primary[x] += c[i]; pCnt[x] += 1;
          }
        }
      }
    }
    for (let x = 0; x < L; x += 1) {
      primary[x] = pCnt[x] ? primary[x] / pCnt[x] : NaN;
      secondary[x] = sCnt[x] ? secondary[x] / sCnt[x] : NaN;
    }
    return { primary, secondary };
  }

  function diagnostics() {
    let totalO2 = 0;
    let totalConsumed = 0;
    for (let a = 0; a < activeIdx.length; a += 1) {
      const i = activeIdx[a];
      totalO2 += c[i];
      totalConsumed += src[i];
    }

    const inFluxLat = planeFluxX(inletX);
    const outFluxLat = planeFluxX(Math.max(inletX, outletX - 1));
    const midFluxLat = planeFluxX(Math.floor((inletX + outletX) / 2));

    // Effective diffusivity D_eff (for pure diffusion Deff mode: J = D_eff * (cIn - cOut) / L_span)
    const spanVox = Math.max(1, outletX - inletX);
    const dBulkLat = CS2 * (params.tauBulkPorous - 0.5);
    const dC = Math.max(1e-9, params.cIn - params.cOut);
    const dEffLat = (midFluxLat * spanVox) / dC;
    const dEffRatio = modelId === 'cl'
      ? (dEffLat * (dx * dx / params.dt)) / params.bulkD
      : dEffLat / dBulkLat;
    const dEffPhys = modelId === 'cl'
      ? dEffLat * (dx * dx / params.dt)
      : dEffRatio * params.bulkD;

    // Electrochemical current density [A/cm^2] & local O2 transport resistance R_O2 [s/m]
    const usePhysicalFlux = modelId === 'cl' || (modelId === 'overview' && params.dt < 0.1);
    const toAcm2 = (voxAmount) => ((4 * FARADAY * voxAmount * dx) / (params.dt * H * W)) / 1e4;
    const inletCurrentAcm2 = usePhysicalFlux ? toAcm2(inFluxLat * H * W) : inFluxLat;
    const rxnCurrentAcm2 = usePhysicalFlux ? toAcm2(totalConsumed) : totalConsumed / (H * W);
    const rxnFluxMolM2S = usePhysicalFlux ? (totalConsumed * dx) / (params.dt * H * W) : midFluxLat;
    const rO2Local = rxnFluxMolM2S > 1e-12 ? params.cIn / rxnFluxMolM2S : Infinity;

    const balRef = params.outletMode === 'dirichlet'
      ? Math.max(Math.abs(inFluxLat), Math.abs(outFluxLat), 1e-12)
      : Math.max(Math.abs(inletCurrentAcm2), Math.abs(rxnCurrentAcm2), 1e-12);
    const balDiff = params.outletMode === 'dirichlet'
      ? Math.abs(inFluxLat - outFluxLat)
      : Math.abs(inletCurrentAcm2 - rxnCurrentAcm2);

    return {
      t,
      timeNs: modelId === 'cl' ? t * params.dt * 1e9 : t * params.dt * 1e9,
      timeUs: t * params.dt * 1e6,
      totalO2,
      inFluxLat,
      outFluxLat,
      midFluxLat,
      inletCurrentAcm2,
      rxnCurrentAcm2,
      balanceError: balDiff / balRef,
      dEffRatio,
      dEffPhys,
      rO2Local,
      reactiveCount: reactiveIdx.length,
    };
  }

  function snapshotBytes() {
    const out = new Uint8Array(N);
    const inv = 255 / Math.max(1e-6, params.cIn);
    for (let i = 0; i < N; i += 1) {
      out[i] = Math.round(Math.max(0, Math.min(255, c[i] * inv)));
    }
    return out;
  }

  function captureBlock(cx, cy, cz, size = 5) {
    const half = Math.floor(size / 2);
    const ox = Math.max(0, Math.min(L - size, cx - half));
    const oy = cy - half;
    const oz = cz - half;
    const count = size * size * size;
    const bPhase = new Uint8Array(count);
    const bC = new Float32Array(count);
    const bSrc = new Float32Array(count);
    const bF = new Float32Array(7 * count);
    const buf = currentBuffer();

    for (let dz = 0; dz < size; dz += 1) {
      for (let dy = 0; dy < size; dy += 1) {
        for (let ddx = 0; ddx < size; ddx += 1) {
          const x = ox + ddx;
          const y = modelId === 'overview' ? Math.max(0, Math.min(H - 1, oy + dy)) : wrap(oy + dy, H);
          const z = wrap(oz + dz, W);
          const i = idx(x, y, z);
          const o = ddx + size * (dy + size * dz);
          bPhase[o] = phase[i];
          bC[o] = c[i];
          bSrc[o] = src[i];
          for (let k = 0; k < 7; k += 1) bF[k * count + o] = buf[k * N + i];
        }
      }
    }
    return { origin: { x: ox, y: oy, z: oz }, size, phase: bPhase, c: bC, src: bSrc, f: bF };
  }

  reset();

  return {
    L, H, W, dx,
    modelId,
    params,
    fluid,
    c,
    tau,
    D,
    src,
    f,
    g,
    ptCount,
    get t() { return t; },
    get substep() { return substep; },
    get lastSubstep() { return lastSubstep; },
    stepSub,
    step,
    current,
    node,
    profileX,
    diagnostics,
    snapshotBytes,
    captureBlock,
    reset,
  };
}
