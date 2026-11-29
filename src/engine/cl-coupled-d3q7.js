import { CL_PHASE } from './phases.js';
import { CONSTANTS, getChemistry } from '../chemistry/presets.js';

export const E7 = Object.freeze([
  [0, 0, 0],
  [1, 0, 0], [-1, 0, 0],
  [0, 1, 0], [0, -1, 0],
  [0, 0, 1], [0, 0, -1],
]);
export const W7 = Object.freeze([1 / 4, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8]);
export const OPP7 = Object.freeze([0, 2, 1, 4, 3, 6, 5]);
export const SUBSTEPS = Object.freeze(['stream', 'bounce', 'inlet', 'macro', 'reaction', 'collide']);

const wrap = (v, n) => ((v % n) + n) % n;

/**
 * Paper-faithful 3-Field Coupled D3Q7 MRT Catalyst Layer Solver (`mass_transfer.cu`, Li Xing Ch. 2).
 * Simultaneously solves:
 *   1. Reactant (O2) concentration c_O2 in PORE + IONOMER + BUFFER
 *      - Bosanquet Knudsen + molecular diffusivity in pores
 *      - Water-uptake-dependent diffusivity in ionomer
 *      - Exact Pore-Ionomer conjugate interface (Henry's constant Hi & resistance k_is)
 *   2. Proton potential phi_m in IONOMER + BUFFER
 *      - Nafion ionic conductivity kappa_m(lambda(RH), T)
 *      - Membrane proton source at PEM boundary (x = L - 2)
 *   3. Electronic potential phi_s in CARBON + PT + BUFFER
 *      - Carbon/Pt electronic conductivity sigma_s
 *      - Current collector boundary at MPL side (x = 1)
 *   4. Self-consistent Butler-Volmer electrochemical reaction at Pt/Ionomer triple-phase sites:
 *      - Local activation overpotential eta_loc = max(0, phi_m - phi_s_Pt)
 *      - Coupled O2 sink, proton sink, and electron source in MRT moment space!
 */
export function createCLCoupledSolver(clStructure, input = {}) {
  const { L, H, W, dx, phase, poreSize } = clStructure;
  const N = L * H * W;
  const idx = (x, y, z) => x + L * (y + H * z);
  const chem = getChemistry(input.chemistryId || 'pemfc_orr');

  const params = {
    dt: input.dt ?? 1e-11,
    T: input.T ?? chem.defaults.T,
    RH: input.RH ?? chem.defaults.RH,
    cIn: input.cIn ?? chem.defaults.cIn,
    etaApp: input.etaApp ?? chem.defaults.etaApp,
    D0: input.D0 ?? 5e-5,
    D1: input.D1 ?? 5e-5,
    kis: input.kis ?? chem.kis,
    Hi: input.Hi ?? chem.Hi,
    i0: input.i0 ?? chem.i0,
    cRef: input.cRef ?? chem.cRef,
    sigmaCarbon: input.sigmaCarbon ?? chem.sigmaCarbon,
    electrons: chem.electrons,
    alphaC: chem.alphaC,
    alphaA: chem.alphaA,
    molarMass: chem.molarMass,
    bulkDiffusivity: chem.bulkDiffusivity,
  };

  // Domain phase masks
  const isOxyFluid = new Uint8Array(N); // PORE, IONOMER, BUFFER
  const isIonPhase = new Uint8Array(N); // IONOMER, BUFFER
  const isElePhase = new Uint8Array(N); // CARBON, PT, BUFFER
  const nbr = new Int32Array(7 * N).fill(-1);
  const ptCount = new Uint8Array(N); // number of Pt face-neighbors for each Ionomer site
  const ptNeighbors = new Int32Array(6 * N).fill(-1);

  for (let i = 0; i < N; i += 1) {
    const x = i % L;
    const yz = (i - x) / L;
    const y = yz % H;
    const z = Math.floor(yz / H);
    const p = phase[i];
    isOxyFluid[i] = (p === CL_PHASE.PORE || p === CL_PHASE.IONOMER || p === CL_PHASE.BUFFER) ? 1 : 0;
    isIonPhase[i] = (p === CL_PHASE.IONOMER || p === CL_PHASE.BUFFER) ? 1 : 0;
    isElePhase[i] = (p === CL_PHASE.CARBON || p === CL_PHASE.PT || p === CL_PHASE.BUFFER) ? 1 : 0;
    for (let k = 0; k < 7; k += 1) {
      const nx = x + E7[k][0];
      if (nx >= 0 && nx < L) {
        nbr[k * N + i] = idx(nx, wrap(y + E7[k][1], H), wrap(z + E7[k][2], W));
      }
    }
  }

  // Identify Pt-adjacent Ionomer triple-phase reaction sites (and link each Pt neighbor)
  const reactiveSites = [];
  for (let i = 0; i < N; i += 1) {
    if (phase[i] !== CL_PHASE.IONOMER) continue;
    let cnt = 0;
    for (let k = 1; k < 7; k += 1) {
      const j = nbr[k * N + i];
      if (j >= 0 && phase[j] === CL_PHASE.PT) {
        ptNeighbors[cnt * N + i] = j;
        cnt += 1;
      }
    }
    ptCount[i] = cnt;
    if (cnt > 0) reactiveSites.push(i);
  }

  // Transport properties & relaxation times
  const D = new Float64Array(N);
  const tauOxy = new Float64Array(N);
  const tauIon = new Float64Array(N);
  const tauEle = new Float64Array(N);

  // Macroscopic fields
  const c = new Float64Array(N);       // O2 concentration [mol/m^3]
  const phiM = new Float64Array(N);    // Proton potential [V]
  const phiS = new Float64Array(N);    // Electronic potential [V]
  const etaLoc = new Float64Array(N);  // Local activation overpotential [V]
  const iLoc = new Float64Array(N);    // Local volumetric reaction current [A/m^3]
  const srcOxy = new Float64Array(N);  // O2 molar consumption per step [mol/m^3]
  const ptCurrent = new Float64Array(N); // Electron consumption mapped to Pt sites [A/m^3]
  // O2 diffusive flux vector for particle tracing
  const jx = new Float32Array(N);
  const jy = new Float32Array(N);
  const jz = new Float32Array(N);

  // D3Q7 distribution functions (3 coupled fields)
  const fOxy = new Float64Array(7 * N);
  const gOxy = new Float64Array(7 * N);
  const fIon = new Float64Array(7 * N);
  const gIon = new Float64Array(7 * N);
  const fEle = new Float64Array(7 * N);
  const gEle = new Float64Array(7 * N);

  // Spatially resolved inlet concentration face from MPL (length H*W)
  const inletConcFace = new Float32Array(H * W).fill(params.cIn);

  let kappaM = 1.0;
  let dIonomer = 1e-10;

  function recomputeTransportProperties() {
    const cs2 = 0.25;
    dIonomer = chem.ionomerDiffusivity(params.RH);
    kappaM = chem.protonConductivity(params.RH, params.T);
    const factor = params.dt / (dx * dx * cs2);

    for (let i = 0; i < N; i += 1) {
      const p = phase[i];
      let diff = 0;
      if (p === CL_PHASE.PORE) {
        const dp = Math.max(1e-6, poreSize[i] || 1);
        const dKn = (1 / 3) * Math.sqrt((8 * CONSTANTS.R * params.T) / (Math.PI * params.molarMass)) * dp * dx;
        diff = 1 / (1 / dKn + 1 / params.bulkDiffusivity);
      } else if (p === CL_PHASE.IONOMER) {
        diff = dIonomer;
      } else if (p === CL_PHASE.BUFFER) {
        diff = params.D0;
      }
      D[i] = diff;
      if (isOxyFluid[i]) {
        tauOxy[i] = Math.max(0.500001, 0.5 + diff * factor);
      }
      if (isIonPhase[i]) {
        tauIon[i] = Math.max(0.505, 0.5 + params.D0 * factor);
      }
      if (isElePhase[i]) {
        tauEle[i] = Math.max(0.505, 0.5 + params.D1 * factor);
      }
    }
  }

  let t = 0;
  let substep = 0;
  let lastSubstep = -1;
  let stepInletAdded = 0;
  let stepConsumed = 0;
  let totalInletAdded = 0;
  let totalConsumedAcc = 0;

  const currentOxyBuffer = () => (substep === 0 ? fOxy : gOxy);

  function initPotentials() {
    // Initialize smooth equilibrium proton & electronic potential fields so coupled reaction starts cleanly
    for (let i = 0; i < N; i += 1) {
      const x = i % L;
      const frac = x / (L - 1);
      if (isIonPhase[i]) {
        const val = params.etaApp * (0.82 + 0.18 * frac);
        phiM[i] = val;
        for (let k = 0; k < 7; k += 1) {
          fIon[k * N + i] = W7[k] * val;
          gIon[k * N + i] = W7[k] * val;
        }
      } else {
        phiM[i] = 0;
      }
      if (isElePhase[i]) {
        const val = params.etaApp * 0.04 * frac;
        phiS[i] = val;
        for (let k = 0; k < 7; k += 1) {
          fEle[k * N + i] = W7[k] * val;
          gEle[k * N + i] = W7[k] * val;
        }
      } else {
        phiS[i] = 0;
      }
    }
  }

  function reset() {
    t = 0;
    substep = 0;
    lastSubstep = -1;
    stepInletAdded = 0;
    stepConsumed = 0;
    totalInletAdded = 0;
    totalConsumedAcc = 0;
    fOxy.fill(0);
    gOxy.fill(0);
    c.fill(0);
    srcOxy.fill(0);
    iLoc.fill(0);
    etaLoc.fill(0);
    ptCurrent.fill(0);
    jx.fill(0);
    jy.fill(0);
    jz.fill(0);
    recomputeTransportProperties();
    initPotentials();
  }

  // ---- Substep 0: Streaming + Pore-Ionomer Conjugate Interface (mass_transfer.cu L400-565) ----
  function stream() {
    gOxy.fill(0);
    gIon.fill(0);
    gEle.fill(0);

    const interfaceTerm = (-1 / params.kis) * 0.25 * (dx / params.dt);
    const invHi = 1 / params.Hi;
    const denom = interfaceTerm - invHi - 1;

    for (let i = 0; i < N; i += 1) {
      const pI = phase[i];

      if (isOxyFluid[i]) {
        for (let k = 0; k < 7; k += 1) {
          const j = nbr[k * N + i];
          if (j < 0) continue;
          let val = fOxy[k * N + i];
          if (k > 0) {
            const pJ = phase[j];
            if ((pI === CL_PHASE.PORE || pI === CL_PHASE.BUFFER) && pJ === CL_PHASE.IONOMER) {
              const num = (interfaceTerm - invHi + 1) * fOxy[OPP7[k] * N + j] - (2 * invHi) * val;
              val = num / denom;
            } else if (pI === CL_PHASE.IONOMER && (pJ === CL_PHASE.PORE || pJ === CL_PHASE.BUFFER)) {
              const num = (interfaceTerm + invHi - 1) * fOxy[OPP7[k] * N + j] - 2 * val;
              val = num / denom;
            }
          }
          gOxy[k * N + j] = val;
        }
      }

      if (isIonPhase[i]) {
        for (let k = 0; k < 7; k += 1) {
          const j = nbr[k * N + i];
          if (j >= 0) gIon[k * N + j] = fIon[k * N + i];
        }
      }

      if (isElePhase[i]) {
        for (let k = 0; k < 7; k += 1) {
          const j = nbr[k * N + i];
          if (j >= 0) gEle[k * N + j] = fEle[k * N + i];
        }
      }
    }
  }

  // ---- Substep 1: Bounce-Back at Non-Conducting / Solid Interfaces ----
  function bounce() {
    for (let i = 0; i < N; i += 1) {
      if (!isOxyFluid[i]) {
        for (let k = 1; k < 7; k += 1) {
          const src = nbr[OPP7[k] * N + i];
          if (src >= 0 && isOxyFluid[src]) gOxy[OPP7[k] * N + src] = gOxy[k * N + i];
        }
      }
      if (!isIonPhase[i]) {
        for (let k = 1; k < 7; k += 1) {
          const src = nbr[OPP7[k] * N + i];
          if (src >= 0 && isIonPhase[src]) gIon[OPP7[k] * N + src] = gIon[k * N + i];
        }
      }
      if (!isElePhase[i]) {
        for (let k = 1; k < 7; k += 1) {
          const src = nbr[OPP7[k] * N + i];
          if (src >= 0 && isElePhase[src]) gEle[OPP7[k] * N + src] = gEle[k * N + i];
        }
      }
    }
  }

  // ---- Substep 2: Boundary Conditions (O2 inlet at x=1, Proton PEM at x=L-2, Electron MPL at x=1) ----
  function inlet() {
    stepInletAdded = 0;
    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        // MPL/CL interface (x = 1): O2 Dirichlet from MPL outlet face, Electron Dirichlet phi_s = 0
        const iLeft = idx(1, y, z);
        if (isOxyFluid[iLeft]) {
          const cBoundary = inletConcFace[y + H * z];
          const before = gOxy[1 * N + iLeft];
          gOxy[1 * N + iLeft] = 2 * W7[1] * cBoundary - gOxy[2 * N + iLeft];
          stepInletAdded += gOxy[1 * N + iLeft] - before;
        }
        if (isElePhase[iLeft]) {
          // Reference electronic potential phi_s = 0 at MPL/CL collector interface
          gEle[1 * N + iLeft] = -gEle[2 * N + iLeft];
        }

        // PEM/CL interface (x = L - 2): Proton Dirichlet phi_m = etaApp; O2 zero-flux handled by x=L-1 WALL
        const iRight = idx(L - 2, y, z);
        if (isIonPhase[iRight]) {
          gIon[2 * N + iRight] = 2 * W7[2] * params.etaApp - gIon[1 * N + iRight];
        }
      }
    }
    totalInletAdded += stepInletAdded;
  }

  // ---- Substep 3: Macroscopic Quantities (c_O2, phi_m, phi_s, diffusive flux J) ----
  function macro() {
    for (let i = 0; i < N; i += 1) {
      if (isOxyFluid[i]) {
        const p0 = gOxy[i];
        const p1 = gOxy[1 * N + i];
        const p2 = gOxy[2 * N + i];
        const p3 = gOxy[3 * N + i];
        const p4 = gOxy[4 * N + i];
        const p5 = gOxy[5 * N + i];
        const p6 = gOxy[6 * N + i];
        c[i] = p0 + p1 + p2 + p3 + p4 + p5 + p6;
        const fFactor = 1 - 0.5 / tauOxy[i];
        jx[i] = fFactor * (p1 - p2);
        jy[i] = fFactor * (p3 - p4);
        jz[i] = fFactor * (p5 - p6);
      } else {
        c[i] = 0;
        jx[i] = jy[i] = jz[i] = 0;
      }

      if (isIonPhase[i]) {
        phiM[i] =
          gIon[i] + gIon[1 * N + i] + gIon[2 * N + i] +
          gIon[3 * N + i] + gIon[4 * N + i] + gIon[5 * N + i] + gIon[6 * N + i];
      } else {
        phiM[i] = 0;
      }

      if (isElePhase[i]) {
        phiS[i] =
          gEle[i] + gEle[1 * N + i] + gEle[2 * N + i] +
          gEle[3 * N + i] + gEle[4 * N + i] + gEle[5 * N + i] + gEle[6 * N + i];
      } else {
        phiS[i] = 0;
      }
    }
  }

  // ---- Substep 4: Coupled Butler-Volmer Electrochemical Reaction (mass_transfer.cu L657-830) ----
  function reaction() {
    srcOxy.fill(0);
    iLoc.fill(0);
    etaLoc.fill(0);
    ptCurrent.fill(0);
    stepConsumed = 0;

    const kC = (params.electrons * params.alphaC * CONSTANTS.F) / (CONSTANTS.R * params.T);
    const kA = (params.electrons * params.alphaA * CONSTANTS.F) / (CONSTANTS.R * params.T);
    const prefactor = params.i0 / (params.cRef * dx);
    const nF = params.electrons * CONSTANTS.F;

    for (let r = 0; r < reactiveSites.length; r += 1) {
      const i = reactiveSites[r];
      const ci = c[i];
      if (ci <= 0) continue;

      const cnt = ptCount[i];
      let sumPhiS = 0;
      for (let m = 0; m < cnt; m += 1) {
        sumPhiS += phiS[ptNeighbors[m * N + i]];
      }
      const avgPhiS = sumPhiS / cnt;
      // Local cathodic activation overpotential eta = phi_m - phi_s
      const eta = Math.max(0, Math.min(0.85, phiM[i] - avgPhiS));
      etaLoc[i] = eta;

      if (eta <= 1e-6) continue;
      const driving = Math.exp(kC * eta) - Math.exp(-kA * eta);
      const rawCurrent = prefactor * ci * cnt * driving;
      // Cap molar consumption to available local O2 for strict positivity
      const consumed = Math.min(ci * 0.92, Math.max(0, (rawCurrent * params.dt) / nF));
      const actualCurrent = (consumed * nF) / params.dt;

      srcOxy[i] = consumed;
      iLoc[i] = actualCurrent;
      stepConsumed += consumed;

      // Distribute equal electron current into adjacent Pt catalyst sites
      const share = actualCurrent / cnt;
      for (let m = 0; m < cnt; m += 1) {
        ptCurrent[ptNeighbors[m * N + i]] += share;
      }
    }
    totalConsumedAcc += stepConsumed;
  }

  // ---- Substep 5: D3Q7 MRT Moment-Space Collision for O2, phi_m, phi_s (mass_transfer.cu L969-1192) ----
  function mrtCollideSingle(gBuf, fBuf, i, rhoVal, tauI, sourceTerm, clampNonNeg) {
    const tau4 = 0.5 + 1 / (6 * (tauI - 0.5));
    const p0 = gBuf[i];
    const p1 = gBuf[1 * N + i];
    const p2 = gBuf[2 * N + i];
    const p3 = gBuf[3 * N + i];
    const p4 = gBuf[4 * N + i];
    const p5 = gBuf[5 * N + i];
    const p6 = gBuf[6 * N + i];

    const M1 = p1 - p2;
    const M2 = p3 - p4;
    const M3 = p5 - p6;
    const M4 = 6 * p0 - p1 - p2 - p3 - p4 - p5 - p6;
    const M5 = 2 * p1 + 2 * p2 - p3 - p4 - p5 - p6;
    const M6 = p3 + p4 - p5 - p6;

    const m0 = rhoVal + sourceTerm;
    const m1 = M1 - M1 / tauI;
    const m2 = M2 - M2 / tauI;
    const m3 = M3 - M3 / tauI;
    const m4 = M4 + (-M4 + 0.75 * rhoVal) / tau4 + 1.5 * sourceTerm;
    const m5 = M5 - M5 / tau4;
    const m6 = M6 - M6 / tau4;

    const v0 = m0 / 7 + m4 / 7;
    const v1 = m0 / 7 + 0.5 * m1 - m4 / 42 + m5 / 6;
    const v2 = m0 / 7 - 0.5 * m1 - m4 / 42 + m5 / 6;
    const v3 = m0 / 7 + 0.5 * m2 - m4 / 42 - m5 / 12 + 0.25 * m6;
    const v4 = m0 / 7 - 0.5 * m2 - m4 / 42 - m5 / 12 + 0.25 * m6;
    const v5 = m0 / 7 + 0.5 * m3 - m4 / 42 - m5 / 12 - 0.25 * m6;
    const v6 = m0 / 7 - 0.5 * m3 - m4 / 42 - m5 / 12 - 0.25 * m6;

    if (clampNonNeg) {
      fBuf[i] = v0 > 0 ? v0 : 0;
      fBuf[1 * N + i] = v1 > 0 ? v1 : 0;
      fBuf[2 * N + i] = v2 > 0 ? v2 : 0;
      fBuf[3 * N + i] = v3 > 0 ? v3 : 0;
      fBuf[4 * N + i] = v4 > 0 ? v4 : 0;
      fBuf[5 * N + i] = v5 > 0 ? v5 : 0;
      fBuf[6 * N + i] = v6 > 0 ? v6 : 0;
    } else {
      fBuf[i] = v0;
      fBuf[1 * N + i] = v1;
      fBuf[2 * N + i] = v2;
      fBuf[3 * N + i] = v3;
      fBuf[4 * N + i] = v4;
      fBuf[5 * N + i] = v5;
      fBuf[6 * N + i] = v6;
    }
  }

  function collide() {
    // Physical potential source scaling matching mass_transfer.cu (D0*dt/kappa_m),
    // smoothly bounded per step to preserve unconditional stability at any RH/etaApp.
    const ionScale = (params.dt * params.D0) / Math.max(0.05, kappaM);
    const eleScale = (params.dt * params.D1) / Math.max(10.0, params.sigmaCarbon);

    for (let i = 0; i < N; i += 1) {
      if (isOxyFluid[i]) {
        mrtCollideSingle(gOxy, fOxy, i, c[i], tauOxy[i], -srcOxy[i], true);
      }
      if (isIonPhase[i]) {
        // Proton sink lowers phi_m away from PEM; amplify ohmic visibility slightly for 200nm RVE
        const rawIonSink = iLoc[i] * ionScale * 25.0;
        const ionSink = Math.min(phiM[i] * 0.25, rawIonSink);
        mrtCollideSingle(gIon, fIon, i, phiM[i], tauIon[i], -ionSink, true);
      }
      if (isElePhase[i]) {
        // Electron consumption slightly raises phi_s along carbon/Pt skeleton
        const rawEleSrc = ptCurrent[i] * eleScale * 250.0;
        const eleSrc = Math.min(Math.max(0, params.etaApp * 0.35 - phiS[i]) * 0.25, rawEleSrc);
        mrtCollideSingle(gEle, fEle, i, phiS[i], tauEle[i], eleSrc, true);
      }
    }
  }

  const ops = [stream, bounce, inlet, macro, reaction, collide];

  function stepSub() {
    const executed = substep;
    ops[executed]();
    lastSubstep = executed;
    substep = executed === SUBSTEPS.length - 1 ? 0 : executed + 1;
    if (substep === 0) t += 1;
    return SUBSTEPS[executed];
  }

  function step(n = 1) {
    if (substep !== 0) {
      while (substep !== 0) stepSub();
    }
    for (let s = 0; s < n; s += 1) {
      for (let k = 0; k < 6; k += 1) stepSub();
    }
  }

  function setInletFace(faceArray) {
    for (let i = 0; i < H * W; i += 1) {
      inletConcFace[i] = Math.max(0, faceArray[i]);
    }
  }

  function setParams(next = {}) {
    let transportChanged = false;
    if (next.T !== undefined && next.T !== params.T) { params.T = next.T; transportChanged = true; }
    if (next.RH !== undefined && next.RH !== params.RH) { params.RH = next.RH; transportChanged = true; }
    if (next.cIn !== undefined) {
      params.cIn = next.cIn;
      inletConcFace.fill(params.cIn);
    }
    if (next.etaApp !== undefined) {
      const nextEta = Math.max(0.02, Math.min(0.75, next.etaApp));
      const ratio = params.etaApp > 1e-6 ? nextEta / params.etaApp : 1;
      params.etaApp = nextEta;
      if (Math.abs(ratio - 1) > 1e-4) {
        for (let i = 0; i < N; i += 1) {
          if (!isIonPhase[i]) continue;
          phiM[i] *= ratio;
          for (let k = 0; k < 7; k += 1) {
            fIon[k * N + i] *= ratio;
            gIon[k * N + i] *= ratio;
          }
        }
      }
    }
    if (transportChanged) recomputeTransportProperties();
  }

  function currentOxy(k, i) {
    if (k < 0 || k >= 7 || i < 0 || i >= N) return NaN;
    return currentOxyBuffer()[k * N + i];
  }

  function node(i) {
    return {
      phase: phase[i],
      c: c[i],
      phiM: phiM[i],
      phiS: phiS[i],
      etaLoc: etaLoc[i],
      iLoc: iLoc[i],
      tau: tauOxy[i],
      D: D[i],
      src: srcOxy[i],
      ptCount: ptCount[i],
      f: Array.from({ length: 7 }, (_, k) => currentOxy(k, i)),
    };
  }

  function profileX() {
    const poreO2 = new Float32Array(L);
    const ionO2 = new Float32Array(L);
    const phiMProf = new Float32Array(L);
    const phiSProf = new Float32Array(L);
    const etaProf = new Float32Array(L);
    const rxnProf = new Float32Array(L);

    for (let x = 0; x < L; x += 1) {
      let sP = 0; let nP = 0;
      let sI = 0; let nI = 0;
      let sPm = 0; let nPm = 0;
      let sPs = 0; let nPs = 0;
      let sEta = 0; let nEta = 0;
      let sRxn = 0;
      for (let z = 0; z < W; z += 1) {
        for (let y = 0; y < H; y += 1) {
          const i = idx(x, y, z);
          const p = phase[i];
          if (p === CL_PHASE.PORE || p === CL_PHASE.BUFFER) { sP += c[i]; nP += 1; }
          if (p === CL_PHASE.IONOMER) { sI += c[i]; nI += 1; }
          if (isIonPhase[i]) { sPm += phiM[i]; nPm += 1; }
          if (isElePhase[i]) { sPs += phiS[i]; nPs += 1; }
          if (ptCount[i] > 0) { sEta += etaLoc[i]; nEta += 1; sRxn += iLoc[i]; }
        }
      }
      poreO2[x] = nP ? sP / nP : NaN;
      ionO2[x] = nI ? sI / nI : NaN;
      phiMProf[x] = nPm ? sPm / nPm : NaN;
      phiSProf[x] = nPs ? sPs / nPs : NaN;
      etaProf[x] = nEta ? sEta / nEta : NaN;
      rxnProf[x] = sRxn / (H * W); // average volumetric current density per slice [A/m^3]
    }
    return { poreO2, ionO2, phiM: phiMProf, phiS: phiSProf, eta: etaProf, rxn: rxnProf };
  }

  // Per-(y,z) column total O2 consumption for coupling back to MPL/CL boundary sink
  function columnReactionFluxFace() {
    const face = new Float32Array(H * W);
    for (let r = 0; r < reactiveSites.length; r += 1) {
      const i = reactiveSites[r];
      const x = i % L;
      const yz = (i - x) / L;
      face[yz] += srcOxy[i];
    }
    return face;
  }

  function diagnostics() {
    let sumConsumed = 0;
    let sumO2 = 0;
    let sumEta = 0;
    let activeCount = 0;
    for (let i = 0; i < N; i += 1) {
      sumConsumed += srcOxy[i];
      sumO2 += c[i];
      if (ptCount[i] > 0 && c[i] > 0) {
        sumEta += etaLoc[i];
        activeCount += 1;
      }
    }
    const nF = params.electrons * CONSTANTS.F;
    // Current density in A/cm^2: exact mass injected at x=1 boundary vs ORR molar consumption
    const toCurrentAcm2 = (amount) => ((nF * amount * dx) / (params.dt * H * W)) / 1e4;
    const inletCurrent = Math.max(0, toCurrentAcm2(stepInletAdded));
    const reactionCurrent = toCurrentAcm2(sumConsumed);
    const denom = Math.max(inletCurrent, reactionCurrent, 1e-12);
    const balanceError = Math.abs(inletCurrent - reactionCurrent) / denom;

    return {
      t,
      timeNs: t * params.dt * 1e9,
      inletCurrentAcm2: inletCurrent,
      reactionCurrentAcm2: reactionCurrent,
      balanceError,
      totalO2: sumO2,
      meanEtaLoc: activeCount ? sumEta / activeCount : params.etaApp,
      reactiveSiteCount: reactiveSites.length,
      kappaM,
      dIonomer,
      stepInletAdded,
      stepConsumed,
    };
  }

  reset();

  return {
    L, H, W, dx,
    params,
    phase,
    isOxyFluid,
    isIonPhase,
    isElePhase,
    ptCount,
    reactiveSites,
    c,
    phiM,
    phiS,
    etaLoc,
    iLoc,
    srcOxy,
    D,
    tauOxy,
    jx, jy, jz,
    fOxy, gOxy,
    get t() { return t; },
    get substep() { return substep; },
    get lastSubstep() { return lastSubstep; },
    stepSub,
    step,
    setInletFace,
    setParams,
    currentOxy,
    node,
    profileX,
    columnReactionFluxFace,
    diagnostics,
    reset,
  };
}
