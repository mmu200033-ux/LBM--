import { buildCellAssembly } from './assembly.js';
import { createMacroMesoSolver } from './flow-d3q19.js';
import { createCLCoupledSolver, E7 } from './cl-coupled-d3q7.js';
import { CL_PHASE } from './phases.js';
import { getChemistry } from '../chemistry/presets.js';

const wrap = (v, n) => ((v % n) + n) % n;

/**
 * End-to-End Multi-Layer Coupled PEMFC LBM Simulator:
 *   Flow Channel + GDL + MPL (D3Q19 Flow + D3Q7 Advection-Diffusion)
 *              ↕  (Bidirectional interface concentration & reaction flux coupling)
 *   Catalyst Layer (3-Field Coupled D3Q7 MRT: O2 + phi_m + phi_s + Butler-Volmer)
 *
 * Also maintains an independent micro-inspector solver on the exact same CL
 * microstructure so users can step sub-step by sub-step through the 6 LBM
 * micro-operations (Stream/Conjugate, Bounce-Back, Inlet, Macro, Reaction, MRT Collide).
 */
export function createMultiLayerSim(initialParams = {}) {
  const chem = getChemistry(initialParams.chemistryId || 'pemfc_orr');
  const params = { ...chem.defaults, ...initialParams, chemistryId: chem.id };

  const assembly = buildCellAssembly(params);
  const macro = createMacroMesoSolver(assembly, params);
  const cl = createCLCoupledSolver(assembly.cl, params);
  const micro = createCLCoupledSolver(assembly.cl, params);

  const { H, W } = assembly;
  const clSinkBuffer = new Float32Array(H * W);

  // Pick a pedagogically rich default CL voxel near the MPL inlet (x0..x0+3):
  // an Ionomer site adjacent to BOTH Pore (conjugate interface) AND Pt (ORR site) with rich O2!
  function pickDefaultMicroVoxel() {
    const { L, phase, x0, x1 } = assembly.cl;
    const idx = (x, y, z) => x + L * (y + H * z);
    let best = { x: Math.min(x0 + 1, x1 - 2), y: Math.floor(H / 2), z: Math.floor(W / 2) };
    let bestScore = -1;
    for (let x = x0; x <= Math.min(x0 + 4, x1 - 2); x += 1) {
      for (let y = 3; y < H - 3; y += 1) {
        for (let z = 3; z < W - 3; z += 1) {
          const i = idx(x, y, z);
          if (phase[i] !== CL_PHASE.IONOMER) continue;
          let hasPt = 0; let hasPore = 0; let hasCarb = 0;
          for (let k = 1; k < 7; k += 1) {
            const j = idx(x + E7[k][0], wrap(y + E7[k][1], H), wrap(z + E7[k][2], W));
            if (phase[j] === CL_PHASE.PT) hasPt += 1;
            else if (phase[j] === CL_PHASE.PORE || phase[j] === CL_PHASE.BUFFER) hasPore += 1;
            else if (phase[j] === CL_PHASE.CARBON) hasCarb += 1;
          }
          // Prefer closer to MPL inlet so O2 concentration & reaction rate are immediately high
          const proximity = (x0 + 5 - x) * 3;
          const score = (hasPt > 0 ? 14 : 0) + (hasPore > 0 ? 10 : 0) + (hasCarb > 0 ? 2 : 0) + hasPt + proximity;
          if (score > bestScore) {
            bestScore = score;
            best = { x, y, z };
          }
        }
      }
    }
    return best;
  }

  let selectedMicro = pickDefaultMicroVoxel();
  let microHistory = null;

  // Prime micro solver so O2 has diffused well into the selected triple-phase site (non-zero c, f_k, and i_loc!)
  micro.step(110);

  /**
   * Bidirectional coupling step between Macro-Meso (Channel->GDL->MPL) and CL:
   *  1. Advance Macro-Meso O2 transport
   *  2. Feed MPL outlet O2 concentration face -> CL inlet boundary (x = 1)
   *  3. Advance CL 3-field coupled MRT (O2 + phi_m + phi_s + Butler-Volmer)
   *  4. Feed CL column O2 consumption flux -> MPL outlet boundary sink
   */
  function step(n = 1) {
    for (let s = 0; s < n; s += 1) {
      macro.stepSpecies();
      cl.setInletFace(macro.outletConcFace);
      cl.step(3); // 3 fine CL steps per macro step keeps nanometer diffusion synced smoothly

      // Map CL column consumption to macro boundary sink (scaled so high eta visibly pulls down MPL/GDL O2
      // without starving moderate-overpotential PEMFC operation)
      const colFlux = cl.columnReactionFluxFace();
      const couplingGain = 0.42;
      for (let i = 0; i < H * W; i += 1) {
        clSinkBuffer[i] = Math.min(macro.cIn * 0.14, colFlux[i] * couplingGain);
      }
      macro.setSinkFace(clSinkBuffer);
    }
  }

  function updateOperatingParams(next = {}) {
    Object.assign(params, next);
    macro.setParams(next);
    cl.setParams(next);
    micro.setParams(next);
  }

  function captureMicroBlock(center = selectedMicro, size = 5) {
    const { L, phase } = assembly.cl;
    const half = Math.floor(size / 2);
    const ox = Math.max(1, Math.min(L - 1 - size, center.x - half));
    const oy = center.y - half;
    const oz = center.z - half;
    const count = size * size * size;
    const idx = (x, y, z) => x + L * (y + H * z);

    const blockPhase = new Uint8Array(count);
    const blockC = new Float32Array(count);
    const blockSrc = new Float32Array(count);
    const blockEta = new Float32Array(count);
    const blockF = new Float32Array(7 * count);

    for (let dz = 0; dz < size; dz += 1) {
      for (let dy = 0; dy < size; dy += 1) {
        for (let dx = 0; dx < size; dx += 1) {
          const x = ox + dx;
          const y = wrap(oy + dy, H);
          const z = wrap(oz + dz, W);
          const i = idx(x, y, z);
          const o = dx + size * (dy + size * dz);
          blockPhase[o] = phase[i];
          blockC[o] = micro.c[i];
          blockSrc[o] = micro.srcOxy[i];
          blockEta[o] = micro.etaLoc[i];
          for (let k = 0; k < 7; k += 1) {
            blockF[k * count + o] = micro.currentOxy(k, i);
          }
        }
      }
    }
    return { origin: { x: ox, y: oy, z: oz }, size, phase: blockPhase, c: blockC, src: blockSrc, eta: blockEta, f: blockF };
  }

  function getMicroSnapshot() {
    const { L } = assembly.cl;
    const i = selectedMicro.x + L * (selectedMicro.y + H * selectedMicro.z);
    const nodeData = micro.node(i);
    const neighbors = E7.slice(1).map(([dx, dy, dz]) => {
      const nx = selectedMicro.x + dx;
      if (nx < 0 || nx >= L) return { phase: CL_PHASE.WALL, status: 'wall' };
      const j = nx + L * (wrap(selectedMicro.y + dy, H) + H * wrap(selectedMicro.z + dz, W));
      const pSelf = assembly.cl.phase[i];
      const pNbr = assembly.cl.phase[j];
      let status = 'flow';
      if (pNbr === CL_PHASE.WALL) status = 'wall';
      else if (pNbr === CL_PHASE.CARBON) status = 'bounce';
      else if (pNbr === CL_PHASE.PT) status = pSelf === CL_PHASE.IONOMER ? 'reaction' : 'bounce';
      else if (
        ((pSelf === CL_PHASE.PORE || pSelf === CL_PHASE.BUFFER) && pNbr === CL_PHASE.IONOMER) ||
        (pSelf === CL_PHASE.IONOMER && (pNbr === CL_PHASE.PORE || pNbr === CL_PHASE.BUFFER))
      ) {
        status = 'conjugate';
      }
      return { phase: pNbr, status };
    });

    return {
      selected: { ...selectedMicro },
      t: micro.t,
      substep: micro.substep,
      lastSubstep: micro.lastSubstep,
      node: nodeData,
      neighbors,
      history: microHistory,
      block: captureMicroBlock(selectedMicro, 5),
    };
  }

  function stepMicroSub() {
    const { L } = assembly.cl;
    const i = selectedMicro.x + L * (selectedMicro.y + H * selectedMicro.z);
    const beforeNode = micro.node(i);
    const beforeBlock = captureMicroBlock(selectedMicro, 5);
    const subName = micro.stepSub();
    const afterNode = micro.node(i);
    const afterBlock = captureMicroBlock(selectedMicro, 5);
    microHistory = {
      subName,
      subIndex: micro.lastSubstep,
      beforeF: beforeNode.f,
      afterF: afterNode.f,
      beforeC: beforeNode.c,
      afterC: afterNode.c,
      beforeBlock,
      afterBlock,
    };
    return getMicroSnapshot();
  }

  function selectMicroVoxel(x, y, z) {
    const { L } = assembly.cl;
    selectedMicro = {
      x: Math.max(1, Math.min(L - 2, Math.round(x))),
      y: wrap(Math.round(y), H),
      z: wrap(Math.round(z), W),
    };
    microHistory = null;
    return getMicroSnapshot();
  }

  // Produce lightweight frame snapshot for the 3D renderer & HUD charts
  function getSnapshot() {
    const macroN = macro.L * H * W;
    const clN = cl.L * H * W;
    const cMax = Math.max(0.1, params.cIn);
    const etaScale = Math.max(0.15, params.etaApp);

    const macroO2Norm = new Uint8Array(macroN);
    for (let i = 0; i < macroN; i += 1) {
      macroO2Norm[i] = Math.round(255 * Math.max(0, Math.min(1, macro.c[i] / cMax)));
    }

    const clO2Norm = new Uint8Array(clN);
    const clPhiMNorm = new Uint8Array(clN);
    const clPhiSNorm = new Uint8Array(clN);
    const clEtaNorm = new Uint8Array(clN);
    const clRxnNorm = new Uint8Array(clN);

    let maxILoc = 1e-6;
    for (let r = 0; r < cl.reactiveSites.length; r += 1) {
      const val = cl.iLoc[cl.reactiveSites[r]];
      if (val > maxILoc) maxILoc = val;
    }

    for (let i = 0; i < clN; i += 1) {
      clO2Norm[i] = Math.round(255 * Math.max(0, Math.min(1, cl.c[i] / cMax)));
      clPhiMNorm[i] = Math.round(255 * Math.max(0, Math.min(1, cl.phiM[i] / etaScale)));
      clPhiSNorm[i] = Math.round(255 * Math.max(0, Math.min(1, cl.phiS[i] / (etaScale * 0.35 + 1e-6))));
      clEtaNorm[i] = Math.round(255 * Math.max(0, Math.min(1, cl.etaLoc[i] / etaScale)));
      clRxnNorm[i] = Math.round(255 * Math.max(0, Math.min(1, Math.pow(cl.iLoc[i] / maxILoc, 0.55))));
    }

    // Active reaction hotspots for 3D glowing pulses (only reactive sites with non-zero current)
    const hotspots = new Float32Array(cl.reactiveSites.length * 4); // x, y, z, intensity(0..1)
    let hCount = 0;
    for (let r = 0; r < cl.reactiveSites.length; r += 1) {
      const i = cl.reactiveSites[r];
      const val = cl.iLoc[i];
      if (val <= 0) continue;
      const x = i % cl.L;
      const yz = (i - x) / cl.L;
      const y = yz % H;
      const z = Math.floor(yz / H);
      hotspots[hCount * 4] = x;
      hotspots[hCount * 4 + 1] = y;
      hotspots[hCount * 4 + 2] = z;
      hotspots[hCount * 4 + 3] = Math.min(1, Math.pow(val / maxILoc, 0.6));
      hCount += 1;
    }

    return {
      macroStep: macro.t,
      clStep: cl.t,
      params: { ...params },
      macroO2: macroO2Norm,
      macroUx: macro.ux,
      macroUy: macro.uy,
      macroUz: macro.uz,
      macroJx: macro.jx,
      macroJy: macro.jy,
      macroJz: macro.jz,
      clO2: clO2Norm,
      clPhiM: clPhiMNorm,
      clPhiS: clPhiSNorm,
      clEta: clEtaNorm,
      clRxn: clRxnNorm,
      clJx: cl.jx,
      clJy: cl.jy,
      clJz: cl.jz,
      hotspots: hotspots.subarray(0, hCount * 4),
      hotspotCount: hCount,
      maxILoc,
      macroProfile: macro.profileX(),
      clProfile: cl.profileX(),
      diagnostics: cl.diagnostics(),
    };
  }

  // Initial warm-up so user sees an immediate, active concentration front on page load
  step(24);

  return {
    assembly,
    macro,
    cl,
    micro,
    params,
    step,
    updateOperatingParams,
    getSnapshot,
    getMicroSnapshot,
    stepMicroSub,
    selectMicroVoxel,
    reset() {
      macro.reset();
      cl.reset();
      micro.reset();
      micro.step(28);
      microHistory = null;
      step(12);
    },
  };
}
