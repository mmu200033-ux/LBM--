import { MACRO_PHASE } from './phases.js';
import { reconstructGDL } from './reconstruct-gdl.js';
import { reconstructMPL } from './reconstruct-mpl.js';
import { reconstructCL } from './reconstruct-cl.js';

/**
 * Assembles the complete 5-zone PEMFC cathode stack:
 *   Zone 1: Flow Channel + Bipolar Plate Ribs (Lx_ch = 14)
 *   Zone 2: Gas Diffusion Layer — GDL fibers (Lx_gdl = 24)
 *   Zone 3: Microporous Layer — MPL carbon clusters (Lx_mpl = 12)
 *   Zone 4: Catalyst Layer — CL 4-phase microstructure (Lx_cl = 40)
 *   Zone 5: Proton Exchange Membrane — PEM visual slab (Lx_pem = 8)
 *
 * Zones 1–3 form a unified 3D Macro-Meso LBM domain (50 x 24 x 24) solving
 * D3Q19 gas convection/permeation + D3Q7 O2 advection-diffusion.
 * Zone 4 forms the Pore-Scale CL LBM domain (40 x 24 x 24, dx = 5 nm) solving
 * 3-field coupled D3Q7 MRT (O2 + phi_m + phi_s + Butler-Volmer), bidirectionally
 * coupled to Zone 3's outlet interface.
 */
export function buildCellAssembly(params = {}) {
  const H = params.H ?? 24;
  const W = params.W ?? 24;
  const LxCh = params.LxCh ?? 14;
  const LxGdl = params.LxGdl ?? 24;
  const LxMpl = params.LxMpl ?? 12;
  const LxCl = params.LxCl ?? 40;
  const LxPem = params.LxPem ?? 8;

  const seed = params.seed ?? 42;

  const gdl = reconstructGDL({
    L: LxGdl,
    H,
    W,
    porosity: params.gdlPorosity ?? 0.72,
    fiberRadius: 1.15,
    seed,
  });

  const mpl = reconstructMPL({
    L: LxMpl,
    H,
    W,
    porosity: params.mplPorosity ?? 0.48,
    sphereRadius: 1.75,
    seed,
  });

  const cl = reconstructCL({
    L: LxCl,
    H,
    W,
    dx: 5e-9,
    porosity: params.clPorosity ?? 0.40,
    ptc: params.ptc ?? 0.60,
    ic: params.ic ?? 0.45,
    seed,
  });

  // Assemble unified Macro-Meso voxel grid: [0..LxCh) Channel+Ribs, [LxCh..LxCh+LxGdl) GDL, [LxCh+LxGdl..Lmacro) MPL
  const Lmacro = LxCh + LxGdl + LxMpl;
  const Nmacro = Lmacro * H * W;
  const macroPhase = new Uint8Array(Nmacro);
  const macroZone = new Uint8Array(Nmacro); // 0=Channel, 1=GDL, 2=MPL
  const mIdx = (x, y, z) => x + Lmacro * (y + H * z);

  // Bipolar plate rib geometry: solid current-collector ribs on y < ribHeight and y >= H - ribHeight
  // Open gas flow channel in the center: ribHeight <= y < H - ribHeight, flowing along +z
  const ribHeight = Math.floor(H * 0.25); // 6 voxels top & bottom rib, 12 voxels central channel

  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      const isRib = y < ribHeight || y >= H - ribHeight;
      for (let x = 0; x < LxCh; x += 1) {
        const i = mIdx(x, y, z);
        macroZone[i] = 0;
        if (x === 0) {
          macroPhase[i] = MACRO_PHASE.RIB; // Outer bipolar plate back wall
        } else {
          macroPhase[i] = isRib ? MACRO_PHASE.RIB : MACRO_PHASE.GAS;
        }
      }
      for (let x = 0; x < LxGdl; x += 1) {
        const i = mIdx(LxCh + x, y, z);
        macroZone[i] = 1;
        macroPhase[i] = gdl.phase[x + LxGdl * (y + H * z)];
      }
      for (let x = 0; x < LxMpl; x += 1) {
        const i = mIdx(LxCh + LxGdl + x, y, z);
        macroZone[i] = 2;
        macroPhase[i] = mpl.phase[x + LxMpl * (y + H * z)];
      }
    }
  }

  return {
    H,
    W,
    dims: {
      LxCh,
      LxGdl,
      LxMpl,
      LxCl,
      LxPem,
      Lmacro,
      Ltotal: Lmacro + LxCl + LxPem,
      ribHeight,
    },
    macro: {
      L: Lmacro,
      H,
      W,
      phase: macroPhase,
      zone: macroZone,
      xGdlStart: LxCh,
      xMplStart: LxCh + LxGdl,
    },
    gdl,
    mpl,
    cl,
  };
}
