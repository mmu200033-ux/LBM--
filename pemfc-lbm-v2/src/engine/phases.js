/**
 * Unified phase code definitions for both:
 *  - Partition RVE models (matching exact C/CUDA source conventions)
 *  - Overview model (true thickness ratio, homogenized MPL & CL)
 */

// Catalyst Layer (CL) phases — strictly matches `mass_transfer.cu` boundary[]
export const CL_PHASE = Object.freeze({
  PORE: 0,
  IONOMER: 1,
  CARBON: 2,
  PT: 3,
  BUFFER: 4,
  WALL: 5,
});

// GDL / MPL binary phases — matches `gdl（xin）.c` & `MPL重构.cu`
export const POROUS_PHASE = Object.freeze({
  PORE: 0,
  SOLID: 1,
});

// Unified PTL (GDL + MPL composite) phases — bonded carbon fibers + cracked carbon-black MPL
export const PTL_PHASE = Object.freeze({
  PORE: 0,      // Connected open pores (GDL macropores + MPL mesopores & through-plane cracks)
  GDL_FIBER: 1, // Hydrophobic GDL carbon paper fiber (θ = 120°)
  MPL_SOLID: 2, // Dense hydrophobic MPL carbon-black agglomerate (θ = 135°)
});

// Overview model phases (unified Δx = 2.5 μm)
export const OVERVIEW_PHASE = Object.freeze({
  PORE: 0,       // Open gas space (Flow channel + GDL pores)
  RIB: 1,        // Bipolar plate rib/collector (solid)
  GDL_FIBER: 2,  // Real voxelized GDL carbon paper fiber (Ø ~8 μm)
  MPL_HOMOG: 3,  // Homogenized MPL voxel (30 μm = 12 voxels, D_eff(MPL))
  CL_HOMOG: 4,   // Homogenized CL voxel (10 μm = 4 voxels, D_eff(CL) + active reaction)
  PEM: 5,        // Dense Nafion PEM membrane (15 μm = 6 voxels, zero O2 flux)
});

// Scheme A (Light Swiss Scientific Studio #ECEEF0) high-contrast phase visual metadata
export const PHASE_STYLES = Object.freeze({
  overview: {
    [OVERVIEW_PHASE.PORE]:      { name: '孔隙 / 气道', color: 0xe2e8f0, hex: '#94A3B8', solid: false },
    [OVERVIEW_PHASE.RIB]:       { name: '双极板脊',     color: 0x334155, hex: '#334155', solid: true },
    [OVERVIEW_PHASE.GDL_FIBER]: { name: 'GDL 碳纤维',   color: 0x4b5563, hex: '#4B5563', solid: true },
    [OVERVIEW_PHASE.MPL_HOMOG]: { name: 'MPL (均匀化)', color: 0x1e293b, hex: '#1E293B', solid: true },
    [OVERVIEW_PHASE.CL_HOMOG]:  { name: 'CL (均匀化)',  color: 0xb45309, hex: '#B45309', solid: true },
    [OVERVIEW_PHASE.PEM]:       { name: 'PEM 质子膜',   color: 0x7dd3fc, hex: '#38BDF8', solid: true, translucent: true, opacity: 0.45 },
  },
  gdl: {
    [POROUS_PHASE.PORE]:  { name: 'GDL 孔隙',   color: 0xe2e8f0, hex: '#94A3B8', solid: false },
    [POROUS_PHASE.SOLID]: { name: 'GDL 碳纤维', color: 0x475569, hex: '#475569', solid: true },
  },
  mpl: {
    [POROUS_PHASE.PORE]:  { name: 'MPL 孔隙',       color: 0xe2e8f0, hex: '#94A3B8', solid: false },
    [POROUS_PHASE.SOLID]: { name: 'MPL 疏水碳黑',   color: 0x262d38, hex: '#262D38', solid: true },
  },
  ptl: {
    [PTL_PHASE.PORE]:      { name: 'PTL 孔隙 / 裂缝', color: 0xe2e8f0, hex: '#94A3B8', solid: false },
    [PTL_PHASE.GDL_FIBER]: { name: 'GDL 碳纤维',     color: 0x4b5563, hex: '#4B5563', solid: true },
    [PTL_PHASE.MPL_SOLID]: { name: 'MPL 疏水碳黑',   color: 0x57534e, hex: '#57534E', solid: true },
  },
  cl: {
    [CL_PHASE.PORE]:    { name: '孔隙',   color: 0xe2e8f0, hex: '#94A3B8', solid: false },
    [CL_PHASE.IONOMER]: { name: '离聚物', color: 0x38bdf8, hex: '#0284C7', solid: true, translucent: true, opacity: 0.48 },
    [CL_PHASE.CARBON]:  { name: '碳载体', color: 0x334155, hex: '#334155', solid: true },
    [CL_PHASE.PT]:      { name: '铂 (Pt)', color: 0xd97706, hex: '#D97706', solid: true },
    [CL_PHASE.BUFFER]:  { name: '缓冲层', color: 0x99f6e4, hex: '#0F766E', solid: false, translucent: true, opacity: 0.22 },
    [CL_PHASE.WALL]:    { name: '壁面',   color: 0x1e293b, hex: '#1E293B', solid: true },
  },
});
