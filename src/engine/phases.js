/**
 * Unified phase identifiers across the multi-layer PEMFC electrode stack.
 * CL phase codes (0..5) match Li Xing's mass_transfer.cu boundary[] convention.
 */
export const CL_PHASE = Object.freeze({
  PORE: 0,
  IONOMER: 1,
  CARBON: 2,
  PT: 3,
  BUFFER: 4,
  WALL: 5,
});

export const MACRO_PHASE = Object.freeze({
  GAS: 0,       // Open gas space (Channel flow, GDL pore, MPL pore)
  RIB: 1,       // Bipolar plate land/rib (solid current collector)
  GDL_FIBER: 2, // Carbon paper fiber cylinder (gdl（xin）.c)
  MPL_SOLID: 3, // Hydrophobic carbon-black agglomerate (MPL重构.cu)
  WALL: 4,      // Domain wall
});

export const LAYER_ID = Object.freeze({
  CHANNEL: 'channel',
  GDL: 'gdl',
  MPL: 'mpl',
  CL: 'cl',
  PEM: 'pem',
});

export const CL_PHASE_META = Object.freeze({
  [CL_PHASE.PORE]:    { name: '孔隙',   en: 'Pore',     color: 0x1e293b, hex: '#475569' },
  [CL_PHASE.IONOMER]: { name: '离聚物', en: 'Ionomer',  color: 0x38bdf8, hex: '#38bdf8' },
  [CL_PHASE.CARBON]:  { name: '碳载体', en: 'Carbon',   color: 0x334155, hex: '#64748b' },
  [CL_PHASE.PT]:      { name: '铂颗粒', en: 'Platinum', color: 0xf59e0b, hex: '#f59e0b' },
  [CL_PHASE.BUFFER]:  { name: '缓冲层', en: 'Buffer',   color: 0x0ea5e9, hex: '#0ea5e9' },
  [CL_PHASE.WALL]:    { name: '壁面',   en: 'Wall',     color: 0x0f172a, hex: '#1e293b' },
});
