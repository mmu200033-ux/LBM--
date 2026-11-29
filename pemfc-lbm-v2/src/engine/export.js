/**
 * CUDA / C `.dat` voxel & pore-size exporter matching the exact file order verified
 * in the lab source files:
 *   - `mass_transfer.cu` (`cl_c.dat`, `3Dporesize_c.dat`):
 *       for (z = 0..W-1) for (y = 0..H-1) for (x = 0..L-1) -> space-separated
 *   - `MPL重构.cu` (`mpl1_c.dat`):
 *       for (k = 0..W-1) for (j = 0..H-1) for (i = 0..L-1) -> space-separated
 *   - `gdl（xin）.c` (`generated_fibers.dat`):
 *       idx3d(x, y, z) = z*L*H + y*L + x -> newline-separated
 *
 * Notice that all three use the identical linear serialization order `z -> y -> x`
 * (`index = x + L * (y + H * z)`), matching our internal TypedArray layout 1:1.
 */

export const EXPORT_SPECS = Object.freeze({
  cl: {
    phaseFilename: 'cl_c.dat',
    poreFilename: '3Dporesize_c.dat',
    separator: ' ',
    indexFormula: 'for z (0..W-1) -> for y (0..H-1) -> for x (0..L-1) [z*H*L + y*L + x]',
    phaseLegend: '0=pore, 1=ionomer, 2=carbon, 3=pt, 4=buffer, 5=wall',
    sourceRef: 'mass_transfer.cu (initboundary L120-189) / carbon.c (output_c L47-56)',
  },
  mpl: {
    phaseFilename: 'mpl1_c.dat',
    poreFilename: null,
    separator: ' ',
    indexFormula: 'for z (0..W-1) -> for y (0..H-1) -> for x (0..L-1) [z*H*L + y*L + x]',
    phaseLegend: '0=pore, 1=solid',
    sourceRef: 'MPL重构.cu (output_c L385-394)',
  },
  gdl: {
    phaseFilename: 'generated_fibers.dat',
    poreFilename: null,
    separator: '\n',
    indexFormula: 'idx3d(x,y,z) = z*L*H + y*L + x',
    phaseLegend: '0=pore, 1=fiber',
    sourceRef: 'gdl（xin）.c (L41-43, L217-222)',
  },
  ptl: {
    phaseFilename: 'ptl_gdl_mpl_c.dat',
    poreFilename: null,
    separator: ' ',
    indexFormula: 'for z (0..W-1) -> for y (0..H-1) -> for x (0..L-1) [z*H*L + y*L + x]',
    phaseLegend: '0=pore/crack, 1=gdl_fiber, 2=mpl_solid',
    sourceRef: 'gdl（xin）.c + MPL重构.cu (Composite PTL)',
  },
  overview: {
    phaseFilename: 'overview_stack_c.dat',
    poreFilename: null,
    separator: ' ',
    indexFormula: 'for z (0..W-1) -> for y (0..H-1) -> for x (0..L-1) [z*H*L + y*L + x]',
    phaseLegend: '0=pore/channel, 1=rib, 2=gdl_fiber, 3=mpl_homog, 4=cl_homog, 5=pem',
    sourceRef: 'PEMFC v2 overview (Δx = 2.5 μm)',
  },
});

/**
 * Serialize structure.phase into chunked text matching the target CUDA source format.
 */
export function serializePhaseDat(structure) {
  const spec = EXPORT_SPECS[structure.modelId] || EXPORT_SPECS.overview;
  const { L, H, W, phase } = structure;
  const sep = spec.separator;
  const rows = [];
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      const base = L * (y + H * z);
      const line = new Array(L);
      for (let x = 0; x < L; x += 1) {
        line[x] = phase[base + x];
      }
      rows.push(line.join(sep));
    }
  }
  return rows.join(sep === '\n' ? '\n' : ' ') + (sep === '\n' ? '\n' : ' ');
}

/**
 * Serialize structure.poreSize (CL 13-direction local pore diameters) for `3Dporesize_c.dat`.
 */
export function serializePoreSizeDat(structure) {
  if (!structure.poreSize) return null;
  const { L, H, W, poreSize } = structure;
  const rows = [];
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      const base = L * (y + H * z);
      const line = new Array(L);
      for (let x = 0; x < L; x += 1) {
        line[x] = poreSize[base + x].toFixed(4);
      }
      rows.push(line.join(' '));
    }
  }
  return rows.join(' ') + ' ';
}

/**
 * Parse a whitespace-delimited `.dat` text file back into a typed array for round-trip verification.
 */
export function parseDatText(text, { isFloat = false } = {}) {
  const tokens = text.trim().split(/\s+/);
  const out = isFloat ? new Float32Array(tokens.length) : new Uint8Array(tokens.length);
  for (let i = 0; i < tokens.length; i += 1) {
    out[i] = isFloat ? Number.parseFloat(tokens[i]) : Number.parseInt(tokens[i], 10);
  }
  return out;
}

/**
 * Metadata manifest accompanying exported `.dat` files so downstream CUDA runs know exact dims & Δx.
 */
export function buildExportManifest(structure, seed) {
  const spec = EXPORT_SPECS[structure.modelId] || EXPORT_SPECS.overview;
  return {
    modelId: structure.modelId,
    L: structure.L,
    H: structure.H,
    W: structure.W,
    totalVoxels: structure.L * structure.H * structure.W,
    dxMeters: structure.dx,
    seed,
    porosity: structure.porosity,
    fractions: structure.fractions,
    files: {
      phase: spec.phaseFilename,
      poreSize: structure.poreSize ? spec.poreFilename : null,
    },
    indexOrder: spec.indexFormula,
    phaseLegend: spec.phaseLegend,
    sourceRef: spec.sourceRef,
  };
}
