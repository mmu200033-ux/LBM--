import test from 'node:test';
import assert from 'node:assert/strict';
import { reconstructCL } from '../src/engine/reconstruct/cl.js';
import { reconstructGDL } from '../src/engine/reconstruct/gdl.js';
import { reconstructMPL } from '../src/engine/reconstruct/mpl.js';
import { serializePhaseDat, serializePoreSizeDat, parseDatText } from '../src/engine/export.js';

test('CL .dat phase & poreSize round-trip preserves exact z->y->x index order', () => {
  const cl = reconstructCL({ L: 24, H: 14, W: 14, seed: 7 });
  const phaseTxt = serializePhaseDat(cl);
  const parsedPhase = parseDatText(phaseTxt, { isFloat: false });
  assert.equal(parsedPhase.length, cl.L * cl.H * cl.W);
  assert.deepEqual(parsedPhase, cl.phase);

  // Verify explicit (x, y, z) coordinate lookup in CUDA z*H*L + y*L + x order
  const x = 9; const y = 6; const z = 11;
  const cudaIdx = z * cl.H * cl.L + y * cl.L + x;
  assert.equal(parsedPhase[cudaIdx], cl.phase[x + cl.L * (y + cl.H * z)]);

  const poreTxt = serializePoreSizeDat(cl);
  const parsedPore = parseDatText(poreTxt, { isFloat: true });
  assert.equal(parsedPore.length, cl.L * cl.H * cl.W);
  for (let i = 0; i < parsedPore.length; i += 1) {
    assert.ok(Math.abs(parsedPore[i] - cl.poreSize[i]) < 1e-3);
  }
});

test('GDL newline-delimited .dat and MPL space-delimited .dat round-trip cleanly', () => {
  const gdl = reconstructGDL({ L: 20, H: 14, W: 14, seed: 11 });
  const gdlTxt = serializePhaseDat(gdl);
  assert.ok(gdlTxt.includes('\n'), 'GDL export matches gdl（xin）.c newline-delimited format');
  assert.deepEqual(parseDatText(gdlTxt), gdl.phase);

  const mpl = reconstructMPL({ L: 20, H: 14, W: 14, seed: 13 });
  const mplTxt = serializePhaseDat(mpl);
  assert.deepEqual(parseDatText(mplTxt), mpl.phase);
});
