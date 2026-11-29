import test from 'node:test';
import assert from 'node:assert/strict';
import { parseImportedGpuFiles } from '../src/ui/result-importer.js';

function makeFakeFile(name, content) {
  return {
    name,
    async text() {
      return typeof content === 'string' ? content : new TextDecoder().decode(content);
    },
    async arrayBuffer() {
      if (content instanceof Uint8Array) return content.buffer.slice(content.byteOffset, content.byteOffset + content.byteLength);
      return new TextEncoder().encode(content).buffer;
    },
  };
}

test('parseImportedGpuFiles parses pemfc_coupled_lbm.cu (.json + .bin) 4-field bundle', async () => {
  const L = 4; const H = 3; const W = 2; const N = L * H * W;
  const bin = new Uint8Array(4 * N);
  bin.fill(200, 0, N);          // o2
  bin.fill(150, N, 2 * N);      // h2o
  bin.fill(100, 2 * N, 3 * N);  // electron
  bin.fill(220, 3 * N, 4 * N);  // proton

  const meta = JSON.stringify({
    format: 'pemfc-lbm-v2-gpu',
    modelId: 'cl',
    L, H, W,
    steps: 50000,
    currentAcm2: 1.42,
    ranges: { o2: [0, 7.354], h2o: [11, 16], electron: [0, 2], proton: [0.3, 0.44] },
  });

  const parsed = await parseImportedGpuFiles(
    [makeFakeFile('gpu_cl.json', meta), makeFakeFile('gpu_cl.bin', bin)],
    { modelId: 'cl', L, H, W },
  );
  assert.equal(parsed.steps, 50000);
  assert.equal(parsed.fields.o2.bytes[0], 200);
  assert.equal(parsed.fields.h2o.bytes[0], 150);
  assert.equal(parsed.fields.electron.bytes[0], 100);
  assert.equal(parsed.fields.proton.bytes[0], 220);
  assert.equal(parsed.fields.o2.profile.primary.length, L);
});

test('parseImportedGpuFiles parses legacy mass_transfer.cu Tecplot Concentration*.dat', async () => {
  const L = 4; const H = 2; const W = 2;
  const lines = [
    'TITLE="FLOW"',
    'VARIABLES="X","Y","Z","Oxygen","elec","ionic","overpotential"',
    'ZONE I=4 J=2 K=2 F="POINT"',
    '0 0 0 7.0 0.001 0.40 0.399',
    '1 0 0 5.0 0.002 0.39 0.388',
    '2 1 1 3.5 0.003 0.38 0.377',
  ].join('\n');

  const parsed = await parseImportedGpuFiles(
    [makeFakeFile('Concentration1.dat', lines)],
    { modelId: 'cl', L, H, W },
  );
  assert.equal(parsed.steps, 3);
  assert.equal(parsed.fields.o2.bytes[0], 255);
  assert.ok(parsed.fields.proton.bytes[0] === 255);
});
