import fs from 'node:fs/promises';
import path from 'node:path';
import { reconstructGDL } from '../src/engine/reconstruct/gdl.js';
import { reconstructMPL } from '../src/engine/reconstruct/mpl.js';
import { reconstructCL } from '../src/engine/reconstruct/cl.js';
import { reconstructOverview } from '../src/engine/reconstruct/overview.js';
import { EXPORT_SPECS, serializePhaseDat, serializePoreSizeDat, buildExportManifest } from '../src/engine/export.js';

function parseArgs(argv) {
  const args = { model: 'cl', size: 'demo', seed: 42, out: './exports' };
  for (let i = 0; i < argv.length; i += 1) {
    const key = argv[i];
    if (!key.startsWith('--')) continue;
    const name = key.slice(2);
    const val = argv[i + 1];
    if (val === undefined || val.startsWith('--')) continue;
    i += 1;
    args[name] = ['seed', 'L', 'H', 'W'].includes(name) ? Number(val) : val;
  }
  return args;
}

const args = parseArgs(process.argv.slice(2));
const builders = {
  gdl: reconstructGDL,
  mpl: reconstructMPL,
  cl: reconstructCL,
  overview: reconstructOverview,
};
const build = builders[args.model];
if (!build) {
  console.error(`Unknown --model "${args.model}". Expected one of: gdl, mpl, cl, overview`);
  process.exit(1);
}

const t0 = performance.now();
const structure = build(args);
const spec = EXPORT_SPECS[structure.modelId];
const outDir = path.resolve(process.cwd(), args.out);
await fs.mkdir(outDir, { recursive: true });

const phasePath = path.join(outDir, spec.phaseFilename);
await fs.writeFile(phasePath, serializePhaseDat(structure), 'utf8');
console.log(`Wrote ${phasePath} (${structure.L}x${structure.H}x${structure.W}, porosity=${(structure.porosity * 100).toFixed(2)}%)`);

if (structure.poreSize && spec.poreFilename) {
  const porePath = path.join(outDir, spec.poreFilename);
  await fs.writeFile(porePath, serializePoreSizeDat(structure), 'utf8');
  console.log(`Wrote ${porePath}`);
}

const manifestPath = path.join(outDir, `${structure.modelId}_manifest.json`);
await fs.writeFile(manifestPath, JSON.stringify(buildExportManifest(structure, args.seed), null, 2), 'utf8');
console.log(`Wrote ${manifestPath} in ${((performance.now() - t0) / 1000).toFixed(2)}s`);
