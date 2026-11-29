#!/usr/bin/env node
/**
 * Parallel 3-Core Precomputation of Real 3D D3Q19 Shan-Chen Two-Phase Liquid Water Simulations
 * Matching Ye Shengjie (Tianjin Univ. 2022) Fig. 3-2(a) (GDL), Fig. 4-2 (CL), and Full-Stack Overview.
 *
 * Outputs `cache/{gdl,cl,overview}-twophase.{json,bin.gz}`.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';
import { performance } from 'node:perf_hooks';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const cacheDir = path.resolve(__dirname, '..', 'cache');
const workerPath = path.resolve(__dirname, 'twophase-worker.mjs');

async function runWorker(sceneId) {
  return new Promise((resolve, reject) => {
    const w = new Worker(workerPath, { workerData: { sceneId, cacheDir } });
    w.on('message', (msg) => {
      if (msg.log) console.log(msg.log);
      else if (msg.error) reject(new Error(`[${sceneId}] ${msg.error}`));
      else if (msg.done) {
        console.log(`  ✔ [${sceneId}] ${msg.summary}`);
        resolve(msg);
      }
    });
    w.on('error', reject);
    w.on('exit', (code) => {
      if (code !== 0) reject(new Error(`Worker ${sceneId} exited with code ${code}`));
    });
  });
}

async function main() {
  await fs.mkdir(cacheDir, { recursive: true });
  const t0 = performance.now();
  const requested = process.argv.slice(2);
  const scenes = requested.length > 0 ? requested : ['overview', 'ptl', 'cl'];
  console.log(`Launching ${scenes.length} parallel D3Q19 Shan-Chen Two-Phase LBM worker(s): ${scenes.join(', ')}...`);
  await Promise.all(scenes.map((id) => runWorker(id)));
  console.log(`\nShan-Chen two-phase droplet cache(s) completed in ${((performance.now() - t0) / 1000).toFixed(1)} s!`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
