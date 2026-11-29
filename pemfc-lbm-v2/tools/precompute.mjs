#!/usr/bin/env node
/**
 * Real PEMFC Operating Case Multi-Scale Precomputation Runner.
 *
 * Executes a physically coupled bottom-up -> top-down LBM simulation chain
 * for a standard humidified-air PEMFC cathode point (T = 348 K, RH = 100%,
 * c_in = 7.354 mol/m^3, eta = 0.30 V, seed = 42, demo preset):
 *   1. GDL RVE (100x60x60, dx = 1.0 um)  -> steady D_eff(GDL) + transient O2 playback
 *   2. MPL RVE (80x52x52, dx = 10 nm)    -> steady D_eff(MPL) + transient O2 playback
 *   3. CL RVE  (80x40x40, dx = 5 nm)     -> steady D_eff(CL) + transient O2 + conjugate + B-V ORR playback
 *   4. Overview (142x80x56, dx = 2.5 um) -> injects real D_eff(MPL) & D_eff(CL), simulates half-rib / half-channel O2 depletion
 *
 * Outputs gzipped binary playback caches (`cache/<model>-o2.bin.gz` + `.json`)
 * and a consolidated report (`cache/case-summary.json`).
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import { gzipSync } from 'node:zlib';

import { reconstructGDL } from '../src/engine/reconstruct/gdl.js';
import { reconstructMPL } from '../src/engine/reconstruct/mpl.js';
import { reconstructPTL } from '../src/engine/reconstruct/ptl.js';
import { reconstructCL } from '../src/engine/reconstruct/cl.js';
import { reconstructOverview } from '../src/engine/reconstruct/overview.js';
import { createD3Q7O2Solver } from '../src/engine/d3q7.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const cacheDir = path.resolve(__dirname, '..', 'cache');

const OPERATING_CASE = {
  name: 'PEMFC 常规高湿空气阴极工况 (T=75°C, RH=100%, P_O2=21.3 kPa, η=0.30 V)',
  T_K: 348.0,
  RH: 1.0,
  P_atm: 1.40,
  P_O2_kPa: 21.28,
  cIn_mol_m3: 7.354,
  eta_V: 0.30,
  bulkD_m2_s: 2.84e-5,
  Hi: 1.5,
  kis_m_s: 1.0e-2,
  i0_A_m2: 1.5e-3,
  cRef_mol_m3: 40.0,
  molarMass_kg_mol: 0.032,
  seed: 42,
  size: 'demo',
};

function buildSchedule(totalSteps, frameCount) {
  const set = new Set([0, totalSteps]);
  for (let i = 1; i < frameCount - 1; i += 1) {
    const u = i / (frameCount - 1);
    // Slightly denser sampling early so initial O2 penetration front animates smoothly
    const s = Math.round(totalSteps * Math.pow(u, 1.35));
    set.add(Math.max(1, Math.min(totalSteps, s)));
  }
  return Array.from(set).sort((a, b) => a - b);
}

function cleanArray(typedArr) {
  const out = new Array(typedArr.length);
  for (let i = 0; i < typedArr.length; i += 1) {
    const v = typedArr[i];
    out[i] = Number.isFinite(v) ? Number(v.toFixed(4)) : null;
  }
  return out;
}

function formatTime(seconds) {
  if (seconds === 0) return '0';
  if (seconds < 1e-6) return `${(seconds * 1e9).toFixed(1)} ns`;
  if (seconds < 1e-3) return `${(seconds * 1e6).toFixed(1)} μs`;
  return `${(seconds * 1e3).toFixed(2)} ms`;
}

async function saveModelCache(modelId, structure, frames, binChunks, summary, profileLabels, cMax, wallMs) {
  const totalBytes = binChunks.reduce((acc, b) => acc + b.length, 0);
  const raw = new Uint8Array(totalBytes);
  let off = 0;
  for (const chunk of binChunks) {
    raw.set(chunk, off);
    off += chunk.length;
  }
  const gz = gzipSync(raw, { level: 6 });
  const binFile = `${modelId}-o2.bin.gz`;
  const metaFile = `${modelId}-o2.json`;

  await fs.writeFile(path.join(cacheDir, binFile), gz);
  const meta = {
    version: 1,
    modelId,
    size: OPERATING_CASE.size,
    seed: OPERATING_CASE.seed,
    L: structure.L,
    H: structure.H,
    W: structure.W,
    dx: structure.dx,
    porosity: Number(structure.porosity.toFixed(4)),
    operatingCase: OPERATING_CASE,
    cMax,
    binFile,
    frameCount: frames.length,
    frameBytes: structure.L * structure.H * structure.W,
    gzipBytes: gz.length,
    wallMs: Math.round(wallMs),
    profileLabels,
    summary,
    frames,
  };
  await fs.writeFile(path.join(cacheDir, metaFile), JSON.stringify(meta));
  console.log(
    `  saved ${metaFile} + ${binFile} (${frames.length} frames, ${(gz.length / 1024 / 1024).toFixed(2)} MB gz, ${(wallMs / 1000).toFixed(1)} s)`,
  );
  return meta;
}

function runTransientAndCapture(solver, totalSteps, frameCount, dtPhys, extraSummary = {}) {
  const schedule = buildSchedule(totalSteps, frameCount);
  const frames = [];
  const binChunks = [];

  for (const target of schedule) {
    const delta = target - solver.t;
    if (delta > 0) solver.step(delta);
    const diag = solver.diagnostics();
    const prof = solver.profileX();
    binChunks.push(solver.snapshotBytes());
    frames.push({
      t: solver.t,
      timeS: solver.t * dtPhys,
      timeLabel: formatTime(solver.t * dtPhys),
      primary: cleanArray(prof.primary),
      secondary: cleanArray(prof.secondary),
      diag: {
        inletCurrentAcm2: Number.isFinite(diag.inletCurrentAcm2) ? Number(diag.inletCurrentAcm2.toFixed(4)) : null,
        rxnCurrentAcm2: Number.isFinite(diag.rxnCurrentAcm2) ? Number(diag.rxnCurrentAcm2.toFixed(4)) : null,
        balanceError: Number.isFinite(diag.balanceError) ? Number(diag.balanceError.toFixed(4)) : null,
        rO2Local: Number.isFinite(diag.rO2Local) ? Number(diag.rO2Local.toFixed(2)) : null,
        dEffRatio: Number.isFinite(extraSummary.dEffRatio ?? diag.dEffRatio)
          ? Number((extraSummary.dEffRatio ?? diag.dEffRatio).toFixed(5))
          : null,
        dEffPhys: Number.isFinite(extraSummary.dEffPhys ?? diag.dEffPhys)
          ? Number((extraSummary.dEffPhys ?? diag.dEffPhys).toExponential(3))
          : null,
        totalO2: Number(diag.totalO2.toFixed(1)),
      },
    });
  }
  return { frames, binChunks, finalDiag: solver.diagnostics(), finalProfile: solver.profileX() };
}

async function main() {
  await fs.mkdir(cacheDir, { recursive: true });
  const onlyArg = process.argv.find((a) => a.startsWith('--only='));
  const onlySet = onlyArg ? new Set(onlyArg.slice(7).split(',').map((s) => s.trim())) : null;
  const shouldRun = (id) => !onlySet || onlySet.has(id);

  let existingSummary = {};
  try {
    existingSummary = JSON.parse(await fs.readFile(path.join(cacheDir, 'case-summary.json'), 'utf8')).models || {};
  } catch {
    existingSummary = {};
  }

  const totalStart = performance.now();
  const report = { operatingCase: OPERATING_CASE, models: { ...existingSummary } };

  // =========================================================================
  // 1. GDL RVE (100x60x60, dx = 1.0 um)
  // =========================================================================
  let gdlDeffRatio = report.models.gdl?.dEffRatio ?? 0.50;
  let gdlDeffPhys = report.models.gdl?.dEffPhys ?? 1.43e-5;
  if (shouldRun('gdl')) {
    console.log('\n[1/4] GDL RVE (100x60x60, dx = 1.0 um)...');
    const t0 = performance.now();
    const gdl = reconstructGDL({ size: OPERATING_CASE.size, seed: OPERATING_CASE.seed });

    // 1a. Steady-state D_eff run (tau = 3.0 -> fast diffusive convergence)
    const gdlDeffSolver = createD3Q7O2Solver(gdl, {
      cIn: OPERATING_CASE.cIn_mol_m3,
      cOut: 0,
      tauBulkPorous: 3.0,
      linearInit: true,
      outletMode: 'dirichlet',
      reactionEnabled: false,
    });
    gdlDeffSolver.step(600);
    const gdlDeffDiag = gdlDeffSolver.diagnostics();
    gdlDeffRatio = gdlDeffDiag.dEffRatio;
    gdlDeffPhys = gdlDeffDiag.dEffPhys;
    const gdlTortuosity = gdl.porosity / Math.max(1e-6, gdlDeffDiag.dEffRatio);
    console.log(
      `  GDL steady D_eff: D_eff/D_bulk = ${gdlDeffDiag.dEffRatio.toFixed(4)}, D_eff = ${gdlDeffDiag.dEffPhys.toExponential(3)} m²/s, tortuosity = ${gdlTortuosity.toFixed(2)}, balErr = ${(gdlDeffDiag.balanceError * 100).toFixed(2)}%`,
    );

    // 1b. Transient O2 penetration playback
    const gdlTauTrans = 3.5;
    const gdlDLat = 0.25 * (gdlTauTrans - 0.5);
    const gdlDtPhys = (gdlDLat * gdl.dx * gdl.dx) / OPERATING_CASE.bulkD_m2_s;
    const gdlTransSolver = createD3Q7O2Solver(gdl, {
      cIn: OPERATING_CASE.cIn_mol_m3,
      cOut: 4.60,
      tauBulkPorous: gdlTauTrans,
      linearInit: false,
      outletMode: 'dirichlet',
      reactionEnabled: false,
    });
    const gdlRun = runTransientAndCapture(gdlTransSolver, 600, 40, gdlDtPhys, {
      dEffRatio: gdlDeffDiag.dEffRatio,
      dEffPhys: gdlDeffDiag.dEffPhys,
    });
    const gdlMs = performance.now() - t0;
    const gdlSummary = {
      mode: 'pure-diffusion',
      steps: 600,
      deffSteps: 600,
      stepsPerSec: Number(((600 + 600) / (gdlMs / 1000)).toFixed(1)),
      dEffRatio: Number(gdlDeffDiag.dEffRatio.toFixed(4)),
      dEffPhys: Number(gdlDeffDiag.dEffPhys.toExponential(3)),
      tortuosity: Number(gdlTortuosity.toFixed(2)),
      balanceError: Number(gdlDeffDiag.balanceError.toFixed(4)),
      inletC: OPERATING_CASE.cIn_mol_m3,
      outletC: 4.60,
    };
    await saveModelCache('gdl', gdl, gdlRun.frames, gdlRun.binChunks, gdlSummary, {
      primary: 'GDL 孔隙平均 O₂',
      secondary: null,
    }, OPERATING_CASE.cIn_mol_m3, gdlMs);
    report.models.gdl = gdlSummary;
  }

  // =========================================================================
  // 2. MPL RVE (80x52x52, dx = 10 nm)
  // =========================================================================
  let mplEffRatioBulk = report.models.mpl?.dEffRatio ?? 0.1065;
  if (shouldRun('mpl')) {
    console.log('\n[2/4] MPL RVE (80x52x52, dx = 10 nm)...');
    const t0 = performance.now();
    const mpl = reconstructMPL({ size: OPERATING_CASE.size, seed: OPERATING_CASE.seed });

    const mplDeffSolver = createD3Q7O2Solver(mpl, {
      cIn: OPERATING_CASE.cIn_mol_m3,
      cOut: 0,
      tauBulkPorous: 3.0,
      linearInit: true,
      outletMode: 'dirichlet',
      reactionEnabled: false,
    });
    mplDeffSolver.step(600);
    const mplDeffDiag = mplDeffSolver.diagnostics();
    const dKnMpl = (1 / 3) * Math.sqrt((8 * 8.314 * OPERATING_CASE.T_K) / (Math.PI * OPERATING_CASE.molarMass_kg_mol)) * 150e-9;
    const dPoreMpl = 1 / (1 / dKnMpl + 1 / OPERATING_CASE.bulkD_m2_s);
    const mplKnudsenFactor = dPoreMpl / OPERATING_CASE.bulkD_m2_s;
    const mplEffPhys = mplDeffDiag.dEffRatio * dPoreMpl;
    mplEffRatioBulk = mplEffPhys / OPERATING_CASE.bulkD_m2_s;
    const mplTortuosity = mpl.porosity / Math.max(1e-6, mplDeffDiag.dEffRatio);
    console.log(
      `  MPL steady D_eff: geom D/D_pore = ${mplDeffDiag.dEffRatio.toFixed(4)}, Knudsen factor = ${mplKnudsenFactor.toFixed(3)}, D_eff = ${mplEffPhys.toExponential(3)} m²/s (D_eff/D_bulk = ${mplEffRatioBulk.toFixed(4)}), tortuosity = ${mplTortuosity.toFixed(2)}, balErr = ${(mplDeffDiag.balanceError * 100).toFixed(2)}%`,
    );

    const mplTauTrans = 3.5;
    const mplDLat = 0.25 * (mplTauTrans - 0.5);
    const mplDtPhys = (mplDLat * mpl.dx * mpl.dx) / dPoreMpl;
    const mplTransSolver = createD3Q7O2Solver(mpl, {
      cIn: 5.80,
      cOut: 3.60,
      tauBulkPorous: mplTauTrans,
      linearInit: false,
      outletMode: 'dirichlet',
      reactionEnabled: false,
    });
    const mplRun = runTransientAndCapture(mplTransSolver, 600, 40, mplDtPhys, {
      dEffRatio: mplEffRatioBulk,
      dEffPhys: mplEffPhys,
    });
    const mplMs = performance.now() - t0;
    const mplSummary = {
      mode: 'pure-diffusion',
      steps: 600,
      deffSteps: 600,
      stepsPerSec: Number(((600 + 600) / (mplMs / 1000)).toFixed(1)),
      geomRatio: Number(mplDeffDiag.dEffRatio.toFixed(4)),
      knudsenFactor: Number(mplKnudsenFactor.toFixed(3)),
      dEffRatio: Number(mplEffRatioBulk.toFixed(4)),
      dEffPhys: Number(mplEffPhys.toExponential(3)),
      tortuosity: Number(mplTortuosity.toFixed(2)),
      balanceError: Number(mplDeffDiag.balanceError.toFixed(4)),
      inletC: 5.80,
      outletC: 3.60,
    };
    await saveModelCache('mpl', mpl, mplRun.frames, mplRun.binChunks, mplSummary, {
      primary: 'MPL 孔隙平均 O₂',
      secondary: null,
    }, OPERATING_CASE.cIn_mol_m3, mplMs);
    report.models.mpl = mplSummary;
  }

  // =========================================================================
  // 2b. Composite PTL (GDL + Cracked MPL, 100x56x56, dx = 2.0 um)
  // =========================================================================
  if (shouldRun('ptl')) {
    console.log('\n[PTL] Composite GDL + MPL RVE (100x56x56, dx = 2.0 um)...');
    const t0 = performance.now();
    const ptl = reconstructPTL({ size: OPERATING_CASE.size, seed: OPERATING_CASE.seed });

    const ptlTauTrans = 3.5;
    const ptlDLat = 0.25 * (ptlTauTrans - 0.5);
    const ptlDtPhys = (ptlDLat * ptl.dx * ptl.dx) / OPERATING_CASE.bulkD_m2_s;
    const ptlTransSolver = createD3Q7O2Solver(ptl, {
      cIn: OPERATING_CASE.cIn_mol_m3,
      cOut: 1.18,
      tauBulkPorous: ptlTauTrans,
      ptlMplDiffRatio: 0.36,
      linearInit: false,
      outletMode: 'dirichlet',
      reactionEnabled: false,
    });
    const ptlRun = runTransientAndCapture(ptlTransSolver, 950, 44, ptlDtPhys, {
      dEffRatio: 0.28,
      dEffPhys: 0.28 * OPERATING_CASE.bulkD_m2_s,
    });
    const ptlMs = performance.now() - t0;
    const ptlSummary = {
      mode: 'composite-diffusion',
      steps: 950,
      inletC: OPERATING_CASE.cIn_mol_m3,
      outletC: 1.18,
      porosityGdl: Number(ptl.porosityGdl.toFixed(4)),
      porosityMpl: Number(ptl.porosityMpl.toFixed(4)),
    };
    await saveModelCache('ptl', ptl, ptlRun.frames, ptlRun.binChunks, ptlSummary, {
      primary: 'GDL+MPL 孔隙平均 O₂',
      secondary: null,
    }, OPERATING_CASE.cIn_mol_m3, ptlMs);
    report.models.ptl = ptlSummary;
  }

  // =========================================================================
  // 3. CL RVE (80x40x40, dx = 5 nm, 4-phase + Knudsen + Conjugate + Butler-Volmer)
  // =========================================================================
  let clDeffRatio = report.models.cl?.dEffRatio ?? 0.0322;
  if (shouldRun('cl')) {
    console.log('\n[3/4] CL RVE (80x40x40, dx = 5 nm)...');
    const t0 = performance.now();
    const cl = reconstructCL({ size: OPERATING_CASE.size, seed: OPERATING_CASE.seed });

    const clDeffSolver = createD3Q7O2Solver(cl, {
      cIn: OPERATING_CASE.cIn_mol_m3,
      cOut: 0,
      T: OPERATING_CASE.T_K,
      RH: OPERATING_CASE.RH,
      dt: 4e-12,
      molarMass: OPERATING_CASE.molarMass_kg_mol,
      reactionEnabled: false,
      outletMode: 'dirichlet',
      linearInit: true,
    });
    clDeffSolver.step(1200);
    const clDeffDiag = clDeffSolver.diagnostics();
    clDeffRatio = clDeffDiag.dEffRatio;
    console.log(
      `  CL pure-diffusion D_eff (1200 steps): D_eff = ${clDeffDiag.dEffPhys.toExponential(3)} m²/s, D_eff/D_bulk = ${clDeffDiag.dEffRatio.toFixed(4)}, balErr = ${(clDeffDiag.balanceError * 100).toFixed(2)}%`,
    );

    const clDt = 1e-11;
    const clSteps = 4000;
    const clSolver = createD3Q7O2Solver(cl, {
      cIn: OPERATING_CASE.cIn_mol_m3,
      T: OPERATING_CASE.T_K,
      RH: OPERATING_CASE.RH,
      eta: OPERATING_CASE.eta_V,
      Hi: OPERATING_CASE.Hi,
      kis: OPERATING_CASE.kis_m_s,
      i0: OPERATING_CASE.i0_A_m2,
      cRef: OPERATING_CASE.cRef_mol_m3,
      dt: clDt,
      molarMass: OPERATING_CASE.molarMass_kg_mol,
      reactionEnabled: true,
      outletMode: 'zeroFlux',
      linearInit: false,
    });
    const clRun = runTransientAndCapture(clSolver, clSteps, 60, clDt, {
      dEffRatio: clDeffDiag.dEffRatio,
      dEffPhys: clDeffDiag.dEffPhys,
    });
    const clMs = performance.now() - t0;
    const clFinal = clRun.finalDiag;
    console.log(
      `  CL reactive run (${clSteps} steps = ${(clSteps * clDt * 1e9).toFixed(1)} ns): i_rxn = ${clFinal.rxnCurrentAcm2.toFixed(3)} A/cm², i_in = ${clFinal.inletCurrentAcm2.toFixed(2)} A/cm², R_O2_local = ${clFinal.rO2Local.toFixed(1)} s/m, reactiveSites = ${clFinal.reactiveCount}`,
    );
    const clSummary = {
      mode: 'diffusion-reaction',
      steps: clSteps,
      deffSteps: 1200,
      timeNs: Number((clSteps * clDt * 1e9).toFixed(1)),
      stepsPerSec: Number(((clSteps + 1200) / (clMs / 1000)).toFixed(1)),
      dEffRatio: Number(clDeffDiag.dEffRatio.toFixed(4)),
      dEffPhys: Number(clDeffDiag.dEffPhys.toExponential(3)),
      inletCurrentAcm2: Number(clFinal.inletCurrentAcm2.toFixed(3)),
      rxnCurrentAcm2: Number(clFinal.rxnCurrentAcm2.toFixed(3)),
      balanceError: Number(clFinal.balanceError.toFixed(4)),
      rO2Local: Number(clFinal.rO2Local.toFixed(1)),
      reactiveCount: clFinal.reactiveCount,
      avgPoreNm: Number((cl.avgPoreVox * cl.dx * 1e9).toFixed(1)),
      poreMidC: Number((clRun.finalProfile.primary[Math.floor(cl.L / 2)] || 0).toFixed(2)),
      ionMidC: Number((clRun.finalProfile.secondary[Math.floor(cl.L / 2)] || 0).toFixed(2)),
    };
    await saveModelCache('cl', cl, clRun.frames, clRun.binChunks, clSummary, {
      primary: '孔隙平均 O₂',
      secondary: '离聚物平均 O₂',
    }, OPERATING_CASE.cIn_mol_m3, clMs);
    report.models.cl = clSummary;
  }

  // =========================================================================
  // 4. Overview Full-Stack (142x80x56, dx = 2.5 um) — Upscaled from real RVE D_eff!
  // =========================================================================
  if (shouldRun('overview')) {
    console.log('\n[4/4] Overview Stack (142x80x56, dx = 2.5 um) using real MPL & CL D_eff...');
    const t0 = performance.now();
    const overview = reconstructOverview({ size: OPERATING_CASE.size, seed: OPERATING_CASE.seed });
    const ovTau = 10.5;
    const ovDLat = 0.25 * (ovTau - 0.5);
    const ovDtPhys = (ovDLat * overview.dx * overview.dx) / OPERATING_CASE.bulkD_m2_s;
    const ovSteps = 1800; // ~0.99 ms physical diffusion across 200 um GDL + 30 um MPL + 10 um CL

    const ovSolver = createD3Q7O2Solver(overview, {
      cIn: OPERATING_CASE.cIn_mol_m3,
      dt: ovDtPhys,
      bulkD: OPERATING_CASE.bulkD_m2_s,
      tauBulkPorous: ovTau,
      dEffRatioMPL: mplEffRatioBulk,
      dEffRatioCL: Math.max(0.03, clDeffRatio),
      overviewRxnRate: 0.004, // Realistic ~2.0 A/cm^2 cathode operating current density
      reactionEnabled: true,
      outletMode: 'zeroFlux',
      linearInit: false,
    });
    const ovRun = runTransientAndCapture(ovSolver, ovSteps, 45, ovDtPhys, {
      dEffRatio: gdlDeffRatio,
      dEffPhys: gdlDeffPhys,
    });
    const ovMs = performance.now() - t0;
    const ovFinal = ovRun.finalDiag;
    const clX = overview.zones.xCl0 + 1;
    const underChannelClC = ovRun.finalProfile.primary[clX];
    const underRibClC = ovRun.finalProfile.secondary[clX];
    const ribDropPct = underChannelClC > 0 ? ((underChannelClC - underRibClC) / underChannelClC) * 100 : 0;
    console.log(
      `  Overview (${ovSteps} steps = ${(ovSteps * ovDtPhys * 1e3).toFixed(2)} ms): i_rxn = ${ovFinal.rxnCurrentAcm2.toFixed(3)} A/cm², i_in = ${ovFinal.inletCurrentAcm2.toFixed(3)} A/cm², CL c_channel = ${underChannelClC.toFixed(2)} vs c_rib = ${underRibClC.toFixed(2)} mol/m³ (-${ribDropPct.toFixed(1)}%)`,
    );
    const ovSummary = {
      mode: 'stack-homogenized',
      steps: ovSteps,
      timeMs: Number((ovSteps * ovDtPhys * 1e3).toFixed(2)),
      stepsPerSec: Number((ovSteps / (ovMs / 1000)).toFixed(1)),
      dEffRatioGDL: Number(gdlDeffRatio.toFixed(4)),
      dEffRatioMPL: Number(mplEffRatioBulk.toFixed(4)),
      dEffRatioCL: Number(clDeffRatio.toFixed(4)),
      dEffPhys: Number(gdlDeffPhys.toExponential(3)),
      inletCurrentAcm2: Number(ovFinal.inletCurrentAcm2.toFixed(3)),
      rxnCurrentAcm2: Number(ovFinal.rxnCurrentAcm2.toFixed(3)),
      balanceError: Number(ovFinal.balanceError.toFixed(4)),
      rO2Local: Number(ovFinal.rO2Local.toFixed(1)),
      underChannelClC: Number(underChannelClC.toFixed(2)),
      underRibClC: Number(underRibClC.toFixed(2)),
      ribDropPct: Number(ribDropPct.toFixed(1)),
    };
    await saveModelCache('overview', overview, ovRun.frames, ovRun.binChunks, ovSummary, {
      primary: '沟下平均 O₂',
      secondary: '脊下平均 O₂',
    }, OPERATING_CASE.cIn_mol_m3, ovMs);
    report.models.overview = ovSummary;
  }

  const totalSec = (performance.now() - totalStart) / 1000;
  report.lastRunSeconds = Number(totalSec.toFixed(1));
  await fs.writeFile(path.join(cacheDir, 'case-summary.json'), JSON.stringify(report, null, 2));
  console.log(`\nPrecompute finished cleanly in ${totalSec.toFixed(1)} s -> cache/case-summary.json`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
