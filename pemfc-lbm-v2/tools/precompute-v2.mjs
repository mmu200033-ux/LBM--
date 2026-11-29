#!/usr/bin/env node
/**
 * V2 Full Multi-Physics Converged PEMFC Precomputation Suite
 *
 * Solves ALL 4 coupled physical fields (O₂, H₂O + liquid flooding s_w, e⁻ φ_s, H⁺ φ_m)
 * to strict algebraic conservation (< 1% 4-way balance error) across all 4 scales:
 *   1. GDL RVE (100×60×60, Δx = 1.0 μm)  -> O₂ + H₂O + e⁻ (real D_eff & σ_eff)
 *   2. MPL RVE (80×52×52, Δx = 10 nm)    -> O₂ + H₂O + e⁻ (real Knudsen D_eff & σ_eff)
 *   3. CL RVE  (80×40×40, Δx = 5 nm)     -> 6 polarization operating points, 4-field coupled
 *   4. Overview (142×80×56, Δx = 2.5 μm) -> upscaled from real RVE properties, 6 polarization
 *                                           operating points + exact voltage loss breakdown!
 *
 * Outputs gzipped multi-physics caches `cache/mp-<model>.json` + `cache/mp-<model>.bin.gz`
 * and master summary `cache/mp-summary.json`.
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
import {
  solvePorousRVE,
  solveCLCoupled,
  solveOverviewCoupled,
  quantizeField,
} from '../src/engine/coupled-solver.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const cacheDir = path.resolve(__dirname, '..', 'cache');

const FIELD_ORDER = ['o2', 'h2o', 'electron', 'proton'];

const BASE_CASE = {
  T: 348.0,
  RH: 0.90,
  P_atm: 1.40,
  seed: 42,
  size: 'demo',
};

const OVERVIEW_POINTS = [
  { id: 'low',      label: '低载',     regime: '活化极化区',     phiMPem: 0.28 },
  { id: 'mid-low',  label: '轻中载',   regime: '欧姆区前段',     phiMPem: 0.35 },
  { id: 'rated',    label: '额定工况', regime: '欧姆区最佳效率', phiMPem: 0.42 },
  { id: 'high',     label: '高载',     regime: '欧姆/水淹过渡',  phiMPem: 0.50 },
  { id: 'peak',     label: '峰值功率', regime: '最大输出功率点', phiMPem: 0.58 },
  { id: 'limiting', label: '浓差水淹', regime: '浓差与水淹极限', phiMPem: 0.68 },
];

const CL_POINTS = [
  { id: 'low',      label: '低载',     regime: '活化极化区',     phiMPem: 0.34 },
  { id: 'mid-low',  label: '轻中载',   regime: '欧姆区前段',     phiMPem: 0.39 },
  { id: 'rated',    label: '额定工况', regime: '欧姆区最佳效率', phiMPem: 0.44 },
  { id: 'high',     label: '高载',     regime: '高电流反应区',   phiMPem: 0.49 },
  { id: 'peak',     label: '峰值功率', regime: '最大输出功率点', phiMPem: 0.55 },
  { id: 'limiting', label: '浓差水淹', regime: '氧传质极限区',   phiMPem: 0.62 },
];

function packPointFields(result) {
  const chunks = [];
  const metaFields = {};
  for (const fid of FIELD_ORDER) {
    const f = result.fields[fid];
    chunks.push(quantizeField(f.data, f.mask, f.vMin, f.vMax));
    metaFields[fid] = {
      vMin: Number(f.vMin.toFixed(4)),
      vMax: Number(f.vMax.toFixed(4)),
      unit: f.unit,
      profile: f.profile,
      profileLabels: f.profileLabels,
      diag: f.diag || null,
    };
  }
  return { chunks, metaFields };
}

async function saveMultiphysicsCache(modelId, structure, pointsMeta, binChunks, wallMs, defaultPointIdx = 0) {
  const totalBytes = binChunks.reduce((acc, b) => acc + b.length, 0);
  const raw = new Uint8Array(totalBytes);
  let off = 0;
  for (const ch of binChunks) {
    raw.set(ch, off);
    off += ch.length;
  }
  const gz = gzipSync(raw, { level: 6 });
  const binFile = `mp-${modelId}.bin.gz`;
  const metaFile = `mp-${modelId}.json`;

  await fs.writeFile(path.join(cacheDir, binFile), gz);
  const meta = {
    version: 2,
    modelId,
    size: BASE_CASE.size,
    seed: BASE_CASE.seed,
    L: structure.L,
    H: structure.H,
    W: structure.W,
    dx: structure.dx,
    porosity: Number(structure.porosity.toFixed(4)),
    operatingCase: BASE_CASE,
    binFile,
    defaultPointIdx,
    pointCount: pointsMeta.length,
    gzipBytes: gz.length,
    wallMs: Math.round(wallMs),
    points: pointsMeta,
  };
  await fs.writeFile(path.join(cacheDir, metaFile), JSON.stringify(meta));
  console.log(
    `  saved ${metaFile} + ${binFile} (${pointsMeta.length} pts × 4 fields, ${(gz.length / 1024 / 1024).toFixed(2)} MB gz, ${(wallMs / 1000).toFixed(1)} s)`,
  );
  return meta;
}

async function main() {
  await fs.mkdir(cacheDir, { recursive: true });
  const onlyArg = process.argv.find((a) => a.startsWith('--only='));
  const onlySet = onlyArg ? new Set(onlyArg.slice(7).split(',').map((s) => s.trim())) : null;
  const shouldRun = (id) => !onlySet || onlySet.has(id);

  let existing = {};
  try {
    existing = JSON.parse(await fs.readFile(path.join(cacheDir, 'mp-summary.json'), 'utf8')).models || {};
  } catch { existing = {}; }

  const totalStart = performance.now();
  const summary = { operatingCase: BASE_CASE, models: { ...existing } };

  // =========================================================================
  // 1. GDL RVE (100×60×60, Δx = 1.0 μm)
  // =========================================================================
  let rGdl = null;
  if (shouldRun('gdl')) {
    console.log('\n[1/4] GDL RVE converged multi-field (O₂ + H₂O + e⁻)...');
    const t0 = performance.now();
    const gdl = reconstructGDL({ size: BASE_CASE.size, seed: BASE_CASE.seed });
    rGdl = solvePorousRVE(gdl, BASE_CASE);
    const gdlPacked = packPointFields(rGdl);
    const gdlMs = performance.now() - t0;
    console.log(
      `  GDL: D_eff/D_bulk = ${(rGdl.fields.o2.diag.dEffRatio * 100).toFixed(1)}% (balErr ${(rGdl.fields.o2.diag.balanceError * 100).toFixed(4)}%), ` +
      `sigma_eff = ${rGdl.fields.electron.diag.sigmaEff.toFixed(1)} S/m (balErr ${(rGdl.fields.electron.diag.balanceError * 100).toFixed(4)}%)`,
    );
    await saveMultiphysicsCache('gdl', gdl, [{
      id: 'steady',
      label: '稳态基准',
      regime: '多孔扩散/导电',
      cSat: Number(rGdl.props.cSat.toFixed(2)),
      maxBalErr: Math.max(rGdl.fields.o2.diag.balanceError, rGdl.fields.h2o.diag.balanceError, rGdl.fields.electron.diag.balanceError),
      fields: gdlPacked.metaFields,
    }], gdlPacked.chunks, gdlMs, 0);
    summary.models.gdl = {
      dEffRatio: Number(rGdl.fields.o2.diag.dEffRatio.toFixed(4)),
      dEffPhys: Number(rGdl.fields.o2.diag.dEffPhys.toExponential(3)),
      tortuosity: Number(rGdl.fields.o2.diag.tortuosity.toFixed(2)),
      sigmaEff: Number(rGdl.fields.electron.diag.sigmaEff.toFixed(1)),
      sigmaEffRatio: Number(rGdl.fields.electron.diag.sigmaEffRatio.toFixed(4)),
      o2BalErr: rGdl.fields.o2.diag.balanceError,
      eBalErr: rGdl.fields.electron.diag.balanceError,
      wallSec: Number((gdlMs / 1000).toFixed(1)),
    };
  }

  // =========================================================================
  // 2. MPL RVE (80×52×52, Δx = 10 nm)
  // =========================================================================
  let mplDEffRatio = summary.models.mpl?.dEffRatio ?? 0.106;
  let mplSigmaRatio = summary.models.mpl?.sigmaEffRatio ?? 0.193;
  if (shouldRun('mpl')) {
    console.log('\n[2/4] MPL RVE converged multi-field (O₂ + H₂O + e⁻)...');
    const t0 = performance.now();
    const mpl = reconstructMPL({ size: BASE_CASE.size, seed: BASE_CASE.seed });
    const rMpl = solvePorousRVE(mpl, BASE_CASE);
    mplDEffRatio = rMpl.fields.o2.diag.dEffRatio;
    mplSigmaRatio = rMpl.fields.electron.diag.sigmaEffRatio;
    const mplPacked = packPointFields(rMpl);
    const mplMs = performance.now() - t0;
    console.log(
      `  MPL: D_eff/D_bulk = ${(mplDEffRatio * 100).toFixed(1)}% (balErr ${(rMpl.fields.o2.diag.balanceError * 100).toFixed(4)}%), ` +
      `sigma_eff = ${rMpl.fields.electron.diag.sigmaEff.toFixed(1)} S/m (ratio ${(mplSigmaRatio * 100).toFixed(1)}%)`,
    );
    await saveMultiphysicsCache('mpl', mpl, [{
      id: 'steady',
      label: '稳态基准',
      regime: '微孔层扩散/导电',
      cSat: Number(rMpl.props.cSat.toFixed(2)),
      maxBalErr: Math.max(rMpl.fields.o2.diag.balanceError, rMpl.fields.h2o.diag.balanceError, rMpl.fields.electron.diag.balanceError),
      fields: mplPacked.metaFields,
    }], mplPacked.chunks, mplMs, 0);
    summary.models.mpl = {
      dEffRatio: Number(mplDEffRatio.toFixed(4)),
      dEffPhys: Number(rMpl.fields.o2.diag.dEffPhys.toExponential(3)),
      tortuosity: Number(rMpl.fields.o2.diag.tortuosity.toFixed(2)),
      sigmaEff: Number(rMpl.fields.electron.diag.sigmaEff.toFixed(1)),
      sigmaEffRatio: Number(mplSigmaRatio.toFixed(4)),
      o2BalErr: rMpl.fields.o2.diag.balanceError,
      eBalErr: rMpl.fields.electron.diag.balanceError,
      wallSec: Number((mplMs / 1000).toFixed(1)),
    };
  }

  // =========================================================================
  // 2b. Composite PTL (GDL + Cracked MPL, 100×56×56, Δx = 2.0 μm)
  // =========================================================================
  if (shouldRun('ptl')) {
    console.log('\n[PTL] Composite GDL + MPL converged multi-field (O₂ + H₂O + e⁻)...');
    const t0 = performance.now();
    const ptl = reconstructPTL({ size: BASE_CASE.size, seed: BASE_CASE.seed });
    const rPtl = solvePorousRVE(ptl, BASE_CASE);
    const ptlPacked = packPointFields(rPtl);
    const ptlMs = performance.now() - t0;
    console.log(
      `  PTL: D_eff/D_bulk = ${(rPtl.fields.o2.diag.dEffRatio * 100).toFixed(1)}% (balErr ${(rPtl.fields.o2.diag.balanceError * 100).toFixed(4)}%), ` +
      `sigma_eff = ${rPtl.fields.electron.diag.sigmaEff.toFixed(1)} S/m (balErr ${(rPtl.fields.electron.diag.balanceError * 100).toFixed(4)}%)`,
    );
    await saveMultiphysicsCache('ptl', ptl, [{
      id: 'steady',
      label: '稳态基准',
      regime: 'GDL+MPL 复合传质/导电',
      cSat: Number(rPtl.props.cSat.toFixed(2)),
      maxBalErr: Math.max(rPtl.fields.o2.diag.balanceError, rPtl.fields.h2o.diag.balanceError, rPtl.fields.electron.diag.balanceError),
      fields: ptlPacked.metaFields,
    }], ptlPacked.chunks, ptlMs, 0);
    summary.models.ptl = {
      dEffRatio: Number(rPtl.fields.o2.diag.dEffRatio.toFixed(4)),
      dEffPhys: Number(rPtl.fields.o2.diag.dEffPhys.toExponential(3)),
      tortuosity: Number(rPtl.fields.o2.diag.tortuosity.toFixed(2)),
      sigmaEff: Number(rPtl.fields.electron.diag.sigmaEff.toFixed(1)),
      sigmaEffRatio: Number(rPtl.fields.electron.diag.sigmaEffRatio.toFixed(4)),
      o2BalErr: rPtl.fields.o2.diag.balanceError,
      eBalErr: rPtl.fields.electron.diag.balanceError,
      wallSec: Number((ptlMs / 1000).toFixed(1)),
    };
  }

  // =========================================================================
  // 3. CL RVE (80×40×40, Δx = 5 nm) — 6 Coupled Polarization Points!
  // =========================================================================
  let clEffProps = {
    dEffO2Phys: summary.models.cl?.dEffO2Phys ?? 9.2e-7,
    dEffO2Ratio: summary.models.cl?.dEffO2Ratio ?? 0.0324,
    sigmaEff: summary.models.cl?.sigmaEff ?? 750,
  };
  if (shouldRun('cl')) {
    console.log('\n[3/4] CL RVE 6-point converged 4-field coupled polarization sweep...');
    const t0 = performance.now();
    const cl = reconstructCL({ size: BASE_CASE.size, seed: BASE_CASE.seed });
    const clPointsMeta = [];
    const clChunks = [];

    for (let k = 0; k < CL_POINTS.length; k += 1) {
      const spec = CL_POINTS[k];
      const rCl = solveCLCoupled(cl, {
        ...BASE_CASE,
        phiMPem: spec.phiMPem,
        computeEffectiveProps: k === 0,
        maxOuter: 12,
      });
      if (k === 0) {
        clEffProps = {
          dEffO2Phys: rCl.summary.dEffO2Phys,
          dEffO2Ratio: rCl.summary.dEffO2Ratio,
          kappaEff: rCl.summary.kappaEff,
          sigmaEff: rCl.summary.sigmaEff,
        };
      }
      const s = rCl.summary;
      const maxBal = Math.max(s.o2BalErr, s.hBalErr, s.eBalErr, s.h2oBalErr);
      console.log(
        `  CL [${spec.label}] phi_m=${spec.phiMPem.toFixed(2)}V => V=${s.vCell.toFixed(3)}V, i=${s.currentAcm2.toFixed(2)} A/cm², P=${s.powerWcm2.toFixed(2)} W/cm², ` +
        `Δφ_H+=${s.protonDropMv.toFixed(1)}mV, R_O2=${s.rO2Local.toFixed(0)} s/m, maxBalErr=${(maxBal * 100).toFixed(3)}%`,
      );
      const packed = packPointFields(rCl);
      clChunks.push(...packed.chunks);
      clPointsMeta.push({
        id: spec.id,
        label: spec.label,
        regime: spec.regime,
        phiMPem: spec.phiMPem,
        eRev: Number(rCl.props.eRev.toFixed(4)),
        vCell: Number(s.vCell.toFixed(4)),
        currentAcm2: Number(s.currentAcm2.toFixed(3)),
        powerWcm2: Number(s.powerWcm2.toFixed(3)),
        cSat: Number(rCl.props.cSat.toFixed(2)),
        dEffO2Phys: Number(clEffProps.dEffO2Phys.toExponential(3)),
        dEffO2Ratio: Number(clEffProps.dEffO2Ratio.toFixed(4)),
        rO2Local: Number(s.rO2Local.toFixed(1)),
        protonDropMv: Number(s.protonDropMv.toFixed(2)),
        electronDropMv: Number(s.electronDropMv.toFixed(3)),
        maxSw: Number(s.maxSw.toFixed(4)),
        o2BalErr: Number(s.o2BalErr.toExponential(2)),
        hBalErr: Number(s.hBalErr.toExponential(2)),
        eBalErr: Number(s.eBalErr.toExponential(2)),
        h2oBalErr: Number(s.h2oBalErr.toExponential(2)),
        maxBalErr: Number(maxBal.toExponential(2)),
        fields: packed.metaFields,
      });
    }
    const clMs = performance.now() - t0;
    await saveMultiphysicsCache('cl', cl, clPointsMeta, clChunks, clMs, 2);
    summary.models.cl = {
      dEffO2Ratio: clEffProps.dEffO2Ratio,
      dEffO2Phys: clEffProps.dEffO2Phys,
      sigmaEff: Number(clEffProps.sigmaEff.toFixed(1)),
      points: clPointsMeta.map(({ id, label, vCell, currentAcm2, powerWcm2, rO2Local, protonDropMv, maxBalErr }) => ({
        id, label, vCell, currentAcm2, powerWcm2, rO2Local, protonDropMv, maxBalErr,
      })),
      wallSec: Number((clMs / 1000).toFixed(1)),
    };
  }

  // =========================================================================
  // 4. Overview Full-Stack (142×80×56, Δx = 2.5 μm) — Upscaled 6-Point I-V Curve!
  // =========================================================================
  if (shouldRun('overview')) {
    console.log('\n[4/4] Overview Stack 6-point converged 4-field polarization sweep...');
    const t0 = performance.now();
    const overview = reconstructOverview({ size: BASE_CASE.size, seed: BASE_CASE.seed });
    const ovPointsMeta = [];
    const ovChunks = [];

    for (let k = 0; k < OVERVIEW_POINTS.length; k += 1) {
      const spec = OVERVIEW_POINTS[k];
      const rOv = solveOverviewCoupled(overview, {
        ...BASE_CASE,
        phiMPem: spec.phiMPem,
        dEffRatioMPL: mplDEffRatio,
        dEffRatioCL: Math.max(0.025, clEffProps.dEffO2Ratio),
        sigmaEffRatioMPL: mplSigmaRatio,
        sigmaEffRatioCL: Math.max(0.10, clEffProps.sigmaEff / 5000.0),
        maxOuter: 8,
      });
      const s = rOv.summary;
      console.log(
        `  OV [${spec.label}] phi_m=${spec.phiMPem.toFixed(2)}V => V=${s.vCell.toFixed(3)}V, i=${s.currentAcm2.toFixed(2)} A/cm², P=${s.powerWcm2.toFixed(2)} W/cm², ` +
        `ribO2=-${s.ribO2DropPct.toFixed(1)}%, maxSw=${(s.maxSw * 100).toFixed(1)}%, maxBalErr=${(s.maxBalErr * 100).toFixed(4)}%`,
      );
      const packed = packPointFields(rOv);
      ovChunks.push(...packed.chunks);
      ovPointsMeta.push({
        id: spec.id,
        label: spec.label,
        regime: spec.regime,
        phiMPem: spec.phiMPem,
        eRev: Number(s.eRev.toFixed(4)),
        vCell: Number(s.vCell.toFixed(4)),
        currentAcm2: Number(s.currentAcm2.toFixed(3)),
        powerWcm2: Number(s.powerWcm2.toFixed(3)),
        cSat: Number(rOv.props.cSat.toFixed(2)),
        rO2Total: Number(s.rO2Total.toFixed(1)),
        underChannelClO2: Number(s.underChannelClO2.toFixed(2)),
        underRibClO2: Number(s.underRibClO2.toFixed(2)),
        ribO2DropPct: Number(s.ribO2DropPct.toFixed(1)),
        underChannelClSw: Number(s.underChannelClSw.toFixed(3)),
        underRibClSw: Number(s.underRibClSw.toFixed(3)),
        maxSw: Number(s.maxSw.toFixed(4)),
        losses: {
          etaAct: Number(s.losses.etaAct.toFixed(4)),
          etaOhmProton: Number(s.losses.etaOhmProton.toFixed(4)),
          etaOhmElectron: Number(s.losses.etaOhmElectron.toFixed(4)),
          etaConc: Number(s.losses.etaConc.toFixed(4)),
        },
        o2BalErr: Number(s.o2BalErr.toExponential(2)),
        hBalErr: Number(s.hBalErr.toExponential(2)),
        eBalErr: Number(s.eBalErr.toExponential(2)),
        h2oBalErr: Number(s.h2oBalErr.toExponential(2)),
        maxBalErr: Number(s.maxBalErr.toExponential(2)),
        fields: packed.metaFields,
      });
    }
    const ovMs = performance.now() - t0;
    await saveMultiphysicsCache('overview', overview, ovPointsMeta, ovChunks, ovMs, 2);
    summary.models.overview = {
      points: ovPointsMeta.map(({ id, label, regime, vCell, currentAcm2, powerWcm2, ribO2DropPct, maxSw, maxBalErr, losses }) => ({
        id, label, regime, vCell, currentAcm2, powerWcm2, ribO2DropPct, maxSw, maxBalErr, losses,
      })),
      wallSec: Number((ovMs / 1000).toFixed(1)),
    };
  }

  summary.totalWallSec = Number(((performance.now() - totalStart) / 1000).toFixed(1));
  await fs.writeFile(path.join(cacheDir, 'mp-summary.json'), JSON.stringify(summary, null, 2));
  console.log(`\nV2 Full Multi-Physics Precompute completed in ${summary.totalWallSec} s -> cache/mp-summary.json`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
