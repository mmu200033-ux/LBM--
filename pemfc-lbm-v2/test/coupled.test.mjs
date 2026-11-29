import test from 'node:test';
import assert from 'node:assert/strict';
import { reconstructGDL } from '../src/engine/reconstruct/gdl.js';
import { reconstructMPL } from '../src/engine/reconstruct/mpl.js';
import { reconstructPTL } from '../src/engine/reconstruct/ptl.js';
import { reconstructCL } from '../src/engine/reconstruct/cl.js';
import { reconstructOverview } from '../src/engine/reconstruct/overview.js';
import { solvePorousRVE, solveCLCoupled, solveOverviewCoupled } from '../src/engine/coupled-solver.js';

test('GDL & MPL converged multi-field RVE achieves <2% flux conservation for O2, H2O, and e-', () => {
  const gdl = reconstructGDL({ L: 64, H: 40, W: 40, seed: 42 });
  const rGdl = solvePorousRVE(gdl);
  assert.ok(rGdl.fields.o2.diag.balanceError < 0.02, `GDL O2 balErr ${rGdl.fields.o2.diag.balanceError}`);
  assert.ok(rGdl.fields.h2o.diag.balanceError < 0.02, `GDL H2O balErr ${rGdl.fields.h2o.diag.balanceError}`);
  assert.ok(rGdl.fields.electron.diag.balanceError < 0.02, `GDL e- balErr ${rGdl.fields.electron.diag.balanceError}`);
  assert.ok(rGdl.fields.o2.diag.dEffRatio > 0.25 && rGdl.fields.o2.diag.dEffRatio < gdl.porosity);
  assert.ok(rGdl.fields.electron.diag.sigmaEffRatio > 0.005 && rGdl.fields.electron.diag.sigmaEffRatio < 1.0);

  const mpl = reconstructMPL({ L: 36, H: 24, W: 24, seed: 42 });
  const rMpl = solvePorousRVE(mpl);
  assert.ok(rMpl.fields.o2.diag.balanceError < 0.02, `MPL O2 balErr ${rMpl.fields.o2.diag.balanceError}`);
  assert.ok(rMpl.fields.o2.diag.dEffRatio < rGdl.fields.o2.diag.dEffRatio, 'MPL D_eff < GDL D_eff');

  const ptl = reconstructPTL({ L: 69, H: 32, W: 32, LxGdl: 60, seed: 42 });
  assert.equal(ptl.zones.xMpl0 / (ptl.L - ptl.zones.xMpl0), 20 / 3, 'PTL enforces exact GDL:MPL = 20:3 thickness ratio');
  assert.ok(ptl.porosityGdl > ptl.porosityMpl, 'GDL region must be more porous than bonded MPL');
  assert.ok(ptl.fractions.gdlFiber > 0.10 && ptl.fractions.mplSolid > 0.04, 'PTL contains both GDL fibers and thin MPL carbon black');
  const rPtl = solvePorousRVE(ptl);
  assert.ok(rPtl.fields.o2.diag.balanceError < 0.02, `PTL O2 balErr ${rPtl.fields.o2.diag.balanceError}`);
  assert.ok(rPtl.fields.h2o.diag.balanceError < 0.02, `PTL H2O balErr ${rPtl.fields.h2o.diag.balanceError}`);
  assert.ok(rPtl.fields.electron.diag.balanceError < 0.02, `PTL e- balErr ${rPtl.fields.electron.diag.balanceError}`);
  assert.ok(rPtl.fields.o2.diag.dEffRatio > rMpl.fields.o2.diag.dEffRatio && rPtl.fields.o2.diag.dEffRatio < rGdl.fields.o2.diag.dEffRatio, 'Composite PTL D_eff lies between MPL and GDL');
});

test('CL 4-field coupled solver achieves <2% 4-way conservation (O2 = H+ = e- = H2O/2) and Henry jump', () => {
  const cl = reconstructCL({ L: 36, H: 20, W: 20, seed: 42 });
  const res = solveCLCoupled(cl, { phiMPem: 0.40, computeEffectiveProps: true });
  const s = res.summary;

  assert.ok(s.currentAcm2 > 0.05, `expected realistic current, got ${s.currentAcm2}`);
  assert.ok(s.o2BalErr < 0.02, `CL O2 balErr=${s.o2BalErr}`);
  assert.ok(s.hBalErr < 0.02, `CL H+ balErr=${s.hBalErr}`);
  assert.ok(s.eBalErr < 0.02, `CL e- balErr=${s.eBalErr}`);
  assert.ok(s.h2oBalErr < 0.02, `CL H2O balErr=${s.h2oBalErr}`);
  assert.ok(s.protonDropMv > 0, 'proton potential drops from PEM into CL');
  assert.ok(s.electronDropMv > 0, 'electron potential rises slightly from collector to Pt');

  // Verify Henry law jump (pore O2 > ionomer O2)
  const mid = Math.floor(cl.L / 2);
  assert.ok(res.fields.o2.profile.primary[mid] > res.fields.o2.profile.secondary[mid] * 1.2, 'pore > ionomer O2');
});

test('Overview 4-field coupled solver satisfies 4-way conservation, under-rib O2 drop, under-rib flooding, and exact voltage loss sum', () => {
  const ov = reconstructOverview({ size: 'demo', seed: 42 });
  const low = solveOverviewCoupled(ov, { phiMPem: 0.30, maxOuter: 5 });
  const high = solveOverviewCoupled(ov, { phiMPem: 0.50, maxOuter: 8 });

  assert.ok(high.summary.currentAcm2 > low.summary.currentAcm2 * 2, 'higher driving potential yields higher current');
  assert.ok(high.summary.vCell < low.summary.vCell, 'higher current lowers terminal cell voltage');
  assert.ok(high.summary.maxBalErr < 0.025, `Overview 4-way balance error ${high.summary.maxBalErr}`);
  assert.ok(high.summary.underChannelClO2 > high.summary.underRibClO2, 'under-rib O2 starvation');
  assert.ok(high.summary.underRibClSw >= high.summary.underChannelClSw, 'under-rib accumulates more water');

  // Exact voltage loss decomposition: E_rev - V_cell === etaAct + etaOhmProton + etaOhmElectron + etaConc
  const L = high.summary.losses;
  const sumLoss = L.etaAct + L.etaOhmProton + L.etaOhmElectron + L.etaConc;
  const totalDrop = high.summary.eRev - high.summary.vCell;
  assert.ok(Math.abs(sumLoss - totalDrop) < 1e-4, `Loss sum ${sumLoss} === E_rev - V_cell ${totalDrop}`);
});
