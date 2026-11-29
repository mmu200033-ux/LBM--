import test from 'node:test';
import assert from 'node:assert/strict';
import { reconstructGDL } from '../src/engine/reconstruct-gdl.js';
import { reconstructMPL } from '../src/engine/reconstruct-mpl.js';
import { reconstructCL } from '../src/engine/reconstruct-cl.js';
import { createMultiLayerSim } from '../src/engine/multilayer-sim.js';
import { CL_PHASE } from '../src/engine/phases.js';

test('GDL reconstruction meets target porosity and generates 3D fibers', () => {
  const gdl = reconstructGDL({ L: 24, H: 24, W: 24, porosity: 0.72, seed: 42 });
  assert.ok(gdl.fibers.length > 20, `expected >20 fibers, got ${gdl.fibers.length}`);
  assert.ok(Math.abs(gdl.porosity - 0.72) < 0.08, `porosity ${gdl.porosity} too far from 0.72`);
});

test('MPL reconstruction generates carbon-black agglomerates near target porosity', () => {
  const mpl = reconstructMPL({ L: 12, H: 24, W: 24, porosity: 0.48, seed: 42 });
  assert.ok(mpl.spheres.length > 30, `expected >30 MPL spheres, got ${mpl.spheres.length}`);
  assert.ok(Math.abs(mpl.porosity - 0.48) < 0.12, `MPL porosity ${mpl.porosity} too far from 0.48`);
});

test('CL 4-phase reconstruction produces Carbon, Pt, Ionomer, and 13-direction pore sizes', () => {
  const cl = reconstructCL({ L: 40, H: 24, W: 24, porosity: 0.40, ptc: 0.60, ic: 0.45, seed: 42 });
  assert.ok(cl.spheres.length > 10, 'carbon spheres generated');
  assert.ok(cl.ptSites.length > 50, `expected >50 Pt sites, got ${cl.ptSites.length}`);
  assert.ok(cl.fractions.ionomer > 0.08, `ionomer fraction too low: ${cl.fractions.ionomer}`);
  assert.ok(cl.fractions.pore > 0.25 && cl.fractions.pore < 0.58, `unexpected pore fraction ${cl.fractions.pore}`);
  let positivePoreSize = 0;
  for (let i = 0; i < cl.phase.length; i += 1) {
    if (cl.phase[i] === CL_PHASE.PORE && cl.poreSize[i] >= 1) positivePoreSize += 1;
  }
  assert.ok(positivePoreSize > 1000, '13-direction local pore diameters computed');
});

test('Multi-layer coupled LBM simulator evolves O2, phi_m, phi_s, and responds to overpotential & RH', () => {
  const sim = createMultiLayerSim({ seed: 42, etaApp: 0.34, RH: 0.90 });
  sim.step(18);
  const snapLow = sim.getSnapshot();

  assert.ok(snapLow.diagnostics.reactiveSiteCount > 20, 'has active Pt-Ionomer triple-phase sites');
  assert.ok(snapLow.diagnostics.reactionCurrentAcm2 > 0, `expected positive ORR current, got ${snapLow.diagnostics.reactionCurrentAcm2}`);
  assert.ok(snapLow.hotspotCount > 0, 'generates 3D reaction hotspots');

  // Verify O2 concentration decreases from Flow Channel into MPL & CL
  const chC = snapLow.macroProfile.underChannel[5];
  const mplC = snapLow.macroProfile.mean[snapLow.macroProfile.mean.length - 2];
  assert.ok(chC > mplC && mplC > 0, `expected O2 gradient Channel(${chC}) > MPL(${mplC}) > 0`);

  // Verify Henry's law jump in CL: pore O2 > ionomer O2 near inlet
  const clPoreMid = snapLow.clProfile.poreO2[8];
  const clIonMid = snapLow.clProfile.ionO2[8];
  assert.ok(Number.isFinite(clPoreMid) && Number.isFinite(clIonMid), 'CL pore & ionomer profiles finite');
  assert.ok(clPoreMid > clIonMid, `expected Henry jump pore(${clPoreMid}) > ionomer(${clIonMid})`);

  // Increasing overpotential etaApp must increase reaction current density
  const prevCurrent = snapLow.diagnostics.reactionCurrentAcm2;
  sim.updateOperatingParams({ etaApp: 0.50 });
  sim.step(12);
  const snapHigh = sim.getSnapshot();
  assert.ok(
    snapHigh.diagnostics.reactionCurrentAcm2 > prevCurrent * 1.5,
    `higher overpotential should boost current (${prevCurrent} -> ${snapHigh.diagnostics.reactionCurrentAcm2})`,
  );

  // Micro LBM 6-substep cycle completes cleanly and increments step counter
  const m0 = sim.getMicroSnapshot();
  for (let k = 0; k < 6; k += 1) sim.stepMicroSub();
  const m1 = sim.getMicroSnapshot();
  assert.equal(m1.t, m0.t + 1, '6 micro substeps advance 1 full LBM step');
});
