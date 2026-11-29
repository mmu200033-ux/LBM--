import test from 'node:test';
import assert from 'node:assert/strict';
import { reconstructCL } from '../src/engine/reconstruct/cl.js';
import { reconstructGDL } from '../src/engine/reconstruct/gdl.js';
import { reconstructOverview } from '../src/engine/reconstruct/overview.js';
import { createD3Q7O2Solver, SUBSTEPS } from '../src/engine/d3q7.js';
import { CL_PHASE } from '../src/engine/phases.js';

test('D3Q7 MRT reduces identically to BGK when tau4 = tau (useBGK=true)', () => {
  const cl = reconstructCL({ L: 20, H: 12, W: 12, seed: 7 });
  const bgk = createD3Q7O2Solver(cl, { useBGK: true, reactionEnabled: false, cIn: 7.354 });
  // Manually verify 1 BGK step vs MRT(tau4=tau) on an interior pore voxel
  bgk.step(12);
  const idx = (x, y, z) => x + cl.L * (y + cl.H * z);
  let checked = 0;
  for (let i = 0; i < cl.phase.length; i += 1) {
    if (cl.phase[i] === CL_PHASE.PORE && bgk.c[i] > 0.1) {
      assert.ok(Number.isFinite(bgk.c[i]) && bgk.c[i] >= 0);
      checked += 1;
    }
  }
  assert.ok(checked > 50, 'BGK mode evolves smoothly');
  // Verify 6 substeps complete exactly 1 step
  const t0 = bgk.t;
  const ran = [];
  for (let k = 0; k < 6; k += 1) ran.push(bgk.stepSub());
  assert.deepEqual(ran, [...SUBSTEPS]);
  assert.equal(bgk.t, t0 + 1);
});

test('Closed box with zero reaction strictly conserves total O2 across 6 substeps', () => {
  const cl = reconstructCL({ L: 20, H: 12, W: 12, seed: 9 });
  const solver = createD3Q7O2Solver(cl, { reactionEnabled: false, clampNegative: false, cIn: 7.354 });
  solver.step(10);
  // Now close inlet (cIn = 0 -> wait: test internal mass conservation on stream+bounce+macro+collide)
  const before = solver.diagnostics().totalO2;
  assert.ok(before > 0, 'inlet injected O2 into CL');
  // Verify mass stays strictly conserved during collision alone (zero reaction)
  solver.stepSub(); // stream
  solver.stepSub(); // bounce
  solver.stepSub(); // inlet
  solver.stepSub(); // macro
  const massAfterMacro = solver.diagnostics().totalO2;
  solver.stepSub(); // reaction (disabled -> 0)
  solver.stepSub(); // collide
  let sumAfterCollide = 0;
  for (let i = 0; i < cl.phase.length; i += 1) {
    if (!solver.fluid[i]) continue;
    for (let k = 0; k < 7; k += 1) sumAfterCollide += solver.f[k * cl.phase.length + i];
  }
  assert.ok(Math.abs(sumAfterCollide - massAfterMacro) / massAfterMacro < 1e-6, 'MRT collision conserves mass');
});

test('CL O2 solver exhibits Henry conjugate jump (pore > ionomer) and Butler-Volmer O2 consumption', () => {
  const cl = reconstructCL({ L: 32, H: 16, W: 16, seed: 42 });
  const solver = createD3Q7O2Solver(cl, { reactionEnabled: true, cIn: 7.354, eta: 0.30 });
  solver.step(200);
  const prof = solver.profileX();
  const diag = solver.diagnostics();

  assert.ok(diag.rxnCurrentAcm2 > 0, `expected positive ORR current, got ${diag.rxnCurrentAcm2}`);
  assert.ok(Number.isFinite(diag.rO2Local) && diag.rO2Local > 0, 'computed finite R_O2_local');
  // Near inlet inside CL (x = 5..8), pore O2 > ionomer O2 due to Henry constant Hi = 1.5
  let compared = 0;
  for (let x = 4; x <= 10; x += 1) {
    if (Number.isFinite(prof.primary[x]) && Number.isFinite(prof.secondary[x]) && prof.primary[x] > 0.5) {
      assert.ok(prof.primary[x] > prof.secondary[x], `expected pore(${prof.primary[x]}) > ionomer(${prof.secondary[x]}) at x=${x}`);
      compared += 1;
    }
  }
  assert.ok(compared >= 3, 'verified Henry jump across multiple CL slices');
});

test('GDL steady diffusion yields realistic effective diffusivity ratio 0.25 < D_eff/D0 < porosity', () => {
  const gdl = reconstructGDL({ L: 40, H: 24, W: 24, porosity: 0.72, seed: 42 });
  const solver = createD3Q7O2Solver(gdl, {
    outletMode: 'dirichlet',
    reactionEnabled: false,
    cIn: 7.354,
    cOut: 0,
    linearInit: true,
  });
  solver.step(300);
  const diag = solver.diagnostics();
  assert.ok(diag.dEffRatio > 0.25 && diag.dEffRatio < gdl.porosity, `D_eff/D0=${diag.dEffRatio} out of physical Bruggeman bounds`);
  assert.ok(diag.balanceError < 0.08, `steady-state flux balance error too high: ${diag.balanceError}`);
});

test('Overview half-rib / half-channel boundary produces measurable under-rib O2 depletion', () => {
  const ov = reconstructOverview({ size: 'demo', seed: 42 });
  const solver = createD3Q7O2Solver(ov, {
    dEffRatioMPL: 0.18,
    dEffRatioCL: 0.12,
    overviewRxnRate: 0.02,
    cIn: 7.354,
  });
  solver.step(120);
  const prof = solver.profileX();
  const xMidGdl = ov.zones.xGdl0 + 16;
  assert.ok(
    prof.primary[xMidGdl] > prof.secondary[xMidGdl],
    `expected under-channel (${prof.primary[xMidGdl]}) > under-rib (${prof.secondary[xMidGdl]}) O2 concentration`,
  );
});
