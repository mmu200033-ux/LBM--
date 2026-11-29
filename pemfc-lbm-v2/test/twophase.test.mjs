import test from 'node:test';
import assert from 'node:assert/strict';
import { createShanChenTwoPhaseSolver } from '../src/engine/twophase-sc.js';

test('D3Q19 Shan-Chen MCMP satisfies 3D Young-Laplace law (deltaP = 2*gamma/R, Thesis Fig. 2-8)', () => {
  const L = 36;
  const radii = [8, 11];
  const results = [];

  for (const R of radii) {
    const solver = createShanChenTwoPhaseSolver({
      L, H: L, W: L,
      solid: new Uint8Array(L * L * L),
      g12: 1.92,
      periodicX: true,
      periodicY: true,
      periodicZ: true,
    });
    const c = (L - 1) / 2;
    solver.initialize((x, y, z) => {
      const d = Math.hypot(x - c, y - c, z - c);
      return d <= R ? [1.0, 0.04] : [0.04, 1.0];
    });
    solver.step(220);

    const idx = (x, y, z) => x + L * (y + L * z);
    const iIn = idx(Math.floor(c), Math.floor(c), Math.floor(c));
    const iOut = idx(0, 0, 0);
    const dP = solver.pressureAt(iIn) - solver.pressureAt(iOut);

    // Measure effective equilibrium radius from liquid volume V = 4/3 * pi * R_eff^3
    let liqCount = 0;
    for (let i = 0; i < solver.N; i += 1) {
      if (solver.rho1[i] > solver.rho2[i]) liqCount += 1;
    }
    const rEff = Math.cbrt((3 * liqCount) / (4 * Math.PI));
    const gamma = (dP * rEff) / 2;
    results.push({ R, rEff, dP, gamma, rhoIn: solver.rho1[iIn], rhoOut: solver.rho1[iOut] });
  }

  for (const r of results) {
    assert.ok(Number.isFinite(r.dP) && r.dP > 0.01, `positive Laplace pressure jump expected, got ${r.dP}`);
    assert.ok(r.rhoIn > 0.85 && r.rhoOut < 0.12, `sharp phase separation expected, got in=${r.rhoIn} out=${r.rhoOut}`);
    assert.ok(r.gamma > 0.08 && r.gamma < 0.22, `physical surface tension gamma (~0.137 lu) expected, got ${r.gamma}`);
  }
  // Smaller droplet MUST have strictly larger Laplace pressure jump (deltaP ~ 2*gamma/R)
  assert.ok(results[0].dP > results[1].dP * 1.15, `smaller droplet must have larger dP: ${results[0].dP} vs ${results[1].dP}`);
  const gammaRelDiff = Math.abs(results[0].gamma - results[1].gamma) / ((results[0].gamma + results[1].gamma) / 2);
  assert.ok(gammaRelDiff < 0.15, `surface tension gamma should be consistent across radii, got diff=${gammaRelDiff}`);
});

test('D3Q19 Shan-Chen hydrophobic wall (theta = 130°) forms convex beaded droplet (Thesis Ch. 3 & 4)', () => {
  const L = 28; const H = 28; const W = 28;
  const solid = new Uint8Array(L * H * W);
  const idx = (x, y, z) => x + L * (y + H * z);
  // Bottom solid wall at x = 0,1 and top wall at x = L-1
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      solid[idx(0, y, z)] = 1;
      solid[idx(1, y, z)] = 1;
      solid[idx(L - 1, y, z)] = 1;
    }
  }

  const solver = createShanChenTwoPhaseSolver({
    L, H, W,
    solid,
    g12: 1.92,
    contactAngleDeg: 135,
    periodicX: false,
    periodicY: true,
    periodicZ: true,
  });

  // Start as a hemisphere resting on x = 2
  const cy = (H - 1) / 2;
  const cz = (W - 1) / 2;
  solver.initialize((x, y, z) => {
    const d = Math.hypot(x - 2, y - cy, z - cz);
    return d <= 7.5 ? [1.0, 0.04] : [0.04, 1.0];
  });
  solver.step(280);

  // Measure base radius at wall (x=2) vs max equator radius above wall (x > 3):
  // For a hydrophobic droplet (theta > 90°), max equator radius MUST exceed base contact radius!
  const radiusAtX = (x) => {
    let cnt = 0;
    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        const i = idx(x, y, z);
        if (solver.rho1[i] > solver.rho2[i]) cnt += 1;
      }
    }
    return Math.sqrt(cnt / Math.PI);
  };
  const rBase = radiusAtX(2);
  let rMax = 0;
  for (let x = 3; x < L - 2; x += 1) rMax = Math.max(rMax, radiusAtX(x));
  assert.ok(rMax > 4.0, `droplet must survive intact, got rMax=${rMax}`);
  assert.ok(rMax > rBase * 1.15, `hydrophobic contact angle (>90°) must bead up (rMax=${rMax.toFixed(2)} > rBase=${rBase.toFixed(2)})`);
});
