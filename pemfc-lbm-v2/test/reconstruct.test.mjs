import test from 'node:test';
import assert from 'node:assert/strict';
import { reconstructOverview } from '../src/engine/reconstruct/overview.js';
import { reconstructGDL } from '../src/engine/reconstruct/gdl.js';
import { reconstructMPL } from '../src/engine/reconstruct/mpl.js';
import { reconstructCL, targetCLFractions } from '../src/engine/reconstruct/cl.js';
import { CL_PHASE, OVERVIEW_PHASE } from '../src/engine/phases.js';

test('Overview enforces strict 20 : 3 : 1 : 1.5 physical thickness ratio and half-rib / half-channel geometry', () => {
  const ov = reconstructOverview({ size: 'demo', seed: 42 });
  assert.equal(ov.dx, 2.5e-6);
  assert.equal(ov.zones.LxGdl, 80); // 200 μm
  assert.equal(ov.zones.LxMpl, 12); //  30 μm
  assert.equal(ov.zones.LxCl, 4);   //  10 μm
  assert.equal(ov.zones.LxPem, 6);  //  15 μm
  assert.deepEqual(ov.thicknessRatio, { gdl: 20, mpl: 3, cl: 1, pem: 1.5 });

  // Verify half-rib (y < H/2) vs open half-channel (y >= H/2) on GDL-facing side of plate
  const idx = (x, y, z) => x + ov.L * (y + ov.H * z);
  const xFace = ov.zones.LxPlate - 1;
  assert.equal(ov.phase[idx(xFace, 2, 10)], OVERVIEW_PHASE.RIB, 'bottom half is solid bipolar plate rib');
  assert.equal(ov.phase[idx(xFace, ov.H - 3, 10)], OVERVIEW_PHASE.PORE, 'top half is open gas flow channel');
  assert.equal(ov.phase[idx(ov.zones.xMpl0 + 2, 10, 10)], OVERVIEW_PHASE.MPL_HOMOG);
  assert.equal(ov.phase[idx(ov.zones.xCl0 + 1, 10, 10)], OVERVIEW_PHASE.CL_HOMOG);
  assert.equal(ov.phase[idx(ov.zones.xPem0 + 2, 10, 10)], OVERVIEW_PHASE.PEM);
  assert.ok(Math.abs(ov.gdlPorosity - 0.72) < 0.05, `Overview GDL porosity ${ov.gdlPorosity} out of range`);
});

test('GDL RVE hits target porosity and is deterministic for identical seed', () => {
  const a = reconstructGDL({ L: 60, H: 40, W: 40, porosity: 0.72, seed: 42 });
  const b = reconstructGDL({ L: 60, H: 40, W: 40, porosity: 0.72, seed: 42 });
  assert.ok(Math.abs(a.porosity - 0.72) < 0.05, `GDL porosity ${a.porosity} too far from 0.72`);
  assert.ok(a.fibers.length > 15, 'generates cylindrical fibers');
  assert.deepEqual(a.phase, b.phase, 'deterministic reconstruction');
});

test('MPL RVE generates two-stage carbon-black agglomerates close to target porosity', () => {
  const mpl = reconstructMPL({ L: 50, H: 40, W: 40, porosity: 0.48, seed: 42 });
  assert.ok(Math.abs(mpl.porosity - 0.48) < 0.07, `MPL porosity ${mpl.porosity} too far from 0.48`);
  assert.ok(mpl.spheres.length > 50, 'generates agglomerate spheres');
  assert.equal(mpl.stages.length, 3, 'empty + seed + grow stages');
});

test('CL RVE satisfies 4-phase targets, 13-direction non-zero pore sizes, and tau > 0.5', () => {
  const cl = reconstructCL({ L: 64, H: 32, W: 32, porosity: 0.40, ptc: 0.60, ic: 0.45, seed: 42 });
  const targets = targetCLFractions(0.40, 0.60, 0.45);
  assert.ok(Math.abs(cl.fractions.carbon - targets.carbon) < 0.06, `carbon ${cl.fractions.carbon} vs ${targets.carbon}`);
  assert.ok(Math.abs(cl.fractions.pt - targets.pt) < 0.02, `pt ${cl.fractions.pt} vs ${targets.pt}`);
  assert.ok(Math.abs(cl.fractions.ionomer - targets.ionomer) < 0.06, `ionomer ${cl.fractions.ionomer} vs ${targets.ionomer}`);
  assert.ok(Math.abs(cl.fractions.pore - targets.pore) < 0.08, `pore ${cl.fractions.pore} vs ${targets.pore}`);

  // Check boundary wall & buffer layers and 13-direction poreSize + previewTau
  const idx = (x, y, z) => x + cl.L * (y + cl.H * z);
  assert.equal(cl.phase[idx(0, 5, 5)], CL_PHASE.WALL);
  assert.equal(cl.phase[idx(cl.L - 1, 5, 5)], CL_PHASE.WALL);
  assert.equal(cl.phase[idx(1, 5, 5)], CL_PHASE.BUFFER);
  assert.equal(cl.phase[idx(cl.L - 2, 5, 5)], CL_PHASE.BUFFER);

  let poreChecked = 0;
  for (let z = 0; z < cl.W; z += 1) {
    for (let y = 0; y < cl.H; y += 1) {
      for (let x = cl.x0; x < cl.x1; x += 1) {
        const i = idx(x, y, z);
        if (cl.phase[i] === CL_PHASE.PORE) {
          assert.ok(cl.poreSize[i] >= 1.0, `pore voxel at (${x},${y},${z}) has zero poreSize`);
          assert.ok(cl.previewTau[i] > 0.5, `pore tau <= 0.5`);
          poreChecked += 1;
        } else if (cl.phase[i] === CL_PHASE.IONOMER) {
          assert.ok(cl.previewTau[i] > 0.5 && cl.previewTau[i] < 0.55, `unexpected ionomer tau ${cl.previewTau[i]}`);
        }
      }
    }
  }
  assert.ok(poreChecked > 1000, 'verified >1000 interior pore voxels');
});
