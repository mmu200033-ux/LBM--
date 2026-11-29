import { mulberry32 } from '../rng.js';
import { PTL_PHASE } from '../phases.js';
import { MODEL_SPECS } from '../units.js';

const wrap = (v, n) => ((v % n) + n) % n;

/**
 * Unified Composite Porous Transport Layer (PTL = GDL + Cracked MPL) 3D reconstruction:
 *   - Left  [0 .. xMpl0-1]   : Hydrophobic GDL carbon-fiber paper (weighted ±10°/20°/30° tilt,
 *                              matching `gdl（xin）.c`, target porosity ~72%, θ = 120°).
 *   - Right [xMpl0 .. L-1]   : Dense hydrophobic MPL carbon-black agglomerates (`MPL重构.cu`,
 *                              target porosity ~48%, θ = 135°) directly bonded onto GDL with
 *                              2 authentic through-plane macro-cracks connecting CL directly to GDL.
 *
 * Records creation `order` and `stages` for interactive Section 01 build animation.
 */
export function reconstructPTL(options = {}) {
  const preset = MODEL_SPECS.ptl.presets[options.size || 'demo'] || MODEL_SPECS.ptl.presets.demo;
  const L = options.L ?? preset.L;
  const H = options.H ?? preset.H;
  const W = options.W ?? preset.W;
  const dx = options.dx ?? MODEL_SPECS.ptl.dxMeters;
  const xMpl0 = Math.max(8, Math.min(L - 8, options.LxGdl ?? preset.LxGdl));
  const fiberDiameter = options.fiberDiameterVox ?? preset.fiberDiameterVox;
  const mplRadius = options.mplSphereRadiusVox ?? preset.mplSphereRadiusVox;
  const targetPorGdl = Math.max(0.50, Math.min(0.88, options.porosityGdl ?? preset.porosityGdl));
  const targetPorMpl = Math.max(0.32, Math.min(0.72, options.porosityMpl ?? preset.porosityMpl));
  const seed = options.seed ?? 42;

  const rand = mulberry32(seed + 307);
  const N = L * H * W;
  const phase = new Uint8Array(N); // 0 = PORE
  const order = new Int32Array(N).fill(-1);
  const idx = (x, y, z) => x + L * (y + H * z);

  const stages = [{
    name: 'empty',
    label: '空格点阵',
    start: 0,
    end: -1,
    cap: `初始化 ${L}×${H}×${W} 组合 PTL 网格（Δx = ${(dx * 1e6).toFixed(1)} μm）：左侧 GDL ${(xMpl0 * dx * 1e6).toFixed(0)} μm + 右侧 MPL ${((L - xMpl0) * dx * 1e6).toFixed(0)} μm。`,
  }];

  let seq = 0;

  // =========================================================================
  // STAGE 1: Dense Hydrophobic MPL Carbon-Black Matrix + Through-Plane Cracks
  // =========================================================================
  const mplStartSeq = seq;
  const rInt = Math.ceil(mplRadius);
  const r2Mpl = mplRadius * mplRadius;
  const sphereOffsets = [];
  for (let oz = -rInt; oz <= rInt; oz += 1) {
    for (let oy = -rInt; oy <= rInt; oy += 1) {
      for (let ox = -rInt; ox <= rInt; ox += 1) {
        if (ox * ox + oy * oy + oz * oz <= r2Mpl) sphereOffsets.push([ox, oy, oz]);
      }
    }
  }
  const mplSpan = L - xMpl0;
  const mplVol = mplSpan * H * W;
  const targetMplSolid = Math.round((1 - targetPorMpl + 0.04) * mplVol); // +4% before carving macro-cracks
  let mplSolidCount = 0;

  const placeMplSphere = (cx, cy, cz, minOv, maxOv) => {
    let ov = 0;
    let valid = 0;
    for (let k = 0; k < sphereOffsets.length; k += 1) {
      const nx = cx + sphereOffsets[k][0];
      if (nx < xMpl0 - 1 || nx >= L) continue;
      valid += 1;
      const ny = wrap(cy + sphereOffsets[k][1], H);
      const nz = wrap(cz + sphereOffsets[k][2], W);
      if (phase[idx(nx, ny, nz)] !== PTL_PHASE.PORE) ov += 1;
    }
    if (valid === 0) return 0;
    const ratio = ov / valid;
    if (ratio < minOv || ratio > maxOv) return 0;

    let added = 0;
    for (let k = 0; k < sphereOffsets.length; k += 1) {
      const nx = cx + sphereOffsets[k][0];
      if (nx < xMpl0 - 1 || nx >= L) continue;
      const ny = wrap(cy + sphereOffsets[k][1], H);
      const nz = wrap(cz + sphereOffsets[k][2], W);
      const i = idx(nx, ny, nz);
      if (phase[i] === PTL_PHASE.PORE) {
        phase[i] = PTL_PHASE.MPL_SOLID;
        order[i] = seq++;
        added += 1;
      }
    }
    mplSolidCount += added;
    return added;
  };

  // Seed + overlap-controlled growth inside right-side MPL zone
  const mplSeedGoal = Math.round(targetMplSolid * 0.25);
  for (let att = 0; att < 18000 && mplSolidCount < mplSeedGoal; att += 1) {
    const cx = xMpl0 + Math.floor(rand() * mplSpan);
    const cy = Math.floor(rand() * H);
    const cz = Math.floor(rand() * W);
    placeMplSphere(cx, cy, cz, 0, 0.04);
  }
  const maxGrowAtt = Math.max(36000, Math.round((targetMplSolid / Math.max(1, sphereOffsets.length)) * 50));
  for (let att = 0; att < maxGrowAtt && mplSolidCount < targetMplSolid; att += 1) {
    const cx = xMpl0 + Math.floor(rand() * mplSpan);
    const cy = Math.floor(rand() * H);
    const cz = Math.floor(rand() * W);
    placeMplSphere(cx, cy, cz, 0.06, 0.44);
  }

  // Carve 2 authentic through-plane macro-cracks spanning CL (x=L-1) straight into GDL (x=xMpl0-1)
  const yC1 = H * 0.46;
  const zC1 = W * 0.48;
  const yC2 = H * 0.64;
  const zC2 = W * 0.36;
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      const d1 = Math.abs((y - yC1) * 0.85 - (z - zC1) * 0.52);
      const in1 = y >= H * 0.18 && y <= H * 0.78 && z >= W * 0.18 && z <= W * 0.78;
      const d2 = Math.abs((y - yC2) * 0.45 + (z - zC2) * 0.89);
      const in2 = y >= H * 0.38 && y <= H * 0.84 && z >= W * 0.14 && z <= W * 0.58;
      const w1 = Math.max(1.5, H * 0.036) + 0.3 * Math.sin(z * 0.18);
      const w2 = Math.max(1.4, H * 0.032);
      if ((in1 && d1 <= w1) || (in2 && d2 <= w2)) {
        for (let x = xMpl0 - 1; x < L; x += 1) {
          const i = idx(x, y, z);
          if (phase[i] === PTL_PHASE.MPL_SOLID) {
            phase[i] = PTL_PHASE.PORE;
            order[i] = -1;
            mplSolidCount -= 1;
          }
        }
      }
    }
  }
  const mplEndSeq = seq - 1;

  // =========================================================================
  // STAGE 2 & 3: Bonded Hydrophobic GDL Carbon Fibers (x = 0 .. xMpl0+1)
  // =========================================================================
  const tiltDegs = [10.0, 20.0, 30.0];
  const tiltProbs = [0.55, 0.35, 0.10];
  const sampleTiltRad = () => {
    const u = rand();
    let acc = 0;
    let deg = tiltDegs[0];
    for (let k = 0; k < tiltDegs.length; k += 1) {
      acc += tiltProbs[k];
      if (u <= acc) { deg = tiltDegs[k]; break; }
    }
    return ((rand() < 0.5 ? 1 : -1) * deg * Math.PI) / 180;
  };

  const gdlMaxX = Math.min(L, xMpl0 + 1); // Slight 1-voxel bonded interlock into MPL face
  function clipLineToGdl(p0, d) {
    let tMin = -1e9;
    let tMax = 1e9;
    const bounds = [[0, gdlMaxX], [0, H], [0, W]];
    for (let a = 0; a < 3; a += 1) {
      const o = p0[a];
      const dir = d[a];
      const [lo, hi] = bounds[a];
      if (Math.abs(dir) < 1e-8) {
        if (o < lo || o > hi) return null;
      } else {
        let t1 = (lo - o) / dir;
        let t2 = (hi - o) / dir;
        if (t1 > t2) [t1, t2] = [t2, t1];
        tMin = Math.max(tMin, t1);
        tMax = Math.min(tMax, t2);
        if (tMin > tMax) return null;
      }
    }
    return [tMin, tMax];
  }

  const fRadius = fiberDiameter * 0.5;
  const fR2 = fRadius * fRadius;
  const gdlVol = xMpl0 * H * W;
  const targetGdlSolid = Math.round((1 - targetPorGdl) * gdlVol);
  const gdlHalfGoal = Math.round(targetGdlSolid * 0.5);
  const gdlStartSeq = seq;
  let gdlSplitSeq = -1;
  let gdlSolidCount = 0;
  const fibers = [];

  for (let att = 0; att < 5500 && gdlSolidCount < targetGdlSolid; att += 1) {
    const cx = rand() * xMpl0;
    const cy = rand() * H;
    const cz = rand() * W;
    const yaw = rand() * Math.PI * 2;
    const tilt = sampleTiltRad();
    const cosT = Math.cos(tilt);
    const dirX = Math.sin(tilt);
    const dirY = cosT * Math.cos(yaw);
    const dirZ = cosT * Math.sin(yaw);

    const clipped = clipLineToGdl([cx, cy, cz], [dirX, dirY, dirZ]);
    if (!clipped) continue;
    const [tMin, tMax] = clipped;
    if (tMax - tMin < Math.max(6, fRadius * 2)) continue;

    const x0 = cx + tMin * dirX;
    const y0 = cy + tMin * dirY;
    const z0 = cz + tMin * dirZ;
    const x1 = cx + tMax * dirX;
    const y1 = cy + tMax * dirY;
    const z1 = cz + tMax * dirZ;
    const vx = x1 - x0;
    const vy = y1 - y0;
    const vz = z1 - z0;
    const invLen2 = 1 / Math.max(1e-8, vx * vx + vy * vy + vz * vz);

    const minX = Math.max(0, Math.floor(Math.min(x0, x1) - fRadius));
    const maxX = Math.min(gdlMaxX - 1, Math.ceil(Math.max(x0, x1) + fRadius));
    const minY = Math.max(0, Math.floor(Math.min(y0, y1) - fRadius));
    const maxY = Math.min(H - 1, Math.ceil(Math.max(y0, y1) + fRadius));
    const minZ = Math.max(0, Math.floor(Math.min(z0, z1) - fRadius));
    const maxZ = Math.min(W - 1, Math.ceil(Math.max(z0, z1) + fRadius));

    let added = 0;
    for (let z = minZ; z <= maxZ; z += 1) {
      const pz = z + 0.5 - z0;
      for (let y = minY; y <= maxY; y += 1) {
        const py = y + 0.5 - y0;
        for (let x = minX; x <= maxX; x += 1) {
          const i = idx(x, y, z);
          if (phase[i] !== PTL_PHASE.PORE) continue;
          const px = x + 0.5 - x0;
          let t = (px * vx + py * vy + pz * vz) * invLen2;
          if (t < 0) t = 0;
          else if (t > 1) t = 1;
          const rx = px - t * vx;
          const ry = py - t * vy;
          const rz = pz - t * vz;
          if (rx * rx + ry * ry + rz * rz <= fR2) {
            phase[i] = PTL_PHASE.GDL_FIBER;
            order[i] = seq++;
            added += 1;
          }
        }
      }
    }

    if (added > 0) {
      gdlSolidCount += added;
      fibers.push({ x0, y0, z0, x1, y1, z1, radius: fRadius });
      if (gdlSplitSeq < 0 && gdlSolidCount >= gdlHalfGoal) gdlSplitSeq = seq - 1;
    }
  }

  // Exact region porosity statistics
  let gdlPore = 0;
  let mplPore = 0;
  let gdlFiberTot = 0;
  let mplSolidTot = 0;
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < L; x += 1) {
        const p = phase[idx(x, y, z)];
        if (p === PTL_PHASE.GDL_FIBER) gdlFiberTot += 1;
        else if (p === PTL_PHASE.MPL_SOLID) mplSolidTot += 1;
        else if (x < xMpl0) gdlPore += 1;
        else mplPore += 1;
      }
    }
  }
  const porosityGdl = gdlPore / gdlVol;
  const porosityMpl = mplPore / mplVol;
  const porosity = (gdlPore + mplPore) / N;

  const split = gdlSplitSeq >= 0 ? gdlSplitSeq : Math.max(gdlStartSeq, Math.floor((gdlStartSeq + seq) / 2));
  stages.push({
    name: 'mpl-matrix',
    label: 'MPL 碳黑与微裂缝',
    start: mplStartSeq,
    end: mplEndSeq,
    cap: `在右侧生成致密疏水 MPL 碳黑聚集体（孔隙率 ${(porosityMpl * 100).toFixed(1)}%），并保留 2 条贯穿 CL→GDL 的导水微裂缝。`,
  });
  stages.push({
    name: 'gdl-skeleton',
    label: 'GDL 碳纤维骨架',
    start: gdlStartSeq,
    end: split,
    cap: `在左侧紧贴 MPL 界面构建直径 ${(fiberDiameter * dx * 1e6).toFixed(0)} μm 的交错碳纤维主骨架（±10°/20°/30° 倾角）。`,
  });
  stages.push({
    name: 'gdl-densify',
    label: 'PTL 复合致密化',
    start: split + 1,
    end: seq - 1,
    cap: `完成 GDL 纤维致密化（GDL 孔隙率 ${(porosityGdl * 100).toFixed(1)}%，复合 PTL 总孔隙率 ${(porosity * 100).toFixed(1)}%）。`,
  });

  return {
    modelId: 'ptl',
    L, H, W, dx,
    phase,
    order,
    stages,
    fibers,
    poreSize: null,
    zones: { xGdl0: 0, xMpl0, xMpl1: L },
    porosity,
    porosityGdl,
    porosityMpl,
    targetPorosity: porosity,
    fractions: {
      pore: porosity,
      gdlFiber: gdlFiberTot / N,
      mplSolid: mplSolidTot / N,
    },
  };
}
