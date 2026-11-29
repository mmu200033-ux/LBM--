import { mulberry32 } from './rng.js';
import { MACRO_PHASE } from './phases.js';

/**
 * Paper-faithful 3D Gas Diffusion Layer (GDL) carbon-fiber reconstruction.
 * Based on `gdl（xin）.c` (weighted tilt distribution + cylindrical fiber rasterization
 * to target porosity). Stores both rasterized voxels for LBM and exact cylinder
 * segments for smooth PBR 3D rendering.
 */
export function reconstructGDL(params = {}) {
  const L = params.L ?? 24;
  const H = params.H ?? 24;
  const W = params.W ?? 24;
  const targetPorosity = Math.max(0.45, Math.min(0.90, params.porosity ?? 0.72));
  const fiberRadius = params.fiberRadius ?? 1.15; // in lattice units (~9 um carbon fiber)
  const seed = params.seed ?? 42;
  const rand = mulberry32(seed + 101);

  const N = L * H * W;
  const phase = new Uint8Array(N); // 0 = GAS
  const idx = (x, y, z) => x + L * (y + H * z);

  // Tilt angle distribution from gdl（xin）.c (fibers lie predominantly in y-z plane with small x tilt)
  const tiltDegs = [8.0, 18.0, 26.0];
  const tiltProbs = [0.55, 0.35, 0.10];
  const sampleTiltRad = () => {
    const u = rand();
    let acc = 0;
    let deg = tiltDegs[0];
    for (let k = 0; k < tiltDegs.length; k += 1) {
      acc += tiltProbs[k];
      if (u <= acc) {
        deg = tiltDegs[k];
        break;
      }
    }
    const sign = rand() < 0.5 ? 1 : -1;
    return (sign * deg * Math.PI) / 180;
  };

  // Clip infinite ray p(t) = p0 + t*d to box [0, L] x [0, H] x [0, W]
  function clipLineToBox(p0, d) {
    let tMin = -1e9;
    let tMax = 1e9;
    const bounds = [
      [0, L],
      [0, H],
      [0, W],
    ];
    for (let a = 0; a < 3; a += 1) {
      const origin = p0[a];
      const dir = d[a];
      const [lo, hi] = bounds[a];
      if (Math.abs(dir) < 1e-8) {
        if (origin < lo || origin > hi) return null;
      } else {
        let t1 = (lo - origin) / dir;
        let t2 = (hi - origin) / dir;
        if (t1 > t2) [t1, t2] = [t2, t1];
        tMin = Math.max(tMin, t1);
        tMax = Math.min(tMax, t2);
        if (tMin > tMax) return null;
      }
    }
    return [tMin, tMax];
  }

  let solidCount = 0;
  const targetSolid = Math.round((1 - targetPorosity) * N);
  const fibers = [];
  const maxFibers = 260;
  const r2 = fiberRadius * fiberRadius;

  for (let attempt = 0; attempt < maxFibers * 4 && solidCount < targetSolid && fibers.length < maxFibers; attempt += 1) {
    // Random anchor inside GDL
    const cx = 1 + rand() * (L - 2);
    const cy = rand() * H;
    const cz = rand() * W;

    // Direction: azimuth in y-z plane + tilt in x
    const phi = rand() * Math.PI * 2;
    const tilt = sampleTiltRad();
    const cosT = Math.cos(tilt);
    const dx = Math.sin(tilt);
    const dy = cosT * Math.cos(phi);
    const dz = cosT * Math.sin(phi);

    const clipped = clipLineToBox([cx, cy, cz], [dx, dy, dz]);
    if (!clipped) continue;
    const [tMin, tMax] = clipped;
    const segLen = tMax - tMin;
    if (segLen < 6.0) continue;

    const x0 = cx + tMin * dx;
    const y0 = cy + tMin * dy;
    const z0 = cz + tMin * dz;
    const x1 = cx + tMax * dx;
    const y1 = cy + tMax * dy;
    const z1 = cz + tMax * dz;

    // Rasterize cylinder into voxel grid
    const minX = Math.max(0, Math.floor(Math.min(x0, x1) - fiberRadius - 0.5));
    const maxX = Math.min(L - 1, Math.ceil(Math.max(x0, x1) + fiberRadius + 0.5));
    const minY = Math.max(0, Math.floor(Math.min(y0, y1) - fiberRadius - 0.5));
    const maxY = Math.min(H - 1, Math.ceil(Math.max(y0, y1) + fiberRadius + 0.5));
    const minZ = Math.max(0, Math.floor(Math.min(z0, z1) - fiberRadius - 0.5));
    const maxZ = Math.min(W - 1, Math.ceil(Math.max(z0, z1) + fiberRadius + 0.5));

    const vx = x1 - x0;
    const vy = y1 - y0;
    const vz = z1 - z0;
    const invLen2 = 1 / Math.max(1e-8, vx * vx + vy * vy + vz * vz);

    let added = 0;
    for (let z = minZ; z <= maxZ; z += 1) {
      for (let y = minY; y <= maxY; y += 1) {
        for (let x = minX; x <= maxX; x += 1) {
          const i = idx(x, y, z);
          if (phase[i] !== MACRO_PHASE.GAS) continue;
          const px = x + 0.5 - x0;
          const py = y + 0.5 - y0;
          const pz = z + 0.5 - z0;
          const t = Math.max(0, Math.min(1, (px * vx + py * vy + pz * vz) * invLen2));
          const rx = px - t * vx;
          const ry = py - t * vy;
          const rz = pz - t * vz;
          if (rx * rx + ry * ry + rz * rz <= r2) {
            phase[i] = MACRO_PHASE.GDL_FIBER;
            added += 1;
          }
        }
      }
    }

    if (added > 0) {
      solidCount += added;
      fibers.push({ x0, y0, z0, x1, y1, z1, radius: fiberRadius * 0.92, length: segLen });
    }
  }

  return {
    L,
    H,
    W,
    phase,
    fibers,
    porosity: (N - solidCount) / N,
    targetPorosity,
  };
}
