/**
 * 3D D3Q19 Multi-Component Multiphase (MCMP) Shan-Chen Pseudopotential LBM Solver
 * Matching Ye Shengjie (Tianjin Univ. 2022) Section 2.2.3 (Eq. 2-12 to 2-28):
 *   - Component 1 (sigma=1): Liquid water (rho_1)
 *   - Component 2 (sigma=2): Air / Gas    (rho_2)
 *   - Pseudopotential psi(rho) = rho
 *   - Fluid-fluid interaction force: F_int = -G12 * rho_a * sum_q w_q * rho_b(x+e_q) * e_q
 *   - Fluid-solid adhesion force:    F_ads = -G_aw * rho_a * sum_q w_q * s(x+e_q) * e_q
 *     (Controls hydrophobic contact angle theta = 120° in GDL, 140° in CL via Huang 2007!)
 *   - Half-way bounce-back on solid walls, periodic BCs on y/z, configurable inlet/outlet BCs,
 *     and optional in-situ volumetric water generation source S_water at CL reaction sites.
 *
 * Uses Structure-of-Arrays (SoA) Float32Array ping-pong buffers for cache-friendly speed in V8.
 */

export const Q19 = 19;
export const CX = Int8Array.from([0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0]);
export const CY = Int8Array.from([0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1]);
export const CZ = Int8Array.from([0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1]);
export const OPP = Uint8Array.from([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17]);
export const W19 = Float64Array.from([
  1 / 3,
  1 / 18, 1 / 18, 1 / 18, 1 / 18, 1 / 18, 1 / 18,
  1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36,
  1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36, 1 / 36,
]);

const wrap = (v, n) => ((v % n) + n) % n;

/**
 * Empirically calibrated Shan-Chen adhesion coupling G_ads (with G1w = +G_ads, G2w = -G_ads)
 * for a target contact angle thetaDeg (e.g. 120° for GDL, 140° for CL) at g12 ~ 1.92
 * (matching Thesis Fig. 2-8 surface tension gamma = 0.137 lu).
 */
export function adhesionForContactAngle(thetaDeg, g12 = 1.92) {
  const cosTheta = Math.cos((thetaDeg * Math.PI) / 180);
  return -0.30 * g12 * cosTheta;
}

/**
 * Create a 3D D3Q19 Shan-Chen MCMP LBM solver instance.
 */
export function createShanChenTwoPhaseSolver({
  L, H, W,
  solid,              // Uint8Array(L*H*W): 0 = fluid pore, 1 = solid type 1 (e.g. GDL), 2 = solid type 2 (e.g. MPL)
  g12 = 1.92,         // Calibrated to Ye Shengjie Fig. 2-8 surface tension gamma = 0.137 lu!
  contactAngleDeg = 120,
  contactAngleDeg2 = null, // Optional contact angle for solid code 2 (e.g. MPL 135° bonded to GDL 120°)
  gAds = null,        // Optional explicit G1w = +gAds, G2w = -gAds override
  tau1 = 1.0,         // Liquid water relaxation time (nu = 1/6)
  tau2 = 1.0,         // Air/gas relaxation time
  periodicX = false,
  periodicY = true,
  periodicZ = true,
  bcX0 = null,        // { type: 'dirichlet', rho1, rho2, ux } | { type: 'wall' } | { type: 'outflow', rho1, rho2 }
  bcXL = null,        // { type: 'dirichlet', rho1, rho2, ux } | { type: 'wall' } | { type: 'outflow', rho1, rho2 }
  inletMaskX0 = null, // Optional Uint8Array(H*W): if set, only masked y,z cells on x=0 inject liquid (others solid/gas)
  sourceRate = null,     // Optional Float32Array(L*H*W): volumetric liquid water generation rate S_water(i) >= 0 (CL reaction!)
  bodyForceX = 0,        // Optional gentle driving body force on liquid (e.g. capillary pressure gradient)
  bodyForceXRange = null,// Optional [xMin, xMax) where bodyForceX acts (0 in open buffer -> pure spherical droplets!)
}) {
  const N = L * H * W;
  const solidArr = solid ? Uint8Array.from(solid) : new Uint8Array(N);
  const G1w = gAds ?? adhesionForContactAngle(contactAngleDeg, g12);
  const G1w2 = contactAngleDeg2 != null ? adhesionForContactAngle(contactAngleDeg2, g12) : G1w;
  const G2w = -G1w;
  const invTau1 = 1.0 / tau1;
  const invTau2 = 1.0 / tau2;

  // Ping-pong SoA distribution arrays (Float32Array cuts memory bandwidth by 2x vs Float64!)
  let f1A = new Float32Array(Q19 * N);
  let f1B = new Float32Array(Q19 * N);
  let f2A = new Float32Array(Q19 * N);
  let f2B = new Float32Array(Q19 * N);

  const rho1 = new Float32Array(N);
  const rho2 = new Float32Array(N);
  const ux = new Float32Array(N);
  const uy = new Float32Array(N);
  const uz = new Float32Array(N);

  // Precompute flat neighbor index table for all fluid nodes? For memory efficiency, precompute compact fluid list
  const fluidList = [];
  for (let i = 0; i < N; i += 1) {
    if (!solidArr[i]) fluidList.push(i);
  }
  const fluidIdx = Int32Array.from(fluidList);
  const nFluid = fluidIdx.length;

  // Precompute 18 neighbor indices for every voxel (-1 = out-of-bounds wall)
  const nbr = new Int32Array(18 * N);
  const idx = (x, y, z) => x + L * (y + H * z);
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < L; x += 1) {
        const i = idx(x, y, z);
        for (let q = 1; q < Q19; q += 1) {
          let nx = x + CX[q];
          let ny = y + CY[q];
          let nz = z + CZ[q];
          if (periodicX) nx = wrap(nx, L);
          else if (nx < 0 || nx >= L) { nbr[(q - 1) * N + i] = -1; continue; }
          if (periodicY) ny = wrap(ny, H);
          else if (ny < 0 || ny >= H) { nbr[(q - 1) * N + i] = -1; continue; }
          if (periodicZ) nz = wrap(nz, W);
          else if (nz < 0 || nz >= W) { nbr[(q - 1) * N + i] = -1; continue; }
          nbr[(q - 1) * N + i] = idx(nx, ny, nz);
        }
      }
    }
  }

  function setEquilibriumAt(i, r1, r2, vx = 0, vy = 0, vz = 0) {
    rho1[i] = r1;
    rho2[i] = r2;
    ux[i] = vx;
    uy[i] = vy;
    uz[i] = vz;
    const u2 = 1.5 * (vx * vx + vy * vy + vz * vz);
    for (let q = 0; q < Q19; q += 1) {
      const eu = CX[q] * vx + CY[q] * vy + CZ[q] * vz;
      const feq = W19[q] * (1 + 3 * eu + 4.5 * eu * eu - u2);
      f1A[q * N + i] = r1 * feq;
      f2A[q * N + i] = r2 * feq;
    }
  }

  /**
   * Initialize component densities across the domain.
   * `initFn(x, y, z, i)` returns `[r1, r2]`.
   */
  function initialize(initFn) {
    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        for (let x = 0; x < L; x += 1) {
          const i = idx(x, y, z);
          if (solidArr[i]) {
            rho1[i] = 0;
            rho2[i] = 0;
            continue;
          }
          const [r1, r2] = initFn(x, y, z, i);
          setEquilibriumAt(i, r1, r2, 0, 0, 0);
        }
      }
    }
    t = 0;
  }

  function applyBoundaryFaces() {
    const applyFace = (xFace, bc, maskYZ) => {
      if (!bc || bc.type === 'wall') return;
      for (let z = 0; z < W; z += 1) {
        for (let y = 0; y < H; y += 1) {
          const i = idx(xFace, y, z);
          if (solidArr[i]) continue;
          if (bc.type === 'dirichlet') {
            const useLiquid = !maskYZ || maskYZ[y + H * z] === 1;
            const r1 = useLiquid ? (bc.rho1 ?? 1.0) : (bc.bgRho1 ?? 0.04);
            const r2 = useLiquid ? (bc.rho2 ?? 0.04) : (bc.bgRho2 ?? 0.94);
            const vx = useLiquid ? (bc.ux ?? 0.0) : 0.0;
            setEquilibriumAt(i, r1, r2, vx, 0, 0);
          } else if (bc.type === 'outflow') {
            // Constant-pressure zero-gradient velocity outflow: lets displaced air & emerging droplets exit smoothly!
            const xIn = xFace === 0 ? 1 : L - 2;
            const iIn = idx(xIn, y, z);
            const vx = solidArr[iIn] ? 0 : Math.max(-0.12, Math.min(0.12, ux[iIn]));
            const vy = solidArr[iIn] ? 0 : Math.max(-0.12, Math.min(0.12, uy[iIn]));
            const vz = solidArr[iIn] ? 0 : Math.max(-0.12, Math.min(0.12, uz[iIn]));
            const r1 = bc.preserveLiquid && !solidArr[iIn] && rho1[iIn] > 0.5 ? rho1[iIn] : (bc.rho1 ?? 0.04);
            const r2 = bc.preserveLiquid && !solidArr[iIn] && rho1[iIn] > 0.5 ? rho2[iIn] : (bc.rho2 ?? 0.94);
            setEquilibriumAt(i, r1, r2, vx, vy, vz);
          }
        }
      }
    };
    if (!periodicX) {
      applyFace(0, bcX0, inletMaskX0);
      applyFace(L - 1, bcXL, null);
    }
  }

  let t = 0;

  /**
   * Advance the 3D D3Q19 Shan-Chen MCMP simulation by `steps` lattice time steps.
   */
  function step(steps = 1) {
    const useDirectEq = Math.abs(tau1 - 1.0) < 1e-6 && Math.abs(tau2 - 1.0) < 1e-6;

    for (let s = 0; s < steps; s += 1) {
      // 1. Macroscopic density & momentum on every fluid voxel
      for (let m = 0; m < nFluid; m += 1) {
        const i = fluidIdx[m];
        let r1 = f1A[i];
        let r2 = f2A[i];
        let j1x = 0; let j1y = 0; let j1z = 0;
        let j2x = 0; let j2y = 0; let j2z = 0;
        for (let q = 1; q < Q19; q += 1) {
          const off = q * N + i;
          const v1 = f1A[off];
          const v2 = f2A[off];
          r1 += v1;
          r2 += v2;
          const cx = CX[q]; const cy = CY[q]; const cz = CZ[q];
          j1x += v1 * cx; j1y += v1 * cy; j1z += v1 * cz;
          j2x += v2 * cx; j2y += v2 * cy; j2z += v2 * cz;
        }
        // Optional CL electrochemical water generation source S_water(i)
        if (sourceRate && sourceRate[i] > 0) {
          const src = sourceRate[i];
          // Cap local density gently to avoid pressure blowup in dead-end micropores
          if (r1 < 1.18) {
            r1 += src;
            // Displace equivalent trace air locally to maintain near-incompressible pressure balance
            r2 = Math.max(0.03, r2 - src * 0.65);
          }
        }
        rho1[i] = r1 > 1e-5 ? r1 : 1e-5;
        rho2[i] = r2 > 1e-5 ? r2 : 1e-5;
        const denom = Math.max(1e-6, r1 * invTau1 + r2 * invTau2);
        ux[i] = (j1x * invTau1 + j2x * invTau2) / denom;
        uy[i] = (j1y * invTau1 + j2y * invTau2) / denom;
        uz[i] = (j1z * invTau1 + j2z * invTau2) / denom;
      }

      // 2. Shan-Chen interaction forces + Collision + Push Streaming with half-way bounce-back
      for (let m = 0; m < nFluid; m += 1) {
        const i = fluidIdx[m];
        const r1 = rho1[i];
        const r2 = rho2[i];

        let s1x = 0; let s1y = 0; let s1z = 0;
        let s2x = 0; let s2y = 0; let s2z = 0;
        let swx = 0; let swy = 0; let swz = 0;

        for (let q = 1; q < Q19; q += 1) {
          const j = nbr[(q - 1) * N + i];
          const w = W19[q];
          const cx = CX[q]; const cy = CY[q]; const cz = CZ[q];
          if (j < 0 || solidArr[j]) {
            if (j >= 0 && solidArr[j]) {
              const gw = solidArr[j] === 2 ? G1w2 : G1w;
              swx += w * gw * cx;
              swy += w * gw * cy;
              swz += w * gw * cz;
            }
          } else {
            const nr1 = rho1[j];
            const nr2 = rho2[j];
            s1x += w * nr1 * cx; s1y += w * nr1 * cy; s1z += w * nr1 * cz;
            s2x += w * nr2 * cx; s2y += w * nr2 * cy; s2z += w * nr2 * cz;
          }
        }

        // Total Shan-Chen forces (Eq. 2-23 & 2-24) + optional localized body force on liquid inside porous region
        let bfx = 0;
        if (bodyForceX !== 0 && r1 > 0.35) {
          if (!bodyForceXRange) {
            bfx = bodyForceX * r1;
          } else {
            const x = i % L;
            if (x >= bodyForceXRange[0] && x < bodyForceXRange[1]) bfx = bodyForceX * r1;
          }
        }
        const f1x = -r1 * (g12 * s2x + swx) + bfx;
        const f1y = -r1 * (g12 * s2y + swy);
        const f1z = -r1 * (g12 * s2z + swz);

        const f2x = -r2 * (g12 * s1x - swx);
        const f2y = -r2 * (g12 * s1y - swy);
        const f2z = -r2 * (g12 * s1z - swz);

        const u0x = ux[i]; const u0y = uy[i]; const u0z = uz[i];
        let u1x = u0x + (tau1 * f1x) / r1;
        let u1y = u0y + (tau1 * f1y) / r1;
        let u1z = u0z + (tau1 * f1z) / r1;

        let u2x = u0x + (tau2 * f2x) / r2;
        let u2y = u0y + (tau2 * f2y) / r2;
        let u2z = u0z + (tau2 * f2z) / r2;

        // Stability velocity limiter (keeps Ma < 0.35 in trace phase)
        const m1 = u1x * u1x + u1y * u1y + u1z * u1z;
        if (m1 > 0.12) { const sc = 0.346 / Math.sqrt(m1); u1x *= sc; u1y *= sc; u1z *= sc; }
        const m2 = u2x * u2x + u2y * u2y + u2z * u2z;
        if (m2 > 0.12) { const sc = 0.346 / Math.sqrt(m2); u2x *= sc; u2y *= sc; u2z *= sc; }

        const u1Sq = 1.5 * (u1x * u1x + u1y * u1y + u1z * u1z);
        const u2Sq = 1.5 * (u2x * u2x + u2y * u2y + u2z * u2z);

        // Rest population (q = 0)
        const eq1_0 = W19[0] * r1 * (1 - u1Sq);
        const eq2_0 = W19[0] * r2 * (1 - u2Sq);
        f1B[i] = useDirectEq ? eq1_0 : f1A[i] + invTau1 * (eq1_0 - f1A[i]);
        f2B[i] = useDirectEq ? eq2_0 : f2A[i] + invTau2 * (eq2_0 - f2A[i]);

        // Streaming populations (q = 1..18) with half-way bounce-back on solid / wall boundaries
        for (let q = 1; q < Q19; q += 1) {
          const cx = CX[q]; const cy = CY[q]; const cz = CZ[q];
          const w = W19[q];
          const eu1 = cx * u1x + cy * u1y + cz * u1z;
          const eu2 = cx * u2x + cy * u2y + cz * u2z;
          const eq1 = w * r1 * (1 + 3 * eu1 + 4.5 * eu1 * eu1 - u1Sq);
          const eq2 = w * r2 * (1 + 3 * eu2 + 4.5 * eu2 * eu2 - u2Sq);

          let p1 = eq1;
          let p2 = eq2;
          if (!useDirectEq) {
            const off = q * N + i;
            p1 = f1A[off] + invTau1 * (eq1 - f1A[off]);
            p2 = f2A[off] + invTau2 * (eq2 - f2A[off]);
          }

          const j = nbr[(q - 1) * N + i];
          if (j < 0 || solidArr[j]) {
            // Half-way bounce-back returns population in opposite direction at same node
            const oppOff = OPP[q] * N + i;
            f1B[oppOff] = p1;
            f2B[oppOff] = p2;
          } else {
            const dstOff = q * N + j;
            f1B[dstOff] = p1;
            f2B[dstOff] = p2;
          }
        }
      }

      // Swap ping-pong buffers
      const tmp1 = f1A; f1A = f1B; f1B = tmp1;
      const tmp2 = f2A; f2A = f2B; f2B = tmp2;

      applyBoundaryFaces();
      t += 1;
    }

    // Refresh macroscopic rho1/rho2 after final swap
    for (let m = 0; m < nFluid; m += 1) {
      const i = fluidIdx[m];
      let r1 = f1A[i];
      let r2 = f2A[i];
      for (let q = 1; q < Q19; q += 1) {
        r1 += f1A[q * N + i];
        r2 += f2A[q * N + i];
      }
      rho1[i] = r1;
      rho2[i] = r2;
    }
  }

  /**
   * Compute local Shan-Chen total pressure P = (1/3)*(rho1 + rho2 + G12 * rho1 * rho2)
   * (used for Young-Laplace verification: deltaP = 2 * gamma / R).
   */
  function pressureAt(i) {
    return (rho1[i] + rho2[i] + g12 * rho1[i] * rho2[i]) / 3.0;
  }

  /**
   * Quantize liquid volume fraction phi = rho1 / (rho1 + rho2) to Uint8Array [0..255]
   * so isosurface rho_w = 0.5 corresponds cleanly to byte 128!
   */
  function captureLiquidBytes() {
    const out = new Uint8Array(N);
    for (let m = 0; m < nFluid; m += 1) {
      const i = fluidIdx[m];
      const r1 = rho1[i];
      const r2 = rho2[i];
      const phi = r1 / Math.max(1e-6, r1 + r2);
      out[i] = Math.round(Math.max(0, Math.min(1, phi)) * 255);
    }
    return out;
  }

  /**
   * Measure liquid saturation along X + total saturation & normalized gas-liquid interfacial area
   * (matching thesis Fig. 4-3 and Fig. 4-4).
   */
  function diagnostics(xStart = 0, xEnd = L) {
    const satAlongX = new Array(L);
    let totalPore = 0;
    let totalLiquid = 0;
    let glFaces = 0;
    let solidFaces = 0;
    for (let x = 0; x < L; x += 1) {
      let pCnt = 0;
      let lCnt = 0;
      for (let z = 0; z < W; z += 1) {
        for (let y = 0; y < H; y += 1) {
          const i = idx(x, y, z);
          if (solidArr[i]) continue;
          const isLiq = rho1[i] > rho2[i];
          pCnt += 1;
          if (isLiq) lCnt += 1;
          if (x >= xStart && x < xEnd) {
            totalPore += 1;
            if (isLiq) totalLiquid += 1;
            // Count 6-connected gas-liquid & fluid-solid interfaces
            for (let q = 1; q <= 6; q += 1) {
              const j = nbr[(q - 1) * N + i];
              if (j < 0) continue;
              if (solidArr[j]) solidFaces += 1;
              else if (isLiq && rho1[j] <= rho2[j]) glFaces += 1;
            }
          }
        }
      }
      satAlongX[x] = pCnt > 0 ? Number((lCnt / pCnt).toFixed(4)) : null;
    }
    return {
      t,
      totalSaturation: totalPore > 0 ? totalLiquid / totalPore : 0,
      gasLiquidAreaRatio: solidFaces > 0 ? glFaces / solidFaces : 0,
      satAlongX,
    };
  }

  return {
    L, H, W, N,
    get t() { return t; },
    g12, G1w, G2w,
    rho1, rho2, ux, uy, uz,
    solid: solidArr,
    initialize,
    step,
    pressureAt,
    captureLiquidBytes,
    diagnostics,
  };
}
