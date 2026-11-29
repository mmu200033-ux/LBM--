import { MACRO_PHASE } from './phases.js';

// D3Q19 discrete velocity vectors & weights (gdldaoqi_注释教学版本.cu)
export const E19 = Object.freeze([
  [0, 0, 0],
  [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
  [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
  [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
  [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1],
]);
export const W19 = Object.freeze([
  1 / 3,
  1 / 18, 1 / 18, 1 / 18, 1 / 18, 1 / 18, 1 / 18,
  1 / 36, 1 / 36, 1 / 36, 1 / 36,
  1 / 36, 1 / 36, 1 / 36, 1 / 36,
  1 / 36, 1 / 36, 1 / 36, 1 / 36,
]);
export const OPP19 = Object.freeze([
  0,
  2, 1, 4, 3, 6, 5,
  8, 7, 10, 9,
  12, 11, 14, 13,
  16, 15, 18, 17,
]);

// D3Q7 vectors & weights for advection-diffusion of O2 through Channel -> GDL -> MPL
const E7 = [
  [0, 0, 0],
  [1, 0, 0], [-1, 0, 0],
  [0, 1, 0], [0, -1, 0],
  [0, 0, 1], [0, 0, -1],
];
const W7 = [1 / 4, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8];
const OPP7 = [0, 2, 1, 4, 3, 6, 5];

/**
 * Coupled Macro-Meso LBM Solver for Flow Channel + GDL + MPL:
 *  - D3Q19 BGK flow solver computes real 3D gas velocity field u(x,y,z) in the
 *    flow channel and convective permeation around GDL carbon fibers.
 *  - D3Q7 advection-diffusion solver evolves O2 concentration from the channel
 *    inlet (z = 0) through the GDL fiber network and MPL clusters to the CL
 *    interface (x = L - 1), coupled with the CL reaction consumption flux.
 */
export function createMacroMesoSolver(assembly, options = {}) {
  const { L, H, W, phase, zone, xGdlStart, xMplStart } = assembly.macro;
  const { ribHeight } = assembly.dims;
  const N = L * H * W;
  const idx = (x, y, z) => x + L * (y + H * z);

  let cIn = options.cIn ?? 7.354;
  let uInlet = options.inletVelocity ?? 0.08;
  const tauFlow = 0.85; // kinematic viscosity nu = (tau - 0.5)/3

  // Fluid mask (GAS = 0)
  const fluid = new Uint8Array(N);
  for (let i = 0; i < N; i += 1) {
    fluid[i] = phase[i] === MACRO_PHASE.GAS ? 1 : 0;
  }

  // --- D3Q19 Flow arrays ---
  const f19 = new Float32Array(19 * N);
  const g19 = new Float32Array(19 * N);
  const rho = new Float32Array(N);
  const ux = new Float32Array(N);
  const uy = new Float32Array(N);
  const uz = new Float32Array(N);

  // --- D3Q7 Species advection-diffusion arrays ---
  const f7 = new Float32Array(7 * N);
  const g7 = new Float32Array(7 * N);
  const c = new Float32Array(N);
  const tauDiff = new Float32Array(N);
  // 3D O2 flux vector for particle advection visualization
  const jx = new Float32Array(N);
  const jy = new Float32Array(N);
  const jz = new Float32Array(N);

  // Coupling face arrays (H * W) at x = L - 1 (MPL -> CL interface)
  const sinkFluxFace = new Float32Array(H * W); // fractional consumption at MPL/CL interface
  const outletConcFace = new Float32Array(H * W);

  // Precompute spatially varying relaxation time tauDiff reflecting zone diffusivity:
  // Channel (fast molecular + convection) > GDL (fiber pores) > MPL (sub-micron Knudsen)
  for (let i = 0; i < N; i += 1) {
    if (!fluid[i]) {
      tauDiff[i] = 1.0;
    } else if (zone[i] === 0) {
      tauDiff[i] = 1.45; // Channel
    } else if (zone[i] === 1) {
      tauDiff[i] = 1.18; // GDL carbon-fiber pores
    } else {
      tauDiff[i] = 0.92; // MPL micropores (moderate Knudsen transport resistance)
    }
  }

  // Laminar Poiseuille profile inside rectangular channel (1 <= x < xGdlStart, ribHeight <= y < H - ribHeight)
  function channelProfile(x, y) {
    if (x <= 0 || x >= xGdlStart || y < ribHeight || y >= H - ribHeight) return 0;
    const xn = (x - 0.5) / (xGdlStart - 1);
    const yn = (y - ribHeight + 0.5) / (H - 2 * ribHeight);
    return Math.max(0, 16 * xn * (1 - xn) * yn * (1 - yn));
  }

  function feq19(k, r, vx, vy, vz) {
    const eu = E19[k][0] * vx + E19[k][1] * vy + E19[k][2] * vz;
    const u2 = vx * vx + vy * vy + vz * vz;
    return W19[k] * r * (1 + 3 * eu + 4.5 * eu * eu - 1.5 * u2);
  }

  function initFlow() {
    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        for (let x = 0; x < L; x += 1) {
          const i = idx(x, y, z);
          if (!fluid[i]) {
            rho[i] = 1;
            ux[i] = uy[i] = uz[i] = 0;
            continue;
          }
          const vz = zone[i] === 0 ? uInlet * channelProfile(x, y) : 0;
          rho[i] = 1.0;
          ux[i] = 0;
          uy[i] = 0;
          uz[i] = vz;
          for (let k = 0; k < 19; k += 1) {
            f19[k * N + i] = feq19(k, 1.0, 0, 0, vz);
          }
        }
      }
    }
  }

  function initSpecies() {
    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        for (let x = 0; x < L; x += 1) {
          const i = idx(x, y, z);
          if (!fluid[i]) {
            c[i] = 0;
            continue;
          }
          // Start with fresh reactant gas in channel and realistic initial diffusion gradient into GDL/MPL
          const c0 = zone[i] === 0
            ? cIn
            : zone[i] === 1
              ? cIn * (0.92 - 0.16 * ((x - xGdlStart) / Math.max(1, xMplStart - xGdlStart)))
              : cIn * (0.76 - 0.12 * ((x - xMplStart) / Math.max(1, L - xMplStart)));
          c[i] = c0;
          for (let k = 0; k < 7; k += 1) {
            f7[k * N + i] = W7[k] * c0;
          }
        }
      }
    }
    outletConcFace.fill(cIn * 0.65);
  }

  function stepFlow() {
    // 1. Streaming with bounce-back on solid walls, ribs, GDL fibers & MPL spheres
    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        for (let x = 0; x < L; x += 1) {
          const i = idx(x, y, z);
          if (!fluid[i]) continue;
          for (let k = 0; k < 19; k += 1) {
            const nx = x + E19[k][0];
            const ny = y + E19[k][1];
            const nz = z + E19[k][2];
            if (nx < 0 || nx >= L || ny < 0 || ny >= H || nz < 0 || nz >= W) {
              // Bounce back at closed domain walls (x=0, x=L-1, y=0, y=H-1); z=0/W handled in BC
              g19[OPP19[k] * N + i] = f19[k * N + i];
            } else {
              const j = idx(nx, ny, nz);
              if (fluid[j]) {
                g19[k * N + j] = f19[k * N + i];
              } else {
                g19[OPP19[k] * N + i] = f19[k * N + i];
              }
            }
          }
        }
      }
    }

    // 2. Boundary conditions at z = 0 (channel inlet velocity) & z = W - 1 (zero-gradient outlet)
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < L; x += 1) {
        const iIn = idx(x, y, 0);
        if (fluid[iIn] && zone[iIn] === 0) {
          const vz = uInlet * channelProfile(x, y);
          for (let k = 0; k < 19; k += 1) g19[k * N + iIn] = feq19(k, 1.003, 0, 0, vz);
        }
        const iOut = idx(x, y, W - 1);
        const iPrev = idx(x, y, W - 2);
        if (fluid[iOut] && fluid[iPrev] && zone[iOut] === 0) {
          for (let k = 0; k < 19; k += 1) g19[k * N + iOut] = g19[k * N + iPrev];
        }
      }
    }

    // 3. Macroscopic quantities + BGK collision (with slight pressure-driven Darcy damping in MPL)
    const invTau = 1 / tauFlow;
    for (let i = 0; i < N; i += 1) {
      if (!fluid[i]) continue;
      let r = 0;
      let vx = 0;
      let vy = 0;
      let vz = 0;
      for (let k = 0; k < 19; k += 1) {
        const fk = g19[k * N + i];
        r += fk;
        vx += fk * E19[k][0];
        vy += fk * E19[k][1];
        vz += fk * E19[k][2];
      }
      const invR = r > 1e-6 ? 1 / r : 1;
      vx *= invR;
      vy *= invR;
      vz *= invR;
      // Clamp velocity for unconditional LBM stability
      const speed2 = vx * vx + vy * vy + vz * vz;
      if (speed2 > 0.04) {
        const s = 0.2 / Math.sqrt(speed2);
        vx *= s;
        vy *= s;
        vz *= s;
      }
      rho[i] = r;
      ux[i] = vx;
      uy[i] = vy;
      uz[i] = vz;

      // Slight body-force driving along +z inside channel so flow stays crisp
      const fz = zone[i] === 0 ? 1.8e-4 * uInlet : 0;
      const vzEq = vz + fz * tauFlow;
      for (let k = 0; k < 19; k += 1) {
        const eq = feq19(k, r, vx, vy, vzEq);
        f19[k * N + i] = g19[k * N + i] + invTau * (eq - g19[k * N + i]);
      }
    }
  }

  let t = 0;

  function stepSpecies() {
    // 1. Streaming with half-way bounce-back on ribs, fibers, MPL spheres, and outer walls
    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        for (let x = 0; x < L; x += 1) {
          const i = idx(x, y, z);
          if (!fluid[i]) continue;
          g7[i] = f7[i];
          for (let k = 1; k < 7; k += 1) {
            const nx = x + E7[k][0];
            const ny = y + E7[k][1];
            const nz = z + E7[k][2];
            if (nx < 0 || nx >= L || ny < 0 || ny >= H || nz < 0 || nz >= W) {
              g7[OPP7[k] * N + i] = f7[k * N + i];
            } else {
              const j = idx(nx, ny, nz);
              if (fluid[j]) {
                g7[k * N + j] = f7[k * N + i];
              } else {
                g7[OPP7[k] * N + i] = f7[k * N + i];
              }
            }
          }
        }
      }
    }

    // 2. Inlet BC at z = 0 in open Flow Channel (fixed O2 concentration cIn) & zero-gradient at z = W - 1
    for (let y = ribHeight; y < H - ribHeight; y += 1) {
      for (let x = 1; x < xGdlStart; x += 1) {
        const iIn = idx(x, y, 0);
        if (fluid[iIn]) {
          g7[5 * N + iIn] = 2 * W7[5] * cIn - g7[6 * N + iIn];
        }
        const iOut = idx(x, y, W - 1);
        const iPrev = idx(x, y, W - 2);
        if (fluid[iOut] && fluid[iPrev]) {
          g7[6 * N + iOut] = g7[6 * N + iPrev];
        }
      }
    }

    // 3. Macroscopic concentration + CL consumption boundary flux at x = L - 1 + D3Q7 advection-diffusion collision
    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        for (let x = 0; x < L; x += 1) {
          const i = idx(x, y, z);
          if (!fluid[i]) {
            c[i] = 0;
            jx[i] = jy[i] = jz[i] = 0;
            continue;
          }
          let conc = 0;
          for (let k = 0; k < 7; k += 1) conc += g7[k * N + i];

          // Apply reaction flux sink from CL at the MPL/CL interface (x = L - 1)
          if (x === L - 1) {
            const sink = sinkFluxFace[y + H * z];
            if (sink > 0) {
              conc = Math.max(0.05 * cIn, conc - sink);
            }
          }
          conc = Math.max(0, Math.min(cIn * 1.15, conc));
          c[i] = conc;

          // Local diffusive + advective flux J = (1 - 1/(2*tau)) * sum(e_k * g_k)
          const tauI = tauDiff[i];
          const fluxFactor = 1 - 0.5 / tauI;
          jx[i] = fluxFactor * (g7[1 * N + i] - g7[2 * N + i]);
          jy[i] = fluxFactor * (g7[3 * N + i] - g7[4 * N + i]);
          jz[i] = fluxFactor * (g7[5 * N + i] - g7[6 * N + i]);

          // D3Q7 advection-diffusion BGK collision (c_s^2 = 1/4 => 4 * e_k · u)
          const invTau = 1 / tauI;
          const vx = ux[i];
          const vy = uy[i];
          const vz = uz[i];
          for (let k = 0; k < 7; k += 1) {
            const eu = E7[k][0] * vx + E7[k][1] * vy + E7[k][2] * vz;
            const eq = W7[k] * conc * (1 + 4 * eu);
            f7[k * N + i] = Math.max(0, g7[k * N + i] + invTau * (eq - g7[k * N + i]));
          }
        }
      }
    }

    // Extract smoothed MPL->CL outlet concentration face (interpolated over MPL pores so solid MPL voxels don't punch zero holes into CL buffer)
    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        let sum = 0;
        let cnt = 0;
        for (let dx = 0; dx < 3; dx += 1) {
          const x = L - 1 - dx;
          for (let dy = -1; dy <= 1; dy += 1) {
            const yy = Math.max(0, Math.min(H - 1, y + dy));
            for (let dz = -1; dz <= 1; dz += 1) {
              const zz = Math.max(0, Math.min(W - 1, z + dz));
              const j = idx(x, yy, zz);
              if (fluid[j]) {
                sum += c[j];
                cnt += 1;
              }
            }
          }
        }
        outletConcFace[y + H * z] = cnt > 0 ? sum / cnt : cIn * 0.5;
      }
    }

    t += 1;
  }

  function warmUpFlow(steps = 36) {
    for (let s = 0; s < steps; s += 1) stepFlow();
  }

  function setParams(next = {}) {
    if (next.cIn !== undefined) cIn = Math.max(0.5, next.cIn);
    if (next.inletVelocity !== undefined && Math.abs(next.inletVelocity - uInlet) > 1e-5) {
      uInlet = Math.max(0.01, Math.min(0.16, next.inletVelocity));
      warmUpFlow(24);
    }
  }

  function setSinkFace(clFluxFace) {
    for (let i = 0; i < H * W; i += 1) {
      sinkFluxFace[i] = clFluxFace[i];
    }
  }

  function profileX() {
    const mean = new Float32Array(L);
    const underChannel = new Float32Array(L);
    const underRib = new Float32Array(L);
    for (let x = 0; x < L; x += 1) {
      let sAll = 0; let nAll = 0;
      let sCh = 0; let nCh = 0;
      let sRib = 0; let nRib = 0;
      for (let z = 0; z < W; z += 1) {
        for (let y = 0; y < H; y += 1) {
          const i = idx(x, y, z);
          if (!fluid[i]) continue;
          const val = c[i];
          sAll += val; nAll += 1;
          if (y >= ribHeight && y < H - ribHeight) {
            sCh += val; nCh += 1;
          } else {
            sRib += val; nRib += 1;
          }
        }
      }
      mean[x] = nAll ? sAll / nAll : NaN;
      underChannel[x] = nCh ? sCh / nCh : NaN;
      underRib[x] = nRib ? sRib / nRib : NaN;
    }
    return { mean, underChannel, underRib };
  }

  initFlow();
  warmUpFlow(40);
  initSpecies();

  return {
    L, H, W,
    xGdlStart,
    xMplStart,
    fluid,
    c,
    ux, uy, uz,
    jx, jy, jz,
    outletConcFace,
    get t() { return t; },
    get cIn() { return cIn; },
    stepFlow,
    stepSpecies,
    warmUpFlow,
    setParams,
    setSinkFace,
    profileX,
    reset() {
      t = 0;
      sinkFluxFace.fill(0);
      initFlow();
      warmUpFlow(40);
      initSpecies();
    },
  };
}
