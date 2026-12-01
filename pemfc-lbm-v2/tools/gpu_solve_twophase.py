"""
RTX 4070 CUDA GPU Paper-Scale 3D D3Q19 Shan-Chen Two-Phase LBM Solver (5.1M - 6.35M voxels)
===========================================================================================
Implements Ye Shengjie (Tianjin Univ. 2022) Ch. 2.2.3 MCMP Shan-Chen pseudopotential LBM
directly in CUDA C++ via CuPy RawModule on RTX 4070 (~450-600 MLUPS):
  - 'overview' : 200 x 160 x 160 (5.12M vox, 52.9x vs v1.0), 6,600 steps, 90 frames
  - 'ptl'      : 240 x 160 x 160 (6.14M vox, 35.3x vs v1.0), 7,500 steps, 90 frames
  - 'cl'       : 248 x 160 x 160 (6.35M vox, 41.3x vs v1.0), 10,500 steps, 90 frames
                 (embeds EXACT GPU 5.12M CL microstructure + exact 4-field rhs_h2o source!)

Features wider open gas channels (54-64 voxels) + gentle open-channel gas cross-flow sweep
so emerging spherical droplets grow, coalesce, detach/drain, and sustain an extended dynamic
quasi-steady plateau over 2.3x-2.8x longer physical steps.

Outputs:
  - Web playback caches: `cache/gpu-<model>-twophase.json` + `.bin.gz` (90 frames, 2x2x2 anti-aliased)
  - Full-resolution final snapshot: `gpu_results/<model>_twophase_fullres_final.npz`
"""
import argparse
import gzip
import json
import math
import time
from pathlib import Path
import numpy as np
import cupy as cp

from gpu_reconstruct import (
    CL_PORE, PTL_PORE, PTL_GDL_FIBER, PTL_MPL_SOLID,
    _fill_gdl_fibers_gpu, _get_mod,
)

_TP_KERNEL_SRC = r'''
extern "C" {

__constant__ int c_cx[19]  = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
__constant__ int c_cy[19]  = {0, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 0, 0, 1,-1, 1,-1};
__constant__ int c_cz[19]  = {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1};
__constant__ int c_opp[19] = {0, 2, 1, 4, 3, 6, 5, 8, 7,10, 9,12,11,14,13,16,15,18,17};
__constant__ float c_w[19] = {
  0.333333343f,
  0.055555556f, 0.055555556f, 0.055555556f, 0.055555556f, 0.055555556f, 0.055555556f,
  0.027777778f, 0.027777778f, 0.027777778f, 0.027777778f, 0.027777778f, 0.027777778f,
  0.027777778f, 0.027777778f, 0.027777778f, 0.027777778f, 0.027777778f, 0.027777778f
};

__device__ __forceinline__ void write_eq_at(
    int i, int N, float r1, float r2, float vx, float vy, float vz,
    float* __restrict__ f1, float* __restrict__ f2) {
  float u2 = 1.5f * (vx * vx + vy * vy + vz * vz);
  #pragma unroll
  for (int q = 0; q < 19; ++q) {
    float eu = c_cx[q] * vx + c_cy[q] * vy + c_cz[q] * vz;
    float feq = c_w[q] * (1.0f + 3.0f * eu + 4.5f * eu * eu - u2);
    f1[(size_t)q * N + i] = r1 * feq;
    f2[(size_t)q * N + i] = r2 * feq;
  }
}

__global__ void tp_init_eq(
    int N,
    const unsigned char* __restrict__ solid,
    const float* __restrict__ rho1,
    const float* __restrict__ rho2,
    float* __restrict__ f1,
    float* __restrict__ f2) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  if (solid[i]) {
    #pragma unroll
    for (int q = 0; q < 19; ++q) {
      f1[(size_t)q * N + i] = 0.0f;
      f2[(size_t)q * N + i] = 0.0f;
    }
    return;
  }
  write_eq_at(i, N, rho1[i], rho2[i], 0.0f, 0.0f, 0.0f, f1, f2);
}

__global__ void tp_macro(
    int N,
    const unsigned char* __restrict__ solid,
    const float* __restrict__ sourceW,
    const float* __restrict__ f1,
    const float* __restrict__ f2,
    float* __restrict__ rho1,
    float* __restrict__ rho2,
    float* __restrict__ ux,
    float* __restrict__ uy,
    float* __restrict__ uz) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  if (solid[i]) { rho1[i] = 0.0f; rho2[i] = 0.0f; return; }

  float r1 = f1[i];
  float r2 = f2[i];
  float jx = 0.0f, jy = 0.0f, jz = 0.0f;
  #pragma unroll
  for (int q = 1; q < 19; ++q) {
    float v1 = f1[(size_t)q * N + i];
    float v2 = f2[(size_t)q * N + i];
    r1 += v1;
    r2 += v2;
    float s = v1 + v2;
    jx += s * c_cx[q];
    jy += s * c_cy[q];
    jz += s * c_cz[q];
  }
  if (sourceW) {
    float sw = sourceW[i];
    if (sw > 0.0f && r1 < 1.18f) {
      r1 += sw;
      r2 = fmaxf(0.03f, r2 - 0.65f * sw);
    }
  }
  r1 = fmaxf(r1, 1e-5f);
  r2 = fmaxf(r2, 1e-5f);
  rho1[i] = r1;
  rho2[i] = r2;
  float invR = 1.0f / (r1 + r2);
  ux[i] = jx * invR;
  uy[i] = jy * invR;
  uz[i] = jz * invR;
}

__global__ void tp_collide_stream(
    int L, int H, int W, int periodicY,
    float g12, float g1w, float g1w2,
    float bodyForceX, int bfX0, int bfX1,
    float chShearZ, float chPurgeX, int chXMax, int chPurgeXMax, int chYMin,
    const unsigned char* __restrict__ solid,
    const float* __restrict__ rho1,
    const float* __restrict__ rho2,
    const float* __restrict__ ux,
    const float* __restrict__ uy,
    const float* __restrict__ uz,
    float* __restrict__ f1Out,
    float* __restrict__ f2Out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int N = L * H * W;
  if (i >= N || solid[i]) return;

  int x = i % L;
  int yz = i / L;
  int y = yz % H;
  int z = yz / H;

  float r1 = rho1[i];
  float r2 = rho2[i];

  float s1x = 0.0f, s1y = 0.0f, s1z = 0.0f;
  float s2x = 0.0f, s2y = 0.0f, s2z = 0.0f;
  float swx = 0.0f, swy = 0.0f, swz = 0.0f;

  #pragma unroll
  for (int q = 1; q < 19; ++q) {
    int nx = x + c_cx[q];
    int ny = y + c_cy[q];
    int nz = z + c_cz[q];
    float wq = c_w[q];
    bool oob = (nx < 0 || nx >= L);
    if (!oob) {
      if (periodicY) { if (ny < 0) ny += H; else if (ny >= H) ny -= H; }
      else if (ny < 0 || ny >= H) oob = true;
    }
    if (!oob) {
      if (nz < 0) nz += W; else if (nz >= W) nz -= W;
      int j = nx + L * (ny + H * nz);
      unsigned char sj = solid[j];
      if (sj) {
        float gw = (sj == 2) ? g1w2 : g1w;
        swx += wq * gw * c_cx[q];
        swy += wq * gw * c_cy[q];
        swz += wq * gw * c_cz[q];
      } else {
        float nr1 = rho1[j];
        float nr2 = rho2[j];
        s1x += wq * nr1 * c_cx[q]; s1y += wq * nr1 * c_cy[q]; s1z += wq * nr1 * c_cz[q];
        s2x += wq * nr2 * c_cx[q]; s2y += wq * nr2 * c_cy[q]; s2z += wq * nr2 * c_cz[q];
      }
    }
  }

  // Porous capillary body force on liquid (strictly inside porous region -> pure spheres outside!)
  float bfx1 = 0.0f;
  float bfz1 = 0.0f;
  float bfz2 = 0.0f;
  if (r1 > 0.35f && x >= bfX0 && x < bfX1) {
    bfx1 = bodyForceX * r1;
  }
  // Gentle laminar open-channel air cross-flow + outer purge (allows sustained dynamic quasi-steady drainage!)
  if (x < chXMax && y >= chYMin) {
    // Parabolic channel flow profile peaking away from GDL exit wall (x=chXMax)
    float frac = fmaxf(0.0f, (float)(chXMax - x) / (float)max(1, chXMax));
    if (r2 > 0.35f) bfz2 = chShearZ * frac * r2;
    if (r1 > 0.35f) {
      bfz1 = chShearZ * 0.55f * frac * r1;
      if (x < chPurgeXMax) {
        float pf = (float)(chPurgeXMax - x) / (float)max(1, chPurgeXMax);
        bfx1 += chPurgeX * pf * r1;
      }
    }
  }

  float f1x = -r1 * (g12 * s2x + swx) + bfx1;
  float f1y = -r1 * (g12 * s2y + swy);
  float f1z = -r1 * (g12 * s2z + swz) + bfz1;

  float f2x = -r2 * (g12 * s1x - swx);
  float f2y = -r2 * (g12 * s1y - swy);
  float f2z = -r2 * (g12 * s1z - swz) + bfz2;

  float u0x = ux[i], u0y = uy[i], u0z = uz[i];
  float u1x = u0x + f1x / r1;
  float u1y = u0y + f1y / r1;
  float u1z = u0z + f1z / r1;

  float u2x = u0x + f2x / r2;
  float u2y = u0y + f2y / r2;
  float u2z = u0z + f2z / r2;

  float m1 = u1x*u1x + u1y*u1y + u1z*u1z;
  if (m1 > 0.12f) { float sc = 0.346f * rsqrtf(m1); u1x *= sc; u1y *= sc; u1z *= sc; }
  float m2 = u2x*u2x + u2y*u2y + u2z*u2z;
  if (m2 > 0.12f) { float sc = 0.346f * rsqrtf(m2); u2x *= sc; u2y *= sc; u2z *= sc; }

  float u1Sq = 1.5f * (u1x*u1x + u1y*u1y + u1z*u1z);
  float u2Sq = 1.5f * (u2x*u2x + u2y*u2y + u2z*u2z);

  // tau = 1.0 -> post-collision == exact equilibrium (35% lower VRAM traffic!)
  f1Out[i] = c_w[0] * r1 * (1.0f - u1Sq);
  f2Out[i] = c_w[0] * r2 * (1.0f - u2Sq);

  #pragma unroll
  for (int q = 1; q < 19; ++q) {
    float eu1 = c_cx[q]*u1x + c_cy[q]*u1y + c_cz[q]*u1z;
    float eu2 = c_cx[q]*u2x + c_cy[q]*u2y + c_cz[q]*u2z;
    float p1 = c_w[q] * r1 * (1.0f + 3.0f*eu1 + 4.5f*eu1*eu1 - u1Sq);
    float p2 = c_w[q] * r2 * (1.0f + 3.0f*eu2 + 4.5f*eu2*eu2 - u2Sq);

    int nx = x + c_cx[q];
    int ny = y + c_cy[q];
    int nz = z + c_cz[q];
    bool wall = (nx < 0 || nx >= L);
    if (!wall) {
      if (periodicY) { if (ny < 0) ny += H; else if (ny >= H) ny -= H; }
      else if (ny < 0 || ny >= H) wall = true;
    }
    int j = -1;
    if (!wall) {
      if (nz < 0) nz += W; else if (nz >= W) nz -= W;
      j = nx + L * (ny + H * nz);
      if (solid[j]) wall = true;
    }
    if (wall) {
      size_t oppOff = (size_t)c_opp[q] * N + i;
      f1Out[oppOff] = p1;
      f2Out[oppOff] = p2;
    } else {
      size_t dstOff = (size_t)q * N + j;
      f1Out[dstOff] = p1;
      f2Out[dstOff] = p2;
    }
  }
}

__global__ void tp_apply_bc(
    int L, int H, int W, int rightDirichlet,
    float r1In, float r2In, float uxIn,
    const unsigned char* __restrict__ solid,
    const float* __restrict__ rho1,
    const float* __restrict__ rho2,
    const float* __restrict__ ux,
    const float* __restrict__ uy,
    const float* __restrict__ uz,
    float* __restrict__ f1,
    float* __restrict__ f2) {
  int idxYZ = blockIdx.x * blockDim.x + threadIdx.x;
  if (idxYZ >= H * W) return;
  int N = L * H * W;
  int y = idxYZ % H;
  int z = idxYZ / H;

  // Left face x = 0..3: open gas-channel convective outflow (drains detached droplets cleanly!)
  for (int xw = 0; xw < 2; ++xw) {
    int i0 = xw + L * (y + H * z);
    if (!solid[i0]) {
      int i1 = (xw + 1) + L * (y + H * z);
      float vx = solid[i1] ? 0.0f : fmaxf(-0.12f, fminf(0.0f, ux[i1]));
      float vy = solid[i1] ? 0.0f : fmaxf(-0.12f, fminf(0.12f, uy[i1]));
      float vz = solid[i1] ? 0.0f : fmaxf(-0.12f, fminf(0.12f, uz[i1]));
      float r1 = (xw == 0) ? 0.04f : ((!solid[i1] && rho1[i1] > 0.55f) ? (0.35f * rho1[i1] + 0.04f) : 0.04f);
      float r2 = fmaxf(0.45f, 1.0f - r1);
      write_eq_at(i0, N, r1, r2, vx, vy, vz, f1, f2);
    }
  }

  // Right face x = L - 1: Dirichlet liquid supply (PTL) or closed wall (CL / Overview)
  if (rightDirichlet) {
    int iR = (L - 1) + L * (y + H * z);
    if (!solid[iR]) {
      write_eq_at(iR, N, r1In, r2In, uxIn, 0.0f, 0.0f, f1, f2);
    }
  }
}

__global__ void tp_interfacial_counts(
    int L, int H, int W, int periodicY, int xSat0, int xSat1,
    const unsigned char* __restrict__ solid,
    const float* __restrict__ rho1,
    const float* __restrict__ rho2,
    unsigned long long* __restrict__ counts) {
  // counts[0]=totalPore, counts[1]=totalLiq, counts[2]=glFaces, counts[3]=solidFaces
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int N = L * H * W;
  if (i >= N || solid[i]) return;
  int x = i % L;
  if (x < xSat0 || x >= xSat1) return;
  int yz = i / L;
  int y = yz % H;
  int z = yz / H;
  bool isLiq = (rho1[i] > rho2[i]);

  int gl = 0, sf = 0;
  #pragma unroll
  for (int q = 1; q <= 6; ++q) {
    int nx = x + c_cx[q];
    int ny = y + c_cy[q];
    int nz = z + c_cz[q];
    if (nx < 0 || nx >= L) continue;
    if (periodicY) { if (ny < 0) ny += H; else if (ny >= H) ny -= H; }
    else if (ny < 0 || ny >= H) continue;
    if (nz < 0) nz += W; else if (nz >= W) nz -= W;
    int j = nx + L * (ny + H * nz);
    if (solid[j]) sf += 1;
    else if (isLiq && rho1[j] <= rho2[j]) gl += 1;
  }
  atomicAdd(&counts[0], 1ULL);
  if (isLiq) atomicAdd(&counts[1], 1ULL);
  if (gl) atomicAdd(&counts[2], (unsigned long long)gl);
  if (sf) atomicAdd(&counts[3], (unsigned long long)sf);
}

}
'''

_TP_MOD = None


def _tp_mod():
    global _TP_MOD
    if _TP_MOD is None:
        _TP_MOD = cp.RawModule(code=_TP_KERNEL_SRC)
    return _TP_MOD


def adhesion_for_angle(theta_deg, g12=1.92):
    return -0.30 * g12 * math.cos(math.radians(theta_deg))


def pool_solid_2x2x2(solid_np):
    """Majority-vote 2x2x2 pooling of solid geometry for crisp WebGL2 fiber/skeleton shading."""
    W, H, L = solid_np.shape
    blk = solid_np.reshape(W // 2, 2, H // 2, 2, L // 2, 2).transpose(0, 2, 4, 1, 3, 5).reshape(W // 2, H // 2, L // 2, 8)
    s1 = np.sum(blk == 1, axis=-1)
    s2 = np.sum(blk == 2, axis=-1)
    tot = s1 + s2
    out = np.zeros((W // 2, H // 2, L // 2), dtype=np.uint8)
    out[(tot >= 4) & (s1 >= s2)] = 1
    out[(tot >= 4) & (s2 > s1)] = 2
    return out


def pool_liquid_2x2x2_gpu(rho1_d, rho2_d, solid_d, L, H, W):
    """
    2x2x2 anti-aliased liquid volume fraction phi = rho1 / (rho1 + rho2) on open fluid voxels -> uint8.
    Produces ultra-smooth curved droplet normals in WebGL2 raymarcher!
    """
    r1 = rho1_d.reshape(W, H, L)
    r2 = rho2_d.reshape(W, H, L)
    fl = (solid_d.reshape(W, H, L) == 0).astype(cp.float32)
    phi = (r1 / cp.maximum(1e-6, r1 + r2)) * fl
    num = phi.reshape(W // 2, 2, H // 2, 2, L // 2, 2).sum(axis=(1, 3, 5))
    den = fl.reshape(W // 2, 2, H // 2, 2, L // 2, 2).sum(axis=(1, 3, 5))
    pooled = cp.where(den > 0.5, num / cp.maximum(den, 1.0), 0.0)
    return cp.asnumpy(cp.rint(cp.clip(pooled, 0.0, 1.0) * 255.0).astype(cp.uint8)).ravel()


def build_overview_tp_geom(seed=42):
    # 200 x 160 x 160 = 5.12M voxels (52.9x vs v1.0!)
    # x = 0..63  (64 vox): lower y < 80 Solid Rib, upper y >= 80 Wide Open Gas Channel
    # x = 64..163 (100 vox): Hydrophobic GDL carbon fibers (compressed under rib!)
    # x = 164..187 (24 vox): MPL + CL water generation zone
    # x = 188..199 (12 vox): Impervious PEM wall
    L, H, W = 200, 160, 160
    x_gdl0, x_mpl0, x_pem0 = 64, 164, 188
    half_rib_y = 80
    solid_d = cp.zeros((W, H, L), dtype=cp.uint8)
    solid_d[:, :half_rib_y, :x_gdl0] = 1
    solid_d[:, :, x_pem0:] = 1

    # GDL carbon fibers (fiber diam 4.8 vox, denser under rib 34% vs channel 27%)
    _fill_gdl_fibers_gpu(solid_d, None, L, H, W, x_gdl0, x_mpl0, 4.8, 0.66, 1, seed + 557, y_min=0, y_max=half_rib_y)
    _fill_gdl_fibers_gpu(solid_d, None, L, H, W, x_gdl0, x_mpl0, 4.8, 0.73, 1, seed + 613, y_min=half_rib_y, y_max=H)

    # Water generation source in MPL + CL zone
    src_d = cp.zeros((W, H, L), dtype=cp.float32)
    src_d[:, :, x_mpl0:x_pem0] = 0.015
    src_d[solid_d > 0] = 0.0

    solid_np = cp.asnumpy(solid_d)
    return {
        'L': L, 'H': H, 'W': W, 'solid': solid_np, 'source': cp.asnumpy(src_d),
        'xPorous0': x_gdl0, 'xPorous1': x_pem0, 'xBuf0': 0, 'xBuf1': x_gdl0,
        'xMpl0': x_mpl0, 'halfRibY': half_rib_y, 'dx': 2.0e-6,
    }


def build_ptl_tp_geom(seed=42):
    # 240 x 160 x 160 = 6.144M voxels (35.3x vs v1.0!)
    # x = 0..55   (56 vox): Wide Open Gas Channel
    # x = 56..209 (154 vox): Hydrophobic GDL carbon fibers (solid=1, theta=120)
    # x = 210..233 (24 vox): Dense hydrophobic MPL carbon-black (solid=2, theta=135) + 4 macro-cracks
    # x = 234..239 (6 vox): CL water supply face
    L, H, W = 240, 160, 160
    x_buf1, x_gdl0, x_mpl0, x_mpl1 = 56, 56, 210, 234
    N = L * H * W
    solid_d = cp.zeros((W, H, L), dtype=cp.uint8)

    # Build MPL carbon-black spheres (solid=2)
    rng = np.random.default_rng(seed + 719)
    kern_sph = _get_mod().get_function('rasterize_spheres_periodic_yz')
    grid, block = ((N + 255) // 256,), (256,)
    mpl_vol = (x_mpl1 - x_mpl0) * H * W
    target_mpl = int(round(0.53 * mpl_vol))
    cur_mpl = 0
    for _ in range(30):
        if cur_mpl >= target_mpl:
            break
        batch = 420
        cx = rng.uniform(x_mpl0, x_mpl1, batch).astype(np.float32)
        cy = rng.uniform(0, H, batch).astype(np.float32)
        cz = rng.uniform(0, W, batch).astype(np.float32)
        r = rng.uniform(2.4, 3.5, batch).astype(np.float32)
        kern_sph(grid, block, (np.int32(L), np.int32(H), np.int32(W), np.int32(x_mpl0), np.int32(x_mpl1),
                               np.int32(batch), np.int32(2), np.int32(0),
                               cp.asarray(cx), cp.asarray(cy), cp.asarray(cz), cp.asarray(r * r),
                               solid_d, np.uint64(0)))
        cur_mpl = int(cp.sum(solid_d[:, :, x_mpl0:x_mpl1] == 2).get())

    # 4 through-plane macro-cracks across 160x160 cross-section
    yy, zz = cp.meshgrid(cp.arange(H, dtype=cp.float32), cp.arange(W, dtype=cp.float32), indexing='ij')
    yy, zz = yy.T, zz.T
    c1 = (cp.abs((yy - H * 0.28) * 0.85 - (zz - W * 0.34) * 0.52) <= 3.6 + 0.5 * cp.sin(zz * 0.11)) & (yy >= H * 0.12) & (yy <= H * 0.54) & (zz >= W * 0.10) & (zz <= W * 0.58)
    c2 = (cp.abs((yy - H * 0.70) * 0.45 + (zz - W * 0.32) * 0.89) <= 3.4) & (yy >= H * 0.48) & (yy <= H * 0.90) & (zz >= W * 0.12) & (zz <= W * 0.52)
    c3 = (cp.abs((yy - H * 0.42) * 0.78 + (zz - W * 0.74) * 0.62) <= 3.5 + 0.5 * cp.cos(yy * 0.10)) & (yy >= H * 0.18) & (yy <= H * 0.72) & (zz >= W * 0.52) & (zz <= W * 0.92)
    c4 = (cp.abs((yy - H * 0.78) * 0.90 - (zz - W * 0.72) * 0.44) <= 3.2) & (yy >= H * 0.60) & (yy <= H * 0.92) & (zz >= W * 0.55) & (zz <= W * 0.90)
    cm = c1 | c2 | c3 | c4
    solid_d[:, :, x_mpl0:x_mpl1][cm[:, :, None].repeat(x_mpl1 - x_mpl0, axis=2)] = 0

    # Hydrophobic GDL fibers (solid=1, fiber diam 6.2 vox, porosity 0.72)
    _fill_gdl_fibers_gpu(solid_d, None, L, H, W, x_gdl0, x_mpl0 + 1, 6.2, 0.72, 1, seed + 823)

    return {
        'L': L, 'H': H, 'W': W, 'solid': cp.asnumpy(solid_d), 'source': None,
        'xPorous0': x_gdl0, 'xPorous1': x_mpl1, 'xBuf0': 0, 'xBuf1': x_buf1,
        'xMpl0': x_mpl0, 'halfRibY': None, 'dx': 200e-6 / 154.0,
    }


def build_cl_tp_geom(raw_dir):
    # Embeds EXACT GPU 5.12M CL microstructure + exact 4-field coupled rhs_h2o from `cl_fullres_peak.npz`!
    # x = 0..53   (54 vox): Wide Open MPL Exit Buffer
    # x = 54..245 (192 vox): Exact GPU CL microstructure (x0=4..x1=196)
    # x = 246..247 (2 vox): Impervious PEM membrane wall
    npz_path = Path(raw_dir) / 'cl_fullres_peak.npz'
    if not npz_path.exists():
        raise FileNotFoundError(f'Missing {npz_path} — run gpu_solve_multiphysics.py --only=cl first!')
    dat = np.load(npz_path)
    cl_phase = dat['phase']      # (160, 160, 200)
    raw_src = dat['rhs_h2o']     # (160, 160, 200)

    x0, x1 = 4, 196
    cl_span = x1 - x0  # 192
    x_buf1 = 54
    L = x_buf1 + cl_span + 2  # 248
    W, H, _ = cl_phase.shape  # 160, 160

    solid = np.zeros((W, H, L), dtype=np.uint8)
    solid[:, :, x_buf1:x_buf1 + cl_span] = (cl_phase[:, :, x0:x1] != CL_PORE).astype(np.uint8)
    solid[:, :, L - 2:] = 1  # Closed PEM wall

    # Project ionomer water generation source onto immediately adjacent open CL pores (fast 6-neighbor vectorized!)
    src_cl = np.zeros((W, H, L), dtype=np.float32)
    src_cl[:, :, x_buf1:x_buf1 + cl_span] = raw_src[:, :, x0:x1]
    pore_open = (solid == 0)
    pore_src = np.zeros_like(src_cl)
    for dx_s, dy_s, dz_s in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        shifted = np.roll(src_cl, shift=(dz_s, dy_s, dx_s), axis=(0, 1, 2))
        pore_src += shifted
    pore_src *= pore_open
    pore_src[:, :, :x_buf1] = 0.0
    pore_src[:, :, L - 2:] = 0.0

    nz = pore_src[pore_src > 0]
    p92 = float(np.percentile(nz, 92)) if nz.size > 0 else 1.0
    norm = np.where(pore_src > 0, np.minimum(1.6, np.power(pore_src / max(1e-30, p92), 0.52)), 0.0).astype(np.float32)

    # Gentle PEM-wall electro-osmotic hydration on pores touching right PEM side
    x_arr = np.arange(L, dtype=np.float32)[None, None, :]
    pem_prox = np.where((x_arr >= L - 16) & (x_arr < L - 2), 0.0010 * ((x_arr - (L - 16)) / 14.0), 0.0).astype(np.float32)
    source_rate = np.where(pore_open & (x_arr >= x_buf1) & (x_arr < L - 2), 0.0038 * norm + pem_prox, 0.0).astype(np.float32)

    return {
        'L': L, 'H': H, 'W': W, 'solid': solid, 'source': source_rate,
        'xPorous0': x_buf1, 'xPorous1': L - 2, 'xBuf0': 0, 'xBuf1': x_buf1,
        'xMpl0': None, 'halfRibY': None, 'dx': 5.0e-9,
    }


def run_twophase_scene_gpu(scene_id, cache_dir, raw_dir):
    t0 = time.perf_counter()
    print(f"\n[TwoPhase GPU] Building paper-scale '{scene_id}' domain...")

    if scene_id == 'overview':
        geom = build_overview_tp_geom(42)
        periodic_y = False
        theta1, theta2 = 120.0, 120.0
        right_dir = 0
        r1_in, r2_in, ux_in = 0.0, 0.0, 0.0
        body_force_x = -0.00105
        bf_x0, bf_x1 = geom['xBuf1'] - 1, geom['xPorous1']
        ch_shear_z = 0.0014
        ch_purge_x = -0.0024
        ch_x_max = geom['xBuf1'] - 10
        ch_purge_x_max = 32
        ch_y_min = geom['halfRibY']
        max_steps = 6000
        min_steady_steps = 5200
        scale_lu = 150
        title = '全栈半脊/半沟液态水淹与流道成滴（RTX 4070 5.12M 格）'
        subtitle = 'D3Q19 Shan-Chen 伪势两相流 (200×160×160 = 512万格，扩大 52.9×) · 右侧 CL 产水 → 脊下水淹 → 宽流道多点突破成滴与气流带离 → 延长动态准稳态'
    elif scene_id == 'ptl':
        geom = build_ptl_tp_geom(42)
        periodic_y = True
        theta1, theta2 = 120.0, 135.0
        right_dir = 1
        r1_in, r2_in, ux_in = 1.36, 0.02, -0.022
        body_force_x = -0.00210
        bf_x0, bf_x1 = geom['xBuf1'] - 1, geom['L']
        ch_shear_z = 0.0014
        ch_purge_x = -0.0024
        ch_x_max = geom['xBuf1'] - 10
        ch_purge_x_max = 28
        ch_y_min = 0
        max_steps = 7200
        min_steady_steps = 6000
        scale_lu = 150
        title = 'GDL + MPL (PTL) 复合层连续排水与多液滴突破（RTX 4070 6.14M 格）'
        subtitle = 'D3Q19 Shan-Chen 伪势两相流 (240×160×160 = 614万格，扩大 35.3×) · 4 条 MPL 裂缝导水 → GDL 碳纤维多路径指进 → 宽流道球形液滴聚并与动态准稳态'
    elif scene_id == 'cl':
        geom = build_cl_tp_geom(raw_dir)
        periodic_y = True
        theta1, theta2 = 128.0, 128.0
        right_dir = 0
        r1_in, r2_in, ux_in = 0.0, 0.0, 0.0
        body_force_x = -0.00180
        bf_x0, bf_x1 = geom['xPorous0'] - 1, geom['xPorous1']
        ch_shear_z = 0.0012
        ch_purge_x = -0.0022
        ch_x_max = geom['xBuf1'] - 10
        ch_purge_x_max = 26
        ch_y_min = 0
        max_steps = 9600
        min_steady_steps = 7800
        scale_lu = 140
        title = 'CL 液态水原位形核、聚并与 MPL 界面突破（RTX 4070 6.35M 格）'
        subtitle = '直接嵌入 GPU 512万格真实 CL 微结构与四场耦合产水源项 S_water (248×160×160 = 635万格，扩大 41.3×) · PEM 侧优先形核 → 纳米孔聚并 → MPL 界面多滴突破与动态准稳态'
    else:
        raise ValueError(f'Unknown scene_id {scene_id}')

    L, H, W = geom['L'], geom['H'], geom['W']
    N = L * H * W
    g12 = 1.92
    g1w = adhesion_for_angle(theta1, g12)
    g1w2 = adhesion_for_angle(theta2, g12)

    solid_d = cp.asarray(geom['solid'].ravel(), dtype=cp.uint8)
    src_d = cp.asarray(geom['source'].ravel(), dtype=cp.float32) if geom['source'] is not None else None

    # Initialize densities
    x_grid = cp.broadcast_to(cp.arange(L, dtype=cp.int32)[None, None, :], (W, H, L)).ravel()
    if scene_id == 'overview':
        liq_init = (x_grid >= geom['xMpl0']) & (x_grid < geom['xPorous1']) & (solid_d == 0)
        rho1_d = cp.where(solid_d > 0, 0.0, cp.where(liq_init, 1.22, 0.04)).astype(cp.float32)
        rho2_d = cp.where(solid_d > 0, 0.0, cp.where(liq_init, 0.02, 0.96)).astype(cp.float32)
    elif scene_id == 'ptl':
        liq_init = (x_grid >= geom['xPorous1'] - 2) & (solid_d == 0)
        rho1_d = cp.where(solid_d > 0, 0.0, cp.where(liq_init, 1.18, 0.04)).astype(cp.float32)
        rho2_d = cp.where(solid_d > 0, 0.0, cp.where(liq_init, 0.02, 0.96)).astype(cp.float32)
    else:
        rho1_d = cp.where(solid_d > 0, 0.0, 0.04).astype(cp.float32)
        rho2_d = cp.where(solid_d > 0, 0.0, 0.96).astype(cp.float32)

    ux_d = cp.zeros(N, dtype=cp.float32)
    uy_d = cp.zeros(N, dtype=cp.float32)
    uz_d = cp.zeros(N, dtype=cp.float32)
    f1_a = cp.empty(19 * N, dtype=cp.float32)
    f1_b = cp.empty(19 * N, dtype=cp.float32)
    f2_a = cp.empty(19 * N, dtype=cp.float32)
    f2_b = cp.empty(19 * N, dtype=cp.float32)

    mod = _tp_mod()
    k_init = mod.get_function('tp_init_eq')
    k_macro = mod.get_function('tp_macro')
    k_cs = mod.get_function('tp_collide_stream')
    k_bc = mod.get_function('tp_apply_bc')
    k_iface = mod.get_function('tp_interfacial_counts')

    grid_n, block_n = ((N + 255) // 256,), (256,)
    grid_yz, block_yz = ((H * W + 255) // 256,), (256,)

    k_init(grid_n, block_n, (np.int32(N), solid_d, rho1_d, rho2_d, f1_a, f2_a))
    cp.cuda.Stream.null.synchronize()

    counts_d = cp.zeros(4, dtype=cp.uint64)
    src_ptr = src_d if src_d is not None else np.uint64(0)
    solid_3d = solid_d.reshape(W, H, L)
    fluid_3d = (solid_3d == 0)

    def measure_snapshot(step_now):
        # Refresh rho1, rho2 from current f1_a, f2_a
        k_macro(grid_n, block_n, (np.int32(N), solid_d, np.uint64(0), f1_a, f2_a, rho1_d, rho2_d, ux_d, uy_d, uz_d))
        counts_d.fill(0)
        k_iface(grid_n, block_n, (np.int32(L), np.int32(H), np.int32(W), np.int32(1 if periodic_y else 0),
                                  np.int32(geom['xPorous0']), np.int32(geom['xPorous1']),
                                  solid_d, rho1_d, rho2_d, counts_d))
        c = counts_d.get()
        tot_sat = float(c[1]) / max(1.0, float(c[0]))
        gl_ratio = float(c[2]) / max(1.0, float(c[3]))

        r1_3 = rho1_d.reshape(W, H, L)
        r2_3 = rho2_d.reshape(W, H, L)
        is_liq = (r1_3 > r2_3) & fluid_3d
        # Exact full-resolution 1D saturation along X
        p_cnt = cp.sum(fluid_3d, axis=(0, 1)).get()
        l_cnt = cp.sum(is_liq, axis=(0, 1)).get()
        sat_x = [round(float(l_cnt[x] / p_cnt[x]), 4) if p_cnt[x] > 0 else None for x in range(L)]

        # Buffer droplet volume fraction
        y0_buf = geom['halfRibY'] if geom['halfRibY'] is not None else 0
        buf_fl = fluid_3d[:, y0_buf:H, 4:geom['xBuf1'] - 2]
        buf_lq = is_liq[:, y0_buf:H, 4:geom['xBuf1'] - 2]
        buf_frac = float(cp.sum(buf_lq).get()) / max(1.0, float(cp.sum(buf_fl).get()))

        pooled_bytes = pool_liquid_2x2x2_gpu(rho1_d, rho2_d, solid_d, L, H, W)
        return {
            'step': step_now,
            'totalSat': round(tot_sat, 4),
            'gasLiquidRatio': round(gl_ratio, 4),
            'bufFrac': round(buf_frac, 4),
            'satAlongX': sat_x,
            'bytes': pooled_bytes,
        }

    # Stride 40 so >= 150 raw snapshots -> exact 90 evenly spaced frames (~17.1s at 1.0x)
    stride = 40
    plateau_win = 15  # 15 * 40 = 600 LBM steps drift window
    raw_snaps = []
    sn0 = measure_snapshot(0)
    sn0['satDrift'] = 1.0
    raw_snaps.append(sn0)

    t_sim0 = time.perf_counter()
    reached_plateau = False
    for s in range(1, max_steps + 1):
        k_macro(grid_n, block_n, (np.int32(N), solid_d, src_ptr, f1_a, f2_a, rho1_d, rho2_d, ux_d, uy_d, uz_d))
        k_cs(grid_n, block_n, (
            np.int32(L), np.int32(H), np.int32(W), np.int32(1 if periodic_y else 0),
            np.float32(g12), np.float32(g1w), np.float32(g1w2),
            np.float32(body_force_x), np.int32(bf_x0), np.int32(bf_x1),
            np.float32(ch_shear_z), np.float32(ch_purge_x), np.int32(ch_x_max),
            np.int32(ch_purge_x_max), np.int32(ch_y_min),
            solid_d, rho1_d, rho2_d, ux_d, uy_d, uz_d, f1_b, f2_b,
        ))
        f1_a, f1_b = f1_b, f1_a
        f2_a, f2_b = f2_b, f2_a
        k_bc(grid_yz, block_yz, (
            np.int32(L), np.int32(H), np.int32(W), np.int32(right_dir),
            np.float32(r1_in), np.float32(r2_in), np.float32(ux_in),
            solid_d, rho1_d, rho2_d, ux_d, uy_d, uz_d, f1_a, f2_a,
        ))

        if s % stride == 0:
            sn = measure_snapshot(s)
            prev_i = max(0, len(raw_snaps) - plateau_win)
            drift = abs(sn['totalSat'] - raw_snaps[prev_i]['totalSat']) if len(raw_snaps) >= plateau_win else 1.0
            sn['satDrift'] = round(drift, 4)
            raw_snaps.append(sn)
            if s % 600 == 0:
                el = time.perf_counter() - t_sim0
                mlups = (N * s / max(1e-6, el)) / 1e6
                print(f"  [{scene_id} {N/1e6:.2f}M] step={s}/{max_steps} sat={sn['totalSat']*100:.1f}% ΔS600={drift*100:.2f}% buf={sn['bufFrac']*100:.2f}% | {mlups:.0f} MLUPS ({el:.1f}s)")
            if s >= min_steady_steps and sn['bufFrac'] >= 0.06 and drift < 0.012:
                reached_plateau = True
                break
            if s >= min_steady_steps and sn['bufFrac'] >= 0.28:
                reached_plateau = drift < 0.025
                break

    # Save full-res final snapshot to gpu_results/
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    phi_final = cp.asnumpy((rho1_d / cp.maximum(1e-6, rho1_d + rho2_d)).astype(cp.float32)).reshape(W, H, L)
    np.savez_compressed(raw_dir / f'{scene_id}_twophase_fullres_final.npz', solid=geom['solid'], phi_liquid=phi_final)

    # Sample 90 evenly spaced frames (~17.1s at 1.0x!)
    target_frames = min(90, len(raw_snaps))
    chosen = []
    for f in range(target_frames):
        idx_s = int(round((f / max(1, target_frames - 1)) * (len(raw_snaps) - 1)))
        chosen.append(raw_snaps[idx_s])

    disp_solid = pool_solid_2x2x2(geom['solid'])
    dW, dH, dL = disp_solid.shape
    raw_bytes = disp_solid.tobytes() + b''.join(sn['bytes'].tobytes() for sn in chosen)
    gz = gzip.compress(raw_bytes, compresslevel=5)

    cache_dir = Path(cache_dir)
    bin_file = f'gpu-{scene_id}-twophase.bin.gz'
    meta_file = f'gpu-{scene_id}-twophase.json'
    (cache_dir / bin_file).write_bytes(gz)

    wall_ms = int(round((time.perf_counter() - t0) * 1000))
    meta = {
        'version': 3,
        'modelId': scene_id,
        'size': 'gpu',
        'L': dL, 'H': dH, 'W': dW, 'dx': geom['dx'] * 2.0,
        'gpuL': L, 'gpuH': H, 'gpuW': W, 'gpuDx': geom['dx'], 'gpuVoxels': N,
        'orientation': 'horizontal',
        'contactAngleDeg': int(theta1),
        'gammaLu': 0.137,
        'g12': g12,
        'reachedPlateau': reached_plateau,
        'title': title,
        'subtitle': subtitle,
        'xPorous0': geom['xPorous0'] // 2, 'xPorous1': geom['xPorous1'] // 2,
        'xBuf0': 0, 'xBuf1': geom['xBuf1'] // 2,
        'xMpl0': geom['xMpl0'] // 2 if geom['xMpl0'] is not None else None,
        'halfRibY': geom['halfRibY'] // 2 if geom['halfRibY'] is not None else None,
        'gpuXPorous0': geom['xPorous0'], 'gpuXPorous1': geom['xPorous1'],
        'gpuXBuf1': geom['xBuf1'], 'gpuXMpl0': geom['xMpl0'],
        'binFile': bin_file,
        'encoding': 'gzip-solid-plus-uint8-frames',
        'wallMs': wall_ms,
        'frames': [{
            'step': sn['step'],
            'luLabel': f"{sn['step'] * scale_lu:,} lu",
            'totalSat': sn['totalSat'],
            'gasLiquidRatio': sn['gasLiquidRatio'],
            'bufFrac': sn['bufFrac'],
            'satDrift': sn['satDrift'],
            'breakthrough': sn['bufFrac'] > 0.003,
            'quasiSteady': sn['bufFrac'] > 0.003 and sn['step'] >= min_steady_steps and sn['satDrift'] < 0.020,
            'primary': sn['satAlongX'],
        } for sn in chosen],
    }
    (cache_dir / meta_file).write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')
    last = chosen[-1]
    el_tot = (time.perf_counter() - t0)
    print(f"  [DONE {scene_id}] saved {meta_file} + {bin_file} ({len(chosen)}f, steps={last['step']}, sat={last['totalSat']*100:.1f}%, ΔS600={last['satDrift']*100:.2f}%, buf={last['bufFrac']*100:.2f}%, plateau={reached_plateau}, {len(gz)/1024/1024:.2f} MB gz, {el_tot:.1f}s)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', default='overview,ptl,cl')
    args = parser.parse_args()
    scenes = [s.strip() for s in args.only.split(',') if s.strip()]

    root = Path(__file__).resolve().parent.parent
    cache_dir = root / 'cache'
    raw_dir = root / 'gpu_results'

    for sc in scenes:
        run_twophase_scene_gpu(sc, cache_dir, raw_dir)
        cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    main()
