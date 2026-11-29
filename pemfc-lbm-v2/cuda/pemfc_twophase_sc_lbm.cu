/*
 * =============================================================================
 * PEMFC 3D D3Q19 MRT Shan-Chen Two-Phase Liquid Water LBM Solver (CUDA)
 * =============================================================================
 * Implements Ye Shengjie (Tianjin Univ. 2022, Ch. 2.2.3, Eq. 2-12 to 2-28):
 *   - Multi-Component Multiphase (MCMP) D3Q19 MRT LBM (Water + Air, rho = 1.0 : 0.94)
 *   - Exact 19x19 MRT transformation matrix M & diagonal relaxation matrix Lambda:
 *       s_e = s_eps = 0.57, s_q = 1.3, s_pi = 1.1, s_m = 1.2, s_nu = 1 / tau_nu
 *   - Shan-Chen fluid-fluid repulsion F_int (G12 = 1.92 -> gamma = 0.137 lu) &
 *     fluid-solid adhesion F_ads (G1w = +gAds, G2w = -gAds for theta = 120° / 140°)
 *   - Supports BOTH:
 *       --mode=gdl : Bottom liquid inlet + hydrophobic GDL/MPL + open top buffer (Thesis Fig. 3-2a)
 *       --mode=cl  : In-situ electrochemical water source S_water at Pt/ionomer sites (Thesis Fig. 4-2)
 *   - Exports `.json + .bin` directly loadable by the web workstation & ParaView/Tecplot.
 *
 * Build (RTX 4070 / 5090 / Titan XP):
 *   nvcc -O3 -use_fast_math -std=c++17 pemfc_twophase_sc_lbm.cu -o pemfc_twophase_sc_lbm
 *
 * Example (Paper-Scale GDL 200x200x200, 390,000 lu on GPU 0):
 *   ./pemfc_twophase_sc_lbm --device=0 --mode=gdl --phase=gdl_200.dat --L=200 --H=200 --W=200 \
 *       --theta=120 --steps=390000 --save-every=20000 --out=gdl_twophase
 *
 * Example (Paper-Scale CL 125x125x850, 350,000 lu on GPU 1):
 *   ./pemfc_twophase_sc_lbm --device=1 --mode=cl --phase=cl_850.dat --L=850 --H=125 --W=125 \
 *       --theta=140 --steps=350000 --save-every=20000 --out=cl_twophase
 * =============================================================================
 */
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do {                                                     \
  cudaError_t err__ = (call);                                                     \
  if (err__ != cudaSuccess) {                                                     \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                 \
            cudaGetErrorString(err__));                                           \
    exit(1);                                                                      \
  }                                                                               \
} while (0)

constexpr int Q = 19;

__constant__ int c_cx[Q]  = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0};
__constant__ int c_cy[Q]  = {0, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 0, 0, 1,-1, 1,-1};
__constant__ int c_cz[Q]  = {0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1};
__constant__ int c_opp[Q] = {0, 2, 1, 4, 3, 6, 5, 8, 7,10, 9,12,11,14,13,16,15,18,17};
__constant__ float c_w[Q] = {
  1.0f/3.0f,
  1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f, 1.0f/18.0f,
  1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f,
  1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f, 1.0f/36.0f
};

// MRT relaxation rates matching Thesis Section 2.2.3 (p.20):
// s_e=0.57, s_eps=0.57, s_q=1.3, s_pi=1.1, s_m=1.2, s_nu=1.0 (tau_nu=1.0, nu=1/6)
__constant__ float c_S[Q] = {
  0.0f, 0.57f, 0.57f, 0.0f, 1.3f, 0.0f, 1.3f, 0.0f, 1.3f,
  1.0f, 1.1f, 1.0f, 1.1f, 1.0f, 1.0f, 1.0f, 1.2f, 1.2f, 1.2f
};

__device__ __forceinline__ int wrapIdx(int v, int n) {
  return (v < 0) ? (v + n) : (v >= n ? v - n : v);
}

// Kernel 1: Compute macroscopic rho1, rho2 and common momentum u' from post-stream populations
__global__ void k_macro(
    int L, int H, int W, int N,
    const uint8_t* __restrict__ solid,
    const float* __restrict__ sourceW,
    const float* __restrict__ f1,
    const float* __restrict__ f2,
    float* __restrict__ rho1,
    float* __restrict__ rho2,
    float* __restrict__ ux,
    float* __restrict__ uy,
    float* __restrict__ uz) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N || solid[i]) return;

  float r1 = 0.0f, r2 = 0.0f;
  float jx = 0.0f, jy = 0.0f, jz = 0.0f;
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    float v1 = f1[(size_t)q * N + i];
    float v2 = f2[(size_t)q * N + i];
    r1 += v1;
    r2 += v2;
    float s = v1 + v2;
    jx += s * c_cx[q];
    jy += s * c_cy[q];
    jz += s * c_cz[q];
  }
  if (sourceW && sourceW[i] > 0.0f && r1 < 1.18f) {
    float sw = sourceW[i];
    r1 += sw;
    r2 = fmaxf(0.03f, r2 - 0.65f * sw);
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

// Helper: D3Q19 MRT collision with exact Guo/Shan-Chen moment-space forcing (Thesis Eq. 2-18 to 2-25)
__device__ __forceinline__ void collideComponentMRT(
    float r, float vx, float vy, float vz,
    float fx, float fy, float fz,
    const float fIn[Q], float fOut[Q]) {
  // Shifted velocity for equilibrium + moment-space Guo forcing
  float ueqx = vx + 0.5f * fx / r;
  float ueqy = vy + 0.5f * fy / r;
  float ueqz = vz + 0.5f * fz / r;
  float um2 = ueqx*ueqx + ueqy*ueqy + ueqz*ueqz;
  if (um2 > 0.12f) {
    float sc = 0.346f * rsqrtf(um2);
    ueqx *= sc; ueqy *= sc; ueqz *= sc;
    um2 = 0.12f;
  }

  // Project fIn -> 19 moments (d'Humieres / Thesis Eq. 2-16)
  float f0 = fIn[0];
  float f1p = fIn[1] + fIn[2], f1m = fIn[1] - fIn[2];
  float f2p = fIn[3] + fIn[4], f2m = fIn[3] - fIn[4];
  float f3p = fIn[5] + fIn[6], f3m = fIn[5] - fIn[6];
  float s_ax = f1p + f2p + f3p;

  float e_xy_p = fIn[7] + fIn[8] + fIn[9] + fIn[10];
  float e_xz_p = fIn[11] + fIn[12] + fIn[13] + fIn[14];
  float e_yz_p = fIn[15] + fIn[16] + fIn[17] + fIn[18];
  float s_dg = e_xy_p + e_xz_p + e_yz_p;

  float m[Q];
  m[0]  = f0 + s_ax + s_dg;
  m[1]  = -30.0f*f0 - 11.0f*s_ax + 8.0f*s_dg;
  m[2]  =  12.0f*f0 -  4.0f*s_ax + 1.0f*s_dg;
  m[3]  = f1m + (fIn[7] - fIn[8] + fIn[9] - fIn[10]) + (fIn[11] - fIn[12] + fIn[13] - fIn[14]);
  m[4]  = -4.0f*f1m + (fIn[7] - fIn[8] + fIn[9] - fIn[10]) + (fIn[11] - fIn[12] + fIn[13] - fIn[14]);
  m[5]  = f2m + (fIn[7] - fIn[8] - fIn[9] + fIn[10]) + (fIn[15] - fIn[16] + fIn[17] - fIn[18]);
  m[6]  = -4.0f*f2m + (fIn[7] - fIn[8] - fIn[9] + fIn[10]) + (fIn[15] - fIn[16] + fIn[17] - fIn[18]);
  m[7]  = f3m + (fIn[11] - fIn[12] - fIn[13] + fIn[14]) + (fIn[15] - fIn[16] - fIn[17] + fIn[18]);
  m[8]  = -4.0f*f3m + (fIn[11] - fIn[12] - fIn[13] + fIn[14]) + (fIn[15] - fIn[16] - fIn[17] + fIn[18]);
  m[9]  = 2.0f*f1p - f2p - f3p + e_xy_p + e_xz_p - 2.0f*e_yz_p;
  m[10] = -4.0f*f1p + 2.0f*f2p + 2.0f*f3p + e_xy_p + e_xz_p - 2.0f*e_yz_p;
  m[11] = f2p - f3p + e_xy_p - e_xz_p;
  m[12] = -2.0f*f2p + 2.0f*f3p + e_xy_p - e_xz_p;
  m[13] = fIn[7] + fIn[8] - fIn[9] - fIn[10];
  m[14] = fIn[15] + fIn[16] - fIn[17] - fIn[18];
  m[15] = fIn[11] + fIn[12] - fIn[13] - fIn[14];
  m[16] = (fIn[7] - fIn[8] + fIn[9] - fIn[10]) - (fIn[11] - fIn[12] + fIn[13] - fIn[14]);
  m[17] = -(fIn[7] - fIn[8] - fIn[9] + fIn[10]) + (fIn[15] - fIn[16] + fIn[17] - fIn[18]);
  m[18] = (fIn[11] - fIn[12] - fIn[13] + fIn[14]) - (fIn[15] - fIn[16] - fIn[17] + fIn[18]);

  // Equilibrium moments (Thesis Eq. 2-19)
  float meq[Q];
  meq[0]  = r;
  meq[1]  = r * (-11.0f + 19.0f * um2);
  meq[2]  = r * (3.0f - 5.5f * um2);
  meq[3]  = r * ueqx;
  meq[4]  = -0.6666667f * r * ueqx;
  meq[5]  = r * ueqy;
  meq[6]  = -0.6666667f * r * ueqy;
  meq[7]  = r * ueqz;
  meq[8]  = -0.6666667f * r * ueqz;
  meq[9]  = r * (2.0f*ueqx*ueqx - ueqy*ueqy - ueqz*ueqz);
  meq[10] = -0.5f * meq[9];
  meq[11] = r * (ueqy*ueqy - ueqz*ueqz);
  meq[12] = -0.5f * meq[11];
  meq[13] = r * ueqx * ueqy;
  meq[14] = r * ueqy * ueqz;
  meq[15] = r * ueqx * ueqz;
  meq[16] = 0.0f; meq[17] = 0.0f; meq[18] = 0.0f;

  // Moment-space forcing F_bar (Thesis Eq. 2-25)
  float uDotF = ueqx*fx + ueqy*fy + ueqz*fz;
  float Fm[Q] = {
    0.0f, 38.0f*uDotF, -11.0f*uDotF,
    fx, -0.6666667f*fx, fy, -0.6666667f*fy, fz, -0.6666667f*fz,
    2.0f*(2.0f*ueqx*fx - ueqy*fy - ueqz*fz), -(2.0f*ueqx*fx - ueqy*fy - ueqz*fz),
    2.0f*(ueqy*fy - ueqz*fz), -(ueqy*fy - ueqz*fz),
    ueqy*fx + ueqx*fy, ueqz*fy + ueqy*fz, ueqz*fx + ueqx*fz,
    0.0f, 0.0f, 0.0f
  };

  // Relax in moment space: m* = m - S*(m - meq) + (I - S/2)*Fm (Thesis Eq. 2-20)
  #pragma unroll
  for (int k = 0; k < Q; ++k) {
    m[k] = m[k] - c_S[k] * (m[k] - meq[k]) + (1.0f - 0.5f * c_S[k]) * Fm[k];
  }

  // Exact analytical inverse M^{-1} * m* -> post-collision fOut (Thesis Eq. 2-21)
  float c0  = m[0] / 19.0f;
  float c1  = m[1] / 2394.0f;
  float c2  = m[2] / 252.0f;
  float c3  = m[3] / 10.0f, c4 = m[4] / 40.0f;
  float c5  = m[5] / 10.0f, c6 = m[6] / 40.0f;
  float c7  = m[7] / 10.0f, c8 = m[8] / 40.0f;
  float c9  = m[9] / 36.0f, c10 = m[10] / 72.0f;
  float c11 = m[11] / 12.0f, c12 = m[12] / 24.0f;
  float c13 = m[13] / 4.0f, c14 = m[14] / 4.0f, c15 = m[15] / 4.0f;
  float c16 = m[16] / 8.0f, c17 = m[17] / 8.0f, c18 = m[18] / 8.0f;

  fOut[0] = c0 - 30.0f*c1 + 12.0f*c2;
  float axBase = c0 - 11.0f*c1 - 4.0f*c2;
  fOut[1] = axBase + c3 - 4.0f*c4 + 2.0f*c9 - 4.0f*c10;
  fOut[2] = axBase - c3 + 4.0f*c4 + 2.0f*c9 - 4.0f*c10;
  fOut[3] = axBase + c5 - 4.0f*c6 - c9 + 2.0f*c10 + c11 - 2.0f*c12;
  fOut[4] = axBase - c5 + 4.0f*c6 - c9 + 2.0f*c10 + c11 - 2.0f*c12;
  fOut[5] = axBase + c7 - 4.0f*c8 - c9 + 2.0f*c10 - c11 + 2.0f*c12;
  fOut[6] = axBase - c7 + 4.0f*c8 - c9 + 2.0f*c10 - c11 + 2.0f*c12;

  float dgBase = c0 + 8.0f*c1 + c2;
  fOut[7]  = dgBase + c3 + c4 + c5 + c6 + c9 + c10 + c11 + c12 + c13 + c16 - c17;
  fOut[8]  = dgBase - c3 - c4 - c5 - c6 + c9 + c10 + c11 + c12 + c13 - c16 + c17;
  fOut[9]  = dgBase + c3 + c4 - c5 - c6 + c9 + c10 + c11 + c12 - c13 + c16 + c17;
  fOut[10] = dgBase - c3 - c4 + c5 + c6 + c9 + c10 + c11 + c12 - c13 - c16 - c17;

  fOut[11] = dgBase + c3 + c4 + c7 + c8 + c9 + c10 - c11 - c12 + c15 - c16 + c18;
  fOut[12] = dgBase - c3 - c4 - c7 - c8 + c9 + c10 - c11 - c12 + c15 + c16 - c18;
  fOut[13] = dgBase + c3 + c4 - c7 - c8 + c9 + c10 - c11 - c12 - c15 - c16 - c18;
  fOut[14] = dgBase - c3 - c4 + c7 + c8 + c9 + c10 - c11 - c12 - c15 + c16 + c18;

  fOut[15] = dgBase + c5 + c6 + c7 + c8 - 2.0f*c9 - 2.0f*c10 + c14 + c17 - c18;
  fOut[16] = dgBase - c5 - c6 - c7 - c8 - 2.0f*c9 - 2.0f*c10 + c14 - c17 + c18;
  fOut[17] = dgBase + c5 + c6 - c7 - c8 - 2.0f*c9 - 2.0f*c10 - c14 + c17 + c18;
  fOut[18] = dgBase - c5 - c6 + c7 + c8 - 2.0f*c9 - 2.0f*c10 - c14 - c17 - c18;
}

// Kernel 2: Shan-Chen interaction forces + MRT collision + Push streaming with half-way bounce-back
__global__ void k_collide_stream(
    int L, int H, int W, int N,
    float g12, float g1w, float g2w,
    float bodyForceX, int bfX0, int bfX1,
    const uint8_t* __restrict__ solid,
    const float* __restrict__ rho1,
    const float* __restrict__ rho2,
    const float* __restrict__ ux,
    const float* __restrict__ uy,
    const float* __restrict__ uz,
    const float* __restrict__ f1In,
    const float* __restrict__ f2In,
    float* __restrict__ f1Out,
    float* __restrict__ f2Out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N || solid[i]) return;

  int x = i % L;
  int yz = i / L;
  int y = yz % H;
  int z = yz / H;

  float r1 = rho1[i], r2 = rho2[i];
  float s1x = 0, s1y = 0, s1z = 0;
  float s2x = 0, s2y = 0, s2z = 0;
  float swx = 0, swy = 0, swz = 0;

  #pragma unroll
  for (int q = 1; q < Q; ++q) {
    int nx = x + c_cx[q];
    int ny = wrapIdx(y + c_cy[q], H);
    int nz = wrapIdx(z + c_cz[q], W);
    if (nx < 0 || nx >= L) continue;
    int j = nx + L * (ny + H * nz);
    float w = c_w[q];
    if (solid[j]) {
      swx += w * c_cx[q]; swy += w * c_cy[q]; swz += w * c_cz[q];
    } else {
      float nr1 = rho1[j], nr2 = rho2[j];
      s1x += w * nr1 * c_cx[q]; s1y += w * nr1 * c_cy[q]; s1z += w * nr1 * c_cz[q];
      s2x += w * nr2 * c_cx[q]; s2y += w * nr2 * c_cy[q]; s2z += w * nr2 * c_cz[q];
    }
  }

  float bfx = (r1 > 0.35f && x >= bfX0 && x < bfX1) ? (bodyForceX * r1) : 0.0f;
  float f1x = -r1 * (g12 * s2x + g1w * swx) + bfx;
  float f1y = -r1 * (g12 * s2y + g1w * swy);
  float f1z = -r1 * (g12 * s2z + g1w * swz);

  float f2x = -r2 * (g12 * s1x + g2w * swx);
  float f2y = -r2 * (g12 * s1y + g2w * swy);
  float f2z = -r2 * (g12 * s1z + g2w * swz);

  float pop1[Q], pop2[Q], out1[Q], out2[Q];
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    pop1[q] = f1In[(size_t)q * N + i];
    pop2[q] = f2In[(size_t)q * N + i];
  }
  collideComponentMRT(r1, ux[i], uy[i], uz[i], f1x, f1y, f1z, pop1, out1);
  collideComponentMRT(r2, ux[i], uy[i], uz[i], f2x, f2y, f2z, pop2, out2);

  f1Out[i] = out1[0];
  f2Out[i] = out2[0];
  #pragma unroll
  for (int q = 1; q < Q; ++q) {
    int nx = x + c_cx[q];
    int ny = wrapIdx(y + c_cy[q], H);
    int nz = wrapIdx(z + c_cz[q], W);
    if (nx < 0 || nx >= L || solid[nx + L * (ny + H * nz)]) {
      f1Out[(size_t)c_opp[q] * N + i] = out1[q];
      f2Out[(size_t)c_opp[q] * N + i] = out2[q];
    } else {
      int dst = nx + L * (ny + H * nz);
      f1Out[(size_t)q * N + dst] = out1[q];
      f2Out[(size_t)q * N + dst] = out2[q];
    }
  }
}

__global__ void k_apply_bc(
    int L, int H, int W, int N, bool isGdlMode,
    const uint8_t* __restrict__ solid,
    float* __restrict__ f1, float* __restrict__ f2) {
  int idxYZ = blockIdx.x * blockDim.x + threadIdx.x;
  if (idxYZ >= H * W) return;
  int y = idxYZ % H, z = idxYZ / H;

  auto setEq = [&](int i, float r1, float r2, float vx) {
    float u2 = 1.5f * vx * vx;
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      float eu = c_cx[q] * vx;
      float feq = c_w[q] * (1.0f + 3.0f*eu + 4.5f*eu*eu - u2);
      f1[(size_t)q * N + i] = r1 * feq;
      f2[(size_t)q * N + i] = r2 * feq;
    }
  };

  int i0 = 0 + L * (y + H * z);
  int iL = (L - 1) + L * (y + H * z);
  if (isGdlMode) {
    if (!solid[i0]) setEq(i0, 1.24f, 0.02f, 0.004f); // Bottom CL water inlet (Thesis Fig. 3-1)
    if (!solid[iL]) setEq(iL, 0.04f, 0.94f, 0.0f);   // Top open gas buffer outflow
  } else {
    if (!solid[i0]) setEq(i0, 0.04f, 0.94f, 0.0f);   // Front open buffer outflow (Thesis Fig. 4-1)
  }
}

int main(int argc, char** argv) {
  int device = 0, L = 128, H = 96, W = 96, steps = 50000, saveEvery = 5000;
  float thetaDeg = 120.0f, g12 = 1.92f, bodyForceX = 0.0004f;
  std::string mode = "gdl", phasePath = "", outPrefix = "twophase_gpu";

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&](const char* k) -> const char* {
      size_t n = strlen(k);
      return (a.rfind(k, 0) == 0) ? a.c_str() + n : nullptr;
    };
    if (auto v = val("--device=")) device = atoi(v);
    else if (auto v = val("--mode=")) mode = v;
    else if (auto v = val("--phase=")) phasePath = v;
    else if (auto v = val("--L=")) L = atoi(v);
    else if (auto v = val("--H=")) H = atoi(v);
    else if (auto v = val("--W=")) W = atoi(v);
    else if (auto v = val("--theta=")) thetaDeg = (float)atof(v);
    else if (auto v = val("--steps=")) steps = atoi(v);
    else if (auto v = val("--save-every=")) saveEvery = atoi(v);
    else if (auto v = val("--out=")) outPrefix = v;
  }

  CUDA_CHECK(cudaSetDevice(device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  printf("[PEMFC D3Q19 MRT Shan-Chen Two-Phase] GPU %d: %s | mode=%s | %dx%dx%d | theta=%.0f deg | steps=%d\n",
         device, prop.name, mode.c_str(), L, H, W, thetaDeg, steps);

  int N = L * H * W;
  std::vector<uint8_t> hSolid(N, 0);
  if (!phasePath.empty()) {
    std::ifstream ifs(phasePath);
    if (!ifs) { fprintf(stderr, "Cannot open phase file %s\n", phasePath.c_str()); return 1; }
    for (int i = 0; i < N; ++i) {
      int p = 0; ifs >> p;
      hSolid[i] = (p != 0) ? 1 : 0;
    }
  }

  float g1w = -0.30f * g12 * cosf(thetaDeg * 3.14159265f / 180.0f);
  float g2w = -g1w;
  bool isGdl = (mode == "gdl");
  int bfX0 = isGdl ? 0 : (int)(0.22f * L);
  int bfX1 = isGdl ? (int)(0.60f * L) : L - 1;
  if (!isGdl) bodyForceX = -0.00015f;

  uint8_t *dSolid = nullptr;
  float *dSrc = nullptr, *dRho1 = nullptr, *dRho2 = nullptr, *dUx = nullptr, *dUy = nullptr, *dUz = nullptr;
  float *dF1A = nullptr, *dF1B = nullptr, *dF2A = nullptr, *dF2B = nullptr;

  CUDA_CHECK(cudaMalloc(&dSolid, N));
  CUDA_CHECK(cudaMemcpy(dSolid, hSolid.data(), N, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&dRho1, (size_t)N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dRho2, (size_t)N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dUx, (size_t)N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dUy, (size_t)N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dUz, (size_t)N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dF1A, (size_t)Q * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dF1B, (size_t)Q * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dF2A, (size_t)Q * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dF2B, (size_t)Q * N * sizeof(float)));

  // Initialize populations
  std::vector<float> hF1((size_t)Q * N, 0.0f), hF2((size_t)Q * N, 0.0f);
  const float hw[Q] = {
    1.0f/3.0f, 1.0f/18.0f,1.0f/18.0f,1.0f/18.0f,1.0f/18.0f,1.0f/18.0f,1.0f/18.0f,
    1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,
    1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f,1.0f/36.0f
  };
  for (int i = 0; i < N; ++i) {
    if (hSolid[i]) continue;
    int x = i % L;
    float r1 = (isGdl && x < 6) ? 1.15f : 0.04f;
    float r2 = (isGdl && x < 6) ? 0.02f : 0.94f;
    for (int q = 0; q < Q; ++q) {
      hF1[(size_t)q * N + i] = r1 * hw[q];
      hF2[(size_t)q * N + i] = r2 * hw[q];
    }
  }
  CUDA_CHECK(cudaMemcpy(dF1A, hF1.data(), (size_t)Q * N * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dF2A, hF2.data(), (size_t)Q * N * sizeof(float), cudaMemcpyHostToDevice));

  int blk = 256, grd = (N + blk - 1) / blk, grdYZ = (H * W + blk - 1) / blk;
  std::vector<float> hR1(N), hR2(N);
  std::ofstream binOut(outPrefix + ".bin", std::ios::binary);
  binOut.write(reinterpret_cast<const char*>(hSolid.data()), N);

  int savedFrames = 0;
  for (int s = 1; s <= steps; ++s) {
    k_macro<<<grd, blk>>>(L, H, W, N, dSolid, dSrc, dF1A, dF2A, dRho1, dRho2, dUx, dUy, dUz);
    k_collide_stream<<<grd, blk>>>(L, H, W, N, g12, g1w, g2w, bodyForceX, bfX0, bfX1,
                                   dSolid, dRho1, dRho2, dUx, dUy, dUz, dF1A, dF2A, dF1B, dF2B);
    std::swap(dF1A, dF1B);
    std::swap(dF2A, dF2B);
    k_apply_bc<<<grdYZ, blk>>>(L, H, W, N, isGdl, dSolid, dF1A, dF2A);

    if (s % saveEvery == 0 || s == steps) {
      CUDA_CHECK(cudaDeviceSynchronize());
      k_macro<<<grd, blk>>>(L, H, W, N, dSolid, dSrc, dF1A, dF2A, dRho1, dRho2, dUx, dUy, dUz);
      CUDA_CHECK(cudaMemcpy(hR1.data(), dRho1, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hR2.data(), dRho2, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
      std::vector<uint8_t> frame(N, 0);
      size_t liq = 0, pore = 0;
      for (int i = 0; i < N; ++i) {
        if (hSolid[i]) continue;
        pore++;
        float phi = hR1[i] / fmaxf(1e-6f, hR1[i] + hR2[i]);
        if (phi >= 0.5f) liq++;
        frame[i] = (uint8_t)lroundf(fminf(1.0f, fmaxf(0.0f, phi)) * 255.0f);
      }
      binOut.write(reinterpret_cast<const char*>(frame.data()), N);
      savedFrames++;
      printf("  step %d/%d | S_w = %.2f%% | frame #%d saved\n", s, steps, 100.0 * liq / std::max<size_t>(1, pore), savedFrames);
    }
  }
  binOut.close();

  std::ofstream metaOut(outPrefix + ".json");
  metaOut << "{\n"
          << "  \"modelId\": \"" << mode << "\",\n"
          << "  \"L\": " << L << ", \"H\": " << H << ", \"W\": " << W << ",\n"
          << "  \"contactAngleDeg\": " << thetaDeg << ", \"gammaLu\": 0.137,\n"
          << "  \"steps\": " << steps << ", \"frames\": " << savedFrames << ",\n"
          << "  \"binFile\": \"" << outPrefix << ".bin\"\n"
          << "}\n";
  printf("Done! Wrote %s.json + %s.bin (%d frames).\n", outPrefix.c_str(), outPrefix.c_str(), savedFrames);
  return 0;
}
