"""
RTX 4070 CUDA GPU Paper-Scale 3D Microstructure Reconstructor (5.1M - 8.2M voxels)
===================================================================================
Generates authentic paper-scale PEMFC discrete voxel geometries directly on GPU via CuPy
RawKernels, strictly matching the phase codes and statistical algorithms of pemfc-lbm-v2:
  - Overview (284 x 200 x 144 = 8.18M voxels, dx = 1.25 um, exact 20:3:1:1.5 ratio)
  - PTL      (230 x 168 x 168 = 6.49M voxels, dx = 1.00 um, 200um GDL + 30um cracked MPL)
  - CL       (200 x 160 x 160 = 5.12M voxels, dx = 5.00 nm, 4-phase C/Pt/Ionomer/Pore + 13-dir d_p)

Also produces 2x2x2 phase-preserving WebGL2 display proxies (with stage build `order`)
so Section 01 and Section 03 stay 60 FPS in browser while all physics run at full 5M-8.2M resolution.
"""
import math
import gzip
import json
import time
from pathlib import Path
import numpy as np
import cupy as cp

# Exact phase codes matching src/engine/phases.js
CL_PORE, CL_IONOMER, CL_CARBON, CL_PT, CL_BUFFER, CL_WALL = 0, 1, 2, 3, 4, 5
PTL_PORE, PTL_GDL_FIBER, PTL_MPL_SOLID = 0, 1, 2
OV_PORE, OV_RIB, OV_GDL_FIBER, OV_MPL_HOMOG, OV_CL_HOMOG, OV_PEM = 0, 1, 2, 3, 4, 5

# =============================================================================
# CUDA Kernels for Ultra-Fast 3D Fiber, Sphere, and 13-Direction Pore Sizing
# =============================================================================
_RECON_KERNEL_SRC = r'''
extern "C" {

__global__ void rasterize_cylinders(
    int L, int H, int W, int xStart, int xEnd, int nCyl, int fillCode, int orderBase,
    const float* __restrict__ p0x, const float* __restrict__ p0y, const float* __restrict__ p0z,
    const float* __restrict__ vx,  const float* __restrict__ vy,  const float* __restrict__ vz,
    const float* __restrict__ invLen2, float r2,
    unsigned char* __restrict__ phase,
    int* __restrict__ order) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int N = L * H * W;
  if (idx >= N) return;
  if (phase[idx] != 0) return;

  int x = idx % L;
  if (x < xStart || x >= xEnd) return;
  int yz = idx / L;
  int y = yz % H;
  int z = yz / H;

  float fx = x + 0.5f;
  float fy = y + 0.5f;
  float fz = z + 0.5f;

  for (int c = 0; c < nCyl; ++c) {
    float px = fx - p0x[c];
    float py = fy - p0y[c];
    float pz = fz - p0z[c];
    float t = (px * vx[c] + py * vy[c] + pz * vz[c]) * invLen2[c];
    if (t < 0.0f) t = 0.0f;
    else if (t > 1.0f) t = 1.0f;
    float rx = px - t * vx[c];
    float ry = py - t * vy[c];
    float rz = pz - t * vz[c];
    if (rx * rx + ry * ry + rz * rz <= r2) {
      phase[idx] = (unsigned char)fillCode;
      if (order) order[idx] = orderBase + c;
      return;
    }
  }
}

__global__ void rasterize_spheres_periodic_yz(
    int L, int H, int W, int xStart, int xEnd, int nSph, int fillCode, int orderBase,
    const float* __restrict__ cx, const float* __restrict__ cy, const float* __restrict__ cz,
    const float* __restrict__ rad2,
    unsigned char* __restrict__ phase,
    int* __restrict__ order) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int N = L * H * W;
  if (idx >= N) return;
  if (phase[idx] != 0) return;

  int x = idx % L;
  if (x < xStart || x >= xEnd) return;
  int yz = idx / L;
  int y = yz % H;
  int z = yz / H;

  float fx = x + 0.5f;
  float fy = y + 0.5f;
  float fz = z + 0.5f;
  float fH = (float)H;
  float fW = (float)W;

  for (int s = 0; s < nSph; ++s) {
    float dx = fx - cx[s];
    if (dx * dx > rad2[s]) continue;
    float dy = fabsf(fy - cy[s]);
    if (dy > 0.5f * fH) dy = fH - dy;
    float d2 = dx * dx + dy * dy;
    if (d2 > rad2[s]) continue;
    float dz = fabsf(fz - cz[s]);
    if (dz > 0.5f * fW) dz = fW - dz;
    if (d2 + dz * dz <= rad2[s]) {
      phase[idx] = (unsigned char)fillCode;
      if (order) order[idx] = orderBase + s;
      return;
    }
  }
}

__global__ void cl_pore_size_13dir(
    int L, int H, int W, int x0, int x1, int maxRay,
    const unsigned char* __restrict__ phase,
    float* __restrict__ poreSize) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int N = L * H * W;
  if (idx >= N) return;
  if (phase[idx] != 0) {
    poreSize[idx] = 0.0f;
    return;
  }
  int x = idx % L;
  if (x < x0 || x >= x1) {
    poreSize[idx] = 0.0f;
    return;
  }
  int yz = idx / L;
  int y = yz % H;
  int z = yz / H;

  const int dx13[13] = {1, 0, 0,  1,  1, 1,  1, 0,  0, 1,  1,  1, -1};
  const int dy13[13] = {0, 1, 0,  1, -1, 0,  0, 1,  1, 1, -1,  1,  1};
  const int dz13[13] = {0, 0, 1,  0,  0, 1, -1, 1, -1, 1,  1, -1,  1};

  float total = 0.0f;
  for (int d = 0; d < 13; ++d) {
    int ox = dx13[d], oy = dy13[d], oz = dz13[d];
    int len = 1;
    for (int s = 1; s < maxRay; ++s) {
      int nx = x + ox * s;
      if (nx < x0 || nx >= x1) break;
      int ny = (y + oy * s) % H; if (ny < 0) ny += H;
      int nz = (z + oz * s) % W; if (nz < 0) nz += W;
      if (phase[nx + L * (ny + H * nz)] != 0) break;
      len += 1;
    }
    for (int s = 1; s < maxRay; ++s) {
      int nx = x - ox * s;
      if (nx < x0 || nx >= x1) break;
      int ny = (y - oy * s) % H; if (ny < 0) ny += H;
      int nz = (z - oz * s) % W; if (nz < 0) nz += W;
      if (phase[nx + L * (ny + H * nz)] != 0) break;
      len += 1;
    }
    total += (float)len;
  }
  poreSize[idx] = total / 13.0f;
}

__global__ void cl_find_carbon_neighbors(
    int L, int H, int W, int x0, int x1,
    const unsigned char* __restrict__ phase,
    unsigned char* __restrict__ maskOut) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int N = L * H * W;
  if (idx >= N) return;
  if (phase[idx] != 0) { maskOut[idx] = 0; return; }
  int x = idx % L;
  if (x < x0 || x >= x1) { maskOut[idx] = 0; return; }
  int yz = idx / L;
  int y = yz % H;
  int z = yz / H;
  const int ex[6] = {1,-1,0,0,0,0};
  const int ey[6] = {0,0,1,-1,0,0};
  const int ez[6] = {0,0,0,0,1,-1};
  for (int k = 0; k < 6; ++k) {
    int nx = x + ex[k];
    if (nx < x0 || nx >= x1) continue;
    int ny = (y + ey[k] + H) % H;
    int nz = (z + ez[k] + W) % W;
    if (phase[nx + L * (ny + H * nz)] == 2) {
      maskOut[idx] = 1;
      return;
    }
  }
  maskOut[idx] = 0;
}

__global__ void cl_ionomer_grow_step(
    int L, int H, int W, int x0, int x1, unsigned int seed,
    const unsigned char* __restrict__ phaseIn,
    unsigned char* __restrict__ phaseOut,
    int* __restrict__ order,
    int orderVal,
    int* __restrict__ addedCount) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int N = L * H * W;
  if (idx >= N) return;
  unsigned char p = phaseIn[idx];
  phaseOut[idx] = p;
  if (p != 0) return;
  int x = idx % L;
  if (x < x0 || x >= x1) return;
  int yz = idx / L;
  int y = yz % H;
  int z = yz / H;

  const int ex[6] = {1,-1,0,0,0,0};
  const int ey[6] = {0,0,1,-1,0,0};
  const int ez[6] = {0,0,0,0,1,-1};
  int bestTier = 0;
  for (int k = 0; k < 6; ++k) {
    int nx = x + ex[k];
    if (nx < x0 || nx >= x1) continue;
    int ny = (y + ey[k] + H) % H;
    int nz = (z + ez[k] + W) % W;
    unsigned char np = phaseIn[nx + L * (ny + H * nz)];
    if (np == 3 && bestTier < 3) bestTier = 3;       // Pt-adjacent (highest priority)
    else if (np == 2 && bestTier < 2) bestTier = 2;  // Carbon-adjacent
    else if (np == 1 && bestTier < 1) bestTier = 1;  // Existing ionomer-adjacent
  }
  if (bestTier == 0) return;

  // Deterministic per-voxel PCG hash -> [0, 1)
  unsigned int h = (unsigned int)idx * 747796405u + seed * 2891336453u + 1u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  h = (h >> 22u) ^ h;
  float u = (float)(h & 0x00FFFFFFu) / 16777216.0f;

  // Matches ionomer.c priority ratio: Pt (4x) > Carbon (2x) > Ionomer (1x)
  float prob = (bestTier == 3) ? 0.32f : (bestTier == 2 ? 0.16f : 0.08f);
  if (u < prob) {
    phaseOut[idx] = 1;
    if (order) order[idx] = orderVal;
    atomicAdd(addedCount, 1);
  }
}

}
'''

_MOD = None


def _get_mod():
    global _MOD
    if _MOD is None:
        _MOD = cp.RawModule(code=_RECON_KERNEL_SRC)
    return _MOD


def _clip_line_to_box(p0, d, bounds):
    t_min, t_max = -1e9, 1e9
    for a in range(3):
        o = p0[a]
        dv = d[a]
        lo, hi = bounds[a]
        if abs(dv) < 1e-8:
            if o < lo or o > hi:
                return None
        else:
            t1 = (lo - o) / dv
            t2 = (hi - o) / dv
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return None
    return t_min, t_max


def _fill_gdl_fibers_gpu(
    phase_d, order_d, L, H, W, x_start, x_end,
    fiber_diam_vox, target_porosity, fill_code, seed,
    y_min=0, y_max=None, order_base=1000,
):
    """Fill hydrophobic carbon fibers matching gdl(xin).c weighted +/-10/20/30 deg tilt on GPU."""
    if y_max is None:
        y_max = H
    rng = np.random.default_rng(seed)
    rad = 0.5 * fiber_diam_vox
    r2 = np.float32(rad * rad)
    vol = (x_end - x_start) * (y_max - y_min) * W
    target_solid = int(round((1.0 - target_porosity) * vol))

    kern = _get_mod().get_function('rasterize_cylinders')
    N = L * H * W
    grid = ((N + 255) // 256,)
    block = (256,)

    tilt_degs = np.array([10.0, 20.0, 30.0])
    tilt_probs = np.array([0.55, 0.35, 0.10])

    # Estimate voxels per fiber to pick optimal batch sizes
    span_yz = math.sqrt((y_max - y_min) * W)
    vox_per_fiber = max(50.0, math.pi * rad * rad * span_yz * 0.85)
    cur_solid = int(cp.sum(phase_d[:, y_min:y_max, x_start:x_end] == fill_code).get())
    cur_ord = order_base
    iters = 0

    while cur_solid < target_solid and iters < 60:
        iters += 1
        rem = target_solid - cur_solid
        est_needed = max(8, int(math.ceil(rem / vox_per_fiber * 0.85)))
        batch = min(220, est_needed)

        p0x_l, p0y_l, p0z_l = [], [], []
        vx_l, vy_l, vz_l, inv2_l = [], [], [], []
        bounds = [(float(x_start), float(x_end)), (float(y_min), float(y_max)), (0.0, float(W))]

        for _ in range(batch * 2):
            if len(p0x_l) >= batch:
                break
            cx = rng.uniform(x_start, x_end)
            cy = rng.uniform(y_min, y_max)
            cz = rng.uniform(0.0, W)
            yaw = rng.uniform(0.0, 2.0 * math.pi)
            deg = rng.choice(tilt_degs, p=tilt_probs)
            sign = 1.0 if rng.random() < 0.5 else -1.0
            tilt = math.radians(sign * deg)
            cos_t = math.cos(tilt)
            dx_d = math.sin(tilt)
            dy_d = cos_t * math.cos(yaw)
            dz_d = cos_t * math.sin(yaw)

            cl = _clip_line_to_box((cx, cy, cz), (dx_d, dy_d, dz_d), bounds)
            if cl is None:
                continue
            t0, t1 = cl
            if t1 - t0 < max(8.0, rad * 2.5):
                continue
            x0, y0, z0 = cx + t0 * dx_d, cy + t0 * dy_d, cz + t0 * dz_d
            x1, y1, z1 = cx + t1 * dx_d, cy + t1 * dy_d, cz + t1 * dz_d
            vx, vy, vz = x1 - x0, y1 - y0, z1 - z0
            l2 = vx * vx + vy * vy + vz * vz
            if l2 < 1e-6:
                continue
            p0x_l.append(x0); p0y_l.append(y0); p0z_l.append(z0)
            vx_l.append(vx); vy_l.append(vy); vz_l.append(vz)
            inv2_l.append(1.0 / l2)

        if not p0x_l:
            break
        n_c = len(p0x_l)
        kern(
            grid, block,
            (
                np.int32(L), np.int32(H), np.int32(W),
                np.int32(x_start), np.int32(x_end), np.int32(n_c),
                np.int32(fill_code), np.int32(cur_ord),
                cp.asarray(p0x_l, dtype=cp.float32),
                cp.asarray(p0y_l, dtype=cp.float32),
                cp.asarray(p0z_l, dtype=cp.float32),
                cp.asarray(vx_l, dtype=cp.float32),
                cp.asarray(vy_l, dtype=cp.float32),
                cp.asarray(vz_l, dtype=cp.float32),
                cp.asarray(inv2_l, dtype=cp.float32),
                r2,
                phase_d,
                order_d if order_d is not None else np.uint64(0),
            ),
        )
        cur_ord += n_c
        cur_solid = int(cp.sum(phase_d[:, y_min:y_max, x_start:x_end] == fill_code).get())

    return cur_solid, cur_ord


def downsample_phase_2x2x2(phase_np, priority_order, order_np=None):
    """
    Phase-preserving 2x2x2 integer coarsening for smooth 60 FPS WebGL2 Section 01 display.
    Uses majority vote with tie-breaking along `priority_order` (ensures thin layers/Pt stay crisp).
    """
    W, H, L = phase_np.shape
    assert W % 2 == 0 and H % 2 == 0 and L % 2 == 0
    blk = phase_np.reshape(W // 2, 2, H // 2, 2, L // 2, 2).transpose(0, 2, 4, 1, 3, 5).reshape(W // 2, H // 2, L // 2, 8)
    out = np.zeros((W // 2, H // 2, L // 2), dtype=np.uint8)
    best_cnt = np.zeros((W // 2, H // 2, L // 2), dtype=np.int16)

    for code, weight in priority_order:
        cnt = np.sum(blk == code, axis=-1, dtype=np.int16) * weight
        take = cnt > best_cnt
        out[take] = code
        best_cnt[take] = cnt[take]

    disp_order = None
    if order_np is not None:
        ob = order_np.reshape(W // 2, 2, H // 2, 2, L // 2, 2).transpose(0, 2, 4, 1, 3, 5).reshape(W // 2, H // 2, L // 2, 8)
        ob_pos = np.where(ob >= 0, ob, 1_000_000_000)
        mn = np.min(ob_pos, axis=-1)
        disp_order = np.where((out > 0) & (mn < 1_000_000_000), mn, -1).astype(np.int32)
        # Re-rank valid orders densely into 0..seq-1 for smooth Section 01 build scrubbing
        valid = disp_order >= 0
        if np.any(valid):
            vals = disp_order[valid]
            uniq_inv = np.argsort(np.argsort(vals, kind='mergesort')).astype(np.int32)
            disp_order[valid] = uniq_inv
    return out, disp_order


def save_gpu_structure_proxy(cache_dir, model_id, disp_phase, disp_order, meta):
    """Save compact 2x2x2 display structure proxy for instant browser Section 01 loading."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Pack [phase (N bytes) | order_u16 (2*N bytes)] -> gzip
    N = disp_phase.size
    ord_u16 = np.zeros(N, dtype=np.uint16)
    flat_ord = disp_order.ravel()
    max_ord = int(np.max(flat_ord)) if N > 0 else 1
    if max_ord > 0:
        valid = flat_ord >= 0
        ord_u16[valid] = np.clip(np.round(flat_ord[valid].astype(np.float64) / max_ord * 65534.0) + 1, 1, 65535).astype(np.uint16)
    raw = disp_phase.astype(np.uint8).tobytes() + ord_u16.tobytes()
    gz = gzip.compress(raw, compresslevel=6)
    bin_file = f'gpu-{model_id}-struct.bin.gz'
    meta_file = f'gpu-{model_id}-struct.json'
    (cache_dir / bin_file).write_bytes(gz)
    meta_out = dict(meta)
    meta_out['binFile'] = bin_file
    meta_out['orderScaleMax'] = max_ord
    meta_out['gzipBytes'] = len(gz)
    (cache_dir / meta_file).write_text(json.dumps(meta_out, ensure_ascii=False), encoding='utf-8')
    print(f"  [struct] saved {meta_file} + {bin_file} (GPU {meta['gpuL']}x{meta['gpuH']}x{meta['gpuW']}={meta['gpuVoxels']/1e6:.2f}M -> disp {meta['L']}x{meta['H']}x{meta['W']}, {len(gz)/1024:.0f} KB gz)")


# =============================================================================
# 1. OVERVIEW PAPER-SCALE (284 x 200 x 144 = 8.18M voxels, dx = 1.25 um)
#    Strict GDL(160=200um) : MPL(24=30um) : CL(8=10um) : PEM(12=15um) = 20:3:1:1.5
# =============================================================================
def reconstruct_overview_gpu(seed=42):
    t0 = time.perf_counter()
    L, H, W = 284, 200, 144
    dx = 1.25e-6
    LxPlate, LxGdl, LxMpl, LxCl, LxPem = 80, 160, 24, 8, 12
    xGdl0 = LxPlate
    xMpl0 = xGdl0 + LxGdl
    xCl0 = xMpl0 + LxMpl
    xPem0 = xCl0 + LxCl
    halfRibY = H // 2  # y < 100 = Rib, y >= 100 = Open Channel
    backWall = int(LxPlate * 0.35)

    phase_d = cp.zeros((W, H, L), dtype=cp.uint8)
    order_d = cp.full((W, H, L), -1, dtype=cp.int32)

    # Stage 1: Bipolar Plate (back collector wall + lower half rib)
    phase_d[:, :, :backWall] = OV_RIB
    phase_d[:, :halfRibY, :LxPlate] = OV_RIB
    order_d[phase_d == OV_RIB] = 100

    # Stage 2: Real 200 um GDL carbon fibers (fiber diam = 8 um / 1.25 um = 6.4 vox, porosity ~0.72)
    solid_cnt, next_ord = _fill_gdl_fibers_gpu(
        phase_d, order_d, L, H, W, xGdl0, xMpl0,
        fiber_diam_vox=6.4, target_porosity=0.72, fill_code=OV_GDL_FIBER,
        seed=seed + 101, order_base=1000,
    )
    gdl_por = 1.0 - solid_cnt / float(LxGdl * H * W)

    # Stage 3: Homogenized 30 um MPL
    phase_d[:, :, xMpl0:xCl0] = OV_MPL_HOMOG
    order_d[:, :, xMpl0:xCl0] = next_ord + 100

    # Stage 4: Homogenized 10 um CL
    phase_d[:, :, xCl0:xPem0] = OV_CL_HOMOG
    order_d[:, :, xCl0:xPem0] = next_ord + 200

    # Stage 5: Dense 15 um PEM
    phase_d[:, :, xPem0:L] = OV_PEM
    order_d[:, :, xPem0:L] = next_ord + 300

    phase_np = cp.asnumpy(phase_d)
    order_np = cp.asnumpy(order_d)

    disp_phase, disp_order = downsample_phase_2x2x2(
        phase_np,
        priority_order=[
            (OV_PORE, 10), (OV_GDL_FIBER, 12), (OV_RIB, 14),
            (OV_MPL_HOMOG, 14), (OV_CL_HOMOG, 16), (OV_PEM, 14),
        ],
        order_np=order_np,
    )
    dW, dH, dL = disp_phase.shape

    # Compute exact display stage ranges from disp_order
    def stage_range(code):
        m = (disp_phase == code) & (disp_order >= 0)
        if not np.any(m):
            return 0, -1
        return int(disp_order[m].min()), int(disp_order[m].max())

    s_plate = stage_range(OV_RIB)
    s_gdl = stage_range(OV_GDL_FIBER)
    s_mpl = stage_range(OV_MPL_HOMOG)
    s_cl = stage_range(OV_CL_HOMOG)
    s_pem = stage_range(OV_PEM)

    counts = {k: int(np.sum(phase_np == k)) for k in range(6)}
    N = L * H * W
    meta = {
        'modelId': 'overview',
        'size': 'gpu',
        'seed': seed,
        'L': dL, 'H': dH, 'W': dW, 'dx': dx * 2.0,
        'gpuL': L, 'gpuH': H, 'gpuW': W, 'gpuDx': dx, 'gpuVoxels': N,
        'zones': {
            'xGdl0': xGdl0 // 2, 'xMpl0': xMpl0 // 2, 'xCl0': xCl0 // 2,
            'xPem0': xPem0 // 2, 'halfRibY': halfRibY // 2,
        },
        'gpuZones': {
            'xGdl0': xGdl0, 'xMpl0': xMpl0, 'xCl0': xCl0,
            'xPem0': xPem0, 'halfRibY': halfRibY,
        },
        'porosity': round(gdl_por, 4),
        'fractions': {
            'pore': counts[0] / N, 'rib': counts[1] / N, 'gdlFiber': counts[2] / N,
            'mpl': counts[3] / N, 'cl': counts[4] / N, 'pem': counts[5] / N,
        },
        'stages': [
            {'name': 'empty', 'label': '空格点阵', 'start': 0, 'end': -1,
             'cap': f'GPU 论文级总览网格 {L}×{H}×{W}（{N/1e6:.2f}M 格，Δx = 1.25 μm），体积较演示版扩大 12.9×。'},
            {'name': 'plate', 'label': '双极板 (半脊/半沟)', 'start': s_plate[0], 'end': s_plate[1],
             'cap': '双极板脊紧压 GDL 下半区域（零通量），上半区域为开放气体流道（100 μm 深度）。'},
            {'name': 'gdl', 'label': 'GDL 碳纤维 (200 μm)', 'start': s_gdl[0], 'end': s_gdl[1],
             'cap': f'160 格厚（200 μm，Ø 6.4 格）高分辨圆柱碳纤维纸（孔隙率 {gdl_por*100:.1f}%）。'},
            {'name': 'mpl', 'label': 'MPL 均匀化层 (30 μm)', 'start': s_mpl[0], 'end': s_mpl[1],
             'cap': '24 格厚（30 μm）均匀化微孔层，保持 GDL:MPL = 20:3 真实厚度比。'},
            {'name': 'cl', 'label': 'CL 均匀化层 (10 μm)', 'start': s_cl[0], 'end': s_cl[1],
             'cap': '8 格厚（10 μm）高分辨催化反应层，耦合四场 Butler-Volmer 电化学源项。'},
            {'name': 'pem', 'label': 'PEM 质子膜 (15 μm)', 'start': s_pem[0], 'end': s_pem[1],
             'cap': '12 格厚（15 μm）致密 Nafion 质子交换膜，传导 H⁺ 并阻断氧气穿透。'},
        ],
    }
    print(f"  [recon] overview GPU {L}x{H}x{W} ({N/1e6:.2f}M vox, gdlPor={gdl_por*100:.1f}%) in {time.perf_counter()-t0:.2f}s")
    return phase_np, disp_phase, disp_order, meta


# =============================================================================
# 2. PTL PAPER-SCALE (230 x 168 x 168 = 6.49M voxels, dx = 1.0 um)
#    Exact 200 um GDL (200 vox, fiber Ø 8 um = 8 vox) + 30 um Cracked MPL (30 vox)
# =============================================================================
def reconstruct_ptl_gpu(seed=42):
    t0 = time.perf_counter()
    L, H, W = 230, 168, 168
    dx = 1.0e-6
    xMpl0 = 200
    mpl_span = L - xMpl0  # 30 vox
    N = L * H * W

    phase_d = cp.zeros((W, H, L), dtype=cp.uint8)
    order_d = cp.full((W, H, L), -1, dtype=cp.int32)

    # Stage 1: Dense hydrophobic MPL carbon-black agglomerates (x = 200..229)
    rng = np.random.default_rng(seed + 307)
    mpl_vol = mpl_span * H * W
    target_mpl_solid = int(round((1.0 - 0.48 + 0.05) * mpl_vol))
    kern_sph = _get_mod().get_function('rasterize_spheres_periodic_yz')
    grid = ((N + 255) // 256,)
    block = (256,)

    cur_mpl = 0
    ord_cur = 100
    for _ in range(35):
        if cur_mpl >= target_mpl_solid:
            break
        batch = 450
        cx = rng.uniform(xMpl0, L, batch).astype(np.float32)
        cy = rng.uniform(0, H, batch).astype(np.float32)
        cz = rng.uniform(0, W, batch).astype(np.float32)
        r = rng.uniform(2.6, 3.8, batch).astype(np.float32)
        kern_sph(
            grid, block,
            (
                np.int32(L), np.int32(H), np.int32(W),
                np.int32(xMpl0 - 1), np.int32(L), np.int32(batch),
                np.int32(PTL_MPL_SOLID), np.int32(ord_cur),
                cp.asarray(cx), cp.asarray(cy), cp.asarray(cz), cp.asarray(r * r),
                phase_d, order_d,
            ),
        )
        ord_cur += batch
        cur_mpl = int(cp.sum(phase_d[:, :, xMpl0:L] == PTL_MPL_SOLID).get())

    # Carve 4 authentic through-plane macro-cracks spanning CL -> GDL across 168x168 um cross-section
    yy, zz = cp.meshgrid(cp.arange(H, dtype=cp.float32), cp.arange(W, dtype=cp.float32), indexing='ij')
    yy = yy.T  # (W, H)
    zz = zz.T
    c1 = (cp.abs((yy - H * 0.30) * 0.85 - (zz - W * 0.35) * 0.52) <= 3.6 + 0.6 * cp.sin(zz * 0.11)) & (yy >= H * 0.12) & (yy <= H * 0.56) & (zz >= W * 0.10) & (zz <= W * 0.60)
    c2 = (cp.abs((yy - H * 0.70) * 0.45 + (zz - W * 0.34) * 0.89) <= 3.4) & (yy >= H * 0.48) & (yy <= H * 0.90) & (zz >= W * 0.12) & (zz <= W * 0.54)
    c3 = (cp.abs((yy - H * 0.44) * 0.78 + (zz - W * 0.74) * 0.62) <= 3.5 + 0.5 * cp.cos(yy * 0.10)) & (yy >= H * 0.18) & (yy <= H * 0.74) & (zz >= W * 0.52) & (zz <= W * 0.92)
    c4 = (cp.abs((yy - H * 0.78) * 0.90 - (zz - W * 0.72) * 0.44) <= 3.1) & (yy >= H * 0.62) & (yy <= H * 0.92) & (zz >= W * 0.55) & (zz <= W * 0.90)
    crack_mask = c1 | c2 | c3 | c4
    phase_d[:, :, xMpl0 - 1:L][crack_mask[:, :, None].repeat(mpl_span + 1, axis=2)] = PTL_PORE
    order_d[:, :, xMpl0 - 1:L][crack_mask[:, :, None].repeat(mpl_span + 1, axis=2)] = -1

    # Stage 2: Bonded hydrophobic GDL carbon fibers (fiber diam = 8.0 vox = 8 um, porosity ~0.72)
    gdl_solid, _ = _fill_gdl_fibers_gpu(
        phase_d, order_d, L, H, W, 0, xMpl0 + 2,
        fiber_diam_vox=8.0, target_porosity=0.72, fill_code=PTL_GDL_FIBER,
        seed=seed + 409, order_base=ord_cur + 500,
    )

    phase_np = cp.asnumpy(phase_d)
    order_np = cp.asnumpy(order_d)

    gdl_por = 1.0 - float(np.sum(phase_np[:, :, :xMpl0] != PTL_PORE)) / float(xMpl0 * H * W)
    mpl_por = 1.0 - float(np.sum(phase_np[:, :, xMpl0:] != PTL_PORE)) / float(mpl_span * H * W)
    tot_por = float(np.sum(phase_np == PTL_PORE)) / float(N)

    disp_phase, disp_order = downsample_phase_2x2x2(
        phase_np,
        priority_order=[(PTL_PORE, 10), (PTL_GDL_FIBER, 11), (PTL_MPL_SOLID, 12)],
        order_np=order_np,
    )
    dW, dH, dL = disp_phase.shape

    def stage_range(code):
        m = (disp_phase == code) & (disp_order >= 0)
        if not np.any(m):
            return 0, -1
        return int(disp_order[m].min()), int(disp_order[m].max())

    s_mpl = stage_range(PTL_MPL_SOLID)
    s_gdl = stage_range(PTL_GDL_FIBER)
    gdl_mid = (s_gdl[0] + s_gdl[1]) // 2

    meta = {
        'modelId': 'ptl',
        'size': 'gpu',
        'seed': seed,
        'L': dL, 'H': dH, 'W': dW, 'dx': dx * 2.0,
        'gpuL': L, 'gpuH': H, 'gpuW': W, 'gpuDx': dx, 'gpuVoxels': N,
        'zones': {'xGdl0': 0, 'xMpl0': xMpl0 // 2, 'xMpl1': dL},
        'gpuZones': {'xGdl0': 0, 'xMpl0': xMpl0, 'xMpl1': L},
        'porosity': round(tot_por, 4),
        'porosityGdl': round(gdl_por, 4),
        'porosityMpl': round(mpl_por, 4),
        'fractions': {
            'pore': tot_por,
            'gdlFiber': float(np.sum(phase_np == PTL_GDL_FIBER)) / N,
            'mplSolid': float(np.sum(phase_np == PTL_MPL_SOLID)) / N,
        },
        'stages': [
            {'name': 'empty', 'label': '空格点阵', 'start': 0, 'end': -1,
             'cap': f'GPU 论文级 PTL 网格 {L}×{H}×{W}（{N/1e6:.2f}M 格，原生 Δx = 1.0 μm），体积扩大 18.0×。'},
            {'name': 'mpl-matrix', 'label': 'MPL 碳黑与 4 微裂缝', 'start': s_mpl[0], 'end': s_mpl[1],
             'cap': f'右侧 30 μm 致密疏水 MPL（孔隙率 {mpl_por*100:.1f}%），含 4 条贯穿 CL→GDL 的导水微裂缝。'},
            {'name': 'gdl-skeleton', 'label': 'GDL 碳纤维骨架', 'start': s_gdl[0], 'end': gdl_mid,
             'cap': '左侧 200 μm 直径 8 μm（8 格）原生精度交错碳纤维主骨架（±10°/20°/30° 倾角）。'},
            {'name': 'gdl-densify', 'label': 'PTL 复合致密化', 'start': gdl_mid + 1, 'end': s_gdl[1],
             'cap': f'完成复合致密化（GDL 孔隙率 {gdl_por*100:.1f}%，复合总孔隙率 {tot_por*100:.1f}%）。'},
        ],
    }
    print(f"  [recon] ptl GPU {L}x{H}x{W} ({N/1e6:.2f}M vox, gdlPor={gdl_por*100:.1f}%, mplPor={mpl_por*100:.1f}%) in {time.perf_counter()-t0:.2f}s")
    return phase_np, disp_phase, disp_order, meta


# =============================================================================
# 3. CL PAPER-SCALE (200 x 160 x 160 = 5.12M voxels, dx = 5 nm -> 1.0 x 0.8 x 0.8 um)
#    Exact 4-phase (Carbon + Pt + Preferential Ionomer + Pore) + GPU 13-direction d_p
# =============================================================================
def reconstruct_cl_gpu(seed=42):
    t0 = time.perf_counter()
    L, H, W = 200, 160, 160
    dx = 5.0e-9
    x0, x1 = 4, L - 4  # 192 inner voxels = 960 nm
    N = L * H * W
    inner_cnt = (x1 - x0) * H * W

    # Commercial cathode CL formulation (38% porosity, 60 wt% Pt/C, I/C = 0.85 -> percolating ionomer kappa_eff ~ 0.56 S/m)
    porosity, ptc, ic = 0.38, 0.60, 0.85
    rho_c, rho_pt, rho_ion = 1800.0, 21450.0, 2000.0
    f_c = (1.0 - porosity) / (1.0 + (rho_c * ptc) / rho_pt + (rho_c * ic) / rho_ion)
    f_pt = (f_c * rho_c * ptc) / rho_pt
    f_ion = (f_c * rho_c * ic) / rho_ion

    target_c = int(round(f_c * inner_cnt))
    target_pt = max(64, int(round(f_pt * inner_cnt)))
    target_ion = int(round(f_ion * inner_cnt))

    phase_d = cp.zeros((W, H, L), dtype=cp.uint8)
    order_d = cp.full((W, H, L), -1, dtype=cp.int32)
    rng = np.random.default_rng(seed + 303)

    mod = _get_mod()
    kern_sph = mod.get_function('rasterize_spheres_periodic_yz')
    kern_pt_cand = mod.get_function('cl_find_carbon_neighbors')
    kern_ion = mod.get_function('cl_ionomer_grow_step')
    kern_dp = mod.get_function('cl_pore_size_13dir')
    grid = ((N + 255) // 256,)
    block = (256,)

    # Stage 1 & 2: Carbon sphere clusters (radius ~4.8 vox = 24 nm -> 48 nm diameter agglomerates)
    sph_r = 4.8
    vox_per_sph = (4.0 / 3.0) * math.pi * (sph_r ** 3) * 0.72
    cur_c = 0
    ord_cur = 100
    centers = []
    for step_i in range(45):
        if cur_c >= target_c:
            break
        rem = target_c - cur_c
        batch = min(480, max(20, int(math.ceil(rem / vox_per_sph * 0.85))))
        if len(centers) < 350 or step_i < 2:
            cx = rng.uniform(x0, x1, batch).astype(np.float32)
            cy = rng.uniform(0, H, batch).astype(np.float32)
            cz = rng.uniform(0, W, batch).astype(np.float32)
        else:
            # 75% overlapping cluster growth attached to existing spheres (ensures high percolation!)
            n_att = int(batch * 0.75)
            n_new = batch - n_att
            c_arr = np.array(centers, dtype=np.float32)
            picks = c_arr[rng.integers(0, len(c_arr), n_att)]
            theta = rng.uniform(0, 2 * math.pi, n_att)
            phi = np.arccos(rng.uniform(-1, 1, n_att))
            dist = sph_r * rng.uniform(1.35, 1.72, n_att)
            ax = np.clip(picks[:, 0] + dist * np.sin(phi) * np.cos(theta), x0 + 1.0, x1 - 1.0)
            ay = np.mod(picks[:, 1] + dist * np.sin(phi) * np.sin(theta), H)
            az = np.mod(picks[:, 2] + dist * np.cos(phi), W)
            cx = np.concatenate([ax, rng.uniform(x0, x1, n_new)]).astype(np.float32)
            cy = np.concatenate([ay, rng.uniform(0, H, n_new)]).astype(np.float32)
            cz = np.concatenate([az, rng.uniform(0, W, n_new)]).astype(np.float32)
        rad2 = np.full(batch, sph_r * sph_r, dtype=np.float32)
        kern_sph(
            grid, block,
            (
                np.int32(L), np.int32(H), np.int32(W),
                np.int32(x0), np.int32(x1), np.int32(batch),
                np.int32(CL_CARBON), np.int32(ord_cur),
                cp.asarray(cx), cp.asarray(cy), cp.asarray(cz), cp.asarray(rad2),
                phase_d, order_d,
            ),
        )
        for k in range(0, batch, 3):
            centers.append((float(cx[k]), float(cy[k]), float(cz[k])))
        ord_cur += batch
        cur_c = int(cp.sum(phase_d[:, :, x0:x1] == CL_CARBON).get())

    # Stage 3: Pt catalyst deposition strictly on Carbon-adjacent pore surfaces
    pt_cand_d = cp.zeros((W, H, L), dtype=cp.uint8)
    kern_pt_cand(grid, block, (np.int32(L), np.int32(H), np.int32(W), np.int32(x0), np.int32(x1), phase_d, pt_cand_d))
    pt_idx = cp.flatnonzero(pt_cand_d)
    n_cand = int(pt_idx.size)
    n_pt = min(target_pt, n_cand)
    perm = cp.asarray(rng.choice(n_cand, size=n_pt, replace=False))
    chosen_pt = pt_idx[perm]
    phase_d.ravel()[chosen_pt] = CL_PT
    ord_pt_base = ord_cur + 500
    order_d.ravel()[chosen_pt] = ord_pt_base

    # Stage 4: Preferential ionomer coating (Pt 4x > Carbon 2x > Ionomer 1x) on GPU
    phase_tmp = cp.empty_like(phase_d)
    added_d = cp.zeros(1, dtype=cp.int32)
    cur_ion = 0
    ord_ion_base = ord_pt_base + 500
    ion_step = 0
    while cur_ion < target_ion and ion_step < 80:
        ion_step += 1
        added_d.fill(0)
        kern_ion(
            grid, block,
            (
                np.int32(L), np.int32(H), np.int32(W),
                np.int32(x0), np.int32(x1), np.uint32(seed * 97 + ion_step * 131),
                phase_d, phase_tmp, order_d, np.int32(ord_ion_base + ion_step), added_d,
            ),
        )
        phase_d, phase_tmp = phase_tmp, phase_d
        added = int(added_d.get()[0])
        cur_ion += added
        if added == 0:
            break
    # Trim excess ionomer slightly if last batch overshot target
    if cur_ion > target_ion * 1.03:
        excess = cur_ion - target_ion
        last_ion = cp.flatnonzero(order_d == (ord_ion_base + ion_step))
        if last_ion.size > 0:
            drop_n = min(excess, int(last_ion.size))
            drop_idx = last_ion[:drop_n]
            phase_d.ravel()[drop_idx] = CL_PORE
            order_d.ravel()[drop_idx] = -1
            cur_ion -= drop_n

    # Stage 5: Buffer & Wall layers
    ord_bd = ord_ion_base + ion_step + 100
    phase_d[:, :, 1:x0] = CL_BUFFER
    phase_d[:, :, x1:L - 1] = CL_BUFFER
    order_d[:, :, 1:x0] = ord_bd
    order_d[:, :, x1:L - 1] = ord_bd
    phase_d[:, :, 0] = CL_WALL
    phase_d[:, :, L - 1] = CL_WALL
    order_d[:, :, 0] = ord_bd + 10
    order_d[:, :, L - 1] = ord_bd + 10

    # Stage 6: Exact 13-direction local pore diameter d_p on GPU (pore.c)
    pore_size_d = cp.zeros((W, H, L), dtype=cp.float32)
    kern_dp(grid, block, (np.int32(L), np.int32(H), np.int32(W), np.int32(x0), np.int32(x1), np.int32(64), phase_d, pore_size_d))
    inner_pores = (phase_d[:, :, x0:x1] == CL_PORE)
    avg_dp = float(cp.mean(pore_size_d[:, :, x0:x1][inner_pores]).get()) if int(cp.sum(inner_pores).get()) > 0 else 6.0
    pore_size_d[:, :, 1:x0] = avg_dp
    pore_size_d[:, :, x1:L - 1] = avg_dp

    phase_np = cp.asnumpy(phase_d)
    order_np = cp.asnumpy(order_d)
    pore_size_np = cp.asnumpy(pore_size_d)

    inner_ph = phase_np[:, :, x0:x1]
    cnts = [int(np.sum(inner_ph == k)) for k in range(4)]
    real_por = cnts[0] / float(inner_cnt)

    # Phase-preserving 2x2x2 proxy (boost Pt & wall slightly so Pt nanoparticles stay crisp in Section 01)
    disp_phase, disp_order = downsample_phase_2x2x2(
        phase_np,
        priority_order=[
            (CL_PORE, 10), (CL_IONOMER, 11), (CL_CARBON, 12),
            (CL_PT, 26), (CL_BUFFER, 12), (CL_WALL, 20),
        ],
        order_np=order_np,
    )
    dW, dH, dL = disp_phase.shape

    def stage_range(code):
        m = (disp_phase == code) & (disp_order >= 0)
        if not np.any(m):
            return 0, -1
        return int(disp_order[m].min()), int(disp_order[m].max())

    s_c = stage_range(CL_CARBON)
    c_split = (s_c[0] + s_c[1]) // 2
    s_pt = stage_range(CL_PT)
    s_ion = stage_range(CL_IONOMER)
    s_bd = stage_range(CL_WALL)

    meta = {
        'modelId': 'cl',
        'size': 'gpu',
        'seed': seed,
        'L': dL, 'H': dH, 'W': dW, 'dx': dx * 2.0,
        'x0': x0 // 2, 'x1': x1 // 2,
        'gpuL': L, 'gpuH': H, 'gpuW': W, 'gpuDx': dx, 'gpuVoxels': N,
        'gpuX0': x0, 'gpuX1': x1,
        'avgPoreVox': round(avg_dp, 2),
        'porosity': round(real_por, 4),
        'fractions': {
            'pore': cnts[0] / float(inner_cnt),
            'ionomer': cnts[1] / float(inner_cnt),
            'carbon': cnts[2] / float(inner_cnt),
            'pt': cnts[3] / float(inner_cnt),
        },
        'stages': [
            {'name': 'empty', 'label': '空格点阵', 'start': 0, 'end': -1,
             'cap': f'GPU 论文级催化层网格 {L}×{H}×{W}（{N/1e6:.2f}M 格，原生 Δx = 5 nm，1.0×0.8×0.8 μm），体积扩大 40.0×。'},
            {'name': 'carbon-init', 'label': '初始碳核', 'start': s_c[0], 'end': c_split,
             'cap': '无重叠放置直径 ~48 nm 初始碳球核（球半径 4.8 格）。'},
            {'name': 'carbon-grow', 'label': '碳骨架生长', 'start': c_split + 1, 'end': s_c[1],
             'cap': '按受控重叠率生长高连通三维碳载体网络（y、z 周期边界）。'},
            {'name': 'pt', 'label': '铂颗粒沉积', 'start': s_pt[0], 'end': s_pt[1],
             'cap': f'在碳载体表面沉积 {cnts[3]:,} 个铂催化剂体素（Pt/C = {ptc:.2f}）。'},
            {'name': 'ionomer', 'label': '离聚物包覆', 'start': s_ion[0], 'end': s_ion[1],
             'cap': f'按 Pt > 碳 > 离聚物 优先级包覆连续质子传导膜（I/C = {ic:.2f}）。'},
            {'name': 'buffer-wall', 'label': '缓冲与壁面', 'start': s_bd[0], 'end': s_bd[1],
             'cap': '两端缓冲与外侧壁面（左侧 MPL 供氧/集流，右侧 PEM 供质子/阻气）。'},
            {'name': 'tau', 'label': '孔径与弛豫 τ', 'start': s_bd[1] + 1, 'end': s_bd[1],
             'cap': f'GPU 完成全 5.12M 格 13 方向局部孔径计算（平均孔径 {avg_dp*dx*1e9:.1f} nm）。'},
        ],
    }
    print(f"  [recon] cl GPU {L}x{H}x{W} ({N/1e6:.2f}M vox, por={real_por*100:.1f}%, ion={cnts[1]/inner_cnt*100:.1f}%, C={cnts[2]/inner_cnt*100:.1f}%, Pt={cnts[3]/inner_cnt*100:.2f}%, avgDp={avg_dp*5:.1f}nm) in {time.perf_counter()-t0:.2f}s")
    return phase_np, pore_size_np, disp_phase, disp_order, meta


if __name__ == '__main__':
    print('Testing GPU microstructure reconstruction...')
    reconstruct_overview_gpu(42)
    reconstruct_ptl_gpu(42)
    reconstruct_cl_gpu(42)
