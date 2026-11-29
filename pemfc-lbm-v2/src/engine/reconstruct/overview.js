import { OVERVIEW_PHASE, POROUS_PHASE } from '../phases.js';
import { MODEL_SPECS } from '../units.js';
import { reconstructGDL } from './gdl.js';

/**
 * True-Thickness-Ratio PEMFC Overview Model (unified Δx = 2.5 μm):
 *   - Bipolar Plate (half-rib + half-channel): 40 voxels (100 μm shown; geometry only in V1)
 *   - GDL: 80 voxels (200 μm) — real voxelized Toray carbon fibers (Ø 8 μm ≈ 3.2 voxels)
 *   - MPL: 12 voxels (30 μm) — homogenized porous voxels (carries D_eff(MPL) from MPL RVE)
 *   - CL:   4 voxels (10 μm) — homogenized reactive voxels (carries D_eff(CL) + active density from CL RVE)
 *   - PEM:  6 voxels (15 μm) — dense zero-O2-flux polymer membrane
 *
 * Exact thickness ratios: GDL : MPL : CL : PEM = 80 : 12 : 4 : 6 = 20 : 3 : 1 : 1.5!
 */
export function reconstructOverview(options = {}) {
  const preset = MODEL_SPECS.overview.presets[options.size || 'demo'] || MODEL_SPECS.overview.presets.demo;
  const { L, H, W, LxPlate, LxGdl, LxMpl, LxCl, LxPem, fiberDiameterVox } = preset;
  const dx = MODEL_SPECS.overview.dxMeters;
  const gdlPorosity = Math.max(0.50, Math.min(0.88, options.gdlPorosity ?? 0.72));
  const seed = options.seed ?? 42;

  const N = L * H * W;
  const phase = new Uint8Array(N); // 0 = PORE / OPEN CHANNEL
  const order = new Int32Array(N).fill(-1);
  const idx = (x, y, z) => x + L * (y + H * z);

  const xGdl0 = LxPlate;
  const xMpl0 = xGdl0 + LxGdl;
  const xCl0 = xMpl0 + LxMpl;
  const xPem0 = xCl0 + LxCl;
  const halfRibY = Math.floor(H / 2); // Bottom half (y < H/2) = Rib, Top half (y >= H/2) = Open Flow Channel

  const stages = [{
    name: 'empty',
    label: '空格点阵',
    start: 0,
    end: -1,
    cap: `总览统一网格 ${L}×${H}×${W}（Δx = 2.5 μm），覆盖半脊 + 半沟横向对称单元。`,
  }];
  let seq = 0;

  // Stage 1: Bipolar Plate (back collector wall + half-rib facing GDL, leaving open half-channel!)
  const plateStart = seq;
  const backWallThick = Math.floor(LxPlate * 0.35);
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      const isRib = y < halfRibY;
      for (let x = 0; x < LxPlate; x += 1) {
        if (x < backWallThick || isRib) {
          const i = idx(x, y, z);
          phase[i] = OVERVIEW_PHASE.RIB;
          order[i] = seq++;
        }
      }
    }
  }
  stages.push({
    name: 'plate',
    label: '双极板 (半脊/半沟)',
    start: plateStart,
    end: seq - 1,
    cap: '双极板脊紧压 GDL 下半区域（零通量边界），上半区域为开放气体流道（沟下恒浓度边界）。',
  });

  // Stage 2: Real voxelized 200 μm GDL carbon fibers (80 voxels thick)
  const gdlStart = seq;
  const gdlSub = reconstructGDL({
    L: LxGdl,
    H,
    W,
    dx,
    fiberDiameterVox,
    porosity: gdlPorosity,
    seed,
  });
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < LxGdl; x += 1) {
        if (gdlSub.phase[x + LxGdl * (y + H * z)] === POROUS_PHASE.SOLID) {
          const i = idx(xGdl0 + x, y, z);
          phase[i] = OVERVIEW_PHASE.GDL_FIBER;
          order[i] = seq++;
        }
      }
    }
  }
  stages.push({
    name: 'gdl',
    label: 'GDL 碳纤维 (200 μm)',
    start: gdlStart,
    end: seq - 1,
    cap: `80 格厚（200 μm）真实倾角圆柱碳纤维纸（孔隙率 ${(gdlSub.porosity * 100).toFixed(1)}%）。`,
  });

  // Stage 3: Homogenized 30 μm MPL (12 voxels thick)
  const mplStart = seq;
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < LxMpl; x += 1) {
        const i = idx(xMpl0 + x, y, z);
        phase[i] = OVERVIEW_PHASE.MPL_HOMOG;
        order[i] = seq++;
      }
    }
  }
  stages.push({
    name: 'mpl',
    label: 'MPL 均匀化层 (30 μm)',
    start: mplStart,
    end: seq - 1,
    cap: '12 格厚（30 μm，GDL 厚度 3/20）。因真实孔径小于 2.5 μm，总览按均匀化体素表示；切入 MPL 分区可看碳黑微结构。',
  });

  // Stage 4: Homogenized 10 μm CL (4 voxels thick)
  const clStart = seq;
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < LxCl; x += 1) {
        const i = idx(xCl0 + x, y, z);
        phase[i] = OVERVIEW_PHASE.CL_HOMOG;
        order[i] = seq++;
      }
    }
  }
  stages.push({
    name: 'cl',
    label: 'CL 均匀化层 (10 μm)',
    start: clStart,
    end: seq - 1,
    cap: '4 格厚（10 μm，GDL 厚度 1/20）。切入 CL 分区（Δx = 5 nm）可看真实碳球、铂颗粒与离聚物四相结构。',
  });

  // Stage 5: Dense 15 μm PEM (6 voxels thick)
  const pemStart = seq;
  for (let z = 0; z < W; z += 1) {
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < LxPem; x += 1) {
        const i = idx(xPem0 + x, y, z);
        phase[i] = OVERVIEW_PHASE.PEM;
        order[i] = seq++;
      }
    }
  }
  stages.push({
    name: 'pem',
    label: 'PEM 质子膜 (15 μm)',
    start: pemStart,
    end: seq - 1,
    cap: '6 格厚（15 μm，GDL 厚度 1.5/20）致密质子交换膜，对氧气为零通量边界。',
  });

  return {
    modelId: 'overview',
    L, H, W, dx,
    zones: {
      LxPlate, LxGdl, LxMpl, LxCl, LxPem,
      xGdl0, xMpl0, xCl0, xPem0, halfRibY,
    },
    thicknessRatio: {
      gdl: LxGdl / LxCl,
      mpl: LxMpl / LxCl,
      cl: 1,
      pem: LxPem / LxCl,
    },
    phase,
    order,
    stages,
    poreSize: null,
    porosity: gdlSub.porosity,
    gdlPorosity: gdlSub.porosity,
    fractions: {
      gdlPore: gdlSub.porosity,
      gdlSolid: 1 - gdlSub.porosity,
    },
  };
}
