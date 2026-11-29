/**
 * Physical scale & model dimension presets strictly matching the revised two-tier
 * implementation plan (Overview Δx = 2.5 μm + native-scale GDL/MPL/CL RVE models).
 */
export const MODEL_SPECS = Object.freeze({
  overview: {
    id: 'overview',
    label: '总览 (1:1 厚度比例)',
    shortLabel: '总览',
    dxMeters: 2.5e-6,
    dxLabel: '2.5 μm',
    // Strict thickness ratio: GDL(80=200μm) : MPL(12=30μm) : CL(4=10μm) : PEM(6=15μm) = 20 : 3 : 1 : 1.5
    // Demo transverse dimensions keep exact 20:3:1:1.5 thickness ratio while fitting browser memory cleanly;
    // Full preset uses the full half-rib + half-channel 142×160×100 (2.27M voxels).
    presets: {
      demo: {
        label: '演示尺寸',
        L: 142, H: 80, W: 56,
        LxPlate: 40, LxGdl: 80, LxMpl: 12, LxCl: 4, LxPem: 6,
        fiberDiameterVox: 3.2, // 8 μm / 2.5 μm
      },
      paper: {
        label: '全幅半周期 (400μm)',
        L: 142, H: 160, W: 100,
        LxPlate: 40, LxGdl: 80, LxMpl: 12, LxCl: 4, LxPem: 6,
        fiberDiameterVox: 3.2,
      },
    },
    description: '统一网格 Δx = 2.5 μm，严格按 GDL 200μm : MPL 30μm : CL 10μm : PEM 15μm = 20 : 3 : 1 : 1.5 构建；GDL 为真实纤维体素，MPL/CL 为均匀化体素。',
  },
  gdl: {
    id: 'gdl',
    label: 'GDL 扩散层 RVE',
    shortLabel: 'GDL',
    dxMeters: 1.0e-6,
    dxLabel: '1.0 μm',
    sourceRef: 'gdl（xin）.c',
    presets: {
      demo: {
        label: '演示尺寸',
        L: 100, H: 60, W: 60,
        fiberDiameterVox: 8, // 8 μm carbon fiber at Δx = 1 μm
        porosity: 0.72,
      },
      paper: {
        label: '论文/源码尺寸',
        L: 200, H: 100, W: 100, // Full 200 μm GDL thickness at Δx = 1 μm
        fiberDiameterVox: 8,
        porosity: 0.72,
      },
    },
    description: '对应 gdl（xin）.c：随机水平基准角 + 加权倾角分布圆柱碳纤维体素化，原生精度 Δx = 1 μm，纤维直径 8 格（8 μm）。',
  },
  mpl: {
    id: 'mpl',
    label: 'MPL 微孔层 RVE',
    shortLabel: 'MPL',
    dxMeters: 10e-9,
    dxLabel: '10 nm',
    sourceRef: 'MPL重构.cu',
    presets: {
      demo: {
        label: '演示尺寸',
        L: 80, H: 52, W: 52,
        sphereRadiusVox: 3.0, // 60 nm carbon-black particle diameter
        porosity: 0.48,
      },
      paper: {
        label: '论文/源码尺寸',
        L: 160, H: 100, W: 100,
        sphereRadiusVox: 3.0,
        porosity: 0.48,
      },
    },
    description: '对应 MPL重构.cu：无重叠碳黑初始核 + 受控重叠率聚集体生长，原生精度 Δx = 10 nm，孔径 100–500 nm。',
  },
  ptl: {
    id: 'ptl',
    label: 'GDL + MPL 组合层 (PTL)',
    shortLabel: 'GDL + MPL',
    dxMeters: 2.0e-6,
    dxLabel: '2.0 μm',
    sourceRef: 'gdl（xin）.c + MPL重构.cu（叶盛杰第 3 章，GDL 200μm : MPL 30μm = 20:3）',
    presets: {
      demo: {
        label: '演示尺寸',
        L: 115, H: 56, W: 56, // Exact 230 μm total: GDL 200 μm (100 vox) + Cracked MPL 30 μm (15 vox) = 20 : 3
        LxGdl: 100,
        LxMpl: 15,
        fiberDiameterVox: 4.0, // 8 μm carbon fiber at Δx = 2 μm
        mplSphereRadiusVox: 1.65,
        porosityGdl: 0.72,
        porosityMpl: 0.48,
      },
      paper: {
        label: '大截面尺寸 (230×180×180μm)',
        L: 115, H: 90, W: 90,
        LxGdl: 100,
        LxMpl: 15,
        fiberDiameterVox: 4.0,
        mplSphereRadiusVox: 1.65,
        porosityGdl: 0.72,
        porosityMpl: 0.48,
      },
    },
    description: '严格按真实 PEMFC 厚度比（GDL 200 μm : MPL 30 μm = 20 : 3，与总览一致）构建：左侧 200 μm 疏水碳纤维骨架（θ=120°）紧贴右侧 30 μm 含穿透微裂缝的致密 MPL 碳黑薄层（θ=135°）。',
  },
  cl: {
    id: 'cl',
    label: 'CL 催化层 RVE',
    shortLabel: 'CL',
    dxMeters: 5e-9,
    dxLabel: '5 nm',
    sourceRef: 'carbon.c / pt.c / ionomer.c / pore.c',
    presets: {
      demo: {
        label: '演示尺寸',
        L: 80, H: 40, W: 40,
        radiusVox: 5,
        porosity: 0.40,
        ptc: 0.60,
        ic: 0.45,
        bufferLayers: 3,
      },
      paper: {
        label: '论文/源码尺寸 (大 RVE)',
        L: 160, H: 80, W: 80,
        radiusVox: 6,
        porosity: 0.40,
        ptc: 0.60,
        ic: 0.45,
        bufferLayers: 3,
      },
    },
    description: '对应李兴论文第 2 章与 mass_transfer.cu：实心碳球生长 → 碳表面铂沉积 → 优先离聚物包覆 → 13 方向局部孔径 d_p，原生精度 Δx = 5 nm。',
  },
});

export function formatLength(meters) {
  if (meters >= 1e-3) return `${(meters * 1e3).toFixed(2)} mm`;
  if (meters >= 1e-6) return `${(meters * 1e6).toFixed(1)} μm`;
  return `${(meters * 1e9).toFixed(0)} nm`;
}

/**
 * Compute preview relaxation time tau for a CL voxel (matching mass_transfer.cu L351-395)
 * so M1's 02 Inspector and Build Stage "弛豫时间 τ" already show real physical numbers!
 */
export function computeCLPreviewTau(clStructure, { T = 348, RH = 1.0, dt = 1e-11, D0 = 5e-5 } = {}) {
  const { L, H, W, dx, phase, poreSize } = clStructure;
  const N = L * H * W;
  const tau = new Float32Array(N);
  const D = new Float32Array(N);
  const R = 8.314;
  const cs2 = 0.25;
  const lam = 0.043 + 17.18 * RH - 39.85 * RH * RH + 36.0 * RH * RH * RH;
  const dIonomer = 1.14698e-10 * Math.pow(Math.max(0.05, lam), 0.708);
  const scale = dt / (dx * dx * cs2);

  for (let i = 0; i < N; i += 1) {
    const p = phase[i];
    let diff = 0;
    if (p === 0) {
      const dp = Math.max(1e-6, poreSize?.[i] || 1);
      // SI molar mass of O2 = 0.032 kg/mol (gives physical Knudsen diffusivity ~ 4e-6 m^2/s in 30 nm pores)
      const dKn = (1 / 3) * Math.sqrt((8 * R * T) / (Math.PI * 0.032)) * dp * dx;
      diff = 1 / (1 / dKn + 1 / 2.84e-5);
    } else if (p === 1) {
      diff = dIonomer;
    } else if (p === 4) {
      diff = D0;
    }
    D[i] = diff;
    if (p === 0 || p === 1 || p === 4) {
      tau[i] = Math.max(0.500001, 0.5 + diff * scale);
    }
  }
  return { tau, D };
}
