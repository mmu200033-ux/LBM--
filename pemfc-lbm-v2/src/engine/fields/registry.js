import { CL_PHASE, OVERVIEW_PHASE, POROUS_PHASE, PTL_PHASE } from '../phases.js';

/**
 * Unified 4-field coupled physical registry for Section 03 (Row A tabs):
 * All 4 species (O₂, H₂O, e⁻ φ_s, H⁺ φ_m) are now backed by converged (< 1% error)
 * multi-physics solutions + clickable Polarization Curve operating points!
 */
export const FIELD_REGISTRY = Object.freeze([
  {
    id: 'o2',
    label: '氧气 O₂',
    status: '四场耦合稳态收敛',
    statusTag: '已收敛',
    unit: 'mol/m³',
    accent: '#0F766E',
    accentRGB: [15, 118, 110],
    equation: '∇·(D_O2(d_p, s_w) ∇c) = i_loc(c, φ_m−φ_s) / (4F)，孔隙↔离聚物共轭界面 (H_i=1.5, k_is)',
    sourceRef: 'coupled-solver.js / pemfc_coupled_lbm.cu / mass_transfer.cu',
    summary: '氧气经沟下进入 GDL 碳纤维孔隙 → MPL → CL 孔隙，受液态水饱和度 s_w 阻塞影响，跨共轭界面溶入离聚物并在 Pt 表面被 ORR 消耗。',
    isActiveVoxel(modelId, phaseCode) {
      if (modelId === 'cl') return phaseCode === CL_PHASE.PORE || phaseCode === CL_PHASE.IONOMER || phaseCode === CL_PHASE.BUFFER;
      if (modelId === 'ptl') return phaseCode === PTL_PHASE.PORE;
      if (modelId === 'gdl' || modelId === 'mpl') return phaseCode === POROUS_PHASE.PORE;
      return phaseCode === OVERVIEW_PHASE.PORE || phaseCode === OVERVIEW_PHASE.MPL_HOMOG || phaseCode === OVERVIEW_PHASE.CL_HOMOG;
    },
  },
  {
    id: 'h2o',
    label: '水 H₂O',
    status: '产水 + 电渗 + 液态水淹反馈',
    statusTag: '已收敛',
    unit: 'mol/m³',
    accent: '#0284C7',
    accentRGB: [2, 132, 199],
    equation: '∇·(D_H2O ∇c_w) = −(1 + 2n_d)·i_loc / (2F)，过饱和 c_w > c_sat 析出液态水 s_w 阻塞 O₂',
    sourceRef: 'coupled-solver.js / pemfc_coupled_lbm.cu / 1P_two_phaseflow.cu',
    summary: 'ORR 生成水（2×O₂ 消耗）与 PEM 电渗拖曳水在 CL 汇集并向流道排出；脊下排水路径更长，高负载时率先过饱和析出液态水 s_w 并堵塞氧气通道。',
    isActiveVoxel(modelId, phaseCode) {
      if (modelId === 'cl') return phaseCode === CL_PHASE.PORE || phaseCode === CL_PHASE.IONOMER || phaseCode === CL_PHASE.BUFFER;
      if (modelId === 'ptl') return phaseCode === PTL_PHASE.PORE;
      if (modelId === 'gdl' || modelId === 'mpl') return phaseCode === POROUS_PHASE.PORE;
      return phaseCode === OVERVIEW_PHASE.PORE || phaseCode === OVERVIEW_PHASE.MPL_HOMOG || phaseCode === OVERVIEW_PHASE.CL_HOMOG;
    },
  },
  {
    id: 'electron',
    label: '电子 e⁻',
    status: '三维电子电势 φ_s',
    statusTag: '已收敛',
    unit: 'mV',
    accent: '#0D9488',
    accentRGB: [13, 148, 136],
    equation: '∇·(σ_s ∇φ_s) = −i_loc，仅在双极板脊、GDL 碳纤维、MPL、CL 碳球与铂中传导',
    sourceRef: 'coupled-solver.js / pemfc_coupled_lbm.cu / mass_transfer.cu (collidele)',
    summary: '电子由双极板脊汇入 GDL 碳纤维骨架，横向扩展至沟下区域并经 MPL、CL 碳载体抵达 Pt 表面参与还原反应，形成电子欧姆压降。',
    isActiveVoxel(modelId, phaseCode) {
      if (modelId === 'cl') return phaseCode === CL_PHASE.CARBON || phaseCode === CL_PHASE.PT || phaseCode === CL_PHASE.BUFFER;
      if (modelId === 'ptl') return phaseCode === PTL_PHASE.GDL_FIBER || phaseCode === PTL_PHASE.MPL_SOLID;
      if (modelId === 'gdl' || modelId === 'mpl') return phaseCode === POROUS_PHASE.SOLID;
      return phaseCode === OVERVIEW_PHASE.RIB || phaseCode === OVERVIEW_PHASE.GDL_FIBER || phaseCode === OVERVIEW_PHASE.MPL_HOMOG || phaseCode === OVERVIEW_PHASE.CL_HOMOG;
    },
  },
  {
    id: 'proton',
    label: '质子 H⁺',
    status: '三维质子电势 φ_m',
    statusTag: '已收敛',
    unit: 'V',
    accent: '#B45309',
    accentRGB: [180, 83, 9],
    equation: '∇·(κ_m(λ,T) ∇φ_m) = +i_loc，与 φ_s 联立决定局部过电位 η(x,y,z) = φ_m − φ_s',
    sourceRef: 'coupled-solver.js / pemfc_coupled_lbm.cu / mass_transfer.cu (collideion)',
    summary: '质子由质子交换膜 PEM 进入 CL 连续离聚物网络，沿厚度存在明显欧姆压降；靠近 PEM 侧质子阻力小、靠近 MPL 侧氧气浓，共同决定反应热点分布。',
    isActiveVoxel(modelId, phaseCode) {
      if (modelId === 'cl') return phaseCode === CL_PHASE.IONOMER || phaseCode === CL_PHASE.BUFFER;
      if (modelId === 'gdl' || modelId === 'mpl' || modelId === 'ptl') return false;
      return phaseCode === OVERVIEW_PHASE.PEM || phaseCode === OVERVIEW_PHASE.CL_HOMOG;
    },
  },
]);

export function getFieldSpec(id) {
  return FIELD_REGISTRY.find((f) => f.id === id) || FIELD_REGISTRY[0];
}
