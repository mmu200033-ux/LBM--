import { MODEL_SPECS, formatLength } from './engine/units.js';
import { PHASE_STYLES, CL_PHASE, POROUS_PHASE, PTL_PHASE } from './engine/phases.js';
import { reconstructOverview } from './engine/reconstruct/overview.js';
import { reconstructGDL } from './engine/reconstruct/gdl.js';
import { reconstructMPL } from './engine/reconstruct/mpl.js';
import { reconstructPTL } from './engine/reconstruct/ptl.js';
import { reconstructCL } from './engine/reconstruct/cl.js';
import { createD3Q7O2Solver, SUBSTEPS } from './engine/d3q7.js';
import { FIELD_REGISTRY, getFieldSpec } from './engine/fields/registry.js';
import { EXPORT_SPECS, serializePhaseDat, serializePoreSizeDat } from './engine/export.js';
import { createVoxelView } from './visual/voxel-view.js';
import { createFieldView } from './visual/field-view.js';
import { createInspector } from './ui/inspector.js';
import { createProfileChart } from './ui/charts.js';
import { loadTransientCache, loadMultiphysicsCache, loadTwoPhaseCache, loadGpuStructureCache } from './ui/cache-loader.js';
import { createPolarizationPanel } from './ui/polarization.js';
import { parseImportedGpuFiles } from './ui/result-importer.js';

const $ = (id) => document.getElementById(id);

const SUBSTEP_LABELS = [
  { key: 'stream',   label: '迁移/共轭' },
  { key: 'bounce',   label: '固壁反弹' },
  { key: 'inlet',    label: '入口边界' },
  { key: 'macro',    label: '宏观汇总' },
  { key: 'reaction', label: 'B-V 反应' },
  { key: 'collide',  label: 'MRT 碰撞' },
];

const COLORBAR_GRADIENTS = {
  o2: 'linear-gradient(90deg, rgb(49,46,129) 0%, rgb(37,99,235) 14%, rgb(2,132,199) 29%, rgb(13,148,136) 43%, rgb(16,185,129) 57%, rgb(132,204,22) 71%, rgb(245,158,11) 86%, rgb(234,88,12) 100%)',
  h2o: 'linear-gradient(90deg, rgb(56,189,248) 0%, rgb(14,165,233) 22%, rgb(2,132,199) 45%, rgb(29,78,216) 72%, rgb(91,33,182) 100%)',
  electron: 'linear-gradient(90deg, rgb(45,212,191) 0%, rgb(13,148,136) 28%, rgb(15,118,110) 55%, rgb(30,64,175) 82%, rgb(30,58,138) 100%)',
  proton: 'linear-gradient(90deg, rgb(251,191,36) 0%, rgb(245,158,11) 25%, rgb(217,119,6) 52%, rgb(180,83,9) 78%, rgb(124,45,18) 100%)',
};

const state = {
  modelId: 'overview', // 'overview' | 'ptl' | 'cl'
  size: 'gpu',         // 'gpu' | 'demo' | 'paper'
  seed: 42,
  modelLoadToken: 0,
  viewMode: 'build',   // 'build' | 'step'
  fieldId: 'o2',       // 'o2' | 'h2o' | 'electron' | 'proton'
  fieldMode: 'steady', // 'steady' (converged 4-field) | 'transient' (per-species transport evolution)
  stageIdx: 0,
  stageProgress: 1,
  playingBuild: false,
  buildAnim: null,
  speed: 1.0,
  hiddenPhases: new Set(),
  selection: { x: 40, y: 40, z: 28 },

  // M2 live 6-substep micro-solver state (for GDL / MPL / CL)
  microSolver: null,
  microSolverKey: null,
  microBeforeF: null,
  microAfterF: null,
  microSubstepName: 'collide',
  playingMicro: false,
  microAnim: null,

  // V2 converged 4-field coupled cache + polarization operating point & load-ramp playback
  mpBundle: null,
  opPointIdx: 2,
  playingLoadRamp: false,
  loadRampPos: 0,
  loadRampLastTick: 0,
  blendScratch: null,
  importedGpu: null,

  // All-species transient playback state (O2, H2O, e-, H+) + D3Q19 Shan-Chen Two-Phase Liquid Droplet state
  transientBundles: {}, // { o2, h2o, electron, proton } for active model
  twoPhaseBundle: null,
  transFrameIdx: 0,
  tpFrameIdx: 0,
  playingTrans: false,
  transSpeed: 1.0,
  transLastTick: 0,
  cacheLoadToken: 0,
};

let structure = null;
const structureCache = new Map();

const voxelView = createVoxelView($('voxel-canvas'), $('voxel-cad-svg'));
const fieldView = createFieldView($('field-canvas'), $('field-cad-svg'));
const inspector = createInspector($('panel-02'));
const profileChart = createProfileChart($('profile-svg'));
const polarizationPanel = createPolarizationPanel($('panel-04'), {
  onSelectPoint(idx) {
    stopLoadRamp();
    state.opPointIdx = idx;
    state.importedGpu = null;
    if (state.fieldMode !== 'steady') setFieldMode('steady');
    else updateFieldSection();
  },
});

const builders = {
  overview: reconstructOverview,
  gdl: reconstructGDL,
  mpl: reconstructMPL,
  ptl: reconstructPTL,
  cl: reconstructCL,
};

function getOrBuildStructure(modelId, size, seed) {
  const key = `${modelId}:${size}:${seed}`;
  if (structureCache.has(key)) return structureCache.get(key);
  const built = builders[modelId]({ size, seed });
  structureCache.set(key, built);
  return built;
}

function findRepresentativeVoxel(struct) {
  const { L, H, W, phase, modelId } = struct;
  const idx = (x, y, z) => x + L * (y + H * z);
  if (modelId === 'cl') {
    for (let x = struct.x0 + 1; x < Math.min(struct.x0 + 12, struct.x1 - 2); x += 1) {
      for (let y = 3; y < H - 3; y += 1) {
        for (let z = 3; z < W - 3; z += 1) {
          if (phase[idx(x, y, z)] !== CL_PHASE.IONOMER) continue;
          let hasPt = false; let hasPore = false;
          for (const [dx, dy, dz] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
            const p = phase[idx(x + dx, (y + dy + H) % H, (z + dz + W) % W)];
            if (p === CL_PHASE.PT) hasPt = true;
            if (p === CL_PHASE.PORE) hasPore = true;
          }
          if (hasPt && hasPore) return { x, y, z };
        }
      }
    }
    return { x: struct.x0 + 3, y: Math.floor(H / 2), z: Math.floor(W / 2) };
  }
  if (modelId === 'overview') {
    return { x: struct.zones.xGdl0 + 12, y: Math.floor(H * 0.7), z: Math.floor(W / 2) };
  }
  if (modelId === 'ptl') {
    const cx = Math.max(4, Math.min(L - 4, (struct.zones?.xMpl0 ?? Math.floor(L * 0.72)) - 4));
    const cy = Math.floor(H / 2);
    const cz = Math.floor(W / 2);
    for (let x = Math.max(3, cx - 10); x < Math.min(L - 3, cx + 10); x += 1) {
      if (phase[idx(x, cy, cz)] === PTL_PHASE.PORE && phase[idx(x + 1, cy, cz)] !== PTL_PHASE.PORE) {
        return { x, y: cy, z: cz };
      }
    }
    return { x: cx, y: cy, z: cz };
  }
  const cx = Math.floor(L / 2);
  const cy = Math.floor(H / 2);
  const cz = Math.floor(W / 2);
  for (let x = Math.max(3, cx - 10); x < Math.min(L - 3, cx + 10); x += 1) {
    if (phase[idx(x, cy, cz)] === POROUS_PHASE.PORE && phase[idx(x + 1, cy, cz)] === POROUS_PHASE.SOLID) {
      return { x, y: cy, z: cz };
    }
  }
  return { x: cx, y: cy, z: cz };
}

function renderPhaseLegend() {
  const styles = PHASE_STYLES[structure.modelId];
  const el = $('phase-legend');
  el.innerHTML = Object.entries(styles)
    .filter(([, meta]) => meta.solid || structure.modelId === 'cl')
    .map(([code, meta]) => {
      const off = state.hiddenPhases.has(Number(code));
      return `<span class="legend-chip ${off ? 'off' : ''}" data-pcode="${code}" title="点击隐藏/显示该相"><span class="swatch" style="background:${meta.hex}"></span>${meta.name}</span>`;
    })
    .join('');
}

function renderScaleCard() {
  const spec = MODEL_SPECS[structure.modelId];
  const isGpu = Boolean(structure.gpuVoxels);
  const dxLabel = isGpu ? formatLength(structure.gpuDx) : spec.dxLabel;
  const physL = formatLength(structure.L * structure.dx);
  const physH = formatLength(structure.H * structure.dx);
  const physW = formatLength(structure.W * structure.dx);
  const isOv = structure.modelId === 'overview';
  $('ratio-bar').hidden = !isOv;
  if (isOv) {
    $('scale-title').textContent = `真实厚度比例尺 (Δx = ${dxLabel})`;
    $('scale-ratio').textContent = 'GDL:MPL:CL:PEM = 20:3:1:1.5';
    $('scale-ticks').innerHTML = '<span>极板 100μm</span><span>GDL 200μm</span><span>MPL 30μm</span><span>CL 10μm</span><span>PEM 15μm</span>';
  } else if (structure.modelId === 'ptl' && structure.zones?.xMpl0) {
    const gdlLen = formatLength(structure.zones.xMpl0 * structure.dx);
    const mplLen = formatLength((structure.L - structure.zones.xMpl0) * structure.dx);
    $('scale-title').textContent = `GDL + MPL 组合层比例尺 (Δx = ${dxLabel})`;
    $('scale-ratio').textContent = 'GDL:MPL = 20:3';
    $('scale-ticks').innerHTML = `<span>左侧 GDL: ${gdlLen}</span><span>右侧 MPL: ${mplLen}</span><span>横截: ${physH}×${physW}</span>`;
  } else {
    $('scale-title').textContent = `${spec.label} 原生比例尺`;
    $('scale-ratio').textContent = `Δx = ${dxLabel}`;
    $('scale-ticks').innerHTML = `<span>厚度 X: ${physL}</span><span>高 Y: ${physH}</span><span>宽 Z: ${physW}</span>`;
  }
}

function renderStepper() {
  const el = $('stage-stepper');
  el.innerHTML = structure.stages.map((st, idx) => {
    const cls = idx === state.stageIdx ? 'active' : idx < state.stageIdx ? 'done' : '';
    const bar = idx === state.stageIdx && state.stageProgress > 0 && state.stageProgress < 1
      ? `<div class="bar" style="width:${(state.stageProgress * 100).toFixed(1)}%"></div>`
      : '';
    return `<button class="step-chip ${cls}" data-stage="${idx}"><span class="num">${idx + 1}</span>${st.label}${bar}</button>`;
  }).join('');
}

function renderSubstepStepper() {
  const activeIdx = Math.max(0, SUBSTEPS.indexOf(state.microSubstepName));
  $('substep-stepper').innerHTML = SUBSTEP_LABELS.map((st, idx) => {
    const cls = idx === activeIdx ? 'active' : idx < activeIdx ? 'done' : '';
    return `<button class="step-chip ${cls}" data-subidx="${idx}"><span class="num">${idx + 1}</span>${st.label}</button>`;
  }).join('');
  if (state.microSolver) {
    $('micro-step-readout').textContent = `步 t = ${state.microSolver.t} · 子步 ${activeIdx + 1}/6`;
  }
}

function applyStage(idx, progress = 1) {
  state.stageIdx = Math.max(0, Math.min(structure.stages.length - 1, idx));
  state.stageProgress = Math.max(0, Math.min(1, progress));
  const st = structure.stages[state.stageIdx];
  const isTauStage = st.name === 'tau';
  let threshold;
  if (state.stageIdx === 0) threshold = 0;
  else if (isTauStage) threshold = Infinity;
  else threshold = st.start + Math.round((st.end - st.start + 1) * state.stageProgress);
  voxelView.setRevealOrder(threshold);
  voxelView.setShowTau(isTauStage);
  $('build-caption').textContent = st.cap || '';
  renderStepper();
}

// =========================================================================
// M2: LIVE 6-SUBSTEP MICRO SOLVER (5×5×5 LOCAL BLOCK & 02 INSPECTOR)
// =========================================================================
function ensureMicroSolver({ forceReset = false } = {}) {
  if (!structure || structure.modelId === 'overview') return null;
  const key = `${structure.modelId}:${state.size}:${state.seed}`;
  if (!forceReset && state.microSolver && state.microSolverKey === key) return state.microSolver;

  const opts = structure.modelId === 'cl'
    ? { cIn: 7.354, eta: 0.30, T: 348, RH: 1.0, dt: 1e-11, molarMass: 0.032, linearInit: false }
    : { cIn: 7.354, cOut: 3.60, tauBulkPorous: 1.5, linearInit: true, outletMode: 'dirichlet', reactionEnabled: false };
  const solver = createD3Q7O2Solver(structure, opts);
  solver.step(structure.modelId === 'cl' ? 120 : 20);
  state.microSolver = solver;
  state.microSolverKey = key;
  state.microSubstepName = 'collide';
  const i = state.selection.x + structure.L * (state.selection.y + structure.H * state.selection.z);
  state.microBeforeF = solver.node(i).f;
  state.microAfterF = state.microBeforeF.slice();
  return solver;
}

function syncMicroViewAndInspector() {
  if (!structure) return;
  const { x, y, z } = state.selection;
  if (state.viewMode === 'step' && structure.modelId !== 'overview') {
    const solver = ensureMicroSolver();
    const i = x + structure.L * (y + structure.H * z);
    const node = solver.node(i);
    const block = solver.captureBlock(x, y, z, 5);
    voxelView.setMicroBlock(block, structure.modelId, solver.params.cIn);
    voxelView.setMicroSubstep(state.microSubstepName, state.microAnim ? 0 : 1);
    inspector.update(structure, x, y, z, {
      node,
      beforeF: state.microBeforeF,
      afterF: state.microAfterF || node.f,
      substepName: state.microSubstepName,
      t: solver.t,
    });
    renderSubstepStepper();
  } else {
    inspector.update(structure, x, y, z, null);
  }
}

function advanceMicroSubstep() {
  const solver = ensureMicroSolver();
  if (!solver) return;
  const { x, y, z } = state.selection;
  const i = x + structure.L * (y + structure.H * z);
  state.microBeforeF = solver.node(i).f;
  const executed = solver.stepSub();
  state.microSubstepName = executed;
  state.microAfterF = solver.node(i).f;
  state.microAnim = { start: performance.now(), duration: 520 / state.speed };
  syncMicroViewAndInspector();
}

function setViewMode(nextMode) {
  if (nextMode === 'step' && structure?.modelId === 'overview') return;
  state.viewMode = nextMode === 'step' ? 'step' : 'build';
  state.playingBuild = false;
  state.buildAnim = null;
  state.playingMicro = false;
  state.microAnim = null;
  $('btn-build-play').textContent = '▶ 播放构建';
  $('btn-micro-play').textContent = '▶ 播放子步';

  document.querySelectorAll('#vmode-tabs .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.vmode === state.viewMode);
  });

  const isStep = state.viewMode === 'step';
  $('build-controls').hidden = isStep;
  $('step-controls').hidden = !isStep;
  $('clip-panel').hidden = isStep;
  $('scale-card').hidden = isStep;

  voxelView.setViewMode(state.viewMode);
  if (isStep) {
    ensureMicroSolver();
    const { x, y, z } = state.selection;
    const i = x + structure.L * (y + structure.H * z);
    state.microBeforeF = state.microSolver.node(i).f;
    state.microAfterF = state.microBeforeF.slice();
  }
  syncMicroViewAndInspector();
}

function updateSelection(next) {
  if (!structure) return;
  const x = Math.max(0, Math.min(structure.L - 1, Math.round(next.x)));
  const y = Math.max(0, Math.min(structure.H - 1, Math.round(next.y)));
  const z = Math.max(0, Math.min(structure.W - 1, Math.round(next.z)));
  state.selection = { x, y, z };
  $('sel-x').max = structure.L - 1;
  $('sel-y').max = structure.H - 1;
  $('sel-z').max = structure.W - 1;
  $('sel-x').value = x;
  $('sel-y').value = y;
  $('sel-z').value = z;
  voxelView.setSelection(x, y, z);
  if (state.viewMode === 'step' && state.microSolver) {
    const i = x + structure.L * (y + structure.H * z);
    state.microBeforeF = state.microSolver.node(i).f;
    state.microAfterF = state.microBeforeF.slice();
  }
  syncMicroViewAndInspector();
}

// =========================================================================
// V2: SECTION 03 CONVERGED 4-FIELD + ALL-SPECIES TRANSIENT + LOAD-RAMP
// =========================================================================
function stopLoadRamp() {
  state.playingLoadRamp = false;
  $('btn-pol-play').textContent = '▶ 播放加载过程';
}

function renderSpeciesTabs() {
  $('species-tabs').innerHTML = FIELD_REGISTRY.map((f) => {
    const noProton = f.id === 'proton' && (structure?.modelId === 'gdl' || structure?.modelId === 'mpl' || structure?.modelId === 'ptl');
    const tag = noProton ? '无此相' : f.statusTag;
    return `<button class="sp-tab ${f.id === state.fieldId ? 'active' : ''}" data-fid="${f.id}">${f.label}<small>${tag}</small></button>`;
  }).join('');
}

function updateColorbar(spec, vMin = 0, vMax = 7.354, unit = null) {
  $('cb-title').textContent = `${spec.label} 数值色阶对照`;
  $('cb-unit').textContent = unit || spec.unit;
  $('cb-bar').style.background = COLORBAR_GRADIENTS[spec.id] || COLORBAR_GRADIENTS.o2;

  const span = Math.max(1e-6, vMax - vMin);
  const dec = span < 0.8 ? 2 : span < 20 ? 2 : 1;
  $('cb-ticks').innerHTML = [0, 0.25, 0.5, 0.75, 1].map((f, idx) => {
    const val = (vMin + span * f).toFixed(dec);
    const tag = idx === 0 ? ' (低)' : idx === 4 ? ' (高)' : '';
    return `<span>${val}${tag}</span>`;
  }).join('');
}

function formatPct(err) {
  if (!Number.isFinite(err)) return '—';
  const p = err * 100;
  if (p < 0.01) return '<0.01%';
  if (p < 0.1) return `${p.toFixed(2)}%`;
  return `${p.toFixed(1)}%`;
}

function updateDiagnosticsSteady(bundle, pt) {
  if (!bundle || !pt) return;
  const fid = state.fieldId;
  const fMeta = pt.fields[fid];

  if (bundle.modelId === 'gdl' || bundle.modelId === 'mpl' || bundle.modelId === 'ptl') {
    if (fid === 'o2') {
      $('d-deff-lbl').textContent = 'D_eff / D_bulk';
      $('d-flux-lbl').textContent = '曲折度 τ_t';
      $('d-err-lbl').textContent = '通量守恒误差';
      $('d-deff').textContent = `${(fMeta.diag.dEffRatio * 100).toFixed(1)}%`;
      $('d-flux').textContent = `${fMeta.diag.tortuosity.toFixed(2)}`;
      $('d-err').textContent = formatPct(fMeta.diag.balanceError);
    } else if (fid === 'h2o') {
      $('d-deff-lbl').textContent = '饱和浓度 c_sat';
      $('d-flux-lbl').textContent = '液态饱和度 s_w';
      $('d-err-lbl').textContent = '通量守恒误差';
      $('d-deff').textContent = `${fMeta.diag.cSat.toFixed(1)} mol/m³`;
      $('d-flux').textContent = `${(fMeta.diag.maxSw * 100).toFixed(1)}%`;
      $('d-err').textContent = formatPct(fMeta.diag.balanceError);
    } else if (fid === 'electron') {
      $('d-deff-lbl').textContent = '有效电导 σ_eff';
      $('d-flux-lbl').textContent = 'σ_eff / σ_0';
      $('d-err-lbl').textContent = '电流守恒误差';
      $('d-deff').textContent = `${fMeta.diag.sigmaEff.toFixed(0)} S/m`;
      $('d-flux').textContent = `${(fMeta.diag.sigmaEffRatio * 100).toFixed(1)}%`;
      $('d-err').textContent = formatPct(fMeta.diag.balanceError);
    } else {
      $('d-deff-lbl').textContent = '质子传导相';
      $('d-flux-lbl').textContent = '电导率 κ_m';
      $('d-err-lbl').textContent = '状态';
      $('d-deff').textContent = '无';
      $('d-flux').textContent = '0 S/m';
      $('d-err').textContent = '不传导 H⁺';
    }
    return;
  }

  if (bundle.modelId === 'cl') {
    if (fid === 'o2') {
      $('d-deff-lbl').textContent = '反应电流 i';
      $('d-flux-lbl').textContent = '局部阻力 R_O2';
      $('d-err-lbl').textContent = '四场守恒误差';
      $('d-deff').textContent = `${pt.currentAcm2.toFixed(2)} A/cm²`;
      $('d-deff').title = typeof pt.intrinsicCurrentAcm2 === 'number'
        ? `上游总览 MPL/CL 边界耦合电流 ${pt.currentAcm2.toFixed(2)} A/cm²（常入口干气基准 ${pt.intrinsicCurrentAcm2.toFixed(2)} A/cm²）`
        : '';
      $('d-flux').textContent = pt.rO2Local < 1e4 ? `${pt.rO2Local.toFixed(0)} s/m` : '低载';
      $('d-flux').title = typeof pt.cO2Mpl === 'number'
        ? `由全栈总览自洽传入 MPL/CL 界面 O₂ = ${pt.cO2Mpl.toFixed(2)} mol/m³`
        : '';
      $('d-err').textContent = formatPct(pt.maxBalErr);
    } else if (fid === 'h2o') {
      $('d-deff-lbl').textContent = '峰值水饱和 s_w';
      $('d-flux-lbl').textContent = '饱和阈值 c_sat';
      $('d-err-lbl').textContent = '水通量误差';
      $('d-deff').textContent = `${(pt.maxSw * 100).toFixed(1)}%`;
      $('d-deff').title = typeof pt.inletSwFromBc === 'number'
        ? `入口 MPL/CL 边界贡献 ${(pt.inletSwFromBc * 100).toFixed(1)}% + CL 内部新增 ${(pt.deltaSwInternal * 100).toFixed(2)}%（本征常入口基准 ${(pt.intrinsicMaxSw * 100).toFixed(1)}%）`
        : '';
      $('d-flux').textContent = `${pt.cSat.toFixed(1)} mol/m³`;
      $('d-err').textContent = formatPct(pt.h2oBalErr);
    } else if (fid === 'electron') {
      $('d-deff-lbl').textContent = '电子压降 Δφ_s';
      $('d-flux-lbl').textContent = '反应电流 i';
      $('d-err-lbl').textContent = '电子守恒误差';
      $('d-deff').textContent = `${pt.electronDropMv.toFixed(2)} mV`;
      $('d-flux').textContent = `${pt.currentAcm2.toFixed(2)} A/cm²`;
      $('d-err').textContent = formatPct(pt.eBalErr);
    } else {
      $('d-deff-lbl').textContent = '质子压降 Δφ_m';
      $('d-flux-lbl').textContent = 'PEM 驱动 φ_m';
      $('d-err-lbl').textContent = '质子守恒误差';
      $('d-deff').textContent = `${pt.protonDropMv.toFixed(1)} mV`;
      $('d-flux').textContent = `${pt.phiMPem.toFixed(2)} V`;
      $('d-err').textContent = formatPct(pt.hBalErr);
    }
    return;
  }

  if (fid === 'o2') {
    $('d-deff-lbl').textContent = '端电压 / 电流';
    $('d-flux-lbl').textContent = '脊下 O₂ 衰减';
    $('d-err-lbl').textContent = '四场守恒误差';
    $('d-deff').textContent = `${pt.vCell.toFixed(2)}V · ${pt.currentAcm2.toFixed(2)}A`;
    $('d-flux').textContent = `-${pt.ribO2DropPct.toFixed(1)}%`;
    $('d-err').textContent = formatPct(pt.maxBalErr);
  } else if (fid === 'h2o') {
    $('d-deff-lbl').textContent = '脊下水饱和 s_w';
    $('d-flux-lbl').textContent = '峰值 s_w';
    $('d-err-lbl').textContent = '水通量误差';
    $('d-deff').textContent = `${(pt.underRibClSw * 100).toFixed(1)}%`;
    $('d-flux').textContent = `${(pt.maxSw * 100).toFixed(1)}%`;
    $('d-err').textContent = formatPct(pt.h2oBalErr);
  } else if (fid === 'electron') {
    $('d-deff-lbl').textContent = '电子/接触损失';
    $('d-flux-lbl').textContent = '输出功率 P';
    $('d-err-lbl').textContent = '电子守恒误差';
    $('d-deff').textContent = `${(pt.losses.etaOhmElectron * 1000).toFixed(0)} mV`;
    $('d-flux').textContent = `${pt.powerWcm2.toFixed(2)} W/cm²`;
    $('d-err').textContent = formatPct(pt.eBalErr);
  } else {
    $('d-deff-lbl').textContent = '质子欧姆损失';
    $('d-flux-lbl').textContent = '活化极化 η_act';
    $('d-err-lbl').textContent = '质子守恒误差';
    $('d-deff').textContent = `${(pt.losses.etaOhmProton * 1000).toFixed(0)} mV`;
    $('d-flux').textContent = `${(pt.losses.etaAct * 1000).toFixed(0)} mV`;
    $('d-err').textContent = formatPct(pt.hBalErr);
  }
}

function normalizePolarizationPoints(bundle) {
  if (!bundle || bundle.points.length < 2) return [];
  return bundle.points.map((pt) => {
    if (pt.losses) return pt;
    const eRev = pt.eRev || 1.177;
    const totalDrop = Math.max(0.01, eRev - pt.vCell);
    const etaOhmProton = Math.max(0, (pt.protonDropMv || 0) / 1000 + pt.currentAcm2 * 0.013);
    const etaOhmElectron = Math.max(0, (pt.electronDropMv || 0) / 1000 + pt.currentAcm2 * 0.032);
    const etaConc = Math.max(0, Math.min(totalDrop * 0.45, (pt.maxSw || 0) * 0.12 + Math.max(0, pt.phiMPem - 0.48) * 0.45));
    const etaAct = Math.max(0, totalDrop - etaOhmProton - etaOhmElectron - etaConc);
    return {
      ...pt,
      ribO2DropPct: pt.ribO2DropPct ?? 0,
      losses: { etaAct, etaOhmProton, etaOhmElectron, etaConc },
    };
  });
}

function updatePolarizationSection() {
  const bundle = state.mpBundle;
  const hasCurve = bundle && bundle.modelId === structure?.modelId && bundle.points.length >= 2;
  $('panel-04').hidden = !hasCurve;
  if (!hasCurve) return;
  const pts = normalizePolarizationPoints(bundle);
  polarizationPanel.setData(pts, Math.min(state.opPointIdx, pts.length - 1));
  const label = bundle.modelId === 'overview'
    ? '全栈跨层（双极板 + GDL + MPL + CL + PEM）6 工况极化曲线'
    : 'CL 催化层原生尺度（Δx = 5 nm）四场耦合 6 工况极化曲线';
  $('p04-meta').textContent = `${label} · 点击工况点或播放加载过程联动上方 03 区`;
}

/**
 * Smoothly interpolate 3D field bytes & 1D curve between adjacent polarization operating points
 * during Section 04 continuous "▶ 播放加载过程" playback!
 */
function applyInterpolatedLoadPoint(floatIdx) {
  const bundle = state.mpBundle;
  if (!bundle || bundle.modelId !== structure?.modelId || bundle.points.length < 2) return;
  const pts = bundle.points;
  const clamped = Math.max(0, Math.min(pts.length - 1, floatIdx));
  const i0 = Math.floor(clamped);
  const i1 = Math.min(pts.length - 1, i0 + 1);
  const t = clamped - i0;

  const p0 = pts[i0];
  const p1 = pts[i1];
  const fid = state.fieldId;
  const f0 = p0.fields[fid];
  const f1 = p1.fields[fid];
  const spec = getFieldSpec(fid);

  if (!f0?.bytes || !f1?.bytes) return;
  const N = f0.bytes.length;
  if (!state.blendScratch || state.blendScratch.length !== N) {
    state.blendScratch = new Uint8Array(N);
  }
  const out = state.blendScratch;
  const a = f0.bytes;
  const b = f1.bytes;
  const oneMinusT = 1 - t;
  for (let i = 0; i < N; i += 1) {
    out[i] = Math.round(a[i] * oneMinusT + b[i] * t);
  }

  const blendArr = (arrA, arrB) => {
    if (!arrA || !arrB) return arrA || null;
    const res = new Array(arrA.length);
    for (let x = 0; x < arrA.length; x += 1) {
      const va = arrA[x];
      const vb = arrB[x];
      res[x] = (va !== null && vb !== null && Number.isFinite(va) && Number.isFinite(vb))
        ? va * oneMinusT + vb * t
        : (va ?? vb ?? null);
    }
    return res;
  };

  const vMin = f0.vMin * oneMinusT + f1.vMin * t;
  const vMax = f0.vMax * oneMinusT + f1.vMax * t;
  const vCell = p0.vCell * oneMinusT + p1.vCell * t;
  const cur = p0.currentAcm2 * oneMinusT + p1.currentAcm2 * t;

  fieldView.setFieldData(out);
  const refLine = fid === 'h2o' && p0.cSat ? { value: p0.cSat, label: `c_sat=${p0.cSat}` } : null;
  profileChart.update(structure, fid, {
    primary: blendArr(f0.profile.primary, f1.profile.primary),
    secondary: blendArr(f0.profile.secondary, f1.profile.secondary),
  }, f0.profileLabels, { vMin, vMax, unit: f0.unit }, refLine);
  updateColorbar(spec, vMin, vMax, f0.unit);
  polarizationPanel.setInterpolated(clamped);

  const activePt = t < 0.5 ? p0 : p1;
  updateDiagnosticsSteady(bundle, activePt);
  $('val-03-time').textContent = `加载演化 · ${vCell.toFixed(2)}V · ${cur.toFixed(2)} A/cm² (${activePt.label})`;
  $('field-status-pill').innerHTML = `<b>${spec.label}</b> · 连续加载演化（${vCell.toFixed(2)}V · ${cur.toFixed(2)} A/cm²）`;
}

async function ensureTransientForActiveSpecies() {
  if (!structure) return null;
  const fid = state.fieldId;
  if (fid === 'proton' && (structure.modelId === 'gdl' || structure.modelId === 'mpl' || structure.modelId === 'ptl')) return null;
  if (state.transientBundles[fid] !== undefined) return state.transientBundles[fid];
  const token = state.cacheLoadToken;
  const bundle = await loadTransientCache(structure.modelId, fid, state.size, state.seed);
  if (token !== state.cacheLoadToken) return null;
  state.transientBundles[fid] = bundle;
  return bundle;
}

async function ensureTwoPhaseForActiveModel() {
  if (!structure) return null;
  if (state.twoPhaseBundle !== undefined && state.twoPhaseBundle?.modelId === structure.modelId) {
    return state.twoPhaseBundle;
  }
  const token = state.cacheLoadToken;
  const bundle = await loadTwoPhaseCache(structure.modelId, state.size);
  if (token !== state.cacheLoadToken) return null;
  state.twoPhaseBundle = bundle;
  return bundle;
}

async function setFieldMode(nextMode, { autoPlay = false } = {}) {
  stopLoadRamp();
  state.playingTrans = false;
  $('btn-03-play').textContent = '▶ 播放演化';

  if (nextMode === 'twophase') {
    const bundle = await ensureTwoPhaseForActiveModel();
    if (!bundle) {
      if (fieldView.isTwoPhase()) fieldView.exitTwoPhaseScene({ fitCam: true });
      state.fieldMode = 'steady';
      updateFieldSection();
      return;
    }
    if (!bundle.coupledO2) state.fieldId = 'h2o';
    else if (state.fieldId !== 'o2' && state.fieldId !== 'h2o') state.fieldId = 'h2o';
    state.fieldMode = 'twophase';
    state.tpFrameIdx = autoPlay ? 0 : bundle.frames.length - 1;
    const initFr = bundle.frames[state.tpFrameIdx];
    fieldView.setTwoPhaseScene(bundle, initFr.bytes, {
      fitCam: true,
      initialO2Bytes: initFr.o2Bytes || null,
    });
    updateFieldSection();
    if (autoPlay) {
      state.playingTrans = true;
      state.transLastTick = performance.now();
      $('btn-03-play').textContent = '⏸ 暂停演化';
    }
    return;
  }

  if (fieldView.isTwoPhase()) {
    fieldView.exitTwoPhaseScene({ fitCam: true });
  }

  if (nextMode === 'transient') {
    const bundle = await ensureTransientForActiveSpecies();
    if (!bundle) {
      state.fieldMode = 'steady';
      updateFieldSection();
      return;
    }
    state.fieldMode = 'transient';
    state.transFrameIdx = autoPlay ? 0 : bundle.frames.length - 1;
    updateFieldSection();
    if (autoPlay) {
      state.playingTrans = true;
      state.transLastTick = performance.now();
      $('btn-03-play').textContent = '⏸ 暂停演化';
    }
  } else {
    state.fieldMode = 'steady';
    updateFieldSection();
  }
}

function applyTwoPhaseFrame(frameIdx) {
  const bundle = state.twoPhaseBundle;
  if (!bundle || !bundle.frames.length || bundle.modelId !== structure?.modelId) return;
  const idx = Math.max(0, Math.min(bundle.frames.length - 1, Math.round(frameIdx)));
  state.tpFrameIdx = idx;
  const frame = bundle.frames[idx];
  const isCoupled = Boolean(bundle.coupledO2);
  const cIn = bundle.cO2In || 7.354;

  $('rng-03-frame').max = bundle.frames.length - 1;
  $('rng-03-frame').value = idx;
  if (isCoupled) {
    const dropTxt = typeof frame.o2DropPct === 'number' ? ` · O₂ -${frame.o2DropPct.toFixed(1)}%` : '';
    $('val-03-time').textContent = `${frame.luLabel} (${idx + 1}/${bundle.frames.length})${dropTxt}`;
  } else {
    $('val-03-time').textContent = `液态水两相流 · ${frame.luLabel} (${idx + 1}/${bundle.frames.length})`;
  }
  fieldView.setTwoPhaseFrame(frame.bytes, frame.o2Bytes || null);

  const satPctArr = frame.primary.map((v) => (v === null ? null : Number((v * 100).toFixed(1))));
  const o2PctArr = (isCoupled && frame.o2Profile)
    ? frame.o2Profile.map((v) => (v === null ? null : Number(((v / cIn) * 100).toFixed(1))))
    : null;
  profileChart.update(
    {
      modelId: 'twophase',
      sourceModelId: bundle.modelId,
      L: bundle.L,
      dx: bundle.dx,
      zones: { xBuf1: bundle.xBuf1, xMpl0: bundle.xMpl0 },
    },
    'h2o',
    { primary: satPctArr, secondary: o2PctArr },
    o2PctArr
      ? { primary: '含水 S_w (%)', secondary: '氧浓度 O₂/c_in (%)' }
      : { primary: '沿厚度含水饱和度 S_w (%)' },
    { vMin: 0, vMax: 100, unit: '%' },
  );

  const isQuasiSteady = Boolean(frame.quasiSteady);

  if (isCoupled) {
    $('cb-title').textContent = '液态水(青) + 氧气 O₂ 气相云';
    $('cb-unit').textContent = `0–${cIn.toFixed(1)} mol/m³`;
    $('cb-bar').style.background = COLORBAR_GRADIENTS.o2;
    $('cb-ticks').innerHTML = `<span>0.0 (水淹缺氧)</span><span>${(cIn * 0.5).toFixed(1)}</span><span>${cIn.toFixed(1)} (富氧) · 青=液水</span>`;

    $('d-deff-lbl').textContent = '含水饱和度 S_w';
    $('d-flux-lbl').textContent = '水淹致 O₂ 衰减';
    $('d-err-lbl').textContent = '控制工况 / 状态';
    $('d-deff').textContent = `${(frame.totalSat * 100).toFixed(1)}%`;
    $('d-flux').textContent = `-${(frame.o2DropPct ?? 0).toFixed(1)}%`;
    const isLim = frame.controlRegime === 'limiting-ceiling';
    const retPct = typeof frame.currentRetentionPct === 'number'
      ? frame.currentRetentionPct
      : Math.max(0, 100 - (frame.fluxDropPct ?? 0));
    const pdeNote = typeof frame.o2TransportDropPct === 'number'
      ? `（纯PDE输运 -${frame.o2TransportDropPct.toFixed(1)}%，含液占+3.56%等温稀释 -${(frame.o2DropPct ?? 0).toFixed(1)}%）`
      : '';
    const lg = frame.ledger;
    const ledNote = lg
      ? ` · 台账误差 O₂ ${(lg.o2BalErr * 100).toFixed(2)}% / 液水质量 ${(lg.waterMassBalErr * 100).toFixed(2)}%`
      : '';
    $('d-flux').title = `多孔区 O₂ ${bundle.dryMeanO2 ?? '—'} → ${frame.meanO2 ?? '—'} mol/m³ ${pdeNote} · ${isLim ? '触顶限流' : '恒流代偿'} I=${retPct.toFixed(1)}% (λ=×${frame.lambdaScale ?? 1})${ledNote}`;
    $('d-err').textContent = isLim
      ? `${isQuasiSteady ? '准稳态' : '触顶'} · I=${retPct.toFixed(0)}%`
      : isQuasiSteady
        ? '恒流准稳态'
        : frame.breakthrough
          ? '恒流成滴'
          : '恒流指进中';
    $('d-err').title = isLim
      ? `已达反应驱动倍率上限 λ_max=${bundle.lambdaMax ?? '—'}，当前耗氧通量保持率为干态的 ${retPct.toFixed(1)}%（限流衰减区，非恒流）`
      : `恒流控制区，当前耗氧通量保持率 ${retPct.toFixed(1)}%`;

    const angleTxt = bundle.modelId === 'ptl' ? '120°/135°' : `θ=${bundle.contactAngleDeg}°`;
    const meanTxt = typeof frame.meanO2 === 'number' ? ` · O₂ ${frame.meanO2.toFixed(2)}` : '';
    const regTxt = isLim ? ` · 触顶 I=${retPct.toFixed(0)}%` : '';
    $('field-status-pill').innerHTML = `<b>水-氧耦合 (${angleTxt})</b> · ${frame.luLabel}${meanTxt}${regTxt}`;
  } else {
    $('cb-title').textContent = '液相体积分数 ρ_w / (ρ_w + ρ_a)';
    $('cb-unit').textContent = '等值面 0.50';
    $('cb-bar').style.background = 'linear-gradient(90deg, rgb(236,242,247) 0%, rgb(165,224,242) 45%, rgb(10,204,238) 55%, rgb(3,115,156) 100%)';
    $('cb-ticks').innerHTML = '<span>0.00 (气相)</span><span>0.50 (相界面)</span><span>1.00 (液态水)</span>';

    $('d-deff-lbl').textContent = '总含水饱和度 S_w';
    $('d-flux-lbl').textContent = '气-液界面比';
    $('d-err-lbl').textContent = '突破状态';
    $('d-deff').textContent = `${(frame.totalSat * 100).toFixed(1)}%`;
    $('d-flux').textContent = `${(frame.gasLiquidRatio * 100).toFixed(1)}%`;
    $('d-flux').title = '';
    $('d-err').textContent = isQuasiSteady
      ? '动态准稳态'
      : frame.breakthrough
        ? '界面突破成滴'
        : '孔隙指进中';

    if (bundle.modelId === 'ptl') {
      $('field-status-pill').innerHTML = `<b>PTL 两相流 (120°/135°)</b> · ${frame.luLabel}`;
    } else {
      $('field-status-pill').innerHTML = `<b>两相流 (θ=${bundle.contactAngleDeg}°)</b> · ${frame.luLabel}`;
    }
  }
}

function applyTransientFrame(frameIdx) {
  const bundle = state.transientBundles[state.fieldId];
  if (!bundle || !bundle.frames.length || bundle.modelId !== structure?.modelId) return;
  const idx = Math.max(0, Math.min(bundle.frames.length - 1, Math.round(frameIdx)));
  state.transFrameIdx = idx;
  const frame = bundle.frames[idx];
  const spec = getFieldSpec(state.fieldId);

  $('rng-03-frame').max = bundle.frames.length - 1;
  $('rng-03-frame').value = idx;
  const progTxt = typeof frame.prog === 'number'
    ? ` · ${frame.prog.toFixed(1)}%`
    : '';
  $('val-03-time').textContent = `${spec.label} · ${frame.timeLabel} (${idx + 1}/${bundle.frames.length})${progTxt}`;
  fieldView.setFieldData(frame.bytes);
  const refLine = state.fieldId === 'h2o' && bundle.cSat ? { value: bundle.cSat, label: `c_sat=${bundle.cSat}` } : null;
  profileChart.update(structure, state.fieldId, frame, bundle.profileLabels, {
    vMin: bundle.vMin, vMax: bundle.vMax, unit: bundle.unit || spec.unit,
  }, refLine);
  updateColorbar(spec, bundle.vMin, bundle.vMax, bundle.unit || spec.unit);
  $('field-status-pill').innerHTML = `<b>${spec.label}</b> · 瞬态演化（${frame.timeLabel}${progTxt}）`;
}

function updateFieldSection() {
  if (!structure) return;
  const spec = getFieldSpec(state.fieldId);
  renderSpeciesTabs();

  const axis = $('sel-03-axis').value;
  const activeDims = (state.fieldMode === 'twophase' && state.twoPhaseBundle)
    ? state.twoPhaseBundle
    : structure;
  const maxPos = (axis === 'x' ? activeDims.L : axis === 'y' ? activeDims.H : activeDims.W) - 1;
  $('rng-03-pos').max = maxPos;
  const pos = Math.min(maxPos, Number($('rng-03-pos').value));
  $('rng-03-pos').value = pos;
  $('val-03-pos').textContent = String(pos);

  const solidOp = Number($('rng-03-solid-op').value);
  $('val-03-solid-op').textContent = `${Math.round(solidOp * 100)}%`;

  fieldView.setOptions({
    fieldId: state.fieldId,
    showSolids: $('chk-03-solids').checked,
    showWater: $('chk-03-water').checked,
    showO2Overlay: $('chk-03-o2ov').checked,
    solidOpacity: solidOp,
    sliceEnabled: $('chk-03-slice').checked,
    sliceAxis: axis,
    slicePos: pos,
  });

  const isWaterOrO2 = state.fieldId === 'h2o' || state.fieldId === 'o2';
  const noProton = state.fieldId === 'proton' && (structure.modelId === 'gdl' || structure.modelId === 'mpl' || structure.modelId === 'ptl');
  const canTransient = !noProton && (state.size === 'demo' || state.size === 'gpu') && Number(state.seed) === 42;
  const canTwoPhase = isWaterOrO2 && ['overview', 'ptl', 'gdl', 'mpl', 'cl'].includes(structure.modelId);
  $('btn-fmode-transient').disabled = !canTransient;
  $('btn-fmode-twophase').hidden = !isWaterOrO2;
  $('btn-fmode-twophase').disabled = !canTwoPhase;
  $('btn-fmode-twophase').title = '真实 3D D3Q19 Shan-Chen 液态水 + 共网格氧气 O₂ 双向耦合演化（同时显示液滴阻塞与氧气衰减）';

  const metaBySpecies = {
    o2: 'WebGL2 三维体渲染 · 四场耦合稳态 / 孔隙氧气扩散瞬态 / 水-氧双向耦合',
    h2o: 'WebGL2 三维体渲染 · 稳态水分布 / 传递瞬态 / 水-氧双向耦合',
    electron: 'WebGL2 三维体渲染 · 固相电子电势 φ_s 稳态 / 传导瞬态',
    proton: 'WebGL2 三维体渲染 · 质子电势 φ_m 稳态 / 传导瞬态',
  };
  $('p03-meta').textContent = metaBySpecies[state.fieldId] || metaBySpecies.o2;

  if (state.fieldMode === 'transient' && !canTransient) state.fieldMode = 'steady';
  if (state.fieldMode === 'twophase' && !canTwoPhase) {
    if (fieldView.isTwoPhase()) fieldView.exitTwoPhaseScene({ fitCam: true });
    state.fieldMode = 'steady';
  }

  document.querySelectorAll('#fmode-tabs .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.fmode === state.fieldMode);
  });

  const activeTrans = state.transientBundles[state.fieldId];
  const isTransient = state.fieldMode === 'transient' && !!activeTrans && activeTrans.modelId === structure.modelId;
  const isTwoPhase = state.fieldMode === 'twophase' && !!state.twoPhaseBundle && state.twoPhaseBundle.modelId === structure.modelId;
  $('transient-controls').hidden = !(isTransient || isTwoPhase);
  const showCoupledToggles = isTwoPhase && Boolean(state.twoPhaseBundle?.coupledO2);
  $('lbl-03-water').hidden = !showCoupledToggles;
  $('lbl-03-o2ov').hidden = !showCoupledToggles;

  if (isTwoPhase) {
    applyTwoPhaseFrame(state.tpFrameIdx);
    const b = state.twoPhaseBundle;
    const angleTxt = b.modelId === 'ptl' ? '120°/135°' : `θ=${b.contactAngleDeg}°`;
    const gpuTag = b.gpuVoxels ? ` · GPU ${(b.gpuVoxels / 1e6).toFixed(2)}M` : '';
    if (b.coupledO2) {
      const alphaPct = typeof b.alphaVap === 'number' ? `${(b.alphaVap * 100).toFixed(2)}%` : '3.56%';
      $('case-pill').textContent = `水-氧双向耦合 · ${angleTxt}${gpuTag}`;
      $('field-info-card').innerHTML = `<strong>${b.title}</strong>：${b.subtitle}<code>∇·(-D(φ_w)∇u + u_g·u) + k_eff(φ_w)·u = 0（单一反应率守恒 · 200×液相阻断 + 守恒迎风对流 + 348K等温稀释 ${alphaPct}）</code><code>源码对照：tools/gpu_solve_coupled_w_o2.py / src/visual/field-view.js</code>`;
    } else {
      $('case-pill').textContent = `Shan-Chen · ${angleTxt}${gpuTag}`;
      $('field-info-card').innerHTML = `<strong>${b.title}</strong>：${b.subtitle}<code>D3Q19 Shan-Chen: F_int = -G₁₂·ρ_a·Σw_q·ρ_b·e_q，F_ads = -G_w·ρ·Σw_q·s·e_q (${angleTxt})</code><code>源码对照：twophase-sc.js / cuda/pemfc_twophase_sc_lbm.cu</code>`;
    }
    return;
  }

  if (state.importedGpu && state.importedGpu.modelId === structure.modelId && state.importedGpu.fields[state.fieldId]) {
    const gf = state.importedGpu.fields[state.fieldId];
    fieldView.setFieldData(gf.bytes);
    profileChart.update(structure, state.fieldId, gf.profile, gf.profileLabels, { vMin: gf.vMin, vMax: gf.vMax, unit: spec.unit });
    updateColorbar(spec, gf.vMin, gf.vMax, spec.unit);
    $('val-03-time').textContent = `外部 GPU 导入 · ${state.importedGpu.source} (${state.importedGpu.steps} 步)`;
    $('field-status-pill').innerHTML = `<b>${spec.label}</b> · 已加载外部 CUDA GPU 结果`;
    $('case-pill').textContent = `GPU 实算：${state.importedGpu.source}`;
  } else if (isTransient) {
    applyTransientFrame(state.transFrameIdx);
    const gpuTag = activeTrans?.gpuVoxels ? `GPU ${(activeTrans.gpuVoxels / 1e6).toFixed(2)}M格 · ` : '';
    $('case-pill').textContent = `${gpuTag}传递瞬态 · 切「稳态四场」看极化`;
    if (state.mpBundle && state.mpBundle.modelId === structure.modelId) {
      const pts = state.mpBundle.points;
      const pt = pts[Math.min(state.opPointIdx, pts.length - 1)] || pts[0];
      updateDiagnosticsSteady(state.mpBundle, pt);
    }
  } else if (state.mpBundle && state.mpBundle.modelId === structure.modelId) {
    const pts = state.mpBundle.points;
    const pt = pts[Math.min(state.opPointIdx, pts.length - 1)] || pts[0];
    const fData = pt.fields[state.fieldId];

    if (!noProton && fData?.bytes) {
      fieldView.setFieldData(fData.bytes);
      const refLine = state.fieldId === 'h2o' && pt.cSat ? { value: pt.cSat, label: `c_sat=${pt.cSat}` } : null;
      profileChart.update(structure, state.fieldId, fData.profile, fData.profileLabels, {
        vMin: fData.vMin, vMax: fData.vMax, unit: fData.unit,
      }, refLine);
      updateColorbar(spec, fData.vMin, fData.vMax, fData.unit);
      const ptLabel = pt.vCell ? `${pt.label} (${pt.vCell.toFixed(2)}V · ${pt.currentAcm2.toFixed(2)} A/cm²)` : pt.label;
      $('val-03-time').textContent = `稳态收敛 · ${ptLabel} · 误差 ${formatPct(pt.maxBalErr)}`;
      $('field-status-pill').innerHTML = `<b>${spec.label}</b> · 稳态四场耦合（${ptLabel}）`;
    } else {
      profileChart.update(structure, state.fieldId, null);
      updateColorbar(spec, 0, 0.4, 'V');
      $('val-03-time').textContent = `${structure.modelId === 'ptl' ? 'GDL + MPL (PTL)' : structure.modelId.toUpperCase()} 不含离聚物/质子膜，不传导 H⁺`;
      $('field-status-pill').innerHTML = `<b>${spec.label}</b> · 该层无质子传导相（请切至总览或 CL）`;
    }
    $('case-pill').textContent = `四场收敛：T=348K · RH=90% · 守恒误差 ${formatPct(pt.maxBalErr)}`;
    updateDiagnosticsSteady(state.mpBundle, pt);
  } else {
    $('val-03-time').textContent = '当前参数/大尺寸无预计算缓存（默认演示尺寸+种子42已预算四场收敛）';
    $('field-status-pill').innerHTML = `<b>${spec.label}</b> · 全模型 3D 传导相预览`;
    profileChart.update(structure, state.fieldId, null);
    updateColorbar(spec, 0, state.fieldId === 'o2' ? 7.354 : 1.0, spec.unit);
  }

  if (isTransient && activeTrans?.t50Label && activeTrans?.t90Label) {
    $('field-info-card').innerHTML = `<strong>${spec.label} 物理时间步瞬态</strong>：${spec.summary}（物理响应时间 t₅₀=${activeTrans.t50Label}，t₉₀=${activeTrans.t90Label}，终点=${activeTrans.endTimeLabel}；储存项：${activeTrans.storageDesc || '物理孔隙/双电层容积'}）<code>${spec.equation}</code><code>源码对照：${spec.sourceRef}</code>`;
  } else {
    $('field-info-card').innerHTML = `<strong>${spec.label} 传质/传导机制</strong>：${spec.summary}<code>${spec.equation}</code><code>源码对照：${spec.sourceRef}</code>`;
  }
}

async function refreshCachesForActiveModel() {
  const token = ++state.cacheLoadToken;
  state.mpBundle = null;
  state.transientBundles = {};
  state.importedGpu = null;
  state.playingTrans = false;
  stopLoadRamp();
  $('btn-03-play').textContent = '▶ 播放演化';
  $('val-03-time').textContent = '加载四场收敛数据...';

  const [mp, initTrans, tp] = await Promise.all([
    loadMultiphysicsCache(state.modelId, state.size, state.seed),
    loadTransientCache(state.modelId, state.fieldId, state.size, state.seed),
    state.fieldMode === 'twophase' ? loadTwoPhaseCache(state.modelId, state.size) : Promise.resolve(null),
  ]);
  if (token !== state.cacheLoadToken) return;

  state.mpBundle = mp;
  state.transientBundles[state.fieldId] = initTrans;
  if (mp) state.opPointIdx = mp.defaultPointIdx ?? 0;
  if (initTrans && initTrans.frames.length > 0) state.transFrameIdx = initTrans.frames.length - 1;
  if (state.fieldMode === 'twophase' && tp) {
    state.twoPhaseBundle = tp;
    if (!tp.coupledO2) state.fieldId = 'h2o';
    else if (state.fieldId !== 'o2' && state.fieldId !== 'h2o') state.fieldId = 'h2o';
    state.tpFrameIdx = 0;
    fieldView.setTwoPhaseScene(tp, tp.frames[0].bytes, {
      fitCam: true,
      initialO2Bytes: tp.frames[0].o2Bytes || null,
    });
    state.playingTrans = true;
    state.transLastTick = performance.now();
    $('btn-03-play').textContent = '⏸ 暂停演化';
  }
  updatePolarizationSection();
  updateFieldSection();
}

async function loadActiveModel({ resetCamera = true } = {}) {
  const mToken = ++state.modelLoadToken;
  state.playingBuild = false;
  state.buildAnim = null;
  state.playingMicro = false;
  state.microAnim = null;
  state.playingTrans = false;
  stopLoadRamp();
  $('btn-build-play').textContent = '▶ 播放构建';
  $('btn-micro-play').textContent = '▶ 播放子步';
  $('btn-03-play').textContent = '▶ 播放演化';
  state.hiddenPhases = new Set();
  state.microSolver = null;
  state.microSolverKey = null;
  const keepTwoPhase = (state.fieldId === 'h2o' || state.fieldId === 'o2') && state.fieldMode === 'twophase';
  state.mpBundle = null;
  state.transientBundles = {};
  state.twoPhaseBundle = null;
  state.importedGpu = null;
  state.fieldMode = keepTwoPhase ? 'twophase' : 'steady';

  ['clip-x', 'clip-y', 'clip-z'].forEach((id) => {
    $(id).value = '1';
    $(`${id}-val`).textContent = '100%';
  });

  if (state.size === 'gpu' && Number(state.seed) === 42) {
    $('grid-meta').textContent = '加载 RTX 4070 GPU 论文级网格...';
    const gpuStruct = await loadGpuStructureCache(state.modelId);
    if (mToken !== state.modelLoadToken) return;
    structure = gpuStruct || getOrBuildStructure(state.modelId, 'demo', state.seed);
  } else {
    structure = getOrBuildStructure(state.modelId, state.size === 'gpu' ? 'demo' : state.size, state.seed);
  }
  const spec = MODEL_SPECS[state.modelId];

  const isOverview = state.modelId === 'overview';
  $('btn-mode-step').disabled = isOverview;
  $('btn-mode-step').title = isOverview
    ? '总览为均匀化宏观尺度；切至 GDL+MPL / CL 分区可进入 5×5×5 局部 6 子步解剖'
    : '进入 5×5×5 局部格点 6 子步时间步剖析（迁移/反弹/共轭/反应/碰撞）';
  if (isOverview && state.viewMode === 'step') state.viewMode = 'build';

  document.querySelectorAll('#model-tabs .seg-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.model === state.modelId);
  });
  $('p01-title').textContent = `三维离散体素格点 · ${spec.label}`;
  const isGpuStruct = Boolean(structure.gpuVoxels);
  const totalN = isGpuStruct ? structure.gpuVoxels : (structure.L * structure.H * structure.W);
  if (isGpuStruct) {
    $('grid-meta').textContent =
      `GPU 实算 ${structure.gpuL}×${structure.gpuH}×${structure.gpuW} (${(structure.gpuVoxels / 1e6).toFixed(2)}M 格 · Δx=${formatLength(structure.gpuDx)}) · 孔隙率 ${(structure.porosity * 100).toFixed(1)}%`;
  } else {
    $('grid-meta').textContent =
      `${structure.L} × ${structure.H} × ${structure.W} · Δx = ${spec.dxLabel} · 孔隙率 ${(structure.porosity * 100).toFixed(1)}%`;
  }

  voxelView.setStructure(structure, { resetCamera });
  fieldView.setStructure(structure);

  const midY = Math.floor(structure.H / 2);
  $('sel-03-axis').value = 'y';
  $('rng-03-pos').max = structure.H - 1;
  $('rng-03-pos').value = midY;
  $('val-03-pos').textContent = String(midY);

  const finalSolidStage = structure.stages[structure.stages.length - 1].name === 'tau'
    ? structure.stages.length - 2
    : structure.stages.length - 1;
  applyStage(finalSolidStage, 1);

  renderPhaseLegend();
  renderScaleCard();
  setViewMode('build');
  updateSelection(findRepresentativeVoxel(structure));
  updatePolarizationSection();
  updateFieldSection();

  const st = voxelView.stats();
  $('d-voxels').textContent = totalN >= 1e6 ? `${(totalN / 1e6).toFixed(2)}M` : `${(totalN / 1e3).toFixed(1)}k`;
  $('d-por').textContent = `${(structure.porosity * 100).toFixed(1)}%`;
  $('d-quads').textContent = `${((st.opaqueQuads + st.transQuads) / 1e3).toFixed(1)}k`;

  const physSize = `${formatLength(structure.L * structure.dx)} × ${formatLength(structure.H * structure.dx)} × ${formatLength(structure.W * structure.dx)}`;
  const modeLbl = isGpuStruct ? `RTX 4070 论文级 (${(totalN / 1e6).toFixed(2)}M 格)` : `标准尺寸 (${(totalN / 1e3).toFixed(1)}k 格)`;
  $('footer-spec').innerHTML = `当前模型：<strong>${spec.label}</strong> · <strong>${modeLbl}</strong> · 物理域 <strong>${physSize}</strong> · 种子 <strong>${state.seed}</strong>`;
  document.body.dataset.ready = 'true';

  refreshCachesForActiveModel();
}

// =========================================================================
// BUILD ANIMATION & CUDA .dat EXPORT / GPU RESULT IMPORT
// =========================================================================
function startStageAnim(stageIdx) {
  const st = structure.stages[stageIdx];
  const dur = (st.name === 'empty' || st.name === 'tau') ? 0 : 1600 / state.speed;
  if (dur <= 0) {
    applyStage(stageIdx, 1);
    state.buildAnim = null;
  } else {
    applyStage(stageIdx, 0);
    state.buildAnim = { start: performance.now(), duration: dur };
  }
}

function advanceBuildStep() {
  if (state.buildAnim) {
    applyStage(state.stageIdx, 1);
    state.buildAnim = null;
    return;
  }
  const next = state.stageIdx + 1 < structure.stages.length ? state.stageIdx + 1 : 0;
  startStageAnim(next);
}

function triggerDownload(filename, text) {
  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$('btn-export').addEventListener('click', () => {
  if (!structure) return;
  const spec = EXPORT_SPECS[structure.modelId];
  triggerDownload(spec.phaseFilename, serializePhaseDat(structure));
  if (structure.poreSize && spec.poreFilename) {
    setTimeout(() => triggerDownload(spec.poreFilename, serializePoreSizeDat(structure)), 250);
  }
});

$('btn-import-gpu').addEventListener('click', () => $('inp-gpu-files').click());
$('inp-gpu-files').addEventListener('change', async (e) => {
  const files = e.target.files;
  if (!files || files.length === 0) return;
  try {
    const parsed = await parseImportedGpuFiles(files, structure);
    stopLoadRamp();
    state.importedGpu = parsed;
    state.fieldMode = 'steady';
    updateFieldSection();
  } catch (err) {
    alert(`导入失败：${err.message}`);
  } finally {
    e.target.value = '';
  }
});

// =========================================================================
// EVENT WIRING
// =========================================================================
$('model-tabs').addEventListener('click', (e) => {
  const btn = e.target.closest('[data-model]');
  if (!btn || btn.dataset.model === state.modelId) return;
  state.modelId = btn.dataset.model;
  loadActiveModel({ resetCamera: true });
});

$('vmode-tabs').addEventListener('click', (e) => {
  const btn = e.target.closest('[data-vmode]');
  if (!btn || btn.disabled || btn.dataset.vmode === state.viewMode) return;
  setViewMode(btn.dataset.vmode);
});

$('fmode-tabs').addEventListener('click', (e) => {
  const btn = e.target.closest('[data-fmode]');
  if (!btn || btn.hidden || btn.disabled || btn.dataset.fmode === state.fieldMode) return;
  const fm = btn.dataset.fmode;
  setFieldMode(fm, { autoPlay: fm === 'transient' || fm === 'twophase' });
});

$('btn-pol-play').addEventListener('click', () => {
  if (!state.mpBundle || state.mpBundle.points.length < 2) return;
  if (state.playingLoadRamp) {
    stopLoadRamp();
    state.opPointIdx = Math.round(state.loadRampPos);
    polarizationPanel.setActiveIndex(state.opPointIdx);
    updateFieldSection();
    return;
  }
  if (fieldView.isTwoPhase()) fieldView.exitTwoPhaseScene({ fitCam: true });
  state.playingTrans = false;
  $('btn-03-play').textContent = '▶ 播放演化';
  state.fieldMode = 'steady';
  state.importedGpu = null;
  state.playingLoadRamp = true;
  state.loadRampPos = 0;
  state.loadRampLastTick = performance.now();
  $('btn-pol-play').textContent = '⏸ 暂停加载';
  updateFieldSection();
  applyInterpolatedLoadPoint(0);
});

$('size-preset').addEventListener('change', (e) => {
  state.size = e.target.value;
  loadActiveModel({ resetCamera: true });
});

$('btn-regen').addEventListener('click', () => {
  state.seed = Math.max(1, Math.floor(Number($('inp-seed').value) || 42));
  structureCache.clear();
  loadActiveModel({ resetCamera: false });
});

$('stage-stepper').addEventListener('click', (e) => {
  const chip = e.target.closest('[data-stage]');
  if (!chip) return;
  state.playingBuild = false;
  $('btn-build-play').textContent = '▶ 播放构建';
  startStageAnim(Number(chip.dataset.stage));
});

$('btn-build-play').addEventListener('click', () => {
  state.playingBuild = !state.playingBuild;
  $('btn-build-play').textContent = state.playingBuild ? '⏸ 暂停' : '▶ 播放构建';
  if (state.playingBuild) {
    if (state.stageIdx >= structure.stages.length - 1 && !state.buildAnim) startStageAnim(1);
    else if (!state.buildAnim) advanceBuildStep();
  }
});
$('btn-build-step').addEventListener('click', () => {
  state.playingBuild = false;
  $('btn-build-play').textContent = '▶ 播放构建';
  advanceBuildStep();
});
$('btn-build-all').addEventListener('click', () => {
  state.playingBuild = false;
  state.buildAnim = null;
  $('btn-build-play').textContent = '▶ 播放构建';
  const lastSolid = structure.stages[structure.stages.length - 1].name === 'tau'
    ? structure.stages.length - 2
    : structure.stages.length - 1;
  applyStage(lastSolid, 1);
});

$('btn-micro-sub').addEventListener('click', () => {
  state.playingMicro = false;
  $('btn-micro-play').textContent = '▶ 播放子步';
  advanceMicroSubstep();
});
$('btn-micro-play').addEventListener('click', () => {
  state.playingMicro = !state.playingMicro;
  $('btn-micro-play').textContent = state.playingMicro ? '⏸ 暂停子步' : '▶ 播放子步';
  if (state.playingMicro && !state.microAnim) advanceMicroSubstep();
});
$('btn-micro-10').addEventListener('click', () => {
  const solver = ensureMicroSolver();
  if (!solver) return;
  state.playingMicro = false;
  state.microAnim = null;
  $('btn-micro-play').textContent = '▶ 播放子步';
  const i = state.selection.x + structure.L * (state.selection.y + structure.H * state.selection.z);
  state.microBeforeF = solver.node(i).f;
  solver.step(10);
  state.microSubstepName = 'collide';
  state.microAfterF = solver.node(i).f;
  syncMicroViewAndInspector();
});
$('btn-micro-reset').addEventListener('click', () => {
  state.playingMicro = false;
  state.microAnim = null;
  $('btn-micro-play').textContent = '▶ 播放子步';
  ensureMicroSolver({ forceReset: true });
  syncMicroViewAndInspector();
});
$('substep-stepper').addEventListener('click', (e) => {
  const chip = e.target.closest('[data-subidx]');
  if (!chip) return;
  const solver = ensureMicroSolver();
  if (!solver) return;
  state.playingMicro = false;
  $('btn-micro-play').textContent = '▶ 播放子步';
  const targetIdx = Number(chip.dataset.subidx);
  let guard = 0;
  while (guard < 6) {
    guard += 1;
    advanceMicroSubstep();
    if (SUBSTEPS.indexOf(state.microSubstepName) === targetIdx) break;
  }
});

$('rng-speed').addEventListener('input', (e) => {
  state.speed = Number(e.target.value);
  $('val-speed').textContent = `${state.speed.toFixed(1)}×`;
});

for (const axis of ['x', 'y', 'z']) {
  $(`clip-${axis}`).addEventListener('input', (e) => {
    const val = Number(e.target.value);
    $(`clip-${axis}-val`).textContent = `${Math.round(val * 100)}%`;
    voxelView.setClip({ [`${axis}1`]: val });
  });
}

document.querySelectorAll('[data-cam]').forEach((btn) => {
  btn.addEventListener('click', () => voxelView.fitCamera(btn.dataset.cam));
});

$('phase-legend').addEventListener('click', (e) => {
  const chip = e.target.closest('[data-pcode]');
  if (!chip) return;
  const code = Number(chip.dataset.pcode);
  if (state.hiddenPhases.has(code)) state.hiddenPhases.delete(code);
  else state.hiddenPhases.add(code);
  voxelView.setHiddenPhases(state.hiddenPhases);
  applyStage(state.stageIdx, state.stageProgress);
  renderPhaseLegend();
});

voxelView.onPick((x, y, z) => updateSelection({ x, y, z }));
for (const axis of ['x', 'y', 'z']) {
  $(`sel-${axis}`).addEventListener('change', () => {
    updateSelection({
      x: Number($('sel-x').value),
      y: Number($('sel-y').value),
      z: Number($('sel-z').value),
    });
  });
}
$('btn-pick-sample').addEventListener('click', () => {
  if (structure) updateSelection(findRepresentativeVoxel(structure));
});

$('species-tabs').addEventListener('click', async (e) => {
  const tab = e.target.closest('[data-fid]');
  if (!tab) return;
  state.fieldId = tab.dataset.fid;
  state.playingTrans = false;
  $('btn-03-play').textContent = '▶ 播放演化';
  const stayInCoupled = state.fieldMode === 'twophase'
    && (state.fieldId === 'h2o' || (state.fieldId === 'o2' && Boolean(state.twoPhaseBundle?.coupledO2)));
  if (state.fieldMode === 'twophase' && !stayInCoupled) {
    fieldView.exitTwoPhaseScene({ fitCam: true });
    state.fieldMode = 'steady';
  }
  if (state.fieldMode === 'transient') {
    const bundle = await ensureTransientForActiveSpecies();
    if (bundle) {
      state.transFrameIdx = 0;
      state.playingTrans = true;
      state.transLastTick = performance.now();
      $('btn-03-play').textContent = '⏸ 暂停演化';
    } else {
      state.fieldMode = 'steady';
    }
  }
  updateFieldSection();
  if (state.playingLoadRamp) applyInterpolatedLoadPoint(state.loadRampPos);
});
['chk-03-solids', 'chk-03-water', 'chk-03-o2ov', 'rng-03-solid-op', 'chk-03-slice', 'sel-03-axis', 'rng-03-pos'].forEach((id) => {
  $(id).addEventListener('input', updateFieldSection);
});
$('btn-03-reset').addEventListener('click', () => fieldView.fitCamera('iso'));

$('rng-03-frame').addEventListener('input', (e) => {
  state.playingTrans = false;
  $('btn-03-play').textContent = '▶ 播放演化';
  if (state.fieldMode === 'twophase') applyTwoPhaseFrame(Number(e.target.value));
  else applyTransientFrame(Number(e.target.value));
});
$('btn-03-play').addEventListener('click', () => {
  if (state.fieldMode === 'twophase') {
    const bundle = state.twoPhaseBundle;
    if (!bundle) return;
    state.playingTrans = !state.playingTrans;
    $('btn-03-play').textContent = state.playingTrans ? '⏸ 暂停演化' : '▶ 播放演化';
    if (state.playingTrans) {
      if (state.tpFrameIdx >= bundle.frames.length - 1) applyTwoPhaseFrame(0);
      state.transLastTick = performance.now();
    }
    return;
  }
  const bundle = state.transientBundles[state.fieldId];
  if (!bundle) return;
  state.playingTrans = !state.playingTrans;
  $('btn-03-play').textContent = state.playingTrans ? '⏸ 暂停演化' : '▶ 播放演化';
  if (state.playingTrans) {
    if (state.transFrameIdx >= bundle.frames.length - 1) applyTransientFrame(0);
    state.transLastTick = performance.now();
  }
});
$('sel-03-speed').addEventListener('change', (e) => {
  state.transSpeed = Number(e.target.value);
});

// Render Loop
function tick(now) {
  if (state.buildAnim) {
    const p = Math.min(1, (now - state.buildAnim.start) / state.buildAnim.duration);
    applyStage(state.stageIdx, p);
    if (p >= 1) {
      state.buildAnim = null;
      if (state.playingBuild) {
        if (state.stageIdx + 1 < structure.stages.length) startStageAnim(state.stageIdx + 1);
        else {
          state.playingBuild = false;
          $('btn-build-play').textContent = '▶ 播放构建';
        }
      }
    }
  }

  if (state.microAnim) {
    const p = Math.min(1, (now - state.microAnim.start) / state.microAnim.duration);
    voxelView.setMicroSubstep(state.microSubstepName, p);
    if (p >= 1) {
      state.microAnim = null;
      if (state.playingMicro && state.viewMode === 'step') advanceMicroSubstep();
    }
  }

  const activeTrans = state.transientBundles[state.fieldId];
  if (state.playingTrans && activeTrans && state.fieldMode === 'transient') {
    const baseMs = activeTrans.frames.length >= 80 ? 190 : 185; // 90f x 190ms ~= 17.1s (GPU) | 60f x 185ms ~= 11.1s (demo)
    const intervalMs = baseMs / state.transSpeed;
    if (now - state.transLastTick >= intervalMs) {
      state.transLastTick = now;
      if (state.transFrameIdx + 1 < activeTrans.frames.length) {
        applyTransientFrame(state.transFrameIdx + 1);
      } else {
        state.playingTrans = false;
        $('btn-03-play').textContent = '▶ 播放演化';
      }
    }
  } else if (state.playingTrans && state.twoPhaseBundle && state.fieldMode === 'twophase') {
    const intervalMs = 190 / state.transSpeed; // 90f x 190ms ~= 17.1s (GPU) | 60f x 190ms ~= 11.4s (demo)
    if (now - state.transLastTick >= intervalMs) {
      state.transLastTick = now;
      if (state.tpFrameIdx + 1 < state.twoPhaseBundle.frames.length) {
        applyTwoPhaseFrame(state.tpFrameIdx + 1);
      } else {
        state.playingTrans = false;
        $('btn-03-play').textContent = '▶ 播放演化';
      }
    }
  }

  if (state.playingLoadRamp && state.mpBundle && state.mpBundle.points.length >= 2) {
    const dt = (now - state.loadRampLastTick) / 1000;
    if (dt >= 0.045) { // ~22 Hz smooth 3D texture blend
      state.loadRampLastTick = now;
      const maxIdx = state.mpBundle.points.length - 1;
      state.loadRampPos = Math.min(maxIdx, state.loadRampPos + dt * 0.62);
      applyInterpolatedLoadPoint(state.loadRampPos);
      if (state.loadRampPos >= maxIdx) {
        stopLoadRamp();
        state.opPointIdx = maxIdx;
        polarizationPanel.setActiveIndex(maxIdx);
        updateFieldSection();
      }
    }
  }

  voxelView.render();
  fieldView.render();
  requestAnimationFrame(tick);
}

loadActiveModel({ resetCamera: true });
requestAnimationFrame(tick);

window.__lbmV2 = {
  state,
  get structure() { return structure; },
  loadModel(id) { state.modelId = id; return loadActiveModel({ resetCamera: true }); },
  setSize(sz) { state.size = sz; $('size-preset').value = sz; return loadActiveModel({ resetCamera: true }); },
  selectPoint(idx) { stopLoadRamp(); state.opPointIdx = idx; polarizationPanel.setActiveIndex(idx); setFieldMode('steady'); },
  setField(fid) {
    state.fieldId = fid;
    const stayInCoupled = state.fieldMode === 'twophase'
      && (fid === 'h2o' || (fid === 'o2' && Boolean(state.twoPhaseBundle?.coupledO2)));
    if (state.fieldMode === 'twophase' && !stayInCoupled) {
      if (fieldView.isTwoPhase()) fieldView.exitTwoPhaseScene({ fitCam: true });
      state.fieldMode = 'steady';
    }
    updateFieldSection();
  },
  setFieldMode,
  voxelView,
  fieldView,
};
