import { createStudioScene } from './visual/scene.js';
import { createLayerMeshes } from './visual/layer-meshes.js';
import { createFieldView } from './visual/field-view.js';
import { createParticleAndReactionView } from './visual/particle-flow.js';
import { createMicroBlockView } from './visual/micro-block.js';
import { FIELD_META, cssGradient } from './visual/colormaps.js';
import { createCharts } from './ui/charts.js';
import { createMicroInspector } from './ui/inspector.js';
import { getChemistry } from './chemistry/presets.js';

const $ = (id) => document.getElementById(id);

const chem = getChemistry('pemfc_orr');
const state = {
  mode: 'multilayer', // 'multilayer' | 'micro'
  playing: true,
  microAutoPlay: false,
  field: 'o2',
  explode: 0.18,
  sliceEnabled: true,
  volumeEnabled: true,
  sliceAxis: 'y',
  sliceIndex: 12,
  cutY: 1.0,
  cutZ: 1.0,
  clBuild: 1.0,
  showParticles: true,
  showHotspots: true,
  activeCamera: 'overview',
  params: { ...chem.defaults },
  visibility: {
    channel: true,
    gdl: true,
    mpl: true,
    clCarbon: true,
    clPt: true,
    clIonomer: true,
    pem: true,
  },
};

const studio = createStudioScene($('webgl-canvas'), $('stage-overlay'));
const charts = createCharts($('chart-o2'), $('chart-cl'));
const inspector = createMicroInspector($('micro-panel-content'));

let structure = null;
let layerMeshes = null;
let fieldView = null;
let particleView = null;
let microBlock = null;
let latestSnapshot = null;
let latestMicro = null;

// Zone labels pinned to 3D layer tops
const zoneLabels = {
  channel: $('lbl-channel'),
  gdl: $('lbl-gdl'),
  mpl: $('lbl-mpl'),
  cl: $('lbl-cl'),
  pem: $('lbl-pem'),
};
for (const [key, el] of Object.entries(zoneLabels)) {
  studio.pinLabel(el, () => (layerMeshes && state.mode === 'multilayer' ? layerMeshes.getZoneCenterWorld(key) : null));
}

// Background Web Worker running coupled D3Q19 + 3-field D3Q7 MRT solvers
const worker = new Worker(new URL('./engine/worker.js', import.meta.url), { type: 'module' });

function rebuild3DScene(nextStructure) {
  structure = nextStructure;
  if (layerMeshes) layerMeshes.dispose();
  if (fieldView) fieldView.dispose();
  if (particleView) particleView.dispose();
  if (microBlock) microBlock.dispose();

  layerMeshes = createLayerMeshes(studio, structure);
  layerMeshes.setExplode(state.explode);
  layerMeshes.setCutaway({ yFrac: state.cutY, zFrac: state.cutZ });
  layerMeshes.setCLBuildProgress(state.clBuild);
  layerMeshes.setVisibility(state.visibility);

  fieldView = createFieldView(studio, structure, layerMeshes);
  fieldView.setOptions({
    field: state.field,
    sliceEnabled: state.sliceEnabled,
    volumeEnabled: state.volumeEnabled,
    sliceAxis: state.sliceAxis,
    sliceIndex: state.sliceIndex,
    cutY: state.cutY,
    cutZ: state.cutZ,
  });

  particleView = createParticleAndReactionView(studio, structure, layerMeshes);
  particleView.setOptions({ showParticles: state.showParticles, showHotspots: state.showHotspots });

  microBlock = createMicroBlockView(studio, structure, layerMeshes);

  // Sync microstructure telemetry badges
  $('struct-stats').textContent =
    `GDL ε=${(structure.gdl.porosity * 100).toFixed(0)}% (${structure.gdl.fibers.length}纤维) · ` +
    `MPL ε=${(structure.mpl.porosity * 100).toFixed(0)}% · ` +
    `CL ε=${(structure.cl.fractions.pore * 100).toFixed(0)}% / Pt=${(structure.cl.fractions.pt * 100).toFixed(1)}%`;

  $('micro-x').max = structure.cl.L - 2;
  $('micro-y').max = structure.H - 1;
  $('micro-z').max = structure.W - 1;

  applyModeVisuals();
  flyCameraPreset(state.activeCamera);
}

function updateColorbar() {
  const meta = FIELD_META[state.field] || FIELD_META.o2;
  $('colorbar-bar').style.background = cssGradient(meta.cmap);
  $('colorbar-title').textContent = `${meta.label} (${meta.unit})`;
  $('field-desc').textContent = meta.desc;
  const maxVal = state.field === 'o2'
    ? state.params.cIn.toFixed(2)
    : state.field === 'vel'
      ? state.params.inletVelocity.toFixed(2)
      : state.field === 'rxn'
        ? (latestSnapshot?.maxILoc ? latestSnapshot.maxILoc.toExponential(1) : 'Max')
        : state.field === 'phiS'
          ? (state.params.etaApp * 0.35).toFixed(2)
          : state.params.etaApp.toFixed(2);
  $('cb-max').textContent = maxVal;
}

function updateHUD(snapshot) {
  if (!snapshot) return;
  const d = snapshot.diagnostics;
  $('live-step').textContent = `Macro #${snapshot.macroStep} · CL #${snapshot.clStep}`;
  $('kpi-current').textContent = d.reactionCurrentAcm2.toFixed(3);
  $('kpi-inlet').textContent = d.inletCurrentAcm2.toFixed(3);
  $('kpi-eta').textContent = d.meanEtaLoc.toFixed(3);
  $('kpi-kappa').textContent = d.kappaM.toFixed(2);
  $('kpi-sites').textContent = String(d.reactiveSiteCount);
  $('kpi-err').textContent = `${(d.balanceError * 100).toFixed(1)}%`;

  if (structure) {
    charts.updateO2Chart(snapshot, structure.dims);
    charts.updateCLChart(snapshot);
  }
  updateColorbar();
}

function applyModeVisuals() {
  const isMicro = state.mode === 'micro';
  document.querySelectorAll('[data-mode]').forEach((b) => {
    b.classList.toggle('active', b.dataset.mode === state.mode);
  });
  $('analytics-panel-content').hidden = isMicro;
  $('micro-panel-content').hidden = !isMicro;
  $('multilayer-controls').hidden = isMicro;

  if (layerMeshes) layerMeshes.setMicroFocusMode(isMicro);
  if (fieldView) fieldView.setVisible(!isMicro);
  if (particleView) particleView.setVisible(!isMicro);
  if (microBlock) {
    microBlock.setVisible(isMicro);
    if (isMicro && latestMicro) {
      const target = microBlock.getFocusTarget();
      studio.flyTo([target.x + 11, target.y + 8, target.z + 13], [target.x, target.y, target.z], 650);
    }
  }
}

function flyCameraPreset(preset) {
  state.activeCamera = preset;
  document.querySelectorAll('.cam-btn').forEach((b) => b.classList.toggle('active', b.dataset.cam === preset));
  if (!layerMeshes || !structure) return;
  const off = layerMeshes.currentOffsets;
  const { LxCh, LxGdl, LxMpl, LxCl } = structure.dims;

  if (preset === 'overview') {
    studio.flyTo([14, 48, 178], [0, -1, 0]);
  } else if (preset === 'channel-gdl') {
    const cx = off.channel + LxCh + LxGdl * 0.35;
    studio.flyTo([cx - 18, 18, 44], [cx, 0, 0]);
  } else if (preset === 'mpl') {
    const cx = off.mpl + LxMpl * 0.5;
    studio.flyTo([cx + 4, 14, 38], [cx, 0, 0]);
  } else if (preset === 'cl') {
    const cx = off.cl + LxCl * 0.5;
    studio.flyTo([cx + 12, 16, 44], [cx, 0, 0]);
  } else if (preset === 'section') {
    // Crisp top-front cross-section camera
    studio.flyTo([2, 46, 56], [0, 0, 0]);
  }
}

worker.onmessage = (e) => {
  const msg = e.data;
  if (!msg) return;
  if (msg.type === 'structure') {
    rebuild3DScene(msg);
  } else if (msg.type === 'snapshot') {
    latestSnapshot = msg.snapshot;
    if (fieldView) fieldView.updateField(latestSnapshot);
    if (particleView) particleView.updateSnapshot(latestSnapshot);
    updateHUD(latestSnapshot);
    document.body.dataset.ready = 'true';
  } else if (msg.type === 'micro') {
    const triggerAnim = latestMicro !== null && msg.micro.history !== null;
    latestMicro = msg.micro;
    $('micro-x').value = latestMicro.selected.x;
    $('micro-y').value = latestMicro.selected.y;
    $('micro-z').value = latestMicro.selected.z;
    inspector.update(latestMicro);
    if (microBlock) microBlock.setMicroData(latestMicro, triggerAnim);
  } else if (msg.type === 'error') {
    console.error('LBM Worker error:', msg.message);
  }
};

// =========================================================================
// UI EVENT WIRING
// =========================================================================
document.querySelectorAll('[data-mode]').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.mode = btn.dataset.mode;
    if (state.mode === 'multilayer') {
      state.microAutoPlay = false;
      $('micro-play').textContent = '▶ 自动步进';
      flyCameraPreset(state.activeCamera);
    }
    applyModeVisuals();
  });
});

document.querySelectorAll('.cam-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    if (state.mode === 'micro') {
      state.mode = 'multilayer';
      applyModeVisuals();
    }
    flyCameraPreset(btn.dataset.cam);
  });
});

$('btn-play').addEventListener('click', () => {
  state.playing = !state.playing;
  $('btn-play').textContent = state.playing ? '⏸ 暂停' : '▶ 运行';
  worker.postMessage({ type: 'setRunning', running: state.playing });
});
$('btn-step').addEventListener('click', () => {
  state.playing = false;
  $('btn-play').textContent = '▶ 运行';
  worker.postMessage({ type: 'setRunning', running: false });
  worker.postMessage({ type: 'stepOnce', count: 4 });
});
$('btn-reset').addEventListener('click', () => {
  worker.postMessage({ type: 'resetSim' });
});

// Panel collapse toggles
$('toggle-left').addEventListener('click', () => $('left-panel').classList.toggle('collapsed'));
$('toggle-right').addEventListener('click', () => $('right-panel').classList.toggle('collapsed'));

// Field selection pills
document.querySelectorAll('.field-pill').forEach((pill) => {
  pill.addEventListener('click', () => {
    state.field = pill.dataset.field;
    document.querySelectorAll('.field-pill').forEach((p) => p.classList.toggle('active', p === pill));
    if (fieldView) fieldView.setOptions({ field: state.field });
    updateColorbar();
  });
});

// Visualization toggles
$('chk-volume').addEventListener('change', (e) => {
  state.volumeEnabled = e.target.checked;
  if (fieldView) fieldView.setOptions({ volumeEnabled: state.volumeEnabled });
});
$('chk-slice').addEventListener('change', (e) => {
  state.sliceEnabled = e.target.checked;
  if (fieldView) fieldView.setOptions({ sliceEnabled: state.sliceEnabled });
});
$('chk-particles').addEventListener('change', (e) => {
  state.showParticles = e.target.checked;
  if (particleView) particleView.setOptions({ showParticles: state.showParticles });
});
$('chk-hotspots').addEventListener('change', (e) => {
  state.showHotspots = e.target.checked;
  if (particleView) particleView.setOptions({ showHotspots: state.showHotspots });
});

// Exploded view & slice & cutaway & CL build sliders
$('rng-explode').addEventListener('input', (e) => {
  state.explode = Number(e.target.value);
  $('val-explode').textContent = `${Math.round(state.explode * 100)}%`;
  if (layerMeshes) layerMeshes.setExplode(state.explode);
  if (fieldView) fieldView.syncPositions();
});
$('sel-slice-axis').addEventListener('change', (e) => {
  state.sliceAxis = e.target.value;
  if (fieldView) fieldView.setOptions({ sliceAxis: state.sliceAxis, sliceIndex: state.sliceIndex });
});
$('rng-slice-pos').addEventListener('input', (e) => {
  state.sliceIndex = Number(e.target.value);
  $('val-slice-pos').textContent = String(state.sliceIndex);
  if (fieldView) fieldView.setOptions({ sliceIndex: state.sliceIndex });
});
$('rng-cut-y').addEventListener('input', (e) => {
  state.cutY = Number(e.target.value);
  $('val-cut-y').textContent = `${Math.round(state.cutY * 100)}%`;
  if (layerMeshes) layerMeshes.setCutaway({ yFrac: state.cutY, zFrac: state.cutZ });
  if (fieldView) fieldView.setOptions({ cutY: state.cutY });
});
$('rng-cut-z').addEventListener('input', (e) => {
  state.cutZ = Number(e.target.value);
  $('val-cut-z').textContent = `${Math.round(state.cutZ * 100)}%`;
  if (layerMeshes) layerMeshes.setCutaway({ yFrac: state.cutY, zFrac: state.cutZ });
  if (fieldView) fieldView.setOptions({ cutZ: state.cutZ });
});
$('rng-cl-build').addEventListener('input', (e) => {
  state.clBuild = Number(e.target.value);
  const p = state.clBuild;
  $('val-cl-build').textContent = p < 0.45 ? '碳球生长' : p < 0.70 ? '铂沉积' : p < 0.99 ? '离聚物包覆' : '完整结构';
  if (layerMeshes) layerMeshes.setCLBuildProgress(state.clBuild);
});

// Layer visibility chips
document.querySelectorAll('.layer-chip').forEach((chip) => {
  const input = chip.querySelector('input');
  const key = chip.dataset.layer;
  input.addEventListener('change', () => {
    state.visibility[key] = input.checked;
    chip.classList.toggle('off', !input.checked);
    if (layerMeshes) layerMeshes.setVisibility({ [key]: input.checked });
  });
});

// Live Operating Parameter Sliders (instant physics update!)
function bindOperatingSlider(id, valId, key, fmt) {
  const el = $(id);
  el.addEventListener('input', () => {
    const v = Number(el.value);
    state.params[key] = v;
    $(valId).textContent = fmt(v);
    worker.postMessage({ type: 'setParams', params: { [key]: v } });
    updateColorbar();
  });
}
bindOperatingSlider('rng-eta', 'val-eta', 'etaApp', (v) => `${v.toFixed(2)} V`);
bindOperatingSlider('rng-rh', 'val-rh', 'RH', (v) => `${Math.round(v * 100)}%`);
bindOperatingSlider('rng-temp', 'val-temp', 'T', (v) => `${v.toFixed(0)} K`);
bindOperatingSlider('rng-cin', 'val-cin', 'cIn', (v) => `${v.toFixed(2)}`);
bindOperatingSlider('rng-vel', 'val-vel', 'inletVelocity', (v) => `${v.toFixed(2)}`);

// Microstructure regeneration controls
function bindStructSlider(id, valId, key, fmt) {
  const el = $(id);
  el.addEventListener('input', () => {
    state.params[key] = Number(el.value);
    $(valId).textContent = fmt(state.params[key]);
  });
}
bindStructSlider('rng-gdl-por', 'val-gdl-por', 'gdlPorosity', (v) => `${Math.round(v * 100)}%`);
bindStructSlider('rng-cl-por', 'val-cl-por', 'clPorosity', (v) => `${Math.round(v * 100)}%`);
bindStructSlider('rng-ptc', 'val-ptc', 'ptc', (v) => v.toFixed(2));
bindStructSlider('rng-ic', 'val-ic', 'ic', (v) => v.toFixed(2));

$('btn-regen').addEventListener('click', () => {
  state.params.seed = Math.max(1, Math.floor(Number($('inp-seed').value) || 42));
  worker.postMessage({ type: 'init', params: state.params, autoPlay: state.playing });
});

// Micro LBM Inspector controls
$('micro-step-btn').addEventListener('click', () => {
  worker.postMessage({ type: 'microStepSub' });
});
let microInterval = null;
$('micro-play').addEventListener('click', () => {
  state.microAutoPlay = !state.microAutoPlay;
  $('micro-play').textContent = state.microAutoPlay ? '⏸ 暂停步进' : '▶ 自动步进';
  if (microInterval) { clearInterval(microInterval); microInterval = null; }
  if (state.microAutoPlay) {
    worker.postMessage({ type: 'microStepSub' });
    microInterval = setInterval(() => {
      if (state.mode !== 'micro' || !state.microAutoPlay) {
        clearInterval(microInterval);
        microInterval = null;
        return;
      }
      worker.postMessage({ type: 'microStepSub' });
    }, 950);
  }
});

function sendMicroCoord() {
  worker.postMessage({
    type: 'microSelect',
    x: Number($('micro-x').value),
    y: Number($('micro-y').value),
    z: Number($('micro-z').value),
  });
}
['micro-x', 'micro-y', 'micro-z'].forEach((id) => $(id).addEventListener('change', sendMicroCoord));

// =========================================================================
// MAIN 60 FPS RENDER LOOP
// =========================================================================
let lastTime = performance.now();
function loop(now) {
  const dtSec = (now - lastTime) / 1000;
  lastTime = now;
  const elapsedSec = now * 0.001;

  if (particleView) particleView.animate(dtSec, elapsedSec);
  if (microBlock) microBlock.animate(now);
  studio.update(now);
  studio.render();
  requestAnimationFrame(loop);
}

// Launch simulation!
updateColorbar();
worker.postMessage({ type: 'init', params: state.params, autoPlay: true });
requestAnimationFrame(loop);

// Debug/verification handle
window.__pemfcLBM = {
  state,
  get structure() { return structure; },
  get snapshot() { return latestSnapshot; },
  get micro() { return latestMicro; },
  flyCameraPreset,
  setMode(m) { state.mode = m; applyModeVisuals(); },
};
