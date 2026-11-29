import { createMultiLayerSim } from './multilayer-sim.js';

let sim = null;
let running = false;
let stepsPerTick = 2;
let timer = null;

function postStructure() {
  const { assembly } = sim;
  self.postMessage({
    type: 'structure',
    dims: assembly.dims,
    H: assembly.H,
    W: assembly.W,
    macroPhase: assembly.macro.phase,
    macroZone: assembly.macro.zone,
    gdl: {
      L: assembly.gdl.L,
      fibers: assembly.gdl.fibers,
      porosity: assembly.gdl.porosity,
    },
    mpl: {
      L: assembly.mpl.L,
      spheres: assembly.mpl.spheres,
      porosity: assembly.mpl.porosity,
    },
    cl: {
      L: assembly.cl.L,
      H: assembly.cl.H,
      W: assembly.cl.W,
      dx: assembly.cl.dx,
      x0: assembly.cl.x0,
      x1: assembly.cl.x1,
      phase: assembly.cl.phase,
      order: assembly.cl.order,
      stages: assembly.cl.stages,
      spheres: assembly.cl.spheres,
      ptSites: assembly.cl.ptSites,
      fractions: assembly.cl.fractions,
      targets: assembly.cl.targets,
    },
  });
}

function postSnapshot() {
  if (!sim) return;
  const snap = sim.getSnapshot();
  self.postMessage({ type: 'snapshot', snapshot: snap });
}

function postMicro() {
  if (!sim) return;
  self.postMessage({ type: 'micro', micro: sim.getMicroSnapshot() });
}

function scheduleLoop() {
  if (timer !== null) clearTimeout(timer);
  if (!running || !sim) return;
  timer = setTimeout(() => {
    timer = null;
    if (!running || !sim) return;
    sim.step(stepsPerTick);
    postSnapshot();
    scheduleLoop();
  }, 45);
}

self.onmessage = (event) => {
  const msg = event.data;
  if (!msg) return;
  try {
    if (msg.type === 'init') {
      running = false;
      if (timer !== null) { clearTimeout(timer); timer = null; }
      sim = createMultiLayerSim(msg.params || {});
      postStructure();
      postSnapshot();
      postMicro();
      if (msg.autoPlay !== false) {
        running = true;
        scheduleLoop();
      }
    } else if (msg.type === 'setParams' && sim) {
      sim.updateOperatingParams(msg.params || {});
      sim.step(2);
      postSnapshot();
      postMicro();
    } else if (msg.type === 'setRunning' && sim) {
      running = !!msg.running;
      if (running) scheduleLoop();
      else if (timer !== null) { clearTimeout(timer); timer = null; }
    } else if (msg.type === 'setSpeed') {
      stepsPerTick = Math.max(1, Math.min(8, Math.round(msg.stepsPerTick || 2)));
    } else if (msg.type === 'stepOnce' && sim) {
      sim.step(msg.count || 3);
      postSnapshot();
    } else if (msg.type === 'resetSim' && sim) {
      sim.reset();
      postSnapshot();
      postMicro();
    } else if (msg.type === 'microSelect' && sim) {
      const m = sim.selectMicroVoxel(msg.x, msg.y, msg.z);
      self.postMessage({ type: 'micro', micro: m });
    } else if (msg.type === 'microStepSub' && sim) {
      const m = sim.stepMicroSub();
      self.postMessage({ type: 'micro', micro: m });
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err?.stack || String(err) });
  }
};
