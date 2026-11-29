/**
 * Section 04: Interactive PEMFC Polarization Curve (I-V & Power Density P=V*i)
 * + Exact 4-Part Voltage Loss Breakdown (eta_act, eta_ohm_H+, eta_ohm_e-, eta_conc).
 *
 * Clicking any operating point updates ALL 4 3D fields (O2, H2O, e-, H+) in Section 03
 * so the user can visually experience activation -> ohmic -> flooding/concentration regimes!
 */
export function createPolarizationPanel(container, { onSelectPoint } = {}) {
  const ivSvg = container.querySelector('#iv-curve-svg');
  const lossBar = container.querySelector('#loss-breakdown-bar');
  const lossLegend = container.querySelector('#loss-breakdown-legend');
  const ptButtons = container.querySelector('#op-point-buttons');
  const regimeNote = container.querySelector('#op-regime-note');

  let points = [];
  let activeIdx = 0;
  let interpFloatIdx = null; // When non-null (during load-ramp playback), smoothly interpolates cursor & loss bar!

  function getActiveState() {
    if (interpFloatIdx === null || points.length < 2) {
      return { pt: points[activeIdx] || points[0], nearestIdx: activeIdx };
    }
    const clamped = Math.max(0, Math.min(points.length - 1, interpFloatIdx));
    const i0 = Math.floor(clamped);
    const i1 = Math.min(points.length - 1, i0 + 1);
    const t = clamped - i0;
    const a = points[i0];
    const b = points[i1];
    const lerp = (x, y) => x + (y - x) * t;
    return {
      nearestIdx: Math.round(clamped),
      pt: {
        ...a,
        label: t < 0.5 ? a.label : b.label,
        regime: t < 0.5 ? a.regime : b.regime,
        vCell: lerp(a.vCell, b.vCell),
        currentAcm2: lerp(a.currentAcm2, b.currentAcm2),
        powerWcm2: lerp(a.powerWcm2, b.powerWcm2),
        ribO2DropPct: lerp(a.ribO2DropPct || 0, b.ribO2DropPct || 0),
        maxSw: lerp(a.maxSw || 0, b.maxSw || 0),
        maxBalErr: lerp(a.maxBalErr || 0, b.maxBalErr || 0),
        losses: {
          etaAct: lerp(a.losses.etaAct, b.losses.etaAct),
          etaOhmProton: lerp(a.losses.etaOhmProton, b.losses.etaOhmProton),
          etaOhmElectron: lerp(a.losses.etaOhmElectron, b.losses.etaOhmElectron),
          etaConc: lerp(a.losses.etaConc, b.losses.etaConc),
        },
      },
    };
  }

  function render() {
    if (!points.length || !ivSvg) return;
    const { pt: active, nearestIdx } = getActiveState();

    // 1. Render clickable operating point chips
    ptButtons.innerHTML = points.map((pt, idx) => {
      const cls = idx === nearestIdx ? 'active' : '';
      return `<button class="op-chip ${cls}" data-opidx="${idx}">
        <strong>${pt.label}</strong>
        <span>${pt.vCell.toFixed(2)}V · ${pt.currentAcm2.toFixed(2)} A/cm²</span>
      </button>`;
    }).join('');

    // 2. Render publication-style Dual-Axis I-V & Power Density SVG
    const VW = 520;
    const VH = 210;
    const pad = { l: 44, r: 44, t: 18, b: 30 };
    const pw = VW - pad.l - pad.r;
    const ph = VH - pad.t - pad.b;

    const iMax = Math.max(2.5, Math.ceil((Math.max(...points.map((p) => p.currentAcm2)) + 0.2) * 2) / 2);
    const vMax = 1.25;
    const pMax = Math.max(1.2, Math.ceil((Math.max(...points.map((p) => p.powerWcm2)) + 0.15) * 4) / 4);

    const sx = (i) => pad.l + (i / iMax) * pw;
    const syV = (v) => pad.t + ph * (1 - v / vMax);
    const syP = (p) => pad.t + ph * (1 - p / pMax);

    // Subtle 3-regime background shading (Activation / Ohmic / Concentration-Flooding)
    const xActEnd = sx(Math.min(iMax, 0.35));
    const xOhmEnd = sx(Math.min(iMax, iMax * 0.68));
    const bands = `
      <rect x="${pad.l}" y="${pad.t}" width="${xActEnd - pad.l}" height="${ph}" fill="#FEF3C7" fill-opacity="0.35"/>
      <rect x="${xActEnd}" y="${pad.t}" width="${xOhmEnd - xActEnd}" height="${ph}" fill="#F0FDFA" fill-opacity="0.55"/>
      <rect x="${xOhmEnd}" y="${pad.t}" width="${pad.l + pw - xOhmEnd}" height="${ph}" fill="#FEE2E2" fill-opacity="0.32"/>
      <text x="${(pad.l + xActEnd) / 2}" y="${pad.t + ph - 5}" font-size="8.8" fill="#B45309" text-anchor="middle">活化区</text>
      <text x="${(xActEnd + xOhmEnd) / 2}" y="${pad.t + ph - 5}" font-size="8.8" fill="#0F766E" text-anchor="middle">欧姆区（常规工作）</text>
      <text x="${(xOhmEnd + pad.l + pw) / 2}" y="${pad.t + ph - 5}" font-size="8.8" fill="#B91C1C" text-anchor="middle">浓差/水淹区</text>
    `;

    // OCV horizontal reference line
    const eRev = active.eRev || 1.175;
    const yRev = syV(eRev);

    const vPts = points.map((p) => `${sx(p.currentAcm2).toFixed(1)},${syV(p.vCell).toFixed(1)}`).join(' ');
    const pPts = points.map((p) => `${sx(p.currentAcm2).toFixed(1)},${syP(p.powerWcm2).toFixed(1)}`).join(' ');

    const markers = points.map((p, idx) => {
      const cx = sx(p.currentAcm2);
      const cyV = syV(p.vCell);
      const cyP = syP(p.powerWcm2);
      const isSel = idx === activeIdx;
      return `
        <circle cx="${cx.toFixed(1)}" cy="${cyP.toFixed(1)}" r="${isSel ? 4.5 : 3}" fill="#B45309" stroke="#fff" stroke-width="1.2" class="iv-hit" data-opidx="${idx}" style="cursor:pointer"/>
        <circle cx="${cx.toFixed(1)}" cy="${cyV.toFixed(1)}" r="${isSel ? 5.8 : 3.8}" fill="${isSel ? '#0F766E' : '#FFFFFF'}" stroke="#0F766E" stroke-width="2" class="iv-hit" data-opidx="${idx}" style="cursor:pointer"/>
      `;
    }).join('');

    const selX = sx(active.currentAcm2);
    const selYV = syV(active.vCell);
    const selYP = syP(active.powerWcm2);
    const liveDots = interpFloatIdx !== null
      ? `<circle cx="${selX.toFixed(1)}" cy="${selYP.toFixed(1)}" r="5" fill="#B45309" stroke="#fff" stroke-width="1.5"/>
         <circle cx="${selX.toFixed(1)}" cy="${selYV.toFixed(1)}" r="6" fill="#0F766E" stroke="#fff" stroke-width="1.8"/>`
      : '';

    // Y ticks
    const vTicks = [0, 0.3, 0.6, 0.9, 1.2].map((v) =>
      `<line x1="${pad.l}" y1="${syV(v).toFixed(1)}" x2="${pad.l + pw}" y2="${syV(v).toFixed(1)}" stroke="#E2E8F0" stroke-width="0.8"/>
       <text x="${pad.l - 5}" y="${(syV(v) + 3).toFixed(1)}" font-size="9" fill="#0F766E" text-anchor="end" font-family="monospace">${v.toFixed(1)}</text>`,
    ).join('');
    const pTicks = [0, pMax * 0.33, pMax * 0.67, pMax].map((p) =>
      `<text x="${pad.l + pw + 5}" y="${(syP(p) + 3).toFixed(1)}" font-size="9" fill="#B45309" text-anchor="start" font-family="monospace">${p.toFixed(2)}</text>`,
    ).join('');
    const xTicks = [0, iMax * 0.25, iMax * 0.5, iMax * 0.75, iMax].map((i) =>
      `<text x="${sx(i).toFixed(1)}" y="${VH - 13}" font-size="9" fill="#4A5568" text-anchor="middle" font-family="monospace">${i.toFixed(1)}</text>`,
    ).join('');

    ivSvg.innerHTML = `
      ${bands}
      ${vTicks}
      <line x1="${pad.l}" y1="${yRev.toFixed(1)}" x2="${pad.l + pw}" y2="${yRev.toFixed(1)}" stroke="#64748B" stroke-dasharray="3,3" stroke-width="1"/>
      <text x="${pad.l + pw - 4}" y="${(yRev - 3).toFixed(1)}" font-size="8.5" fill="#475569" text-anchor="end" font-family="monospace">E_rev = ${eRev.toFixed(3)} V</text>
      <line x1="${selX.toFixed(1)}" y1="${pad.t}" x2="${selX.toFixed(1)}" y2="${pad.t + ph}" stroke="#0F766E" stroke-dasharray="2,2" stroke-opacity="0.6"/>
      <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="#CBD2D9"/>
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#0F766E" stroke-opacity="0.5"/>
      <line x1="${pad.l + pw}" y1="${pad.t}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="#B45309" stroke-opacity="0.5"/>
      <polyline fill="none" stroke="#0F766E" stroke-width="2.3" points="${vPts}"/>
      <polyline fill="none" stroke="#B45309" stroke-width="2" stroke-dasharray="5,3" points="${pPts}"/>
      ${markers}
      ${liveDots}
      ${pTicks}
      ${xTicks}
      <text x="12" y="${pad.t + ph / 2}" font-size="9.5" fill="#0F766E" font-weight="600" transform="rotate(-90 12 ${pad.t + ph / 2})" text-anchor="middle">电压 V_cell (V)</text>
      <text x="${VW - 9}" y="${pad.t + ph / 2}" font-size="9.5" fill="#B45309" font-weight="600" transform="rotate(90 ${VW - 9} ${pad.t + ph / 2})" text-anchor="middle">功率 P (W/cm²)</text>
      <text x="${pad.l + pw / 2}" y="${VH - 2}" font-size="9.5" fill="#14191F" font-weight="600" text-anchor="middle">电流密度 i (A/cm²)</text>
    `;

    // 3. Render Exact Voltage Loss Breakdown Stacked Bar (E_rev = V_cell + eta_act + eta_ohm_H+ + eta_ohm_e- + eta_conc)
    const L = active.losses;
    const segs = [
      { key: 'v', label: '输出电压 V_cell', val: active.vCell, color: '#0F766E' },
      { key: 'act', label: '活化极化 η_act', val: L.etaAct, color: '#D97706' },
      { key: 'h', label: '质子欧姆 η_H+', val: L.etaOhmProton, color: '#EA580C' },
      { key: 'e', label: '电子/接触 η_e-', val: L.etaOhmElectron, color: '#64748B' },
      { key: 'c', label: '浓差/水淹 η_conc', val: L.etaConc, color: '#DC2626' },
    ];
    const total = Math.max(1e-6, eRev);
    lossBar.innerHTML = segs.map((s) => {
      const pct = Math.max(0, (s.val / total) * 100);
      return `<div class="loss-seg" style="width:${pct.toFixed(2)}%;background:${s.color}" title="${s.label}: ${(s.val * 1000).toFixed(0)} mV (${pct.toFixed(1)}%)"></div>`;
    }).join('');

    lossLegend.innerHTML = segs.map((s) =>
      `<div class="loss-item"><span class="swatch" style="background:${s.color}"></span><span>${s.label}</span><b>${(s.val * 1000).toFixed(0)} mV</b></div>`,
    ).join('');

    // 4. Concise physical interpretation for the active operating point
    regimeNote.innerHTML =
      `<strong>${active.label}（${active.regime}）</strong>：端电压 <code>${active.vCell.toFixed(3)} V</code>，电流密度 <code>${active.currentAcm2.toFixed(2)} A/cm²</code>，功率密度 <code>${active.powerWcm2.toFixed(2)} W/cm²</code>，` +
      `脊下 CL 氧气衰减 <code>-${active.ribO2DropPct.toFixed(1)}%</code>，最大液态水饱和度 <code>s_w = ${(active.maxSw * 100).toFixed(1)}%</code>，` +
      `四场守恒误差 <code>${(active.maxBalErr * 100).toFixed(2)}%</code>。`;
  }

  ptButtons.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-opidx]');
    if (!btn) return;
    interpFloatIdx = null;
    activeIdx = Number(btn.dataset.opidx);
    render();
    onSelectPoint?.(activeIdx, points[activeIdx]);
  });

  ivSvg.addEventListener('click', (e) => {
    const hit = e.target.closest('[data-opidx]');
    if (!hit) return;
    interpFloatIdx = null;
    activeIdx = Number(hit.dataset.opidx);
    render();
    onSelectPoint?.(activeIdx, points[activeIdx]);
  });

  return {
    setData(nextPoints, defaultIdx = 2) {
      points = nextPoints || [];
      interpFloatIdx = null;
      activeIdx = Math.max(0, Math.min(points.length - 1, defaultIdx));
      render();
    },
    setActiveIndex(idx) {
      if (!points.length) return;
      interpFloatIdx = null;
      activeIdx = Math.max(0, Math.min(points.length - 1, idx));
      render();
    },
    setInterpolated(floatIdx) {
      if (!points.length) return;
      interpFloatIdx = floatIdx;
      activeIdx = Math.round(Math.max(0, Math.min(points.length - 1, floatIdx)));
      render();
    },
    get activeIndex() { return activeIdx; },
  };
}
