import { getFieldSpec } from '../engine/fields/registry.js';
import { formatLength } from '../engine/units.js';

function buildSegments(arr, sx, sy) {
  const segs = [];
  let cur = [];
  for (let x = 0; x < arr.length; x += 1) {
    const v = arr[x];
    if (v !== null && v !== undefined && Number.isFinite(v)) {
      cur.push(`${sx(x).toFixed(1)},${sy(v).toFixed(1)}`);
    } else if (cur.length > 0) {
      segs.push(cur.join(' '));
      cur = [];
    }
  }
  if (cur.length > 0) segs.push(cur.join(' '));
  return segs;
}

const CURVE_PALETTE = {
  o2:       { primary: '#0F766E', secondary: '#C2410C' },
  h2o:      { primary: '#0284C7', secondary: '#7C3AED' },
  electron: { primary: '#0D9488', secondary: '#475569' },
  proton:   { primary: '#B45309', secondary: '#DC2626' },
};

/**
 * Section 03 Right-Column Publication-Style SVG Profile Plot (Scheme A Light Style):
 * Plots true converged 1D along-thickness physical profiles for ALL 4 coupled fields:
 *   - O₂ (mol/m³): pore vs ionomer (Henry jump) in CL; channel vs rib in Overview
 *   - H₂O (mol/m³): includes horizontal c_sat condensation line showing exact flooding onset!
 *   - e⁻ φ_s (mV): electronic ohmic potential drop from Bipolar Plate Rib / collector to Pt
 *   - H⁺ φ_m (V): protonic ohmic potential drop from PEM membrane into CL
 */
export function createProfileChart(svgEl) {
  function update(structure, fieldId, profileData = null, profileLabels = null, range = null, refLine = null) {
    if (!structure || !svgEl) return;
    const { L, H, W, dx, phase, modelId, zones } = structure;
    const fieldSpec = getFieldSpec(fieldId);
    const idx = (x, y, z) => x + L * (y + H * z);

    const VW = 288;
    const VH = 148;
    const pad = { l: 38, r: 10, t: 18, b: 24 };
    const pw = VW - pad.l - pad.r;
    const ph = VH - pad.t - pad.b;
    const sx = (x) => pad.l + (x / Math.max(1, L - 1)) * pw;

    let zoneBands = '';
    if (modelId === 'overview' && zones) {
      const x1 = sx(zones.xGdl0);
      const x2 = sx(zones.xMpl0);
      const x3 = sx(zones.xCl0);
      const x4 = sx(zones.xPem0);
      zoneBands = `
        <rect x="${pad.l}" y="${pad.t}" width="${x1 - pad.l}" height="${ph}" fill="#F1F5F9"/>
        <rect x="${x1}" y="${pad.t}" width="${x2 - x1}" height="${ph}" fill="#F8FAFC"/>
        <rect x="${x2}" y="${pad.t}" width="${x3 - x2}" height="${ph}" fill="#EFF6FF"/>
        <rect x="${x3}" y="${pad.t}" width="${x4 - x3}" height="${ph}" fill="#FEF3C7"/>
        <rect x="${x4}" y="${pad.t}" width="${pad.l + pw - x4}" height="${ph}" fill="#E0F2FE"/>
        <line x1="${x1}" y1="${pad.t}" x2="${x1}" y2="${pad.t + ph}" stroke="#CBD2D9" stroke-dasharray="2,2"/>
        <line x1="${x2}" y1="${pad.t}" x2="${x2}" y2="${pad.t + ph}" stroke="#CBD2D9" stroke-dasharray="2,2"/>
        <line x1="${x3}" y1="${pad.t}" x2="${x3}" y2="${pad.t + ph}" stroke="#D97706" stroke-dasharray="2,2"/>
        <text x="${(pad.l + x1) / 2}" y="12" font-size="8.2" fill="#4A5568" text-anchor="middle">极板</text>
        <text x="${(x1 + x2) / 2}" y="12" font-size="8.2" fill="#4A5568" text-anchor="middle">GDL 200μm</text>
        <text x="${(x2 + x3) / 2 - 4}" y="12" font-size="7.8" fill="#4A5568" text-anchor="middle">MPL</text>
        <text x="${(x3 + x4) / 2 + 5}" y="12" font-size="7.8" fill="#B45309" text-anchor="middle" font-weight="600">CL</text>
      `;
    } else if (modelId === 'ptl' && zones?.xMpl0) {
      const xm = sx(zones.xMpl0);
      zoneBands = `
        <rect x="${pad.l}" y="${pad.t}" width="${xm - pad.l}" height="${ph}" fill="#F8FAFC"/>
        <rect x="${xm}" y="${pad.t}" width="${pad.l + pw - xm}" height="${ph}" fill="#EFF6FF"/>
        <line x1="${xm}" y1="${pad.t}" x2="${xm}" y2="${pad.t + ph}" stroke="#D97706" stroke-dasharray="3,2"/>
        <text x="${(pad.l + xm) / 2}" y="12" font-size="8.2" fill="#4A5568" text-anchor="middle">GDL 200μm</text>
        <text x="${(xm + pad.l + pw) / 2}" y="12" font-size="7.8" fill="#B45309" text-anchor="middle" font-weight="600">MPL</text>
      `;
    } else if (modelId === 'twophase' && zones?.xBuf1) {
      const xb = sx(zones.xBuf1);
      if (zones.xMpl0) {
        const xm = sx(zones.xMpl0);
        zoneBands = `
          <rect x="${pad.l}" y="${pad.t}" width="${xb - pad.l}" height="${ph}" fill="#E0F2FE"/>
          <rect x="${xb}" y="${pad.t}" width="${xm - xb}" height="${ph}" fill="#F8FAFC"/>
          <rect x="${xm}" y="${pad.t}" width="${pad.l + pw - xm}" height="${ph}" fill="#EFF6FF"/>
          <line x1="${xb}" y1="${pad.t}" x2="${xb}" y2="${pad.t + ph}" stroke="#0284C7" stroke-dasharray="3,2"/>
          <line x1="${xm}" y1="${pad.t}" x2="${xm}" y2="${pad.t + ph}" stroke="#D97706" stroke-dasharray="3,2"/>
          <text x="${(pad.l + xb) / 2}" y="12" font-size="7.6" fill="#0369A1" text-anchor="middle">流道成滴</text>
          <text x="${(xb + xm) / 2}" y="12" font-size="8.0" fill="#4A5568" text-anchor="middle">GDL 200μm 连续传输</text>
          <text x="${(xm + pad.l + pw) / 2}" y="12" font-size="7.6" fill="#B45309" text-anchor="middle" font-weight="600">MPL</text>
        `;
      } else {
        const isClBuf = structure.sourceModelId === 'cl';
        zoneBands = `
          <rect x="${pad.l}" y="${pad.t}" width="${xb - pad.l}" height="${ph}" fill="#E0F2FE"/>
          <rect x="${xb}" y="${pad.t}" width="${pad.l + pw - xb}" height="${ph}" fill="#F8FAFC"/>
          <line x1="${xb}" y1="${pad.t}" x2="${xb}" y2="${pad.t + ph}" stroke="#0284C7" stroke-dasharray="3,2"/>
          <text x="${(pad.l + xb) / 2}" y="12" font-size="7.6" fill="#0369A1" text-anchor="middle">${isClBuf ? 'MPL 缓冲' : '流道/缓冲'}</text>
          <text x="${(xb + pad.l + pw) / 2}" y="12" font-size="8.0" fill="#4A5568" text-anchor="middle">${isClBuf ? 'CL 催化层 (1.0μm)' : '多孔层内部'}</text>
        `;
      }
    } else {
      zoneBands = `<rect x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="#F7F8F9"/>`;
    }

    const totalLen = formatLength(L * dx);
    const effModel = modelId === 'twophase' ? (structure.sourceModelId || 'ptl') : modelId;
    const endLabels = effModel === 'cl'
      ? { left: 'MPL 侧', right: 'PEM 膜侧' }
      : effModel === 'ptl'
        ? { left: '流道侧', right: 'CL 侧' }
        : effModel === 'overview'
          ? { left: '流道/极板', right: 'PEM 膜' }
          : { left: '0', right: totalLen };

    // Real Converged Multi-Field Physical Profile Mode
    const hasValues = profileData?.primary?.some((v) => v !== null && Number.isFinite(v));
    if (hasValues) {
      const yMin = range?.vMin ?? 0;
      const yMax = Math.max(yMin + 1e-4, range?.vMax ?? 7.354);
      const sy = (v) => pad.t + ph * (1 - Math.max(0, Math.min(1, (v - yMin) / (yMax - yMin))));

      const isCoupledWO2 = modelId === 'twophase' && Boolean(profileData.secondary);
      const pal = CURVE_PALETTE[fieldId] || CURVE_PALETTE.o2;
      const pColor = isCoupledWO2 ? '#0284C7' : pal.primary;
      const sColor = isCoupledWO2 ? '#EA580C' : (fieldId === 'o2' && modelId === 'cl' ? '#B45309' : pal.secondary);

      const sxCurve = (arr) => (x) => pad.l + (x / Math.max(1, arr.length - 1)) * pw;
      const pSegs = buildSegments(profileData.primary, sxCurve(profileData.primary), sy);
      const sSegs = profileData.secondary ? buildSegments(profileData.secondary, sxCurve(profileData.secondary), sy) : [];

      const pLines = pSegs.map((pts) => `<polyline fill="none" stroke="${pColor}" stroke-width="2" points="${pts}"/>`).join('');
      const sLines = sSegs.map((pts) => `<polyline fill="none" stroke="${sColor}" stroke-width="1.8" stroke-dasharray="4,2" points="${pts}"/>`).join('');

      let refHtml = '';
      if (refLine && Number.isFinite(refLine.value) && refLine.value >= yMin && refLine.value <= yMax) {
        const ry = sy(refLine.value);
        refHtml = `
          <line x1="${pad.l}" y1="${ry.toFixed(1)}" x2="${pad.l + pw}" y2="${ry.toFixed(1)}" stroke="#DC2626" stroke-width="1" stroke-dasharray="3,2"/>
          <text x="${pad.l + 4}" y="${(ry - 2.5).toFixed(1)}" font-size="7.6" fill="#DC2626" text-anchor="start" font-family="monospace">${refLine.label}</text>
        `;
      }

      let legendHtml = '';
      if (profileLabels?.primary) {
        // Place single-curve O2 legend at bottom-left, and shift coupled dual-curve legend clear of left 100% inlet!
        const singleO2 = fieldId === 'o2' && !(profileLabels.secondary && sSegs.length > 0);
        const yLeg = singleO2 ? (pad.t + ph - 6) : (pad.t + 10);
        const x1 = isCoupledWO2 ? (pad.l + 44) : (pad.l + 5);
        legendHtml += `<line x1="${x1}" y1="${yLeg - 3}" x2="${x1 + 11}" y2="${yLeg - 3}" stroke="${pColor}" stroke-width="2"/>`;
        legendHtml += `<text x="${x1 + 14}" y="${yLeg}" font-size="7.8" fill="#14191F">${profileLabels.primary}</text>`;
        if (profileLabels.secondary && sSegs.length > 0) {
          const x2 = isCoupledWO2 ? (pad.l + 132) : (pad.l + 108);
          legendHtml += `<line x1="${x2}" y1="${yLeg - 3}" x2="${x2 + 11}" y2="${yLeg - 3}" stroke="${sColor}" stroke-width="1.8" stroke-dasharray="3,2"/>`;
          legendHtml += `<text x="${x2 + 14}" y="${yLeg}" font-size="7.8" fill="${sColor}">${profileLabels.secondary}</text>`;
        }
      }

      const fmtTick = (v) => (Math.abs(yMax - yMin) < 0.5 ? v.toFixed(2) : v.toFixed(1));
      const unitStr = range?.unit || fieldSpec.unit;
      const axisTitle = isCoupledWO2 ? `水-氧双向耦合 (${unitStr} · ${totalLen})` : `${fieldSpec.label} (${unitStr} · ${totalLen})`;

      svgEl.innerHTML = `
        ${zoneBands}
        <line x1="${pad.l}" y1="${pad.t + ph * 0.5}" x2="${pad.l + pw}" y2="${pad.t + ph * 0.5}" stroke="#E2E8F0"/>
        <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="#CBD2D9"/>
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#CBD2D9"/>
        ${refHtml}
        ${pLines}
        ${sLines}
        ${legendHtml}
        <text x="${pad.l - 4}" y="${pad.t + 4}" font-size="8" fill="#64748B" text-anchor="end" font-family="monospace">${fmtTick(yMax)}</text>
        <text x="${pad.l - 4}" y="${pad.t + ph * 0.5 + 3}" font-size="8" fill="#64748B" text-anchor="end" font-family="monospace">${fmtTick((yMin + yMax) * 0.5)}</text>
        <text x="${pad.l - 4}" y="${pad.t + ph}" font-size="8" fill="#64748B" text-anchor="end" font-family="monospace">${fmtTick(yMin)}</text>
        <text x="${pad.l}" y="${VH - 6}" font-size="7.8" fill="#0369A1" font-weight="600">${endLabels.left}</text>
        <text x="${pad.l + pw / 2}" y="${VH - 6}" font-size="7.8" fill="#4A5568" text-anchor="middle">${axisTitle}</text>
        <text x="${pad.l + pw}" y="${VH - 6}" font-size="7.8" fill="#1D4ED8" text-anchor="end" font-weight="600">${endLabels.right}</text>
      `;
      return;
    }

    // Empty / non-conducting phase notice (e.g., Proton H+ inside GDL, MPL, or PTL)
    if (fieldId === 'proton' && (modelId === 'gdl' || modelId === 'mpl' || modelId === 'ptl')) {
      const lbl = modelId === 'ptl' ? 'GDL + MPL (PTL)' : modelId.toUpperCase();
      svgEl.innerHTML = `
        ${zoneBands}
        <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="#CBD2D9"/>
        <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#CBD2D9"/>
        <text x="${pad.l + pw / 2}" y="${pad.t + ph / 2 - 4}" font-size="10" fill="#B45309" text-anchor="middle" font-weight="600">${lbl} 不含离聚物/质子膜，不传导 H⁺</text>
        <text x="${pad.l + pw / 2}" y="${pad.t + ph / 2 + 12}" font-size="8.5" fill="#64748B" text-anchor="middle">请切换至「总览」或「CL (5 nm)」查看三维质子电势 φ_m</text>
      `;
      return;
    }

    // Fallback: Active Conduction-Phase Volume Fraction
    const frac = new Float32Array(L);
    const planeN = H * W;
    for (let x = 0; x < L; x += 1) {
      let active = 0;
      for (let z = 0; z < W; z += 1) {
        for (let y = 0; y < H; y += 1) {
          if (fieldSpec.isActiveVoxel(modelId, phase[idx(x, y, z)])) active += 1;
        }
      }
      frac[x] = active / planeN;
    }
    const sy = (v) => pad.t + ph * (1 - Math.max(0, Math.min(1, v)));
    const pts = [];
    for (let x = 0; x < L; x += 1) pts.push(`${sx(x).toFixed(1)},${sy(frac[x]).toFixed(1)}`);
    const areaPts = `${sx(0).toFixed(1)},${(pad.t + ph).toFixed(1)} ${pts.join(' ')} ${sx(L - 1).toFixed(1)},${(pad.t + ph).toFixed(1)}`;

    svgEl.innerHTML = `
      ${zoneBands}
      <line x1="${pad.l}" y1="${pad.t + ph * 0.5}" x2="${pad.l + pw}" y2="${pad.t + ph * 0.5}" stroke="#E2E8F0"/>
      <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="#CBD2D9"/>
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="#CBD2D9"/>
      <polygon points="${areaPts}" fill="${fieldSpec.accent}" fill-opacity="0.14"/>
      <polyline fill="none" stroke="${fieldSpec.accent}" stroke-width="2" points="${pts.join(' ')}"/>
      <text x="${pad.l - 4}" y="${pad.t + 4}" font-size="8.2" fill="#64748B" text-anchor="end" font-family="monospace">100%</text>
      <text x="${pad.l - 4}" y="${pad.t + ph * 0.5 + 3}" font-size="8.2" fill="#64748B" text-anchor="end" font-family="monospace">50%</text>
      <text x="${pad.l - 4}" y="${pad.t + ph}" font-size="8.2" fill="#64748B" text-anchor="end" font-family="monospace">0%</text>
      <text x="${pad.l}" y="${VH - 6}" font-size="7.8" fill="#0369A1" font-weight="600">${endLabels.left}</text>
      <text x="${pad.l + pw / 2}" y="${VH - 6}" font-size="7.8" fill="#4A5568" text-anchor="middle">${fieldSpec.label} 传导相占比 (${totalLen})</text>
      <text x="${pad.l + pw}" y="${VH - 6}" font-size="7.8" fill="#1D4ED8" text-anchor="end" font-weight="600">${endLabels.right}</text>
    `;
  }

  return { update };
}
