/**
 * Real-time publication-quality SVG charts:
 *  1. Full-Stack O2 Profile across Flow Channel -> GDL -> MPL -> CL
 *     (shows under-channel vs under-rib concentration drop in GDL/MPL,
 *      and Pore vs Ionomer Henry-law jump inside CL!)
 *  2. CL Coupled Electrochemistry Profile: phi_m(x), phi_s(x), eta_loc(x), and i_loc(x)
 */
export function createCharts(o2Svg, clSvg) {
  function polyline(points) {
    return points.filter((p) => Number.isFinite(p[1])).map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
  }

  function updateO2Chart(snapshot, dims) {
    if (!snapshot || !o2Svg) return;
    const W = 316;
    const H = 148;
    const pad = { l: 34, r: 10, t: 20, b: 22 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const { LxCh, LxGdl, LxMpl, LxCl } = dims;
    const totalX = LxCh + LxGdl + LxMpl + LxCl;
    const cMax = Math.max(0.5, snapshot.params?.cIn || 7.354);
    const sx = (x) => pad.l + (x / (totalX - 1)) * pw;
    const sy = (v) => pad.t + ph * (1 - Math.max(0, Math.min(1, v / cMax)));

    const xGdl = sx(LxCh);
    const xMpl = sx(LxCh + LxGdl);
    const xCl = sx(LxCh + LxGdl + LxMpl);

    const mp = snapshot.macroProfile;
    const cp = snapshot.clProfile;

    const chPts = [];
    const ribPts = [];
    for (let x = 0; x < mp.mean.length; x += 1) {
      if (Number.isFinite(mp.underChannel[x])) chPts.push([sx(x), sy(mp.underChannel[x])]);
      if (x >= LxCh && Number.isFinite(mp.underRib[x])) ribPts.push([sx(x), sy(mp.underRib[x])]);
    }

    const clPorePts = [];
    const clIonPts = [];
    const clOff = LxCh + LxGdl + LxMpl;
    for (let x = 1; x < cp.poreO2.length - 1; x += 1) {
      if (Number.isFinite(cp.poreO2[x])) clPorePts.push([sx(clOff + x), sy(cp.poreO2[x])]);
      if (Number.isFinite(cp.ionO2[x])) clIonPts.push([sx(clOff + x), sy(cp.ionO2[x])]);
    }

    o2Svg.innerHTML = `
      <rect x="${pad.l}" y="${pad.t}" width="${xGdl - pad.l}" height="${ph}" fill="rgba(56,189,248,0.07)"/>
      <rect x="${xGdl}" y="${pad.t}" width="${xMpl - xGdl}" height="${ph}" fill="rgba(148,163,184,0.06)"/>
      <rect x="${xMpl}" y="${pad.t}" width="${xCl - xMpl}" height="${ph}" fill="rgba(100,116,139,0.09)"/>
      <rect x="${xCl}" y="${pad.t}" width="${pad.l + pw - xCl}" height="${ph}" fill="rgba(251,191,36,0.07)"/>
      <line x1="${xGdl}" y1="${pad.t}" x2="${xGdl}" y2="${pad.t + ph}" stroke="rgba(148,163,184,0.28)" stroke-dasharray="3,2"/>
      <line x1="${xMpl}" y1="${pad.t}" x2="${xMpl}" y2="${pad.t + ph}" stroke="rgba(148,163,184,0.28)" stroke-dasharray="3,2"/>
      <line x1="${xCl}" y1="${pad.t}" x2="${xCl}" y2="${pad.t + ph}" stroke="rgba(251,191,36,0.4)" stroke-dasharray="3,2"/>
      <line x1="${pad.l}" y1="${pad.t + ph * 0.5}" x2="${pad.l + pw}" y2="${pad.t + ph * 0.5}" stroke="rgba(148,163,184,0.12)"/>
      <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="rgba(148,163,184,0.3)"/>
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="rgba(148,163,184,0.3)"/>
      <polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${polyline(chPts)}"/>
      <polyline fill="none" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="4,2" points="${polyline(ribPts)}"/>
      <polyline fill="none" stroke="#2dd4bf" stroke-width="2" points="${polyline(clPorePts)}"/>
      <polyline fill="none" stroke="#fbbf24" stroke-width="1.8" points="${polyline(clIonPts)}"/>
      <text x="${(pad.l + xGdl) / 2}" y="13" fill="#7dd3fc" font-size="9.5" text-anchor="middle">流道</text>
      <text x="${(xGdl + xMpl) / 2}" y="13" fill="#cbd5e1" font-size="9.5" text-anchor="middle">GDL</text>
      <text x="${(xMpl + xCl) / 2}" y="13" fill="#cbd5e1" font-size="9.5" text-anchor="middle">MPL</text>
      <text x="${(xCl + pad.l + pw) / 2}" y="13" fill="#fde68a" font-size="9.5" text-anchor="middle">催化层 CL</text>
      <text x="${pad.l - 4}" y="${pad.t + 4}" fill="#94a3b8" font-size="9" text-anchor="end">${cMax.toFixed(1)}</text>
      <text x="${pad.l - 4}" y="${pad.t + ph * 0.5 + 3}" fill="#94a3b8" font-size="9" text-anchor="end">${(cMax * 0.5).toFixed(1)}</text>
      <text x="${pad.l - 4}" y="${pad.t + ph}" fill="#94a3b8" font-size="9" text-anchor="end">0</text>
      <g font-size="9" transform="translate(${pad.l + 4}, ${H - 6})">
        <line x1="0" y1="-3" x2="10" y2="-3" stroke="#38bdf8" stroke-width="2"/><text x="13" y="0" fill="#cbd5e1">沟道下</text>
        <line x1="52" y1="-3" x2="62" y2="-3" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="3,2"/><text x="65" y="0" fill="#cbd5e1">脊下</text>
        <line x1="94" y1="-3" x2="104" y2="-3" stroke="#2dd4bf" stroke-width="2"/><text x="107" y="0" fill="#cbd5e1">CL孔隙</text>
        <line x1="148" y1="-3" x2="158" y2="-3" stroke="#fbbf24" stroke-width="2"/><text x="161" y="0" fill="#cbd5e1">离聚物(亨利跳变)</text>
      </g>
    `;
  }

  function updateCLChart(snapshot) {
    if (!snapshot || !clSvg) return;
    const W = 316;
    const H = 142;
    const pad = { l: 34, r: 10, t: 16, b: 22 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const cp = snapshot.clProfile;
    const L = cp.phiM.length;
    const vMax = Math.max(0.2, (snapshot.params?.etaApp || 0.34) * 1.08);
    const sx = (x) => pad.l + ((x - 1) / Math.max(1, L - 3)) * pw;
    const syV = (v) => pad.t + ph * (1 - Math.max(0, Math.min(1, v / vMax)));

    let maxRxn = 1e-6;
    for (let x = 2; x < L - 2; x += 1) {
      if (cp.rxn[x] > maxRxn) maxRxn = cp.rxn[x];
    }

    const phiMPts = [];
    const phiSPts = [];
    const etaPts = [];
    const rxnBars = [];
    const barW = Math.max(2, pw / (L - 3) - 1);

    for (let x = 1; x < L - 1; x += 1) {
      const px = sx(x);
      if (Number.isFinite(cp.phiM[x])) phiMPts.push([px, syV(cp.phiM[x])]);
      if (Number.isFinite(cp.phiS[x])) phiSPts.push([px, syV(cp.phiS[x])]);
      if (Number.isFinite(cp.eta[x])) etaPts.push([px, syV(cp.eta[x])]);
      if (x >= 2 && x < L - 2 && cp.rxn[x] > 0) {
        const bh = Math.max(1, (cp.rxn[x] / maxRxn) * ph * 0.85);
        rxnBars.push(`<rect x="${(px - barW / 2).toFixed(1)}" y="${(pad.t + ph - bh).toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" fill="rgba(249,115,22,0.34)"/>`);
      }
    }

    clSvg.innerHTML = `
      <line x1="${pad.l}" y1="${pad.t + ph * 0.5}" x2="${pad.l + pw}" y2="${pad.t + ph * 0.5}" stroke="rgba(148,163,184,0.12)"/>
      <line x1="${pad.l}" y1="${pad.t + ph}" x2="${pad.l + pw}" y2="${pad.t + ph}" stroke="rgba(148,163,184,0.3)"/>
      <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${pad.t + ph}" stroke="rgba(148,163,184,0.3)"/>
      ${rxnBars.join('')}
      <polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${polyline(phiMPts)}"/>
      <polyline fill="none" stroke="#c084fc" stroke-width="1.8" points="${polyline(phiSPts)}"/>
      <polyline fill="none" stroke="#fbbf24" stroke-width="1.8" stroke-dasharray="3,2" points="${polyline(etaPts)}"/>
      <text x="${pad.l + 4}" y="12" fill="#94a3b8" font-size="9">← MPL 侧</text>
      <text x="${pad.l + pw - 4}" y="12" fill="#7dd3fc" font-size="9" text-anchor="end">PEM 质子膜侧 →</text>
      <text x="${pad.l - 4}" y="${pad.t + 4}" fill="#94a3b8" font-size="9" text-anchor="end">${vMax.toFixed(2)}V</text>
      <text x="${pad.l - 4}" y="${pad.t + ph}" fill="#94a3b8" font-size="9" text-anchor="end">0</text>
      <g font-size="9" transform="translate(${pad.l + 2}, ${H - 6})">
        <line x1="0" y1="-3" x2="10" y2="-3" stroke="#38bdf8" stroke-width="2"/><text x="13" y="0" fill="#cbd5e1">φ_m 质子</text>
        <line x1="62" y1="-3" x2="72" y2="-3" stroke="#c084fc" stroke-width="2"/><text x="75" y="0" fill="#cbd5e1">φ_s 电子</text>
        <line x1="124" y1="-3" x2="134" y2="-3" stroke="#fbbf24" stroke-width="2" stroke-dasharray="3,2"/><text x="137" y="0" fill="#cbd5e1">η 过电势</text>
        <rect x="186" y="-7" width="8" height="7" fill="rgba(249,115,22,0.65)"/><text x="197" y="0" fill="#cbd5e1">反应分布</text>
      </g>
    `;
  }

  return { updateO2Chart, updateCLChart };
}
