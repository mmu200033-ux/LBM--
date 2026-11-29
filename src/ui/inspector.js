import { E7, W7 } from '../engine/cl-coupled-d3q7.js';
import { CL_PHASE, CL_PHASE_META } from '../engine/phases.js';

const SUBSTEP_META = [
  {
    key: 'stream',
    label: '1. 迁移/共轭',
    desc: '6 个运动方向沿离散速度 e_k 迁移至邻格；跨越孔隙↔离聚物界面时应用亨利定律 H_i 与界面传质阻力 k_is 共轭传递。',
    eq: 'g_k(x+e_k) = f_k(x)   |   c_pore / c_ion = H_i',
  },
  {
    key: 'bounce',
    label: '2. 固壁反弹',
    desc: '撞向碳载体/铂固相或外墙的分量执行半步反弹 (Bounce-Back)，保证固壁无穿透零通量。',
    eq: 'g_{k̄}(x_f) = g_k(x_s)',
  },
  {
    key: 'inlet',
    label: '3. 边界注入',
    desc: 'MPL 入口 (x=1) 施加来自上游微孔层的 O₂ 浓度与 φ_s=0 边界；PEM 侧 (x=L-2) 施加质子电势 φ_m=η_app。',
    eq: 'g_1(1) = 2 w_1 c_MPL − g_2(1)',
  },
  {
    key: 'macro',
    label: '4. 宏观量统计',
    desc: '三套分布函数分别对 7 个方向求和，得到局部氧气浓度 c_O2、质子电势 φ_m、电子电势 φ_s 及扩散通量 J。',
    eq: 'c = Σ g_k,   φ_m = Σ g_k^ion,   φ_s = Σ g_k^ele',
  },
  {
    key: 'reaction',
    label: '5. B-V 反应',
    desc: '在 Pt/离聚物三相界面计算局部过电势 η_loc = φ_m − φ_s，由 Butler-Volmer 方程求得局部反应电流 i_loc 与耗氧源项。',
    eq: 'i_loc = (i₀/c_refΔx)·c·N_Pt·[exp(α_c nFη/RT) − exp(−α_a nFη/RT)]',
  },
  {
    key: 'collide',
    label: '6. MRT 碰撞',
    desc: '将分布函数变换至正交矩空间 (M₀..M₆)，以不同弛豫时间 τ, τ₄ 向平衡态松弛并扣除电化学源汇项。',
    eq: 'm* = m − S(m − m^eq) + Δt·Q_rxn',
  },
];

const STATUS_STYLE = {
  flow:      { color: '#22d3ee', label: '自由迁移' },
  conjugate: { color: '#60a5fa', label: '共轭溶解' },
  bounce:    { color: '#fb7185', label: '固壁反弹' },
  reaction:  { color: '#fbbf24', label: 'Pt反应界面' },
  wall:      { color: '#64748b', label: '域壁面' },
};

const DIR_LABELS = ['f₀ (静止)', 'f₁ (+X)', 'f₂ (−X)', 'f₃ (+Y)', 'f₄ (−Y)', 'f₅ (+Z)', 'f₆ (−Z)'];

/**
 * Microscopic D3Q7 Stencil + 6-Substep Physics Formula & Distribution Table Inspector.
 */
export function createMicroInspector(container) {
  const stepperEl = container.querySelector('#micro-stepper');
  const formulaEl = container.querySelector('#micro-formula');
  const svgEl = container.querySelector('#micro-stencil');
  const tbodyEl = container.querySelector('#micro-dist-rows');
  const phaseTag = container.querySelector('#micro-phase-tag');
  const stepBadge = container.querySelector('#micro-step-badge');
  const mC = container.querySelector('#m-c');
  const mPhiM = container.querySelector('#m-phim');
  const mPhiS = container.querySelector('#m-phis');
  const mEta = container.querySelector('#m-eta');
  const mTau = container.querySelector('#m-tau');
  const mRxn = container.querySelector('#m-rxn');

  // Render static 6-substep chips
  stepperEl.innerHTML = SUBSTEP_META.map((s, idx) =>
    `<div class="sub-chip" data-sub="${idx}">${s.label}</div>`,
  ).join('');

  // Build isometric 3D D3Q7 stencil SVG
  const cx = 158;
  const cy = 104;
  const sc = 48;
  const iso = (x, y, z) => ({ x: cx + (x - y) * sc * 0.866, y: cy - z * sc + (x + y) * sc * 0.5 });

  const markers = Object.entries(STATUS_STYLE).map(([k, st]) =>
    `<marker id="mk-${k}" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L0,6 L6,3 z" fill="${st.color}"/></marker>`,
  ).join('');

  const arrows = E7.slice(1).map((d, k) => {
    const p = iso(...d);
    const lx = p.x + d[0] * 22 + (d[1] !== 0 ? d[1] * 20 : 0);
    const ly = p.y - (d[2] !== 0 ? d[2] * 14 : (d[0] + d[1]) * 6);
    return `
      <g id="st-arr-${k}">
        <line id="st-ln-${k}" x1="${cx}" y1="${cy}" x2="${p.x}" y2="${p.y}" stroke="#22d3ee" stroke-width="2.2" marker-end="url(#mk-flow)"/>
        <circle id="st-dt-${k}" cx="${p.x}" cy="${p.y}" r="4.2" fill="#22d3ee"/>
        <text x="${lx}" y="${ly}" font-size="9.5" fill="#94a3b8" text-anchor="middle">${DIR_LABELS[k + 1]}</text>
        <text id="st-val-${k + 1}" x="${lx}" y="${ly + 11}" font-size="9.5" fill="#f8fafc" font-family="JetBrains Mono,monospace" text-anchor="middle">—</text>
      </g>
    `;
  }).join('');

  const legend = Object.values(STATUS_STYLE).map((st, idx) =>
    `<circle cx="${12 + idx * 60}" cy="196" r="3" fill="${st.color}"/><text x="${18 + idx * 60}" y="199" font-size="8.8" fill="#94a3b8">${st.label}</text>`,
  ).join('');

  svgEl.innerHTML = `
    <defs>${markers}</defs>
    ${arrows}
    <circle cx="${cx}" cy="${cy}" r="7.5" fill="#fbbf24" stroke="#0f172a" stroke-width="1.5"/>
    <text x="${cx + 12}" y="${cy - 10}" font-size="9.5" fill="#fde68a" text-anchor="start">f₀</text>
    <text id="st-val-0" x="${cx + 12}" y="${cy + 1}" font-size="9.5" fill="#f8fafc" font-family="JetBrains Mono,monospace" text-anchor="start">—</text>
    ${legend}
  `;

  function update(micro) {
    if (!micro) return;
    const subIdx = micro.lastSubstep;
    stepperEl.querySelectorAll('.sub-chip').forEach((el, i) => {
      el.classList.toggle('active', i === subIdx);
    });

    const meta = SUBSTEP_META[subIdx >= 0 ? subIdx : 0];
    formulaEl.innerHTML = `<strong>${meta.label}</strong>：${meta.desc}<code>${meta.eq}</code>`;

    const node = micro.node;
    const pMeta = CL_PHASE_META[node.phase] || CL_PHASE_META[CL_PHASE.PORE];
    phaseTag.textContent = pMeta.name + (node.ptCount > 0 ? ` · ${node.ptCount} 邻铂活性位` : '');
    phaseTag.style.borderColor = pMeta.hex;
    phaseTag.style.color = pMeta.hex;
    stepBadge.textContent = `步 ${micro.t} · 子步 ${subIdx >= 0 ? subIdx + 1 : 0}/6`;

    mC.textContent = node.c.toFixed(3);
    mPhiM.textContent = node.phiM.toFixed(3);
    mPhiS.textContent = node.phiS.toFixed(4);
    mEta.textContent = node.etaLoc.toFixed(3);
    mTau.textContent = node.tau.toFixed(3);
    mRxn.textContent = node.iLoc > 0 ? node.iLoc.toExponential(1) : '0';

    const beforeF = micro.history?.beforeF || node.f;
    const afterF = micro.history?.afterF || node.f;

    const isFluid = node.phase === CL_PHASE.PORE || node.phase === CL_PHASE.IONOMER || node.phase === CL_PHASE.BUFFER;
    for (let k = 0; k < 6; k += 1) {
      const grp = svgEl.querySelector(`#st-arr-${k}`);
      if (!isFluid) {
        grp.style.opacity = '0.25';
      } else {
        grp.style.opacity = '1';
        const st = micro.neighbors[k]?.status || 'flow';
        const style = STATUS_STYLE[st] || STATUS_STYLE.flow;
        svgEl.querySelector(`#st-ln-${k}`).setAttribute('stroke', style.color);
        svgEl.querySelector(`#st-ln-${k}`).setAttribute('marker-end', `url(#mk-${st})`);
        svgEl.querySelector(`#st-dt-${k}`).setAttribute('fill', style.color);
      }
    }

    for (let k = 0; k < 7; k += 1) {
      const vEl = svgEl.querySelector(`#st-val-${k}`);
      if (vEl) vEl.textContent = isFluid ? afterF[k].toFixed(3) : '—';
    }

    if (!isFluid) {
      tbodyEl.innerHTML = '<tr><td colspan="5" style="text-align:center;color:#94a3b8;padding:10px;">固相格点不传输 O₂（仅碳/铂传导电子 φ_s）</td></tr>';
      return;
    }

    tbodyEl.innerHTML = DIR_LABELS.map((lbl, k) => {
      const b = beforeF[k];
      const a = afterF[k];
      const d = a - b;
      const cls = d > 1e-5 ? 'd-pos' : d < -1e-5 ? 'd-neg' : 'd-zero';
      const stKey = k === 0 ? null : (micro.neighbors[k - 1]?.status || 'flow');
      const stHtml = stKey
        ? `<span style="color:${STATUS_STYLE[stKey].color}">${STATUS_STYLE[stKey].label}</span>`
        : '<span style="color:#64748b">静止</span>';
      return `<tr>
        <td>${lbl}</td>
        <td>${b.toFixed(3)}</td>
        <td>${a.toFixed(3)}</td>
        <td class="${cls}">${d >= 0 ? '+' : ''}${d.toFixed(3)}</td>
        <td>${stHtml}</td>
      </tr>`;
    }).join('');
  }

  return { update };
}
