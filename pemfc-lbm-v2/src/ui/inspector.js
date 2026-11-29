import { PHASE_STYLES, CL_PHASE, POROUS_PHASE, OVERVIEW_PHASE } from '../engine/phases.js';
import { formatLength } from '../engine/units.js';

const E7 = [
  [0, 0, 0],
  [1, 0, 0], [-1, 0, 0],
  [0, 1, 0], [0, -1, 0],
  [0, 0, 1], [0, 0, -1],
];
const W7 = [0.25, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125];
const DIR_LABELS = ['f₀ (静止)', 'f₁ (+X)', 'f₂ (−X)', 'f₃ (+Y)', 'f₄ (−Y)', 'f₅ (+Z)', 'f₆ (−Z)'];

const STATUS_STYLE = {
  flow:      { color: '#0F766E', label: '迁移' },
  bounce:    { color: '#C2410C', label: '反弹' },
  conjugate: { color: '#0284C7', label: '共轭界面' },
  reaction:  { color: '#B45309', label: 'Pt 界面' },
  wall:      { color: '#475569', label: '壁面' },
};

const SUBSTEP_FORMULAS = {
  stream:   '子步 1/6 · 迁移与共轭界面：g_k(x+e_k) = f_k(x)，孔隙↔离聚物按 H_i=1.5、k_is 耦合',
  bounce:   '子步 2/6 · 固壁半步反弹：遇到碳/铂/纤维壁面时 g_opp = g_in（零通量）',
  inlet:    '子步 3/6 · 入口反反弹 Dirichlet：g₁ = 2·w₁·c_in − g₂（维持 c_in）',
  macro:    '子步 4/6 · 宏观浓度汇总：c(x,t) = Σ_{k=0..6} g_k(x,t)',
  reaction: '子步 5/6 · Butler-Volmer 电化学消耗：Pt 相邻离聚物按 η=0.30 V 扣减源项 S_O2',
  collide:  '子步 6/6 · D3Q7 MRT 矩空间松弛：m* = m − S(m − m^eq) + 源项修正 → f_k',
};

const wrap = (v, n) => ((v % n) + n) % n;

function classifyNeighbor(structure, x, y, z, dx, dy, dz) {
  const { L, H, W, phase, modelId } = structure;
  const nx = x + dx;
  if (nx < 0 || nx >= L) return 'wall';
  const ny = modelId === 'overview' ? Math.max(0, Math.min(H - 1, y + dy)) : wrap(y + dy, H);
  const nz = wrap(z + dz, W);
  const selfP = phase[x + L * (y + H * z)];
  const nbrP = phase[nx + L * (ny + H * nz)];

  if (modelId === 'cl') {
    if (nbrP === CL_PHASE.WALL) return 'wall';
    if (nbrP === CL_PHASE.CARBON) return 'bounce';
    if (nbrP === CL_PHASE.PT) return selfP === CL_PHASE.IONOMER ? 'reaction' : 'bounce';
    if (((selfP === CL_PHASE.PORE || selfP === CL_PHASE.BUFFER) && nbrP === CL_PHASE.IONOMER) ||
        (selfP === CL_PHASE.IONOMER && (nbrP === CL_PHASE.PORE || nbrP === CL_PHASE.BUFFER))) {
      return 'conjugate';
    }
    return 'flow';
  }
  if (modelId === 'gdl' || modelId === 'mpl' || modelId === 'ptl') {
    return nbrP === POROUS_PHASE.PORE ? 'flow' : 'bounce';
  }
  if (nbrP === OVERVIEW_PHASE.RIB || nbrP === OVERVIEW_PHASE.GDL_FIBER || nbrP === OVERVIEW_PHASE.PEM) return 'bounce';
  return 'flow';
}

/**
 * Section 02 Inspector (Scheme A Light Swiss Style):
 * Displays selected voxel coordinates, phase, physical scale (Δx, c, τ, D / d_p),
 * crisp D3Q7 7-direction SVG stencil, and live 6-substep f₀..f₆ before/after values.
 */
export function createInspector(container) {
  const svg = container.querySelector('#d3q7-stencil');
  const tbody = container.querySelector('#dist-rows');
  const phaseTag = container.querySelector('#insp-phase');
  const caption = container.querySelector('#dist-caption');
  const mDpLabel = container.querySelector('#m-dp-label');
  const mDp = container.querySelector('#m-dp');
  const mTau = container.querySelector('#m-tau');
  const mD = container.querySelector('#m-d');
  const mDx = container.querySelector('#m-dx');
  const overviewNotice = container.querySelector('#insp-overview-notice');

  const cx = 144;
  const cy = 96;
  const sc = 46;
  const iso = (x, y, z) => ({ x: cx + (x - y) * sc * 0.866, y: cy - z * sc + (x + y) * sc * 0.5 });

  const defs = Object.entries(STATUS_STYLE).map(([k, st]) =>
    `<marker id="ah-${k}" markerWidth="6" markerHeight="6" refX="5.2" refY="3" orient="auto"><path d="M0,0 L0,6 L6,3 z" fill="${st.color}"/></marker>`,
  ).join('');

  const arrows = E7.slice(1).map((d, k) => {
    const p = iso(...d);
    const lx = p.x + d[0] * 21 + (d[1] !== 0 ? d[1] * 20 : 0);
    const ly = p.y - (d[2] !== 0 ? d[2] * 14 : (d[0] + d[1]) * 6);
    return `
      <g id="st-g-${k}">
        <line id="st-l-${k}" x1="${cx}" y1="${cy}" x2="${p.x}" y2="${p.y}" stroke="#0F766E" stroke-width="2.2" marker-end="url(#ah-flow)"/>
        <circle id="st-c-${k}" cx="${p.x}" cy="${p.y}" r="3.8" fill="#0F766E"/>
        <text x="${lx}" y="${ly}" font-size="9.5" fill="#4A5568" text-anchor="middle">${DIR_LABELS[k + 1]}</text>
      </g>
    `;
  }).join('');

  const legend = Object.values(STATUS_STYLE).map((st, idx) =>
    `<circle cx="${10 + idx * 55}" cy="186" r="3" fill="${st.color}"/><text x="${16 + idx * 55}" y="189" font-size="8.8" fill="#4A5568">${st.label}</text>`,
  ).join('');

  svg.innerHTML = `
    <rect x="0.5" y="0.5" width="287" height="197" rx="6" fill="#F7F8F9" stroke="#DFE3E8"/>
    <defs>${defs}</defs>
    ${arrows}
    <circle cx="${cx}" cy="${cy}" r="6.5" fill="#D97706" stroke="#FFFFFF" stroke-width="1.5"/>
    <text x="12" y="20" font-size="9.5" fill="#B45309" font-weight="600">● f₀ (静止中心)</text>
    ${legend}
  `;

  function fmtVal(v) {
    if (!Number.isFinite(v)) return '—';
    if (Math.abs(v) < 1e-4) return v === 0 ? '0.000' : v.toExponential(1);
    return v.toFixed(3);
  }

  function update(structure, x, y, z, microInfo = null) {
    if (!structure) return;
    const { L, H, W, dx, phase, modelId, poreSize, previewTau, previewD } = structure;
    const i = x + L * (y + H * z);
    const p = phase[i];
    const styles = PHASE_STYLES[modelId];
    const meta = styles[p] || { name: `相 ${p}`, hex: '#64748B', solid: false };

    phaseTag.textContent = meta.name;
    phaseTag.style.borderColor = meta.hex;
    phaseTag.style.color = meta.hex;

    const isOverview = modelId === 'overview';
    overviewNotice.hidden = !isOverview;
    mDx.textContent = formatLength(dx);

    const node = microInfo?.node || null;
    if (node && node.fluid) {
      if (mDpLabel) mDpLabel.textContent = '格点 O₂ 浓度 c';
      mDp.textContent = `${node.c.toFixed(3)} mol/m³`;
      mTau.textContent = node.tau.toFixed(4);
      if (modelId === 'cl') {
        mD.textContent = `${(node.D * 1e6).toFixed(3)}`;
      } else {
        mD.textContent = `${(node.D).toFixed(3)} lat`;
      }
    } else {
      if (mDpLabel) mDpLabel.textContent = '局部孔径 d_p';
      if (poreSize && p === CL_PHASE.PORE) {
        mDp.textContent = `${(poreSize[i] * dx * 1e9).toFixed(1)} nm`;
      } else {
        mDp.textContent = '—';
      }
      if (previewTau && previewTau[i] > 0) {
        mTau.textContent = previewTau[i].toFixed(3);
        mD.textContent = `${(previewD[i] * 1e6).toFixed(3)}`;
      } else {
        mTau.textContent = '—';
        mD.textContent = '—';
      }
    }

    const isFluidO2 = (modelId === 'cl' && (p === CL_PHASE.PORE || p === CL_PHASE.IONOMER || p === CL_PHASE.BUFFER)) ||
      ((modelId === 'gdl' || modelId === 'mpl' || modelId === 'ptl') && p === POROUS_PHASE.PORE) ||
      (modelId === 'overview' && (p === OVERVIEW_PHASE.PORE || p === OVERVIEW_PHASE.MPL_HOMOG || p === OVERVIEW_PHASE.CL_HOMOG));

    const statuses = E7.slice(1).map((d) => classifyNeighbor(structure, x, y, z, ...d));
    const afterF = microInfo?.afterF || node?.f || null;
    const beforeF = microInfo?.beforeF || null;

    for (let k = 0; k < 6; k += 1) {
      const grp = svg.querySelector(`#st-g-${k}`);
      const line = svg.querySelector(`#st-l-${k}`);
      if (!isFluidO2) {
        grp.style.opacity = '0.22';
        line.setAttribute('stroke-width', '2.0');
      } else {
        grp.style.opacity = '1';
        const st = statuses[k];
        line.setAttribute('stroke', STATUS_STYLE[st].color);
        line.setAttribute('marker-end', `url(#ah-${st})`);
        svg.querySelector(`#st-c-${k}`).setAttribute('fill', STATUS_STYLE[st].color);
        if (afterF) {
          const w = 1.6 + Math.min(2.6, (afterF[k + 1] / 0.92) * 2.2);
          line.setAttribute('stroke-width', w.toFixed(2));
        } else {
          line.setAttribute('stroke-width', '2.2');
        }
      }
    }

    if (isOverview) {
      caption.textContent = '总览展示 1:1 尺度与跨层分布；切至 GDL/MPL/CL 分区可做 6 子步格点剖析';
    } else if (microInfo?.substepName && SUBSTEP_FORMULAS[microInfo.substepName]) {
      const rxnNote = node?.src > 0 ? ` · 本步消耗 ${node.src.toExponential(2)}` : '';
      caption.textContent = `${SUBSTEP_FORMULAS[microInfo.substepName]}${rxnNote}`;
    } else if (afterF) {
      caption.textContent = `当前步 t = ${microInfo.t}（点击“时间步”可逐子步查看迁移/反弹/反应/碰撞）`;
    } else {
      caption.textContent = '已识别 6 邻域界面类型（切至“时间步”可追踪 6 子步数值）';
    }

    if (!isFluidO2) {
      tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:#8391A2;padding:10px;">该固相格点不参与氧气迁移（仅反弹边界）</td></tr>';
      return;
    }

    tbody.innerHTML = DIR_LABELS.map((lbl, k) => {
      const stKey = k === 0 ? null : statuses[k - 1];
      const stHtml = stKey
        ? `<span class="st-dot" style="background:${STATUS_STYLE[stKey].color}"></span>${STATUS_STYLE[stKey].label}`
        : '<span style="color:#8391A2">—</span>';
      const bVal = beforeF ? beforeF[k] : NaN;
      const aVal = afterF ? afterF[k] : NaN;
      const diff = (Number.isFinite(aVal) && Number.isFinite(bVal)) ? aVal - bVal : 0;
      const aCls = Math.abs(diff) > 1e-5 ? (diff > 0 ? 'delta-pos' : 'delta-neg') : '';
      return `<tr>
        <td>${lbl}</td>
        <td>${W7[k].toFixed(3)}</td>
        <td class="${Number.isFinite(bVal) ? '' : 'muted'}">${fmtVal(bVal)}</td>
        <td class="${Number.isFinite(aVal) ? aCls : 'muted'}">${fmtVal(aVal)}</td>
        <td>${stHtml}</td>
      </tr>`;
    }).join('');
  }

  return { update };
}
