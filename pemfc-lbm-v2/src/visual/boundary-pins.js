import * as THREE from 'three';

/**
 * Publication-Grade (JPS / Nature / COMSOL / CAD) 3D Boundary System:
 *   1. Thin translucent frosted-glass physical reference slabs attached flush to
 *      outer model boundaries (e.g. pale-blue PEM membrane sheet on CL's +X face,
 *      terracotta CL interface sheet on PTL's +X face, crisp hairline channel frame
 *      on PTL's -X face) so physical orientation reads immediately from geometry alone.
 *   2. Live 3D -> 2D projected 1px SVG CAD Dimension Brackets (along the top edge)
 *      and smart auto-flipping 45° Elbow Leader Lines (at the -X and +X faces) with
 *      restrained 11px typography — zero chunky 3D billboard text, zero floating cards.
 */

const SVG_NS = 'http://www.w3.org/2000/svg';

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  return el;
}

/**
 * Builds subtle translucent reference boundary slabs + 1px edge outlines inside the 3D scene.
 */
export function createBoundarySlabs3D({
  modelId,
  L, H, W,
  isTwoPhase = false,
  inFieldView = false,
} = {}) {
  const group = new THREE.Group();
  if (!modelId || !L || !H || !W) return group;

  const addSlab = ({ xCenter, thickness, colorHex, edgeHex, opacity, edgeOpacity }) => {
    const geo = new THREE.BoxGeometry(thickness, H, W);
    const mat = new THREE.MeshLambertMaterial({
      color: colorHex,
      transparent: true,
      opacity,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(xCenter, 0, 0);
    mesh.renderOrder = inFieldView ? 1 : 3;
    group.add(mesh);

    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(geo),
      new THREE.LineBasicMaterial({ color: edgeHex, transparent: true, opacity: edgeOpacity }),
    );
    edges.position.set(xCenter, 0, 0);
    edges.renderOrder = inFieldView ? 4 : 4;
    group.add(edges);
  };

  const addOpenFrame = ({ xPos, colorHex, opacity = 0.42 }) => {
    const hh = H * 0.5;
    const hw = W * 0.5;
    const pts = [
      new THREE.Vector3(xPos, -hh, -hw),
      new THREE.Vector3(xPos, hh, -hw),
      new THREE.Vector3(xPos, hh, hw),
      new THREE.Vector3(xPos, -hh, hw),
      new THREE.Vector3(xPos, -hh, -hw),
    ];
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity }),
    );
    line.renderOrder = 4;
    group.add(line);
  };

  const gap = 0.25;
  if (modelId === 'cl') {
    // Right (+X): Translucent sky-glass PEM proton-exchange membrane reference sheet
    const pemThick = Math.max(1.8, L * 0.032);
    addSlab({
      xCenter: L * 0.5 + pemThick * 0.5 + gap,
      thickness: pemThick,
      colorHex: 0x38bdf8,
      edgeHex: 0x0284c7,
      opacity: inFieldView ? 0.18 : 0.26,
      edgeOpacity: 0.48,
    });
    // Left (-X): Subtle warm-stone MPL contact frame (never blocks O2 inlet or emerging droplets)
    if (!isTwoPhase) {
      const mplThick = Math.max(1.2, L * 0.02);
      addSlab({
        xCenter: -L * 0.5 - mplThick * 0.5 - gap,
        thickness: mplThick,
        colorHex: 0x78716c,
        edgeHex: 0x57534e,
        opacity: inFieldView ? 0.11 : 0.16,
        edgeOpacity: 0.38,
      });
    } else {
      addOpenFrame({ xPos: -L * 0.5, colorHex: 0xb45309, opacity: 0.42 });
    }
  } else if (modelId === 'ptl') {
    // Right (+X): Translucent warm-terracotta CL catalyst-layer reference sheet (matches Overview CL color)
    const clThick = Math.max(1.8, L * 0.024);
    addSlab({
      xCenter: L * 0.5 + clThick * 0.5 + gap,
      thickness: clThick,
      colorHex: 0xd97706,
      edgeHex: 0xb45309,
      opacity: inFieldView ? 0.16 : 0.22,
      edgeOpacity: 0.48,
    });
    // Left (-X): Crisp sky-blue open gas-channel perimeter hairline
    addOpenFrame({ xPos: -L * 0.5, colorHex: 0x0284c7, opacity: 0.45 });
  }

  return group;
}

export function disposeBoundarySlabs3D(group) {
  if (!group) return;
  for (const ch of group.children) {
    if (ch.geometry) ch.geometry.dispose();
    if (ch.material) ch.material.dispose();
  }
  group.clear();
}

/**
 * Builds the spec for crisp 1px CAD dimension brackets (top edge) & 45° elbow leader lines (sides).
 */
function buildCalloutSpec({ modelId, L, H, W, dx = null, isTwoPhase = false, xBuf1 = null, xMpl0 = null }) {
  const xw = (v) => v - L * 0.5;
  const yTop = H * 0.5;
  const yMid = -H * 0.04;
  const zFront = W * 0.5;
  const brackets = [];
  const leaders = [];

  if (modelId === 'cl') {
    if (isTwoPhase && xBuf1 > 1 && xBuf1 < L - 1) {
      brackets.push({ x0: xw(0), x1: xw(xBuf1), label: 'MPL 缓冲出口', color: '#B45309' });
      brackets.push({ x0: xw(xBuf1), x1: xw(L), label: 'CL 催化层', color: '#334155' });
    } else {
      const lenNm = dx ? Math.round(L * dx * 1e9) : 400;
      const lenLbl = lenNm >= 1000 ? `${(lenNm / 1000).toFixed(1)} μm` : `${lenNm} nm`;
      brackets.push({ x0: xw(0), x1: xw(L), label: `CL 催化层 · ${lenLbl}`, color: '#334155' });
    }
    leaders.push({
      x: xw(0),
      y: yMid,
      zHalf: zFront,
      title: 'MPL 微孔层侧',
      sub: isTwoPhase ? '液滴突破出口' : 'O₂/e⁻ 进 · 水出',
      color: '#B45309',
    });
    leaders.push({
      x: xw(L),
      y: yMid,
      zHalf: zFront,
      title: 'PEM 质子膜侧',
      sub: isTwoPhase ? '致密阻水闭壁' : 'H⁺ 进 · 阻气',
      color: '#0369A1',
    });
  } else if (modelId === 'ptl') {
    const xm = xMpl0 ?? Math.round(L * (100 / 115));
    if (isTwoPhase && xBuf1 > 1 && xBuf1 < L - 1) {
      brackets.push({ x0: xw(0), x1: xw(xBuf1), label: '流道', color: '#0369A1' });
      brackets.push({ x0: xw(xBuf1), x1: xw(xm), label: 'GDL · 200 μm', color: '#334155' });
      brackets.push({ x0: xw(xm), x1: xw(L), label: 'MPL 30μm', color: '#B45309' });
    } else {
      brackets.push({ x0: xw(0), x1: xw(xm), label: 'GDL · 200 μm', color: '#334155' });
      brackets.push({ x0: xw(xm), x1: xw(L), label: 'MPL 30μm', color: '#B45309' });
    }
    leaders.push({
      x: xw(0),
      y: yMid,
      zHalf: zFront,
      title: isTwoPhase ? '气体流道成滴区' : '气体流道侧',
      sub: isTwoPhase ? '仅在 GDL 外成滴' : 'O₂ 进 · 排水',
      color: '#0369A1',
    });
    leaders.push({
      x: xw(L),
      y: yMid,
      zHalf: zFront,
      title: 'CL 催化层侧',
      sub: isTwoPhase ? '经 MPL 进水' : '贴合 MPL 侧',
      color: '#B45309',
    });
  } else if (modelId === 'overview') {
    const xb = isTwoPhase ? (xBuf1 ?? 22) : 40;
    const xm = isTwoPhase ? (xMpl0 ?? 56) : 120;
    brackets.push({ x0: xw(0), x1: xw(xb), label: '极板/流道', color: '#0369A1' });
    brackets.push({ x0: xw(xb), x1: xw(xm), label: 'GDL · 200 μm', color: '#334155' });
    brackets.push({ x0: xw(xm), x1: xw(L), label: 'MPL·CL·PEM', color: '#B45309' });
    leaders.push({
      x: xw(0),
      y: yMid,
      zHalf: zFront,
      title: '流道 / 双极板',
      sub: isTwoPhase ? '上沟成滴 · 下脊淹没' : 'O₂/e⁻ 进 · 排水',
      color: '#0369A1',
    });
    leaders.push({
      x: xw(L),
      y: yMid,
      zHalf: zFront,
      title: 'PEM 质子膜',
      sub: 'H⁺ 进 · 阻气',
      color: '#0369A1',
    });
  }

  return { yTop, zFront, brackets, leaders };
}

/**
 * Mounts a crisp live-projected 1px SVG CAD engineering annotation layer on `studio`.
 * Automatically flips leader-line elbows outward as the user rotates 360° and
 * never draws heavy cards, thick white sticker outlines, or fixed arrows.
 */
export function mountCadCallouts(studio, svgOverlay, opts = {}) {
  studio.setOverlayUpdater(null);
  if (!svgOverlay) return;
  svgOverlay.innerHTML = '';
  const { modelId, L, H, W, visibleFn = null } = opts;
  if (!modelId || !L || !H || !W) return;

  const spec = buildCalloutSpec(opts);
  const gAll = svgEl('g');
  svgOverlay.appendChild(gAll);

  // Pre-build reusable SVG primitives (zero DOM churn during 60 FPS orbiting!)
  const bracketNodes = spec.brackets.map((b) => {
    const g = svgEl('g', { class: 'cad-bracket' });
    const t0 = svgEl('line', { stroke: '#64748B', 'stroke-width': '1', 'stroke-opacity': '0.62' });
    const t1 = svgEl('line', { stroke: '#64748B', 'stroke-width': '1', 'stroke-opacity': '0.62' });
    const bar = svgEl('line', { stroke: b.color, 'stroke-width': '1', 'stroke-opacity': '0.78' });
    const d0 = svgEl('circle', { r: '2', fill: b.color, 'fill-opacity': '0.85' });
    const d1 = svgEl('circle', { r: '2', fill: b.color, 'fill-opacity': '0.85' });
    const txt = svgEl('text', {
      fill: b.color,
      'font-size': '10.5',
      'font-weight': '600',
      'text-anchor': 'middle',
      class: 'cad-dim-text',
    });
    txt.textContent = b.label;
    g.append(t0, t1, bar, d0, d1, txt);
    gAll.appendChild(g);
    return {
      ...b,
      p0: new THREE.Vector3(b.x0, spec.yTop, 0),
      p1: new THREE.Vector3(b.x1, spec.yTop, 0),
      g, t0, t1, bar, d0, d1, txt,
    };
  });

  const leaderNodes = spec.leaders.map((ld) => {
    const g = svgEl('g', { class: 'cad-leader' });
    const dot = svgEl('circle', { r: '2.6', fill: ld.color, stroke: '#F1F3F5', 'stroke-width': '1.2' });
    const poly = svgEl('polyline', {
      fill: 'none',
      stroke: ld.color,
      'stroke-width': '1.1',
      'stroke-opacity': '0.85',
    });
    const title = svgEl('text', {
      fill: '#0F172A',
      'font-size': '11',
      'font-weight': '650',
      class: 'cad-leader-title',
    });
    title.textContent = ld.title;
    const sub = svgEl('text', {
      fill: '#64748B',
      'font-size': '9.5',
      'font-weight': '500',
      class: 'cad-leader-sub',
    });
    sub.textContent = ld.sub || '';
    g.append(poly, dot, title, sub);
    gAll.appendChild(g);
    return {
      ...ld,
      pCenter: new THREE.Vector3(ld.x, ld.y, 0),
      pNeg: new THREE.Vector3(ld.x, ld.y, -ld.zHalf),
      pPos: new THREE.Vector3(ld.x, ld.y, ld.zHalf),
      lastDir: ld.x >= 0 ? 1 : -1,
      g, dot, poly, title, sub,
    };
  });

  const vTmp = new THREE.Vector3();
  const cTmp = new THREE.Vector3(0, 0, 0);
  const topNegRef = new THREE.Vector3(0, spec.yTop, -spec.zFront);
  const topPosRef = new THREE.Vector3(0, spec.yTop, spec.zFront);
  const projectPt = (v, camera, w, h) => {
    vTmp.copy(v).project(camera);
    if (vTmp.z < -1 || vTmp.z > 1) return null;
    return { x: (vTmp.x * 0.5 + 0.5) * w, y: (-vTmp.y * 0.5 + 0.5) * h };
  };

  studio.setOverlayUpdater((camera, width, height) => {
    if (visibleFn && !visibleFn()) {
      gAll.style.display = 'none';
      return;
    }
    gAll.style.display = '';
    svgOverlay.setAttribute('viewBox', `0 0 ${width} ${height}`);

    const center = projectPt(cTmp, camera, width, height) || { x: width * 0.5, y: height * 0.5 };
    const topSafeY = 38;

    // Continuous top-face perspective height span (C0 smooth across front/back flip — zero jumping!)
    const tNeg = projectPt(topNegRef, camera, width, height);
    const tPos = projectPt(topPosRef, camera, width, height);
    const topSpanHalfY = (tNeg && tPos) ? Math.abs(tNeg.y - tPos.y) * 0.5 : 0;

    // 1. Update top 1px engineering dimension brackets smoothly above the top centerline
    for (const b of bracketNodes) {
      const a = projectPt(b.p0, camera, width, height);
      const e = projectPt(b.p1, camera, width, height);
      if (!a || !e) { b.g.style.display = 'none'; continue; }
      const segPx = Math.hypot(e.x - a.x, e.y - a.y);
      const bAlpha = Math.max(0, Math.min(1, (segPx - 14) / 26));
      if (bAlpha <= 0.01) { b.g.style.display = 'none'; continue; }
      b.g.style.display = '';
      b.g.setAttribute('opacity', bAlpha.toFixed(3));

      const lift = 18 + topSpanHalfY;
      const ay = Math.max(topSafeY, a.y - lift);
      const ey = Math.max(topSafeY, e.y - lift);
      const baseAy = a.y - topSpanHalfY - 2;
      const baseEy = e.y - topSpanHalfY - 2;

      b.t0.setAttribute('x1', a.x.toFixed(1));
      b.t0.setAttribute('y1', baseAy.toFixed(1));
      b.t0.setAttribute('x2', a.x.toFixed(1));
      b.t0.setAttribute('y2', (ay - 3).toFixed(1));

      b.t1.setAttribute('x1', e.x.toFixed(1));
      b.t1.setAttribute('y1', baseEy.toFixed(1));
      b.t1.setAttribute('x2', e.x.toFixed(1));
      b.t1.setAttribute('y2', (ey - 3).toFixed(1));

      b.bar.setAttribute('x1', a.x.toFixed(1));
      b.bar.setAttribute('y1', ay.toFixed(1));
      b.bar.setAttribute('x2', e.x.toFixed(1));
      b.bar.setAttribute('y2', ey.toFixed(1));

      b.d0.setAttribute('cx', a.x.toFixed(1));
      b.d0.setAttribute('cy', ay.toFixed(1));
      b.d1.setAttribute('cx', e.x.toFixed(1));
      b.d1.setAttribute('cy', ey.toFixed(1));

      const mx = (a.x + e.x) * 0.5;
      const my = (ay + ey) * 0.5 - 6;
      b.txt.setAttribute('x', mx.toFixed(1));
      b.txt.setAttribute('y', Math.max(16, my).toFixed(1));
      b.txt.style.display = segPx < 36 ? 'none' : '';
    }

    // 2. Update continuous 45° elbow leader lines anchored at each face's true center (zero corner jumping!)
    //    Fades smoothly to opacity 0 through side-view crossover so outward direction flips invisibly.
    for (const ld of leaderNodes) {
      const p = projectPt(ld.pCenter, camera, width, height);
      if (!p) { ld.g.style.display = 'none'; continue; }
      const pN = projectPt(ld.pNeg, camera, width, height);
      const pP = projectPt(ld.pPos, camera, width, height);
      const faceHalfSpanX = (pN && pP) ? Math.abs(pN.x - pP.x) * 0.5 : 0;

      const dxFromCenter = p.x - center.x;
      const absDx = Math.abs(dxFromCenter);
      const alpha = Math.max(0, Math.min(1, (absDx - 18) / 30));
      if (absDx <= 18) {
        ld.g.style.display = 'none';
        continue;
      }
      ld.lastDir = dxFromCenter >= 0 ? 1 : -1;
      ld.g.style.display = '';
      ld.g.setAttribute('opacity', alpha.toFixed(3));

      const dir = ld.lastDir;
      const anchorX = p.x + dir * faceHalfSpanX;
      const elbowDx = 24;
      const elbowDy = -12;
      const shelfLen = 84;

      const ex = Math.max(94, Math.min(width - 94, anchorX + dir * elbowDx));
      const ey = Math.max(66, Math.min(height - 58, p.y + elbowDy));
      const sx = Math.max(10, Math.min(width - 10, ex + dir * shelfLen));

      ld.dot.setAttribute('cx', anchorX.toFixed(1));
      ld.dot.setAttribute('cy', p.y.toFixed(1));
      ld.poly.setAttribute('points', `${anchorX.toFixed(1)},${p.y.toFixed(1)} ${ex.toFixed(1)},${ey.toFixed(1)} ${sx.toFixed(1)},${ey.toFixed(1)}`);

      const anchor = dir > 0 ? 'start' : 'end';
      const tx = ex + dir * 4;
      ld.title.setAttribute('text-anchor', anchor);
      ld.title.setAttribute('x', tx.toFixed(1));
      ld.title.setAttribute('y', (ey - 4.5).toFixed(1));

      ld.sub.setAttribute('text-anchor', anchor);
      ld.sub.setAttribute('x', tx.toFixed(1));
      ld.sub.setAttribute('y', (ey + 11.5).toFixed(1));
    }
  });
}
