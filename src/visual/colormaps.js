/**
 * High-contrast scientific colormaps for dark-studio WebGL rendering.
 */

const STOPS = {
  o2: [
    [12, 20, 48],
    [18, 72, 138],
    [14, 152, 185],
    [45, 212, 168],
    [176, 238, 102],
    [253, 224, 71],
  ],
  phiM: [
    [15, 23, 42],
    [29, 78, 216],
    [14, 165, 233],
    [56, 226, 248],
    [224, 247, 255],
  ],
  phiS: [
    [18, 16, 38],
    [88, 28, 135],
    [168, 85, 247],
    [232, 121, 249],
    [253, 215, 255],
  ],
  eta: [
    [20, 15, 45],
    [126, 34, 120],
    [217, 70, 62],
    [249, 152, 34],
    [254, 240, 138],
  ],
  rxn: [
    [16, 12, 24],
    [140, 28, 19],
    [234, 88, 12],
    [251, 191, 36],
    [255, 251, 214],
  ],
  vel: [
    [12, 20, 40],
    [22, 92, 150],
    [20, 184, 166],
    [125, 240, 232],
    [240, 253, 250],
  ],
};

export function sampleColormap(name, t) {
  const stops = STOPS[name] || STOPS.o2;
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(scaled));
  const f = scaled - i;
  const a = stops[i];
  const b = stops[i + 1];
  return [
    a[0] + (b[0] - a[0]) * f,
    a[1] + (b[1] - a[1]) * f,
    a[2] + (b[2] - a[2]) * f,
  ];
}

export function buildLutBytes(name) {
  const bytes = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i += 1) {
    const [r, g, b] = sampleColormap(name, i / 255);
    bytes[i * 4] = Math.round(r);
    bytes[i * 4 + 1] = Math.round(g);
    bytes[i * 4 + 2] = Math.round(b);
    bytes[i * 4 + 3] = 255;
  }
  return bytes;
}

export function cssGradient(name) {
  const stops = STOPS[name] || STOPS.o2;
  const parts = stops.map((c, idx) => {
    const pct = Math.round((idx / (stops.length - 1)) * 100);
    return `rgb(${c[0]},${c[1]},${c[2]}) ${pct}%`;
  });
  return `linear-gradient(90deg, ${parts.join(', ')})`;
}

export const FIELD_META = Object.freeze({
  o2:   { id: 'o2',   label: 'O₂ 浓度场',       unit: 'mol/m³', cmap: 'o2',   desc: '反应气体从流道→GDL→MPL→CL 的全链路浓度分布' },
  rxn:  { id: 'rxn',  label: '反应速率 i_loc',  unit: 'A/m³',   cmap: 'rxn',  desc: 'Pt/离聚物三相界面 Butler-Volmer 电化学反应热点' },
  phiM: { id: 'phiM', label: '质子电势 φ_m',    unit: 'V',      cmap: 'phiM', desc: '离聚物网络内由质子膜侧传导的质子电势分布' },
  phiS: { id: 'phiS', label: '电子电势 φ_s',    unit: 'V',      cmap: 'phiS', desc: '碳载体与铂骨架内的电子电势分布' },
  eta:  { id: 'eta',  label: '局部过电势 η',    unit: 'V',      cmap: 'eta',  desc: '局部活化过电势 η = φ_m − φ_s（受湿度与欧姆压降影响）' },
  vel:  { id: 'vel',  label: '流道/GDL 流速',   unit: 'lu/ts',  cmap: 'vel',  desc: 'D3Q19 LBM 计算的流道层流与 GDL 渗透速度幅值' },
});
