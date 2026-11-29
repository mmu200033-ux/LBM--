/**
 * Browser-side GPU Result Importer (`导入 GPU 结果`):
 * Supports TWO direct formats with zero server round-trip:
 *  1. `pemfc_coupled_lbm.cu` native bundle: `<name>.json` + `<name>.bin` (4 packed uint8 3D volumes: O2, H2O, e-, H+)
 *  2. Legacy lab `mass_transfer.cu` Tecplot output (`Concentration*.dat`):
 *     VARIABLES="X","Y","Z","Oxygen","elec","ionic","overpotential"
 */

function quantizeFloatArray(arr, vMin, vMax) {
  const out = new Uint8Array(arr.length);
  const span = Math.max(1e-12, vMax - vMin);
  for (let i = 0; i < arr.length; i += 1) {
    const v = arr[i];
    if (!Number.isFinite(v) || v <= vMin) out[i] = 0;
    else out[i] = Math.round(Math.max(0, Math.min(1, (v - vMin) / span)) * 255);
  }
  return out;
}

function buildProfilesFromBytes(bytes, L, H, W, vMin, vMax) {
  const idx = (x, y, z) => x + L * (y + H * z);
  const primary = new Array(L);
  const span = vMax - vMin;
  for (let x = 0; x < L; x += 1) {
    let sum = 0;
    let cnt = 0;
    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        const b = bytes[idx(x, y, z)];
        if (b > 0) {
          sum += vMin + (b / 255) * span;
          cnt += 1;
        }
      }
    }
    primary[x] = cnt > 0 ? Number((sum / cnt).toFixed(4)) : null;
  }
  return { primary, secondary: null };
}

export async function parseImportedGpuFiles(fileList, activeStructure) {
  const files = Array.from(fileList || []);
  if (files.length === 0) throw new Error('未选择文件');

  const jsonFile = files.find((f) => f.name.toLowerCase().endsWith('.json'));
  const binFile = files.find((f) => f.name.toLowerCase().endsWith('.bin'));
  const datFile = files.find((f) => f.name.toLowerCase().endsWith('.dat'));

  // Mode 1: pemfc_coupled_lbm.cu (.json + .bin)
  if (jsonFile && binFile) {
    const meta = JSON.parse(await jsonFile.text());
    const buf = new Uint8Array(await binFile.arrayBuffer());
    const { L, H, W } = meta;
    const N = L * H * W;
    if (buf.length < 4 * N) {
      throw new Error(`二进制长度不匹配：期望 ${4 * N} 字节，实际 ${buf.length} 字节`);
    }
    if (activeStructure && (activeStructure.L !== L || activeStructure.H !== H || activeStructure.W !== W)) {
      throw new Error(`网格尺寸不匹配：导入文件为 ${L}×${H}×${W}，当前模型为 ${activeStructure.L}×${activeStructure.H}×${activeStructure.W}`);
    }
    const order = ['o2', 'h2o', 'electron', 'proton'];
    const fields = {};
    order.forEach((fid, idx) => {
      const bytes = buf.subarray(idx * N, (idx + 1) * N);
      const [vMin, vMax] = meta.ranges?.[fid] || [0, 1];
      fields[fid] = {
        bytes,
        vMin,
        vMax,
        profile: buildProfilesFromBytes(bytes, L, H, W, vMin, vMax),
        profileLabels: { primary: `GPU 实算 ${fid.toUpperCase()}`, secondary: null },
      };
    });
    return {
      source: `CUDA GPU (${jsonFile.name})`,
      modelId: meta.modelId || activeStructure?.modelId || 'cl',
      L, H, W,
      steps: meta.steps || 0,
      currentAcm2: meta.currentAcm2 ?? null,
      phiMPem: meta.phiMPem ?? null,
      fields,
    };
  }

  // Mode 2: Legacy mass_transfer.cu Tecplot Concentration*.dat
  if (datFile) {
    const text = await datFile.text();
    const lines = text.split(/\r?\n/);
    const L = activeStructure.L;
    const H = activeStructure.H;
    const W = activeStructure.W;
    const N = L * H * W;
    const idx = (x, y, z) => x + L * (y + H * z);

    const o2 = new Float32Array(N);
    const ele = new Float32Array(N);
    const ion = new Float32Array(N);
    let maxO2 = 1e-6;
    let maxEle = 1e-6;
    let maxIon = 1e-6;
    let parsedRows = 0;

    for (const raw of lines) {
      const line = raw.trim();
      if (!line || line.startsWith('TITLE') || line.startsWith('VARIABLES') || line.startsWith('ZONE')) continue;
      const parts = line.split(/\s+/);
      if (parts.length < 6) continue;
      const x = Number(parts[0]);
      const y = Number(parts[1]);
      const z = Number(parts[2]);
      if (!Number.isInteger(x) || x < 0 || x >= L || y < 0 || y >= H || z < 0 || z >= W) continue;
      const vo = Number(parts[3]);
      const ve = Number(parts[4]) * 1e3; // mV
      const vi = Number(parts[5]);
      const i = idx(x, y, z);
      o2[i] = vo;
      ele[i] = ve;
      ion[i] = vi;
      if (vo > maxO2) maxO2 = vo;
      if (ve > maxEle) maxEle = ve;
      if (vi > maxIon) maxIon = vi;
      parsedRows += 1;
    }

    if (parsedRows === 0) {
      throw new Error('未能从 Tecplot .dat 中解析到有效体素坐标（请确认与当前网格尺寸一致）');
    }

    const o2Bytes = quantizeFloatArray(o2, 0, maxO2);
    const eleBytes = quantizeFloatArray(ele, 0, maxEle);
    const ionBytes = quantizeFloatArray(ion, 0, maxIon);

    return {
      source: `mass_transfer.cu Tecplot (${datFile.name})`,
      modelId: activeStructure.modelId,
      L, H, W,
      steps: parsedRows,
      currentAcm2: null,
      fields: {
        o2: { bytes: o2Bytes, vMin: 0, vMax: maxO2, profile: buildProfilesFromBytes(o2Bytes, L, H, W, 0, maxO2), profileLabels: { primary: 'GPU O₂ (Tecplot)', secondary: null } },
        electron: { bytes: eleBytes, vMin: 0, vMax: maxEle, profile: buildProfilesFromBytes(eleBytes, L, H, W, 0, maxEle), profileLabels: { primary: 'GPU φ_s (mV)', secondary: null } },
        proton: { bytes: ionBytes, vMin: 0, vMax: maxIon, profile: buildProfilesFromBytes(ionBytes, L, H, W, 0, maxIon), profileLabels: { primary: 'GPU φ_m (V)', secondary: null } },
      },
    };
  }

  throw new Error('请选择 pemfc_coupled_lbm.cu 生成的 .json + .bin 文件，或 mass_transfer.cu 生成的 Concentration*.dat');
}
