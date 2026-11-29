import * as THREE from 'three';

/**
 * Fast, watertight Surface Nets smooth isosurface extractor for 3D scalar fields.
 * Converts discrete CL ionomer + carbon + Pt voxel masks into a single silky-smooth
 * conformal translucent polymer skin (matching Nature Energy / Blender renders)
 * instead of noisy blocky voxels or overlapping bubbles.
 */
export function buildSmoothIsosurface(scalarField, L, H, W, isoLevel = 0.48, smoothPasses = 3) {
  const idx = (x, y, z) => x + L * (y + H * z);

  // Build vertex per active cube cell (x in [0..L-2], y in [0..H-2], z in [0..W-2])
  const cL = L - 1;
  const cH = H - 1;
  const cW = W - 1;
  const cellVert = new Int32Array(cL * cH * cW).fill(-1);
  const cIdx = (x, y, z) => x + cL * (y + cH * z);

  const positions = [];
  const corners = [
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
  ];
  const edges = [
    [0, 1], [2, 3], [4, 5], [6, 7],
    [0, 2], [1, 3], [4, 6], [5, 7],
    [0, 4], [1, 5], [2, 6], [3, 7],
  ];
  const vals = new Float32Array(8);

  for (let z = 0; z < cW; z += 1) {
    for (let y = 0; y < cH; y += 1) {
      for (let x = 0; x < cL; x += 1) {
        let mask = 0;
        for (let k = 0; k < 8; k += 1) {
          const v = scalarField[idx(x + corners[k][0], y + corners[k][1], z + corners[k][2])];
          vals[k] = v;
          if (v >= isoLevel) mask |= (1 << k);
        }
        if (mask === 0 || mask === 255) continue;

        let sx = 0; let sy = 0; let sz = 0; let count = 0;
        for (let e = 0; e < 12; e += 1) {
          const a = edges[e][0];
          const b = edges[e][1];
          const va = vals[a];
          const vb = vals[b];
          if ((va >= isoLevel) === (vb >= isoLevel)) continue;
          const t = (isoLevel - va) / ((vb - va) || 1e-6);
          sx += corners[a][0] + t * (corners[b][0] - corners[a][0]);
          sy += corners[a][1] + t * (corners[b][1] - corners[a][1]);
          sz += corners[a][2] + t * (corners[b][2] - corners[a][2]);
          count += 1;
        }
        if (count === 0) continue;
        const vId = positions.length / 3;
        cellVert[cIdx(x, y, z)] = vId;
        positions.push(x + sx / count, y + sy / count, z + sz / count);
      }
    }
  }

  const indices = [];
  const pushQuad = (a, b, c, d, flip) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    if (!flip) {
      indices.push(a, b, c, a, c, d);
    } else {
      indices.push(a, c, b, a, d, c);
    }
  };

  // Emit dual quads across every sign-changing interior grid edge
  for (let z = 1; z < cW; z += 1) {
    for (let y = 1; y < cH; y += 1) {
      for (let x = 1; x < cL; x += 1) {
        const v0 = scalarField[idx(x, y, z)] >= isoLevel;

        // X-edge between (x,y,z) and (x+1,y,z) -> shared by 4 cells around (y-1..y, z-1..z)
        if (x < cL) {
          const vx = scalarField[idx(x + 1, y, z)] >= isoLevel;
          if (v0 !== vx) {
            pushQuad(
              cellVert[cIdx(x, y - 1, z - 1)],
              cellVert[cIdx(x, y, z - 1)],
              cellVert[cIdx(x, y, z)],
              cellVert[cIdx(x, y - 1, z)],
              !v0,
            );
          }
        }
        // Y-edge between (x,y,z) and (x,y+1,z)
        if (y < cH) {
          const vy = scalarField[idx(x, y + 1, z)] >= isoLevel;
          if (v0 !== vy) {
            pushQuad(
              cellVert[cIdx(x - 1, y, z - 1)],
              cellVert[cIdx(x - 1, y, z)],
              cellVert[cIdx(x, y, z)],
              cellVert[cIdx(x, y, z - 1)],
              !v0,
            );
          }
        }
        // Z-edge between (x,y,z) and (x,y,z+1)
        if (z < cW) {
          const vz = scalarField[idx(x, y, z + 1)] >= isoLevel;
          if (v0 !== vz) {
            pushQuad(
              cellVert[cIdx(x - 1, y - 1, z)],
              cellVert[cIdx(x, y - 1, z)],
              cellVert[cIdx(x, y, z)],
              cellVert[cIdx(x - 1, y, z)],
              !v0,
            );
          }
        }
      }
    }
  }

  // Taubin-style Laplacian smoothing removes staircase artifacts without shrinking volume
  const vCount = positions.length / 3;
  const posArr = new Float32Array(positions);
  if (vCount > 0 && smoothPasses > 0) {
    const adj = Array.from({ length: vCount }, () => []);
    for (let i = 0; i < indices.length; i += 3) {
      const a = indices[i];
      const b = indices[i + 1];
      const c = indices[i + 2];
      adj[a].push(b, c);
      adj[b].push(a, c);
      adj[c].push(a, b);
    }
    const tmp = new Float32Array(posArr.length);
    const stepSmooth = (lambda) => {
      for (let v = 0; v < vCount; v += 1) {
        const nbrs = adj[v];
        const px = posArr[v * 3];
        const py = posArr[v * 3 + 1];
        const pz = posArr[v * 3 + 2];
        // Keep vertices sitting near RVE outer boundary crisp on the cut planes
        if (!nbrs.length || px < 1.2 || px > L - 2.2 || py < 1.2 || py > H - 2.2 || pz < 1.2 || pz > W - 2.2) {
          tmp[v * 3] = px; tmp[v * 3 + 1] = py; tmp[v * 3 + 2] = pz;
          continue;
        }
        let ax = 0; let ay = 0; let az = 0;
        for (let k = 0; k < nbrs.length; k += 1) {
          const n = nbrs[k] * 3;
          ax += posArr[n]; ay += posArr[n + 1]; az += posArr[n + 2];
        }
        const inv = 1 / nbrs.length;
        tmp[v * 3] = px + lambda * (ax * inv - px);
        tmp[v * 3 + 1] = py + lambda * (ay * inv - py);
        tmp[v * 3 + 2] = pz + lambda * (az * inv - pz);
      }
      posArr.set(tmp);
    };
    for (let p = 0; p < smoothPasses; p += 1) {
      stepSmooth(0.48);
      stepSmooth(-0.42);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return geometry;
}

/**
 * 3D separable box-blur smoothing for creating an organic conformal polymer field
 * around carbon + Pt + ionomer voxels before surface extraction.
 */
export function blurField3D(src, L, H, W, passes = 2) {
  const N = L * H * W;
  let a = new Float32Array(src);
  let b = new Float32Array(N);
  const idx = (x, y, z) => x + L * (y + H * z);

  for (let p = 0; p < passes; p += 1) {
    // X pass
    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        for (let x = 0; x < L; x += 1) {
          const x0 = Math.max(0, x - 1);
          const x1 = Math.min(L - 1, x + 1);
          b[idx(x, y, z)] = 0.25 * a[idx(x0, y, z)] + 0.5 * a[idx(x, y, z)] + 0.25 * a[idx(x1, y, z)];
        }
      }
    }
    // Y pass
    for (let z = 0; z < W; z += 1) {
      for (let y = 0; y < H; y += 1) {
        const y0 = Math.max(0, y - 1);
        const y1 = Math.min(H - 1, y + 1);
        for (let x = 0; x < L; x += 1) {
          a[idx(x, y, z)] = 0.25 * b[idx(x, y0, z)] + 0.5 * b[idx(x, y, z)] + 0.25 * b[idx(x, y1, z)];
        }
      }
    }
    // Z pass
    for (let z = 0; z < W; z += 1) {
      const z0 = Math.max(0, z - 1);
      const z1 = Math.min(W - 1, z + 1);
      for (let y = 0; y < H; y += 1) {
        for (let x = 0; x < L; x += 1) {
          b[idx(x, y, z)] = 0.25 * a[idx(x, y, z0)] + 0.5 * a[idx(x, y, z)] + 0.25 * a[idx(x, y, z1)];
        }
      }
    }
    const swap = a; a = b; b = swap;
  }
  return a;
}
