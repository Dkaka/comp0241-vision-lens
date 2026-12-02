// ICP (iterative closest point) core. Pure ES module: no DOM, importable from Node and workers.
//
// Conventions
// - Camera frame (OpenCV style): x right, y down, z forward, metres.
// - A point cloud is a Float32Array of packed xyz triples.
// - A pose / rigid transform T is a 4x4 matrix stored column-major in a plain array or
//   Float64Array of length 16 (T[col * 4 + row]), as WebGL and WebXR store matrices.
// - ICP estimates T that maps SOURCE points into the TARGET frame: q ≈ R p + t.
//   For two depth frames A (target) and B (source) that is T_A_B, which takes points
//   in camera B's frame into camera A's frame.

// ---------------------------------------------------------------- small linear algebra

export function mat4Identity() {
  return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
}

/** a * b, both column-major 4x4. */
export function mat4Mul(a, b) {
  const o = new Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return o;
}

/** Inverse of a rigid transform [R t; 0 1]. */
export function mat4InvRigid(m) {
  const o = mat4Identity();
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[c * 4 + r] = m[r * 4 + c];
  for (let r = 0; r < 3; r++) o[12 + r] = -(o[r] * m[12] + o[4 + r] * m[13] + o[8 + r] * m[14]);
  return o;
}

/** General 4x4 inverse (column-major), for projection / UV transforms. Returns null if singular. */
export function mat4Invert(m) {
  const a = Array.from(m), inv = new Array(16);
  inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
  inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
  inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
  inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];
  inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
  inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
  inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
  inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];
  inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
  inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
  inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
  inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];
  inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
  inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
  inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
  inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];
  const det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
  if (!det) return null;
  for (let i = 0; i < 16; i++) inv[i] /= det;
  return inv;
}

/** Build a column-major 4x4 from a row-major 3x3 rotation R and translation t. */
export function makeTransform(R, t) {
  return [R[0], R[3], R[6], 0, R[1], R[4], R[7], 0, R[2], R[5], R[8], 0, t[0], t[1], t[2], 1];
}

/** Row-major 3x3 rotation of `angle` radians about unit `axis` (Rodrigues). */
export function axisAngleToR(axis, angle) {
  const n = Math.hypot(axis[0], axis[1], axis[2]) || 1;
  const x = axis[0] / n, y = axis[1] / n, z = axis[2] / n;
  const c = Math.cos(angle), s = Math.sin(angle), C = 1 - c;
  return [
    c + x * x * C, x * y * C - z * s, x * z * C + y * s,
    y * x * C + z * s, c + y * y * C, y * z * C - x * s,
    z * x * C - y * s, z * y * C + x * s, c + z * z * C,
  ];
}

/** Row-major R from Euler angles in degrees, applied as Rz * Ry * Rx. */
export function eulerDegToR(rx, ry, rz) {
  const d = Math.PI / 180;
  const Rx = axisAngleToR([1, 0, 0], rx * d), Ry = axisAngleToR([0, 1, 0], ry * d), Rz = axisAngleToR([0, 0, 1], rz * d);
  return mat3Mul(Rz, mat3Mul(Ry, Rx));
}

export function mat3Mul(a, b) {
  const o = new Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
  return o;
}

/** Rotation part of a column-major 4x4 as a row-major 3x3. */
export function rotationOf(T) {
  return [T[0], T[4], T[8], T[1], T[5], T[9], T[2], T[6], T[10]];
}

/** Apply a column-major 4x4 rigid transform to a packed xyz cloud. */
export function transformPoints(cloud, T, out = new Float32Array(cloud.length)) {
  const [a, b, c, , d, e, f, , g, h, i, , tx, ty, tz] = T;
  for (let k = 0; k < cloud.length; k += 3) {
    const x = cloud[k], y = cloud[k + 1], z = cloud[k + 2];
    out[k] = a * x + d * y + g * z + tx;
    out[k + 1] = b * x + e * y + h * z + ty;
    out[k + 2] = c * x + f * y + i * z + tz;
  }
  return out;
}

/** Eigen-decomposition of a symmetric n x n row-major matrix by cyclic Jacobi.
 *  Returns { values, vectors } with vectors stored as columns of a row-major n x n array. */
export function jacobiEigen(Ain, n) {
  const A = Float64Array.from(Ain), V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p * n + q] * A[p * n + q];
    if (off < 1e-30) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (A[q * n + q] - A[p * n + p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k * n + p], akq = A[k * n + q];
          A[k * n + p] = c * akp - s * akq;
          A[k * n + q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p * n + k], aqk = A[q * n + k];
          A[p * n + k] = c * apk - s * aqk;
          A[q * n + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k * n + p], vkq = V[k * n + q];
          V[k * n + p] = c * vkp - s * vkq;
          V[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const values = new Float64Array(n);
  for (let i = 0; i < n; i++) values[i] = A[i * n + i];
  return { values, vectors: V };
}

/** Solve a symmetric positive definite system A x = b (row-major n x n) by Cholesky. */
export function solveSPD(Ain, bin, n) {
  const A = Float64Array.from(Ain), b = Float64Array.from(bin);
  for (let j = 0; j < n; j++) {
    let s = A[j * n + j];
    for (let k = 0; k < j; k++) s -= A[j * n + k] * A[j * n + k];
    if (s <= 0) return null;
    const d = Math.sqrt(s);
    A[j * n + j] = d;
    for (let i = j + 1; i < n; i++) {
      let v = A[i * n + j];
      for (let k = 0; k < j; k++) v -= A[i * n + k] * A[j * n + k];
      A[i * n + j] = v / d;
    }
  }
  for (let i = 0; i < n; i++) {
    let v = b[i];
    for (let k = 0; k < i; k++) v -= A[i * n + k] * b[k];
    b[i] = v / A[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let v = b[i];
    for (let k = i + 1; k < n; k++) v -= A[k * n + i] * b[k];
    b[i] = v / A[i * n + i];
  }
  return b;
}

/** Rotation angle (deg) and translation distance (m) between two poses:
 *  rotDeg = angle of Ra^T Rb, transM = |ta - tb|. */
export function poseDifference(Ta, Tb) {
  const Ra = rotationOf(Ta), Rb = rotationOf(Tb), D = new Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
    D[r * 3 + c] = Ra[r] * Rb[c] + Ra[3 + r] * Rb[3 + c] + Ra[6 + r] * Rb[6 + c]; // (Ra^T Rb)
  }
  const tr = D[0] + D[4] + D[8];
  const s = Math.hypot(D[7] - D[5], D[2] - D[6], D[3] - D[1]); // 2 sin(theta)
  const rotDeg = Math.atan2(s, tr - 1) * 180 / Math.PI; // stable for small and large angles
  const transM = Math.hypot(Ta[12] - Tb[12], Ta[13] - Tb[13], Ta[14] - Tb[14]);
  return { rotDeg, transM };
}

// ---------------------------------------------------------------- depth to point cloud

/**
 * Back-project a depth image to a camera-frame cloud (x right, y down, z forward).
 * Pixel (u, v) is the integer column / row index; X = (u - cx) Z / fx, Y = (v - cy) Z / fy.
 * depth: Float32Array in metres, row-major, 0 or NaN = invalid.
 * Returns a packed Float32Array of the valid points only.
 */
export function unproject({ width, height, depth }, { fx, fy, cx, cy }, { step = 1, maxDepth = Infinity, minDepth = 0 } = {}) {
  const out = new Float32Array(3 * Math.ceil(width / step) * Math.ceil(height / step));
  let n = 0;
  for (let v = 0; v < height; v += step) {
    const yv = (v - cy) / fy;
    for (let u = 0; u < width; u += step) {
      const z = depth[v * width + u];
      if (!(z > minDepth) || z > maxDepth) continue; // also rejects NaN
      out[n++] = (u - cx) / fx * z;
      out[n++] = yv * z;
      out[n++] = z;
    }
  }
  return out.slice(0, n);
}

/**
 * Pinhole intrinsics (pixel-index convention used by `unproject`) from a WebGL / WebXR
 * column-major projection matrix P and the image size it maps to.
 * OpenGL camera: x right, y up, looking down -z. With X = x, Y = -y, Z = -z (our frame):
 *   ndc.x = P[0] X/Z - P[8],   ndc.y = -P[5] Y/Z - P[9]
 *   u + 0.5 = (ndc.x + 1) W / 2,   v + 0.5 = (1 - ndc.y) H / 2   (v counted from the top row)
 * so fx = P[0] W/2, cx = (1 - P[8]) W/2 - 0.5, fy = P[5] H/2, cy = (1 + P[9]) H/2 - 0.5.
 */
export function intrinsicsFromProjection(P, width, height) {
  return {
    fx: P[0] * width / 2,
    fy: P[5] * height / 2,
    cx: (1 - P[8]) * width / 2 - 0.5,
    cy: (1 + P[9]) * height / 2 - 0.5,
  };
}

/** Flip between the OpenGL / WebXR view frame (y up, -z forward) and ours (y down, z forward). */
const FLIP = [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1];

/** Convert a WebXR view pose (XRView.transform.matrix: view -> reference space, column-major,
 *  OpenGL view axes) into a camera-to-world pose with our camera axes (x right, y down, z forward). */
export function cameraPoseFromXRView(viewMatrix) {
  return mat4Mul(Array.from(viewMatrix), FLIP);
}

/** Relative pose T_A_B (camera B frame -> camera A frame, our camera axes) from two WebXR view
 *  poses. Use it as the initial guess for ICP with source = B, target = A. */
export function relativePoseFromXRViews(viewMatrixA, viewMatrixB) {
  return mat4Mul(mat4InvRigid(cameraPoseFromXRView(viewMatrixA)), cameraPoseFromXRView(viewMatrixB));
}

/**
 * WebXR-style depth frame to a point cloud.
 * Inputs:
 *   width, height    depth buffer size (XRCPUDepthInformation.width / height)
 *   data             Float32Array (metres) or Uint16Array (raw; multiplied by rawValueToMeters)
 *   rawValueToMeters scale for raw values (XRDepthInformation.rawValueToMeters), default 1
 *   projectionMatrix XRView.projectionMatrix (column-major, OpenGL convention)
 *   normDepthBufferFromNormView
 *                    >>> UV TRANSFORM HOOK <<< XRDepthInformation.normDepthBufferFromNormView.matrix
 *                    (column-major 4x4). It maps normalised view coordinates (0..1, origin top-left)
 *                    to normalised depth-buffer coordinates. The depth buffer is generally NOT
 *                    aligned with the view (it may be rotated for device orientation or flipped),
 *                    so each depth pixel is taken back through its inverse before the ray is
 *                    formed with the projection matrix. Default: identity (buffer aligned with view).
 *   viewMatrix       optional XRView.transform.matrix; with frame:'world' points are returned in the
 *                    XR reference space (OpenGL axes) instead of the camera frame.
 *   step, maxDepth   subsampling stride in buffer pixels and far cut-off (m)
 * Depth values are distances along the view axis (-z in OpenGL), i.e. our Z.
 * Output (frame:'camera', default): packed xyz in our camera frame, x right, y down, z forward.
 */
export function depthFrameToCloud({
  width, height, data, rawValueToMeters = 1, projectionMatrix,
  normDepthBufferFromNormView = null, viewMatrix = null,
}, { step = 1, maxDepth = Infinity, frame = 'camera' } = {}) {
  const P = projectionMatrix;
  const M = normDepthBufferFromNormView ? mat4Invert(normDepthBufferFromNormView) : null; // buffer -> view
  const W = viewMatrix ? Array.from(viewMatrix) : null;
  const out = new Float32Array(3 * Math.ceil(width / step) * Math.ceil(height / step));
  let n = 0;
  for (let j = 0; j < height; j += step) {
    for (let i = 0; i < width; i += step) {
      const z = data[j * width + i] * rawValueToMeters;
      if (!(z > 0) || z > maxDepth) continue;
      let xv = (i + 0.5) / width, yv = (j + 0.5) / height; // normalised buffer coords
      if (M) {
        const x = M[0] * xv + M[4] * yv + M[12], y = M[1] * xv + M[5] * yv + M[13], w = M[3] * xv + M[7] * yv + M[15];
        xv = x / w; yv = y / w;
      }
      const ndcX = 2 * xv - 1, ndcY = 1 - 2 * yv;
      const X = (ndcX + P[8]) / P[0] * z;
      const Y = -(ndcY + P[9]) / P[5] * z;
      if (frame === 'world' && W) {
        const gx = X, gy = -Y, gz = -z; // back to OpenGL view axes
        out[n++] = W[0] * gx + W[4] * gy + W[8] * gz + W[12];
        out[n++] = W[1] * gx + W[5] * gy + W[9] * gz + W[13];
        out[n++] = W[2] * gx + W[6] * gy + W[10] * gz + W[14];
      } else {
        out[n++] = X; out[n++] = Y; out[n++] = z;
      }
    }
  }
  return out.slice(0, n);
}

/** Deterministic pseudo-random subsample keeping about 1 in `step` points. */
export function subsample(cloud, step) {
  if (step <= 1) return cloud;
  const n = cloud.length / 3, out = new Float32Array(3 * Math.ceil(n / step) + 3 * 64);
  let m = 0;
  for (let i = 0; i < n; i++) {
    let h = Math.imul(i ^ 0x5bd1e995, 0x9e3779b1);
    h ^= h >>> 15; h = Math.imul(h, 0x85ebca77); h ^= h >>> 13;
    if (((h >>> 0) % step) !== 0) continue;
    if (m + 3 > out.length) break;
    out[m++] = cloud[3 * i]; out[m++] = cloud[3 * i + 1]; out[m++] = cloud[3 * i + 2];
  }
  return out.slice(0, m);
}

export function centroid(cloud) {
  let x = 0, y = 0, z = 0;
  const n = cloud.length / 3;
  for (let k = 0; k < cloud.length; k += 3) { x += cloud[k]; y += cloud[k + 1]; z += cloud[k + 2]; }
  return n ? [x / n, y / n, z / n] : [0, 0, 0];
}

// ---------------------------------------------------------------- voxel-grid nearest neighbour

const P1 = 73856093, P2 = 19349663, P3 = 83492791;
const hash3 = (ix, iy, iz, mask) => (Math.imul(ix, P1) ^ Math.imul(iy, P2) ^ Math.imul(iz, P3)) & mask;

/**
 * Uniform voxel grid over `cloud`, stored as a hash table with counting sort (typed arrays only).
 * With cellSize >= search radius, the nearest neighbour within the radius lies in the 27 cells
 * around the query cell.
 */
export function buildGrid(cloud, cellSize) {
  const n = cloud.length / 3;
  let size = 1024;
  while (size < 2 * n) size <<= 1;
  const mask = size - 1, inv = 1 / cellSize;
  const bucket = new Int32Array(n), start = new Int32Array(size + 1);
  for (let i = 0; i < n; i++) {
    const h = hash3(Math.floor(cloud[3 * i] * inv), Math.floor(cloud[3 * i + 1] * inv), Math.floor(cloud[3 * i + 2] * inv), mask);
    bucket[i] = h; start[h + 1]++;
  }
  for (let h = 0; h < size; h++) start[h + 1] += start[h];
  const fill = start.slice(0, size), index = new Int32Array(n), pts = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    const s = fill[bucket[i]]++;
    index[s] = i;
    pts[3 * s] = cloud[3 * i]; pts[3 * s + 1] = cloud[3 * i + 1]; pts[3 * s + 2] = cloud[3 * i + 2];
  }
  return { cellSize, inv, mask, start, index, pts, n };
}

const seen = new Int32Array(27);
/** Nearest grid point to (x,y,z) within sqrt(maxD2). Returns the original index or -1; distance² in out[0]. */
export function nearest(grid, x, y, z, maxD2, out) {
  const { inv, mask, start, index, pts } = grid;
  const ix = Math.floor(x * inv), iy = Math.floor(y * inv), iz = Math.floor(z * inv);
  let best = -1, bestD = maxD2, ns = 0;
  for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
    const h = hash3(ix + dx, iy + dy, iz + dz, mask);
    let dup = false;
    for (let k = 0; k < ns; k++) if (seen[k] === h) { dup = true; break; }
    if (dup) continue;
    seen[ns++] = h;
    for (let s = start[h], e = start[h + 1]; s < e; s++) {
      const ax = pts[3 * s] - x, ay = pts[3 * s + 1] - y, az = pts[3 * s + 2] - z;
      const d = ax * ax + ay * ay + az * az;
      if (d < bestD) { bestD = d; best = s; }
    }
  }
  if (out) out[0] = bestD;
  return best < 0 ? -1 : index[best];
}

/**
 * Surface normals by PCA over neighbours within `radius` (smallest-eigenvalue eigenvector of the
 * local covariance), oriented towards the camera at the origin. Points with fewer than `minCount`
 * neighbours get NaN normals and are skipped by point-to-plane ICP.
 */
export function estimateNormals(cloud, radius, { minCount = 6, grid = null } = {}) {
  const g = grid && grid.cellSize >= radius ? grid : buildGrid(cloud, radius);
  const n = cloud.length / 3, normals = new Float32Array(3 * n).fill(NaN);
  const r2 = radius * radius, { inv, mask, start, pts } = g;
  const C = new Float64Array(9);
  for (let i = 0; i < n; i++) {
    const x = cloud[3 * i], y = cloud[3 * i + 1], z = cloud[3 * i + 2];
    const ix = Math.floor(x * inv), iy = Math.floor(y * inv), iz = Math.floor(z * inv);
    let cnt = 0, sx = 0, sy = 0, sz = 0, sxx = 0, sxy = 0, sxz = 0, syy = 0, syz = 0, szz = 0, ns = 0;
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
      const h = hash3(ix + dx, iy + dy, iz + dz, mask);
      let dup = false;
      for (let k = 0; k < ns; k++) if (seen[k] === h) { dup = true; break; }
      if (dup) continue;
      seen[ns++] = h;
      for (let s = start[h], e = start[h + 1]; s < e; s++) {
        const ax = pts[3 * s] - x, ay = pts[3 * s + 1] - y, az = pts[3 * s + 2] - z;
        if (ax * ax + ay * ay + az * az > r2) continue;
        cnt++; sx += ax; sy += ay; sz += az;
        sxx += ax * ax; sxy += ax * ay; sxz += ax * az; syy += ay * ay; syz += ay * az; szz += az * az;
      }
    }
    if (cnt < minCount) continue;
    const mx = sx / cnt, my = sy / cnt, mz = sz / cnt;
    C[0] = sxx / cnt - mx * mx; C[1] = C[3] = sxy / cnt - mx * my; C[2] = C[6] = sxz / cnt - mx * mz;
    C[4] = syy / cnt - my * my; C[5] = C[7] = syz / cnt - my * mz; C[8] = szz / cnt - mz * mz;
    const { values, vectors } = jacobiEigen(C, 3);
    let m = 0;
    if (values[1] < values[m]) m = 1;
    if (values[2] < values[m]) m = 2;
    let nx = vectors[m], ny = vectors[3 + m], nz = vectors[6 + m];
    if (nx * x + ny * y + nz * z > 0) { nx = -nx; ny = -ny; nz = -nz; }
    normals[3 * i] = nx; normals[3 * i + 1] = ny; normals[3 * i + 2] = nz;
  }
  return normals;
}

// ---------------------------------------------------------------- closed-form alignment

/**
 * Horn's closed-form absolute orientation (unit quaternion). Finds the rigid T minimising
 * sum ||R p_i + t - q_i||^2 for paired points. p, q: packed xyz arrays of equal length.
 * (Equivalent to the SVD / Kabsch solution; the quaternion form never returns a reflection.)
 */
export function hornAlign(p, q, count = p.length / 3) {
  let pcx = 0, pcy = 0, pcz = 0, qcx = 0, qcy = 0, qcz = 0;
  for (let i = 0; i < count; i++) {
    pcx += p[3 * i]; pcy += p[3 * i + 1]; pcz += p[3 * i + 2];
    qcx += q[3 * i]; qcy += q[3 * i + 1]; qcz += q[3 * i + 2];
  }
  pcx /= count; pcy /= count; pcz /= count; qcx /= count; qcy /= count; qcz /= count;
  let Sxx = 0, Sxy = 0, Sxz = 0, Syx = 0, Syy = 0, Syz = 0, Szx = 0, Szy = 0, Szz = 0;
  for (let i = 0; i < count; i++) {
    const ax = p[3 * i] - pcx, ay = p[3 * i + 1] - pcy, az = p[3 * i + 2] - pcz;
    const bx = q[3 * i] - qcx, by = q[3 * i + 1] - qcy, bz = q[3 * i + 2] - qcz;
    Sxx += ax * bx; Sxy += ax * by; Sxz += ax * bz;
    Syx += ay * bx; Syy += ay * by; Syz += ay * bz;
    Szx += az * bx; Szy += az * by; Szz += az * bz;
  }
  const N = [
    Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx,
    Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz,
    Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy,
    Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz,
  ];
  const { values, vectors } = jacobiEigen(N, 4);
  let m = 0;
  for (let k = 1; k < 4; k++) if (values[k] > values[m]) m = k;
  const w = vectors[m], x = vectors[4 + m], y = vectors[8 + m], z = vectors[12 + m];
  const R = [
    w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z,
  ];
  const t = [
    qcx - (R[0] * pcx + R[1] * pcy + R[2] * pcz),
    qcy - (R[3] * pcx + R[4] * pcy + R[5] * pcz),
    qcz - (R[6] * pcx + R[7] * pcy + R[8] * pcz),
  ];
  return makeTransform(R, t);
}

// ---------------------------------------------------------------- ICP

/**
 * Build what icpStep needs from the target cloud: the voxel grid (cell = maxDist) and, for
 * point-to-plane, target normals (PCA over neighbours within normalRadius).
 */
export function prepareTarget(target, { maxDist, method = 'point', normalRadius = 0.08 } = {}) {
  const grid = buildGrid(target, maxDist);
  if (method === 'plane') grid.normals = estimateNormals(target, normalRadius);
  return grid;
}

/**
 * One ICP iteration.
 *   source, target  packed xyz Float32Arrays (source moves, target fixed)
 *   grid            from prepareTarget(target, ...) or buildGrid(target, cell >= maxDist);
 *                   for method 'plane' it must carry grid.normals
 *   T               current estimate (column-major 4x4), source -> target
 *   maxDist         correspondences farther than this (m) are rejected
 *   method          'point' (Horn closed form) or 'plane' (linearised 6x6 least squares)
 *   trimFraction    optional, 0..1: keep only this fraction of closest pairs (trimmed ICP)
 *   returnPairs     if true, result.pairs = Int32Array [srcIdx, tgtIdx, ...] of pairs used
 * Returns { T (updated), rms (m, of the correspondences found at the START of this step),
 *           inliers, pairs?, ok }.
 */
export function icpStep(source, target, grid, T, { maxDist, method = 'point', trimFraction = 1, returnPairs = false } = {}) {
  const n = source.length / 3, maxD2 = maxDist * maxDist;
  const [a, b, c, , d, e, f, , g, h, i, , tx, ty, tz] = T;
  const si = new Int32Array(n), ti = new Int32Array(n), dd = new Float32Array(n);
  const moved = new Float32Array(3 * n), tmp = new Float64Array(1);
  let m = 0;
  for (let k = 0; k < n; k++) {
    const x = source[3 * k], y = source[3 * k + 1], z = source[3 * k + 2];
    const X = a * x + d * y + g * z + tx, Y = b * x + e * y + h * z + ty, Z = c * x + f * y + i * z + tz;
    moved[3 * k] = X; moved[3 * k + 1] = Y; moved[3 * k + 2] = Z;
    const j = nearest(grid, X, Y, Z, maxD2, tmp);
    if (j < 0) continue;
    if (method === 'plane' && Number.isNaN(grid.normals[3 * j])) continue;
    si[m] = k; ti[m] = j; dd[m] = tmp[0]; m++;
  }
  // optional trimming: keep the closest trimFraction of pairs
  if (trimFraction < 1 && m > 10) {
    const sorted = dd.slice(0, m).sort();
    const thr = sorted[Math.max(0, Math.floor(trimFraction * m) - 1)];
    let w = 0;
    for (let k = 0; k < m; k++) if (dd[k] <= thr) { si[w] = si[k]; ti[w] = ti[k]; dd[w] = dd[k]; w++; }
    m = w;
  }
  let sum = 0;
  for (let k = 0; k < m; k++) sum += dd[k];
  const rms = m ? Math.sqrt(sum / m) : NaN;
  const result = { T: Array.from(T), rms, inliers: m, ok: false };
  if (returnPairs) {
    const pairs = new Int32Array(2 * m);
    for (let k = 0; k < m; k++) { pairs[2 * k] = si[k]; pairs[2 * k + 1] = ti[k]; }
    result.pairs = pairs;
  }
  if (m < 6) return result;

  if (method === 'plane') {
    // minimise sum ((R' p' + t' - q) . n)^2 with R' ≈ I + [w]x, p' = T p: rows [p' x n, n], rhs -(p'-q).n
    const AtA = new Float64Array(36), Atb = new Float64Array(6), row = new Float64Array(6);
    const N = grid.normals;
    for (let k = 0; k < m; k++) {
      const s = si[k], t = ti[k];
      const px = moved[3 * s], py = moved[3 * s + 1], pz = moved[3 * s + 2];
      const nx = N[3 * t], ny = N[3 * t + 1], nz = N[3 * t + 2];
      const r = (px - target[3 * t]) * nx + (py - target[3 * t + 1]) * ny + (pz - target[3 * t + 2]) * nz;
      row[0] = py * nz - pz * ny; row[1] = pz * nx - px * nz; row[2] = px * ny - py * nx;
      row[3] = nx; row[4] = ny; row[5] = nz;
      for (let u = 0; u < 6; u++) {
        Atb[u] -= row[u] * r;
        for (let v = u; v < 6; v++) AtA[u * 6 + v] += row[u] * row[v];
      }
    }
    for (let u = 0; u < 6; u++) { for (let v = 0; v < u; v++) AtA[u * 6 + v] = AtA[v * 6 + u]; AtA[u * 6 + u] += 1e-9; }
    const x = solveSPD(AtA, Atb, 6);
    if (!x) return result;
    const ang = Math.hypot(x[0], x[1], x[2]);
    const R = ang > 1e-15 ? axisAngleToR([x[0], x[1], x[2]], ang) : [1, 0, 0, 0, 1, 0, 0, 0, 1];
    result.T = mat4Mul(makeTransform(R, [x[3], x[4], x[5]]), T);
  } else {
    // closed form on the original source points gives the new absolute T directly
    const P = new Float64Array(3 * m), Q = new Float64Array(3 * m);
    for (let k = 0; k < m; k++) {
      const s = si[k], t = ti[k];
      P[3 * k] = source[3 * s]; P[3 * k + 1] = source[3 * s + 1]; P[3 * k + 2] = source[3 * s + 2];
      Q[3 * k] = target[3 * t]; Q[3 * k + 1] = target[3 * t + 1]; Q[3 * k + 2] = target[3 * t + 2];
    }
    result.T = hornAlign(P, Q, m);
  }
  result.ok = true;
  return result;
}

/**
 * Stateful wrapper used by the view and the worker: keeps the target grid (rebuilt when maxDist
 * changes) and target normals (computed once, when point-to-plane is first asked for).
 */
export function createSession({ normalRadius = 0.08 } = {}) {
  let source = new Float32Array(0), target = new Float32Array(0), grid = null, cell = 0, normals = null;
  return {
    setSource(s) { source = s; },
    setTarget(t) { target = t; grid = null; normals = null; },
    step(T, opts) {
      if (!grid || cell !== opts.maxDist) { grid = buildGrid(target, opts.maxDist); cell = opts.maxDist; }
      if (opts.method === 'plane') {
        if (!normals) normals = estimateNormals(target, normalRadius);
        grid.normals = normals;
      }
      return icpStep(source, target, grid, T, opts);
    },
  };
}

/**
 * Run ICP to convergence.
 * opts: maxDist (m), method, trimFraction, init (4x4, default identity), maxIter (default 60),
 *       tolRotDeg / tolTransM (stop when one step moves T by less than both; default 1e-3 deg, 1e-5 m),
 *       normalRadius (plane only), grid (reuse a prepared target).
 * Returns { T, iterations, converged, history: [{ rms, inliers }] }.
 */
export function icp(source, target, opts = {}) {
  const { maxDist = 0.1, method = 'point', trimFraction = 1, init = mat4Identity(), maxIter = 60,
    tolRotDeg = 1e-3, tolTransM = 1e-5, normalRadius = 0.08 } = opts;
  const grid = opts.grid || prepareTarget(target, { maxDist, method, normalRadius });
  let T = Array.from(init);
  const history = [];
  let converged = false, it = 0;
  for (; it < maxIter; it++) {
    const r = icpStep(source, target, grid, T, { maxDist, method, trimFraction });
    history.push({ rms: r.rms, inliers: r.inliers });
    if (!r.ok) break;
    const dlt = poseDifference(T, r.T);
    T = r.T;
    if (dlt.rotDeg < tolRotDeg && dlt.transM < tolTransM) { converged = true; it++; break; }
  }
  return { T, iterations: it, converged, history };
}
