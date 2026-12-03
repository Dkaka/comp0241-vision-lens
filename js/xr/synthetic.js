// A procedural two-view pair shaped exactly like two AR captures, so the epipolar viewer and
// the ICP hand-off can be tried (and tested in Node) without a phone.
// Pure ES module: no DOM. The images are ImageData-like {width, height, data: Uint8ClampedArray}.
//
// Scene (WebXR / GL world axes, metres, y up): a floor (y = 0), a back wall (z = -3), a left
// wall (x = -1.6) and a box-like panel standing on the floor, each with its own random
// "Mondrian" texture (rectangles and discs at several scales), so SIFT finds plenty of
// distinctive keypoints. Two cameras look at it from known poses about 25 cm apart.

import { projectionFromIntrinsics, decodeDepth, depthAtViewUV, xformPoint } from './xrmath.js';
import { mat4InvRigid } from '../icp/icp.js';

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Random texture raster (RGB) of size n x n texels. */
function makeTexture(n, seed, base) {
  const rnd = mulberry32(seed);
  const tex = new Uint8ClampedArray(n * n * 3);
  for (let i = 0; i < n * n; i++) {
    const v = base + (rnd() - 0.5) * 16;
    tex[3 * i] = v; tex[3 * i + 1] = v * 0.97; tex[3 * i + 2] = v * 0.92;
  }
  const shapes = 260;
  for (let s = 0; s < shapes; s++) {
    const size = n * (0.015 + 0.12 * Math.pow(rnd(), 2.2));
    const cx = rnd() * n, cy = rnd() * n;
    const disc = rnd() < 0.4;
    const ar = 0.4 + rnd() * 1.4;
    const w = size * ar, h = size / ar;
    const col = [rnd() * 255, rnd() * 255, rnd() * 255];
    const g = rnd();
    if (g < 0.5) { const y = (col[0] + col[1] + col[2]) / 3; col[0] = col[1] = col[2] = y < 128 ? y * 0.4 : 255 - (255 - y) * 0.4; }
    const x0 = Math.max(0, Math.floor(cx - w)), x1 = Math.min(n - 1, Math.ceil(cx + w));
    const y0 = Math.max(0, Math.floor(cy - h)), y1 = Math.min(n - 1, Math.ceil(cy + h));
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const dx = (x - cx) / w, dy = (y - cy) / h;
      if (disc ? dx * dx + dy * dy > 1 : Math.abs(dx) > 0.5 || Math.abs(dy) > 0.5) continue;
      const k = 3 * (y * n + x);
      tex[k] = col[0]; tex[k + 1] = col[1]; tex[k + 2] = col[2];
    }
  }
  return tex;
}

function sampleTex(tex, n, s, t) {
  // bilinear, clamp
  const x = Math.min(n - 1.001, Math.max(0, s * n - 0.5)), y = Math.min(n - 1.001, Math.max(0, t * n - 0.5));
  const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
  const k00 = 3 * (y0 * n + x0), k10 = k00 + 3, k01 = k00 + 3 * n, k11 = k01 + 3;
  const out = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    out[c] = (tex[k00 + c] * (1 - fx) + tex[k10 + c] * fx) * (1 - fy) + (tex[k01 + c] * (1 - fx) + tex[k11 + c] * fx) * fy;
  }
  return out;
}

// planes: point p0, normal n, in-plane axes a1, a2 (metres), extent [s0, s1] x [t0, t1], texture
function scenePlanes(texN) {
  const P = [];
  const add = (p0, n, a1, a2, ext, seed, base, shade, bounds) =>
    P.push({ p0, n, a1, a2, ext, tex: makeTexture(texN, seed, base), shade, bounds });
  add([0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], [-2, 2, -3.2, 1], 11, 170, 0.95, null);          // floor
  add([0, 0, -3], [0, 0, 1], [1, 0, 0], [0, -1, 0], [-2, 2, -2.5, 0], 23, 200, 1.0, null);         // back wall
  add([-1.6, 0, 0], [1, 0, 0], [0, 0, -1], [0, -1, 0], [-1, 3.2, -2.5, 0], 37, 185, 0.85, null);   // left wall
  // a panel standing on the floor, turned 30 degrees about y, 0.9 m wide, 0.7 m tall
  const a = 30 * Math.PI / 180;
  const nx = Math.sin(a), nz = Math.cos(a);
  add([0.35, 0, -1.6], [nx, 0, nz], [nz, 0, -nx], [0, -1, 0], [-0.45, 0.45, -0.7, 0], 53, 120, 0.9, 'panel');
  return P;
}

function intersect(planes, o, d) {
  let best = Infinity, hit = null;
  for (const pl of planes) {
    const den = d[0] * pl.n[0] + d[1] * pl.n[1] + d[2] * pl.n[2];
    if (Math.abs(den) < 1e-9) continue;
    const tt = ((pl.p0[0] - o[0]) * pl.n[0] + (pl.p0[1] - o[1]) * pl.n[1] + (pl.p0[2] - o[2]) * pl.n[2]) / den;
    if (!(tt > 1e-4) || tt >= best) continue;
    const X = [o[0] + tt * d[0], o[1] + tt * d[1], o[2] + tt * d[2]];
    const r = [X[0] - pl.p0[0], X[1] - pl.p0[1], X[2] - pl.p0[2]];
    const s = r[0] * pl.a1[0] + r[1] * pl.a1[1] + r[2] * pl.a1[2];
    const t = r[0] * pl.a2[0] + r[1] * pl.a2[1] + r[2] * pl.a2[2];
    const [s0, s1, t0, t1] = pl.ext;
    if (s < s0 || s > s1 || t < t0 || t > t1) continue;
    best = tt; hit = { pl, X, s: (s - s0) / (s1 - s0), t: (t - t0) / (t1 - t0) };
  }
  return hit;
}

/** Camera-to-world matrix (column-major, GL axes: -z forward, y up) looking from eye at target. */
export function lookAtPose(eye, target, up = [0, 1, 0]) {
  let z = [eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]];
  let l = Math.hypot(...z); z = z.map((v) => v / l);
  let x = [up[1] * z[2] - up[2] * z[1], up[2] * z[0] - up[0] * z[2], up[0] * z[1] - up[1] * z[0]];
  l = Math.hypot(...x); x = x.map((v) => v / l);
  const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  return [x[0], x[1], x[2], 0, y[0], y[1], y[2], 0, z[0], z[1], z[2], 0, eye[0], eye[1], eye[2], 1];
}

/** World point (GL axes) of the first surface hit by the ray through pixel (i, j). */
function rayThrough(K, pose, i, j) {
  const dcv = [(i - K.cx) / K.fx, (j - K.cy) / K.fy, 1];
  const dgl = [dcv[0], -dcv[1], -1];
  const d = [pose[0] * dgl[0] + pose[4] * dgl[1] + pose[8] * dgl[2],
             pose[1] * dgl[0] + pose[5] * dgl[1] + pose[9] * dgl[2],
             pose[2] * dgl[0] + pose[6] * dgl[1] + pose[10] * dgl[2]];
  return { o: [pose[12], pose[13], pose[14]], d };
}

function render(planes, texN, K, pose, W, H, ss) {
  const data = new Uint8ClampedArray(W * H * 4);
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    let r = 0, g = 0, b = 0;
    for (let sy = 0; sy < ss; sy++) for (let sx = 0; sx < ss; sx++) {
      const { o, d } = rayThrough(K, pose, i - 0.5 + (sx + 0.5) / ss, j - 0.5 + (sy + 0.5) / ss);
      const hit = intersect(planes, o, d);
      if (!hit) { r += 90; g += 110; b += 140; continue; }
      const c = sampleTex(hit.pl.tex, texN, hit.s, hit.t);
      r += c[0] * hit.pl.shade; g += c[1] * hit.pl.shade; b += c[2] * hit.pl.shade;
    }
    const k = 4 * (j * W + i), n = ss * ss;
    data[k] = r / n; data[k + 1] = g / n; data[k + 2] = b / n; data[k + 3] = 255;
  }
  return { width: W, height: H, data };
}

function renderDepth(planes, K, pose, W, H, dw, dh) {
  // depth buffer dw x dh covering the same view; uint16 millimetres like ARCore
  const raw = new Uint16Array(dw * dh);
  const Kd = { fx: K.fx * dw / W, fy: K.fy * dh / H, cx: (K.cx + 0.5) * dw / W - 0.5, cy: (K.cy + 0.5) * dh / H - 0.5 };
  const Vinv = mat4InvRigid(pose);
  for (let j = 0; j < dh; j++) for (let i = 0; i < dw; i++) {
    const { o, d } = rayThrough(Kd, pose, i, j);
    const hit = intersect(planes, o, d);
    if (!hit) continue;
    const e = xformPoint(Vinv, hit.X); // camera frame, GL axes
    raw[j * dw + i] = Math.round(-e[2] * 1000);
  }
  return raw;
}

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

/**
 * Build the synthetic pair. Returns { A, B, K, planes } where A and B are capture objects with
 * the same fields as AR captures (see js/xr/index.js):
 *   { image, projectionMatrix, viewMatrix, timestamp, camera: {width, height},
 *     depth: { width, height, data: Uint16Array, format: 'unsigned-short', rawValueToMeters: 0.001,
 *              normDepthBufferFromNormView: identity }, synthetic: true }
 */
export function makeSyntheticPair({ width = 480, height = 360, supersample = 2, depthWidth = 160, depthHeight = 120, texN = 768 } = {}) {
  const planes = scenePlanes(texN);
  const K = { fx: 0.9 * width, fy: 0.9 * width, cx: width / 2 - 0.5, cy: height / 2 - 0.5 };
  const P = projectionFromIntrinsics(K, width, height, 0.05, 50);
  const poseA = lookAtPose([-0.15, 1.35, 0.6], [0.05, 0.55, -2.4]);
  const poseB = lookAtPose([0.12, 1.42, 0.52], [0.18, 0.6, -2.4]);
  const cap = (pose, ts) => ({
    image: render(planes, texN, K, pose, width, height, supersample),
    projectionMatrix: P.slice(),
    viewMatrix: pose.slice(),
    timestamp: ts,
    camera: { width, height },
    viewport: { x: 0, y: 0, width, height },
    depth: {
      width: depthWidth, height: depthHeight,
      data: renderDepth(planes, K, pose, width, height, depthWidth, depthHeight),
      format: 'unsigned-short', rawValueToMeters: 0.001,
      normDepthBufferFromNormView: IDENTITY.slice(),
    },
    synthetic: true,
  });
  return { A: cap(poseA, 0), B: cap(poseB, 1000), K, planes };
}

/**
 * Ground-truth correspondence: pixel (x, y) in A -> pixel in B, through A's depth buffer.
 * Returns [xb, yb] or null where A has no depth.
 */
export function trueCorrespondence(pair, x, y) {
  const { A, B } = pair;
  const W = A.image.width, H = A.image.height;
  const ray = (K, pose) => rayThrough(K, pose, x, y);
  const { o, d } = ray(pair.K, A.viewMatrix);
  const hit = intersect(pair.planes, o, d);
  if (!hit) return null;
  // also check the depth buffer agrees (exercises decodeDepth / depthAtViewUV)
  const m = decodeDepth(A.depth.data, A.depth.format, A.depth.width, A.depth.height, A.depth.rawValueToMeters);
  const z = depthAtViewUV(m, A.depth.width, A.depth.height, A.depth.normDepthBufferFromNormView, (x + 0.5) / W, (y + 0.5) / H);
  if (!(z > 0)) return null;
  const e = xformPoint(mat4InvRigid(B.viewMatrix), hit.X);
  if (e[2] >= 0) return null;
  const K = pair.K;
  return [K.fx * e[0] / -e[2] + K.cx, K.fy * -e[1] / -e[2] + K.cy];
}
