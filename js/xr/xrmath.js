// Pure maths for the WebXR mode. No DOM, no WebGL: importable from Node (tools/test_xr.mjs).
//
// Conventions (see XR_NOTES.md for the sources)
//   Matrices are column-major arrays of 16 (M[col * 4 + row]), as WebXR returns them.
//   "view UV" (u, v): normalised view coordinates as the depth-sensing spec defines them,
//     origin at the TOP-LEFT of the view, u right, v down, both 0..1. This is also the
//     shell's texel convention (texel row 0 = image top), so a texture in the shell's
//     convention that covers the view is sampled at exactly the view UV.
//   "viewport UV": the fullscreen-pass v_uv when drawing into the XR viewport, origin at the
//     BOTTOM-left (GL window coordinates), so view UV = (x, 1 - y).
//   Pixels: integer index convention, pixel (i, j) has its centre at view UV ((i + .5)/W, (j + .5)/H).
//   OpenCV camera frame: x right, y down, z forward. WebXR / GL view frame: x right, y up, -z forward.
//   XRView.transform.matrix is camera(view)-to-world (reference space), GL axes.

import { mat4Invert, mat4InvRigid, mat4Mul } from '../icp/icp.js';

export { mat4Invert, mat4InvRigid, mat4Mul };

/** M * [x, y, z, w] for a column-major 4x4. */
export function mul4(M, v) {
  const [x, y, z, w] = v;
  return [
    M[0] * x + M[4] * y + M[8] * z + M[12] * w,
    M[1] * x + M[5] * y + M[9] * z + M[13] * w,
    M[2] * x + M[6] * y + M[10] * z + M[14] * w,
    M[3] * x + M[7] * y + M[11] * z + M[15] * w,
  ];
}

/** Transform a 3-D point by a column-major 4x4 (w = 1). */
export function xformPoint(M, p) {
  const r = mul4(M, [p[0], p[1], p[2], 1]);
  return [r[0] / r[3], r[1] / r[3], r[2] / r[3]];
}

/** Transform a direction (w = 0). */
export function xformDir(M, d) {
  const r = mul4(M, [d[0], d[1], d[2], 0]);
  return [r[0], r[1], r[2]];
}

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };
export const vec = { sub, add, scale, dot, cross, norm };

/**
 * Project a world point into a view.
 *   P           XRView.projectionMatrix (column-major)
 *   viewMatrix  XRView.transform.matrix (view -> world)
 * Returns { clip, ndc, uv: view UV (top-left origin), behind: w <= 0 }.
 */
export function projectToView(P, viewMatrix, X) {
  const Vinv = mat4InvRigid(Array.from(viewMatrix));
  const e = mul4(Vinv, [X[0], X[1], X[2], 1]);
  const clip = mul4(P, e);
  const w = clip[3];
  const ndc = [clip[0] / w, clip[1] / w, clip[2] / w];
  return { clip, ndc, uv: [(ndc[0] + 1) / 2, (1 - ndc[1]) / 2], behind: !(w > 1e-9) };
}

/** View UV -> pixel-index coordinates in a W x H image covering the view. */
export function uvToPixel(uv, W, H) { return [uv[0] * W - 0.5, uv[1] * H - 0.5]; }
/** Pixel-index coordinates -> view UV. */
export function pixelToUv(px, W, H) { return [(px[0] + 0.5) / W, (px[1] + 0.5) / H]; }

/**
 * A lens window in the local frame of its anchor (or fixed hit pose).
 * hitPose: column-major 4x4 of the hit result (Y axis = surface normal, per the hit-test spec).
 * orient 'surface': the rectangle lies in the surface (the hit pose's X-Z plane).
 *   The long side follows the hit pose's X axis projected so it is as horizontal as possible
 *   on walls; on floors/tables it follows the camera's right vector.
 * orient 'camera': the rectangle stands upright at the hit point facing the camera position.
 * Returns { ex, ey } unit axes in the anchor-local frame: corners are ±w/2 ex ± h/2 ey,
 * with +ex = "right" and +ey = "down" as seen from the camera at placement.
 */
export function makeWindowAxes(hitPose, cameraPos, orient = 'surface', worldUp = [0, 1, 0]) {
  const H = Array.from(hitPose);
  const c = [H[12], H[13], H[14]];
  const toCam = norm(sub(cameraPos, c));
  let right, down;
  if (orient === 'camera') {
    // facing the camera (normal = toCam), upright w.r.t. worldUp.
    // The viewer looks along -toCam, so its right is (-toCam) x up = up x toCam.
    let r = cross(worldUp, toCam);
    if (Math.hypot(...r) < 1e-6) r = xformDir(H, [1, 0, 0]);
    right = norm(r);
    down = norm(cross(right, toCam));
    if (dot(down, worldUp) > 0) down = scale(down, -1);
  } else {
    const n = norm(xformDir(H, [0, 1, 0]));
    // the camera's right direction (up x toCam), projected into the surface
    let camRight = cross(worldUp, toCam);
    if (Math.hypot(...camRight) < 1e-6) camRight = xformDir(H, [1, 0, 0]);
    camRight = norm(camRight);
    // project camRight into the surface plane
    right = sub(camRight, scale(n, dot(camRight, n)));
    if (Math.hypot(...right) < 1e-6) right = xformDir(H, [1, 0, 0]);
    right = norm(right);
    down = norm(cross(n, right));
    // image 'down' points towards the camera on a floor or table (the far edge is the top of
    // the picture) and against worldUp on a wall
    const ref = Math.abs(dot(n, worldUp)) > 0.7 ? toCam : scale(worldUp, -1);
    if (dot(down, ref) < 0) down = scale(down, -1);
  }
  // to anchor-local coordinates
  const Hinv = mat4InvRigid(H);
  return { ex: norm(xformDir(Hinv, right)), ey: norm(xformDir(Hinv, down)) };
}

/** Four world corners TL, TR, BR, BL of a window of w x h metres. anchorPose: column-major 4x4. */
export function windowCorners(anchorPose, axes, w, h) {
  const A = Array.from(anchorPose);
  const { ex, ey } = axes;
  const local = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([sx, sy]) =>
    [sx * w / 2 * ex[0] + sy * h / 2 * ey[0], sx * w / 2 * ex[1] + sy * h / 2 * ey[1], sx * w / 2 * ex[2] + sy * h / 2 * ey[2]]);
  return local.map((p) => xformPoint(A, p));
}

/** Project window corners to view UVs. Returns null if any corner is behind the camera. */
export function projectCorners(P, viewMatrix, corners) {
  const out = [];
  for (const X of corners) {
    const r = projectToView(P, viewMatrix, X);
    if (r.behind) return null;
    out.push(r.uv);
  }
  return out;
}

/**
 * A ray from a pose matrix (column-major 4x4, e.g. XRPose.transform.matrix of an input source's
 * targetRaySpace): origin = translation, direction = the pose's -Z axis (the WebXR target-ray
 * convention). Returns { origin, dir } with dir normalised.
 */
export function rayFromPose(M) {
  const A = Array.from(M);
  return { origin: [A[12], A[13], A[14]], dir: norm(xformDir(A, [0, 0, -1])) };
}

/**
 * Intersect a ray with a lens window (same arguments as windowCorners: anchor pose, local axes
 * { ex, ey }, size w x h metres, centred on the anchor origin).
 * Returns { hit, t, x, y, reason }:
 *   hit     true when the ray meets the plane in front of its origin and inside the rectangle
 *   t       distance along dir (dir is normalised by the caller or not: t is in units of |dir|)
 *   x, y    hit point in window coordinates (metres along ex and ey from the centre)
 *   reason  'parallel' (ray in or parallel to the plane), 'behind' (plane behind the origin),
 *           'outside' (plane hit outside the rectangle) or '' for a hit.
 */
export function rayWindowHit(origin, dir, anchorPose, axes, w, h) {
  const A = Array.from(anchorPose);
  const c = [A[12], A[13], A[14]];
  const ex = norm(xformDir(A, axes.ex)), ey = norm(xformDir(A, axes.ey));
  const n = cross(ex, ey);
  const denom = dot(dir, n);
  if (Math.abs(denom) < 1e-9 * Math.max(1, Math.hypot(dir[0], dir[1], dir[2]))) return { hit: false, t: Infinity, x: 0, y: 0, reason: 'parallel' };
  const t = dot(sub(c, origin), n) / denom;
  if (!(t > 1e-6)) return { hit: false, t, x: 0, y: 0, reason: 'behind' };
  const d = sub(add(origin, scale(dir, t)), c);
  const x = dot(d, ex), y = dot(d, ey);
  const inside = Math.abs(x) <= w / 2 && Math.abs(y) <= h / 2;
  return { hit: inside, t, x, y, reason: inside ? '' : 'outside' };
}

/**
 * Index of the nearest window hit by the ray, or -1.
 * rects: [{ pose, axes, w, h }] (pose = the window's current anchor pose).
 */
export function pickWindow(origin, dir, rects) {
  let best = -1, bestT = Infinity;
  rects.forEach((r, i) => {
    const h = rayWindowHit(origin, dir, r.pose, r.axes, r.w, r.h);
    if (h.hit && h.t < bestT) { best = i; bestT = h.t; }
  });
  return best;
}

/** Point-in-convex-quad (either winding). Same test as the composite shader. */
export function pointInQuad(p, q) {
  let pos = 0, neg = 0;
  for (let i = 0; i < 4; i++) {
    const a = q[i], b = q[(i + 1) % 4];
    const c = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    if (c > 0) pos++; else if (c < 0) neg++;
  }
  return pos === 0 || neg === 0;
}

// ---------------------------------------------------------------- depth

/**
 * Decode an XRCPUDepthInformation buffer to metres.
 *   data   ArrayBuffer (spec) or a typed array view of it
 *   format session.depthDataFormat: 'luminance-alpha' | 'unsigned-short' (uint16) or 'float32'
 *   rawValueToMeters  XRDepthInformation.rawValueToMeters
 * 0 (invalid) stays 0. Non-finite values become 0.
 */
export function decodeDepth(data, format, width, height, rawValueToMeters = 1, out = null) {
  const n = width * height;
  const buf = ArrayBuffer.isView(data) ? data.buffer : data;
  const off = ArrayBuffer.isView(data) ? data.byteOffset : 0;
  const src = format === 'float32' ? new Float32Array(buf, off, n) : new Uint16Array(buf, off, n);
  const o = out && out.length === n ? out : new Float32Array(n);
  const k = rawValueToMeters;
  for (let i = 0; i < n; i++) {
    const v = src[i] * k;
    o[i] = Number.isFinite(v) && v > 0 ? v : 0;
  }
  return o;
}

/** Typed-array copy of the raw buffer (for captures and depthFrameToCloud). */
export function copyRawDepth(data, format, width, height) {
  const n = width * height;
  const buf = ArrayBuffer.isView(data) ? data.buffer : data;
  const off = ArrayBuffer.isView(data) ? data.byteOffset : 0;
  return format === 'float32' ? new Float32Array(buf, off, n).slice() : new Uint16Array(buf, off, n).slice();
}

/** Normalised depth-buffer coordinates for a view UV: M (normDepthBufferFromNormView.matrix) * (u, v, 0, 1). */
export function depthBufferUV(M, u, v) {
  if (!M) return [u, v];
  const r = mul4(M, [u, v, 0, 1]);
  return [r[0] / r[3], r[1] / r[3]];
}

/** Depth (m) at a view UV, nearest buffer texel; mirrors XRCPUDepthInformation.getDepthInMeters. */
export function depthAtViewUV(metres, width, height, M, u, v) {
  const [x, y] = depthBufferUV(M, u, v);
  const i = Math.min(width - 1, Math.max(0, Math.floor(x * width)));
  const j = Math.min(height - 1, Math.max(0, Math.floor(y * height)));
  return metres[j * width + i];
}

/** GLSL-equivalent of the view UV used in the composite pass (viewport v_uv has a bottom-left origin). */
export function viewUVFromViewportUV(x, y) { return [x, 1 - y]; }

// ---------------------------------------------------------------- intrinsics

/**
 * Pinhole K (OpenCV convention, pixel-index coordinates) for a W x H image that covers the
 * view (the raw-camera-access spec guarantees the camera image is aligned with its XRView,
 * i.e. same pose and frustum shape, so the image's normalised coordinates equal the view UV).
 *   fx = P0 W/2, fy = P5 H/2, skew = P4 W/2, cx = (1 - P8) W/2 - 0.5, cy = (1 + P9) H/2 - 0.5
 * (cy is measured from the TOP row; the explainer's v0 = (1 - P9) H/2 is from the bottom.)
 * Returns { fx, fy, cx, cy, skew, K: row-major 3x3 }.
 */
export function intrinsicsForImage(P, W, H) {
  const fx = P[0] * W / 2, fy = P[5] * H / 2, skew = P[4] * W / 2;
  const cx = (1 - P[8]) * W / 2 - 0.5, cy = (1 + P[9]) * H / 2 - 0.5;
  return { fx, fy, cx, cy, skew, K: [fx, -skew, cx, 0, fy, cy, 0, 0, 1] };
}

/** GL projection matrix (column-major) from OpenCV intrinsics for a W x H image (inverse of the above). */
export function projectionFromIntrinsics({ fx, fy, cx, cy }, W, H, near = 0.05, far = 50) {
  const P = new Array(16).fill(0);
  P[0] = 2 * fx / W;
  P[5] = 2 * fy / H;
  P[8] = 1 - 2 * (cx + 0.5) / W;
  P[9] = 2 * (cy + 0.5) / H - 1;
  P[10] = -(far + near) / (far - near);
  P[11] = -1;
  P[14] = -2 * far * near / (far - near);
  return P;
}

/** Size with the long side at most `max` (never upscaled), rounded to integers >= 1. */
export function fitLongSide(w, h, max) {
  const k = Math.min(1, max / Math.max(w, h));
  return [Math.max(1, Math.round(w * k)), Math.max(1, Math.round(h * k))];
}

/** Rotation angle (degrees) of a row-major 3x3, and baseline length of t. */
export function poseSummary(R, t) {
  const tr = R[0] + R[4] + R[8];
  const ang = Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2))) * 180 / Math.PI;
  return { rotDeg: ang, baseline: Math.hypot(t[0], t[1], t[2]) };
}

/** Clip the line a x + b y + c = 0 to the rectangle [0, W] x [0, H]. Returns [[x0,y0],[x1,y1]] or null. */
export function clipLine([a, b, c], W, H) {
  const pts = [];
  const push = (x, y) => {
    if (x >= -1e-6 && x <= W + 1e-6 && y >= -1e-6 && y <= H + 1e-6 &&
        !pts.some((p) => Math.abs(p[0] - x) < 1e-6 && Math.abs(p[1] - y) < 1e-6)) pts.push([x, y]);
  };
  if (Math.abs(b) > 1e-12) { push(0, -c / b); push(W, -(a * W + c) / b); }
  if (Math.abs(a) > 1e-12) { push(-c / a, 0); push(-(b * H + c) / a, H); }
  return pts.length >= 2 ? [pts[0], pts[1]] : null;
}
