// Generate the bundled ICP depth pair: ray-cast a synthetic room from two camera poses.
// Run from the repo root:  node tools/icp_make_data.mjs
// Writes data/icp/depth_a.bin, data/icp/depth_b.bin (Uint16 little-endian millimetres, 0 = invalid)
// and data/icp/pair.json (size, intrinsics, poses, true relative pose).
//
// Frames: world and camera both use x right, y down, z forward (metres). The floor is the plane
// y = +1.4 (1.4 m below camera A). Poses are camera-to-world, column-major 4x4.

import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { eulerDegToR, makeTransform, mat4InvRigid, mat4Mul, axisAngleToR, poseDifference } from '../js/icp/icp.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const outDir = join(root, 'data', 'icp');
mkdirSync(outDir, { recursive: true });

const W = 256, H = 192;
const K = { fx: 210, fy: 210, cx: (W - 1) / 2, cy: (H - 1) / 2 };

// ---- deterministic RNG
let seed = 241;
const rand = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());

// ---- scene (world frame, y down)
const FLOOR_Y = 1.4;
const boxR = axisAngleToR([0, 1, 0], 30 * Math.PI / 180); // box yawed 30 degrees
const box = { c: [0.55, FLOOR_Y - 0.3, 2.3], h: [0.3, 0.3, 0.25], R: boxR };
const sphere = { c: [-0.55, FLOOR_Y - 0.38, 2.1], r: 0.38 };
const cyl = { x: -0.05, z: 3.1, r: 0.17, y0: FLOOR_Y - 1.1, y1: FLOOR_Y };

function hitPlane(o, d, axis, value) {
  if (Math.abs(d[axis]) < 1e-12) return Infinity;
  const t = (value - o[axis]) / d[axis];
  return t > 1e-6 ? t : Infinity;
}
function hitSphere(o, d) {
  const L = [o[0] - sphere.c[0], o[1] - sphere.c[1], o[2] - sphere.c[2]];
  const a = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  const b = 2 * (L[0] * d[0] + L[1] * d[1] + L[2] * d[2]);
  const c = L[0] * L[0] + L[1] * L[1] + L[2] * L[2] - sphere.r * sphere.r;
  const disc = b * b - 4 * a * c;
  if (disc < 0) return Infinity;
  const t = (-b - Math.sqrt(disc)) / (2 * a);
  return t > 1e-6 ? t : Infinity;
}
function hitBox(o, d) {
  // into box frame: R^T (o - c)
  const R = box.R, oc = [o[0] - box.c[0], o[1] - box.c[1], o[2] - box.c[2]];
  const lo = [0, 1, 2].map((k) => R[k] * oc[0] + R[3 + k] * oc[1] + R[6 + k] * oc[2]);
  const ld = [0, 1, 2].map((k) => R[k] * d[0] + R[3 + k] * d[1] + R[6 + k] * d[2]);
  let tmin = -Infinity, tmax = Infinity;
  for (let k = 0; k < 3; k++) {
    if (Math.abs(ld[k]) < 1e-12) { if (Math.abs(lo[k]) > box.h[k]) return Infinity; continue; }
    let t1 = (-box.h[k] - lo[k]) / ld[k], t2 = (box.h[k] - lo[k]) / ld[k];
    if (t1 > t2) [t1, t2] = [t2, t1];
    tmin = Math.max(tmin, t1); tmax = Math.min(tmax, t2);
  }
  return tmax >= tmin && tmin > 1e-6 ? tmin : Infinity;
}
function hitCylinder(o, d) {
  const ox = o[0] - cyl.x, oz = o[2] - cyl.z;
  const a = d[0] * d[0] + d[2] * d[2], b = 2 * (ox * d[0] + oz * d[2]), c = ox * ox + oz * oz - cyl.r * cyl.r;
  let best = Infinity;
  const disc = b * b - 4 * a * c;
  if (disc >= 0 && a > 1e-12) {
    const t = (-b - Math.sqrt(disc)) / (2 * a);
    const y = o[1] + t * d[1];
    if (t > 1e-6 && y >= cyl.y0 && y <= cyl.y1) best = t;
  }
  const tc = hitPlane(o, d, 1, cyl.y0); // top cap
  if (tc < best) {
    const x = o[0] + tc * d[0] - cyl.x, z = o[2] + tc * d[2] - cyl.z;
    if (x * x + z * z <= cyl.r * cyl.r) best = tc;
  }
  return best;
}
function castRay(o, d) {
  return Math.min(
    hitPlane(o, d, 1, FLOOR_Y), // floor
    hitPlane(o, d, 2, 4.2),     // back wall
    hitPlane(o, d, 0, -1.7),    // left wall
    hitPlane(o, d, 0, 2.2),     // right wall (far right, mostly out of view)
    hitBox(o, d), hitSphere(o, d), hitCylinder(o, d),
  );
}

function render(pose) {
  const R = [pose[0], pose[4], pose[8], pose[1], pose[5], pose[9], pose[2], pose[6], pose[10]];
  const o = [pose[12], pose[13], pose[14]];
  const depth = new Float32Array(W * H);
  for (let v = 0; v < H; v++) for (let u = 0; u < W; u++) {
    const dc = [(u - K.cx) / K.fx, (v - K.cy) / K.fy, 1]; // camera ray with z = 1
    const d = [R[0] * dc[0] + R[1] * dc[1] + R[2] * dc[2], R[3] * dc[0] + R[4] * dc[1] + R[5] * dc[2], R[6] * dc[0] + R[7] * dc[1] + R[8] * dc[2]];
    depth[v * W + u] = castRay(o, d); // t along a ray with z_cam = 1 is the depth Z
  }
  // phone-like artefacts
  const out = new Uint16Array(W * H);
  for (let v = 0; v < H; v++) for (let u = 0; u < W; u++) {
    const k = v * W + u, z = depth[k];
    if (!Number.isFinite(z) || z > 5) continue;
    // flying pixels at depth discontinuities are dropped
    let edge = false;
    for (const [du, dv] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const uu = u + du, vv = v + dv;
      if (uu >= 0 && uu < W && vv >= 0 && vv < H && Math.abs(depth[vv * W + uu] - z) > 0.08 * z) edge = true;
    }
    if (edge || rand() < 0.02) continue;
    // depth-dependent noise, growing with Z squared: about 2 mm at 1 m, 5 mm at 2 m, 17 mm at 4 m
    const sigma = 0.001 + 0.001 * z * z;
    out[k] = Math.max(1, Math.round((z + sigma * gauss()) * 1000));
  }
  // a few dropout blobs (dark / shiny surfaces)
  for (let b = 0; b < 6; b++) {
    const cu = rand() * W, cv = rand() * H, r = 4 + rand() * 8;
    for (let v = Math.max(0, cv - r | 0); v < Math.min(H, cv + r); v++) for (let u = Math.max(0, cu - r | 0); u < Math.min(W, cu + r); u++) {
      if ((u - cu) ** 2 + (v - cv) ** 2 < r * r) out[v * W + u] = 0;
    }
  }
  return out;
}

// ---- poses (camera -> world)
const poseA = makeTransform(eulerDegToR(-12, 0, 0), [0, 0, 0]);            // looking slightly down
const poseB = makeTransform(eulerDegToR(-15, 5, 1.5), [0.11, -0.03, 0.05]); // ~12 cm away, a few degrees
const T_A_B = mat4Mul(mat4InvRigid(poseA), poseB); // camera B frame -> camera A frame

const a = render(poseA), b = render(poseB);
writeFileSync(join(outDir, 'depth_a.bin'), Buffer.from(a.buffer));
writeFileSync(join(outDir, 'depth_b.bin'), Buffer.from(b.buffer));
const r6 = (x) => Math.round(x * 1e9) / 1e9;
const meta = {
  description: 'Synthetic room (floor, three walls, yawed box, sphere, cylinder) ray-cast from two camera poses with phone-like depth noise and dropouts. Generated by tools/icp_make_data.mjs.',
  width: W, height: H,
  depthFormat: 'uint16 little-endian millimetres, row-major, 0 = invalid',
  files: { a: 'depth_a.bin', b: 'depth_b.bin' },
  intrinsics: K,
  frames: 'x right, y down, z forward (metres); matrices column-major 4x4',
  poseA: poseA.map(r6), poseB: poseB.map(r6),
  T_A_B: T_A_B.map(r6),
  T_A_B_note: 'maps points in camera B coordinates to camera A coordinates; ICP with source = B, target = A should recover it',
};
writeFileSync(join(outDir, 'pair.json'), JSON.stringify(meta, null, 1));
const valid = (x) => x.reduce((s, v) => s + (v > 0), 0);
const I = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const dp = poseDifference(I, T_A_B);
console.log(`wrote ${outDir}: valid A ${valid(a)}, B ${valid(b)} of ${W * H}; true relative pose ${dp.rotDeg.toFixed(2)} deg, ${(dp.transM * 1000).toFixed(1)} mm`);
