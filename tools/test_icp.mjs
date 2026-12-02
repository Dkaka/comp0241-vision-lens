// Node tests for js/icp/icp.js.  Run from the repo root:  node tools/test_icp.mjs
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  hornAlign, makeTransform, axisAngleToR, transformPoints, poseDifference, mat4Identity, mat4Mul, mat4InvRigid,
  unproject, intrinsicsFromProjection, depthFrameToCloud, relativePoseFromXRViews, cameraPoseFromXRView,
  icp, icpStep, prepareTarget, subsample, estimateNormals, buildGrid, nearest,
} from '../js/icp/icp.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
let failures = 0;
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  ' + detail : ''}`);
  if (!ok) failures++;
};
let seed = 7;
const rand = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);

// ---------------------------------------------------------------- 1. closed form recovers a known transform
{
  const n = 200, p = new Float64Array(3 * n);
  for (let i = 0; i < 3 * n; i++) p[i] = rand() * 4 - 2;
  for (const [axis, deg] of [[[0.3, -1, 0.5], 37], [[1, 0, 0], 179], [[0, 0, 1], 0.01]]) {
    const Tt = makeTransform(axisAngleToR(axis, deg * Math.PI / 180), [0.4, -1.2, 2.5]);
    const q = transformPoints(p, Tt, new Float64Array(3 * n));
    const T = hornAlign(p, q);
    const d = poseDifference(T, Tt);
    check(`Horn recovers ${deg} deg rotation exactly`, d.rotDeg < 1e-5 && d.transM < 1e-9,
      `rot err ${d.rotDeg.toExponential(2)} deg, trans err ${d.transM.toExponential(2)} m`);
  }
}

// ---------------------------------------------------------------- 2. grid nearest neighbour agrees with brute force
{
  const n = 3000, c = new Float32Array(3 * n);
  for (let i = 0; i < 3 * n; i++) c[i] = rand() * 2 - 1;
  const r = 0.12, g = buildGrid(c, r), out = new Float64Array(1);
  let bad = 0;
  for (let k = 0; k < 500; k++) {
    const x = rand() * 2.4 - 1.2, y = rand() * 2.4 - 1.2, z = rand() * 2.4 - 1.2;
    let best = -1, bd = r * r;
    for (let i = 0; i < n; i++) {
      const d = (c[3 * i] - x) ** 2 + (c[3 * i + 1] - y) ** 2 + (c[3 * i + 2] - z) ** 2;
      if (d < bd) { bd = d; best = i; }
    }
    if (nearest(g, x, y, z, r * r, out) !== best) bad++;
  }
  check('voxel-grid nearest neighbour matches brute force (500 queries)', bad === 0, `${bad} mismatches`);
}

// ---------------------------------------------------------------- 3. projection-matrix intrinsics and WebXR path
{
  const W = 256, H = 192, K = { fx: 210, fy: 200, cx: 130.25, cy: 90.5 };
  // build an OpenGL projection from K (pixel-index convention), near/far arbitrary
  const n = 0.1, f = 10;
  const P = new Array(16).fill(0);
  P[0] = 2 * K.fx / W; P[5] = 2 * K.fy / H;
  P[8] = 1 - 2 * (K.cx + 0.5) / W; P[9] = 2 * (K.cy + 0.5) / H - 1;
  P[10] = -(f + n) / (f - n); P[11] = -1; P[14] = -2 * f * n / (f - n);
  const K2 = intrinsicsFromProjection(P, W, H);
  const err = Math.max(Math.abs(K2.fx - K.fx), Math.abs(K2.fy - K.fy), Math.abs(K2.cx - K.cx), Math.abs(K2.cy - K.cy));
  check('intrinsicsFromProjection inverts a pinhole projection', err < 1e-9, `max err ${err.toExponential(2)} px`);
  // depthFrameToCloud with identity UV transform equals unproject with the derived intrinsics
  const depth = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) depth[i] = rand() < 0.1 ? 0 : 1 + rand() * 3;
  const a = unproject({ width: W, height: H, depth }, K2);
  const b = depthFrameToCloud({ width: W, height: H, data: depth, projectionMatrix: P });
  let e = 0;
  for (let i = 0; i < a.length; i++) e = Math.max(e, Math.abs(a[i] - b[i]));
  check('depthFrameToCloud matches unproject (identity UV transform)', a.length === b.length && e < 1e-4, `max diff ${e.toExponential(2)} m`);
  // a UV transform that flips the buffer vertically should give the same cloud as flipping the image
  const flipped = new Float32Array(W * H);
  for (let v = 0; v < H; v++) for (let u = 0; u < W; u++) flipped[(H - 1 - v) * W + u] = depth[v * W + u];
  const flipM = [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1]; // y' = 1 - y
  const c = depthFrameToCloud({ width: W, height: H, data: flipped, projectionMatrix: P, normDepthBufferFromNormView: flipM });
  const sortKey = (cl) => { const r = []; for (let i = 0; i < cl.length; i += 3) r.push(`${cl[i].toFixed(4)},${cl[i + 1].toFixed(4)},${cl[i + 2].toFixed(4)}`); return r.sort().join(';'); };
  check('normDepthBufferFromNormView flip is undone', sortKey(c) === sortKey(b));
  // XR poses: relative pose in our camera axes
  const poseA = makeTransform(axisAngleToR([0, 1, 0], 0.3), [1, 2, 3]);
  const poseB = mat4Mul(poseA, makeTransform(axisAngleToR([1, 0, 0], 0.1), [0.1, 0, 0]));
  const flip = [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1];
  // pretend poseA/poseB are camera->world in our axes; the XR view matrices are pose * flip
  const rel = relativePoseFromXRViews(mat4Mul(poseA, flip), mat4Mul(poseB, flip));
  const d = poseDifference(rel, mat4Mul(mat4InvRigid(poseA), poseB));
  check('relativePoseFromXRViews', d.rotDeg < 1e-6 && d.transM < 1e-9);
  check('cameraPoseFromXRView', poseDifference(cameraPoseFromXRView(mat4Mul(poseA, flip)), poseA).transM < 1e-12);
}

// ---------------------------------------------------------------- 4. ICP on the bundled pair
const meta = JSON.parse(readFileSync(join(root, 'data/icp/pair.json'), 'utf8'));
const load = (f) => {
  const buf = readFileSync(join(root, 'data/icp', f));
  const u16 = new Uint16Array(buf.buffer, buf.byteOffset, buf.byteLength / 2);
  const depth = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) depth[i] = u16[i] / 1000;
  return unproject({ width: meta.width, height: meta.height, depth }, meta.intrinsics);
};
const cloudA = load(meta.files.a), cloudB = load(meta.files.b);
const ref = meta.T_A_B;
console.log(`bundled pair: A ${cloudA.length / 3} points, B ${cloudB.length / 3} points; true pose ${poseDifference(mat4Identity(), ref).rotDeg.toFixed(2)} deg, ${(poseDifference(mat4Identity(), ref).transM * 1000).toFixed(1)} mm`);

const report = (label, res) => {
  const d = poseDifference(res.T, ref), last = res.history[res.history.length - 1];
  const s = `rot err ${d.rotDeg.toFixed(3)} deg, trans err ${(d.transM * 1000).toFixed(2)} mm, ${res.iterations} it, converged ${res.converged}, final rms ${(last.rms * 1000).toFixed(2)} mm, inliers ${last.inliers}`;
  return { d, s };
};

// The target (A) stays dense; only the moving source (B) is subsampled, as in the view.
for (const [method, step, trim] of [['point', 1, 0.8], ['point', 4, 0.8], ['plane', 1, 1], ['plane', 4, 1], ['plane', 4, 0.8]]) {
  const src = subsample(cloudB, step);
  const t0 = performance.now();
  const res = icp(src, cloudA, { maxDist: 0.2, method, maxIter: 300, trimFraction: trim });
  const ms = performance.now() - t0;
  const { d, s } = report('', res);
  const tolRot = 0.15, tolMm = 5;
  check(`ICP point-to-${method}, source step ${step}, keep ${trim * 100}%, max dist 0.2 m, from identity: within ${tolRot} deg / ${tolMm} mm`,
    d.rotDeg < tolRot && d.transM * 1000 < tolMm, `${s}; ${ms.toFixed(0)} ms total`);
}
// untrimmed point-to-point is pulled off by the non-overlapping parts of the two views (reported, not asserted)
{
  const res = icp(subsample(cloudB, 4), cloudA, { maxDist: 0.2, method: 'point', maxIter: 300 });
  console.log(`INFO  untrimmed point-to-point, source step 4, max dist 0.2 m: ${report('', res).s}`);
}

// start from a worse initial guess
{
  const off = makeTransform(axisAngleToR([1, 2, 0.5], 10 * Math.PI / 180), [0.1, 0.05, -0.05]);
  const res = icp(subsample(cloudB, 4), cloudA, { maxDist: 0.3, method: 'plane', init: off, maxIter: 150, trimFraction: 0.8 });
  const { d, s } = report('', res);
  check('point-to-plane, keep 80%, from a start offset by a further 10 deg / 12 cm', d.rotDeg < 0.15 && d.transM < 0.005, s);
}

// too-small max distance: almost no pairs, stalls far from the answer
{
  for (const md of [0.005, 0.02]) {
    const res = icp(subsample(cloudB, 4), cloudA, { maxDist: md, method: 'point', maxIter: 100 });
    const { d, s } = report('', res);
    check(`max distance ${md * 1000} mm (true motion ~125 mm) does not reach the true pose`, d.rotDeg > 0.5 || d.transM > 0.02,
      `first-step inliers ${res.history[0].inliers}; ${s}`);
  }
}

// timing per iteration
{
  for (const step of [1, 4, 8]) {
    for (const method of ['point', 'plane']) {
      const src = subsample(cloudB, step), tgt = cloudA;
      let t0 = performance.now();
      const grid = prepareTarget(tgt, { maxDist: 0.2, method });
      const prep = performance.now() - t0;
      let T = mat4Identity();
      const N = 10;
      t0 = performance.now();
      for (let k = 0; k < N; k++) T = icpStep(src, tgt, grid, T, { maxDist: 0.2, method }).T;
      const per = (performance.now() - t0) / N;
      console.log(`TIME  step ${step} (${src.length / 3} src / ${tgt.length / 3} tgt pts), ${method}: target prep ${prep.toFixed(1)} ms, ${per.toFixed(1)} ms per iteration`);
    }
  }
}

// normals sanity: points on the plane z = 2 get normal (0, 0, -1) (towards the camera)
{
  const pts = [];
  for (let i = 0; i < 2000; i++) pts.push(rand() - 0.5, rand() - 0.5, 2);
  const N = estimateNormals(new Float32Array(pts), 0.1);
  let worst = 0;
  for (let i = 0; i < N.length; i += 3) if (!Number.isNaN(N[i])) worst = Math.max(worst, Math.abs(N[i + 2] + 1));
  check('PCA normals of a plane face the camera', worst < 1e-4, `worst |nz + 1| ${worst.toExponential(2)}`);
}

console.log(failures ? `\n${failures} FAILED` : '\nall passed');
process.exitCode = failures ? 1 : 0;
