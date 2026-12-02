// Node tests for js/cpu/sift.js and js/cpu/twoview.js.
//   node tools/test_sift.mjs               run the tests
//   node tools/test_sift.mjs --dump DIR    also write DIR/textured.bin (uint32 w, uint32 h, w*h uint8 grey)
//                                          and DIR/ours.json (keypoints) for tools/compare_sift_opencv.py
import { writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { toGrey, buildPyramid, detect, describe, detectAndDescribe, match, filterByRatio } from '../js/cpu/sift.js';
import { fundamentalFromPose, epipolarLine, pointLineDistance, classifyMatches, project,
         intrinsicsFromGLProjection, relativePoseFromGL, matMul3 } from '../js/cpu/twoview.js';

let failures = 0;
function check(cond, msg) {
  console.log(`${cond ? 'PASS' : 'FAIL'}  ${msg}`);
  if (!cond) failures++;
}

function rng(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Float grey (0..1) -> RGBA ImageData-like with 8-bit quantisation. */
function toRGBA(f, w, h) {
  const d = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) { const v = Math.round(f[i] * 255); d[4 * i] = d[4 * i + 1] = d[4 * i + 2] = v; d[4 * i + 3] = 255; }
  return { width: w, height: h, data: d };
}

/** Procedural textured scene: shaded ellipses, rectangles and blobs on a gradient, as a function of (x, y). */
function makeScene(seed, w, h) {
  const r = rng(seed);
  const shapes = [];
  for (let i = 0; i < 160; i++) {
    const type = r() < 0.4 ? 'ell' : (r() < 0.6 ? 'rect' : 'blob');
    shapes.push({ type, cx: r() * w, cy: r() * h, a: 3 + r() * 22, b: 3 + r() * 22, th: r() * Math.PI,
                  v: r() * 0.8 - 0.4 });
  }
  return (x, y) => {
    let v = 0.45 + 0.15 * Math.sin(x / 57) * Math.cos(y / 43);
    for (const s of shapes) {
      const dx = x - s.cx, dy = y - s.cy;
      if (Math.abs(dx) > 70 || Math.abs(dy) > 70) continue;
      const c = Math.cos(s.th), sn = Math.sin(s.th);
      const u = (dx * c + dy * sn) / s.a, q = (-dx * sn + dy * c) / s.b;
      if (s.type === 'ell') { if (u * u + q * q < 1) v += s.v; }
      else if (s.type === 'rect') { if (Math.abs(u) < 1 && Math.abs(q) < 1) v += s.v * 0.8; }
      else v += s.v * Math.exp(-(u * u + q * q) * 2);
    }
    return Math.min(1, Math.max(0, v));
  };
}

/** Render a scene with 2x2 supersampling (anti-aliased edges). */
function render(scene, w, h) {
  const f = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    f[y * w + x] = 0.25 * (scene(x - 0.25, y - 0.25) + scene(x + 0.25, y - 0.25) + scene(x - 0.25, y + 0.25) + scene(x + 0.25, y + 0.25));
  }
  return f;
}

function bilinear(f, w, h, x, y, outside = 0.5) {
  if (x < 0 || y < 0 || x > w - 1 || y > h - 1) return outside;
  const x0 = Math.min(w - 2, Math.floor(x)), y0 = Math.min(h - 2, Math.floor(y));
  const fx = x - x0, fy = y - y0, i = y0 * w + x0;
  return (f[i] * (1 - fx) + f[i + 1] * fx) * (1 - fy) + (f[i + w] * (1 - fx) + f[i + w + 1] * fx) * fy;
}

/** Fraction of ratio-test matches whose B keypoint lies within tol px of the true position. */
function evalMatches(fa, fb, mapAtoB, ratio, tol = 3) {
  const { matches, candidates } = match(fa.descriptors, fb.descriptors, { ratio });
  let ok = 0;
  for (const m of matches) {
    const pa = fa.keypoints[m.a], pb = fb.keypoints[m.b];
    const [u, v] = mapAtoB(pa.x, pa.y);
    if (Math.hypot(u - pb.x, v - pb.y) <= tol) ok++;
  }
  return { n: matches.length, ok, frac: matches.length ? ok / matches.length : 0, candidates: candidates.length };
}

// ------------------------------------------------------------ test 1: blobs
{
  console.log('\n[1] Synthetic Gaussian blobs');
  const w = 256, h = 256;
  const blobs = [{ x: 60, y: 60, s: 3 }, { x: 180, y: 70, s: 6 }, { x: 70, y: 180, s: 10 }, { x: 185, y: 185, s: 16 }];
  const f = new Float32Array(w * h).fill(0.2);
  for (const b of blobs) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    f[y * w + x] += 0.6 * Math.exp(-((x - b.x) ** 2 + (y - b.y) ** 2) / (2 * b.s * b.s));
  }
  const grey = toGrey(toRGBA(f, w, h));
  const det = detect(grey, {});
  console.log('    stats', det.stats);
  for (const b of blobs) {
    let best = null, bd = Infinity;
    for (const k of det.keypoints) { const d = Math.hypot(k.x - b.x, k.y - b.y); if (d < bd) { bd = d; best = k; } }
    const ratio = best ? best.sigma / b.s : NaN;
    console.log(`    blob (${b.x},${b.y}) sigma ${b.s}: nearest kp (${best.x.toFixed(2)},${best.y.toFixed(2)}) sigma ${best.sigma.toFixed(2)}, dist ${bd.toFixed(2)} px, sigma ratio ${ratio.toFixed(2)}`);
    check(bd < 1.0 && ratio > 0.7 && ratio < 1.4, `blob sigma ${b.s} found within 1 px, sigma within 0.7-1.4x`);
  }
}

// --------------------------------------------- test 2: rotation and scale
const W = 480, H = 360;
const scene = makeScene(7, W, H);
const imgA = render(scene, W, H);
{
  console.log('\n[2] Matching under 90 deg rotation and under 0.75 scale + shift');
  const fa = detectAndDescribe(toRGBA(imgA, W, H), {});
  console.log(`    A: ${fa.keypoints.length} keypoints, stats`, fa.stats);

  // B = A rotated 90 deg clockwise: B is H wide, W tall; A(x, y) -> B(H-1-y, x)
  const rot = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) rot[x * H + (H - 1 - y)] = imgA[y * W + x];
  const fr = detectAndDescribe(toRGBA(rot, H, W), {});
  const er = evalMatches(fa, fr, (x, y) => [H - 1 - y, x], 0.75);
  console.log(`    rot90: B ${fr.keypoints.length} kps, ${er.candidates} candidates, ${er.n} pass ratio 0.75, ${er.ok} correct (${(100 * er.frac).toFixed(1)}%)`);
  check(er.n >= 100 && er.frac > 0.9, 'rot90: >= 100 matches and > 90% correct');

  // B(u, v) = A((u - tx)/s, (v - ty)/s), same canvas size
  const s = 0.75, tx = 37.3, ty = 21.6;
  const sc = new Float32Array(W * H);
  for (let v = 0; v < H; v++) for (let u = 0; u < W; u++) sc[v * W + u] = bilinear(imgA, W, H, (u - tx) / s, (v - ty) / s);
  const fs = detectAndDescribe(toRGBA(sc, W, H), {});
  const es = evalMatches(fa, fs, (x, y) => [s * x + tx, s * y + ty], 0.75);
  console.log(`    scale0.75+shift: B ${fs.keypoints.length} kps, ${es.candidates} candidates, ${es.n} pass ratio 0.75, ${es.ok} correct (${(100 * es.frac).toFixed(1)}%)`);
  check(es.n >= 80 && es.frac > 0.85, 'scale 0.75 + shift: >= 80 matches and > 85% correct');

  const { candidates } = match(fa.descriptors, fs.descriptors, { ratio: 0.75 });
  for (const r of [0.6, 0.8, 0.9, 1.0]) {
    const m = filterByRatio(candidates, r);
    let ok = 0;
    for (const q of m) { const pa = fa.keypoints[q.a], pb = fs.keypoints[q.b]; if (Math.hypot(s * pa.x + tx - pb.x, s * pa.y + ty - pb.y) <= 3) ok++; }
    console.log(`      filterByRatio(${r}): ${m.length} matches, ${ok} correct (${(100 * ok / Math.max(1, m.length)).toFixed(1)}%)`);
  }
}

// ------------------------------------------------------- test 3: twoview
{
  console.log('\n[3] Fundamental matrix from a known pose');
  const Ka = [500, 0, 240, 0, 510, 180, 0, 0, 1], Kb = [450, 0, 230, 0, 455, 190, 0, 0, 1];
  const ang = 0.2, ax = [0.3, 0.9, 0.1]; const n = Math.hypot(...ax); const [kx, ky, kz] = ax.map((v) => v / n);
  const c = Math.cos(ang), sn = Math.sin(ang), C = 1 - c;
  const R = [c + kx * kx * C, kx * ky * C - kz * sn, kx * kz * C + ky * sn,
             ky * kx * C + kz * sn, c + ky * ky * C, ky * kz * C - kx * sn,
             kz * kx * C - ky * sn, kz * ky * C + kx * sn, c + kz * kz * C];
  const t = [-0.5, 0.05, 0.1];
  const F = fundamentalFromPose(Ka, Kb, R, t);
  const r = rng(3);
  let maxRes = 0, maxDist = 0;
  const kpA = [], kpB = [], matches = [];
  for (let i = 0; i < 50; i++) {
    const Xa = [(r() - 0.5) * 4, (r() - 0.5) * 3, 3 + r() * 5];
    const Xb = [0, 1, 2].map((k) => R[3 * k] * Xa[0] + R[3 * k + 1] * Xa[1] + R[3 * k + 2] * Xa[2] + t[k]);
    const [ua, va] = project(Ka, Xa), [ub, vb] = project(Kb, Xb);
    const l = epipolarLine(F, ua, va);
    maxRes = Math.max(maxRes, Math.abs(ub * l[0] + vb * l[1] + l[2]));
    maxDist = Math.max(maxDist, pointLineDistance(l, ub, vb));
    kpA.push({ x: ua, y: va }); kpB.push({ x: ub, y: vb }); matches.push({ a: i, b: i });
  }
  console.log(`    max |x_b^T F x_a| = ${maxRes.toExponential(2)}, max point-line distance = ${maxDist.toExponential(2)} px`);
  check(maxDist < 1e-6, 'epipolar constraint holds for 50 projected points');
  // corrupt 10 matches and classify
  for (let i = 0; i < 10; i++) matches[i] = { a: i, b: (i + 25) % 50 };
  const cl = classifyMatches(matches, kpA, kpB, F, 2);
  console.log(`    classifyMatches: ${cl.inliers.length} inliers, ${cl.outliers.length} outliers (expected 40 / 10)`);
  check(cl.inliers.length === 40 && cl.outliers.length === 10, 'classifyMatches separates shuffled matches');

  // GL / WebXR conversion round trip
  const P = new Array(16).fill(0); // column-major perspective with off-centre principal point
  P[0] = 2 * 500 / 480; P[5] = 2 * 510 / 360; P[8] = 1 - 2 * 240 / 480 + 0.02; P[9] = 2 * 180 / 360 - 1 - 0.03; P[10] = -1.0002; P[11] = -1; P[14] = -0.02;
  const Kgl = intrinsicsFromGLProjection(P, 480, 360);
  // pose of camera A: identity; camera B: GL camera-to-world built from R, t of test above (converted)
  const Cm = [1, 0, 0, 0, -1, 0, 0, 0, -1];
  const Rgl = matMul3(matMul3(Cm, R), Cm), tgl = [t[0], -t[1], -t[2]];
  // X_b,gl = Rgl X_a,gl + tgl ; with A at identity, camera B to world: X_w = Rgl^T (X_b - tgl)
  const RT = [Rgl[0], Rgl[3], Rgl[6], Rgl[1], Rgl[4], Rgl[7], Rgl[2], Rgl[5], Rgl[8]];
  const cb = [0, 1, 2].map((k) => -(RT[3 * k] * tgl[0] + RT[3 * k + 1] * tgl[1] + RT[3 * k + 2] * tgl[2]));
  const Ma = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const Mb = [RT[0], RT[3], RT[6], 0, RT[1], RT[4], RT[7], 0, RT[2], RT[5], RT[8], 0, cb[0], cb[1], cb[2], 1];
  const rel = relativePoseFromGL(Ma, Mb);
  const errR = Math.max(...rel.R.map((v, i) => Math.abs(v - R[i]))), errT = Math.max(...rel.t.map((v, i) => Math.abs(v - t[i])));
  // projection check: a GL camera point through P vs Kgl on the CV point
  const Xc = [0.4, -0.3, 2.5]; const Xg = [Xc[0], -Xc[1], -Xc[2]];
  const clip = [0, 1, 2, 3].map((r2) => P[r2] * Xg[0] + P[4 + r2] * Xg[1] + P[8 + r2] * Xg[2] + P[12 + r2]);
  const uGL = (clip[0] / clip[3] + 1) / 2 * 480, vGL = (1 - clip[1] / clip[3]) / 2 * 360;
  const [uK, vK] = project(Kgl, Xc);
  console.log(`    relativePoseFromGL error R ${errR.toExponential(1)}, t ${errT.toExponential(1)}; projection GL vs K: ${Math.hypot(uGL - uK, vGL - vK).toExponential(1)} px`);
  check(errR < 1e-9 && errT < 1e-9 && Math.hypot(uGL - uK, vGL - vK) < 1e-6, 'WebXR/GL conversion helpers round-trip');
}

// ------------------------------------------------------------ test 4: timing
{
  console.log('\n[4] Timing, 480x360 textured image (Node, this machine)');
  const rgba = toRGBA(imgA, W, H);
  detectAndDescribe(rgba, {}); // warm-up / JIT
  const T = (fn) => { const t0 = performance.now(); const r = fn(); return [r, performance.now() - t0]; };
  const grey = toGrey(rgba);
  const [pyr, tP] = T(() => buildPyramid(grey, { octaves: 4 }));
  const [det, tD] = T(() => detect(pyr, {}));
  const [desc, tF] = T(() => describe(pyr, det.keypoints));
  const [fb] = T(() => detectAndDescribe(rgba, {}));
  const [, tM] = T(() => match(desc, fb.descriptors));
  const [, tAll] = T(() => detectAndDescribe(rgba, {}));
  console.log(`    pyramid ${tP.toFixed(0)} ms, detect+orient ${tD.toFixed(0)} ms (${det.keypoints.length} kps), describe ${tF.toFixed(0)} ms, match ${det.keypoints.length}x${fb.keypoints.length} ${tM.toFixed(0)} ms, detectAndDescribe total ${tAll.toFixed(0)} ms`);
  check(tAll < 1500, 'detectAndDescribe under 1.5 s on this machine');

  const di = process.argv.indexOf('--dump');
  if (di > 0) {
    const dir = process.argv[di + 1]; mkdirSync(dir, { recursive: true });
    const buf = Buffer.alloc(8 + W * H);
    buf.writeUInt32LE(W, 0); buf.writeUInt32LE(H, 4);
    for (let i = 0; i < W * H; i++) buf[8 + i] = rgba.data[4 * i];
    writeFileSync(join(dir, 'textured.bin'), buf);
    const all = detect(grey, { maxKeypoints: 100000 });
    writeFileSync(join(dir, 'ours.json'), JSON.stringify({ stats: all.stats, keypoints: all.keypoints.map((k) => [k.x, k.y, k.sigma, k.angle, k.response]) }));
    console.log(`    dumped textured.bin and ours.json (${all.keypoints.length} uncapped keypoints) to ${dir}`);
  }
}

console.log(failures ? `\n${failures} FAILED` : '\nall tests passed');
process.exit(failures ? 1 : 0);
