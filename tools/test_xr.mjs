// Node tests for the pure parts of the WebXR mode (js/xr/xrmath.js, js/xr/synthetic.js) and
// the epipolar pipeline on the synthetic pair.  Run from the repo root:  node tools/test_xr.mjs
import {
  projectToView, uvToPixel, pixelToUv, makeWindowAxes, windowCorners, projectCorners, pointInQuad,
  rayFromPose, rayWindowHit, pickWindow,
  decodeDepth, copyRawDepth, depthBufferUV, depthAtViewUV, viewUVFromViewportUV,
  intrinsicsForImage, projectionFromIntrinsics, fitLongSide, clipLine, xformPoint, mat4InvRigid,
} from '../js/xr/xrmath.js';
import { makeSyntheticPair, trueCorrespondence, lookAtPose } from '../js/xr/synthetic.js';
import { fundamentalFromPose, relativePoseFromGL, epipolarLine, pointLineDistance, classifyMatches } from '../js/cpu/twoview.js';
import { depthFrameToCloud, relativePoseFromXRViews, poseDifference, mat4Mul } from '../js/icp/icp.js';
import { computeFeatures, pairData, ratioMatches } from '../js/techniques/l4b_sift.js';
import { buildEpipolarModel } from '../js/xr/epimodel.js';

let failures = 0;
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  ' + detail : ''}`);
  if (!ok) failures++;
};
const close = (a, b, eps = 1e-9) => Math.abs(a - b) <= eps;
const closeArr = (a, b, eps = 1e-9) => a.length === b.length && a.every((v, i) => close(v, b[i], eps));
const I4 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

// A symmetric GL projection with 90 degree vertical fov, aspect 4:3 (W 640, H 480):
// P0 = f/aspect = 0.75, P5 = f = 1, P10/P14 for near 0.1 far 100.
const n = 0.1, f = 100;
const P = [0.75, 0, 0, 0, 0, 1, 0, 0, 0, 0, -(f + n) / (f - n), -1, 0, 0, -2 * f * n / (f - n), 0];

// ---------------------------------------------------------------- 1. projection to NDC / pixels
{
  // camera at the origin looking down -z: the point (0, 0, -2) is the centre of the view
  let r = projectToView(P, I4, [0, 0, -2]);
  check('centre point -> NDC (0, 0), uv (0.5, 0.5)', closeArr(r.ndc.slice(0, 2), [0, 0]) && closeArr(r.uv, [0.5, 0.5]));
  // (1.5, 1, -2): x/(-z) * 0.75 = 0.5625, y/(-z) = 0.5 -> uv (0.78125, 0.25) (v down)
  r = projectToView(P, I4, [1.5, 1, -2]);
  check('off-axis point -> hand-computed NDC', closeArr(r.ndc.slice(0, 2), [0.5625, 0.5]), r.ndc.slice(0, 2).join(', '));
  check('  ... uv has v pointing down', closeArr(r.uv, [0.78125, 0.25]));
  const px = uvToPixel(r.uv, 640, 480);
  check('  ... pixel-index coords (499.5, 119.5)', closeArr(px, [499.5, 119.5]), px.join(', '));
  check('pixelToUv inverts uvToPixel', closeArr(pixelToUv(px, 640, 480), r.uv));
  check('point behind the camera is flagged', projectToView(P, I4, [0, 0, 2]).behind === true);
  // moved camera: at (1, 0, 0) looking down -z, the world point (1, 0, -5) is the centre
  const V = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1];
  check('translated view', closeArr(projectToView(P, V, [1, 0, -5]).uv, [0.5, 0.5]));
  // camera yawed 90 deg left (looking down -x): world point (-3, 0, 0) is the centre
  const yaw = [0, 0, -1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1]; // columns: x->-z, y, z->x
  check('rotated view', closeArr(projectToView(P, yaw, [-3, 0, 0]).uv, [0.5, 0.5], 1e-12));
  check('viewport v_uv -> view uv flips y', closeArr(viewUVFromViewportUV(0.25, 0.1), [0.25, 0.9]));
}

// ---------------------------------------------------------------- 2. anchored window corners
{
  // hit on the floor 2 m in front of a camera at height 1.5 m; hit pose = identity rotation at (0, 0, -2)
  const hit = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -2, 1];
  const camPos = [0, 1.5, 0];
  const axes = makeWindowAxes(hit, camPos, 'surface');
  check('floor window: ex = +x (camera right)', closeArr(axes.ex, [1, 0, 0], 1e-12), axes.ex.join(', '));
  check('floor window: ey = +z (towards the camera)', closeArr(axes.ey, [0, 0, 1], 1e-12), axes.ey.join(', '));
  const C = windowCorners(hit, axes, 0.4, 0.3);
  check('floor corners TL TR BR BL', closeArr(C.flat(), [-0.2, 0, -2.15, 0.2, 0, -2.15, 0.2, 0, -1.85, -0.2, 0, -1.85], 1e-12));
  // camera at (0, 1.5, 0) looking at (0, 0, -2): project corners by hand
  const pose = lookAtPose(camPos, [0, 0, -2]);
  const q = projectCorners(P, pose, C);
  const byHand = C.map((X) => {
    const e = xformPoint(mat4InvRigid(pose), X); // camera frame
    const ndcx = 0.75 * e[0] / -e[2], ndcy = e[1] / -e[2];
    return [(ndcx + 1) / 2, (1 - ndcy) / 2];
  });
  check('projected corners match a hand-written pinhole', closeArr(q.flat(), byHand.flat(), 1e-12));
  check('far edge is above the near edge in the image', q[0][1] < q[3][1] && q[1][1] < q[2][1]);
  check('quad centre is inside, a far point is outside', pointInQuad(projectToView(P, pose, [0, 0, -2]).uv, q) && !pointInQuad([0.02, 0.02], q));
  // tap rays against the floor window (0.4 x 0.3 m centred at (0, 0, -2))
  const rp = rayFromPose(pose);
  check('rayFromPose: origin = camera position, dir = view -Z', closeArr(rp.origin, camPos, 1e-12) && close(Math.hypot(...rp.dir), 1, 1e-12));
  const dirTo = (X) => { const d = [X[0] - camPos[0], X[1] - camPos[1], X[2] - camPos[2]]; const k = Math.hypot(...d); return d.map((v) => v / k); };
  let h = rayWindowHit(camPos, dirTo([0, 0, -2]), hit, axes, 0.4, 0.3);
  check('ray to the window centre hits it at (0, 0)', h.hit && close(h.x, 0, 1e-12) && close(h.y, 0, 1e-12) && close(h.t, Math.hypot(1.5, 2), 1e-12), `t ${h.t}`);
  h = rayWindowHit(camPos, dirTo([0.15, 0, -1.9]), hit, axes, 0.4, 0.3);
  check('ray to a point inside, off centre: hit at (0.15, +0.1)', h.hit && close(h.x, 0.15, 1e-12) && close(h.y, 0.1, 1e-12), `${h.x}, ${h.y}`);
  h = rayWindowHit(camPos, dirTo([0.3, 0, -2]), hit, axes, 0.4, 0.3);
  check('ray to the plane outside the rectangle misses (outside)', !h.hit && h.reason === 'outside', h.reason);
  h = rayWindowHit(camPos, dirTo([0, 0, -2.2]), hit, axes, 0.4, 0.3);
  check('ray just beyond the far edge misses', !h.hit && h.reason === 'outside');
  h = rayWindowHit([0, 1.5, 0], [0, 0, -1], hit, axes, 0.4, 0.3);
  check('ray parallel to the plane: no hit, reason parallel', !h.hit && h.reason === 'parallel', h.reason);
  h = rayWindowHit([0, 0, -2], [1, 0, 0], hit, axes, 0.4, 0.3);
  check('ray lying in the plane: no hit, reason parallel', !h.hit && h.reason === 'parallel', h.reason);
  h = rayWindowHit(camPos, [0, 1, 0], hit, axes, 0.4, 0.3);
  check('window behind the ray origin (looking away): no hit, reason behind', !h.hit && h.reason === 'behind', h.reason);
  h = rayWindowHit(camPos, dirTo([0, 0, -2]).map((v) => -v), hit, axes, 0.4, 0.3);
  check('reversed ray through the window centre: behind, not a hit', !h.hit && h.reason === 'behind');
  // pickWindow: nearest of two windows on the same line of sight; misses return -1
  const near = [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1.5, -1, 1];   // wall-like, normal +z, at z = -1
  const far = [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1.5, -3, 1];
  const ax = makeWindowAxes(near, camPos, 'surface');
  const rects = [{ pose: far, axes: ax, w: 0.4, h: 0.3 }, { pose: near, axes: ax, w: 0.4, h: 0.3 }];
  check('pickWindow returns the nearer of two overlapping windows', pickWindow(camPos, [0, 0, -1], rects) === 1);
  check('pickWindow returns -1 when no window is hit', pickWindow(camPos, [0, 1, 0], rects) === -1 && pickWindow(camPos, dirTo([1, 1.5, -1]), rects) === -1);
  // rotated anchor pose: the window's axes are in the anchor frame, the ray in world coordinates
  const rot = [0, 0, -1, 0, 0, 1, 0, 0, 1, 0, 0, 0, -2, 0, 0, 1];      // 90 deg about y, at (-2, 0, 0)
  const ra = { ex: [1, 0, 0], ey: [0, 0, 1] };                          // world ex = (0,0,-1), ey = (1,0,0)
  h = rayWindowHit([-2, 2, 0], [0, -1, 0], rot, ra, 0.4, 0.3);
  check('rotated anchor: straight-down ray at the centre hits', h.hit && close(h.t, 2, 1e-12));
  h = rayWindowHit([-2 + 0.1, 2, -0.15], [0, -1, 0], rot, ra, 0.4, 0.3);
  check('rotated anchor: offsets map to window axes (x 0.15, y 0.1)', h.hit && close(h.x, 0.15, 1e-12) && close(h.y, 0.1, 1e-12), `${h.x}, ${h.y}`);
  h = rayWindowHit([-2 + 0.18, 2, 0], [0, -1, 0], rot, ra, 0.4, 0.3);
  check('rotated anchor: 0.18 m along world x is outside the 0.3 m side', !h.hit && h.reason === 'outside');
  // wall: hit pose with y axis = +z (normal facing the camera at the origin), on a wall at z = -3
  const wall = [1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, -3, 1]; // x->x, y->z, z->-y
  const wa = makeWindowAxes(wall, [0, 1, 0], 'surface');
  const WC = windowCorners(wall, wa, 0.4, 0.3);
  check('wall window: TL is up-left', closeArr(WC[0], [-0.2, 1.15, -3], 1e-12), WC[0].join(', '));
  const ca = makeWindowAxes(hit, camPos, 'camera');
  const CC = windowCorners(hit, ca, 0.4, 0.3);
  const toCam = [0, 1.5, 2].map((v) => v / Math.hypot(0, 1.5, 2));
  const nrm = [0, 1, 2].map((k) => ((CC[1][(k + 1) % 3] - CC[0][(k + 1) % 3]) * (CC[3][(k + 2) % 3] - CC[0][(k + 2) % 3]) - (CC[1][(k + 2) % 3] - CC[0][(k + 2) % 3]) * (CC[3][(k + 1) % 3] - CC[0][(k + 1) % 3])));
  const cosang = (nrm[0] * toCam[0] + nrm[1] * toCam[1] + nrm[2] * toCam[2]) / Math.hypot(...nrm);
  check('camera-facing window faces the camera', Math.abs(Math.abs(cosang) - 1) < 1e-9, `cos ${cosang}`);
  check('camera-facing window: TL above BL', CC[0][1] > CC[3][1]);
  // a window placed with a rotated anchor keeps its world corners
  const qa = makeWindowAxes(wall, [0.3, 1.1, -0.5], 'surface');
  const wc = windowCorners(wall, qa, 0.4, 0.3);
  const side = Math.hypot(...[0, 1, 2].map((k) => wc[1][k] - wc[0][k]));
  check('window side lengths preserved', close(side, 0.4, 1e-12));
}

// ---------------------------------------------------------------- 3. depth decoding
{
  const w = 3, h = 2;
  const u16 = new Uint16Array([0, 1000, 2500, 65535, 1, 300]);
  const m = decodeDepth(u16.buffer, 'luminance-alpha', w, h, 0.001);
  check('luminance-alpha (uint16) x rawValueToMeters', closeArr(Array.from(m), [0, 1, 2.5, 65.535, 0.001, 0.3], 1e-5));
  check('unsigned-short decodes the same', closeArr(Array.from(decodeDepth(u16, 'unsigned-short', w, h, 0.001)), Array.from(m)));
  const f32 = new Float32Array([0, 1.25, NaN, 3, -1, Infinity]);
  check('float32 with rawValueToMeters 1; NaN/neg/inf -> 0', closeArr(Array.from(decodeDepth(f32.buffer, 'float32', w, h, 1)), [0, 1.25, 0, 3, 0, 0]));
  // byteOffset handling: a view into a larger buffer
  const big = new Uint8Array(4 + 12);
  new Uint16Array(big.buffer, 4, 6).set(u16);
  check('typed-array view with byteOffset', closeArr(Array.from(decodeDepth(new Uint16Array(big.buffer, 4, 6), 'luminance-alpha', w, h, 0.001)), Array.from(m)));
  const raw = copyRawDepth(f32.buffer, 'float32', w, h);
  check('copyRawDepth keeps the type and is a copy', raw instanceof Float32Array && raw.buffer !== f32.buffer && raw[1] === 1.25);
}

// ---------------------------------------------------------------- 4. normDepthBufferFromNormView
{
  check('identity keeps the uv', closeArr(depthBufferUV(I4, 0.2, 0.7), [0.2, 0.7]));
  // portrait phone: buffer rotated 90 degrees: (u, v) -> (v, 1 - u)
  const rot = [0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1];
  check('90-degree rotation (u,v) -> (v, 1-u)', closeArr(depthBufferUV(rot, 0.2, 0.7), [0.7, 0.8], 1e-12));
  const flip = [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1];
  check('y flip (u,v) -> (u, 1-v)', closeArr(depthBufferUV(flip, 0.2, 0.7), [0.2, 0.3], 1e-12));
  // sampling: 4 x 2 buffer, value = 10 * row + col; with the rotation, view uv (0.1, 0.1) -> buffer (0.1, 0.9) -> col 0, row 1
  const buf = new Float32Array([0, 1, 2, 3, 10, 11, 12, 13]);
  check('depthAtViewUV through the rotation', depthAtViewUV(buf, 4, 2, rot, 0.1, 0.1) === 10);
  check('depthAtViewUV identity, bottom-right', depthAtViewUV(buf, 4, 2, I4, 0.99, 0.99) === 13);
  // depthFrameToCloud (icp.js) agrees with depthAtViewUV on the view ray
  const cloud = depthFrameToCloud({ width: 4, height: 2, data: new Float32Array(8).fill(2), projectionMatrix: P, normDepthBufferFromNormView: rot });
  check('depthFrameToCloud with a rotated buffer keeps z', cloud.length === 24 && cloud[2] === 2);
}

// ---------------------------------------------------------------- 5. intrinsics from the projection matrix
{
  const K = intrinsicsForImage(P, 640, 480);
  check('fx = P0 W/2, fy = P5 H/2', close(K.fx, 240) && close(K.fy, 240));
  check('principal point at the image centre (pixel-index convention)', close(K.cx, 319.5) && close(K.cy, 239.5));
  // the K route and the projection route give the same pixel for a 3-D point
  const X = [0.7, -0.4, -2.3];
  const viaP = uvToPixel(projectToView(P, I4, X).uv, 640, 480);
  const viaK = [K.fx * X[0] / -X[2] + K.cx, K.fy * -X[1] / -X[2] + K.cy];
  check('K agrees with projection + viewport', closeArr(viaP, viaK, 1e-9), `${viaP} vs ${viaK}`);
  // off-centre principal point and a downscaled capture: same normalised coords
  const Kin = { fx: 500, fy: 505, cx: 300.2, cy: 251.7 };
  const P2 = projectionFromIntrinsics(Kin, 640, 480);
  const back = intrinsicsForImage(P2, 640, 480);
  check('projectionFromIntrinsics round trip', close(back.fx, 500) && close(back.fy, 505) && close(back.cx, 300.2, 1e-9) && close(back.cy, 251.7, 1e-9));
  const [w, h] = fitLongSide(1920, 1440, 480);
  const Ks = intrinsicsForImage(P2, w, h);
  check('capture at 480 x 360: K scales with the image', w === 480 && h === 360 && close(Ks.fx, 500 * 480 / 640) && close(Ks.cx + 0.5, (300.2 + 0.5) * 480 / 640, 1e-9));
  check('fitLongSide never upscales', fitLongSide(300, 200, 480).join() === '300,200');
}

// ---------------------------------------------------------------- 6. line clipping
{
  const seg = clipLine([0, 1, -5], 10, 8); // y = 5
  check('horizontal line clipped to the image', seg && closeArr(seg.flat(), [0, 5, 10, 5]));
  check('line outside the image -> null', clipLine([0, 1, -50], 10, 8) === null);
}

// ---------------------------------------------------------------- 7. synthetic pair: epipolar geometry
{
  const t0 = Date.now();
  const pair = makeSyntheticPair();
  const { A, B } = pair;
  check('synthetic pair renders', A.image.width === 480 && A.image.height === 360, `${Date.now() - t0} ms`);
  const W = A.image.width, H = A.image.height;
  const Ka = intrinsicsForImage(A.projectionMatrix, W, H), Kb = intrinsicsForImage(B.projectionMatrix, W, H);
  check('intrinsics recovered from the synthetic projection', close(Ka.fx, pair.K.fx, 1e-9) && close(Ka.cx, pair.K.cx, 1e-9) && close(Ka.cy, pair.K.cy, 1e-9));
  const { R, t } = relativePoseFromGL(A.viewMatrix, B.viewMatrix);
  const F = fundamentalFromPose(Ka.K, Kb.K, R, t);
  let maxD = 0, nPts = 0;
  for (let y = 10; y < H; y += 23) for (let x = 10; x < W; x += 29) {
    const xb = trueCorrespondence(pair, x, y);
    if (!xb) continue;
    nPts++;
    maxD = Math.max(maxD, pointLineDistance(epipolarLine(F, x, y), xb[0], xb[1]));
  }
  check('true correspondences lie on their epipolar lines', nPts > 150 && maxD < 1e-6, `${nPts} points, max ${maxD.toExponential(2)} px`);
  // ICP reference from the same poses agrees with relativePoseFromGL
  const T = relativePoseFromXRViews(A.viewMatrix, B.viewMatrix); // B -> A, OpenCV axes
  const Rt = [T[0], T[4], T[8], T[1], T[5], T[9], T[2], T[6], T[10]];
  // X_b = R X_a + t  <=>  X_a = R^T (X_b - t): T's rotation should be R^T
  const RT = [R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]];
  check('ICP reference pose = inverse of the two-view pose', closeArr(Rt, RT, 1e-12));
  // clouds from the synthetic depth line up under the reference
  const ca = depthFrameToCloud({ ...A.depth, projectionMatrix: A.projectionMatrix }, { step: 4 });
  const cb = depthFrameToCloud({ ...B.depth, projectionMatrix: B.projectionMatrix }, { step: 4 });
  check('depth clouds built from the synthetic captures', ca.length > 1000 && cb.length > 1000, `${ca.length / 3} / ${cb.length / 3} points`);
  // a point of B mapped by T should be (nearly) on A's surface: compare with A's depth at its projection
  let bad = 0, tested = 0;
  for (let k = 0; k < cb.length; k += 3 * 17) {
    const p = [cb[k], cb[k + 1], cb[k + 2]];
    const q = [T[0] * p[0] + T[4] * p[1] + T[8] * p[2] + T[12], T[1] * p[0] + T[5] * p[1] + T[9] * p[2] + T[13], T[2] * p[0] + T[6] * p[1] + T[10] * p[2] + T[14]];
    const u = (Ka.fx * q[0] / q[2] + Ka.cx + 0.5) / W, v = (Ka.fy * q[1] / q[2] + Ka.cy + 0.5) / H;
    if (u < 0.02 || u > 0.98 || v < 0.02 || v > 0.98) continue;
    const m = decodeDepth(A.depth.data, A.depth.format, A.depth.width, A.depth.height, A.depth.rawValueToMeters);
    const z = depthAtViewUV(m, A.depth.width, A.depth.height, A.depth.normDepthBufferFromNormView, u, v);
    tested++;
    if (!(Math.abs(z - q[2]) < 0.05)) bad++;
  }
  check('B cloud moved by the reference pose lands on A\'s depth', tested > 40 && bad / tested < 0.1, `${bad}/${tested} off by > 5 cm (depth edges)`);

  // SIFT on the pair: most ratio-test matches should be consistent with F
  const t1 = Date.now();
  const model = buildEpipolarModel(A, B);
  const fa = computeFeatures(A.image), fb = computeFeatures(B.image);
  const data = pairData(fa, fb);
  const idx = ratioMatches(data, 0.75);
  const matches = [];
  for (let i = 0; i < idx.length; i += 2) matches.push({ a: idx[i], b: idx[i + 1] });
  const kp = (k) => { const o = []; for (let i = 0; i < k.length; i += 4) o.push({ x: k[i], y: k[i + 1] }); return o; };
  const cls = classifyMatches(matches, kp(fa.keypoints), kp(fb.keypoints), model.F, 2);
  const frac = cls.inliers.length / Math.max(1, matches.length);
  check('SIFT matches on the synthetic pair are mostly epipolar-consistent', matches.length >= 40 && frac > 0.8,
    `${cls.inliers.length}/${matches.length} within 2 px (${Date.now() - t1} ms)`);
  // the model's F equals the one built here
  const s = Math.sign(model.F[8] || 1) * Math.sign(F[8] || 1);
  check('buildEpipolarModel F matches', closeArr(model.F.map((v) => v * s), F, 1e-9));
  check('buildEpipolarModel pose summary', model.summary.baseline > 0.2 && model.summary.baseline < 0.35, `baseline ${model.summary.baseline.toFixed(3)} m, rot ${model.summary.rotDeg.toFixed(2)} deg`);
}

console.log(failures ? `\n${failures} FAILED` : '\nall passed');
process.exit(failures ? 1 : 0);
