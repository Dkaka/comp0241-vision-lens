// Unit tests for the pure-JS parts. Run from the repo root:  node tools/test.mjs
import assert from 'node:assert/strict';
import { histograms, cdf, equaliseLUT, stretchLUT, clipLimits, autoContrastLUT, lutRGBA, greyOf } from '../js/hist.js';
import { paramDefaults, sanitise, parseHash, buildHash, GLOBAL_KEYS, GLOBAL_DEFAULTS, snapRange } from '../js/params.js';
import { kmeans } from '../js/techniques/l3a.js';
import { techniques, byId, lectureGroups } from '../js/techniques/index.js';
import { makeTestImage } from '../js/testimage.js';
import { makeHelpers } from '../js/stillhelpers.js';
import { capMs, jobMaxSize, newRate, noteResult, rateLabel, runPairJob } from '../js/slowlive.js';

let passed = 0;
const failures = [];
function test(name, fn) {
  try { fn(); passed++; } catch (e) { failures.push([name, e]); }
}
async function atest(name, fn) {
  try { await fn(); passed++; } catch (e) { failures.push([name, e]); }
}

function rgba(values) { // grey levels -> RGBA bytes
  const d = new Uint8ClampedArray(values.length * 4);
  values.forEach((v, i) => { d[4 * i] = d[4 * i + 1] = d[4 * i + 2] = v; d[4 * i + 3] = 255; });
  return d;
}

// ---- histogram / CDF / LUT ----------------------------------------------------------
test('greyOf uses BT.601 weights', () => {
  assert.equal(greyOf(255, 0, 0), 76);
  assert.equal(greyOf(0, 255, 0), 150);
  assert.equal(greyOf(0, 0, 255), 29);
  assert.equal(greyOf(255, 255, 255), 255);
});

test('histograms count every pixel', () => {
  const h = histograms(rgba([0, 0, 10, 255, 255, 255]));
  assert.equal(h.n, 6);
  assert.equal(h.grey[0], 2); assert.equal(h.grey[10], 1); assert.equal(h.grey[255], 3);
  assert.equal(h.r.reduce((a, b) => a + b, 0), 6);
});

test('cdf ends at 1 and is monotone', () => {
  const h = histograms(rgba([3, 3, 7, 200])).grey;
  const c = cdf(h);
  assert.equal(c[255], 1);
  assert.equal(c[2], 0);
  assert.equal(c[3], 0.5);
  for (let i = 1; i < 256; i++) assert.ok(c[i] >= c[i - 1]);
});

test('equaliseLUT matches the cv2.equalizeHist formula', () => {
  // 4 levels, 25 % each: 10, 20, 30, 40
  const h = histograms(rgba([10, 20, 30, 40])).grey;
  const lut = equaliseLUT(h);
  // cdf counts 1,2,3,4; cmin = 1; N = 4 -> round((c - 1) * 255 / 3)
  assert.equal(lut[10], 0); assert.equal(lut[20], 85); assert.equal(lut[30], 170); assert.equal(lut[40], 255);
  for (let i = 1; i < 256; i++) assert.ok(lut[i] >= lut[i - 1]);
});

test('equaliseLUT of a constant image is the identity', () => {
  const lut = equaliseLUT(histograms(rgba([77, 77, 77])).grey);
  assert.equal(lut[77], 77); assert.equal(lut[0], 0); assert.equal(lut[255], 255);
});

test('stretchLUT maps lo to 0 and hi to 255', () => {
  const lut = stretchLUT(50, 200);
  assert.equal(lut[0], 0); assert.equal(lut[50], 0); assert.equal(lut[125], 128); assert.equal(lut[200], 255); assert.equal(lut[255], 255);
  assert.equal(stretchLUT(100, 100)[37], 37); // degenerate -> identity
});

test('clipLimits and autoContrastLUT', () => {
  const vals = [];
  for (let i = 0; i < 100; i++) vals.push(100 + i); // levels 100..199, one each
  const h = histograms(rgba(vals)).grey;
  assert.deepEqual(clipLimits(h, 0), [100, 199]);
  assert.deepEqual(clipLimits(h, 5), [105, 194]);
  const lut = autoContrastLUT(h, 0);
  assert.equal(lut[100], 0); assert.equal(lut[199], 255);
});

test('lutRGBA packs three LUTs', () => {
  const a = new Uint8Array(256).map((_, i) => i), b = new Uint8Array(256).fill(9), c = new Uint8Array(256).fill(200);
  const t = lutRGBA(a, b, c);
  assert.equal(t.length, 1024);
  assert.deepEqual([...t.slice(4 * 40, 4 * 41)], [40, 9, 200, 255]);
});

// ---- k-means ----------------------------------------------------------------------------
test('k-means separates two colour blobs and is deterministic', () => {
  const w = 20, h = 10, data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = 4 * (y * w + x);
    const left = x < 8;
    data[i] = left ? 230 : 10; data[i + 1] = left ? 20 : 30; data[i + 2] = left ? 20 : 200; data[i + 3] = 255;
    if ((x * 7 + y * 3) % 5 === 0) data[i] = Math.max(0, data[i] - 5); // a little texture
  }
  const img = { width: w, height: h, data };
  const r1 = kmeans(img, { k: 2, feature: 'rgb' });
  const r2 = kmeans(img, { k: 2, feature: 'rgb' });
  assert.deepEqual([...r1.labels], [...r2.labels]);
  assert.ok(r1.converged);
  const sizes = r1.sizes.slice().sort((a, b) => a - b);
  assert.deepEqual(sizes, [80, 120]);
  const l0 = r1.labels[0], l1 = r1.labels[w - 1];
  assert.notEqual(l0, l1);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) assert.equal(r1.labels[y * w + x], x < 8 ? l0 : l1);
  assert.ok(Math.abs(r1.colours[l1][2] - 200) < 1);
});

test('k-means on grey feature with k = 3 finds three levels', () => {
  const vals = [];
  for (let i = 0; i < 30; i++) vals.push([20, 120, 240][i % 3]);
  const r = kmeans({ width: 30, height: 1, data: rgba(vals) }, { k: 3, feature: 'grey' });
  const centres = r.centres.map((c) => Math.round(c[0])).sort((a, b) => a - b);
  assert.deepEqual(centres, [20, 120, 240]);
});

await atest('kmeans runStill returns an image and text', async () => {
  const img = makeTestImage(160, 120);
  const out = await byId.kmeans.runStill(img, paramDefaults(byId.kmeans), makeHelpers());
  assert.equal(out.image.width, 160);
  assert.equal(out.image.data.length, 160 * 120 * 4);
  assert.match(out.text, /^k = 4/);
});

// ---- params / hash ------------------------------------------------------------------
const rangeDef = { id: 's', type: 'range', min: 0.5, max: 6, step: 0.1, value: 2 };
const oddDef = { id: 'n', type: 'range', min: 3, max: 15, step: 2, value: 7 };
const selDef = { id: 'v', type: 'select', value: 'a', options: [{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }] };
const togDef = { id: 'g', type: 'toggle', value: false };
const kDef = { id: 'k', type: 'kernel3', value: [0, 0, 0, 0, 1, 0, 0, 0, 0] };

test('sanitise range: clamp, snap, junk', () => {
  assert.equal(sanitise(rangeDef, '3.14159'), 3.1);
  assert.equal(sanitise(rangeDef, '99'), 6);
  assert.equal(sanitise(rangeDef, '-4'), 0.5);
  assert.equal(sanitise(rangeDef, 'abc'), 2);
  assert.equal(sanitise(rangeDef, ''), 2);
  assert.equal(sanitise(rangeDef, 'Infinity'), 2);
  assert.equal(sanitise(oddDef, '8'), 9); // snaps to the odd grid 3, 5, 7, 9 ...
  assert.equal(sanitise(oddDef, '4'), 5);
  assert.equal(snapRange({ min: -0.6, max: 0.6, step: 0.01 }, 0.123456), 0.12);
});

test('sanitise select / toggle / kernel3', () => {
  assert.equal(sanitise(selDef, 'b'), 'b');
  assert.equal(sanitise(selDef, '<script>'), 'a');
  assert.equal(sanitise(togDef, '1'), true);
  assert.equal(sanitise(togDef, 'false'), false);
  assert.equal(sanitise(togDef, 'maybe'), false);
  assert.deepEqual(sanitise(kDef, '1,2,3,4,5,6,7,8,9'), [1, 2, 3, 4, 5, 6, 7, 8, 9]);
  assert.deepEqual(sanitise(kDef, '1,2,3'), [0, 0, 0, 0, 1, 0, 0, 0, 0]);
  assert.deepEqual(sanitise(kDef, '1,2,x,4,5,6,7,8,9'), [0, 0, 0, 0, 1, 0, 0, 0, 0]);
  assert.deepEqual(sanitise(kDef, '1e9,0,0,0,0,0,0,0,-1e9'), [32, 0, 0, 0, 0, 0, 0, 0, -32]);
});

test('parseHash: technique, params and globals are sanitised', () => {
  const h = parseHash('#t=canny&sigma=99&low=abc&stage=nms&q=333&hist=1&fit=contain&evil=1', byId);
  assert.equal(h.techId, 'canny');
  assert.equal(h.params.sigma, 4);
  assert.equal(h.params.low, 50);
  assert.equal(h.params.stage, 'nms');
  assert.equal(h.params.high, 150);
  assert.equal(h.globals.q, GLOBAL_DEFAULTS.q);
  assert.equal(h.globals.hist, true);
  assert.equal(h.globals.fit, 'contain');
  assert.equal(parseHash('#t=__proto__', byId).techId, null);
  assert.equal(parseHash('#t=nope', byId).techId, null);
  assert.equal(parseHash('', byId).techId, null);
});

test('buildHash round-trips through parseHash', () => {
  const t = byId.kernel;
  const p = paramDefaults(t);
  p.k = [1, -2, 1, -2, 4, -2, 1, -2, 1];
  p.disp = 'abs';
  const hash = buildHash(t, p, { ...GLOBAL_DEFAULTS, q: 720, cmp: false });
  assert.ok(!hash.includes('norm='), 'defaults are left out');
  const back = parseHash(hash, byId);
  assert.equal(back.techId, 'kernel');
  assert.deepEqual(back.params, p);
  assert.equal(back.globals.q, 720);
  assert.equal(back.globals.cmp, false);
});

// ---- registry ------------------------------------------------------------------------
test('registry: unique ids, valid params, defaults are fixed points of sanitise', () => {
  const ids = new Set();
  for (const t of techniques) {
    assert.ok(!ids.has(t.id), 'duplicate id ' + t.id);
    ids.add(t.id);
    assert.ok(/^[a-z0-9_-]+$/i.test(t.id), 'id ' + t.id);
    for (const k of ['lecture', 'group', 'title', 'blurb', 'kind']) assert.ok(t[k], `${t.id}.${k}`);
    assert.ok(['live', 'still', 'pair', 'page'].includes(t.kind), t.id + ' kind');
    if (t.kind === 'live') assert.equal(typeof t.run, 'function', t.id + ' run');
    if (t.kind === 'still') assert.equal(typeof t.runStill, 'function', t.id + ' runStill');
    if (t.kind === 'pair') {
      for (const f of ['runPair', 'drawPair', 'pairText']) assert.equal(typeof t[f], 'function', `${t.id}.${f}`);
      assert.ok(Array.isArray(t.photos) && t.photos.length === 2, t.id + ' photos');
    }
    if (t.kind === 'page') assert.ok(/^[a-z0-9_-]+\.html$/i.test(t.href), t.id + ' href is a relative page');
    if ('drawOverlay' in t) assert.equal(typeof t.drawOverlay, 'function', t.id + ' drawOverlay');
    assert.ok((t.params || []).filter((d) => d.type === 'point').length <= 1, t.id + ' at most one point param');
    const pids = new Set();
    for (const d of t.params) {
      assert.ok(!GLOBAL_KEYS.includes(d.id), `${t.id}.${d.id} clashes with a page key`);
      assert.ok(!pids.has(d.id), `${t.id}.${d.id} duplicate`);
      pids.add(d.id);
      assert.ok(['range', 'select', 'toggle', 'kernel3', 'point'].includes(d.type), `${t.id}.${d.id} type`);
      if (d.redrawOnly) assert.equal(t.kind, 'pair', `${t.id}.${d.id} redrawOnly is only used by pair techniques`);
      assert.deepEqual(sanitise(d, d.value), d.value, `${t.id}.${d.id} default survives sanitise`);
      if (d.type === 'range') assert.ok(d.min <= d.value && d.value <= d.max, `${t.id}.${d.id} default in range`);
    }
  }
  const order = techniques.map((t) => t.lecture);
  assert.deepEqual(order, order.slice().sort(), 'sorted by lecture');
  assert.equal(lectureGroups().length, 8);
});

test('registry: new 3A / 4A / 4B / 8A entries are in lecture order', () => {
  const ids = techniques.map((t) => t.id);
  const at = (id) => { const i = ids.indexOf(id); assert.ok(i >= 0, 'missing ' + id); return i; };
  assert.ok(at('kmeans') < at('region-grow') && at('region-grow') < at('connected-components'));
  assert.ok(at('connected-components') < at('box'));
  assert.ok(at('canny') < at('hough-lines') && at('hough-lines') < at('harris'));
  assert.ok(at('harris') < at('sift-keypoints') && at('sift-keypoints') < at('sift-matching') && at('sift-matching') < at('radial'));
  assert.equal(ids[ids.length - 1], 'icp');
  assert.equal(byId['region-grow'].params.find((d) => d.type === 'point').id, 'seed');
  assert.equal(byId['sift-keypoints'].kind, 'still');
  assert.equal(byId['sift-matching'].kind, 'pair');
  assert.ok(byId['sift-matching'].params.find((d) => d.id === 'ratio').redrawOnly);
  const g = lectureGroups().map((l) => `${l.id} ${l.name}`);
  for (const chip of ['3A Segmentation', '4A Edges', '4B Features', '8A Point clouds']) assert.ok(g.includes(chip), chip);
});

test('point params: sanitise, hash round trip', () => {
  const def = { id: 'seed', type: 'point', value: { x: 0.5, y: 0.5 } };
  assert.deepEqual(sanitise(def, '0.25,0.75'), { x: 0.25, y: 0.75 });
  assert.deepEqual(sanitise(def, { x: 2, y: -1 }), { x: 1, y: 0 });
  assert.deepEqual(sanitise(def, { x: 0.123456, y: 0.5 }), { x: 0.123, y: 0.5 });
  assert.deepEqual(sanitise(def, 'abc'), { x: 0.5, y: 0.5 });
  assert.deepEqual(sanitise(def, '0.1,x'), { x: 0.5, y: 0.5 });
  assert.notEqual(sanitise(def, 'junk'), def.value, 'the default is copied, not shared');
  const t = byId['region-grow'];
  const p = paramDefaults(t);
  assert.ok(!buildHash(t, p).includes('seed='), 'default seed left out');
  p.seed = { x: 0.2, y: 0.8 };
  const hash = buildHash(t, p);
  assert.ok(hash.includes('seed=0.2%2C0.8'), hash);
  assert.deepEqual(parseHash(hash, byId).params.seed, { x: 0.2, y: 0.8 });
  assert.equal(parseHash('#t=icp', byId).techId, 'icp', 'parseHash accepts it; main.js ignores kind page');
});

await atest('region-grow runStill uses the seed param', async () => {
  const img = makeTestImage(160, 120);
  const p = { ...paramDefaults(byId['region-grow']), seed: { x: 0.05, y: 0.05 } };
  const out = await byId['region-grow'].runStill(img, p, makeHelpers());
  assert.equal(out.image.width, 160);
  assert.match(out.text, /seed at \(8, 6\)/);
});

await atest('sift-keypoints returns overlayData that survives structured cloning', async () => {
  const img = makeTestImage(320, 240);
  const out = await byId['sift-keypoints'].runStill(img, paramDefaults(byId['sift-keypoints']), makeHelpers());
  assert.ok(out.overlayData && out.overlayData.keypoints.length > 0);
  const back = structuredClone(out.overlayData);
  assert.equal(back.keypoints.length, out.overlayData.keypoints.length);
  assert.match(out.text, /keypoints/);
});

// ---- slow-live ---------------------------------------------------------------------------
test('slow-live: rate cap, job size, sr page option', () => {
  assert.equal(capMs('auto'), 100); assert.equal(capMs('2'), 500); assert.equal(capMs('1'), 1000);
  assert.equal(capMs('0.5'), 2000); assert.equal(capMs('junk'), 100);
  assert.equal(jobMaxSize({}, false), 640); assert.equal(jobMaxSize({}, true), 640);
  assert.equal(jobMaxSize({ maxSize: 640, liveMaxSize: 320 }, true), 320);
  assert.equal(jobMaxSize({ maxSize: 640, liveMaxSize: 320 }, false), 640);
  assert.equal(jobMaxSize({ maxSize: 256, liveMaxSize: 320 }, true), 256);
  for (const t of techniques) if (t.liveMaxSize) assert.ok(t.kind === 'still' || t.kind === 'pair', t.id + ' liveMaxSize');
  for (const id of ['kmeans', 'sift-keypoints', 'hough-lines']) assert.ok(byId[id].liveMaxSize <= 480, id + ' heavy: small live size');
  assert.equal(parseHash('#t=canny&sr=0.5', byId).globals.sr, '0.5');
  assert.equal(parseHash('#t=canny&sr=7', byId).globals.sr, 'auto');
  assert.ok(buildHash(byId.canny, paramDefaults(byId.canny), { ...GLOBAL_DEFAULTS, sr: '1' }).includes('sr=1'));
  assert.ok(!buildHash(byId.canny, paramDefaults(byId.canny), GLOBAL_DEFAULTS).includes('sr='));
});

test('slow-live: rate record', () => {
  const r = newRate();
  assert.equal(rateLabel(r), '– Hz');
  noteResult(r, 'kmeans', 1000, 900, 320, 240);
  assert.equal(r.count, 1); assert.equal(r.ms, 100); assert.equal(rateLabel(r), '– Hz');
  noteResult(r, 'kmeans', 1500, 1400, 320, 240);
  assert.equal(r.hz, 2); assert.equal(rateLabel(r), '2.0 Hz');
  noteResult(r, 'kmeans', 2500, 2400, 320, 240);   // 1 Hz interval, smoothed
  assert.ok(Math.abs(r.hz - (0.7 * 2 + 0.3 * 1)) < 1e-9);
  noteResult(r, 'hough-lines', 3000, 2950, 480, 360);   // another technique starts again
  assert.equal(r.count, 1); assert.equal(r.hz, 0); assert.equal(r.width, 480);
});

await atest('slow-live: pair jobs reuse photo A features', async () => {
  let featureRuns = 0, pairRuns = 0;
  const t = {
    id: 'fake', runPair: async () => { pairRuns++; return { text: 'whole' }; },
    pairFeatures: async (im) => { featureRuns++; return { n: im.width }; },
    pairMatch: async (fA, fB) => ({ text: `${fA.n}-${fB.n}` }),
  };
  const cache = { key: null, features: null };
  const A = { width: 10 }, B = { width: 20 };
  let r = await runPairJob(t, { imageA: A, imageB: B, aKey: '1|{}', params: {} }, {}, cache);
  assert.equal(r.aComputed, true); assert.equal(r.res.text, '10-20'); assert.equal(featureRuns, 2);
  r = await runPairJob(t, { imageA: A, imageB: { width: 30 }, aKey: '1|{}', params: {} }, {}, cache);
  assert.equal(r.aComputed, false); assert.equal(r.res.text, '10-30'); assert.equal(featureRuns, 3);
  r = await runPairJob(t, { imageA: { width: 11 }, imageB: B, aKey: '2|{}', params: {} }, {}, cache);
  assert.equal(r.aComputed, true); assert.equal(r.res.text, '11-20');
  r = await runPairJob(t, { imageA: A, imageB: B, params: {} }, {}, cache);   // no key: always computed
  assert.equal(r.aComputed, true);
  r = await runPairJob({ id: 'old', runPair: t.runPair }, { imageA: A, imageB: B, aKey: 'x', params: {} }, {}, cache);
  assert.equal(r.res.text, 'whole'); assert.equal(pairRuns, 1);
  // the real SIFT entry: split form gives the same result as runPair
  const sm = byId['sift-matching'];
  const img = makeTestImage(320, 240), p = paramDefaults(sm);
  const whole = await sm.runPair(img, img, p, makeHelpers());
  const split = await runPairJob(sm, { imageA: img, imageB: img, aKey: 'k', params: p }, makeHelpers(), { key: null });
  assert.equal(split.res.text, whole.text);
  assert.match(sm.pairText(split.res.overlayData, 0.75, true), /^\d+ of \d+ matches · A \d+ · B \d+ keypoints$/);
});

// ---- test image ------------------------------------------------------------------------
test('test image is 640×480, opaque and deterministic', () => {
  const a = makeTestImage(), b = makeTestImage();
  assert.equal(a.width, 640); assert.equal(a.height, 480);
  assert.equal(a.data.length, 640 * 480 * 4);
  let sum = 0;
  for (let i = 0; i < a.data.length; i++) {
    if (a.data[i] !== b.data[i]) throw new Error('not deterministic at ' + i);
    sum = (sum * 31 + a.data[i]) >>> 0;
  }
  for (let i = 3; i < a.data.length; i += 4) assert.equal(a.data[i], 255);
  const h = histograms(a.data);
  assert.ok(h.grey[0] > 1000 && h.grey[255] > 1000, 'has black and white');
  console.log('  test image checksum', sum.toString(16));
});

console.log(`${passed} passed, ${failures.length} failed`);
for (const [n, e] of failures) console.log('FAIL', n, '\n ', e && e.message);
process.exit(failures.length ? 1 : 0);
