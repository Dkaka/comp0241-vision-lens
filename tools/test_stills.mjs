// Node tests for the 3A/4A CPU stills: node tools/test_stills.mjs
import { regionGrow, connectedComponents, thresholdToMask, labelsToImageData } from '../js/cpu/region.js';
import { sobelEdges, houghLines, accumulatorToImageData, lineEndpoints } from '../js/cpu/hough.js';
import { techniques as t3a } from '../js/techniques/l3a_region.js';
import { techniques as t4a } from '../js/techniques/l4a_hough.js';

let fails = 0;
function check(name, ok, info = '') {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${info ? '  ' + info : ''}`);
  if (!ok) fails++;
}
function img(w, h, f) { // f(x, y) -> grey or [r, g, b]
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = f(x, y), j = (y * w + x) * 4;
    const [r, g, b] = Array.isArray(v) ? v : [v, v, v];
    data[j] = r; data[j + 1] = g; data[j + 2] = b; data[j + 3] = 255;
  }
  return { width: w, height: h, data };
}
function time(fn, reps = 5) {
  fn();
  const t0 = performance.now();
  for (let i = 0; i < reps; i++) fn();
  return (performance.now() - t0) / reps;
}
// Deterministic noise.
let seed = 12345;
const rand = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);

// 1. Region growing on a two-tone image with a known area.
{
  const I = img(200, 150, (x, y) => (x >= 50 && x < 110 && y >= 40 && y < 80) ? 200 : 40);
  for (const mode of ['seed', 'mean']) for (const feature of ['grey', 'rgb']) {
    const r = regionGrow(I, { seedX: 70, seedY: 60, threshold: 50, mode, feature });
    check(`regionGrow ${mode}/${feature} rectangle area 2400`, r.count === 2400, `got ${r.count}`);
  }
  const bg = regionGrow(I, { seedX: 0, seedY: 0, threshold: 50 });
  check('regionGrow background area 30000-2400', bg.count === 27600, `got ${bg.count}`);
  // Noisy rectangle: seed mode and mean mode both stay inside.
  const N = img(200, 150, (x, y) => ((x >= 50 && x < 110 && y >= 40 && y < 80) ? 200 : 40) + Math.round((rand() - 0.5) * 30));
  const rn = regionGrow(N, { seedX: 70, seedY: 60, threshold: 50, mode: 'mean' });
  check('regionGrow mean mode on noisy rectangle', rn.count === 2400, `got ${rn.count}`);
  // Ramp: seed mode stops at |v - seed| <= T, mean mode drifts further.
  const R = img(256, 4, (x) => x);
  const rs = regionGrow(R, { seedX: 0, seedY: 0, threshold: 20, mode: 'seed' });
  const rm = regionGrow(R, { seedX: 0, seedY: 0, threshold: 20, mode: 'mean' });
  check('ramp seed mode covers x = 0..20', rs.count === 21 * 4, `got ${rs.count}`);
  check('ramp mean mode grows past seed mode', rm.count > rs.count, `seed ${rs.count}, mean ${rm.count}`);
}

// 2. 4- vs 8-connectivity on a diagonal-touching pattern.
{
  const I = img(20, 20, (x, y) => (x === y ? 255 : 0)); // 20 pixels touching only at corners
  const r4 = regionGrow(I, { seedX: 0, seedY: 0, threshold: 10, connectivity: 4 });
  const r8 = regionGrow(I, { seedX: 0, seedY: 0, threshold: 10, connectivity: 8 });
  check('diagonal: 4-connected region is 1 pixel', r4.count === 1, `got ${r4.count}`);
  check('diagonal: 8-connected region is 20 pixels', r8.count === 20, `got ${r8.count}`);
  const m = thresholdToMask(I, 128);
  const c4 = connectedComponents(m, 20, 20, 4), c8 = connectedComponents(m, 20, 20, 8);
  check('diagonal: 20 components with 4-connectivity', c4.count === 20, `got ${c4.count}`);
  check('diagonal: 1 component with 8-connectivity', c8.count === 1, `got ${c8.count}`);
}

// 3. Connected components count on a known pattern.
{
  // 3x3 grid of 10x10 squares with gaps, plus two blobs touching diagonally, plus a ring.
  const inSq = (x, y) => { const gx = x % 20, gy = y % 20; return x < 60 && y < 60 && gx >= 5 && gx < 15 && gy >= 5 && gy < 15; };
  const diag = (x, y) => (x >= 70 && x < 75 && y >= 5 && y < 10) || (x >= 75 && x < 80 && y >= 10 && y < 15);
  const ringP = (x, y) => { const d = Math.hypot(x - 90, y - 45); return d >= 8 && d < 11; };
  const I = img(110, 70, (x, y) => (inSq(x, y) || diag(x, y) || ringP(x, y)) ? 255 : 0);
  const m = thresholdToMask(I, 128);
  const c8 = connectedComponents(m, 110, 70, 8), c4 = connectedComponents(m, 110, 70, 4);
  check('pattern: 11 components (8-conn)', c8.count === 11, `got ${c8.count}`);
  check('pattern: 12 components (4-conn)', c4.count === 12, `got ${c4.count}`);
  check('pattern: each square has 100 px', c8.sizes.slice(1, 4).every((s) => s === 100), `sizes ${c8.sizes.slice(1, 4)}`);
  const L = labelsToImageData(c8.labels, c8.count, 110, 70);
  const cols = new Set();
  for (let i = 0; i < 110 * 70; i++) if (c8.labels[i]) cols.add(L.data[i * 4] << 16 | L.data[i * 4 + 1] << 8 | L.data[i * 4 + 2]);
  check('palette gives distinct colours', cols.size === c8.count, `${cols.size} colours`);
}

// 4. Hough on three lines of known (d, theta).
const truth = [{ d: 250, t: 10 }, { d: 300, t: 80 }, { d: 100, t: 135 }];
function matchLines(found, tol) {
  return truth.map((L) => {
    let best = null, bd = Infinity;
    for (const F of found) {
      let dT = Math.abs(F.thetaDeg - L.t), dR = Math.abs(F.rho - L.d);
      if (dT > 90) { dT = 180 - dT; dR = Math.abs(F.rho + L.d); }
      const s = dT / tol.theta + dR / tol.rho;
      if (s < bd) { bd = s; best = { dT, dR, F }; }
    }
    return best;
  });
}
{
  const W = 640, H = 480;
  // 4a. Transform only: 1-px edge lines drawn from the equation.
  const edges = new Uint8Array(W * H);
  for (const L of truth) {
    const c = Math.cos(L.t * Math.PI / 180), s = Math.sin(L.t * Math.PI / 180);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (Math.abs(x * c + y * s - L.d) < 0.5) edges[y * W + x] = 255;
  }
  const hr = houghLines(edges, W, H, { threshold: 100, maxLines: 10 });
  const m = matchLines(hr.lines, { rho: 1, theta: 1 });
  check('hough (edge map): exactly 3 lines', hr.lines.length === 3, `got ${hr.lines.length}`);
  m.forEach((b, i) => check(`hough (edge map) line ${i + 1} within 1 bin`, b && b.dR <= 1 && b.dT <= 1,
    b ? `d ${b.F.rho.toFixed(1)} θ ${b.F.thetaDeg}° votes ${b.F.votes}` : 'none'));
  // Coarser bins.
  const hc = houghLines(edges, W, H, { rhoStep: 5, thetaStepDeg: 5, threshold: 100, maxLines: 10 });
  const mc = matchLines(hc.lines, { rho: 5, theta: 5 });
  mc.forEach((b, i) => check(`hough 5px/5° bins line ${i + 1} within 1 bin`, b && b.dR <= 5 && b.dT <= 5,
    b ? `d ${b.F.rho.toFixed(1)} θ ${b.F.thetaDeg}°` : 'none'));

  // 4b. Full pipeline: step edges along each line (sum of half-planes) + mild noise -> Canny -> Hough.
  const I = img(W, H, (x, y) => {
    let v = 30;
    truth.forEach((L, k) => {
      const c = Math.cos(L.t * Math.PI / 180), s = Math.sin(L.t * Math.PI / 180);
      if (x * c + y * s > L.d) v += [70, 60, 50][k];
    });
    return Math.max(0, Math.min(255, v + Math.round((rand() - 0.5) * 10)));
  });
  const e = sobelEdges(I, { sigma: 1, low: 50, high: 150 });
  const hp = houghLines(e.edges, W, H, { threshold: 110, maxLines: 50 });
  const mp = matchLines(hp.lines, { rho: 1, theta: 1 });
  check('hough (Canny pipeline): 3 lines', hp.lines.length === 3, `got ${hp.lines.length}: ` +
    hp.lines.map((L) => `(${L.rho.toFixed(0)}, ${L.thetaDeg}°, ${L.votes})`).join(' '));
  mp.forEach((b, i) => check(`hough (Canny) line ${i + 1} within 1 bin (d ±1 px, θ ±1°)`, b && b.dR <= 1 && b.dT <= 1,
    b ? `d ${b.F.rho.toFixed(1)} θ ${b.F.thetaDeg}°` : 'none'));

  // lineEndpoints on the three lines: both ends on the border and on the line.
  for (const L of truth) {
    const th = L.t * Math.PI / 180, s = lineEndpoints(L.d, th, W, H);
    const on = (x, y) => Math.abs(x * Math.cos(th) + y * Math.sin(th) - L.d) < 1e-6;
    const border = (x, y) => Math.min(x, y, W - 1 - x, H - 1 - y) < 1e-6;
    check(`lineEndpoints (${L.d}, ${L.t}°)`, s && on(s.x1, s.y1) && on(s.x2, s.y2) && border(s.x1, s.y1) && border(s.x2, s.y2),
      s ? `(${s.x1.toFixed(1)}, ${s.y1.toFixed(1)}) to (${s.x2.toFixed(1)}, ${s.y2.toFixed(1)})` : 'null');
  }
  check('lineEndpoints off-image returns null', lineEndpoints(-50, 0, W, H) === null);
  const A = accumulatorToImageData(hp.accumulator, hp.nRho, hp.nTheta, W, H);
  check('accumulator image size', A.width === W && A.height === H && A.data.length === W * H * 4);

  // 5. Timing at 640x480 on a busier image (noise + the lines).
  const busy = img(W, H, (x, y) => {
    let v = 30 + ((x >> 5) + (y >> 5)) % 2 * 40;
    truth.forEach((L, k) => {
      const c = Math.cos(L.t * Math.PI / 180), s = Math.sin(L.t * Math.PI / 180);
      if (x * c + y * s > L.d) v += [70, 60, 50][k];
    });
    return Math.max(0, Math.min(255, v + Math.round((rand() - 0.5) * 20)));
  });
  const eb = sobelEdges(busy, {});
  let ne = 0; for (const v of eb.edges) if (v) ne++;
  console.log(`\nTiming at 640x480 (mean of 5 runs, Node ${process.version}):`);
  console.log(`  sobelEdges (Canny, sigma 1)          ${time(() => sobelEdges(busy, {})).toFixed(1)} ms  (${ne} edge px)`);
  console.log(`  houghLines 1 px / 1°                 ${time(() => houghLines(eb.edges, W, H, {})).toFixed(1)} ms`);
  console.log(`  houghLines 5 px / 5°                 ${time(() => houghLines(eb.edges, W, H, { rhoStep: 5, thetaStepDeg: 5 })).toFixed(1)} ms`);
  console.log(`  regionGrow seed/grey, 8-conn         ${time(() => regionGrow(busy, { seedX: 5, seedY: 5, threshold: 60, connectivity: 8 })).toFixed(1)} ms`);
  console.log(`  regionGrow mean/rgb, 8-conn          ${time(() => regionGrow(busy, { seedX: 5, seedY: 5, threshold: 60, connectivity: 8, mode: 'mean', feature: 'rgb' })).toFixed(1)} ms`);
  const bm = thresholdToMask(busy, 100);
  console.log(`  connectedComponents 8-conn           ${time(() => connectedComponents(bm, W, H, 8)).toFixed(1)} ms`);
  for (const T of [...t3a, ...t4a]) {
    const views = T.id === 'hough-lines' ? ['lines', 'edges', 'accumulator'] : [null];
    for (const v of views) {
      const p = Object.fromEntries(T.params.map((q) => [q.id, q.value]));
      if (v) p.view = v;
      if (T.id === 'region-grow') { p.seedX = 0.1; p.seedY = 0.1; }
      let res;
      const ms = time(() => { T.runStill(busy, p).then((r) => { res = r; }); }, 3);
      await T.runStill(busy, p).then((r) => { res = r; });
      const ok = res.image && res.image.width === W && res.image.height === H && res.image.data.length === W * H * 4 && typeof res.text === 'string';
      check(`technique ${T.id}${v ? ' [' + v + ']' : ''} runStill`, ok, `${ms.toFixed(1)} ms; "${res.text}"`);
    }
  }
}

console.log(fails ? `\n${fails} FAILED` : '\nAll tests passed');
process.exit(fails ? 1 : 0);
