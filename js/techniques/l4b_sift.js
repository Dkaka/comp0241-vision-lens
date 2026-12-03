// Lecture 4B: SIFT keypoints and two-photo matching (CPU, js/cpu/sift.js).
//
// Worker-safe parts: runStill(), runPair() and everything in js/cpu/sift.js
// (no document/window). Main-thread parts: drawOverlay(), drawPair(), draw(),
// which take a CanvasRenderingContext2D (or OffscreenCanvasRenderingContext2D)
// and plain data only, so results can cross postMessage.

import { toGrey, downscaleImageData, buildPyramid, detect, describe, dogLevelToImageData,
         resizeNearest, match, DESC_LENGTH } from '../cpu/sift.js';

export const MAX_SIDE = 480;

const STAGE_COLOURS = ['rgba(160,160,160,0.75)', '#ff9f1c', '#2ec4b6']; // contrast-rejected, edge-rejected, passed
const KP_COLOUR = '#ffd60a';

// ------------------------------------------------------------ computation

function packKeypoints(kps) {
  const out = new Float32Array(kps.length * 4);
  kps.forEach((k, i) => { out[4 * i] = k.x; out[4 * i + 1] = k.y; out[4 * i + 2] = k.sigma; out[4 * i + 3] = k.angle; });
  return out;
}

function siftOpts(p) {
  return {
    contrastThreshold: +(p.contrastThreshold ?? 0.04),
    edgeThreshold: +(p.edgeThreshold ?? 10),
    octaves: +(p.octaves ?? 4),
    maxKeypoints: +(p.maxKeypoints ?? 500),
  };
}

/** Keypoints + descriptors for one photo (downscaled to <= MAX_SIDE), as transferable plain data. */
export function computeFeatures(imageData, p = {}) {
  const img = downscaleImageData(imageData, MAX_SIDE);
  const grey = toGrey(img);
  const opts = siftOpts(p);
  const pyr = buildPyramid(grey, { octaves: opts.octaves });
  const det = detect(pyr, opts);
  const descriptors = describe(pyr, det.keypoints);
  return { image: img, width: img.width, height: img.height, keypoints: packKeypoints(det.keypoints),
           descriptors, stats: det.stats };
}

// --------------------------------------------------- technique 1: keypoints

/**
 * p.view: 'kept' | 'extrema' | 'dog'. Returns { image?, overlayData, text }.
 * image (DoG view only) is the chosen DoG level resized to the working photo size.
 */
async function runKeypoints(imageData, p) {
  const img = downscaleImageData(imageData, MAX_SIDE);
  const grey = toGrey(img);
  const opts = siftOpts(p);
  const pyr = buildPyramid(grey, { octaves: opts.octaves });
  const det = detect(pyr, opts);
  const view = p.view ?? 'kept';
  const s = det.stats;
  const overlayData = { view, srcWidth: img.width, srcHeight: img.height,
                        keypoints: packKeypoints(det.keypoints), extrema: det.extremaPoints };
  let image;
  let text = `${s.extrema} extrema → ${s.afterContrast} after the contrast test → ${s.afterEdge} after the edge test` +
             ` → ${s.kept} keypoints` + (s.afterEdge > s.locations ? ` (strongest ${s.locations} locations kept)` : '') +
             `. ${pyr.numOctaves} octaves × ${pyr.S} scales.`;
  if (view === 'dog') {
    const o = Math.min(Math.max(0, +(p.dogOctave ?? 0)), pyr.numOctaves - 1);
    const lv = Math.min(Math.max(0, +(p.dogScale ?? 1)), pyr.S + 1);
    const level = pyr.octaves[o].dogs[lv];
    image = resizeNearest(dogLevelToImageData(level), img.width, img.height);
    overlayData.dogOctave = o; overlayData.dogScale = lv;
    text = `DoG octave ${o}, level ${lv}: ${level.width}×${level.height} px, σ ≈ ${level.sigma.toFixed(1)} px ` +
           `(mid-grey = 0). ` + text;
  }
  return { image, overlayData, text };
}

function strokeKeypoint(ctx, x, y, r, angle, colour, lw) {
  ctx.strokeStyle = 'rgba(0,0,0,0.55)'; ctx.lineWidth = lw + 1.5;
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.moveTo(x, y); ctx.lineTo(x + r * Math.cos(angle), y + r * Math.sin(angle)); ctx.stroke();
  ctx.strokeStyle = colour; ctx.lineWidth = lw;
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.moveTo(x, y); ctx.lineTo(x + r * Math.cos(angle), y + r * Math.sin(angle)); ctx.stroke();
}

/**
 * Draw the keypoint overlay for the SIFT keypoints technique on a canvas of
 * size w x h showing the whole photo (or the DoG image) stretched to w x h.
 */
export function drawOverlay(ctx, w, h, data, p = {}) {
  if (!data) return;
  const sx = w / data.srcWidth, sy = h / data.srcHeight, sc = Math.min(sx, sy);
  const lw = Math.max(1, 1.2 * Math.min(2, sc));
  ctx.save();
  if (data.view === 'kept') {
    const k = data.keypoints;
    for (let i = 0; i < k.length; i += 4) {
      strokeKeypoint(ctx, k[i] * sx, k[i + 1] * sy, Math.max(2, 2 * k[i + 2] * sc), k[i + 3], KP_COLOUR, lw);
    }
  } else {
    const e = data.extrema;
    for (let i = 0; i < e.length; i += 6) {
      if (data.view === 'dog' && (e[i + 4] !== data.dogOctave || e[i + 5] !== data.dogScale)) continue;
      const r = Math.max(1.5, (data.view === 'dog' ? 2 : 1) * e[i + 2] * sc);
      ctx.strokeStyle = STAGE_COLOURS[e[i + 3]]; ctx.lineWidth = lw;
      ctx.beginPath(); ctx.arc(e[i] * sx, e[i + 1] * sy, r, 0, Math.PI * 2); ctx.stroke();
    }
    // legend
    const labels = ['low contrast', 'edge', 'kept'];
    const fs = Math.round(Math.max(11, Math.min(16, w / 40)));
    ctx.font = `${fs}px system-ui, sans-serif`; ctx.textBaseline = 'middle';
    let y = fs;
    for (let s = 0; s < 3; s++) {
      ctx.fillStyle = 'rgba(0,0,0,0.6)'; ctx.fillRect(4, y - fs * 0.7, ctx.measureText(labels[s]).width + fs * 1.8, fs * 1.4);
      ctx.strokeStyle = STAGE_COLOURS[s]; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(4 + fs * 0.7, y, fs * 0.35, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = '#fff'; ctx.fillText(labels[s], 4 + fs * 1.4, y);
      y += fs * 1.5;
    }
  }
  ctx.restore();
}

// ----------------------------------------------------- technique 2: pairs

/** Worker-safe: features for both photos plus nearest/second-nearest candidates. */
export function runPair(imageA, imageB, p = {}) {
  const A = computeFeatures(imageA, p), B = computeFeatures(imageB, p);
  const overlayData = pairData(A, B);
  return { overlayData, text: pairText(overlayData, +(p.ratio ?? 0.75)) };
}

/** Pack two feature sets and their match candidates for drawPair() / pairText(). */
export function pairData(A, B) {
  const { candidates } = match(A.descriptors, B.descriptors, { ratio: 1 });
  const cand = new Float32Array(candidates.length * 5);
  candidates.forEach((c, i) => { cand.set([c.a, c.b, c.b2, c.d1, c.d2], 5 * i); });
  return {
    A: { image: A.image, width: A.width, height: A.height, keypoints: A.keypoints, stats: A.stats },
    B: { image: B.image, width: B.width, height: B.height, keypoints: B.keypoints, stats: B.stats },
    candidates: cand,
  };
}

/** Indices [a0, b0, a1, b1, ...] of candidates passing d1 < ratio * d2. */
export function ratioMatches(data, ratio) {
  const c = data.candidates, out = [];
  for (let i = 0; i < c.length; i += 5) {
    const d2 = c[i + 4];
    const r = d2 > 0 && isFinite(d2) ? c[i + 3] / d2 : (c[i + 2] < 0 ? 0 : 1);
    if (r < ratio) out.push(c[i], c[i + 1]);
  }
  return out;
}

/** Status line; `short` gives a compact form (used while photo B is live). */
export function pairText(data, ratio, short = false) {
  if (!data) return '';
  const nA = data.A.keypoints.length / 4, nB = data.B.keypoints.length / 4;
  const nC = data.candidates.length / 5, nM = ratioMatches(data, ratio).length / 2;
  if (short) return `${nM} of ${nC} matches · A ${nA} · B ${nB} keypoints`;
  return `A: ${nA} keypoints, B: ${nB} keypoints. Nearest-neighbour matches before the ratio test: ${nC}; ` +
         `after the ratio test (${ratio.toFixed(2)}): ${nM}.`;
}

/** Side by side or stacked, whichever shows the photos larger in a w x h canvas. */
export function pairLayout(w, h, A, B, gap = 6) {
  const side = Math.min((w - gap) / (A.width + B.width), h / Math.max(A.height, B.height));
  const stack = Math.min(w / Math.max(A.width, B.width), (h - gap) / (A.height + B.height));
  if (side >= stack) {
    const s = side, tw = (A.width + B.width) * s + gap, x0 = (w - tw) / 2;
    return { s, stacked: false,
      a: { x: x0, y: (h - A.height * s) / 2 }, b: { x: x0 + A.width * s + gap, y: (h - B.height * s) / 2 } };
  }
  const s = stack, th = (A.height + B.height) * s + gap, y0 = (h - th) / 2;
  return { s, stacked: true,
    a: { x: (w - A.width * s) / 2, y: y0 }, b: { x: (w - B.width * s) / 2, y: y0 + A.height * s + gap } };
}

const bitmapCache = new WeakMap();
function imageSource(img) {
  let c = bitmapCache.get(img);
  if (c) return c;
  if (typeof OffscreenCanvas !== 'undefined') c = new OffscreenCanvas(img.width, img.height);
  else { c = document.createElement('canvas'); c.width = img.width; c.height = img.height; }
  c.getContext('2d').putImageData(img, 0, 0);
  bitmapCache.set(img, c);
  return c;
}

/**
 * Main thread: draw both photos and the ratio-test matches into a w x h canvas.
 * p.ratio is applied here, so changing it only needs a redraw.
 */
export function drawPair(ctx, w, h, data, p = {}) {
  if (!data) return;
  const ratio = +(p.ratio ?? 0.75);
  const L = pairLayout(w, h, data.A, data.B);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(imageSource(data.A.image), L.a.x, L.a.y, data.A.width * L.s, data.A.height * L.s);
  ctx.drawImage(imageSource(data.B.image), L.b.x, L.b.y, data.B.width * L.s, data.B.height * L.s);
  const kA = data.A.keypoints, kB = data.B.keypoints;
  const lw = Math.max(1, Math.min(2, L.s * 1.2));
  // all keypoints, faint
  ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(255,214,10,0.45)';
  ctx.beginPath();
  for (const [k, o] of [[kA, L.a], [kB, L.b]]) {
    for (let i = 0; i < k.length; i += 4) {
      const x = o.x + k[i] * L.s, y = o.y + k[i + 1] * L.s, r = Math.max(1.5, 2 * k[i + 2] * L.s);
      ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, Math.PI * 2);
    }
  }
  ctx.stroke();
  // matches
  const m = ratioMatches(data, ratio);
  for (let j = 0; j < m.length; j += 2) {
    const ia = 4 * m[j], ib = 4 * m[j + 1];
    const xa = L.a.x + kA[ia] * L.s, ya = L.a.y + kA[ia + 1] * L.s;
    const xb = L.b.x + kB[ib] * L.s, yb = L.b.y + kB[ib + 1] * L.s;
    ctx.strokeStyle = `hsl(${(j * 37) % 360} 90% 60%)`; ctx.lineWidth = lw;
    ctx.beginPath(); ctx.moveTo(xa, ya); ctx.lineTo(xb, yb); ctx.stroke();
    ctx.beginPath(); ctx.arc(xa, ya, 2.5, 0, Math.PI * 2); ctx.arc(xb, yb, 2.5, 0, Math.PI * 2); ctx.stroke();
  }
  ctx.restore();
}

// Small stateful API for the two-photo flow (main thread or worker).
const pair = { A: null, B: null, fA: null, fB: null, data: null, params: {} };

export function setPhotoA(imageData) { pair.A = imageData; pair.fA = null; pair.data = null; }
export function setPhotoB(imageData) { pair.B = imageData; pair.fB = null; pair.data = null; }
export function hasPhotos() { return { A: !!pair.A, B: !!pair.B }; }
/** Change SIFT params (contrastThreshold, edgeThreshold, octaves, maxKeypoints); forces recompute. */
export function setParams(p) { pair.params = { ...p }; pair.fA = pair.fB = null; pair.data = null; }
/** Compute (or reuse) features and candidates; returns the overlay data, or null if a photo is missing. */
export function compute() {
  if (!pair.A || !pair.B) return null;
  if (!pair.fA) pair.fA = computeFeatures(pair.A, pair.params);
  if (!pair.fB) pair.fB = computeFeatures(pair.B, pair.params);
  if (!pair.data) pair.data = pairData(pair.fA, pair.fB);
  return pair.data;
}
export function draw(ctx, w, h, ratio = 0.75) { drawPair(ctx, w, h, pair.data, { ratio }); }
export function text(ratio = 0.75) { return pairText(pair.data, ratio); }

// ------------------------------------------------------------ descriptors

const COMMON = [
  { id: 'contrastThreshold', label: 'Contrast threshold', type: 'range', min: 0.005, max: 0.1, step: 0.005, value: 0.04 },
  { id: 'edgeThreshold', label: 'Edge threshold r', type: 'range', min: 2, max: 20, step: 1, value: 10 },
  { id: 'octaves', label: 'Octaves', type: 'range', min: 1, max: 5, step: 1, value: 4 },
  { id: 'maxKeypoints', label: 'Max keypoints', type: 'range', min: 50, max: 1000, step: 50, value: 500 },
];

export const techniques = [
  {
    id: 'sift-keypoints', lecture: '4B', group: 'Features', title: 'SIFT keypoints',
    blurb: 'Keypoints are extrema of the difference of Gaussians across position and scale, ' +
           'kept only if they have enough contrast and are not on an edge. ' +
           'A circle’s radius follows the keypoint scale σ and its tick the dominant gradient orientation.',
    kind: 'still',
    liveMaxSize: 320,
    params: [
      { id: 'view', label: 'Show', type: 'select', value: 'kept', options: [
        { value: 'kept', label: 'Kept keypoints' },
        { value: 'extrema', label: 'All extrema' },
        { value: 'dog', label: 'DoG pyramid level' },
      ] },
      ...COMMON,
      { id: 'dogOctave', label: 'DoG octave', type: 'range', min: 0, max: 4, step: 1, value: 0 },
      { id: 'dogScale', label: 'DoG level', type: 'range', min: 0, max: 4, step: 1, value: 1 },
    ],
    runStill: (imageData, p, helpers) => runKeypoints(imageData, p),
    drawOverlay,
  },
  {
    id: 'sift-matching', lecture: '4B', group: 'Features', title: 'SIFT matching',
    blurb: 'Every keypoint in photo A is compared with every 128-number descriptor in photo B. ' +
           'Lowe’s ratio test keeps a match only when the nearest descriptor is clearly closer than the second nearest.',
    kind: 'pair',
    photos: ['A', 'B'],
    params: [
      { id: 'ratio', label: 'Ratio test', type: 'range', min: 0.5, max: 1, step: 0.01, value: 0.75, redrawOnly: true },
      ...COMMON,
    ],
    // Worker-safe; result.overlayData goes to drawPair on the main thread.
    runPair: async (imageA, imageB, p, helpers) => runPair(imageA, imageB, p),
    // Split form of runPair, so the shell can keep photo A's features while photo B is live.
    pairFeatures: (image, p) => computeFeatures(image, p),
    pairMatch: (fA, fB, p) => { const overlayData = pairData(fA, fB); return { overlayData, text: pairText(overlayData, +(p.ratio ?? 0.75)) }; },
    drawPair,
    pairText,
  },
];

export { DESC_LENGTH };
