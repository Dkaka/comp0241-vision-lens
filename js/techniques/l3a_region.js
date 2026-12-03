// Lecture 3A, Segmentation: region growing and connected components (CPU stills).
// runStill runs in a module worker: no document/window here. Results are finished
// ImageData, so no drawOverlay is needed.

import { regionGrow, thresholdToMask, connectedComponents, labelsToImageData, makeImageData } from '../cpu/region.js';

const ACCENT = [227, 6, 19]; // #e30613

function seedFrom(p, w, h) {
  // The shell passes the tap as p.seedX, p.seedY in 0-1 image coordinates; the point
  // param's own value {x, y} is the fallback.
  const sx = p.seedX ?? p.seed?.x ?? 0.5;
  const sy = p.seedY ?? p.seed?.y ?? 0.5;
  return [Math.round(sx * (w - 1)), Math.round(sy * (h - 1))];
}

export const techniques = [
  {
    id: 'region-grow',
    lecture: '3A',
    group: 'Segmentation',
    title: 'Region growing',
    blurb: 'Starting from a seed pixel, neighbours join the region while they stay close to the seed value, |I(q) &minus; I(s)| &le; T, or, in mean mode, close to the running mean of the region, |I(q) &minus; &mu;<sub>R</sub>| &le; T.',
    kind: 'still',
    liveMaxSize: 480,
    params: [
      { id: 'seed', label: 'Seed (tap the image)', type: 'point', value: { x: 0.5, y: 0.5 } },
      { id: 'threshold', label: 'Threshold T', type: 'range', min: 1, max: 150, step: 1, value: 50 },
      { id: 'connectivity', label: 'Connectivity', type: 'select', value: '4',
        options: [{ value: '4', label: '4-connected' }, { value: '8', label: '8-connected' }] },
      { id: 'mode', label: 'Compare with', type: 'select', value: 'seed',
        options: [{ value: 'seed', label: 'Seed value' }, { value: 'mean', label: 'Region mean' }] },
      { id: 'feature', label: 'Feature', type: 'select', value: 'grey',
        options: [{ value: 'grey', label: 'Grey level' }, { value: 'rgb', label: 'RGB distance' }] },
    ],
    async runStill(img, p) {
      const { width: w, height: h, data } = img;
      const [sx, sy] = seedFrom(p, w, h);
      const res = regionGrow(img, {
        seedX: sx, seedY: sy,
        threshold: +(p.threshold ?? 50),
        connectivity: +(p.connectivity ?? 4),
        mode: p.mode ?? 'seed',
        feature: p.feature ?? 'grey',
      });
      const m = res.mask;
      const out = new Uint8ClampedArray(data);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          if (!m[i]) continue;
          const j = i * 4;
          const edge = x === 0 || y === 0 || x === w - 1 || y === h - 1 ||
            !m[i - 1] || !m[i + 1] || !m[i - w] || !m[i + w];
          const a = edge ? 1 : 0.5; // solid outline, 50% tint inside
          out[j] = out[j] * (1 - a) + ACCENT[0] * a;
          out[j + 1] = out[j + 1] * (1 - a) + ACCENT[1] * a;
          out[j + 2] = out[j + 2] * (1 - a) + ACCENT[2] * a;
        }
      }
      // Seed marker: white cross with a dark border so it shows on any background.
      const arm = Math.max(4, Math.round(Math.max(w, h) / 80));
      const put = (x, y, c) => {
        if (x < 0 || y < 0 || x >= w || y >= h) return;
        const j = (y * w + x) * 4; out[j] = c; out[j + 1] = c; out[j + 2] = c;
      };
      for (let pass = 0; pass < 2; pass++) {
        const c = pass ? 255 : 0, thick = pass ? 0 : 1;
        for (let k = -arm - thick; k <= arm + thick; k++) {
          for (let t = -thick; t <= thick; t++) { put(sx + k, sy + t, c); put(sx + t, sy + k, c); }
        }
      }
      const pct = (100 * res.count / (w * h)).toFixed(1);
      const mean = Array.isArray(res.meanValue)
        ? `mean RGB (${res.meanValue.map((v) => Math.round(v)).join(', ')})`
        : `mean grey ${res.meanValue.toFixed(1)}`;
      return {
        image: makeImageData(out, w, h),
        text: `Region: ${res.count.toLocaleString('en-GB')} pixels (${pct}% of the image), seed at (${sx}, ${sy}), ${mean}.`,
      };
    },
  },
  {
    id: 'connected-components',
    lecture: '3A',
    group: 'Segmentation',
    title: 'Connected components',
    blurb: 'Threshold the grey image at T, then give every connected group of foreground pixels its own label and colour. With 4-connectivity only edge neighbours link; with 8-connectivity diagonal neighbours link too.',
    kind: 'still',
    liveMaxSize: 480,
    params: [
      { id: 'T', label: 'Threshold T', type: 'range', min: 0, max: 255, step: 1, value: 128 },
      { id: 'invert', label: 'Dark objects (grey ≤ T)', type: 'toggle', value: false },
      { id: 'connectivity', label: 'Connectivity', type: 'select', value: '8',
        options: [{ value: '4', label: '4-connected' }, { value: '8', label: '8-connected' }] },
      { id: 'minSize', label: 'Ignore smaller than', type: 'range', min: 1, max: 500, step: 1, value: 1, unit: 'px' },
    ],
    async runStill(img, p) {
      const { width: w, height: h } = img;
      const mask = thresholdToMask(img, +(p.T ?? 128), !!p.invert);
      let { labels, count, sizes } = connectedComponents(mask, w, h, +(p.connectivity ?? 8));
      const minSize = +(p.minSize ?? 1);
      let kept = count;
      if (minSize > 1) {
        // Relabel compactly, dropping small components to background.
        const map = new Int32Array(count + 1);
        kept = 0;
        for (let k = 1; k <= count; k++) map[k] = sizes[k] >= minSize ? ++kept : 0;
        for (let i = 0; i < labels.length; i++) labels[i] = map[labels[i]];
      }
      const total = count;
      let largest = 0;
      for (let k = 1; k <= count; k++) if (sizes[k] >= minSize && sizes[k] > largest) largest = sizes[k];
      const extra = minSize > 1 ? ` (${total} before dropping those under ${minSize} px)` : '';
      return {
        image: labelsToImageData(labels, kept, w, h),
        text: `${kept} component${kept === 1 ? '' : 's'}${extra}; largest ${largest.toLocaleString('en-GB')} px.`,
      };
    },
  },
];
