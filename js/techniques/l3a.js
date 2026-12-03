// 3A Segmentation: k-means colour clustering (a CPU "still" technique, runs in js/worker.js).

const PALETTE = [
  [227, 6, 19], [0, 0, 0], [255, 255, 255], [120, 120, 120],
  [0, 92, 175], [242, 169, 0], [0, 140, 70], [140, 60, 150],
];

/**
 * k-means on an RGBA image. feature: 'grey' (1-D luma) or 'rgb' (3-D).
 * Deterministic initialisation: centre i starts at the mean feature of the pixels whose grey
 * level sits at quantile (i + 0.5) / k of the grey histogram.
 * Returns {labels: Uint8Array, centres: number[][] (feature space), colours: number[][] (mean RGB),
 *          sizes: number[], iterations, converged}.
 */
export function kmeans(img, { k = 4, feature = 'rgb', maxIter = 20, onIter } = {}) {
  const { width, height, data } = img;
  const n = width * height;
  const dim = feature === 'grey' ? 1 : 3;
  const f = new Float32Array(n * dim);
  const lum = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const r = data[4 * i], g = data[4 * i + 1], b = data[4 * i + 2];
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    lum[i] = Math.round(y);
    if (dim === 1) f[i] = y; else { f[3 * i] = r; f[3 * i + 1] = g; f[3 * i + 2] = b; }
  }
  // initial centres from grey-level quantiles
  const hist = new Uint32Array(256);
  for (let i = 0; i < n; i++) hist[lum[i]]++;
  const targetLevel = [];
  for (let c = 0; c < k; c++) {
    const want = ((c + 0.5) / k) * n;
    let s = 0, lv = 0;
    for (; lv < 255; lv++) { s += hist[lv]; if (s >= want) break; }
    targetLevel.push(lv);
  }
  const centres = [];
  for (let c = 0; c < k; c++) {
    const acc = new Float64Array(dim);
    let cnt = 0;
    for (let i = 0; i < n; i++) {
      if (lum[i] !== targetLevel[c]) continue;
      for (let d = 0; d < dim; d++) acc[d] += f[dim * i + d];
      cnt++;
    }
    centres.push(Array.from(acc, (v) => (cnt ? v / cnt : targetLevel[c])));
  }
  const labels = new Uint8Array(n);
  labels.fill(255);
  let it = 0, converged = false;
  const sums = new Float64Array(k * dim), counts = new Uint32Array(k);
  for (; it < maxIter; it++) {
    let changed = 0;
    sums.fill(0); counts.fill(0);
    for (let i = 0; i < n; i++) {
      let best = 0, bd = Infinity;
      for (let c = 0; c < k; c++) {
        let d2 = 0;
        for (let d = 0; d < dim; d++) { const t = f[dim * i + d] - centres[c][d]; d2 += t * t; }
        if (d2 < bd) { bd = d2; best = c; }
      }
      if (labels[i] !== best) { labels[i] = best; changed++; }
      counts[best]++;
      for (let d = 0; d < dim; d++) sums[best * dim + d] += f[dim * i + d];
    }
    for (let c = 0; c < k; c++) {
      if (counts[c] === 0) continue; // empty cluster keeps its centre
      for (let d = 0; d < dim; d++) centres[c][d] = sums[c * dim + d] / counts[c];
    }
    if (onIter) onIter(it + 1);
    if (changed === 0) { converged = true; it++; break; }
  }
  // mean RGB colour of each cluster
  const col = new Float64Array(k * 3);
  for (let i = 0; i < n; i++) {
    const c = labels[i];
    col[3 * c] += data[4 * i]; col[3 * c + 1] += data[4 * i + 1]; col[3 * c + 2] += data[4 * i + 2];
  }
  const colours = [];
  for (let c = 0; c < k; c++) {
    const m = counts[c] || 1;
    colours.push([col[3 * c] / m, col[3 * c + 1] / m, col[3 * c + 2] / m].map(Math.round));
  }
  return { labels, centres, colours, sizes: Array.from(counts), iterations: it, converged };
}

export const kmeansTech = {
  id: 'kmeans', lecture: '3A', group: 'Segmentation', title: 'k-means colours',
  blurb: 'Groups pixels into k clusters by colour: assign each pixel to the nearest centre, move each centre to the mean of its pixels, repeat until nothing changes. Minimises Σ ‖<b>f</b><sub>p</sub> − <b>μ</b><sub>c(p)</sub>‖².',
  kind: 'still',
  maxSize: 640,
  liveMaxSize: 320,
  params: [
    { id: 'k', label: 'k', type: 'range', min: 2, max: 8, step: 1, value: 4 },
    { id: 'feature', label: 'Feature', type: 'select', value: 'rgb',
      options: [{ value: 'grey', label: 'Grey' }, { value: 'rgb', label: 'RGB' }] },
    { id: 'show', label: 'Show', type: 'select', value: 'mean',
      options: [{ value: 'mean', label: 'Mean colour' }, { value: 'labels', label: 'Labels' }] },
  ],
  async runStill(img, p, helpers) {
    const maxIter = 30;
    const res = kmeans(img, { k: p.k, feature: p.feature, maxIter, onIter: (i) => helpers.progress(i / maxIter) });
    const out = helpers.makeImage(img.width, img.height);
    const d = out.data;
    for (let i = 0; i < res.labels.length; i++) {
      const c = p.show === 'labels' ? PALETTE[res.labels[i] % PALETTE.length] : res.colours[res.labels[i]];
      d[4 * i] = c[0]; d[4 * i + 1] = c[1]; d[4 * i + 2] = c[2]; d[4 * i + 3] = 255;
    }
    const n = res.labels.length;
    const shares = res.sizes.map((s) => Math.round((100 * s) / n) + '%').join(' ');
    return {
      image: out,
      text: `k = ${p.k} · ${res.iterations} iterations${res.converged ? '' : ' (limit)'} · ${shares}`,
    };
  },
};

export default [kmeansTech];
