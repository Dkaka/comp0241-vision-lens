// Region growing and connected components (lecture 3A, Segmentation).
// Pure JavaScript on typed arrays: no DOM, so it runs in a worker and in Node.
// Images are {width, height, data} with RGBA bytes (ImageData or a plain object).

/** Make an ImageData when the runtime has one (browser, worker), else a plain object (Node). */
export function makeImageData(data, width, height) {
  if (typeof ImageData !== 'undefined') return new ImageData(data, width, height);
  return { width, height, data };
}

/** Grey level with the usual Rec. 601 weights (as cv2.cvtColor BGR2GRAY). */
export function toGrey(img) {
  const { width, height, data } = img;
  const n = width * height;
  const g = new Float32Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    g[i] = 0.299 * data[j] + 0.587 * data[j + 1] + 0.114 * data[j + 2];
  }
  return g;
}

/**
 * Region growing from one seed.
 * mode 'seed': a neighbour q joins when |I(q) - I(seed)| <= threshold (lab: region_growing).
 * mode 'mean': a neighbour q joins when |I(q) - mean(R)| <= threshold, the mean updated
 *              as each pixel joins (lab: region_growing_avg).
 * feature 'grey' compares grey levels; 'rgb' uses the Euclidean RGB distance.
 * Breadth-first with a flat Int32Array queue, no recursion.
 */
export function regionGrow(img, opts = {}) {
  const { width: w, height: h, data } = img;
  const threshold = opts.threshold ?? 50;
  const conn = opts.connectivity === 8 ? 8 : 4;
  const mode = opts.mode === 'mean' ? 'mean' : 'seed';
  const rgb = opts.feature === 'rgb';
  const sx = Math.min(w - 1, Math.max(0, Math.round(opts.seedX ?? w / 2)));
  const sy = Math.min(h - 1, Math.max(0, Math.round(opts.seedY ?? h / 2)));
  const n = w * h;
  const mask = new Uint8Array(n);
  const queue = new Int32Array(n);
  const grey = rgb ? null : toGrey(img);
  const t2 = threshold * threshold;

  const seed = sy * w + sx;
  // Reference value(s) and running sums.
  let r0, g0, b0, v0;
  let sumR = 0, sumG = 0, sumB = 0, sumV = 0, count = 0;
  const add = (i) => {
    mask[i] = 1;
    queue[count++] = i; // head/tail share the array: every accepted pixel is enqueued once
    if (rgb) { const j = i * 4; sumR += data[j]; sumG += data[j + 1]; sumB += data[j + 2]; }
    else sumV += grey[i];
  };
  if (rgb) { const j = seed * 4; r0 = data[j]; g0 = data[j + 1]; b0 = data[j + 2]; }
  else v0 = grey[seed];
  add(seed);

  const dx4 = [1, -1, 0, 0], dy4 = [0, 0, 1, -1];
  const dx8 = [1, -1, 0, 0, 1, 1, -1, -1], dy8 = [0, 0, 1, -1, 1, -1, 1, -1];
  const dxs = conn === 8 ? dx8 : dx4, dys = conn === 8 ? dy8 : dy4;

  let head = 0;
  while (head < count) {
    const p = queue[head++];
    const px = p % w, py = (p - px) / w;
    for (let k = 0; k < conn; k++) {
      const x = px + dxs[k], y = py + dys[k];
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      const q = y * w + x;
      if (mask[q]) continue;
      let ok;
      if (rgb) {
        let rr = r0, gg = g0, bb = b0;
        if (mode === 'mean') { rr = sumR / count; gg = sumG / count; bb = sumB / count; }
        const j = q * 4;
        const d0 = data[j] - rr, d1 = data[j + 1] - gg, d2 = data[j + 2] - bb;
        ok = d0 * d0 + d1 * d1 + d2 * d2 <= t2;
      } else {
        const ref = mode === 'mean' ? sumV / count : v0;
        ok = Math.abs(grey[q] - ref) <= threshold;
      }
      if (ok) add(q);
    }
  }
  const meanValue = rgb ? [sumR / count, sumG / count, sumB / count] : sumV / count;
  return { mask, count, meanValue, seedX: sx, seedY: sy };
}

/** Binary mask: 1 where grey > T (or grey <= T when invert). */
export function thresholdToMask(img, T, invert = false) {
  const g = toGrey(img);
  const m = new Uint8Array(g.length);
  for (let i = 0; i < g.length; i++) m[i] = (g[i] > T) !== invert ? 1 : 0;
  return m;
}

/**
 * Connected components of the non-zero pixels by queue flood fill.
 * labels: 0 = background, 1..count = components in raster order of their first pixel.
 * sizes[k] = pixel count of label k (sizes[0] = 0).
 */
export function connectedComponents(mask, width, height, connectivity = 8) {
  const w = width, h = height, n = w * h;
  const labels = new Int32Array(n);
  const queue = new Int32Array(n);
  const eight = connectivity === 8;
  const sizes = [0];
  let count = 0;
  for (let s = 0; s < n; s++) {
    if (!mask[s] || labels[s]) continue;
    const lab = ++count;
    let head = 0, tail = 0;
    labels[s] = lab; queue[tail++] = s;
    while (head < tail) {
      const p = queue[head++];
      const px = p % w, py = (p - px) / w;
      const x0 = px > 0 ? px - 1 : px, x1 = px < w - 1 ? px + 1 : px;
      const y0 = py > 0 ? py - 1 : py, y1 = py < h - 1 ? py + 1 : py;
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          if (!eight && x !== px && y !== py) continue; // skip diagonals for 4-connectivity
          const q = y * w + x;
          if (mask[q] && !labels[q]) { labels[q] = lab; queue[tail++] = q; }
        }
      }
    }
    sizes.push(tail);
  }
  return { labels, count, sizes };
}

/** Deterministic distinct colour for label k >= 1 (golden-angle hue steps, two lightness bands). */
export function labelColour(k) {
  const hue = ((k - 1) * 137.508) % 360;
  const s = 0.75, v = (k % 2) ? 0.95 : 0.75;
  const c = v * s, hp = hue / 60, x = c * (1 - Math.abs((hp % 2) - 1)), m = v - c;
  let r = 0, g = 0, b = 0;
  if (hp < 1) [r, g, b] = [c, x, 0];
  else if (hp < 2) [r, g, b] = [x, c, 0];
  else if (hp < 3) [r, g, b] = [0, c, x];
  else if (hp < 4) [r, g, b] = [0, x, c];
  else if (hp < 5) [r, g, b] = [x, 0, c];
  else [r, g, b] = [c, 0, x];
  return [Math.round((r + m) * 255), Math.round((g + m) * 255), Math.round((b + m) * 255)];
}

/** Labels to an RGBA image: background black, each label its palette colour. */
export function labelsToImageData(labels, count, w, h) {
  const pal = new Uint8Array((count + 1) * 3);
  for (let k = 1; k <= count; k++) pal.set(labelColour(k), k * 3);
  const out = new Uint8ClampedArray(w * h * 4);
  for (let i = 0, j = 0; i < w * h; i++, j += 4) {
    const k = labels[i] * 3;
    out[j] = pal[k]; out[j + 1] = pal[k + 1]; out[j + 2] = pal[k + 2]; out[j + 3] = 255;
  }
  return makeImageData(out, w, h);
}
