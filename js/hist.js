// Pure histogram / CDF / look-up-table helpers (no DOM, no GL): used by the page,
// by the 2B techniques and by tools/test.mjs.

/** Grey level of an 8-bit RGB triple, ITU-R BT.601 weights (as cv2.cvtColor BGR2GRAY). */
export function greyOf(r, g, b) {
  return Math.round(0.299 * r + 0.587 * g + 0.114 * b);
}

/** 256-bin histograms of grey, R, G and B for RGBA bytes. */
export function histograms(data) {
  const grey = new Uint32Array(256), r = new Uint32Array(256), g = new Uint32Array(256), b = new Uint32Array(256);
  const n = data.length >> 2;
  for (let i = 0; i < data.length; i += 4) {
    const R = data[i], G = data[i + 1], B = data[i + 2];
    r[R]++; g[G]++; b[B]++;
    grey[greyOf(R, G, B)]++;
  }
  return { grey, r, g, b, n };
}

/** Cumulative distribution, normalised so the last entry is 1. */
export function cdf(h) {
  const out = new Float64Array(256);
  let s = 0, n = 0;
  for (let i = 0; i < 256; i++) n += h[i];
  for (let i = 0; i < 256; i++) { s += h[i]; out[i] = n ? s / n : 0; }
  return out;
}

/** Histogram equalisation LUT, as cv2.equalizeHist: round((cdf(i) - cdf_min) * 255 / (N - cdf_min)). */
export function equaliseLUT(h) {
  const lut = new Uint8Array(256);
  let n = 0;
  for (let i = 0; i < 256; i++) n += h[i];
  let i0 = 0;
  while (i0 < 256 && h[i0] === 0) i0++;
  const cmin = i0 < 256 ? h[i0] : 0;
  if (n === 0 || n === cmin) { for (let i = 0; i < 256; i++) lut[i] = i; return lut; }
  let s = 0;
  const scale = 255 / (n - cmin);
  for (let i = 0; i < 256; i++) {
    s += h[i];
    lut[i] = Math.max(0, Math.min(255, Math.round((s - cmin) * scale)));
  }
  return lut;
}

/** Linear stretch LUT: lo -> 0, hi -> 255, clamped outside. */
export function stretchLUT(lo, hi) {
  const lut = new Uint8Array(256);
  if (!(hi > lo)) { for (let i = 0; i < 256; i++) lut[i] = i; return lut; }
  for (let i = 0; i < 256; i++) lut[i] = Math.max(0, Math.min(255, Math.round((i - lo) * 255 / (hi - lo))));
  return lut;
}

/** Grey levels that clip `pct` % of the pixels at each end of the histogram. */
export function clipLimits(h, pct) {
  let n = 0;
  for (let i = 0; i < 256; i++) n += h[i];
  const c = n * Math.max(0, pct) / 100;
  let lo = 0, s = 0;
  for (; lo < 255; lo++) { s += h[lo]; if (s > c) break; }
  let hi = 255; s = 0;
  for (; hi > 0; hi--) { s += h[hi]; if (s > c) break; }
  return [lo, hi];
}

/** Automatic contrast LUT: stretch between the clip limits. */
export function autoContrastLUT(h, pct) {
  const [lo, hi] = clipLimits(h, pct);
  return stretchLUT(lo, hi);
}

/** Pack three 256-entry LUTs into a 256 × 1 RGBA8 texture row. */
export function lutRGBA(lr, lg = lr, lb = lr) {
  const out = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    out[4 * i] = lr[i]; out[4 * i + 1] = lg[i]; out[4 * i + 2] = lb[i]; out[4 * i + 3] = 255;
  }
  return out;
}
