// Helpers handed to every still technique's runStill(imageData, p, helpers).
// Pure JS, usable in the worker and on the main thread.

/** Small seeded PRNG (mulberry32); returns a function giving floats in [0, 1). */
export function rng(seed = 1) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** An ImageData when the environment has one, else a plain {width, height, data}. */
export function makeImage(width, height, data) {
  const d = data || new Uint8ClampedArray(width * height * 4);
  if (typeof ImageData !== 'undefined') {
    try { return new ImageData(d, width, height); } catch { /* fall through */ }
  }
  return { width, height, data: d };
}

/** Grey levels 0..255 (BT.601) as a Float32Array of width × height. */
export function toGrey(img) {
  const { width, height, data } = img;
  const out = new Float32Array(width * height);
  for (let i = 0, j = 0; j < out.length; i += 4, j++) {
    out[j] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
  }
  return out;
}

/** Build the helpers object. `progress(fraction)` is forwarded to the page's busy indicator. */
export function makeHelpers(progress = () => {}) {
  return { progress, rng, makeImage, toGrey };
}
