// SIFT (Lowe 2004) for teaching, following the stages of lecture 4B.
//
//   grey image -> Gaussian scale space -> DoG pyramid (s scales per octave)
//   -> 3x3x3 extrema -> sub-pixel refinement -> low-contrast rejection
//   -> edge-response rejection -> dominant orientation(s) (36-bin histogram)
//   -> 4x4x8 descriptor (normalise, clip 0.2, renormalise)
//   -> brute-force L2 matching with Lowe's ratio test.
//
// Pure JavaScript, CPU, no DOM or worker globals (runs in a worker, on the
// main thread, or in Node). Float32Array buffers, separable blurs.
//
// Conventions
//   Pixel coordinates: origin at the centre of the top-left pixel, x right,
//   y down. Keypoint x, y, sigma are in the pixels of the image passed in.
//   Angles are in radians in [0, 2*pi), measured from +x towards +y (so they
//   turn clockwise on screen because y points down).
//   Grey values are 0..1, so DoG values and contrastThreshold are in the same
//   units as OpenCV (whose threshold is contrastThreshold / scalesPerOctave).
//   Octave 0 is the input resolution (no initial 2x upsampling, unlike
//   OpenCV), which keeps it fast on phones but misses the very smallest blobs.

const TWO_PI = Math.PI * 2;
const BORDER = 5;            // pixels skipped at each octave's border
const MAX_REFINE_ITERS = 5;
const ORI_BINS = 36;
const ORI_PEAK_RATIO = 0.8;
const ORI_SIG_FCTR = 1.5;
const ORI_RADIUS = 3 * ORI_SIG_FCTR;
const DESC_WIDTH = 4;        // 4x4 spatial cells
const DESC_BINS = 8;         // 8 orientation bins per cell
const DESC_SCL_FCTR = 3;     // cell width = 3 * sigma
const DESC_MAG_THR = 0.2;
export const DESC_LENGTH = DESC_WIDTH * DESC_WIDTH * DESC_BINS; // 128

// ---------------------------------------------------------------- images

function makeImageData(data, width, height) {
  if (typeof ImageData !== 'undefined') return new ImageData(data, width, height);
  return { width, height, data };
}

/** RGBA ImageData-like -> {width, height, data: Float32Array in 0..1}. */
export function toGrey(img) {
  const { width: w, height: h, data } = img;
  const out = new Float32Array(w * h);
  for (let i = 0, j = 0; i < w * h; i++, j += 4) {
    out[i] = (0.299 * data[j] + 0.587 * data[j + 1] + 0.114 * data[j + 2]) * (1 / 255);
  }
  return { width: w, height: h, data: out };
}

/**
 * Box-filter downscale of RGBA ImageData so the long side is <= maxSide.
 * Returns the input unchanged if it is already small enough.
 */
export function downscaleImageData(img, maxSide = 480) {
  const { width: w, height: h, data } = img;
  const s = maxSide / Math.max(w, h);
  if (s >= 1) return img;
  const W = Math.max(1, Math.round(w * s)), H = Math.max(1, Math.round(h * s));
  const fx = w / W, fy = h / H;
  const out = new Uint8ClampedArray(W * H * 4);
  for (let Y = 0; Y < H; Y++) {
    const y0 = Math.floor(Y * fy), y1 = Math.max(y0 + 1, Math.min(h, Math.floor((Y + 1) * fy)));
    for (let X = 0; X < W; X++) {
      const x0 = Math.floor(X * fx), x1 = Math.max(x0 + 1, Math.min(w, Math.floor((X + 1) * fx)));
      let r = 0, g = 0, b = 0, a = 0;
      for (let y = y0; y < y1; y++) {
        let k = (y * w + x0) * 4;
        for (let x = x0; x < x1; x++, k += 4) { r += data[k]; g += data[k + 1]; b += data[k + 2]; a += data[k + 3]; }
      }
      const n = (y1 - y0) * (x1 - x0), o = (Y * W + X) * 4;
      out[o] = r / n; out[o + 1] = g / n; out[o + 2] = b / n; out[o + 3] = a / n;
    }
  }
  return makeImageData(out, W, H);
}

// ------------------------------------------------------- Gaussian blurring

function gaussKernel(sigma) {
  const r = Math.max(1, Math.ceil(3 * sigma));
  const k = new Float32Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); k[i + r] = v; s += v; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  return k;
}

/** Separable Gaussian blur src -> dst (both w*h), clamped borders. tmp is scratch. */
function blurInto(src, dst, w, h, sigma, tmp) {
  const k = gaussKernel(sigma), r = (k.length - 1) >> 1;
  // horizontal: src -> tmp
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      if (x >= r && x < w - r) {
        const base = row + x - r;
        for (let j = 0; j < k.length; j++) acc += k[j] * src[base + j];
      } else {
        for (let j = -r; j <= r; j++) {
          let xx = x + j; xx = xx < 0 ? 0 : (xx >= w ? w - 1 : xx);
          acc += k[j + r] * src[row + xx];
        }
      }
      tmp[row + x] = acc;
    }
  }
  // vertical: tmp -> dst, row-wise accumulation (cache friendly)
  for (let y = 0; y < h; y++) {
    const row = y * w;
    dst.fill(0, row, row + w);
    for (let j = -r; j <= r; j++) {
      let yy = y + j; yy = yy < 0 ? 0 : (yy >= h ? h - 1 : yy);
      const wt = k[j + r], srow = yy * w;
      for (let x = 0; x < w; x++) dst[row + x] += wt * tmp[srow + x];
    }
  }
}

function downsample2(src, w, h) {
  const W = w >> 1, H = h >> 1;
  const out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) out[y * W + x] = src[(2 * y) * w + 2 * x];
  return { data: out, width: W, height: H };
}

// ------------------------------------------------------------ the pyramid

/** Number of octaves that keep the smallest octave at least ~16 px on its short side. */
export function maxOctaves(width, height) {
  return Math.max(1, Math.floor(Math.log2(Math.min(width, height) / 16)) + 1);
}

/**
 * Gaussian scale space and DoG pyramid.
 * Each octave has s+3 Gaussian images (sigma0 * k^i, k = 2^(1/s)) and s+2 DoG
 * images; the next octave starts from Gaussian image s (twice sigma0),
 * subsampled by 2.
 *
 * Returns { width, height, S, sigma0, numOctaves, octaves: [{ width, height,
 *   gaussians: [Float32Array], dogs: [{width, height, data, octave, scale, sigma}] }] }
 * where dogs[i].sigma is the sigma of the lower Gaussian in input-image pixels.
 */
export function buildPyramid(grey, { octaves, scalesPerOctave = 3, sigma0 = 1.6, assumedBlur = 0.5 } = {}) {
  const S = scalesPerOctave;
  const nOct = Math.max(1, Math.min(octaves ?? 4, maxOctaves(grey.width, grey.height)));
  const k = Math.pow(2, 1 / S);
  const inc = [0];
  for (let i = 1; i < S + 3; i++) {
    const prev = sigma0 * Math.pow(k, i - 1), tot = prev * k;
    inc.push(Math.sqrt(tot * tot - prev * prev));
  }
  let w = grey.width, h = grey.height;
  let tmp = new Float32Array(w * h);
  let base = new Float32Array(w * h);
  blurInto(grey.data, base, w, h, Math.sqrt(Math.max(sigma0 * sigma0 - assumedBlur * assumedBlur, 0.01)), tmp);
  const out = [];
  for (let o = 0; o < nOct; o++) {
    const gaussians = [base];
    for (let i = 1; i < S + 3; i++) {
      const g = new Float32Array(w * h);
      blurInto(gaussians[i - 1], g, w, h, inc[i], tmp);
      gaussians.push(g);
    }
    const dogs = [];
    for (let i = 0; i < S + 2; i++) {
      const a = gaussians[i], b = gaussians[i + 1], d = new Float32Array(w * h);
      for (let p = 0; p < d.length; p++) d[p] = b[p] - a[p];
      dogs.push({ width: w, height: h, data: d, octave: o, scale: i, sigma: sigma0 * Math.pow(k, i) * (1 << o) });
    }
    out.push({ width: w, height: h, gaussians, dogs });
    if (o + 1 < nOct) {
      const ds = downsample2(gaussians[S], w, h);
      base = ds.data; w = ds.width; h = ds.height;
    }
  }
  return { width: grey.width, height: grey.height, S, sigma0, numOctaves: nOct, octaves: out };
}

/**
 * DoG level -> RGBA ImageData (grey, 128 = zero). gain multiplies the DoG
 * value before mapping +-1 to 0..255; if omitted it is chosen so the largest
 * |DoG| hits full scale.
 */
export function dogLevelToImageData(level, gain) {
  const { width: w, height: h, data } = level;
  if (gain == null) {
    let m = 1e-6;
    for (let i = 0; i < data.length; i++) { const a = Math.abs(data[i]); if (a > m) m = a; }
    gain = 1 / m;
  }
  const out = new Uint8ClampedArray(w * h * 4);
  for (let i = 0, j = 0; i < data.length; i++, j += 4) {
    const v = 128 + 127 * data[i] * gain;
    out[j] = out[j + 1] = out[j + 2] = v; out[j + 3] = 255;
  }
  return makeImageData(out, w, h);
}

/** Nearest-neighbour resize of RGBA ImageData (used to show a small DoG level at photo size). */
export function resizeNearest(img, W, H) {
  const { width: w, height: h, data } = img;
  const out = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) {
    const sy = Math.min(h - 1, Math.floor((y + 0.5) * h / H));
    for (let x = 0; x < W; x++) {
      const sx = Math.min(w - 1, Math.floor((x + 0.5) * w / W));
      const s = (sy * w + sx) * 4, d = (y * W + x) * 4;
      out[d] = data[s]; out[d + 1] = data[s + 1]; out[d + 2] = data[s + 2]; out[d + 3] = data[s + 3];
    }
  }
  return makeImageData(out, W, H);
}

// ------------------------------------------------------------- detection

function isPyramid(x) { return x && Array.isArray(x.octaves) && x.S != null; }

function isExtremum(D0, D1, D2, i, nb) {
  const v = D1[i];
  if (v > 0) {
    for (let n = 0; n < 8; n++) if (v <= D1[i + nb[n]]) return false;
    if (v <= D0[i] || v <= D2[i]) return false;
    for (let n = 0; n < 8; n++) if (v <= D0[i + nb[n]] || v <= D2[i + nb[n]]) return false;
    return true;
  } else if (v < 0) {
    for (let n = 0; n < 8; n++) if (v >= D1[i + nb[n]]) return false;
    if (v >= D0[i] || v >= D2[i]) return false;
    for (let n = 0; n < 8; n++) if (v >= D0[i + nb[n]] || v >= D2[i + nb[n]]) return false;
    return true;
  }
  return false;
}

/**
 * Taylor-expansion refinement (Lowe sec. 4) plus the contrast and edge tests.
 * Returns { status: 0 rejected by contrast (or did not converge),
 *           1 rejected as an edge, 2 kept, ... refined location }.
 */
function refine(oct, x, y, s, S, contrastThr, edgeR) {
  const { width: w, height: h, dogs } = oct;
  let X0 = 0, X1 = 0, X2 = 0, dD0 = 0, dD1 = 0, dD2 = 0;
  let dxx = 0, dyy = 0, dxy = 0, iter = 0;
  for (; iter < MAX_REFINE_ITERS; iter++) {
    const D0 = dogs[s - 1].data, D1 = dogs[s].data, D2 = dogs[s + 1].data;
    const i = y * w + x, v = D1[i];
    dD0 = (D1[i + 1] - D1[i - 1]) * 0.5;
    dD1 = (D1[i + w] - D1[i - w]) * 0.5;
    dD2 = (D2[i] - D0[i]) * 0.5;
    dxx = D1[i + 1] + D1[i - 1] - 2 * v;
    dyy = D1[i + w] + D1[i - w] - 2 * v;
    const dss = D2[i] + D0[i] - 2 * v;
    dxy = (D1[i + w + 1] - D1[i + w - 1] - D1[i - w + 1] + D1[i - w - 1]) * 0.25;
    const dxs = (D2[i + 1] - D2[i - 1] - D0[i + 1] + D0[i - 1]) * 0.25;
    const dys = (D2[i + w] - D2[i - w] - D0[i + w] + D0[i - w]) * 0.25;
    // solve H X = -dD (Cramer's rule)
    const a = dxx, b = dxy, c = dxs, d = dyy, e = dys, f = dss;
    const det = a * (d * f - e * e) - b * (b * f - e * c) + c * (b * e - d * c);
    if (Math.abs(det) < 1e-12) return { status: 0 };
    const inv = 1 / det;
    const i00 = (d * f - e * e) * inv, i01 = (c * e - b * f) * inv, i02 = (b * e - c * d) * inv;
    const i11 = (a * f - c * c) * inv, i12 = (b * c - a * e) * inv, i22 = (a * d - b * b) * inv;
    X0 = -(i00 * dD0 + i01 * dD1 + i02 * dD2);
    X1 = -(i01 * dD0 + i11 * dD1 + i12 * dD2);
    X2 = -(i02 * dD0 + i12 * dD1 + i22 * dD2);
    if (Math.abs(X0) < 0.5 && Math.abs(X1) < 0.5 && Math.abs(X2) < 0.5) break;
    if (Math.abs(X0) > 1e3 || Math.abs(X1) > 1e3 || Math.abs(X2) > 1e3) return { status: 0 };
    x += Math.round(X0); y += Math.round(X1); s += Math.round(X2);
    if (s < 1 || s > S || x < BORDER || x >= w - BORDER || y < BORDER || y >= h - BORDER) return { status: 0 };
  }
  if (iter >= MAX_REFINE_ITERS) return { status: 0 };
  const v = dogs[s].data[y * w + x];
  const response = v + 0.5 * (dD0 * X0 + dD1 * X1 + dD2 * X2);
  if (Math.abs(response) < contrastThr) return { status: 0 };
  const tr = dxx + dyy, det2 = dxx * dyy - dxy * dxy;
  if (det2 <= 0 || tr * tr * edgeR >= (edgeR + 1) * (edgeR + 1) * det2) return { status: 1 };
  return { status: 2, x, y, s, xo: x + X0, yo: y + X1, layer: s + X2, response };
}

/** Dominant orientations (radians) from a 36-bin gradient histogram around (x, y) in a Gaussian image. */
function orientations(img, w, h, x, y, sclOctv) {
  const radius = Math.round(ORI_RADIUS * sclOctv);
  const sig = ORI_SIG_FCTR * sclOctv, expScale = -1 / (2 * sig * sig);
  const raw = new Float32Array(ORI_BINS);
  for (let i = -radius; i <= radius; i++) {
    const yy = y + i;
    if (yy <= 0 || yy >= h - 1) continue;
    for (let j = -radius; j <= radius; j++) {
      const xx = x + j;
      if (xx <= 0 || xx >= w - 1) continue;
      const p = yy * w + xx;
      const dx = img[p + 1] - img[p - 1], dy = img[p + w] - img[p - w];
      let ang = Math.atan2(dy, dx); if (ang < 0) ang += TWO_PI;
      let bin = Math.round(ang * ORI_BINS / TWO_PI); if (bin >= ORI_BINS) bin -= ORI_BINS;
      raw[bin] += Math.exp((i * i + j * j) * expScale) * Math.sqrt(dx * dx + dy * dy);
    }
  }
  const n = ORI_BINS, hist = new Float32Array(n);
  let maxv = 0;
  for (let i = 0; i < n; i++) {
    const v = (raw[(i + n - 2) % n] + raw[(i + 2) % n]) / 16 +
              (raw[(i + n - 1) % n] + raw[(i + 1) % n]) * (4 / 16) + raw[i] * (6 / 16);
    hist[i] = v; if (v > maxv) maxv = v;
  }
  const out = [];
  if (maxv <= 0) return out;
  for (let i = 0; i < n; i++) {
    const l = hist[(i + n - 1) % n], c = hist[i], r = hist[(i + 1) % n];
    if (c > l && c > r && c >= ORI_PEAK_RATIO * maxv) {
      let bin = i + 0.5 * (l - r) / (l - 2 * c + r);
      bin = bin < 0 ? bin + n : (bin >= n ? bin - n : bin);
      out.push(bin * TWO_PI / n);
    }
  }
  return out;
}

/**
 * Detect SIFT keypoints.
 * input: grey image ({width, height, data: Float32Array 0..1}) or a pyramid from buildPyramid.
 * Returns {
 *   keypoints: [{x, y, sigma, angle, octave, layer, response}] (strongest |DoG| first, <= maxKeypoints),
 *   stats: {extrema, afterContrast, afterEdge, kept, locations},
 *     extrema: strict 3x3x3 DoG extrema; afterContrast: refined and |D(x^)| >= contrastThreshold/s;
 *     afterEdge: also passed the edge test; locations: of those, the strongest maxKeypoints kept;
 *     kept: final keypoints (a location may give several orientations; capped at maxKeypoints)
 *   extremaPoints: Float32Array, 6 values per extremum [x, y, sigma, stage, octave, dogScale],
 *     stage 0 = rejected by contrast, 1 = rejected as edge, 2 = passed both tests,
 *   pyramid
 * }
 */
export function detect(input, opts = {}) {
  const { contrastThreshold = 0.04, edgeThreshold = 10, octaves = 4, scalesPerOctave = 3, maxKeypoints = 500 } = opts;
  const pyr = isPyramid(input) ? input : buildPyramid(input, { octaves, scalesPerOctave, sigma0: opts.sigma0 ?? 1.6 });
  const S = pyr.S, sigma0 = pyr.sigma0;
  const thr = contrastThreshold / S;
  const preThr = 0.5 * thr;
  const ext = [];
  const cands = [];
  let nExt = 0, nContrast = 0, nEdge = 0;
  for (let o = 0; o < pyr.numOctaves; o++) {
    const oct = pyr.octaves[o], w = oct.width, h = oct.height, scale = 1 << o;
    if (w <= 2 * BORDER || h <= 2 * BORDER) continue;
    const nb = new Int32Array([-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1]);
    for (let s = 1; s <= S; s++) {
      const D0 = oct.dogs[s - 1].data, D1 = oct.dogs[s].data, D2 = oct.dogs[s + 1].data;
      const sigmaHere = sigma0 * Math.pow(2, s / S) * scale;
      for (let y = BORDER; y < h - BORDER; y++) {
        for (let x = BORDER; x < w - BORDER; x++) {
          const i = y * w + x;
          if (!isExtremum(D0, D1, D2, i, nb)) continue;
          nExt++;
          let r = { status: 0 };
          if (Math.abs(D1[i]) >= preThr) r = refine(oct, x, y, s, S, thr, edgeThreshold);
          if (r.status >= 1) nContrast++;
          if (r.status === 2) {
            nEdge++;
            cands.push({ o, ix: r.x, iy: r.y, s: r.s, xo: r.xo, yo: r.yo, layer: r.layer, response: r.response });
          }
          ext.push(x * scale, y * scale, sigmaHere, r.status, o, s);
        }
      }
    }
  }
  cands.sort((a, b) => Math.abs(b.response) - Math.abs(a.response));
  const top = cands.slice(0, maxKeypoints);
  const keypoints = [];
  for (const c of top) {
    const oct = pyr.octaves[c.o], scale = 1 << c.o;
    const sclOctv = sigma0 * Math.pow(2, c.layer / S);
    const angs = orientations(oct.gaussians[c.s], oct.width, oct.height, c.ix, c.iy, sclOctv);
    for (const a of angs) {
      keypoints.push({ x: c.xo * scale, y: c.yo * scale, sigma: sclOctv * scale, angle: a,
                       octave: c.o, layer: c.layer, response: c.response });
    }
  }
  if (keypoints.length > maxKeypoints) keypoints.length = maxKeypoints;
  return {
    keypoints,
    stats: { extrema: nExt, afterContrast: nContrast, afterEdge: nEdge, locations: top.length, kept: keypoints.length },
    extremaPoints: new Float32Array(ext),
    pyramid: pyr,
  };
}

// ------------------------------------------------------------- descriptor

function describeOne(img, w, h, xo, yo, sclOctv, angle, out, off) {
  const d = DESC_WIDTH, n = DESC_BINS;
  const histWidth = DESC_SCL_FCTR * sclOctv;
  let radius = Math.round(histWidth * Math.SQRT2 * (d + 1) * 0.5);
  radius = Math.min(radius, Math.ceil(Math.sqrt(w * w + h * h)));
  const cosT = Math.cos(angle) / histWidth, sinT = Math.sin(angle) / histWidth;
  const expScale = -1 / (d * d * 0.5);
  const binsPerRad = n / TWO_PI;
  const x = Math.round(xo), y = Math.round(yo);
  const hist = new Float32Array(d * d * n);
  for (let i = -radius; i <= radius; i++) {
    const yy = y + i;
    if (yy <= 0 || yy >= h - 1) continue;
    for (let j = -radius; j <= radius; j++) {
      const xx = x + j;
      if (xx <= 0 || xx >= w - 1) continue;
      // offset rotated into the keypoint frame, in cell units
      const u = j * cosT + i * sinT, v = -j * sinT + i * cosT;
      const rbin = v + d / 2 - 0.5, cbin = u + d / 2 - 0.5;
      if (rbin <= -1 || rbin >= d || cbin <= -1 || cbin >= d) continue;
      const p = yy * w + xx;
      const dx = img[p + 1] - img[p - 1], dy = img[p + w] - img[p - w];
      const mag = Math.sqrt(dx * dx + dy * dy) * Math.exp((u * u + v * v) * expScale);
      let ob = (Math.atan2(dy, dx) - angle) * binsPerRad;
      ob = ((ob % n) + n) % n;
      const r0 = Math.floor(rbin), c0 = Math.floor(cbin), o0 = Math.floor(ob);
      const fr = rbin - r0, fc = cbin - c0, fo = ob - o0;
      for (let dr = 0; dr <= 1; dr++) {
        const r = r0 + dr; if (r < 0 || r >= d) continue;
        const wr = dr ? fr : 1 - fr;
        for (let dc = 0; dc <= 1; dc++) {
          const c = c0 + dc; if (c < 0 || c >= d) continue;
          const wc = dc ? fc : 1 - fc;
          const base = (r * d + c) * n;
          hist[base + (o0 % n)] += mag * wr * wc * (1 - fo);
          hist[base + ((o0 + 1) % n)] += mag * wr * wc * fo;
        }
      }
    }
  }
  // normalise, clip at 0.2, renormalise
  let nrm = 0;
  for (let i = 0; i < hist.length; i++) nrm += hist[i] * hist[i];
  const clip = DESC_MAG_THR * Math.sqrt(nrm);
  nrm = 0;
  for (let i = 0; i < hist.length; i++) { const v = Math.min(hist[i], clip); hist[i] = v; nrm += v * v; }
  const inv = nrm > 0 ? 1 / Math.sqrt(nrm) : 0;
  for (let i = 0; i < hist.length; i++) out[off + i] = hist[i] * inv;
}

/**
 * 128-D descriptors for keypoints from detect(). pyramidOrGrey is the pyramid
 * from detect().pyramid / buildPyramid (preferred) or the grey image.
 * Returns Float32Array of n*128, unit length rows.
 */
export function describe(pyramidOrGrey, keypoints, opts = {}) {
  let pyr = pyramidOrGrey;
  if (!isPyramid(pyr)) {
    const need = keypoints.reduce((m, k) => Math.max(m, k.octave + 1), 1);
    pyr = buildPyramid(pyramidOrGrey, { octaves: need, scalesPerOctave: opts.scalesPerOctave ?? 3, sigma0: opts.sigma0 ?? 1.6 });
  }
  const S = pyr.S;
  const out = new Float32Array(keypoints.length * DESC_LENGTH);
  keypoints.forEach((k, idx) => {
    const oct = pyr.octaves[k.octave], scale = 1 << k.octave;
    const sclOctv = k.sigma / scale;
    const layer = k.layer ?? S * Math.log2(sclOctv / pyr.sigma0);
    const li = Math.max(0, Math.min(S + 2, Math.round(layer)));
    describeOne(oct.gaussians[li], oct.width, oct.height, k.x / scale, k.y / scale, sclOctv, k.angle, out, idx * DESC_LENGTH);
  });
  return out;
}

/** RGBA ImageData -> {keypoints, descriptors, stats, extremaPoints, width, height}. */
export function detectAndDescribe(imageData, opts = {}) {
  const grey = toGrey(imageData);
  const det = detect(grey, opts);
  const descriptors = describe(det.pyramid, det.keypoints);
  return { keypoints: det.keypoints, descriptors, stats: det.stats, extremaPoints: det.extremaPoints,
           width: grey.width, height: grey.height };
}

// --------------------------------------------------------------- matching

/**
 * Brute-force L2 matching from A to B with Lowe's ratio test (d1 < ratio * d2).
 * Returns { matches: [{a, b, dist, ratio}], candidates: [{a, b, b2, d1, d2}] }.
 * candidates holds the nearest and second-nearest B descriptor for every A
 * descriptor, so filterByRatio() can re-apply another ratio without recomputing.
 */
export function match(descA, descB, { ratio = 0.75 } = {}) {
  const L = DESC_LENGTH;
  const nA = descA.length / L, nB = descB.length / L;
  const candidates = [];
  for (let a = 0; a < nA; a++) {
    const oa = a * L;
    let d1 = Infinity, d2 = Infinity, b1 = -1, b2 = -1;
    for (let b = 0; b < nB; b++) {
      const ob = b * L;
      let s = 0;
      for (let k = 0; k < L; k++) { const t = descA[oa + k] - descB[ob + k]; s += t * t; }
      if (s < d1) { d2 = d1; b2 = b1; d1 = s; b1 = b; } else if (s < d2) { d2 = s; b2 = b; }
    }
    if (b1 >= 0) candidates.push({ a, b: b1, b2, d1: Math.sqrt(d1), d2: Math.sqrt(d2) });
  }
  return { matches: filterByRatio(candidates, ratio), candidates };
}

/** Matches whose nearest distance is below ratio * second-nearest distance. */
export function filterByRatio(candidates, ratio) {
  const out = [];
  for (const c of candidates) {
    const r = c.d2 > 0 && isFinite(c.d2) ? c.d1 / c.d2 : (c.b2 < 0 ? 0 : 1);
    if (r < ratio) out.push({ a: c.a, b: c.b, dist: c.d1, ratio: r });
  }
  return out;
}
