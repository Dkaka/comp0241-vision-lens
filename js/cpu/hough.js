// Canny edges and the Hough transform for lines (lecture 4A, Edges).
// Pure JavaScript on typed arrays: no DOM, so it runs in a worker and in Node.
//
// Line parametrisation (as in the lecture): x cos(theta) + y sin(theta) = d,
// origin at the image's top-left pixel centre, x to the right, y down,
// theta in [0, 180) degrees, d in [-rhoMax, rhoMax] with rhoMax = sqrt(w^2 + h^2).

import { toGrey, makeImageData } from './region.js';

function gaussianBlur(src, w, h, sigma) {
  if (!(sigma > 0)) return src;
  const r = Math.max(1, Math.ceil(3 * sigma));
  const k = new Float32Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)); s += k[i + r]; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) {
        let xx = x + i; xx = xx < 0 ? 0 : xx >= w ? w - 1 : xx; // replicate border
        acc += k[i + r] * src[row + xx];
      }
      tmp[row + x] = acc;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -r; i <= r; i++) {
        let yy = y + i; yy = yy < 0 ? 0 : yy >= h ? h - 1 : yy;
        acc += k[i + r] * tmp[yy * w + x];
      }
      out[y * w + x] = acc;
    }
  }
  return out;
}

/**
 * Compact Canny: Gaussian blur (sigma), Sobel 3x3, L2 magnitude on the OpenCV scale
 * (unnormalised Sobel on 0-255 grey, so low/high match cv2.Canny(..., L2gradient=True)),
 * non-maximum suppression in four directions, hysteresis by stack flood (8-connected).
 * Returns edges (0/255), plus gx, gy, mag for reuse.
 */
export function sobelEdges(img, opts = {}) {
  const { width: w, height: h } = img;
  const sigma = opts.sigma ?? 1, low = opts.low ?? 50, high = opts.high ?? 150;
  const g = gaussianBlur(toGrey(img), w, h, sigma);
  const n = w * h;
  const gx = new Float32Array(n), gy = new Float32Array(n), mag = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const ym = (y > 0 ? y - 1 : 0) * w, y0 = y * w, yp = (y < h - 1 ? y + 1 : y) * w;
    for (let x = 0; x < w; x++) {
      const xm = x > 0 ? x - 1 : 0, xp = x < w - 1 ? x + 1 : x;
      const a = g[ym + xm], b = g[ym + x], c = g[ym + xp];
      const d = g[y0 + xm], f = g[y0 + xp];
      const p = g[yp + xm], q = g[yp + x], r = g[yp + xp];
      const sx = (c + 2 * f + r) - (a + 2 * d + p);
      const sy = (p + 2 * q + r) - (a + 2 * b + c);
      const i = y0 + x;
      gx[i] = sx; gy[i] = sy; mag[i] = Math.sqrt(sx * sx + sy * sy);
    }
  }
  // Non-maximum suppression. 0 = suppressed, 1 = weak candidate, 2 = strong.
  const state = new Uint8Array(n);
  const T = 0.4142135623730951; // tan(22.5 deg)
  const stack = new Int32Array(n);
  let sp = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x, m = mag[i];
      if (m <= low) continue;
      const ax = Math.abs(gx[i]), ay = Math.abs(gy[i]);
      let n1, n2;
      if (ay <= T * ax) { n1 = i - 1; n2 = i + 1; }               // gradient ~horizontal
      else if (ax <= T * ay) { n1 = i - w; n2 = i + w; }          // gradient ~vertical
      else if ((gx[i] > 0) === (gy[i] > 0)) { n1 = i - w - 1; n2 = i + w + 1; } // 45 deg (y down)
      else { n1 = i - w + 1; n2 = i + w - 1; }                    // 135 deg
      // Ties broken as OpenCV does: strictly greater than one side, >= the other.
      if (m > mag[n1] && m >= mag[n2]) {
        if (m > high) { state[i] = 2; stack[sp++] = i; } else state[i] = 1;
      }
    }
  }
  const edges = new Uint8Array(n);
  for (let k = 0; k < sp; k++) edges[stack[k]] = 255;
  while (sp > 0) {
    const i = stack[--sp];
    const nb = [i - w - 1, i - w, i - w + 1, i - 1, i + 1, i + w - 1, i + w, i + w + 1];
    for (let k = 0; k < 8; k++) {
      const q = nb[k];
      if (state[q] === 1 && !edges[q]) { edges[q] = 255; stack[sp++] = q; }
    }
  }
  return { edges, width: w, height: h, gx, gy, mag };
}

/**
 * Hough transform for lines. Every edge pixel (x, y) votes for all (d, theta) with
 * d = x cos(theta) + y sin(theta). Accumulator layout: acc[r * nTheta + t],
 * theta_t = t * thetaStep, d_r = r * rhoStep - rhoMax.
 * Peaks: cells >= threshold that are 3x3 local maxima, then sorted by votes and
 * greedily kept unless within nmsRadius of a stronger kept peak (|delta d| <= rho px and
 * |delta theta| <= theta deg, with the wrap (d, theta) ~ (-d, theta - 180)).
 * nmsRadius: number (used as px and deg) or {rho, theta}; default {rho: 10, theta: 5}.
 */
export function houghLines(edges, width, height, opts = {}) {
  const rhoStep = opts.rhoStep ?? 1;
  const thetaStepDeg = opts.thetaStepDeg ?? 1;
  const threshold = opts.threshold ?? 110;
  const maxLines = opts.maxLines ?? 50;
  let nmsRho = 10, nmsTheta = 5;
  if (typeof opts.nmsRadius === 'number') { nmsRho = nmsTheta = opts.nmsRadius; }
  else if (opts.nmsRadius) { nmsRho = opts.nmsRadius.rho ?? nmsRho; nmsTheta = opts.nmsRadius.theta ?? nmsTheta; }

  const w = width, h = height;
  const rhoMax = Math.hypot(w, h);
  const nTheta = Math.max(1, Math.round(180 / thetaStepDeg));
  const nRho = Math.ceil((2 * rhoMax) / rhoStep) + 1;
  const thStep = Math.PI / nTheta;
  const cosT = new Float32Array(nTheta), sinT = new Float32Array(nTheta);
  for (let t = 0; t < nTheta; t++) { cosT[t] = Math.cos(t * thStep) / rhoStep; sinT[t] = Math.sin(t * thStep) / rhoStep; }
  const acc = new Uint32Array(nRho * nTheta);
  const off = rhoMax / rhoStep;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (!edges[row + x]) continue;
      for (let t = 0; t < nTheta; t++) {
        const r = Math.round(x * cosT[t] + y * sinT[t] + off);
        acc[r * nTheta + t]++;
      }
    }
  }
  // Candidate local maxima.
  const cand = [];
  for (let r = 0; r < nRho; r++) {
    for (let t = 0; t < nTheta; t++) {
      const v = acc[r * nTheta + t];
      if (v < threshold) continue;
      let isMax = true;
      for (let dr = -1; dr <= 1 && isMax; dr++) {
        for (let dt = -1; dt <= 1; dt++) {
          if (!dr && !dt) continue;
          let rr = r + dr, tt = t + dt;
          if (tt < 0) { tt += nTheta; rr = nRho - 1 - rr; } // wrap: theta-180 with -d
          else if (tt >= nTheta) { tt -= nTheta; rr = nRho - 1 - rr; }
          if (rr < 0 || rr >= nRho) continue;
          const u = acc[rr * nTheta + tt];
          // strict on earlier cells, non-strict on later ones, so plateaus keep one cell
          if (u > v || (u === v && (dr < 0 || (dr === 0 && dt < 0)))) { isMax = false; break; }
        }
      }
      if (isMax) cand.push(r * nTheta + t);
    }
  }
  cand.sort((a, b) => acc[b] - acc[a] || a - b);
  const lines = [];
  for (const c of cand) {
    if (lines.length >= maxLines) break;
    const t = c % nTheta, r = (c - t) / nTheta;
    const rho = r * rhoStep - rhoMax, thetaDeg = t * thetaStepDeg * (180 / (nTheta * thetaStepDeg));
    let near = false;
    for (const L of lines) {
      let dT = Math.abs(thetaDeg - L.thetaDeg), dR = Math.abs(rho - L.rho);
      if (dT > 90) { dT = 180 - dT; dR = Math.abs(rho + L.rho); }
      if (dT <= nmsTheta && dR <= nmsRho) { near = true; break; }
    }
    if (near) continue;
    lines.push({ rho, theta: thetaDeg * Math.PI / 180, thetaDeg, votes: acc[c] });
  }
  return { lines, accumulator: acc, nRho, nTheta, rhoMax, rhoStep, thetaStepDeg: 180 / nTheta };
}

/** Heat-map colours: black, dark red, accent red, orange, yellow, white. */
const HEAT = [[0, 0, 0], [90, 0, 6], [227, 6, 19], [250, 140, 0], [255, 230, 60], [255, 255, 255]];
function heat(u) {
  const x = Math.min(1, Math.max(0, u)) * (HEAT.length - 1);
  const i = Math.min(HEAT.length - 2, Math.floor(x)), f = x - i;
  const a = HEAT[i], b = HEAT[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

/**
 * Accumulator as an RGBA image: theta along x (0 at left, 180 deg at right),
 * d along y (-rhoMax at top, +rhoMax at bottom), sqrt-scaled heat map.
 * outW/outH resample with nearest neighbour (default: nTheta x nRho).
 */
export function accumulatorToImageData(acc, nRho, nTheta, outW = nTheta, outH = nRho) {
  let max = 1;
  for (let i = 0; i < acc.length; i++) if (acc[i] > max) max = acc[i];
  const sm = Math.sqrt(max);
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) lut.set(heat(i / 255).map(Math.round), i * 3);
  const out = new Uint8ClampedArray(outW * outH * 4);
  for (let y = 0; y < outH; y++) {
    const r = Math.min(nRho - 1, Math.floor((y + 0.5) * nRho / outH));
    for (let x = 0; x < outW; x++) {
      const t = Math.min(nTheta - 1, Math.floor((x + 0.5) * nTheta / outW));
      const v = Math.round(255 * Math.sqrt(acc[r * nTheta + t]) / sm) * 3;
      const j = (y * outW + x) * 4;
      out[j] = lut[v]; out[j + 1] = lut[v + 1]; out[j + 2] = lut[v + 2]; out[j + 3] = 255;
    }
  }
  return makeImageData(out, outW, outH);
}

/**
 * End points of the line x cos(theta) + y sin(theta) = rho clipped to the image
 * rectangle [0, w-1] x [0, h-1]. Returns {x1, y1, x2, y2} or null when it misses the image.
 */
export function lineEndpoints(rho, theta, width, height) {
  const c = Math.cos(theta), s = Math.sin(theta);
  const X = width - 1, Y = height - 1, eps = 1e-9;
  const pts = [];
  const push = (x, y) => {
    if (x < -eps || x > X + eps || y < -eps || y > Y + eps) return;
    for (const p of pts) if (Math.abs(p[0] - x) < 1e-6 && Math.abs(p[1] - y) < 1e-6) return;
    pts.push([x, y]);
  };
  if (Math.abs(s) > eps) { push(0, rho / s); push(X, (rho - X * c) / s); }
  if (Math.abs(c) > eps) { push(rho / c, 0); push((rho - Y * s) / c, Y); }
  if (pts.length < 2) return null;
  // Farthest pair (corner hits can give duplicates within tolerance).
  let best = [pts[0], pts[1]], bd = -1;
  for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++) {
    const d = (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2;
    if (d > bd) { bd = d; best = [pts[i], pts[j]]; }
  }
  return { x1: best[0][0], y1: best[0][1], x2: best[1][0], y2: best[1][1] };
}
