// Deterministic procedural test image (640 × 480 by default), pure JS.
// 4 × 3 tiles of 160 px:
//   row 0: checkerboard | grey ramp + hue ramp (2 tiles) | colour patches
//   row 1: discs (2 tiles) | Siemens star | fine stripes (periods 2, 3, 4, 6 px)
//   row 2: zone plate | lines at angles | squares (corners) | seeded noise
import { rng } from './stillhelpers.js';

const T = 160;

function hue(h) {
  const k = (n) => (n + h * 6) % 6;
  const f = (n) => 1 - Math.max(0, Math.min(k(n), 4 - k(n), 1));
  return [f(5), f(3), f(1)];
}

function distToSegment(px, py, ax, ay, bx, by) {
  const vx = bx - ax, vy = by - ay;
  const t = Math.max(0, Math.min(1, ((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy)));
  const dx = px - (ax + t * vx), dy = py - (ay + t * vy);
  return Math.hypot(dx, dy);
}

function inRotSquare(px, py, cx, cy, half, ang) {
  const c = Math.cos(ang), s = Math.sin(ang);
  const x = (px - cx) * c + (py - cy) * s, y = -(px - cx) * s + (py - cy) * c;
  return Math.abs(x) <= half && Math.abs(y) <= half;
}

const PATCHES = [
  [0.89, 0.02, 0.07], [0.1, 0.65, 0.2], [0.1, 0.3, 0.8],
  [0.1, 0.75, 0.8], [0.8, 0.2, 0.7], [0.95, 0.85, 0.1],
];

const DISCS = [
  { x: 70, y: 230, r: 45, c: [1, 1, 1] },
  { x: 170, y: 205, r: 28, c: [0.89, 0.02, 0.07] },
  { x: 245, y: 255, r: 38, c: [0.75, 0.75, 0.75] },
  { x: 150, y: 285, r: 16, c: [0, 0, 0] },
  { x: 270, y: 190, r: 10, c: [0.1, 0.3, 0.8] },
];

/** Colour (0..1 RGB) of the continuous scene at a point (x, y in pixels). */
function scene(x, y, noise) {
  const tx = Math.floor(x / T), ty = Math.floor(y / T);
  const lx = x - tx * T, ly = y - ty * T;
  if (ty === 0) {
    if (tx === 0) { const v = ((Math.floor(lx / 20) + Math.floor(ly / 20)) & 1) ? 1 : 0; return [v, v, v]; }
    if (tx === 1 || tx === 2) {
      const u = (x - T) / (2 * T);
      if (ly < 80) return [u, u, u];
      return hue(u);
    }
    const i = Math.min(5, Math.floor(ly / (T / 3)) * 2 + Math.floor(lx / (T / 2)));
    return PATCHES[i];
  }
  if (ty === 1) {
    if (tx <= 1) {
      for (const d of DISCS) if ((x - d.x) ** 2 + (y - d.y) ** 2 <= d.r * d.r) return d.c;
      return [0.2, 0.2, 0.22];
    }
    if (tx === 2) {
      const dx = lx - 80, dy = ly - 80, r = Math.hypot(dx, dy);
      if (r > 72) return [1, 1, 1];
      const v = Math.sin(16 * Math.atan2(dy, dx)) > 0 ? 0 : 1;
      return [v, v, v];
    }
    const band = Math.floor(ly / 40), period = [2, 3, 4, 6][band];
    const v = Math.floor(lx) % period < period / 2 ? 0 : 1;
    return [v, v, v];
  }
  // row 2
  if (tx === 0) {
    const dx = lx - 80, dy = ly - 80;
    const v = 0.5 + 0.5 * Math.cos((Math.PI * (dx * dx + dy * dy)) / 160);
    return [v, v, v];
  }
  if (tx === 1) {
    const angles = [0, 15, 30, 45, 60, 75, 90];
    let dmin = Infinity;
    angles.forEach((a, i) => {
      const t = (a * Math.PI) / 180, cx = 20 + i * 20, cy = 80;
      const ex = 60 * Math.cos(t), ey = 60 * Math.sin(t);
      dmin = Math.min(dmin, distToSegment(lx, ly, cx - ex * 0.5, cy - ey, cx + ex * 0.5, cy + ey));
    });
    return dmin <= 1.2 ? [0, 0, 0] : [0.95, 0.95, 0.95];
  }
  if (tx === 2) {
    if (inRotSquare(lx, ly, 45, 45, 25, 0)) return [1, 1, 1];
    if (inRotSquare(lx, ly, 112, 50, 24, Math.PI / 6)) return [1, 1, 1];
    if (inRotSquare(lx, ly, 55, 118, 22, Math.PI / 4)) return [0.89, 0.02, 0.07];
    if (lx > 95 && ly > 95 && lx < 150 && ly < 150 && !(lx > 120 && ly > 120)) return [0.95, 0.95, 0.95];
    return [0.05, 0.05, 0.05];
  }
  // noise patch: grey noise on top, colour noise below
  const ix = Math.min(T - 1, Math.floor(lx)), iy = Math.min(T - 1, Math.floor(ly));
  const k = 3 * (iy * T + ix);
  if (ly < 80) { const v = 0.5 + 0.5 * (noise[k] - 0.5); return [v, v, v]; }
  return [noise[k], noise[k + 1], noise[k + 2]];
}

/** Build the test image as an ImageData-like {width, height, data: Uint8ClampedArray}. */
export function makeTestImage(width = 640, height = 480) {
  const next = rng(0x0241);
  const noise = new Float32Array(T * T * 3);
  for (let i = 0; i < noise.length; i++) noise[i] = next();
  const data = new Uint8ClampedArray(width * height * 4);
  const sx = 640 / width, sy = 480 / height;
  const sub = [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0, g = 0, b = 0;
      // the stripes, zone plate and noise tiles are point-sampled so their pixels stay crisp
      const px = (x + 0.5) * sx, py = (y + 0.5) * sy;
      const crisp = (py >= T && py < 2 * T && px >= 3 * T) || (py >= 2 * T && (px < T || px >= 3 * T));
      if (crisp) {
        [r, g, b] = scene(px, py, noise);
      } else {
        for (const [ox, oy] of sub) {
          const c = scene((x + ox) * sx, (y + oy) * sy, noise);
          r += c[0]; g += c[1]; b += c[2];
        }
        r /= 4; g /= 4; b /= 4;
      }
      const i = 4 * (y * width + x);
      data[i] = Math.round(r * 255); data[i + 1] = Math.round(g * 255); data[i + 2] = Math.round(b * 255); data[i + 3] = 255;
    }
  }
  return { width, height, data };
}
