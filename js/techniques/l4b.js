// 4B Features: Harris corners.
import { size, grey, gaussian, texel, SOBEL_GLSL, MAX_R } from './common.js';

const T_RANGE = 0.25; // |Ix|, |Iy| <= 0.5 with Sobel / 8 on [0, 1] images, so products <= 0.25

// Structure-tensor entries (Ix², Iy², IxIy) before windowing.
const TENSOR = `
uniform sampler2D u_src;
uniform vec2 u_t;
${SOBEL_GLSL}
void main() {
  vec2 d = sobel(vec2(0.0)) / 8.0;
  fragColor = packS(vec4(d.x * d.x, d.y * d.y, d.x * d.y, 0.0), ${T_RANGE.toFixed(2)});
}`;

const R_GLSL = `
uniform sampler2D u_m;
uniform vec2 u_t;
uniform float u_k;
float R(vec2 o) {
  vec4 m = unpackS(texture(u_m, v_uv + o * u_t), ${T_RANGE.toFixed(2)});
  float det = m.x * m.y - m.z * m.z;
  float tr = m.x + m.y;
  return det - u_k * tr * tr;
}`;

// Response map: grey 0.5 = flat, towards white = corner (R > 0), towards black = edge (R < 0), log-scaled.
const RESPONSE = `
${R_GLSL}
void main() {
  float r = R(vec2(0.0));
  float s = clamp(log(1.0 + abs(r) / 1e-9) / log(1e6), 0.0, 1.0);
  fragColor = vec4(vec3(0.5 + 0.5 * sign(r) * s), 1.0);
}`;

// Corners: R above threshold and a maximum of its 3 × 3 neighbourhood.
const NMS = `
${R_GLSL}
uniform float u_thr;
void main() {
  float r0 = R(vec2(0.0));
  bool keep = r0 > u_thr;
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      if (i == 0 && j == 0) continue;
      if (R(vec2(float(i), float(j))) > r0) keep = false;
    }
  }
  float v = keep ? 1.0 : 0.0;
  fragColor = vec4(v, v, v, 1.0);
}`;

// Separable max filter. Channel r: square half-size u_r; channel g: half-size u_r - 2.
// Both passes read the same channels, so the second pass gives two dilated squares.
const DILATE = `
uniform sampler2D u_src;
uniform vec2 u_dir;
uniform int u_r;
uniform int u_first;
#define MAX_R ${MAX_R}
void main() {
  float a = 0.0, b = 0.0;
  for (int i = -MAX_R; i <= MAX_R; i++) {
    if (i < -u_r || i > u_r) continue;
    vec4 c = texture(u_src, v_uv + float(i) * u_dir);
    float ca = c.r;
    float cb = u_first == 1 ? c.r : c.g;
    a = max(a, ca);
    if (abs(i) <= u_r - 2) b = max(b, cb);
  }
  fragColor = vec4(a, b, 0.0, 1.0);
}`;

const MARKS = `
uniform sampler2D u_src;
uniform sampler2D u_d;
void main() {
  float y = luma(texture(u_src, v_uv).rgb);
  vec2 d = texture(u_d, v_uv).rg;
  float ring = clamp(d.r - d.g, 0.0, 1.0);
  fragColor = vec4(mix(vec3(0.15 + 0.7 * y), ACCENT, ring), 1.0);
}`;

export const harris = {
  id: 'harris', lecture: '4B', group: 'Features', title: 'Harris corners',
  blurb: 'Builds the structure tensor M from windowed products of the gradients; a corner has large gradients in two directions, so both eigenvalues are large. <i>R</i> = det <i>M</i> − <i>k</i> (tr <i>M</i>)², corners where <i>R</i> exceeds a threshold and is a 3 × 3 maximum.',
  kind: 'live',
  params: [
    { id: 'view', label: 'View', type: 'select', value: 'corners',
      options: [{ value: 'corners', label: 'Corners' }, { value: 'response', label: 'Response R' }] },
    { id: 'k', label: 'k', type: 'range', min: 0.02, max: 0.2, step: 0.005, value: 0.05 },
    { id: 'sigma', label: 'Window σ', type: 'range', min: 0.5, max: 4, step: 0.1, value: 1.5, unit: 'px' },
    { id: 'thr', label: 'Threshold log₁₀ R', type: 'range', min: -8, max: -2, step: 0.1, value: -5 },
  ],
  run(g, src, p) {
    const gr = gaussian(g, grey(g, src), 0.7);
    const t = g.pass(TENSOR, { u_src: gr, u_t: texel(gr) }, size(src));
    const m = gaussian(g, t, p.sigma);
    if (p.view === 'response') return g.pass(RESPONSE, { u_m: m, u_t: texel(m), u_k: p.k }, size(src));
    const nms = g.pass(NMS, { u_m: m, u_t: texel(m), u_k: p.k, u_thr: Math.pow(10, p.thr) }, size(src, { filter: 'nearest' }));
    const r = Math.min(MAX_R, Math.max(4, Math.round(Math.max(src.width, src.height) / 120)));
    const h = g.pass(DILATE, { u_src: nms, u_dir: [1 / src.width, 0], u_r: r, u_first: 1 }, size(src, { filter: 'nearest' }));
    const d = g.pass(DILATE, { u_src: h, u_dir: [0, 1 / src.height], u_r: r, u_first: 0 }, size(src, { filter: 'nearest' }));
    return g.pass(MARKS, { u_src: src, u_d: d }, size(src));
  },
};

export default [harris];
