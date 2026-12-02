// 4A Edges: finite differences / Sobel, Laplacian, difference of Gaussians, Canny.
import { size, grey, gaussian, texel, SOBEL_GLSL } from './common.js';

const GRAD = `
uniform sampler2D u_src;
uniform vec2 u_t;
uniform int u_op;     // 0 central difference, 1 Sobel
uniform int u_view;   // 0 x, 1 y, 2 magnitude, 3 direction
uniform float u_gain;
${SOBEL_GLSL}
void main() {
  vec2 d;
  if (u_op == 0) {
    d = 0.5 * vec2(I_(vec2(1.0, 0.0)) - I_(vec2(-1.0, 0.0)), I_(vec2(0.0, 1.0)) - I_(vec2(0.0, -1.0)));
  } else {
    d = sobel(vec2(0.0)) / 8.0;
  }
  vec3 o;
  if (u_view == 0) o = vec3(0.5 + u_gain * d.x);
  else if (u_view == 1) o = vec3(0.5 + u_gain * d.y);
  else if (u_view == 2) o = vec3(u_gain * length(d));
  else {
    float a = atan(d.y, d.x);
    o = hsv2rgb(vec3(a / 6.2831853 + 0.5, 1.0, clamp(u_gain * length(d), 0.0, 1.0)));
  }
  fragColor = vec4(clamp(o, 0.0, 1.0), 1.0);
}`;

export const gradient = {
  id: 'gradient', lecture: '4A', group: 'Edges', title: 'Image gradient',
  blurb: 'Estimates ∂I/∂x and ∂I/∂y from neighbouring pixels; edges are where the gradient magnitude is large, and the direction points across the edge. ‖∇I‖ = √(I<sub>x</sub>² + I<sub>y</sub>²), θ = atan2(I<sub>y</sub>, I<sub>x</sub>).',
  kind: 'live',
  params: [
    { id: 'op', label: 'Operator', type: 'select', value: 'sobel',
      options: [{ value: 'diff', label: '[−1 0 1]/2' }, { value: 'sobel', label: 'Sobel /8' }] },
    { id: 'view', label: 'View', type: 'select', value: 'mag',
      options: [{ value: 'x', label: 'I<sub>x</sub>' }, { value: 'y', label: 'I<sub>y</sub>' },
        { value: 'mag', label: '‖∇I‖' }, { value: 'dir', label: 'θ as hue' }] },
    { id: 'sigma', label: 'Pre-blur σ', type: 'range', min: 0, max: 4, step: 0.1, value: 1, unit: 'px' },
    { id: 'gain', label: 'Gain', type: 'range', min: 1, max: 16, step: 0.5, value: 4 },
  ],
  run(g, src, p) {
    const s = gaussian(g, grey(g, src), p.sigma);
    const view = { x: 0, y: 1, mag: 2, dir: 3 }[p.view] ?? 2;
    return g.pass(GRAD, { u_src: s, u_t: texel(s), u_op: p.op === 'diff' ? 0 : 1, u_view: view, u_gain: p.gain }, size(src));
  },
};

const LAPLACE = `
uniform sampler2D u_src;
uniform vec2 u_t;
uniform float u_gain;
uniform int u_abs;
float I_(vec2 o) { return texture(u_src, v_uv + o * u_t).r; }
void main() {
  float l = I_(vec2(1.0, 0.0)) + I_(vec2(-1.0, 0.0)) + I_(vec2(0.0, 1.0)) + I_(vec2(0.0, -1.0)) - 4.0 * I_(vec2(0.0));
  float o = u_abs == 1 ? abs(l) * u_gain : 0.5 + l * u_gain;
  fragColor = vec4(vec3(clamp(o, 0.0, 1.0)), 1.0);
}`;

export const laplacian = {
  id: 'laplacian', lecture: '4A', group: 'Edges', title: 'Laplacian',
  blurb: 'The sum of second derivatives; edges sit at its zero crossings. With a Gaussian blur first it is the Laplacian of Gaussian. ∇²I = I<sub>xx</sub> + I<sub>yy</sub>, kernel [0 1 0; 1 −4 1; 0 1 0].',
  kind: 'live',
  params: [
    { id: 'sigma', label: 'Pre-blur σ', type: 'range', min: 0, max: 4, step: 0.1, value: 1, unit: 'px' },
    { id: 'gain', label: 'Gain', type: 'range', min: 1, max: 32, step: 0.5, value: 8 },
    { id: 'show', label: 'Show', type: 'select', value: 'offset',
      options: [{ value: 'offset', label: '0.5 + ∇²I' }, { value: 'abs', label: '|∇²I|' }] },
  ],
  run(g, src, p) {
    const s = gaussian(g, grey(g, src), p.sigma);
    return g.pass(LAPLACE, { u_src: s, u_t: texel(s), u_gain: p.gain, u_abs: p.show === 'abs' ? 1 : 0 }, size(src));
  },
};

const DOG = `
uniform sampler2D u_a;
uniform sampler2D u_b;
uniform float u_gain;
uniform int u_abs;
void main() {
  float d = texture(u_a, v_uv).r - texture(u_b, v_uv).r;
  float o = u_abs == 1 ? abs(d) * u_gain : 0.5 + d * u_gain;
  fragColor = vec4(vec3(clamp(o, 0.0, 1.0)), 1.0);
}`;

export const dog = {
  id: 'dog', lecture: '4A', group: 'Edges', title: 'Difference of Gaussians',
  blurb: 'Subtracts a wider blur from a narrower one, keeping the detail between the two scales; it approximates the Laplacian of Gaussian. DoG = <i>G</i><sub>σ1</sub> * <i>I</i> − <i>G</i><sub>σ2</sub> * <i>I</i>.',
  kind: 'live',
  params: [
    { id: 's1', label: 'σ1', type: 'range', min: 0.5, max: 4, step: 0.1, value: 1, unit: 'px' },
    { id: 's2', label: 'σ2', type: 'range', min: 1, max: 8, step: 0.1, value: 2, unit: 'px' },
    { id: 'gain', label: 'Gain', type: 'range', min: 1, max: 32, step: 0.5, value: 8 },
    { id: 'show', label: 'Show', type: 'select', value: 'offset',
      options: [{ value: 'offset', label: '0.5 + DoG' }, { value: 'abs', label: '|DoG|' }] },
  ],
  run(g, src, p) {
    const gr = grey(g, src);
    const a = gaussian(g, gr, p.s1);
    const b = gaussian(g, gr, p.s2);
    return g.pass(DOG, { u_a: a, u_b: b, u_gain: p.gain, u_abs: p.show === 'abs' ? 1 : 0 }, size(src));
  },
};

// Canny. Gradients are Sobel 3×3 on the smoothed grey image in 0–255 units (as cv2.Canny, L2 norm),
// recomputed in the NMS pass so nothing signed has to be stored.
// Output: r = class (0 none, 0.5 weak, 1 strong), g = NMS magnitude / 1500, b = magnitude / 1500.
const CANNY_NMS = `
uniform sampler2D u_src;
uniform vec2 u_t;
uniform float u_low;
uniform float u_high;
${SOBEL_GLSL}
void main() {
  vec2 gc = sobel(vec2(0.0)) * 255.0;
  float m = length(gc);
  float a = mod(degrees(atan(gc.y, gc.x)) + 180.0, 180.0);
  vec2 n;
  if (a < 22.5 || a >= 157.5) n = vec2(1.0, 0.0);
  else if (a < 67.5) n = vec2(1.0, 1.0);
  else if (a < 112.5) n = vec2(0.0, 1.0);
  else n = vec2(-1.0, 1.0);
  float m1 = length(sobel(n) * 255.0);
  float m2 = length(sobel(-n) * 255.0);
  float nms = (m > m1 && m >= m2) ? m : 0.0;
  float cls = nms >= u_high ? 1.0 : (nms >= u_low ? 0.5 : 0.0);
  fragColor = vec4(cls, min(nms / 1500.0, 1.0), min(m / 1500.0, 1.0), 1.0);
}`;

const CANNY_HYST = `
uniform sampler2D u_src;
uniform vec2 u_t;
void main() {
  vec4 c = texture(u_src, v_uv);
  float cls = c.r;
  if (cls > 0.25 && cls < 0.75) {
    for (int j = -1; j <= 1; j++) {
      for (int i = -1; i <= 1; i++) {
        if (texture(u_src, v_uv + vec2(float(i), float(j)) * u_t).r > 0.75) cls = 1.0;
      }
    }
  }
  fragColor = vec4(cls, c.gba);
}`;

const CANNY_VIEW = `
uniform sampler2D u_sm;
uniform sampler2D u_n;
uniform int u_stage;
uniform float u_high;
void main() {
  if (u_stage == 0) { fragColor = vec4(vec3(texture(u_sm, v_uv).r), 1.0); return; }
  vec4 n = texture(u_n, v_uv);
  float scale = 1500.0 / (2.0 * u_high);
  if (u_stage == 1) { fragColor = vec4(vec3(clamp(n.b * scale, 0.0, 1.0)), 1.0); return; }
  if (u_stage == 2) { fragColor = vec4(vec3(clamp(n.g * scale, 0.0, 1.0)), 1.0); return; }
  if (u_stage == 3) {
    vec3 o = n.r > 0.75 ? vec3(1.0) : (n.r > 0.25 ? ACCENT : vec3(0.0));
    fragColor = vec4(o, 1.0); return;
  }
  fragColor = vec4(vec3(n.r > 0.75 ? 1.0 : 0.0), 1.0);
}`;

const STAGES = ['smooth', 'grad', 'nms', 'double', 'edges'];

export const canny = {
  id: 'canny', lecture: '4A', group: 'Edges', title: 'Canny',
  blurb: 'Smooth, take the gradient, keep only local maxima across the edge (non-maximum suppression), mark pixels above <i>high</i> as strong and between <i>low</i> and <i>high</i> as weak, then keep weak pixels only where they connect to strong ones (hysteresis).',
  kind: 'live',
  params: [
    { id: 'stage', label: 'Stage', type: 'select', value: 'edges',
      options: [{ value: 'smooth', label: 'Smoothed' }, { value: 'grad', label: '‖∇I‖' }, { value: 'nms', label: 'NMS' },
        { value: 'double', label: 'Double thr.' }, { value: 'edges', label: 'Edges' }] },
    { id: 'sigma', label: 'σ', type: 'range', min: 0.5, max: 4, step: 0.1, value: 1, unit: 'px' },
    { id: 'low', label: 'Low', type: 'range', min: 0, max: 500, step: 1, value: 50 },
    { id: 'high', label: 'High', type: 'range', min: 1, max: 600, step: 1, value: 150 },
  ],
  run(g, src, p, ctx) {
    const sm = gaussian(g, grey(g, src), p.sigma);
    const stage = Math.max(0, STAGES.indexOf(p.stage));
    const high = Math.max(p.high, 1);
    const low = Math.min(p.low, high);
    if (stage === 0) return g.pass(CANNY_VIEW, { u_sm: sm, u_n: sm, u_stage: 0, u_high: high }, size(src));
    const nms = g.pass(CANNY_NMS, { u_src: sm, u_t: texel(sm), u_low: low, u_high: high }, size(src, { filter: 'nearest' }));
    let n = nms;
    if (stage === 4) {
      const passes = ctx && ctx.still ? 64 : 8;
      const pp = g.pingpong(src.width, src.height, { filter: 'nearest' });
      let read = nms;
      for (let i = 0; i < passes; i++) {
        g.draw(CANNY_HYST, { u_src: read, u_t: texel(src) }, pp.write);
        read = pp.write;
        pp.swap();
      }
      n = read;
    }
    return g.pass(CANNY_VIEW, { u_sm: sm, u_n: n, u_stage: stage, u_high: high }, size(src));
  },
};

export default [gradient, laplacian, dog, canny];
