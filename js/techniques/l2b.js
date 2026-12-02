// 2B Histograms: threshold, linear stretch, histogram, equalisation, automatic contrast.
import { size } from './common.js';
import { histograms, equaliseLUT, autoContrastLUT, lutRGBA } from '../hist.js';

const HIST_W = 160; // width of the read-back image used for histograms

const THRESH = `
uniform sampler2D u_src;
uniform float u_t;
void main() {
  float y = floor(luma(texture(u_src, v_uv).rgb) * 255.0 + 0.5);
  float b = y > u_t ? 1.0 : 0.0;
  fragColor = vec4(b, b, b, 1.0);
}`;

export const threshold = {
  id: 'threshold', lecture: '2B', group: 'Histograms', title: 'Threshold',
  blurb: 'Every pixel brighter than T becomes white, every other pixel black. <i>B</i>(x, y) = 1 if <i>I</i>(x, y) &gt; T, else 0, on the grey image (0–255).',
  kind: 'live',
  params: [{ id: 'thr', label: 'T', type: 'range', min: 0, max: 255, step: 1, value: 128 }],
  wantsHist: true,
  run(g, src, p) { return g.pass(THRESH, { u_src: src, u_t: p.thr }, size(src)); },
};

const STRETCH = `
uniform sampler2D u_src;
uniform float u_lo;
uniform float u_hi;
uniform int u_grey;
void main() {
  vec3 c = texture(u_src, v_uv).rgb;
  if (u_grey == 1) c = vec3(luma(c));
  vec3 o = clamp((c * 255.0 - u_lo) / max(u_hi - u_lo, 1.0), 0.0, 1.0);
  fragColor = vec4(o, 1.0);
}`;

export const stretch = {
  id: 'stretch', lecture: '2B', group: 'Histograms', title: 'Linear stretch',
  blurb: 'An intensity window: levels below <i>a</i> go to 0, above <i>b</i> to 255, and the range between is spread linearly. <i>I</i>′ = 255 (<i>I</i> − <i>a</i>) / (<i>b</i> − <i>a</i>), clipped to [0, 255].',
  kind: 'live',
  params: [
    { id: 'lo', label: 'Low a', type: 'range', min: 0, max: 254, step: 1, value: 50 },
    { id: 'hi', label: 'High b', type: 'range', min: 1, max: 255, step: 1, value: 200 },
    { id: 'grey', label: 'Grey', type: 'toggle', value: false },
  ],
  wantsHist: true,
  run(g, src, p) {
    const lo = Math.min(p.lo, p.hi - 1);
    return g.pass(STRETCH, { u_src: src, u_lo: lo, u_hi: Math.max(p.hi, lo + 1), u_grey: p.grey ? 1 : 0 }, size(src));
  },
};

const IDENT = `
uniform sampler2D u_src;
uniform int u_grey;
void main() { vec3 c = texture(u_src, v_uv).rgb; fragColor = vec4(u_grey == 1 ? vec3(luma(c)) : c, 1.0); }`;

export const histogram = {
  id: 'histogram', lecture: '2B', group: 'Histograms', title: 'Histogram',
  blurb: 'Counts how many pixels have each grey level 0–255; the cumulative curve is the running total, scaled to 1. <i>h</i>(<i>i</i>) = #{pixels with <i>I</i> = <i>i</i>}, <i>c</i>(<i>i</i>) = Σ<sub>j≤i</sub> <i>h</i>(<i>j</i>) / <i>N</i>.',
  kind: 'live',
  params: [{ id: 'grey', label: 'Grey', type: 'toggle', value: false }],
  wantsHist: true,
  run(g, src, p) { return g.pass(IDENT, { u_src: src, u_grey: p.grey ? 1 : 0 }, size(src)); },
};

// Apply a 256-entry LUT. mode 0: grey output; 1: luma only (colour kept); 2: each channel separately.
const APPLY_LUT = `
uniform sampler2D u_src;
uniform sampler2D u_lut;
uniform float u_s;
uniform int u_mode;
vec4 L(float v) { return texture(u_lut, vec2((v * 255.0 + 0.5) / 256.0, 0.5)); }
void main() {
  vec3 c = texture(u_src, v_uv).rgb;
  vec3 o;
  if (u_mode == 2) {
    o = vec3(L(c.r).r, L(c.g).g, L(c.b).b);
  } else {
    float y = luma(c);
    float y2 = L(y).r;
    if (u_mode == 0) { c = vec3(y); o = vec3(y2); }
    else o = clamp(c + (y2 - y), 0.0, 1.0);
  }
  fragColor = vec4(mix(c, o, u_s), 1.0);
}`;

const MODES = ['grey', 'luma', 'rgb'];
const MODE_OPTS = [{ value: 'grey', label: 'Grey' }, { value: 'luma', label: 'Luma' }, { value: 'rgb', label: 'RGB' }];

function lutFor(g, src, mode, make) {
  const small = g.read(src, HIST_W, Math.max(1, Math.round(HIST_W * src.height / src.width)));
  const h = histograms(small.data);
  return mode === 'rgb' ? lutRGBA(make(h.r), make(h.g), make(h.b)) : lutRGBA(make(h.grey));
}

export const equalise = {
  id: 'equalise', lecture: '2B', group: 'Histograms', title: 'Equalisation',
  blurb: 'Maps each grey level through the cumulative histogram so the output levels are spread evenly. <i>I</i>′ = round(255 (<i>c</i>(<i>I</i>) − <i>c</i><sub>min</sub>) / (1 − <i>c</i><sub>min</sub>)).',
  kind: 'live',
  params: [
    { id: 'strength', label: 'Strength', type: 'range', min: 0, max: 1, step: 0.05, value: 1 },
    { id: 'mode', label: 'Apply to', type: 'select', value: 'grey', options: MODE_OPTS },
  ],
  wantsHist: true,
  run(g, src, p) {
    const lut = g.dataTexture('l2b.eq', 256, 1, lutFor(g, src, p.mode, equaliseLUT), { filter: 'linear' });
    return g.pass(APPLY_LUT, { u_src: src, u_lut: lut, u_s: p.strength, u_mode: MODES.indexOf(p.mode) }, size(src));
  },
};

export const autocontrast = {
  id: 'autocontrast', lecture: '2B', group: 'Histograms', title: 'Automatic contrast',
  blurb: 'A linear stretch whose limits come from the histogram: <i>a</i> and <i>b</i> are the levels that cut off p % of the pixels at the dark and at the bright end.',
  kind: 'live',
  params: [
    { id: 'clip', label: 'Clip p', type: 'range', min: 0, max: 5, step: 0.1, value: 1, unit: '%' },
    { id: 'mode', label: 'Apply to', type: 'select', value: 'luma', options: MODE_OPTS },
  ],
  wantsHist: true,
  run(g, src, p) {
    const lut = g.dataTexture('l2b.ac', 256, 1, lutFor(g, src, p.mode, (h) => autoContrastLUT(h, p.clip)), { filter: 'linear' });
    return g.pass(APPLY_LUT, { u_src: src, u_lut: lut, u_s: 1, u_mode: MODES.indexOf(p.mode) }, size(src));
  },
};

export default [histogram, threshold, stretch, equalise, autocontrast];
