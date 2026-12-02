// 3B Filters: box, Gaussian, 3×3 kernels, subsampling.
import { size, box, gaussian, texel } from './common.js';

export const boxTech = {
  id: 'box', lecture: '3B', group: 'Filters', title: 'Box blur',
  blurb: 'Replaces each pixel by the mean of an n × n square around it, done as a horizontal then a vertical pass. <i>K</i> = (1/n²) · <b>1</b><sub>n×n</sub>.',
  kind: 'live',
  params: [{ id: 'size', label: 'Size n', type: 'range', min: 3, max: 15, step: 2, value: 7, unit: 'px' }],
  run(g, src, p) { return box(g, src, p.size); },
};

export const gaussTech = {
  id: 'gaussian', lecture: '3B', group: 'Filters', title: 'Gaussian blur',
  blurb: 'A weighted mean with Gaussian weights, separable into two 1-D passes; the kernel radius is ⌈3σ⌉. <i>G</i><sub>σ</sub>(x) ∝ exp(−x² / 2σ²).',
  kind: 'live',
  params: [{ id: 'sigma', label: 'σ', type: 'range', min: 0.5, max: 6, step: 0.1, value: 2, unit: 'px' }],
  run(g, src, p) { return gaussian(g, src, p.sigma); },
};

const CONV3 = `
uniform sampler2D u_src;
uniform vec2 u_t;
uniform float u_k[9];
uniform int u_disp;   // 0 clamp, 1 add 0.5, 2 absolute value
uniform int u_grey;
void main() {
  vec3 a = vec3(0.0);
  for (int j = 0; j < 3; j++) {
    for (int i = 0; i < 3; i++) {
      vec3 c = texture(u_src, v_uv + vec2(float(i - 1), float(j - 1)) * u_t).rgb;
      if (u_grey == 1) c = vec3(luma(c));
      a += u_k[j * 3 + i] * c;
    }
  }
  vec3 o = u_disp == 1 ? a + 0.5 : (u_disp == 2 ? abs(a) : a);
  fragColor = vec4(clamp(o, 0.0, 1.0), 1.0);
}`;

export const KERNEL_PRESETS = {
  identity: [0, 0, 0, 0, 1, 0, 0, 0, 0],
  sharpen: [0, -1, 0, -1, 5, -1, 0, -1, 0],
  highpass: [-1, -1, -1, -1, 8, -1, -1, -1, -1],
  emboss: [-2, -1, 0, -1, 1, 1, 0, 1, 2],
  sobelx: [-1, 0, 1, -2, 0, 2, -1, 0, 1],
  sobely: [-1, -2, -1, 0, 0, 0, 1, 2, 1],
  box: [1, 1, 1, 1, 1, 1, 1, 1, 1],
};

export const kernelTech = {
  id: 'kernel', lecture: '3B', group: 'Filters', title: 'Kernel zoo',
  blurb: 'Correlates the image with any 3 × 3 kernel: each output pixel is the weighted sum of its 3 × 3 neighbourhood. <i>J</i>(x, y) = Σ<sub>u,v</sub> <i>K</i>(u, v) <i>I</i>(x + u, y + v).',
  kind: 'live',
  params: [
    { id: 'k', label: 'Kernel', type: 'kernel3', value: KERNEL_PRESETS.sharpen.slice(),
      presets: [
        { label: 'Identity', value: KERNEL_PRESETS.identity }, { label: 'Sharpen', value: KERNEL_PRESETS.sharpen },
        { label: 'High-pass', value: KERNEL_PRESETS.highpass }, { label: 'Emboss', value: KERNEL_PRESETS.emboss },
        { label: 'Sobel x', value: KERNEL_PRESETS.sobelx }, { label: 'Sobel y', value: KERNEL_PRESETS.sobely },
        { label: 'Box', value: KERNEL_PRESETS.box },
      ] },
    { id: 'norm', label: 'Normalise (÷ sum)', type: 'toggle', value: true },
    { id: 'disp', label: 'Show', type: 'select', value: 'auto',
      options: [{ value: 'auto', label: 'Auto' }, { value: 'clamp', label: 'Clamp' },
        { value: 'offset', label: '+ 0.5' }, { value: 'abs', label: '|J|' }] },
    { id: 'grey', label: 'Grey', type: 'toggle', value: false },
  ],
  run(g, src, p) {
    const k = p.k.slice();
    const sum = k.reduce((a, b) => a + b, 0);
    if (p.norm && Math.abs(sum) > 1e-6) for (let i = 0; i < 9; i++) k[i] /= sum;
    let disp = { clamp: 0, offset: 1, abs: 2 }[p.disp];
    if (disp === undefined) disp = Math.abs(sum) < 1e-6 ? 1 : 0;
    return g.pass(CONV3, { u_src: src, u_t: texel(src), u_k: new Float32Array(k), u_disp: disp, u_grey: p.grey ? 1 : 0 }, size(src));
  },
};

// Keep one pixel out of every f × f block (no averaging), then show it with nearest-neighbour upsampling.
const SUB = `
uniform sampler2D u_src;
uniform int u_f;
void main() {
  ivec2 s = textureSize(u_src, 0);
  ivec2 q = min(ivec2(gl_FragCoord.xy) * u_f + u_f / 2, s - 1);
  fragColor = vec4(texelFetch(u_src, q, 0).rgb, 1.0);
}`;
const UP = `
uniform sampler2D u_small;
uniform int u_f;
void main() {
  ivec2 s = textureSize(u_small, 0);
  fragColor = vec4(texelFetch(u_small, min(ivec2(gl_FragCoord.xy) / u_f, s - 1), 0).rgb, 1.0);
}`;

export const subsample = {
  id: 'subsample', lecture: '3B', group: 'Filters', title: 'Subsampling',
  blurb: 'Keeps every f-th pixel in each direction. Without a blur first, fine detail folds into false coarse patterns (aliasing); a Gaussian with σ = f/2 removes it before sampling.',
  kind: 'live',
  params: [
    { id: 'f', label: 'Factor f', type: 'range', min: 2, max: 16, step: 1, value: 4 },
    { id: 'pre', label: 'Blur first', type: 'toggle', value: false },
  ],
  run(g, src, p) {
    const f = Math.max(1, Math.round(p.f));
    const base = p.pre ? gaussian(g, src, f / 2) : src;
    const small = g.pass(SUB, { u_src: base, u_f: f }, { width: Math.ceil(src.width / f), height: Math.ceil(src.height / f), filter: 'nearest' });
    return g.pass(UP, { u_small: small, u_f: f }, size(src));
  },
};

export default [boxTech, gaussTech, kernelTech, subsample];
