// Shared GPU building blocks for technique modules. Everything here only talks to the
// wrapper `g` it is given, so it works in any WebGL2 context.

export const MAX_R = 24; // largest separable kernel radius (σ up to 8)

/** {width, height} of a texture-like, merged with extra target options. */
export const size = (t, o) => ({ width: t.width, height: t.height, ...(o || {}) });

export const GREY = `
uniform sampler2D u_src;
void main() { float y = luma(texture(u_src, v_uv).rgb); fragColor = vec4(y, y, y, 1.0); }`;

// Separable 1-D Gaussian or box filter. Weights are normalised, so it is also correct
// on packS/packU-encoded data (the encoding is affine).
export const SEP = `
uniform sampler2D u_src;
uniform vec2 u_dir;     // one texel step along the filter direction
uniform float u_sigma;
uniform int u_r;        // radius in texels
uniform int u_box;      // 1 = box weights
#define MAX_R ${MAX_R}
void main() {
  vec4 acc = vec4(0.0);
  float wsum = 0.0;
  for (int i = -MAX_R; i <= MAX_R; i++) {
    if (i < -u_r || i > u_r) continue;
    float x = float(i);
    float w = u_box == 1 ? 1.0 : exp(-x * x / (2.0 * u_sigma * u_sigma));
    acc += w * texture(u_src, v_uv + x * u_dir);
    wsum += w;
  }
  fragColor = acc / wsum;
}`;

/** Grey (BT.601 luma in r, g and b). */
export function grey(g, src) {
  return g.pass(GREY, { u_src: src }, size(src));
}

/** Separable Gaussian blur with radius ceil(3σ). σ <= 0 returns src unchanged. */
export function gaussian(g, src, sigma) {
  if (!(sigma > 0)) return src;
  const r = Math.min(MAX_R, Math.max(1, Math.ceil(3 * sigma)));
  const h = g.pass(SEP, { u_src: src, u_dir: [1 / src.width, 0], u_sigma: sigma, u_r: r, u_box: 0 }, size(src));
  return g.pass(SEP, { u_src: h, u_dir: [0, 1 / src.height], u_sigma: sigma, u_r: r, u_box: 0 }, size(src));
}

/** Separable box filter of odd width `n`. */
export function box(g, src, n) {
  const r = Math.min(MAX_R, Math.max(0, (n - 1) >> 1));
  if (r === 0) return src;
  const h = g.pass(SEP, { u_src: src, u_dir: [1 / src.width, 0], u_sigma: 1, u_r: r, u_box: 1 }, size(src));
  return g.pass(SEP, { u_src: h, u_dir: [0, 1 / src.height], u_sigma: 1, u_r: r, u_box: 1 }, size(src));
}

// GLSL snippet: 3×3 Sobel on channel r of u_src at offset o (in texels), y pointing down.
// Returns (gx, gy) with OpenCV's un-normalised Sobel weights.
export const SOBEL_GLSL = `
float I_(vec2 o) { return texture(u_src, v_uv + o * u_t).r; }
vec2 sobel(vec2 c) {
  float a = I_(c + vec2(-1.0, -1.0)), b = I_(c + vec2(0.0, -1.0)), d = I_(c + vec2(1.0, -1.0));
  float e = I_(c + vec2(-1.0, 0.0)),                                f = I_(c + vec2(1.0, 0.0));
  float h = I_(c + vec2(-1.0, 1.0)), k = I_(c + vec2(0.0, 1.0)),  m = I_(c + vec2(1.0, 1.0));
  return vec2((d + 2.0 * f + m) - (a + 2.0 * e + h), (h + 2.0 * k + m) - (a + 2.0 * b + d));
}`;

export const texel = (t) => [1 / t.width, 1 / t.height];
