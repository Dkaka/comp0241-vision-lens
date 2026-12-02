// 2A Camera: gamma, Bayer mosaic and demosaicing.
import { size } from './common.js';

const GAMMA = `
uniform sampler2D u_src;
uniform float u_e;
void main() {
  vec3 c = texture(u_src, v_uv).rgb;
  fragColor = vec4(pow(max(c, vec3(0.0)), vec3(u_e)), 1.0);
}`;

export const gamma = {
  id: 'gamma', lecture: '2A', group: 'Camera', title: 'Gamma',
  blurb: 'Raises every normalised intensity to a power: γ &gt; 1 darkens the mid-tones, γ &lt; 1 brightens them. <i>I</i><sub>out</sub> = <i>I</i><sup>γ</sup> or <i>I</i><sup>1/γ</sup>, with <i>I</i> in [0, 1].',
  kind: 'live',
  params: [
    { id: 'gamma', label: 'γ', type: 'range', min: 0.33, max: 3, step: 0.01, value: 2.2 },
    { id: 'dir', label: 'Apply', type: 'select', value: 'pow',
      options: [{ value: 'pow', label: 'I<sup>γ</sup>' }, { value: 'inv', label: 'I<sup>1/γ</sup>' }] },
  ],
  run(g, src, p) {
    const e = p.dir === 'inv' ? 1 / p.gamma : p.gamma;
    return g.pass(GAMMA, { u_src: src, u_e: e }, size(src));
  },
};

// Sensor-resolution mosaic, RGGB: (even, even) = R, (odd, odd) = B, else G. Row 0 is the top row.
const MOSAIC = `
uniform sampler2D u_src;
void main() {
  ivec2 q = ivec2(gl_FragCoord.xy);
  vec3 c = texture(u_src, v_uv).rgb;
  int px = q.x & 1, py = q.y & 1;
  float v = (px == 0 && py == 0) ? c.r : ((px == 1 && py == 1) ? c.b : c.g);
  fragColor = vec4(v, v, v, 1.0);
}`;

// Bilinear demosaic of the RGGB mosaic. Edges mirror by two so the colour pattern is kept.
const DEMOSAIC = `
uniform sampler2D u_m;
float M(ivec2 p) {
  ivec2 s = textureSize(u_m, 0);
  p.x = p.x < 0 ? -p.x : (p.x >= s.x ? 2 * s.x - 2 - p.x : p.x);
  p.y = p.y < 0 ? -p.y : (p.y >= s.y ? 2 * s.y - 2 - p.y : p.y);
  p = clamp(p, ivec2(0), s - 1);
  return texelFetch(u_m, p, 0).r;
}
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int px = p.x & 1, py = p.y & 1;
  float c = M(p);
  float l = M(p + ivec2(-1, 0)), r = M(p + ivec2(1, 0)), u = M(p + ivec2(0, -1)), d = M(p + ivec2(0, 1));
  float crs = 0.25 * (l + r + u + d);
  float diag = 0.25 * (M(p + ivec2(-1, -1)) + M(p + ivec2(1, -1)) + M(p + ivec2(-1, 1)) + M(p + ivec2(1, 1)));
  float hor = 0.5 * (l + r), ver = 0.5 * (u + d);
  vec3 rgb;
  if (px == 0 && py == 0) rgb = vec3(c, crs, diag);
  else if (px == 1 && py == 1) rgb = vec3(diag, crs, c);
  else if (py == 0) rgb = vec3(hor, c, ver);
  else rgb = vec3(ver, c, hor);
  fragColor = vec4(rgb, 1.0);
}`;

const BAYER_VIEW = `
uniform sampler2D u_m;
uniform sampler2D u_d;
uniform sampler2D u_src;
uniform int u_cell;
uniform int u_view;
void main() {
  if (u_view == 3) { fragColor = vec4(texture(u_src, v_uv).rgb, 1.0); return; }
  ivec2 s = textureSize(u_m, 0);
  ivec2 q = min(ivec2(gl_FragCoord.xy) / u_cell, s - 1);
  if (u_view == 2) { fragColor = vec4(texelFetch(u_d, q, 0).rgb, 1.0); return; }
  float v = texelFetch(u_m, q, 0).r;
  if (u_view == 0) { fragColor = vec4(v, v, v, 1.0); return; }
  int px = q.x & 1, py = q.y & 1;
  vec3 col = (px == 0 && py == 0) ? vec3(v, 0.0, 0.0) : ((px == 1 && py == 1) ? vec3(0.0, 0.0, v) : vec3(0.0, v, 0.0));
  fragColor = vec4(col, 1.0);
}`;

const VIEWS = ['grey', 'colour', 'demosaic', 'original'];

export const bayer = {
  id: 'bayer', lecture: '2A', group: 'Camera', title: 'Bayer mosaic',
  blurb: 'Each photosite records one colour through an RGGB filter; the two missing colours are interpolated from neighbours. Bilinear: the average of the nearest 2 or 4 photosites of that colour.',
  kind: 'live',
  params: [
    { id: 'view', label: 'View', type: 'select', value: 'colour',
      options: [{ value: 'grey', label: 'Mosaic' }, { value: 'colour', label: 'Coloured' },
        { value: 'demosaic', label: 'Demosaiced' }, { value: 'original', label: 'Original' }] },
    { id: 'cell', label: 'Photosite size', type: 'range', min: 1, max: 8, step: 1, value: 4, unit: 'px' },
  ],
  run(g, src, p) {
    const cell = Math.max(1, Math.round(p.cell));
    const sw = Math.ceil(src.width / cell), sh = Math.ceil(src.height / cell);
    const m = g.pass(MOSAIC, { u_src: src }, { width: sw, height: sh, filter: 'nearest' });
    const d = g.pass(DEMOSAIC, { u_m: m }, { width: sw, height: sh, filter: 'nearest' });
    return g.pass(BAYER_VIEW, { u_m: m, u_d: d, u_src: src, u_cell: cell, u_view: Math.max(0, VIEWS.indexOf(p.view)) }, size(src));
  },
};

export default [gamma, bayer];
