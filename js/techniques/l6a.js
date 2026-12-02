// 6A Pinhole camera: radial lens distortion.
import { size } from './common.js';

// Normalised coordinates: origin at the image centre, unit length = half the image diagonal
// (so r = 1 at the corners), y down.
const RADIAL = `
uniform sampler2D u_src;
uniform vec2 u_size;
uniform float u_k1;
uniform float u_k2;
uniform int u_mode;   // 0 distort (apply the model), 1 undistort (invert it)
uniform int u_grid;
float halfDiag() { return 0.5 * length(u_size); }
vec2 toN(vec2 px) { return (px - 0.5 * u_size) / halfDiag(); }
vec2 toPx(vec2 n) { return n * halfDiag() + 0.5 * u_size; }
float F(vec2 x) { float r2 = dot(x, x); return max(1.0 + u_k1 * r2 + u_k2 * r2 * r2, 0.05); }
void main() {
  vec2 n = toN(v_uv * u_size);
  vec2 s;
  if (u_mode == 1) {
    // output pixel is undistorted x; read the distorted input at x_d = x F(x)
    s = n * F(n);
  } else {
    // output pixel is distorted x_d; find x with x F(x) = x_d by fixed-point iteration
    vec2 x = n;
    for (int i = 0; i < 20; i++) x = n / F(x);
    s = x;
  }
  vec2 spx = toPx(s);
  vec2 uv = spx / u_size;
  bool inside = all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)));
  vec3 c = inside ? texture(u_src, uv).rgb : vec3(0.0);
  // grid of straight lines in the sampled (input) image, every 1/8 of the image height
  vec2 q = (spx - 0.5 * u_size) / (u_size.y / 8.0);
  vec2 w = max(fwidth(q), vec2(1e-4));
  vec2 d = abs(fract(q + 0.5) - 0.5) / w;
  float line = 1.0 - smoothstep(0.5, 1.5, min(d.x, d.y));
  if (u_grid == 1 && inside) c = mix(c, ACCENT, 0.9 * line);
  fragColor = vec4(c, 1.0);
}`;

export const radial = {
  id: 'radial', lecture: '6A', group: 'Pinhole', title: 'Radial distortion',
  blurb: 'Real lenses bend straight lines: points move along the radius by a factor that grows with distance from the centre. <b>x</b><sub>d</sub> = <b>x</b> (1 + κ<sub>1</sub> r² + κ<sub>2</sub> r⁴), with <b>x</b> measured from the image centre in units of half the image diagonal (r = 1 at the corners). κ<sub>1</sub> &lt; 0: barrel; κ<sub>1</sub> &gt; 0: pincushion.',
  kind: 'live',
  params: [
    { id: 'mode', label: 'Mode', type: 'select', value: 'distort',
      options: [{ value: 'distort', label: 'Distort' }, { value: 'undistort', label: 'Undistort' }] },
    { id: 'k1', label: 'κ1', type: 'range', min: -0.6, max: 0.6, step: 0.01, value: -0.25 },
    { id: 'k2', label: 'κ2', type: 'range', min: -0.6, max: 0.6, step: 0.01, value: 0 },
    { id: 'grid', label: 'Grid', type: 'toggle', value: true },
  ],
  run(g, src, p) {
    return g.pass(RADIAL, {
      u_src: src, u_size: [src.width, src.height], u_k1: p.k1, u_k2: p.k2,
      u_mode: p.mode === 'undistort' ? 1 : 0, u_grid: p.grid ? 1 : 0,
    }, size(src));
  },
};

export default [radial];
