// WebGL side of the AR mode. Owns a separate, XR-compatible WebGL2 context wrapped with
// wrapGL(), so every technique runs unchanged (programs are cached per wrapper).
// No DOM beyond creating the (unattached) canvas.
//
// Texture conventions used here
//   'xr.work'   camera image at the working size, shell convention (texel row 0 = image top).
//               It covers the view exactly (camera image is aligned with the view), so its
//               v_uv equals the view UV (top-left origin).
//   'xr.depth'  RGBA32F, r = metres, texel row 0 = depth buffer row 0 (no flip), sampled at
//               normDepthBufferFromNormView * viewUV (xrmath.depthBufferUV).
//   'xr.dwork'  depth resampled to the working size (packU, range DEPTH_RANGE m).
// The final pass draws into the XR layer's framebuffer at the view's viewport; there v_uv has
// a bottom-left origin, so view UV = (v_uv.x, 1 - v_uv.y).

import { wrapGL } from '../gl.js';
import { SOBEL_GLSL, size, texel } from '../techniques/common.js';

export const DEPTH_RANGE = 10.0;

const CAM_COPY = `
uniform sampler2D u_cam;
uniform int u_flip;
void main() {
  vec2 uv = v_uv;
  if (u_flip == 1) uv.y = 1.0 - uv.y;
  fragColor = vec4(texture(u_cam, uv).rgb, 1.0);
}`;

// shared depth lookup (view UV -> metres; 0 = invalid)
const DEPTH_GLSL = `
uniform sampler2D u_depth;
uniform mat4 u_M;
uniform int u_flipIn;   // debug: feed a bottom-left-origin view UV
uniform int u_flipOut;  // debug: flip the buffer rows
float depthAt(vec2 viewUV) {
  vec2 vv = viewUV;
  if (u_flipIn == 1) vv.y = 1.0 - vv.y;
  vec4 b = u_M * vec4(vv, 0.0, 1.0);
  vec2 t = b.xy / b.w;
  if (u_flipOut == 1) t.y = 1.0 - t.y;
  if (any(lessThan(t, vec2(0.0))) || any(greaterThan(t, vec2(1.0)))) return 0.0;
  return texture(u_depth, t).r;
}`;

const DEPTH_WORK = `
${DEPTH_GLSL}
void main() {
  float d = depthAt(v_uv);
  fragColor = packU(vec4(d, d > 0.0 ? 1.0 : 0.0, 0.0, 1.0), ${DEPTH_RANGE.toFixed(1)});
}`;

// Polynomial approximation of the Turbo colour map (Google AI blog, 2019)
const TURBO = `
vec3 turbo(float x) {
  x = clamp(x, 0.0, 1.0);
  const vec4 kR = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
  const vec4 kG = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
  const vec4 kB = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
  const vec2 kR2 = vec2(-152.94239396, 59.28637943);
  const vec2 kG2 = vec2(4.27729857, 2.82956604);
  const vec2 kB2 = vec2(-89.90310912, 27.34824973);
  vec4 v4 = vec4(1.0, x, x * x, x * x * x);
  vec2 v2 = v4.zw * v4.z;
  return vec3(dot(v4, kR) + dot(v2, kR2), dot(v4, kG) + dot(v2, kG2), dot(v4, kB) + dot(v2, kB2));
}`;

const DEPTH_VIEW = `
uniform sampler2D u_cam;
uniform sampler2D u_dw;
uniform float u_max;
${TURBO}
void main() {
  vec4 d = unpackU(texture(u_dw, v_uv), ${DEPTH_RANGE.toFixed(1)});
  vec3 cam = texture(u_cam, v_uv).rgb;
  vec3 c = d.y > 0.5 ? turbo(d.x / u_max) : vec3(luma(cam) * 0.35);
  fragColor = vec4(c, 1.0);
}`;

const DEPTH_THRESH = `
uniform sampler2D u_cam;
uniform sampler2D u_dw;
uniform float u_near, u_far;
void main() {
  vec4 d = unpackU(texture(u_dw, v_uv), ${DEPTH_RANGE.toFixed(1)});
  vec3 cam = texture(u_cam, v_uv).rgb;
  bool inside = d.y > 0.5 && d.x >= u_near && d.x <= u_far;
  vec3 c = inside ? mix(cam, ACCENT, 0.55) : cam * 0.6;
  fragColor = vec4(c, 1.0);
}`;

const DEPTH_GATE = `
uniform sampler2D u_cam;
uniform sampler2D u_proc;
uniform sampler2D u_dw;
uniform float u_dist;
uniform int u_nearer;
void main() {
  vec4 d = unpackU(texture(u_dw, v_uv), ${DEPTH_RANGE.toFixed(1)});
  bool sel = d.y > 0.5 && (u_nearer == 1 ? d.x < u_dist : d.x > u_dist);
  fragColor = vec4(sel ? texture(u_proc, v_uv).rgb : texture(u_cam, v_uv).rgb, 1.0);
}`;

// Sobel magnitude of luma (channel r of a grey image) or of depth (relative: |grad Z| / Z)
const SOBEL_LUMA = `
uniform sampler2D u_src;
uniform vec2 u_t;
${SOBEL_GLSL}
void main() {
  vec2 g = sobel(vec2(0.0));
  fragColor = vec4(vec3(length(g) / 4.0), 1.0);
}`;

const SOBEL_DEPTH = `
uniform sampler2D u_src;
uniform vec2 u_t;
float D_(vec2 o) { return unpackU(texture(u_src, v_uv + o * u_t), ${DEPTH_RANGE.toFixed(1)}).x; }
void main() {
  float a = D_(vec2(-1,-1)), b = D_(vec2(0,-1)), c = D_(vec2(1,-1));
  float e = D_(vec2(-1, 0)),                     f = D_(vec2(1, 0));
  float h = D_(vec2(-1, 1)), k = D_(vec2(0, 1)), m = D_(vec2(1, 1));
  float z = D_(vec2(0.0));
  float mn = min(min(min(a, b), min(c, e)), min(min(f, h), min(k, m)));
  if (z <= 0.0 || mn <= 0.0) { fragColor = vec4(0.0, 0.0, 0.0, 1.0); return; }
  vec2 g = vec2((c + 2.0 * f + m) - (a + 2.0 * e + h), (h + 2.0 * k + m) - (a + 2.0 * b + c));
  fragColor = vec4(vec3(length(g) / (8.0 * z)), 1.0);
}`;

const EDGES = `
uniform sampler2D u_cam;
uniform sampler2D u_ei;
uniform sampler2D u_ed;
uniform float u_gainI, u_gainD;
uniform int u_split;   // 0 overlay, 1 split (left intensity, right depth)
uniform float u_at;    // split position (view u)
void main() {
  float ei = clamp(texture(u_ei, v_uv).r * u_gainI, 0.0, 1.0);
  float ed = clamp(texture(u_ed, v_uv).r * u_gainD, 0.0, 1.0);
  vec3 base = texture(u_cam, v_uv).rgb * 0.3;
  vec3 c;
  if (u_split == 1) {
    c = v_uv.x < u_at ? mix(base, vec3(1.0), ei) : mix(base, ACCENT, ed);
    if (abs(v_uv.x - u_at) < 0.002) c = vec3(1.0);
  } else {
    c = mix(base, vec3(1.0), ei);
    c = mix(c, ACCENT, ed);
  }
  fragColor = vec4(c, 1.0);
}`;

// Final pass into the XR layer.
const COMPOSITE = `
uniform sampler2D u_orig;
uniform sampler2D u_proc;
uniform sampler2D u_w0;
uniform sampler2D u_w1;
uniform sampler2D u_w2;
uniform sampler2D u_w3;
uniform float u_wipe;     // view u of the compare line, or -1
uniform int u_nq;         // number of lens windows (0..4); > 0 replaces the proc/wipe logic
uniform vec2 u_q[16];     // window corners (view UV), 4 per window, TL TR BR BL
uniform int u_sel;        // index of the selected window (accent outline), or -1
uniform vec2 u_lw;        // outline half-widths in framebuffer px: x = other windows (white), y = selected (accent)
uniform vec3 u_ret;       // reticle (view UV, valid)
uniform float u_alpha;    // output alpha (1 with a camera image, < 1 for overlay-only)
uniform vec2 u_outSize;

float cr(vec2 a, vec2 b, vec2 p) { return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x); }
bool inQuad(vec2 p, int k, out float edge) {
  vec2 s = u_outSize;
  float pos = 0.0, neg = 0.0;
  edge = 1e9;
  for (int i = 0; i < 4; i++) {
    vec2 a = u_q[k * 4 + i], b = u_q[k * 4 + (i + 1) % 4];
    float c = cr(a, b, p);
    if (c > 0.0) pos += 1.0; else if (c < 0.0) neg += 1.0;
    vec2 A = a * s, B = b * s, P = p * s;
    vec2 ab = B - A;
    float t = clamp(dot(P - A, ab) / max(dot(ab, ab), 1e-6), 0.0, 1.0);
    edge = min(edge, length(P - (A + t * ab)));
  }
  return pos == 0.0 || neg == 0.0;
}

void main() {
  vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
  vec3 orig = texture(u_orig, uv).rgb;
  vec3 c;
  float a = u_alpha;
  if (u_nq > 0) {
    c = orig;
    float eSel = 1e9;
    for (int k = 0; k < 4; k++) {
      if (k >= u_nq) break;
      float e;
      bool ins = inQuad(uv, k, e);
      if (ins) {
        c = k == 0 ? texture(u_w0, uv).rgb : k == 1 ? texture(u_w1, uv).rgb : k == 2 ? texture(u_w2, uv).rgb : texture(u_w3, uv).rgb;
        a = 1.0;
      }
      if (k == u_sel) eSel = e;
      else if (e < u_lw.x) { c = vec3(1.0); a = 1.0; }
    }
    // the selected window's outline is drawn last, so it stays on top of overlapping windows
    if (eSel < u_lw.y) { c = ACCENT; a = 1.0; }
  } else {
    c = uv.x < u_wipe ? orig : texture(u_proc, uv).rgb;
    if (u_wipe >= 0.0 && abs(uv.x - u_wipe) * u_outSize.x < 1.5) c = vec3(1.0);
  }
  if (u_ret.z > 0.5) {
    float r = length((uv - u_ret.xy) * u_outSize);
    float ring = abs(r - 22.0);
    if (ring < 1.5) { c = vec3(1.0); a = 1.0; }
    else if (ring < 3.0) { c = vec3(0.0); a = 1.0; }
  }
  fragColor = vec4(c * a, a);
}`;

/**
 * Create the XR renderer: an offscreen canvas with an xrCompatible WebGL2 context.
 * Returns null if WebGL2 is unavailable.
 */
export function createXRRenderer({ forceRGBA8 = false } = {}) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 1;
  const gl = canvas.getContext('webgl2', {
    xrCompatible: true, alpha: true, antialias: false, depth: false, stencil: false,
    premultipliedAlpha: true, preserveDrawingBuffer: false, powerPreference: 'high-performance',
  });
  if (!gl) return null;
  const g = wrapGL(gl, { forceRGBA8 });
  const sampler = gl.createSampler();
  gl.samplerParameteri(sampler, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.samplerParameteri(sampler, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.samplerParameteri(sampler, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.samplerParameteri(sampler, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  let readFbo = null;
  const blank = () => g.dataTexture('xr.blank', 1, 1, new Uint8Array([0, 0, 0, 255]));
  let depthRGBA = null;

  const r = { canvas, gl, g };

  /** Make sure the context is XR compatible (it was created so; this also covers a restored context). */
  r.makeCompatible = async () => { if (gl.makeXRCompatible) await gl.makeXRCompatible(); };

  /**
   * Copy the opaque camera texture into 'xr.work' at ww x wh (shell convention).
   * method 'sample' draws it with a sampler object (no texParameter changes on the opaque
   * texture); 'blit' attaches it to a read framebuffer and blits (the route PlayCanvas uses).
   */
  r.cameraToWork = (camTex, camW, camH, ww, wh, { flip = true, method = 'sample' } = {}) => {
    const work = g.persistent('xr.work', ww, wh);
    if (method === 'blit') {
      const full = g.persistent('xr.camfull', camW, camH, { format: 'rgba8' });
      if (!readFbo) readFbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, readFbo);
      gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, camTex, 0);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, full.fbo);
      gl.disable(gl.SCISSOR_TEST);
      if (flip) gl.blitFramebuffer(0, camH, camW, 0, 0, 0, camW, camH, gl.COLOR_BUFFER_BIT, gl.NEAREST);
      else gl.blitFramebuffer(0, 0, camW, camH, 0, 0, camW, camH, gl.COLOR_BUFFER_BIT, gl.NEAREST);
      gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
      g.copy(full, work);
    } else {
      gl.bindSampler(0, sampler);
      try { g.draw(CAM_COPY, { u_cam: camTex, u_flip: flip ? 1 : 0 }, work); }
      finally { gl.bindSampler(0, null); }
    }
    return work;
  };

  /** A blank (black) working image when there is no camera image. */
  r.blankWork = (ww, wh) => {
    const work = g.persistent('xr.work', ww, wh);
    gl.bindFramebuffer(gl.FRAMEBUFFER, work.fbo);
    gl.viewport(0, 0, ww, wh);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return work;
  };

  /** Upload decoded depth (Float32Array metres, w x h) as 'xr.depth'. */
  r.uploadDepth = (metres, w, h) => {
    if (!depthRGBA || depthRGBA.length !== w * h * 4) depthRGBA = new Float32Array(w * h * 4);
    for (let i = 0; i < w * h; i++) depthRGBA[4 * i] = metres[i];
    return g.dataTexture('xr.depth', w, h, depthRGBA);
  };

  /** Depth resampled to the working size ('xr.dwork'). */
  r.depthWork = (depthTex, M, ww, wh, { flipIn = false, flipOut = false } = {}) =>
    g.draw(DEPTH_WORK, { u_depth: depthTex, u_M: M, u_flipIn: flipIn ? 1 : 0, u_flipOut: flipOut ? 1 : 0 },
      g.persistent('xr.dwork', ww, wh, { filter: 'nearest' }));

  r.depthView = (work, dwork, max) => g.pass(DEPTH_VIEW, { u_cam: work, u_dw: dwork, u_max: max }, size(work));
  r.depthThreshold = (work, dwork, near, far) => g.pass(DEPTH_THRESH, { u_cam: work, u_dw: dwork, u_near: near, u_far: far }, size(work));
  r.depthGate = (work, proc, dwork, dist, nearer) =>
    g.pass(DEPTH_GATE, { u_cam: work, u_proc: proc, u_dw: dwork, u_dist: dist, u_nearer: nearer ? 1 : 0 }, size(work));
  r.edges = (work, dwork, { gainI = 1, gainD = 1, split = false, at = 0.5 } = {}) => {
    const grey = g.pass(`uniform sampler2D u_src; void main() { float y = luma(texture(u_src, v_uv).rgb); fragColor = vec4(y, y, y, 1.0); }`, { u_src: work }, size(work));
    const ei = g.pass(SOBEL_LUMA, { u_src: grey, u_t: texel(work) }, size(work));
    const ed = g.pass(SOBEL_DEPTH, { u_src: dwork, u_t: texel(dwork) }, size(work));
    return g.pass(EDGES, { u_cam: work, u_ei: ei, u_ed: ed, u_gainI: gainI, u_gainD: gainD, u_split: split ? 1 : 0, u_at: at }, size(work));
  };

  /**
   * Final pass into the XR layer framebuffer at the view's viewport.
   * opts: { orig, proc, wipe (view u or -1), windows: [{uv: [[u,v] x4], tex, selected}], reticle: [u, v] | null, alpha,
   *         outline: [other, selected] half-widths in framebuffer px (default [0.75, 2]) }
   */
  r.composite = (fb, vp, opts) => {
    const q = new Float32Array(32);
    const wins = (opts.windows || []).slice(0, 4);
    wins.forEach((w, k) => w.uv.forEach((p, i) => { q[2 * (4 * k + i)] = p[0]; q[2 * (4 * k + i) + 1] = p[1]; }));
    const b = blank();
    const u = {
      u_orig: opts.orig || b, u_proc: opts.proc || opts.orig || b,
      u_w0: wins[0] ? wins[0].tex : b, u_w1: wins[1] ? wins[1].tex : b, u_w2: wins[2] ? wins[2].tex : b, u_w3: wins[3] ? wins[3].tex : b,
      u_wipe: opts.wipe == null ? -1 : opts.wipe, u_nq: wins.length, u_q: q,
      u_sel: wins.findIndex((w) => w.selected), u_lw: opts.outline || [0.75, 2],
      u_ret: opts.reticle ? [opts.reticle[0], opts.reticle[1], 1] : [0, 0, 0],
      u_alpha: opts.alpha == null ? 1 : opts.alpha,
    };
    g.draw(COMPOSITE, u, { fbo: fb, x: vp.x, y: vp.y, width: vp.width, height: vp.height });
  };

  /** Leave the state the way the XR compositor's framebuffer expects it. */
  r.endFrame = (fb) => {
    for (let i = 0; i < 8; i++) { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, null); gl.bindSampler(i, null); }
    gl.activeTexture(gl.TEXTURE0);
    gl.useProgram(null);
    gl.bindVertexArray(null);
    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  };

  r.clear = (fb) => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  };

  r.read = (tex, w, h) => g.read(tex, w, h);
  return r;
}
