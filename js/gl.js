// Thin WebGL2 wrapper shared by every technique.
// A wrapper is bound to ONE WebGL2 context (the page canvas, or later a WebXR context).
// Techniques never hold GL objects themselves: they ask the wrapper for programs,
// pooled render targets and named textures, so a context loss or a second context
// just means a fresh wrapper.
//
// Texel convention: texel row 0 is the TOP image row everywhere (no UNPACK_FLIP_Y).
// In a fullscreen pass v_uv = (0,0) is texel (0,0), so +y in uv and in texel offsets
// points DOWN the image, like OpenCV. Only the final display pass flips for the canvas.

const VERT = `#version 300 es
out vec2 v_uv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  v_uv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

function makeHeader(isFloat) {
  return `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
#define LENS_FLOAT ${isFloat ? 1 : 0}
in vec2 v_uv;
out vec4 fragColor;
const vec3 LUMA = vec3(0.299, 0.587, 0.114);
const vec3 ACCENT = vec3(0.890, 0.024, 0.075);
float luma(vec3 c) { return dot(c, LUMA); }
vec3 hsv2rgb(vec3 c) {
  vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
  return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}
#if LENS_FLOAT
vec4 packS(vec4 v, float r) { return v; }
vec4 unpackS(vec4 c, float r) { return c; }
vec4 packU(vec4 v, float r) { return v; }
vec4 unpackU(vec4 c, float r) { return c; }
#else
vec4 packS(vec4 v, float r) { return clamp(0.5 + 0.5 * v / r, 0.0, 1.0); }
vec4 unpackS(vec4 c, float r) { return (c - 0.5) * 2.0 * r; }
vec4 packU(vec4 v, float r) { return clamp(v / r, 0.0, 1.0); }
vec4 unpackU(vec4 c, float r) { return c * r; }
#endif
#line 1
`;
}

const COPY = `
uniform sampler2D u_src;
void main() { fragColor = vec4(texture(u_src, v_uv).rgb, 1.0); }`;

function texOf(v) {
  if (!v) return null;
  if (typeof WebGLTexture !== 'undefined' && v instanceof WebGLTexture) return v;
  return v.tex || null;
}

function numberedSource(src) {
  return src.split('\n').map((l, i) => String(i + 1).padStart(3) + '  ' + l).join('\n');
}

/** Create a wrapper from a canvas (gets a WebGL2 context) */
export function createGL(canvas, opts = {}) {
  const gl = canvas.getContext('webgl2', {
    alpha: false, antialias: false, depth: false, stencil: false,
    premultipliedAlpha: false, preserveDrawingBuffer: false, powerPreference: 'high-performance',
  });
  if (!gl) return null;
  return wrapGL(gl, opts);
}

/** Wrap an existing WebGL2 context. opts.forceRGBA8 forces the 8-bit target fallback. */
export function wrapGL(gl, opts = {}) {
  const g = { gl, float: false, header: '', frame: 0 };
  let programs, pool, named, vao, vert, copyProg;

  function testFloatTarget() {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 4, 4, 0, gl.RGBA, gl.HALF_FLOAT, null);
    const f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(f);
    gl.deleteTexture(t);
    return ok;
  }

  function init() {
    programs = new Map();
    pool = [];
    named = new Map();
    vert = null;
    copyProg = null;
    vao = gl.createVertexArray();
    let ok = false;
    if (!opts.forceRGBA8) {
      const ext = gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float');
      if (ext) ok = testFloatTarget();
    }
    g.float = ok;
    g.header = makeHeader(ok);
  }

  function setFilter(filter, mip) {
    const f = filter === 'nearest' ? gl.NEAREST : gl.LINEAR;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mip ? gl.LINEAR_MIPMAP_LINEAR : f);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, f);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  }

  function makeTarget(w, h, isFloat, filter) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    if (isFloat) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    setFilter(filter, false);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { tex, fbo, width: w, height: h, float: isFloat, filter };
  }

  function freeTarget(t) {
    if (t.fbo) gl.deleteFramebuffer(t.fbo);
    if (t.tex) gl.deleteTexture(t.tex);
  }

  function shader(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) {
      const log = gl.getShaderInfoLog(s);
      gl.deleteShader(s);
      const body = type === gl.FRAGMENT_SHADER ? src.slice(src.indexOf('#line 1') + 8) : src;
      throw new Error('Shader compile failed:\n' + log + '\n' + numberedSource(body));
    }
    return s;
  }

  function setter(type, size, loc) {
    const G = gl;
    switch (type) {
      case G.FLOAT: return size > 1 ? (v) => G.uniform1fv(loc, v) : (v) => G.uniform1f(loc, +v);
      case G.FLOAT_VEC2: return (v) => G.uniform2fv(loc, v);
      case G.FLOAT_VEC3: return (v) => G.uniform3fv(loc, v);
      case G.FLOAT_VEC4: return (v) => G.uniform4fv(loc, v);
      case G.INT: case G.BOOL:
        return size > 1 ? (v) => G.uniform1iv(loc, v) : (v) => G.uniform1i(loc, Math.round(+v));
      case G.INT_VEC2: case G.BOOL_VEC2: return (v) => G.uniform2iv(loc, v);
      case G.FLOAT_MAT3: return (v) => G.uniformMatrix3fv(loc, false, v);
      case G.FLOAT_MAT4: return (v) => G.uniformMatrix4fv(loc, false, v);
      default: return null;
    }
  }

  /** Compile (once per wrapper) a fragment shader body. The header is prepended. */
  g.program = function program(fragSrc) {
    let p = programs.get(fragSrc);
    if (p) return p;
    if (!vert) vert = shader(gl.VERTEX_SHADER, VERT);
    const frag = shader(gl.FRAGMENT_SHADER, g.header + fragSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vert);
    gl.attachShader(prog, frag);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS) && !gl.isContextLost()) {
      throw new Error('Program link failed:\n' + gl.getProgramInfoLog(prog));
    }
    const uniforms = {};
    let unit = 0;
    const n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS) || 0;
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(prog, i);
      const name = info.name.replace(/\[0\]$/, '');
      const loc = gl.getUniformLocation(prog, info.name);
      if (info.type === gl.SAMPLER_2D) {
        uniforms[name] = { sampler: true, unit: unit++, loc };
      } else {
        uniforms[name] = { set: setter(info.type, info.size, loc), type: info.type };
      }
    }
    p = { prog, uniforms };
    programs.set(fragSrc, p);
    return p;
  };

  /**
   * Draw a fullscreen triangle with program `p` into `target`
   * (a target from g.target/g.persistent, any {fbo, width, height}, or null = default framebuffer).
   */
  g.draw = function draw(p, uniforms, target) {
    if (typeof p === 'string') p = g.program(p);
    const fbo = target ? target.fbo || null : null;
    const w = target ? target.width : gl.drawingBufferWidth;
    const h = target ? target.height : gl.drawingBufferHeight;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.viewport(target && target.x || 0, target && target.y || 0, w, h);
    gl.disable(gl.BLEND); gl.disable(gl.DEPTH_TEST); gl.disable(gl.SCISSOR_TEST); gl.disable(gl.CULL_FACE);
    gl.useProgram(p.prog);
    gl.bindVertexArray(vao);
    const u = uniforms || {};
    for (const name in p.uniforms) {
      const d = p.uniforms[name];
      if (d.sampler) {
        gl.activeTexture(gl.TEXTURE0 + d.unit);
        gl.bindTexture(gl.TEXTURE_2D, texOf(u[name]));
        gl.uniform1i(d.loc, d.unit);
      } else if (name === 'u_outSize' && !(name in u)) {
        d.set && d.set([w, h]);
      } else if (name in u && d.set) {
        d.set(u[name]);
      }
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
    return target;
  };

  /** A render target from the per-frame pool; valid until the next g.beginFrame(). */
  g.target = function target(w, h, o = {}) {
    w = Math.max(1, w | 0); h = Math.max(1, h | 0);
    const isFloat = o.format === 'rgba8' ? false : g.float;
    const filter = o.filter === 'nearest' ? 'nearest' : 'linear';
    for (const t of pool) {
      if (t.used !== g.frame && t.width === w && t.height === h && t.float === isFloat && t.filter === filter) {
        t.used = g.frame;
        return t;
      }
    }
    const t = makeTarget(w, h, isFloat, filter);
    t.used = g.frame;
    pool.push(t);
    return t;
  };

  /** Two pooled targets for iterative passes: read from pp.read, draw into pp.write, then pp.swap(). */
  g.pingpong = function pingpong(w, h, o = {}) {
    const pp = { read: g.target(w, h, o), write: g.target(w, h, o) };
    pp.swap = () => { const t = pp.read; pp.read = pp.write; pp.write = t; return pp; };
    return pp;
  };

  /** A named target that survives frames; re-created when size/format changes. */
  g.persistent = function persistent(key, w, h, o = {}) {
    w = Math.max(1, w | 0); h = Math.max(1, h | 0);
    const isFloat = o.format === 'rgba8' ? false : g.float;
    const filter = o.filter === 'nearest' ? 'nearest' : 'linear';
    let t = named.get(key);
    if (t && t.fbo && t.width === w && t.height === h && t.float === isFloat && t.filter === filter) return t;
    if (t) freeTarget(t);
    t = makeTarget(w, h, isFloat, filter);
    named.set(key, t);
    return t;
  };

  /** Convenience: compile/cache `fragSrc`, draw into a fresh pooled target of size.width × size.height. */
  g.pass = function pass(fragSrc, uniforms, size) {
    const t = g.target(size.width, size.height, size);
    return g.draw(g.program(fragSrc), uniforms, t);
  };

  /** Copy (resample) a texture into a target, or into a new pooled target of w × h. */
  g.copy = function copy(src, dst, h) {
    if (typeof dst === 'number') dst = g.target(dst, h);
    if (!copyProg) copyProg = g.program(COPY);
    return g.draw(copyProg, { u_src: src }, dst);
  };

  /**
   * Upload a video / image / canvas / ImageBitmap / ImageData-like {width, height, data}
   * into a named RGBA8 texture. Returns {tex, width, height}. o.mipmap builds mipmaps (better downscaling).
   */
  g.upload = function upload(key, source, o = {}) {
    const w = source.videoWidth || source.naturalWidth || source.width;
    const h = source.videoHeight || source.naturalHeight || source.height;
    let t = named.get(key);
    const fresh = !t || t.fbo || t.width !== w || t.height !== h;
    if (fresh) {
      if (t) freeTarget(t);
      t = { tex: gl.createTexture(), width: w, height: h, fbo: null };
      named.set(key, t);
    }
    gl.bindTexture(gl.TEXTURE_2D, t.tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    const isPlain = source.data && !(typeof ImageData !== 'undefined' && source instanceof ImageData);
    if (isPlain) {
      const d = source.data;
      const view = new Uint8Array(d.buffer, d.byteOffset, d.byteLength);
      if (fresh) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, view);
      else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, view);
    } else if (fresh) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, source);
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, source);
    }
    setFilter(o.filter, !!o.mipmap);
    if (o.mipmap) gl.generateMipmap(gl.TEXTURE_2D);
    return t;
  };

  /** A named data texture (Uint8Array RGBA8, or Float32Array RGBA32F with nearest filtering). */
  g.dataTexture = function dataTexture(key, w, h, data, o = {}) {
    const isF32 = data instanceof Float32Array;
    let t = named.get(key);
    const fresh = !t || t.fbo || t.width !== w || t.height !== h || t.f32 !== isF32;
    if (fresh) {
      if (t) freeTarget(t);
      t = { tex: gl.createTexture(), width: w, height: h, fbo: null, f32: isF32 };
      named.set(key, t);
    }
    gl.bindTexture(gl.TEXTURE_2D, t.tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    if (isF32) {
      if (fresh) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, data);
      else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.FLOAT, data);
      setFilter('nearest', false);
    } else {
      if (fresh) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
      else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, data);
      setFilter(o.filter, false);
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    return t;
  };

  /** Look up a named texture/target made earlier with upload/dataTexture/persistent. */
  g.named = (key) => named.get(key) || null;

  /**
   * Read a texture back as 8-bit RGBA, resampled to w × h (default: its own size).
   * Rows are top-first, so the result is a normal ImageData-like {width, height, data: Uint8Array}.
   */
  g.read = function read(src, w, h) {
    w = Math.max(1, Math.round(w || src.width));
    h = Math.max(1, Math.round(h || src.height));
    const t = g.persistent('__read', w, h, { format: 'rgba8' });
    g.copy(src, t);
    const data = new Uint8Array(w * h * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, t.fbo);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, data);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { width: w, height: h, data };
  };

  /** Call once at the start of every frame: recycles pooled targets, frees ones unused for a while. */
  g.beginFrame = function beginFrame() {
    g.frame++;
    if (g.frame % 60 === 0) {
      const keep = [];
      for (const t of pool) {
        if (g.frame - t.used > 120) freeTarget(t); else keep.push(t);
      }
      pool = keep;
    }
  };

  /** Forget every GL object (after webglcontextrestored). Programs recompile lazily. */
  g.reset = function reset() { init(); };

  g.isLost = () => gl.isContextLost();

  init();
  return g;
}
