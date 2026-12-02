// ICP view: two point clouds in WebGL2, step / run ICP, tune the parameters.
//
//   const ctl = mountIcpView(container, {
//     cloudA,            // Float32Array xyz, TARGET (fixed, drawn in ink black), camera frame of A
//     cloudB,            // Float32Array xyz, SOURCE (moves, drawn in accent red), camera frame of B
//     reference,         // optional 4x4 column-major true T_A_B, for the error readout
//     initial,           // optional 4x4 initial guess (e.g. from tracked poses), default identity
//     colours,           // optional { target: '#000000', source: '#e30613', background: '#ffffff' }
//     intro,             // optional DOM node placed at the top of the control panel
//   });
//   ctl.step(); ctl.run(); ctl.pause(); ctl.reset(); ctl.setClouds({ cloudA, cloudB, reference, initial });
//   ctl.set({ maxDist, keep, subsample, offsetDeg, offsetM, method, lines }); ctl.state; ctl.destroy();

import {
  createSession, mat4Identity, mat4Mul, makeTransform, axisAngleToR, transformPoints,
  poseDifference, subsample as subsampleCloud, centroid,
} from './icp.js';

const RUN_INTERVAL_MS = 200; // about five iterations per second
const MAX_ITER = 400;
const STOP_ROT_DEG = 1e-3, STOP_TRANS_M = 1e-5;
const OFFSET_AXIS = [0.45, -0.85, 0.3];   // fixed axis for the start rotation offset
const OFFSET_DIR = [0.8, -0.35, 0.5];     // fixed direction for the start translation offset
const MAX_LINES = 300;

// ---------------------------------------------------------------- compute engine (worker or main thread)

async function createEngine() {
  try {
    if (typeof Worker === 'undefined') throw new Error('no workers');
    const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    const pending = new Map();
    let nextId = 1, dead = false;
    worker.onmessage = (ev) => {
      const p = pending.get(ev.data.id);
      if (!p) return;
      pending.delete(ev.data.id);
      ev.data.ok ? p.resolve(ev.data.result) : p.reject(new Error(ev.data.error));
    };
    const fail = () => { dead = true; for (const p of pending.values()) p.reject(new Error('worker failed')); pending.clear(); };
    worker.onerror = fail;
    worker.onmessageerror = fail;
    const call = (msg) => new Promise((resolve, reject) => {
      if (dead) return reject(new Error('worker failed'));
      const id = nextId++;
      pending.set(id, { resolve, reject });
      worker.postMessage({ ...msg, id });
    });
    await Promise.race([call({ type: 'ping' }), new Promise((_, rej) => setTimeout(() => rej(new Error('timeout')), 3000))]);
    return {
      kind: 'worker',
      setSource: (cloud) => call({ type: 'source', cloud }),
      setTarget: (cloud) => call({ type: 'target', cloud }),
      step: (T, opts) => call({ type: 'step', T, opts }),
      destroy: () => worker.terminate(),
    };
  } catch (err) {
    const s = createSession();
    return {
      kind: 'main',
      setSource: async (c) => s.setSource(c),
      setTarget: async (c) => s.setTarget(c),
      step: async (T, opts) => s.step(T, opts),
      destroy() {},
    };
  }
}

// ---------------------------------------------------------------- matrices for the viewer

function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
}
function lookAt(eye, c, up) {
  let zx = eye[0] - c[0], zy = eye[1] - c[1], zz = eye[2] - c[2];
  let l = Math.hypot(zx, zy, zz); zx /= l; zy /= l; zz /= l;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  l = Math.hypot(xx, xy, xz); xx /= l; xy /= l; xz /= l;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return [xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]), -(yx * eye[0] + yy * eye[1] + yz * eye[2]), -(zx * eye[0] + zy * eye[1] + zz * eye[2]), 1];
}
const toF32 = (m) => new Float32Array(m);
function hexToRgb(hex) {
  const h = hex.replace('#', '');
  const v = parseInt(h.length === 3 ? h.split('').map((c) => c + c).join('') : h, 16);
  return [(v >> 16 & 255) / 255, (v >> 8 & 255) / 255, (v & 255) / 255];
}

// ---------------------------------------------------------------- GL

const VS = `#version 300 es
in vec3 a_pos;
uniform mat4 u_mvp;
uniform mat4 u_model;
uniform float u_size;
void main() {
  gl_Position = u_mvp * u_model * vec4(a_pos, 1.0);
  gl_PointSize = u_size;
}`;
const FS = `#version 300 es
precision mediump float;
uniform vec4 u_color;
uniform bool u_round;
out vec4 o;
void main() {
  if (u_round) { vec2 d = gl_PointCoord - 0.5; if (dot(d, d) > 0.25) discard; }
  o = u_color;
}`;

function makeProgram(gl) {
  const sh = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, sh(gl.VERTEX_SHADER, VS));
  gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS));
  gl.bindAttribLocation(p, 0, 'a_pos');
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {};
  for (const n of ['u_mvp', 'u_model', 'u_size', 'u_color', 'u_round']) u[n] = gl.getUniformLocation(p, n);
  return { p, u };
}

function makeCloudBuffer(gl) {
  const vao = gl.createVertexArray(), buf = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  return { vao, buf, count: 0 };
}
function uploadCloud(gl, cb, data, usage) {
  gl.bindBuffer(gl.ARRAY_BUFFER, cb.buf);
  gl.bufferData(gl.ARRAY_BUFFER, data, usage || gl.STATIC_DRAW);
  cb.count = data.length / 3;
}

// ---------------------------------------------------------------- DOM helpers

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else e.setAttribute(k, v);
  }
  for (const k of kids) if (k != null) e.append(k);
  return e;
}

function slider(label, { min, max, step, value, fmt, name }) {
  const out = el('output', { class: 'icp-val' });
  const input = el('input', { type: 'range', min, max, step, value, name, 'aria-label': label });
  const row = el('label', { class: 'icp-slider' }, el('span', { class: 'icp-lab', text: label }), out, input);
  const show = () => { out.textContent = fmt(Number(input.value)); };
  show();
  input.addEventListener('input', show);
  return { row, input, get: () => Number(input.value), set: (v) => { input.value = v; show(); } };
}

// ---------------------------------------------------------------- the view

export function mountIcpView(container, options = {}) {
  const colours = { target: '#000000', source: '#e30613', background: '#ffffff', ...(options.colours || {}) };
  const params = { maxDist: 0.2, keep: 0.8, subsample: 4, offsetDeg: 0, offsetM: 0, method: 'plane', lines: false };

  // ---- DOM
  const canvas = el('canvas', { class: 'icp-canvas', 'aria-label': 'Point clouds: target in black, moving cloud in red' });
  const viewBtn = el('button', { class: 'icp-btn icp-viewbtn', type: 'button', text: 'View' });
  viewBtn.title = 'Reset the 3D view';
  const legend = el('div', { class: 'icp-legend' },
    el('span', { class: 'icp-key icp-key-target' }), el('span', { text: 'A target' }),
    el('span', { class: 'icp-key icp-key-source' }), el('span', { text: 'B moving' }));
  const stage = el('div', { class: 'icp-stage' }, canvas, legend, viewBtn);

  const stepBtn = el('button', { class: 'icp-btn', type: 'button', text: 'Step' });
  const runBtn = el('button', { class: 'icp-btn icp-primary', type: 'button', text: 'Run' });
  const resetBtn = el('button', { class: 'icp-btn', type: 'button', text: 'Reset' });
  const buttons = el('div', { class: 'icp-buttons' }, stepBtn, runBtn, resetBtn);

  const ro = {};
  const roRow = (key, label) => {
    ro[key] = el('dd', { text: '–' });
    return [el('dt', { text: label }), ro[key]];
  };
  const readout = el('dl', { class: 'icp-readout' },
    ...roRow('iter', 'iteration'), ...roRow('rms', 'RMS'), ...roRow('inl', 'pairs'),
    ...roRow('rot', 'rot. err'), ...roRow('trans', 'trans. err'), ...roRow('status', 'status'));
  const plot = el('canvas', { class: 'icp-plot', 'aria-label': 'RMS per iteration' });

  const sMax = slider('max distance d', { min: 0.01, max: 0.5, step: 0.01, value: params.maxDist, fmt: (v) => `${v.toFixed(2)} m`, name: 'maxDist' });
  const sKeep = slider('keep closest', { min: 0.5, max: 1, step: 0.05, value: params.keep, fmt: (v) => `${Math.round(v * 100)} %`, name: 'keep' });
  const sSub = slider('use every k-th red point', { min: 1, max: 8, step: 1, value: params.subsample, fmt: (v) => `k = ${v}`, name: 'subsample' });
  const sRot = slider('start offset, rotation', { min: 0, max: 30, step: 1, value: params.offsetDeg, fmt: (v) => `${v} °`, name: 'offsetDeg' });
  const sTr = slider('start offset, translation', { min: 0, max: 0.5, step: 0.01, value: params.offsetM, fmt: (v) => `${v.toFixed(2)} m`, name: 'offsetM' });

  // point-to-plane is the default: it converges in about 20 iterations, point-to-point needs about 200
  const mPoint = el('button', { class: 'icp-seg', type: 'button', 'aria-pressed': String(params.method === 'point'), text: 'point-to-point' });
  const mPlane = el('button', { class: 'icp-seg', type: 'button', 'aria-pressed': String(params.method === 'plane'), text: 'point-to-plane' });
  const methodRow = el('div', { class: 'icp-method', role: 'group', 'aria-label': 'Error metric' }, mPoint, mPlane);
  const linesBox = el('input', { type: 'checkbox' });
  const linesRow = el('label', { class: 'icp-check' }, linesBox, el('span', { text: 'show some pairs' }));

  const controls = el('div', { class: 'icp-controls' }, methodRow, sMax.row, sKeep.row, sSub.row, sRot.row, sTr.row, linesRow);
  const panel = el('div', { class: 'icp-panel' }, buttons, el('div', { class: 'icp-out' }, readout, plot), options.intro || null, controls);
  const root = el('div', { class: 'icp-view' }, stage, panel);
  container.append(root);

  // ---- state
  const state = {
    iteration: 0, T: mat4Identity(), T0: mat4Identity(), rms: NaN, inliers: 0, history: [],
    running: false, busy: false, converged: false, error: null, engine: 'starting',
    nSource: 0, nTarget: 0, params,
  };
  let cloudA = new Float32Array(0), cloudBfull = new Float32Array(0), cloudB = new Float32Array(0);
  let reference = null, initial = mat4Identity(), pairs = null, generation = 0;
  let engine = null, enginePromise = createEngine();
  let destroyed = false;

  // ---- GL
  const gl = canvas.getContext('webgl2', { antialias: true, premultipliedAlpha: false });
  let prog = null, bufA = null, bufB = null, bufL = null;
  if (gl) {
    prog = makeProgram(gl);
    bufA = makeCloudBuffer(gl); bufB = makeCloudBuffer(gl); bufL = makeCloudBuffer(gl);
  } else {
    stage.append(el('p', { class: 'icp-nogl', text: 'WebGL2 is not available in this browser, so the clouds cannot be drawn. The numbers below still update.' }));
  }

  // ---- orbit camera (world = camera frame of A: x right, y down, z forward; screen up = -y)
  const cam = { yaw: 0, pitch: 0, dist: 4, pivot: [0, 0, 2] };
  let home = { ...cam };
  const FOV = 50 * Math.PI / 180;
  function eyeOf() {
    const cp = Math.cos(cam.pitch);
    return [cam.pivot[0] + cam.dist * Math.sin(cam.yaw) * cp, cam.pivot[1] - cam.dist * Math.sin(cam.pitch), cam.pivot[2] - cam.dist * Math.cos(cam.yaw) * cp];
  }
  function fitHome() {
    const c = centroid(cloudA.length ? cloudA : cloudBfull);
    let r = 0;
    for (let i = 0; i < cloudA.length; i += 30) r = Math.max(r, Math.hypot(cloudA[i] - c[0], cloudA[i + 1] - c[1], cloudA[i + 2] - c[2]));
    home = { yaw: -0.55, pitch: 0.42, dist: Math.max(1, r * 2.6), pivot: c };
    Object.assign(cam, home, { pivot: [...c] });
  }

  let cssW = 1, cssH = 1, dpr = 1, frameReq = 0;
  function resize() {
    const r = canvas.getBoundingClientRect();
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    cssW = Math.max(1, r.width); cssH = Math.max(1, r.height);
    const w = Math.round(cssW * dpr), h = Math.round(cssH * dpr);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    drawPlot();
    requestDraw();
  }
  function requestDraw() { if (!frameReq && !destroyed) frameReq = requestAnimationFrame(draw); }
  function draw() {
    frameReq = 0;
    if (!gl) return;
    const [br, bg, bb] = hexToRgb(colours.background);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(br, bg, bb, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    const mvp = mat4Mul(perspective(FOV, cssW / cssH, 0.02, 200), lookAt(eyeOf(), cam.pivot, [0, -1, 0]));
    gl.useProgram(prog.p);
    gl.uniformMatrix4fv(prog.u.u_mvp, false, toF32(mvp));
    const drawCloud = (cb, model, hex, alpha, size, mode, round) => {
      if (!cb.count) return;
      const [r, g, b] = hexToRgb(hex);
      gl.uniformMatrix4fv(prog.u.u_model, false, toF32(model));
      gl.uniform4f(prog.u.u_color, r, g, b, alpha);
      gl.uniform1f(prog.u.u_size, size * dpr);
      gl.uniform1i(prog.u.u_round, round ? 1 : 0);
      gl.bindVertexArray(cb.vao);
      gl.drawArrays(mode, 0, cb.count);
    };
    drawCloud(bufA, mat4Identity(), colours.target, 0.8, 1.5, gl.POINTS, true);
    drawCloud(bufB, state.T, colours.source, 0.95, 2.4, gl.POINTS, true);
    if (params.lines) drawCloud(bufL, mat4Identity(), colours.source, 0.45, 1, gl.LINES, false);
    gl.bindVertexArray(null);
  }

  // ---- lines between paired points (current pose of the red cloud to its partner in A)
  function updateLines() {
    if (!gl) return;
    if (!params.lines || !pairs || !pairs.length) { bufL.count = 0; requestDraw(); return; }
    const m = pairs.length / 2, n = Math.min(MAX_LINES, m), stride = m / n;
    const seg = new Float32Array(6 * n), p = new Float32Array(3), T = state.T;
    for (let k = 0; k < n; k++) {
      const idx = Math.floor(k * stride), s = pairs[2 * idx], t = pairs[2 * idx + 1];
      p[0] = cloudB[3 * s]; p[1] = cloudB[3 * s + 1]; p[2] = cloudB[3 * s + 2];
      transformPoints(p, T, p);
      seg.set(p, 6 * k);
      seg[6 * k + 3] = cloudA[3 * t]; seg[6 * k + 4] = cloudA[3 * t + 1]; seg[6 * k + 5] = cloudA[3 * t + 2];
    }
    uploadCloud(gl, bufL, seg, gl.DYNAMIC_DRAW);
    requestDraw();
  }

  // ---- RMS plot
  function drawPlot() {
    const r = plot.getBoundingClientRect();
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (plot.width !== w || plot.height !== h) { plot.width = w; plot.height = h; }
    const c = plot.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = r.width, H = r.height;
    c.clearRect(0, 0, W, H);
    const pad = { l: 34, r: 6, t: 8, b: 16 };
    const mono = '10px "IBM Plex Mono", Menlo, monospace';
    c.font = mono;
    c.fillStyle = '#6b6b6b';
    c.strokeStyle = '#000';
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(pad.l + 0.5, pad.t); c.lineTo(pad.l + 0.5, H - pad.b + 0.5); c.lineTo(W - pad.r, H - pad.b + 0.5);
    c.stroke();
    const hist = state.history.filter((e) => Number.isFinite(e.rms));
    c.textBaseline = 'top';
    if (!hist.length) {
      c.fillText('RMS mm', pad.l + 6, pad.t);
      return;
    }
    const ymax = Math.max(...hist.map((e) => e.rms)) * 1000 * 1.05;
    const n = Math.max(hist.length, 10);
    const x = (i) => pad.l + (W - pad.l - pad.r) * (i / (n - 1));
    const y = (v) => H - pad.b - (H - pad.t - pad.b) * (v / ymax);
    c.textAlign = 'right';
    c.fillText(ymax.toFixed(0), pad.l - 4, pad.t - 2);
    c.textBaseline = 'bottom';
    c.fillText('0', pad.l - 4, H - pad.b + 4);
    c.textBaseline = 'top';
    c.fillText(String(hist.length), W - pad.r, H - pad.b + 3);
    c.textAlign = 'left';
    c.fillText('RMS mm', pad.l + 6, pad.t);
    c.strokeStyle = colours.source;
    c.lineWidth = 1.5;
    c.beginPath();
    hist.forEach((e, i) => { const X = x(i), Y = y(e.rms * 1000); i ? c.lineTo(X, Y) : c.moveTo(X, Y); });
    c.stroke();
    c.fillStyle = colours.source;
    const last = hist[hist.length - 1];
    c.fillRect(x(hist.length - 1) - 2, y(last.rms * 1000) - 2, 4, 4);
  }

  // ---- readout
  function updateReadout() {
    ro.iter.textContent = String(state.iteration);
    ro.rms.textContent = Number.isFinite(state.rms) ? `${(state.rms * 1000).toFixed(2)} mm` : '–';
    ro.inl.textContent = state.iteration ? `${state.inliers} / ${state.nSource}` : `– / ${state.nSource}`;
    if (reference) {
      const d = poseDifference(state.T, reference);
      state.error = d;
      ro.rot.textContent = `${d.rotDeg.toFixed(3)} °`;
      ro.trans.textContent = `${(d.transM * 1000).toFixed(1)} mm`;
    } else {
      state.error = null;
      ro.rot.textContent = 'no reference';
      ro.trans.textContent = 'no reference';
    }
    ro.status.textContent = state.running ? 'running'
      : state.converged ? 'converged'
      : state.lastFailed ? 'too few pairs'
      : state.iteration ? 'paused' : 'ready';
    runBtn.textContent = state.running ? 'Pause' : 'Run';
    runBtn.setAttribute('aria-pressed', String(state.running));
    drawPlot();
  }

  // ---- ICP control
  function startPose() {
    // offset applied to the initial guess: rotate the red cloud about its own centre, then shift it
    const c = centroid(transformPoints(cloudB, initial));
    const R = axisAngleToR(OFFSET_AXIS, params.offsetDeg * Math.PI / 180);
    const Rc = [R[0] * c[0] + R[1] * c[1] + R[2] * c[2], R[3] * c[0] + R[4] * c[1] + R[5] * c[2], R[6] * c[0] + R[7] * c[1] + R[8] * c[2]];
    const dn = Math.hypot(...OFFSET_DIR);
    const t = [0, 1, 2].map((k) => c[k] - Rc[k] + params.offsetM * OFFSET_DIR[k] / dn);
    return mat4Mul(makeTransform(R, t), initial);
  }

  function reset() {
    generation++;
    pause();
    state.T0 = startPose();
    state.T = state.T0.slice();
    state.iteration = 0; state.rms = NaN; state.inliers = 0; state.history = [];
    state.converged = false; state.lastFailed = false; state.busy = false;
    pairs = null;
    updateLines();
    updateReadout();
    requestDraw();
  }

  async function step() {
    if (state.busy || destroyed) return null;
    state.busy = true;
    const gen = generation;
    try {
      if (!engine) engine = await enginePromise;
      const res = await engine.step(state.T, {
        maxDist: params.maxDist, method: params.method, trimFraction: params.keep, returnPairs: params.lines,
      });
      if (gen !== generation || destroyed) return null;
      const move = poseDifference(state.T, res.T);
      state.T = Array.from(res.T);
      state.iteration++;
      state.rms = res.rms; state.inliers = res.inliers;
      state.history.push({ rms: res.rms, inliers: res.inliers });
      state.lastFailed = !res.ok;
      state.converged = res.ok && move.rotDeg < STOP_ROT_DEG && move.transM < STOP_TRANS_M;
      pairs = res.pairs || null;
      if (state.converged || !res.ok || state.iteration >= MAX_ITER) state.running = false;
      updateLines();
      updateReadout();
      requestDraw();
      return res;
    } finally {
      if (gen === generation) state.busy = false;
    }
  }

  let timer = 0;
  async function tick() {
    timer = 0;
    if (!state.running) return;
    const t0 = performance.now();
    await step();
    if (state.running && !destroyed) timer = setTimeout(tick, Math.max(0, RUN_INTERVAL_MS - (performance.now() - t0)));
  }
  function run() {
    if (state.running) return;
    if (state.converged || state.iteration >= MAX_ITER) { state.converged = false; }
    state.running = true;
    updateReadout();
    tick();
  }
  function pause() {
    state.running = false;
    clearTimeout(timer); timer = 0;
    updateReadout();
  }

  async function pushSource() {
    cloudB = subsampleCloud(cloudBfull, params.subsample);
    state.nSource = cloudB.length / 3;
    if (gl) uploadCloud(gl, bufB, cloudB);
    if (!engine) engine = await enginePromise;
    await engine.setSource(cloudB);
  }

  async function setClouds({ cloudA: a, cloudB: b, reference: refT = null, initial: init = null }) {
    generation++;
    pause();
    cloudA = a; cloudBfull = b; reference = refT; initial = init ? Array.from(init) : mat4Identity();
    state.nTarget = cloudA.length / 3;
    if (gl) uploadCloud(gl, bufA, cloudA);
    if (!engine) engine = await enginePromise;
    state.engine = engine.kind;
    await engine.setTarget(cloudA);
    await pushSource();
    fitHome();
    reset();
  }

  // ---- wiring
  stepBtn.addEventListener('click', () => { pause(); step(); });
  runBtn.addEventListener('click', () => (state.running ? pause() : run()));
  resetBtn.addEventListener('click', reset);
  viewBtn.addEventListener('click', () => { Object.assign(cam, home, { pivot: [...home.pivot] }); requestDraw(); });
  sMax.input.addEventListener('input', () => { params.maxDist = sMax.get(); });
  sKeep.input.addEventListener('input', () => { params.keep = sKeep.get(); });
  sSub.input.addEventListener('change', async () => { params.subsample = sSub.get(); generation++; await pushSource(); reset(); });
  const offsetChanged = () => { params.offsetDeg = sRot.get(); params.offsetM = sTr.get(); reset(); };
  sRot.input.addEventListener('input', offsetChanged);
  sTr.input.addEventListener('input', offsetChanged);
  const setMethod = (m) => {
    params.method = m;
    mPoint.setAttribute('aria-pressed', String(m === 'point'));
    mPlane.setAttribute('aria-pressed', String(m === 'plane'));
  };
  mPoint.addEventListener('click', () => setMethod('point'));
  mPlane.addEventListener('click', () => setMethod('plane'));
  linesBox.addEventListener('change', () => { params.lines = linesBox.checked; updateLines(); requestDraw(); });

  // orbit / pinch / pan
  const pointers = new Map();
  let lastPinch = null;
  canvas.addEventListener('pointerdown', (e) => {
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, button: e.button, shift: e.shiftKey });
    lastPinch = null;
  });
  const pan = (dx, dy) => {
    const V = lookAt(eyeOf(), cam.pivot, [0, -1, 0]);
    const s = cam.dist * 2 * Math.tan(FOV / 2) / cssH;
    for (let k = 0; k < 3; k++) cam.pivot[k] -= (V[k * 4] * dx - V[k * 4 + 1] * dy) * s;
  };
  canvas.addEventListener('pointermove', (e) => {
    const p = pointers.get(e.pointerId);
    if (!p) return;
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    p.x = e.clientX; p.y = e.clientY;
    if (pointers.size === 1) {
      if (p.button === 2 || p.shift) pan(dx, dy);
      else {
        cam.yaw -= dx * 0.008;
        cam.pitch = Math.max(-1.5, Math.min(1.5, cam.pitch + dy * 0.008));
      }
    } else if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }, d = Math.hypot(a.x - b.x, a.y - b.y);
      if (lastPinch) {
        if (d > 0 && lastPinch.d > 0) cam.dist = Math.max(0.2, Math.min(50, cam.dist * lastPinch.d / d));
        pan(mid.x - lastPinch.mid.x, mid.y - lastPinch.mid.y);
      }
      lastPinch = { mid, d };
    }
    requestDraw();
  });
  const up = (e) => { pointers.delete(e.pointerId); lastPinch = null; };
  canvas.addEventListener('pointerup', up);
  canvas.addEventListener('pointercancel', up);
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    cam.dist = Math.max(0.2, Math.min(50, cam.dist * Math.exp(e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015))));
    requestDraw();
  }, { passive: false });
  canvas.addEventListener('dblclick', () => { Object.assign(cam, home, { pivot: [...home.pivot] }); requestDraw(); });

  const resizeObs = new ResizeObserver(resize);
  resizeObs.observe(canvas);
  resizeObs.observe(plot);
  const mq = window.matchMedia ? window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`) : null;
  const onDpr = () => resize();
  mq && mq.addEventListener && mq.addEventListener('change', onDpr);
  if (gl) {
    canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); });
    canvas.addEventListener('webglcontextrestored', () => {
      prog = makeProgram(gl);
      bufA = makeCloudBuffer(gl); bufB = makeCloudBuffer(gl); bufL = makeCloudBuffer(gl);
      uploadCloud(gl, bufA, cloudA); uploadCloud(gl, bufB, cloudB); updateLines(); requestDraw();
    });
  }

  enginePromise.then((e) => { engine = e; state.engine = e.kind; });
  const ready = (options.cloudA && options.cloudB)
    ? setClouds({ cloudA: options.cloudA, cloudB: options.cloudB, reference: options.reference, initial: options.initial })
    : Promise.resolve();
  resize();

  function set(p) {
    if ('maxDist' in p) { sMax.set(p.maxDist); params.maxDist = sMax.get(); }
    if ('keep' in p) { sKeep.set(p.keep); params.keep = sKeep.get(); }
    if ('method' in p) setMethod(p.method);
    if ('lines' in p) { linesBox.checked = !!p.lines; params.lines = !!p.lines; updateLines(); }
    if ('offsetDeg' in p || 'offsetM' in p) {
      if ('offsetDeg' in p) sRot.set(p.offsetDeg);
      if ('offsetM' in p) sTr.set(p.offsetM);
      offsetChanged();
    }
    if ('subsample' in p) {
      sSub.set(p.subsample); params.subsample = sSub.get(); generation++;
      return pushSource().then(reset);
    }
    return Promise.resolve();
  }

  return {
    state, ready, root, canvas,
    setClouds, step, run, pause, reset, set,
    resetView: () => { Object.assign(cam, home, { pivot: [...home.pivot] }); requestDraw(); },
    destroy() {
      destroyed = true;
      pause();
      cancelAnimationFrame(frameReq);
      resizeObs.disconnect();
      mq && mq.removeEventListener && mq.removeEventListener('change', onDpr);
      enginePromise.then((e) => e.destroy());
      if (gl) { const ext = gl.getExtension('WEBGL_lose_context'); ext && ext.loseContext(); }
      root.remove();
    },
  };
}
