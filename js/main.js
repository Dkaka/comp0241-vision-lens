// State, URL hash, wiring and the render loop.
import { createGL } from './gl.js';
import { techniques, byId, lectureGroups } from './techniques/index.js';
import { paramDefaults, sanitise, parseHash, buildHash, GLOBAL_DEFAULTS, QUALITIES } from './params.js';
import { histograms, cdf } from './hist.js';
import * as cam from './camera.js';
import { makeTestImage } from './testimage.js';
import { createUI, message } from './ui.js';
import { makeHelpers, makeImage } from './stillhelpers.js';
import { capMs, jobMaxSize, newRate, noteResult, rateLabel, runPairJob } from './slowlive.js';
import { initXR } from "./xr/index.js";

const search = new URLSearchParams(location.search);
const FORCE8 = search.get('fmt') === '8';
const SRC_TEST = search.get('src') === 'test';
const HIST_W = 160;

const canvas = document.getElementById('view');
const overlay = document.getElementById('overlay');
const octx = overlay.getContext('2d');
const video = document.getElementById('video');
const fileInput = document.getElementById('file');
const pairCanvas = document.getElementById('pair-view');
const bar = document.querySelector('header.bar');
const sheet = document.getElementById('sheet');
const PAIR_MAX = 480;   // long side of a captured photo for two-photo techniques

// ---- state ------------------------------------------------------------------------
const state = {
  techId: techniques[0].id,
  params: {},                       // technique id -> parameter values
  globals: { ...GLOBAL_DEFAULTS },  // q, hist, hm, cmp, fit
  wipeX: 0.5,
  source: 'none',                   // 'none' | 'camera' | 'image'
  frozen: false,                    // camera paused on a captured frame
  imageKind: null,                  // 'test' | 'photo' | 'frame'
  facing: 'environment',
  canSwitch: false,
  work: { width: 0, height: 0 },
  float: false,
  fps: 0,
  lastError: null,
  lost: false,
  still: { key: null, jobId: 0, running: false, busy: false, shown: null, text: null, overlay: null, overlayData: null,
           hasImage: false, size: null, inSize: null, error: null, liveLast: 0 },
  // two-photo techniques: captured photos (ImageData, long side <= PAIR_MAX) and the last result.
  // With live video and photo A, photo B is the live frame ('live') or the last matched one ('hold');
  // want: the matches view should be up (live B cycles run only then); featA: photo A feature runs.
  pair: { A: null, B: null, verA: 0, verB: 0, key: null, data: null, techId: null, text: null, showing: false, timer: 0,
          bMode: 'live', want: false, featA: 0, dataB: null, dataVerB: 0 },
  // slow-live rate (still techniques on live video, live photo B): hz, ms per job, job image size
  slow: newRate(),
};
for (const t of techniques) state.params[t.id] = paramDefaults(t);

function applyHash(hash) {
  const h = parseHash(hash, byId);
  // kind 'page' entries open another page; they are never the current technique
  if (h.techId && byId[h.techId].kind !== 'page') { state.techId = h.techId; state.params[h.techId] = h.params; }
  state.globals = h.globals;
}
applyHash(location.hash);

// ---- UI ---------------------------------------------------------------------------------
const ui = createUI({
  groups: lectureGroups(),
  onTechnique: (id) => selectTechnique(id, true),
  onParam: (id, v) => setParam(id, v),
  onGlobal: (k, v) => setGlobal(k, v),
  onWipe: (x) => { state.wipeX = x; ui.setWipe(x); dirty = true; },
  onAction: (name) => action(name),
});

// ---- WebGL --------------------------------------------------------------------------------
const g = createGL(canvas, { forceRGBA8: FORCE8 });
let dirty = true;
let srcDirty = false;
let srcVersion = 0;
let imageSource = null;   // canvas / ImageData-like when the source is a still image
let lastOut = null;
let lastWork = null;
const loggedErrors = new Set();

const DISPLAY = `
uniform sampler2D u_proc;
uniform sampler2D u_orig;
uniform vec2 u_canvas;   // canvas size, px
uniform vec2 u_off;      // image top-left on the canvas, px (y down)
uniform vec2 u_size;     // image size on the canvas, px
uniform float u_wipe;
void main() {
  vec2 px = vec2(v_uv.x, 1.0 - v_uv.y) * u_canvas;
  vec2 uv = (px - u_off) / u_size;
  if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
    fragColor = vec4(0.957, 0.957, 0.957, 1.0);
    return;
  }
  vec3 c = v_uv.x < u_wipe ? texture(u_orig, uv).rgb : texture(u_proc, uv).rgb;
  fragColor = vec4(c, 1.0);
}`;

function dpr() { return Math.min(window.devicePixelRatio || 1, 2); }

// Part of the screen not covered by the top bar and the controls sheet (CSS px, relative to the
// canvas). The image is fitted and centred in it, so the sheet does not hide its lower part.
let visCss = null;
function updateVisible() {
  const cr = canvas.getBoundingClientRect();
  if (!cr.width || !cr.height) { visCss = null; return; }
  let top = 0, bottom = cr.height, left = 0, right = cr.width;
  const br = bar.getBoundingClientRect();
  top = Math.max(0, Math.min(cr.height, br.bottom - cr.top));
  const sr = sheet.getBoundingClientRect();
  let sheetH = 0;
  if (sr.height > 0) {
    if (sr.width > 0.7 * cr.width) { bottom = Math.min(bottom, sr.top - cr.top); sheetH = cr.bottom - sr.top; }
    else if (sr.left > cr.left + cr.width / 2) right = Math.min(right, sr.left - cr.left - 12);
  }
  if (bottom - top < 0.25 * cr.height) { top = 0; bottom = cr.height; }
  if (right - left < 0.25 * cr.width) { left = 0; right = cr.width; }
  visCss = { x: left, y: top, w: right - left, h: bottom - top };
  document.getElementById('app').style.setProperty('--sheet-h', Math.max(0, Math.round(sheetH)) + 'px');
}

function resize() {
  const r = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width * dpr()));
  const h = Math.max(1, Math.round(r.height * dpr()));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w; canvas.height = h;
    overlay.width = w; overlay.height = h;
  }
  updateVisible();
  dirty = true;
}
if (window.ResizeObserver) { const ro = new ResizeObserver(resize); ro.observe(canvas); ro.observe(sheet); ro.observe(bar); }
window.addEventListener('resize', resize);
window.addEventListener('orientationchange', () => setTimeout(resize, 250));
if (window.visualViewport) window.visualViewport.addEventListener('resize', resize);
resize();

function workSize(w, h) {
  const k = Math.min(1, state.globals.q / Math.max(w, h));
  return [Math.max(1, Math.round(w * k)), Math.max(1, Math.round(h * k))];
}

/** Image px -> canvas px: fit ('cover' fills, 'contain' shows all) into the visible part of the screen. */
function viewMap(iw, ih) {
  const cw = canvas.width, ch = canvas.height;
  const s = cw / Math.max(1, canvas.clientWidth || cw / dpr());
  const v = visCss ? { x: visCss.x * s, y: visCss.y * s, w: visCss.w * s, h: visCss.h * s } : { x: 0, y: 0, w: cw, h: ch };
  const k = state.globals.fit === 'contain' ? Math.min(v.w / iw, v.h / ih) : Math.max(v.w / iw, v.h / ih);
  const ox = v.x + (v.w - iw * k) / 2, oy = v.y + (v.h - ih * k) / 2;
  return { k, ox, oy, toCanvas: (x, y) => [ox + x * k, oy + y * k] };
}

function currentUpload() {
  if (state.source === 'camera' && !state.frozen) {
    if (!cam.frameReady(video)) return null;
    return g.upload('lens.src', video, { mipmap: true });
  }
  if (!imageSource) return null;
  if (srcDirty || !g.named('lens.src')) {
    g.upload('lens.src', imageSource, { mipmap: true });
    srcDirty = false;
  }
  return g.named('lens.src');
}

function isStill() { return state.source === 'image' || (state.source === 'camera' && state.frozen); }
function cameraLive() { return state.source === 'camera' && !state.frozen; }
/** Photo B follows the live camera (A captured, B not held); cycles run while the matches view is wanted. */
function liveB(t) { return t.kind === 'pair' && cameraLive() && !!state.pair.A && state.pair.bMode === 'live'; }
function slowLive(t) { return cameraLive() && (t.kind === 'still' || (liveB(t) && state.pair.want)); }

function reportError(e) {
  const msg = String((e && e.message) || e);
  state.lastError = msg;
  if (!loggedErrors.has(msg)) { loggedErrors.add(msg); console.error(e); }
  ui.note(message('tech-error'), 4000);
}

/** One full frame: upload, resample to the working size, run, display, overlays. */
function renderFrame() {
  if (!g || state.lost || g.isLost()) return false;
  g.beginFrame();
  const up = currentUpload();
  if (!up) {
    g.gl.bindFramebuffer(g.gl.FRAMEBUFFER, null);
    g.gl.viewport(0, 0, canvas.width, canvas.height);
    g.gl.clearColor(0.957, 0.957, 0.957, 1);
    g.gl.clear(g.gl.COLOR_BUFFER_BIT);
    return false;
  }
  const [ww, wh] = workSize(up.width, up.height);
  const work = g.persistent('lens.work', ww, wh);
  g.copy(up, work);
  state.work = { width: ww, height: wh };
  const t = byId[state.techId];
  const p = state.params[t.id];
  const still = isStill();
  let out = work;
  let stillShown = false;
  state.lastError = null;
  if (t.kind === 'live') {
    try { out = t.run(g, work, p, { still, frame: g.frame }) || work; } catch (e) { reportError(e); out = work; }
  } else if (t.kind === 'still' && still) {
    scheduleStill(t, p);
    const s = state.still;
    const tex = g.named('lens.still');
    if (s.shown && !s.shown.live && s.shown.techId === t.id && s.shown.srcVersion === srcVersion) {
      stillShown = true;
      if (s.hasImage && tex) out = tex;   // a result with only overlay data is drawn over the original
    }
  } else if (t.kind === 'still') {
    // live video: run on a grabbed frame, show the result with the frame it came from
    scheduleLive(t, p, work);
    const s = state.still;
    if (s.shown && s.shown.live && s.shown.techId === t.id) {
      const tex = g.named(s.hasImage ? 'lens.still' : 'lens.live' + s.shown.slot);
      if (tex) { out = tex; stillShown = true; }
    }
  } else if (t.kind === 'pair') {
    if (liveB(t)) { if (state.pair.want) schedulePairLive(t, p); }
    else schedulePair(t, p);
  }
  lastOut = out;
  lastWork = work;
  const vm = viewMap(ww, wh);
  try {
    g.draw(DISPLAY, { u_proc: out, u_orig: work, u_canvas: [canvas.width, canvas.height], u_off: [vm.ox, vm.oy],
      u_size: [ww * vm.k, wh * vm.k], u_wipe: state.globals.cmp ? state.wipeX : -1 }, null);
  } catch (e) { reportError(e); }
  drawOverlay(t, p, vm, stillShown);
  if (state.globals.hist) {
    const small = g.read(out, HIST_W, Math.max(1, Math.round(HIST_W * out.height / out.width)));
    const h = histograms(small.data);
    ui.drawHist(h, state.globals.hm, cdf(h.grey));
  }
  return true;
}

let overlayUsed = false;
function drawOverlay(t, p, vm, stillShown) {
  if (overlayUsed) { octx.setTransform(1, 0, 0, 1, 0, 0); octx.clearRect(0, 0, overlay.width, overlay.height); overlayUsed = false; }
  const shapes = stillShown ? state.still.overlay : null;
  const data = stillShown && typeof t.drawOverlay === 'function' ? state.still.overlayData : null;
  if (!t.overlay && !shapes && !data) return;
  overlayUsed = true;
  const info = {
    canvasWidth: overlay.width, canvasHeight: overlay.height, dpr: dpr(),
    width: state.work.width, height: state.work.height,
    scale: vm.k, offsetX: vm.ox, offsetY: vm.oy, toCanvas: vm.toCanvas,
    wipe: state.globals.cmp ? state.wipeX : null,
  };
  octx.save();
  if (info.wipe != null) {
    octx.beginPath();
    octx.rect(info.wipe * overlay.width, 0, overlay.width, overlay.height);
    octx.clip();
  }
  try {
    if (t.overlay) t.overlay(octx, info, p);
    if (shapes) drawShapes(octx, shapes, info, state.still.size || state.still.inSize);
    if (data) {
      // drawOverlay(ctx, w, h, data, p) draws for a w × h CSS-px box showing the whole image
      const d = info.dpr;
      octx.translate(vm.ox, vm.oy);
      octx.scale(d, d);
      t.drawOverlay(octx, state.work.width * vm.k / d, state.work.height * vm.k / d, data, p);
    }
  } catch (e) { reportError(e); }
  octx.restore();
}

/** Draw serialisable overlay shapes from a still result (coordinates in result-image pixels). */
function drawShapes(c, shapes, info, size) {
  const s = size ? info.width / size.width : 1;
  const P = (x, y) => info.toCanvas(x * s, y * s);
  for (const sh of shapes) {
    c.strokeStyle = c.fillStyle = sh.color || '#e30613';
    c.lineWidth = (sh.width || 1.5) * info.dpr;
    c.beginPath();
    if (sh.type === 'line') { c.moveTo(...P(sh.x1, sh.y1)); c.lineTo(...P(sh.x2, sh.y2)); c.stroke(); }
    else if (sh.type === 'circle') { const [x, y] = P(sh.x, sh.y); c.arc(x, y, Math.max(1, sh.r * s * info.scale), 0, 2 * Math.PI); sh.fill ? c.fill() : c.stroke(); }
    else if (sh.type === 'cross') {
      const [x, y] = P(sh.x, sh.y), r = (sh.size || 4) * info.dpr;
      c.moveTo(x - r, y); c.lineTo(x + r, y); c.moveTo(x, y - r); c.lineTo(x, y + r); c.stroke();
    } else if (sh.type === 'polyline' && sh.points) {
      for (let i = 0; i + 1 < sh.points.length; i += 2) { const q = P(sh.points[i], sh.points[i + 1]); i ? c.lineTo(...q) : c.moveTo(...q); }
      if (sh.closed) c.closePath();
      c.stroke();
    } else if (sh.type === 'text') {
      const [x, y] = P(sh.x, sh.y);
      c.font = `${12 * info.dpr}px "IBM Plex Mono", Menlo, monospace`;
      c.fillText(String(sh.text), x, y);
    }
  }
}

// ---- still techniques (worker) ---------------------------------------------------------
let worker = null;
let workerBroken = false;

function getWorker() {
  if (workerBroken) return null;
  if (worker) return worker;
  try {
    worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = (e) => onStillMessage(e.data);
    worker.onerror = (e) => {
      // a module worker that fails to load: fall back to the main thread
      console.warn('Worker failed, running stills on the main thread', e.message || e);
      e.preventDefault && e.preventDefault();
      workerBroken = true;
      worker = null;
      if (state.still.pending) runInline(state.still.pending);
    };
  } catch (e) {
    workerBroken = true;
    worker = null;
  }
  return worker;
}

/** Params that change the computed result (those marked redrawOnly only change the drawing). */
function computeParams(t, p) {
  const o = {};
  for (const d of t.params || []) if (!d.redrawOnly) o[d.id] = p[d.id];
  return o;
}
function stillKey(t, p) { return `${t.id}|${srcVersion}|${state.globals.q}|${JSON.stringify(computeParams(t, p))}`; }

function scheduleStill(t, p) {
  const s = state.still;
  const key = stillKey(t, p);
  if (key === s.key) return;
  s.key = key;
  clearTimeout(s.timer);
  const fresh = !(s.shown && s.shown.techId === t.id && s.shown.srcVersion === srcVersion);
  s.queued = true;
  s.timer = setTimeout(() => { s.queued = false; runStillJob(t, JSON.parse(JSON.stringify(p))); }, fresh ? 0 : 300);
}

function runStillJob(t, p) {
  const work = g.named('lens.work');
  if (!work || state.lost) return;
  const k = Math.min(1, jobMaxSize(t, false) / Math.max(work.width, work.height));
  const img = g.read(work, Math.round(work.width * k), Math.round(work.height * k));
  const s = state.still;
  const id = ++s.jobId;
  dispatch({ id, techId: t.id, srcVersion, params: p,
    image: { width: img.width, height: img.height, data: new Uint8ClampedArray(img.data.buffer) } });
}

/** A slow-live job of the same technique is running: let it finish (never starve it with newer frames). */
function liveJobRunning(t) {
  const s = state.still;
  return s.busy && s.pending && s.pending.live && s.pending.techId === t.id;
}

/**
 * Still technique on live video: when no job of this technique is running and the rate cap allows,
 * grab the current frame (long side <= liveMaxSize), keep a copy of it for the display, and run.
 * A running job of another technique or a full-size still job is replaced.
 */
function scheduleLive(t, p, work, force = false) {
  const s = state.still;
  if (liveJobRunning(t) || state.lost) return false;
  const now = performance.now();
  if (!force && now - s.liveLast < capMs(state.globals.sr)) return false;
  clearTimeout(s.timer); s.queued = false;
  const k = Math.min(1, jobMaxSize(t, true) / Math.max(work.width, work.height));
  const img = g.read(work, Math.max(1, Math.round(work.width * k)), Math.max(1, Math.round(work.height * k)));
  // two display copies of the source frame: the one on screen and the one being processed
  const slot = s.shown && s.shown.live && s.shown.slot === 0 ? 1 : 0;
  g.copy(work, g.persistent('lens.live' + slot, work.width, work.height));
  s.liveLast = now;
  const id = ++s.jobId;
  dispatch({ id, techId: t.id, srcVersion, live: true, slot, t0: now, params: JSON.parse(JSON.stringify(p)),
    image: { width: img.width, height: img.height, data: new Uint8ClampedArray(img.data.buffer) } });
  return true;
}

/** Send a job (still or pair) to the worker, or run it here when module workers are unavailable. */
function dispatch(payload) {
  const s = state.still;
  s.pending = payload;
  s.busy = true;
  ui.setBusy(!payload.live, 0);   // no busy bar for slow-live cycles
  let w = getWorker();
  if (w && s.running) { w.terminate(); worker = null; w = getWorker(); }
  if (w) {
    s.running = true;
    const { srcVersion: _v, slot: _s, t0: _t, verKey: _k, ...msg } = payload;
    w.postMessage(msg);
  } else {
    runInline(payload);
  }
}

const copyImage = (im) => makeImage(im.width, im.height, new Uint8ClampedArray(im.data));
const inlinePairCache = { key: null, features: null };

async function runInline(payload) {
  const t = byId[payload.techId];
  const id = payload.id;
  try {
    const helpers = makeHelpers((f) => onStillMessage({ id, progress: f }));
    let res, aComputed;
    if (payload.pair) ({ res, aComputed } = await runPairJob(t, payload, helpers, inlinePairCache, copyImage));
    else res = (await t.runStill(copyImage(payload.image), payload.params, helpers)) || {};
    onStillMessage({ id, ok: true, result: { image: res.image || null, text: res.text == null ? null : String(res.text),
      overlay: Array.isArray(res.overlay) ? res.overlay : null, overlayData: res.overlayData == null ? null : res.overlayData,
      aComputed } });
  } catch (e) {
    onStillMessage({ id, ok: false, error: String((e && e.message) || e) });
  }
}

const stillWaiters = [];
function onStillMessage(m) {
  const s = state.still;
  if (!m || m.id !== s.jobId) return;
  if ('progress' in m && !('ok' in m)) { if (!(s.pending && s.pending.live)) ui.setBusy(true, m.progress); return; }
  const job = s.pending;
  s.running = false;
  s.busy = false;
  s.pending = null;
  ui.setBusy(false);
  if (m.ok && job && job.pair) {
    if (m.result && m.result.aComputed) state.pair.featA++;
    if (job.live) noteResult(state.slow, job.techId, performance.now(), job.t0, job.imageB.width, job.imageB.height);
    onPairResult(job, m.result || {});
    s.error = null;
  } else if (m.ok) {
    const r = m.result || {};
    if (job && job.live && (job.techId !== state.techId || !cameraLive())) {
      // a live result that arrived after a technique switch or a freeze: drop it
    } else {
      s.hasImage = !!r.image;
      if (r.image && !state.lost) {
        g.upload('lens.still', r.image, { mipmap: false });
        s.size = { width: r.image.width, height: r.image.height };
      } else if (!r.image) s.size = null;
      s.inSize = job && job.image ? { width: job.image.width, height: job.image.height } : null;
      s.text = r.text || null;
      s.overlay = r.overlay || null;
      s.overlayData = r.overlayData || null;
      s.error = null;
      s.shown = { techId: job ? job.techId : state.techId, srcVersion: job ? job.srcVersion : srcVersion,
        live: !!(job && job.live), slot: job ? job.slot : 0 };
      if (job && job.live) noteResult(state.slow, job.techId, performance.now(), job.t0, job.image.width, job.image.height);
      if (!job || job.techId === state.techId) ui.setStillText(s.text);
    }
  } else {
    s.error = m.error;
    state.lastError = m.error;
    console.error('Still technique failed:', m.error);
    ui.note(message('tech-error'), 4000);
  }
  dirty = true;
  while (stillWaiters.length) stillWaiters.shift()(m);
}

function resetStill() {
  const s = state.still;
  clearTimeout(s.timer);
  s.queued = false;
  s.key = null; s.shown = null; s.text = null; s.overlay = null; s.overlayData = null; s.hasImage = false;
  s.liveLast = 0;
  state.slow = newRate();
  if (byId[state.techId].kind !== 'pair') ui.setStillText(null);
}

// ---- two-photo techniques (kind 'pair') -------------------------------------------------
const toImageData = (im) => (typeof ImageData !== 'undefined' && !(im instanceof ImageData)
  ? new ImageData(new Uint8ClampedArray(im.data), im.width, im.height) : im);

/** Deterministic stand-in for a second view of the test image: rotated 12°, scaled 0.8, shifted. */
function transformedCopy(img, deg = 12, scale = 0.8, dx = 18, dy = -10) {
  const { width: w, height: h, data } = img;
  const out = new Uint8ClampedArray(w * h * 4);
  const c = Math.cos(deg * Math.PI / 180) / scale, sn = Math.sin(deg * Math.PI / 180) / scale;
  const cx = w / 2, cy = h / 2;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      // inverse map: output pixel -> source pixel (bilinear)
      const u = x - cx - dx, v = y - cy - dy;
      const sx = c * u + sn * v + cx, sy = -sn * u + c * v + cy;
      const o = (y * w + x) * 4;
      const x0 = Math.floor(sx), y0 = Math.floor(sy);
      if (x0 < 0 || y0 < 0 || x0 >= w - 1 || y0 >= h - 1) { out[o] = out[o + 1] = out[o + 2] = 244; out[o + 3] = 255; continue; }
      const fx = sx - x0, fy = sy - y0;
      const i = (y0 * w + x0) * 4, j = i + w * 4;
      for (let k = 0; k < 3; k++) {
        const top = data[i + k] * (1 - fx) + data[i + 4 + k] * fx;
        const bot = data[j + k] * (1 - fx) + data[j + 4 + k] * fx;
        out[o + k] = top * (1 - fy) + bot * fy;
      }
      out[o + 3] = 255;
    }
  }
  return makeImage(w, h, out);
}

/** The current camera frame or still image as ImageData, long side <= maxSide (PAIR_MAX). */
function grabPhoto(maxSide = PAIR_MAX, fresh = true) {
  if (!g || state.lost) return null;
  if (fresh && state.source === 'camera' && !state.frozen && cam.frameReady(video)) g.upload('lens.src', video, { mipmap: true });
  const up = g.named('lens.src');
  if (!up || state.source === 'none') return null;
  const k = Math.min(1, maxSide / Math.max(up.width, up.height));
  const r = g.read(up, Math.max(1, Math.round(up.width * k)), Math.max(1, Math.round(up.height * k)));
  return makeImage(r.width, r.height, new Uint8ClampedArray(r.data.buffer, r.data.byteOffset, r.data.byteLength));
}

function capture(which) {
  if (which !== 'A' && which !== 'B') return false;
  let img = grabPhoto();
  if (!img) { ui.note(message('pair-nosource'), 4000); return false; }
  if (which === 'B' && state.imageKind === 'test' && state.source === 'image') img = transformedCopy(img);
  const P = state.pair;
  P[which] = img;
  P['ver' + which]++;
  ui.setPairThumb(which, img);
  if (cameraLive()) {
    // with live video, capturing A starts live matching (B follows the camera); capturing B holds it
    if (which === 'A') { P.bMode = 'live'; P.want = true; state.slow = newRate(); }
    else if (P.A) P.bMode = 'hold';
  }
  if (!(P.A && P.B)) { P.data = null; showPair(false); }
  updateHint();
  dirty = true;
  return true;
}

/** Photo B with live video: 'live' follows the camera, 'hold' keeps the B of the matches on screen. */
function setBMode(mode) {
  const P = state.pair;
  if (mode !== 'live' && mode !== 'hold') return false;
  if (!(cameraLive() && P.A)) return false;
  if (mode === 'hold' && P.bMode === 'live' && P.dataB) {
    P.B = P.dataB; P.verB = P.dataVerB;
    ui.setPairThumb('B', P.B);
  }
  if (mode === 'live') { P.want = true; state.slow = newRate(); }
  P.bMode = mode;
  updateHint();
  dirty = true;
  return true;
}

const pairAKey = (t, p) => `${state.pair.verA}|${JSON.stringify(computeParams(t, p))}`;

/** Live photo B: grab the current frame as B and match it against A (A's features are reused). */
function schedulePairLive(t, p, force = false) {
  const s = state.still, P = state.pair;
  if (liveJobRunning(t) || state.lost) return false;
  const now = performance.now();
  if (!force && now - s.liveLast < capMs(state.globals.sr)) return false;
  const img = grabPhoto(t.liveMaxSize || PAIR_MAX, false);
  if (!img) return false;
  clearTimeout(P.timer); s.queued = false;
  P.B = img; P.verB++;
  ui.setPairThumb('B', img);
  s.liveLast = now;
  const id = ++s.jobId;
  const copy = (im) => ({ width: im.width, height: im.height, data: new Uint8ClampedArray(im.data) });
  dispatch({ id, techId: t.id, pair: true, live: true, t0: now, verA: P.verA, verB: P.verB, verKey: `${P.verA}|${P.verB}`,
    aKey: pairAKey(t, p), params: JSON.parse(JSON.stringify(p)), imageA: copy(P.A), imageB: copy(img) });
  return true;
}

function schedulePair(t, p) {
  const P = state.pair;
  if (!P.A || !P.B) return;
  const key = `${t.id}|${P.verA}|${P.verB}|${JSON.stringify(computeParams(t, p))}`;
  if (key === P.key) return;
  const fresh = !(P.data && P.techId === t.id && P.verKey === `${P.verA}|${P.verB}`);
  P.key = key;
  clearTimeout(P.timer);
  state.still.queued = true;
  P.timer = setTimeout(() => {
    state.still.queued = false;
    const s = state.still;
    const id = ++s.jobId;
    const copy = (im) => ({ width: im.width, height: im.height, data: new Uint8ClampedArray(im.data) });
    dispatch({ id, techId: t.id, pair: true, verKey: `${P.verA}|${P.verB}`, aKey: pairAKey(t, p),
      params: JSON.parse(JSON.stringify(p)), imageA: copy(P.A), imageB: copy(P.B) });
  }, fresh ? 0 : 300);
}

function onPairResult(job, r) {
  const P = state.pair;
  if (job.live) {
    // drop a live result for another technique, an older photo A, or after B was held on another frame
    if (job.techId !== state.techId || job.verA !== P.verA) return;
    if (P.bMode !== 'live' && job.verB !== P.verB) return;
  }
  const d = r.overlayData;
  if (d && d.A && d.A.image) d.A.image = toImageData(d.A.image);
  if (d && d.B && d.B.image) d.B.image = toImageData(d.B.image);
  P.data = d || null;
  P.techId = job.techId;
  P.verKey = job.verKey;
  P.text = r.text || null;
  if (job.live) {
    P.dataB = toImageData(job.imageB); P.dataVerB = job.verB;
    // the recompute key of this result, so holding B on it does not recompute
    P.key = `${job.techId}|${job.verA}|${job.verB}|${JSON.stringify(computeParams(byId[job.techId], job.params))}`;
    showPair(P.want && !!P.data);
  } else if (job.techId === state.techId) showPair(!!P.data);
}

function pairTextNow(t) {
  const P = state.pair;
  if (!P.data || P.techId !== t.id) return null;
  const p = state.params[t.id];
  const ratio = +(p.ratio ?? 0.75);
  if (cameraLive() && P.A && typeof t.pairText === 'function') {
    // live video: compact line, with the rate while photo B is live
    const short = t.pairText(P.data, ratio, true);
    return P.bMode === 'live' ? `${rateLabel(state.slow)} · ${short}` : `B held · ${short}`;
  }
  return typeof t.pairText === 'function' ? t.pairText(P.data, ratio) : P.text;
}

function showPair(on) {
  const P = state.pair;
  const t = byId[state.techId];
  P.showing = !!on && t.kind === 'pair' && !!P.data && P.techId === t.id;
  ui.setPairView(P.showing, t.kind === 'pair' && !!P.data && P.techId === t.id);
  ui.setStillText(t.kind === 'pair' ? pairTextNow(t) : null);
  dirty = true;
  if (P.showing) drawPairView();
}

function drawPairView() {
  const P = state.pair;
  const t = byId[state.techId];
  if (!P.showing || typeof t.drawPair !== 'function') return;
  const d = dpr();
  const r = pairCanvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width * d)), h = Math.max(1, Math.round(r.height * d));
  if (pairCanvas.width !== w || pairCanvas.height !== h) { pairCanvas.width = w; pairCanvas.height = h; }
  const c = pairCanvas.getContext('2d');
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.fillStyle = '#f4f4f4';
  c.fillRect(0, 0, w, h);
  const v = visCss || { x: 0, y: 0, w: r.width, h: r.height };
  c.setTransform(d, 0, 0, d, 0, 0);
  c.translate(v.x + 8, v.y + 8);
  try { t.drawPair(c, Math.max(1, v.w - 16), Math.max(1, v.h - 16), P.data, state.params[t.id]); } catch (e) { reportError(e); }
  ui.setStillText(pairTextNow(t));
}

// ---- actions --------------------------------------------------------------------------------
function syncHash() {
  const h = buildHash(byId[state.techId], state.params[state.techId], state.globals);
  if (h !== location.hash) history.replaceState(null, '', h);
}

function updateHint() {
  const t = byId[state.techId];
  ui.setPairB(cameraLive() && state.pair.A ? state.pair.bMode : 'manual');
  if (t.kind === 'pair') ui.setStillText(pairTextNow(t));
  else if (t.kind !== 'still') { ui.setStillText(null); ui.setBusy(false); }
  else if (state.still.shown && state.still.shown.techId === t.id) ui.setStillText(state.still.text);
  else ui.setStillText(null);
}

function updateMode() {
  ui.setMode({ source: state.source, frozen: state.frozen, canSwitch: state.source === 'camera' && state.canSwitch });
  updateHint();
}

function selectTechnique(id, fromUser) {
  const t = byId[id];
  if (!t) return false;
  if (t.kind === 'page') { if (fromUser) openPage(t); return false; }
  if (state.techId !== id) state.slow = newRate();
  state.techId = id;
  ui.setTechnique(t, state.params[id]);
  ui.setPairMode(t.kind === 'pair');
  showPair(t.kind === 'pair' && state.pair.techId === id && !!state.pair.data);
  if (fromUser && t.wantsHist && !state.globals.hist) { state.globals.hist = true; ui.setGlobals(state.globals); }
  syncHash();
  updateHint();
  dirty = true;
  return true;
}

function setParam(id, v) {
  const t = byId[state.techId];
  const def = (t.params || []).find((d) => d.id === id);
  if (!def) return undefined;
  const val = sanitise(def, v);
  state.params[t.id][id] = val;
  ui.setParam(id, val);
  syncHash();
  dirty = true;
  if (t.kind === 'pair' && def.redrawOnly) drawPairView();   // e.g. the ratio test: no recompute
  return val;
}

/** Open a kind 'page' entry (ICP). The camera is stopped first; the page links back here. */
function openPage(t) {
  cam.stopCamera(video);
  const from = location.search + location.hash;
  location.href = `${t.href}?from=${encodeURIComponent(from)}`;
}

/** A tap on the image sets a 'point' param (e.g. the region-growing seed) in 0..1 image coordinates. */
function tapImage(clientX, clientY) {
  const t = byId[state.techId];
  const def = t.kind === 'still' && (t.params || []).find((d) => d.type === 'point');
  if (!def || state.source === 'none' || !state.work.width) return false;
  const r = canvas.getBoundingClientRect();
  const sx = canvas.width / Math.max(1, r.width);
  const vm = viewMap(state.work.width, state.work.height);
  const x = ((clientX - r.left) * sx - vm.ox) / (vm.k * state.work.width);
  const y = ((clientY - r.top) * sx - vm.oy) / (vm.k * state.work.height);
  if (x < 0 || x > 1 || y < 0 || y > 1) return false;
  setParam(def.id, { x, y });
  return true;
}

let tap = null;
canvas.addEventListener('pointerdown', (e) => { tap = { id: e.pointerId, x: e.clientX, y: e.clientY, t: performance.now() }; });
canvas.addEventListener('pointercancel', () => { tap = null; });
canvas.addEventListener('pointerup', (e) => {
  if (!tap || tap.id !== e.pointerId) return;
  const ok = Math.hypot(e.clientX - tap.x, e.clientY - tap.y) < 12 && performance.now() - tap.t < 800;
  tap = null;
  if (ok) tapImage(e.clientX, e.clientY);
});

function setGlobal(k, v) {
  if (k === 'q') { if (!QUALITIES.includes(Number(v))) return; state.globals.q = Number(v); }
  else if (k === 'hist' || k === 'cmp') state.globals[k] = !!v;
  else if (k === 'hm') state.globals.hm = v === 'rgb' ? 'rgb' : 'grey';
  else if (k === 'fit') state.globals.fit = v === 'contain' ? 'contain' : 'cover';
  else if (k === 'sr') { state.globals.sr = ['2', '1', '0.5'].includes(String(v)) ? String(v) : 'auto'; state.slow = newRate(); }
  else return;
  ui.setGlobals(state.globals);
  syncHash();
  dirty = true;
}

function setImageSource(img, kind) {
  imageSource = img;
  state.imageKind = kind;
  srcDirty = true;
  srcVersion++;
  resetStill();
  dirty = true;
}

async function startCamera(facing = state.facing) {
  ui.startMessage('');
  try {
    const r = await cam.startCamera(video, facing);
    state.facing = r.facing === 'user' ? 'user' : (r.facing === 'environment' ? 'environment' : facing);
    state.source = 'camera';
    state.frozen = false;
    imageSource = null;
    srcVersion++;
    resetStill();
    ui.showStart(false);
    updateMode();
    dirty = true;
    state.canSwitch = await cam.hasSeveralCameras();
    updateMode();
  } catch (e) {
    console.warn('Camera failed', e);
    const text = message(cam.errorKey(e));
    if (state.source === 'none') { ui.showStart(true); ui.startMessage(text); }
    else ui.note(text, 8000);
  }
}

function useTestImage() {
  cam.stopCamera(video);
  state.source = 'image';
  state.frozen = false;
  setImageSource(makeTestImage(640, 480), 'test');
  ui.showStart(false);
  updateMode();
}

function freeze() {
  const up = g && g.named('lens.src');
  if (!up || !cam.frameReady(video)) return;
  const frame = g.read(up, up.width, up.height);
  video.pause();
  state.frozen = true;
  setImageSource({ width: frame.width, height: frame.height, data: new Uint8ClampedArray(frame.data.buffer) }, 'frame');
  updateMode();
}

function resume() {
  if (!video.srcObject) { startCamera(); return; }   // stream stopped (e.g. back from another page)
  state.frozen = false;
  imageSource = null;
  srcVersion++;
  resetStill();
  video.play().catch(() => {});
  updateMode();
  dirty = true;
}

function dataURLToBlob(url) {
  const [head, b64] = url.split(',');
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: head.slice(5, head.indexOf(';')) });
}

function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

function save() {
  let c;
  if (state.pair.showing) c = pairCanvas;
  else {
    if (!lastOut || !g) return;
    const img = g.read(lastOut);
    c = document.createElement('canvas');
    c.width = img.width; c.height = img.height;
    c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(img.data.buffer), img.width, img.height), 0, 0);
  }
  const name = `vision-lens-${state.techId}.png`;
  // toDataURL is synchronous, so navigator.share still runs inside the tap (needed on iOS)
  const blob = dataURLToBlob(c.toDataURL('image/png'));
  let file = null;
  try { file = new File([blob], name, { type: 'image/png' }); } catch { file = null; }
  const touch = window.matchMedia && window.matchMedia('(pointer: coarse)').matches;
  if (file && touch && navigator.canShare && navigator.canShare({ files: [file] })) {
    navigator.share({ files: [file], title: 'Vision Lens' }).catch((err) => {
      if (err && err.name !== 'AbortError') download(blob, name);
    });
  } else {
    download(blob, name);
  }
}

function action(name) {
  switch (name) {
    case 'start': startCamera(); break;
    case 'test': useTestImage(); break;
    case 'photo': fileInput.click(); break;
    case 'freeze':
      if (state.source === 'camera' && !state.frozen) freeze();
      else if (state.source === 'camera') resume();
      else startCamera();
      break;
    case 'switch':
      if (state.source === 'camera') startCamera(state.facing === 'user' ? 'environment' : 'user');
      break;
    case 'save': save(); break;
    case 'capA': capture('A'); break;
    case 'capB':
      if (cameraLive() && state.pair.A) setBMode(state.pair.bMode === 'live' ? 'hold' : 'live');
      else capture('B');
      break;
    case 'pairview': {
      const on = !state.pair.showing;
      state.pair.want = on;
      showPair(on);
      dirty = true;
      break;
    }
    case 'reset': {
      const t = byId[state.techId];
      state.params[t.id] = paramDefaults(t);
      ui.setTechnique(t, state.params[t.id]);
      syncHash();
      dirty = true;
      break;
    }
    default: break;
  }
}

fileInput.addEventListener('change', async () => {
  const f = fileInput.files && fileInput.files[0];
  fileInput.value = '';
  if (!f) return;
  try {
    const canvasImg = await cam.loadPhoto(f, 2048);
    cam.stopCamera(video);
    state.source = 'image';
    state.frozen = false;
    setImageSource(canvasImg, 'photo');
    ui.showStart(false);
    updateMode();
  } catch (e) {
    console.warn('Photo failed', e);
    const text = message('photo-error');
    if (state.source === 'none') ui.startMessage(text); else ui.note(text);
  }
});

// Back from icp.html through the browser's page cache: the camera was stopped before leaving.
window.addEventListener('pageshow', (e) => {
  if (!e.persisted) return;
  if (state.source === 'camera' && !state.frozen && !video.srcObject) {
    state.source = 'none';
    ui.showStart(true);
    updateMode();
  }
  dirty = true;
});

window.addEventListener('hashchange', () => {
  applyHash(location.hash);
  ui.setGlobals(state.globals);
  selectTechnique(state.techId, false);
});

// ---- context loss ----------------------------------------------------------------------
canvas.addEventListener('webglcontextlost', (e) => {
  e.preventDefault();
  state.lost = true;
  ui.note(message('context-lost'), 0);
}, false);
canvas.addEventListener('webglcontextrestored', () => {
  g.reset();
  state.float = g.float;
  state.lost = false;
  srcDirty = true;
  srcVersion++;
  resetStill();
  ui.clearNote();
  dirty = true;
}, false);

// ---- loop ------------------------------------------------------------------------------
let lastT = 0;
function stats() {
  const fmt = state.float ? 'f16' : 'u8';
  const live = state.source === 'camera' && !state.frozen;
  const res = state.work.width ? `${state.work.width}×${state.work.height}` : '—';
  const fps = `${state.fps.toFixed(0).padStart(2, ' ')} fps`;
  const S = state.slow;
  if (live && slowLive(byId[state.techId])) {
    // slow-live: rate of results and the size each job works on
    const size = S.width ? `${S.width}×${S.height}` : '—';
    ui.setStats(`${rateLabel(S)} · ${size} · ${fps}`);
  } else ui.setStats(live ? `${fps} · ${res} · ${fmt}` : `${res} · ${fmt}`);
}

function loop(ts) {
  requestAnimationFrame(loop);
  if (document.hidden) return;
  const t = byId[state.techId];
  // live video keeps rendering; with the matches view up only while photo B is live
  const live = cameraLive() && (!state.pair.showing || (liveB(t) && state.pair.want));
  if (!live && !dirty) return;
  const wasDirty = dirty;
  dirty = false;
  const ok = renderFrame();
  if (state.pair.showing && wasDirty) drawPairView();
  if (live && ok) {
    if (lastT) { const f = 1000 / Math.max(1, ts - lastT); state.fps = state.fps ? state.fps * 0.9 + f * 0.1 : f; }
    lastT = ts;
  } else lastT = 0;
  if (ok || !live) stats();
}

// ---- boot ----------------------------------------------------------------------------------
ui.setGlobals(state.globals);
ui.setWipe(state.wipeX);
selectTechnique(state.techId, false);
updateMode();

if (!g) {
  ui.showStart(true);
  ui.startMessage(message('no-webgl'));
  document.querySelectorAll('#start [data-action]').forEach((b) => { b.disabled = true; });
} else {
  state.float = g.float;
  if (SRC_TEST) useTestImage();
  else ui.showStart(true);
  requestAnimationFrame(loop);
}

// ---- scripted checks ------------------------------------------------------------------------
window.__lens = {
  state,
  g,
  techniques: techniques.map((t) => t.id),
  setTechnique: (id) => selectTechnique(id, false),
  setParam: (id, v) => setParam(id, v),
  setGlobal: (k, v) => setGlobal(k, v),
  renderOnce() { const ok = renderFrame(); stats(); return { ok, error: state.lastError }; },
  readProcessed() {
    if (!lastOut) renderFrame();
    if (!lastOut) return null;
    const r = g.read(lastOut);
    return { width: r.width, height: r.height, data: r.data };
  },
  readOriginal() { return lastWork ? g.read(lastWork) : null; },
  /** After renderOnce: resolves with the still result message, at once if nothing is queued or running. */
  waitStill() {
    const s = state.still;
    if (!s.queued && !s.busy) return Promise.resolve({ ok: !s.error, cached: true, result: { text: s.text }, error: s.error });
    return new Promise((res) => stillWaiters.push(res));
  },
  useTestImage,
  /** Two-photo techniques: capture 'A' or 'B' from the current source; -> boolean. With live video,
   *  capturing A starts live matching and capturing B holds that frame. */
  capture,
  /** With live video and photo A: 'live' (B follows the camera) or 'hold'; -> boolean. */
  setBMode,
  /** Slow-live rate: {hz, ms, width, height, count, featA (photo A feature runs), live (bool)}. */
  slowRate() {
    return { ...state.slow, featA: state.pair.featA, live: slowLive(byId[state.techId]) };
  },
  /**
   * One slow-live cycle now, ignoring the rate cap: render a frame, start a job if none of this
   * technique is running, and resolve with slowRate() when its result is in (null when not live).
   */
  async liveStep() {
    const t = byId[state.techId];
    if (!slowLive(t)) return null;
    renderFrame();
    const work = g.named('lens.work');
    if (!liveJobRunning(t) && work) {
      if (t.kind === 'still') scheduleLive(t, state.params[t.id], work, true);
      else schedulePairLive(t, state.params[t.id], true);
    }
    if (state.still.busy) await new Promise((res) => stillWaiters.push(res));
    renderFrame();
    if (state.pair.showing) drawPairView();
    stats();
    return this.slowRate();
  },
  /** Show (true) or hide (false) the matches view of a two-photo technique. */
  showPair,
  /** Simulate a tap at client (CSS px) coordinates on the image; -> boolean (point param set). */
  tapImage,
};

// ---- AR mode (Chrome on ARCore phones; a greyed button elsewhere) ----------------------------
try {
  const xr = initXR({
    state,
    root: document.getElementById('app'),
    buttonHost: document.getElementById('ar-row'),
    onEnter: () => { if (state.source === 'camera') cam.stopCamera(video); },   // ARCore needs the camera
    onExit: () => { if (state.source === 'camera' && !state.frozen) startCamera(state.facing); dirty = true; },
  });
  const startAr = document.getElementById('start-ar');
  xr.ready.then((r) => { if (r.supported && startAr) { startAr.hidden = false; startAr.addEventListener('click', () => xr.enter()); } });
} catch (e) { console.error('[vision-lens xr] init failed:', e); }
