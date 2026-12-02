// State, URL hash, wiring and the render loop.
import { createGL } from './gl.js';
import { techniques, byId, lectureGroups } from './techniques/index.js';
import { paramDefaults, sanitise, parseHash, buildHash, GLOBAL_DEFAULTS, QUALITIES } from './params.js';
import { histograms, cdf } from './hist.js';
import * as cam from './camera.js';
import { makeTestImage } from './testimage.js';
import { createUI, message } from './ui.js';
import { makeHelpers, makeImage } from './stillhelpers.js';

const search = new URLSearchParams(location.search);
const FORCE8 = search.get('fmt') === '8';
const SRC_TEST = search.get('src') === 'test';
const HIST_W = 160;

const canvas = document.getElementById('view');
const overlay = document.getElementById('overlay');
const octx = overlay.getContext('2d');
const video = document.getElementById('video');
const fileInput = document.getElementById('file');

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
  still: { key: null, jobId: 0, running: false, busy: false, shown: null, text: null, overlay: null, size: null, error: null },
};
for (const t of techniques) state.params[t.id] = paramDefaults(t);

function applyHash(hash) {
  const h = parseHash(hash, byId);
  if (h.techId) { state.techId = h.techId; state.params[h.techId] = h.params; }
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
uniform vec2 u_vis;
uniform float u_wipe;
void main() {
  vec2 s = vec2(v_uv.x, 1.0 - v_uv.y);
  vec2 uv = (s - 0.5) * u_vis + 0.5;
  if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
    fragColor = vec4(0.957, 0.957, 0.957, 1.0);
    return;
  }
  vec3 c = v_uv.x < u_wipe ? texture(u_orig, uv).rgb : texture(u_proc, uv).rgb;
  fragColor = vec4(c, 1.0);
}`;

function dpr() { return Math.min(window.devicePixelRatio || 1, 2); }

function resize() {
  const r = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width * dpr()));
  const h = Math.max(1, Math.round(r.height * dpr()));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w; canvas.height = h;
    overlay.width = w; overlay.height = h;
  }
  dirty = true;
}
if (window.ResizeObserver) new ResizeObserver(resize).observe(canvas);
window.addEventListener('resize', resize);
window.addEventListener('orientationchange', () => setTimeout(resize, 250));
if (window.visualViewport) window.visualViewport.addEventListener('resize', resize);
resize();

function workSize(w, h) {
  const k = Math.min(1, state.globals.q / Math.max(w, h));
  return [Math.max(1, Math.round(w * k)), Math.max(1, Math.round(h * k))];
}

function viewMap(iw, ih) {
  const cw = canvas.width, ch = canvas.height;
  const k = state.globals.fit === 'contain' ? Math.min(cw / iw, ch / ih) : Math.max(cw / iw, ch / ih);
  const ox = (cw - iw * k) / 2, oy = (ch - ih * k) / 2;
  return { k, ox, oy, vis: [cw / (iw * k), ch / (ih * k)], toCanvas: (x, y) => [ox + x * k, oy + y * k] };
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
  state.lastError = null;
  if (t.kind === 'live') {
    try { out = t.run(g, work, p, { still, frame: g.frame }) || work; } catch (e) { reportError(e); out = work; }
  } else if (still) {
    scheduleStill(t, p);
    const s = state.still;
    const tex = g.named('lens.still');
    if (tex && s.shown && s.shown.techId === t.id && s.shown.srcVersion === srcVersion) out = tex;
  }
  lastOut = out;
  lastWork = work;
  const vm = viewMap(ww, wh);
  try {
    g.draw(DISPLAY, { u_proc: out, u_orig: work, u_vis: vm.vis, u_wipe: state.globals.cmp ? state.wipeX : -1 }, null);
  } catch (e) { reportError(e); }
  drawOverlay(t, p, vm, out);
  if (state.globals.hist) {
    const small = g.read(out, HIST_W, Math.max(1, Math.round(HIST_W * out.height / out.width)));
    const h = histograms(small.data);
    ui.drawHist(h, state.globals.hm, cdf(h.grey));
  }
  return true;
}

let overlayUsed = false;
function drawOverlay(t, p, vm, out) {
  if (overlayUsed) { octx.setTransform(1, 0, 0, 1, 0, 0); octx.clearRect(0, 0, overlay.width, overlay.height); overlayUsed = false; }
  const shapes = t.kind === 'still' && out === g.named('lens.still') ? state.still.overlay : null;
  if (!t.overlay && !shapes) return;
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
    if (shapes) drawShapes(octx, shapes, info, state.still.size);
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

function stillKey(t, p) { return `${t.id}|${srcVersion}|${state.globals.q}|${JSON.stringify(p)}`; }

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
  const m = t.maxSize || 640;
  const k = Math.min(1, m / Math.max(work.width, work.height));
  const img = g.read(work, Math.round(work.width * k), Math.round(work.height * k));
  const s = state.still;
  const id = ++s.jobId;
  const payload = { id, techId: t.id, srcVersion, params: p,
    image: { width: img.width, height: img.height, data: new Uint8ClampedArray(img.data.buffer) } };
  s.pending = payload;
  s.busy = true;
  ui.setBusy(true, 0);
  let w = getWorker();
  if (w && s.running) { w.terminate(); worker = null; w = getWorker(); }
  if (w) {
    s.running = true;
    w.postMessage({ id, techId: t.id, image: payload.image, params: p });
  } else {
    runInline(payload);
  }
}

async function runInline(payload) {
  const t = byId[payload.techId];
  const id = payload.id;
  try {
    const img = makeImage(payload.image.width, payload.image.height, new Uint8ClampedArray(payload.image.data));
    const res = (await t.runStill(img, payload.params, makeHelpers((f) => onStillMessage({ id, progress: f })))) || {};
    onStillMessage({ id, ok: true, result: { image: res.image || null, text: res.text || null, overlay: Array.isArray(res.overlay) ? res.overlay : null } });
  } catch (e) {
    onStillMessage({ id, ok: false, error: String((e && e.message) || e) });
  }
}

const stillWaiters = [];
function onStillMessage(m) {
  const s = state.still;
  if (!m || m.id !== s.jobId) return;
  if ('progress' in m && !('ok' in m)) { ui.setBusy(true, m.progress); return; }
  const job = s.pending;
  s.running = false;
  s.busy = false;
  s.pending = null;
  ui.setBusy(false);
  if (m.ok) {
    const r = m.result || {};
    if (r.image && !state.lost) {
      g.upload('lens.still', r.image, { mipmap: false });
      s.size = { width: r.image.width, height: r.image.height };
    }
    s.text = r.text || null;
    s.overlay = r.overlay || null;
    s.error = null;
    s.shown = { techId: job ? job.techId : state.techId, srcVersion: job ? job.srcVersion : srcVersion };
    ui.setStillText(s.text);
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
  s.key = null; s.shown = null; s.text = null; s.overlay = null;
  ui.setStillText(null);
}

// ---- actions --------------------------------------------------------------------------------
function syncHash() {
  const h = buildHash(byId[state.techId], state.params[state.techId], state.globals);
  if (h !== location.hash) history.replaceState(null, '', h);
}

function updateHint() {
  const t = byId[state.techId];
  const needFreeze = t.kind === 'still' && state.source === 'camera' && !state.frozen;
  ui.showHint(needFreeze);
  if (t.kind !== 'still') { ui.setStillText(null); ui.setBusy(false); }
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
  state.techId = id;
  ui.setTechnique(t, state.params[id]);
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
  return val;
}

function setGlobal(k, v) {
  if (k === 'q') { if (!QUALITIES.includes(Number(v))) return; state.globals.q = Number(v); }
  else if (k === 'hist' || k === 'cmp') state.globals[k] = !!v;
  else if (k === 'hm') state.globals.hm = v === 'rgb' ? 'rgb' : 'grey';
  else if (k === 'fit') state.globals.fit = v === 'contain' ? 'contain' : 'cover';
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
  if (!lastOut || !g) return;
  const img = g.read(lastOut);
  const c = document.createElement('canvas');
  c.width = img.width; c.height = img.height;
  c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(img.data.buffer), img.width, img.height), 0, 0);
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
  ui.setStats(live ? `${state.fps.toFixed(0).padStart(2, ' ')} fps · ${res} · ${fmt}` : `${res} · ${fmt}`);
}

function loop(ts) {
  requestAnimationFrame(loop);
  if (document.hidden) return;
  const live = state.source === 'camera' && !state.frozen;
  if (!live && !dirty) return;
  dirty = false;
  const ok = renderFrame();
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
};
