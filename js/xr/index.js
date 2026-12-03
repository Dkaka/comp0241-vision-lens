// WebXR (immersive-ar) mode for Android Chrome on ARCore phones.
//
//   import { initXR } from './xr/index.js';
//   const xr = initXR({ state, root, buttonHost, onEnter, onExit });
//
// api (everything optional; defaults in brackets):
//   state       the shell's live state object: techId, params[techId], globals.q, globals.cmp, wipeX
//               [window.__lens.state]. Read every XR frame, so the shell's picker, sliders and
//               compare wipe keep working inside AR without a change subscription.
//   byId        technique registry id -> technique [imported from ../techniques/index.js]
//   root        DOM-overlay root; must contain the shell UI [#app]
//   buttonHost  element that receives the "Enter AR" button [#sheet .actions, else root]
//   onEnter()   called synchronously in the tap, just before requestSession: release the
//               getUserMedia camera here (ARCore needs it).
//   onExit()    called after the session ends: restart the camera / redraw.
// Returns { ready: Promise<{supported, reason}>, enter(), exit(), openEpipolarDemo(), openResults(A, B), debug }.
//
// URL switch handled here (no shell change needed): ?demo=epipolar opens the synthetic-pair
// viewer (SIFT + epipolar lines, and ICP on its depth) on any browser.

import { createXRRenderer } from './render.js';
import { byId as registry } from '../techniques/index.js';
import { fitLongSide, decodeDepth, copyRawDepth, depthAtViewUV, makeWindowAxes, windowCorners, projectCorners, projectToView, rayFromPose, pickWindow } from './xrmath.js';
import { openResults, ensureStylesheet } from './results.js';
import { makeSyntheticPair } from './synthetic.js';

const FEATURES = ['camera-access', 'dom-overlay', 'depth-sensing', 'hit-test', 'anchors', 'local'];
const MAX_WINDOWS = 4;
const CAPTURE_MAX = 480;

const MODES = [
  { value: 'windows', label: 'Lens windows', depth: false },
  { value: 'filter', label: 'Filter', depth: false },
  { value: 'depth', label: 'Depth', depth: true },
  { value: 'threshold', label: 'Depth threshold', depth: true },
  { value: 'gated', label: 'Depth-gated filter', depth: true },
  { value: 'edges', label: 'Intensity vs depth edges', depth: true },
];
const DEFAULT_MODE = 'windows';   // needs hit test; falls back to 'filter' without it

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (v !== false && v != null) e.setAttribute(k, v === true ? '' : v);
  }
  for (const k of kids) if (k != null) e.append(k);
  return e;
}

function slider(label, { min, max, step, value, unit = 'm', dec = 2 }, onInput) {
  const out = el('output', { class: 'xr-val' });
  const input = el('input', { type: 'range', min, max, step, value, 'aria-label': label });
  const show = () => { out.textContent = `${Number(input.value).toFixed(dec)} ${unit}`; };
  input.addEventListener('input', () => { show(); onInput(Number(input.value)); });
  show();
  const lab = el('label', { class: 'xr-slider' }, el('span', { class: 'xr-lab', text: label }), out, input);
  lab.setValue = (v) => { input.value = v; show(); };
  return lab;
}

function seg(options, value, onChange) {
  const wrap = el('div', { class: 'xr-seg', role: 'radiogroup' });
  const set = (v) => [...wrap.children].forEach((b) => b.setAttribute('aria-checked', String(b.dataset.value === v)));
  for (const o of options) {
    const b = el('button', { type: 'button', role: 'radio', 'data-value': o.value, text: o.label });
    b.addEventListener('click', () => { set(o.value); onChange(o.value); });
    wrap.append(b);
  }
  set(value);
  wrap.set = set;
  return wrap;
}

const fmtM = (m) => (m ? Array.from(m).map((v) => (Math.abs(v) < 5e-4 ? 0 : +v.toFixed(3))).join(' ') : '–');

export function initXR(api = {}) {
  const lens = typeof window !== 'undefined' ? window.__lens : null;
  const state = api.state || (lens && lens.state) || null;
  const byId = api.byId || registry;
  const root = api.root || document.getElementById('app') || document.body;
  const host = api.buttonHost || document.querySelector('#sheet .actions') || root;
  ensureStylesheet('../../xr.css');

  // ---------------------------------------------------------------- settings and debug data
  const S = {
    mode: DEFAULT_MODE, depthMax: 4, near: 0.3, far: 1.2, gateDist: 1.0, gateNearer: true,
    edgeSplit: false, gainI: 1.5, gainD: 4, winW: 0.4, orient: 'surface',
    camFlip: true, camMethod: 'sample', depthFlipIn: false, depthFlipOut: false, debug: false,
  };
  const D = {
    supported: null, reason: '', attempts: [], requested: null, granted: null, overlay: null,
    binding: false, camera: null, cameraTex: null, viewport: null, fb: null, views: 0, work: null, float: null,
    depthUsage: null, depthFormat: null, depth: null, depthCheck: null, hitSource: false, hit: false,
    anchors: 0, fps: 0, frames: 0, noPose: 0, errors: new Map(), ua: navigator.userAgent,
    modeFallback: '', lastTap: null, taps: 0,
  };
  let userMode = null;   // the mode last picked in the AR panel; null = default
  function recordError(kind, e) {
    const msg = String((e && (e.message || e.name)) || e);
    const r = D.errors.get(kind);
    if (r) { r.count++; return; }
    D.errors.set(kind, { message: msg, count: 1 });
    console.error(`[vision-lens xr] ${kind}:`, e);
    refreshDebug(true);
  }
  const guard = (kind, fn) => { try { return fn(); } catch (e) { recordError(kind, e); return undefined; } };

  // ---------------------------------------------------------------- enter button
  const btn = el('button', { type: 'button', class: 'btn xr-enter', disabled: true, text: 'AR…' });
  host.append(btn);
  const toast = el('div', { class: 'xr-toast panel', role: 'status', hidden: true });
  root.append(toast);
  let toastTimer = 0;
  function note(text, ms = 4000) {
    toast.textContent = text;
    toast.hidden = !text;
    clearTimeout(toastTimer);
    if (text && ms) toastTimer = setTimeout(() => { toast.hidden = true; }, ms);
  }

  async function detect() {
    if (typeof window === 'undefined' || !window.isSecureContext) return 'AR needs a secure (https) page.';
    if (!navigator.xr) return 'No WebXR in this browser: AR needs Chrome on an ARCore Android phone.';
    try {
      if (!(await navigator.xr.isSessionSupported('immersive-ar'))) return 'This device cannot start AR sessions (needs an ARCore phone with Google Play Services for AR).';
    } catch (e) { return `AR is blocked here (${e.message || e}).`; }
    if (typeof WebGL2RenderingContext === 'undefined') return 'AR needs WebGL2.';
    if (typeof XRWebGLLayer === 'undefined') return 'This browser has WebXR but no XRWebGLLayer.';
    return '';
  }
  const ready = detect().then((reason) => {
    D.supported = !reason; D.reason = reason;
    btn.disabled = false;
    btn.textContent = 'AR unavailable · tap for why';
    if (reason) {
      btn.classList.add('xr-unavail');
      btn.setAttribute('aria-disabled', 'true');
      btn.title = reason;
    } else {
      btn.textContent = 'Enter AR';
      btn.title = 'Start an AR session (camera, depth, hit test)';
    }
    return { supported: D.supported, reason };
  }).catch((e) => { D.supported = false; D.reason = String(e); return { supported: false, reason: D.reason }; });

  btn.addEventListener('click', () => {
    if (session) { exit(); return; }
    if (!D.supported) { note(D.reason || 'Checking for AR support…'); return; }
    enter();
  });

  // ---------------------------------------------------------------- session
  let session = null, renderer = null, layer = null, binding = null, refSpace = null, viewerSpace = null;
  let hitSource = null, lastHit = null, pinRequested = false, captureReq = null;
  let windows = [], selected = null, caps = { A: null, B: null }, panel = null, ovCanvas = null, lastT = 0;
  let has = () => null;

  function sessionOptions(set) {
    const o = { requiredFeatures: [], optionalFeatures: set.slice() };
    if (set.includes('dom-overlay')) o.domOverlay = { root };
    if (set.includes('depth-sensing')) o.depthSensing = { usagePreference: ['cpu-optimized'], dataFormatPreference: ['luminance-alpha', 'float32'] };
    return o;
  }

  async function enter() {
    if (session) return;
    D.errors.clear(); D.attempts = []; D.frames = 0; D.noPose = 0;
    caps = { A: null, B: null };
    try { if (api.onEnter) api.onEnter(); } catch (e) { recordError('onEnter', e); }
    if (!renderer) renderer = createXRRenderer();
    if (!renderer) { note('AR needs WebGL2.'); return; }
    // all features optional, so the session starts with whatever the phone grants;
    // fall back to smaller sets if the request itself is rejected
    const sets = [FEATURES, FEATURES.filter((f) => f !== 'depth-sensing'), ['camera-access', 'dom-overlay', 'local'], ['dom-overlay'], []];
    for (const set of sets) {
      try {
        D.requested = set;
        session = await navigator.xr.requestSession('immersive-ar', sessionOptions(set));
        D.attempts.push({ features: set, ok: true });
        break;
      } catch (e) {
        D.attempts.push({ features: set, ok: false, error: `${e.name}: ${e.message}` });
        console.warn('[vision-lens xr] requestSession failed with', set, e);
      }
    }
    if (!session) {
      note(`AR could not start: ${D.attempts[0] && D.attempts[0].error}`, 8000);
      try { if (api.onExit) api.onExit(); } catch (e) { recordError('onExit', e); }
      return;
    }
    try { await start(); } catch (e) {
      recordError('session setup', e);
      note(`AR setup failed: ${e.message || e}`, 8000);
      try { await session.end(); } catch { /* already ended */ }
    }
  }

  async function start() {
    session.addEventListener('end', onEnd);
    D.granted = Array.isArray(session.enabledFeatures) ? Array.from(session.enabledFeatures)
      : (session.enabledFeatures ? Array.from(session.enabledFeatures) : null);
    has = (f) => (D.granted ? D.granted.includes(f) : null); // null = unknown (no enabledFeatures)
    D.overlay = session.domOverlayState ? session.domOverlayState.type : null;
    try { await renderer.makeCompatible(); } catch (e) { recordError('makeXRCompatible', e); }
    layer = new XRWebGLLayer(session, renderer.gl, { antialias: false, depth: false, stencil: false, alpha: true });
    session.updateRenderState({ baseLayer: layer });
    D.fb = { width: layer.framebufferWidth, height: layer.framebufferHeight };
    D.float = renderer.g.float;
    binding = null;
    if (has('camera-access') !== false && typeof XRWebGLBinding !== 'undefined') {
      binding = guard('XRWebGLBinding', () => new XRWebGLBinding(session, renderer.gl)) || null;
    }
    D.binding = !!binding;
    try { refSpace = await session.requestReferenceSpace('local'); } catch (e) {
      recordError('local space', e);
      refSpace = await session.requestReferenceSpace('viewer');
    }
    viewerSpace = await session.requestReferenceSpace('viewer').catch((e) => { recordError('viewer space', e); return null; });
    hitSource = null;
    if (has('hit-test') !== false && viewerSpace && session.requestHitTestSource) {
      hitSource = await session.requestHitTestSource({ space: viewerSpace }).catch((e) => { recordError('hit-test source', e); return null; });
    }
    D.hitSource = !!hitSource;
    // Lens windows (the default) need hit test; without it start in the full-screen filter
    S.mode = userMode || DEFAULT_MODE;
    D.modeFallback = '';
    if (S.mode === 'windows' && !hitSource) {
      S.mode = 'filter';
      D.modeFallback = 'Lens windows need hit test, which this session did not grant, so AR started in Filter mode.';
      note(D.modeFallback, 6000);
    }
    // these throw InvalidStateError when depth sensing is not enabled
    const quiet = (fn) => { try { return fn(); } catch { return null; } };
    D.depthUsage = has('depth-sensing') === false ? null : quiet(() => session.depthUsage) || null;
    D.depthFormat = has('depth-sensing') === false ? null : quiet(() => session.depthDataFormat) || null;
    session.addEventListener('select', onSelect);
    root.addEventListener('beforexrselect', onBeforeSelect);
    buildPanel();
    root.classList.add('xr-active');
    btn.textContent = 'Exit AR';
    lastT = 0;
    session.requestAnimationFrame(onFrame);
    console.info('[vision-lens xr] session started', JSON.stringify(report()));
  }

  function exit() { if (session) session.end().catch((e) => recordError('end', e)); }

  function onEnd() {
    const A = caps.A, B = caps.B;
    if (hitSource) guard('hit-test cancel', () => hitSource.cancel());
    for (const w of windows) if (w.anchor) guard('anchor delete', () => w.anchor.delete());
    windows = []; selected = null; hitSource = null; lastHit = null; layer = null; binding = null;
    session = null;
    root.removeEventListener('beforexrselect', onBeforeSelect);
    root.classList.remove('xr-active');
    if (panel) { panel.remove(); panel = null; }
    if (ovCanvas) { ovCanvas.remove(); ovCanvas = null; }
    btn.textContent = 'Enter AR';
    console.info('[vision-lens xr] session ended', JSON.stringify(report()));
    try { if (api.onExit) api.onExit(); } catch (e) { recordError('onExit', e); }
    if (A && B) openResults(A, B, { start: A.depth && B.depth ? 'icp' : 'epi' });
    else if (A || B) note('Capture both A and B to compare them after AR.');
  }

  function onBeforeSelect(e) {
    const t = e.target;
    if (t && t.closest && t.closest('button, input, select, label, a, .panel, .xr-panel, .wipe-handle')) e.preventDefault();
  }
  // A tap on the image: inside an existing window selects it, anywhere else pins a new window
  // at the reticle. The tap ray comes from the select event's input source (screen taps are
  // transient 'screen' sources); event.frame is only valid inside this handler.
  function onSelect(e) {
    if (S.mode !== 'windows') return;
    D.taps++;
    let ray = null, how = '';
    if (windows.length) {
      const src = e && e.inputSource;
      if (!e || !e.frame || !src || !src.targetRaySpace) how = 'no input source';
      else {
        const p = guard('tap ray', () => e.frame.getPose(src.targetRaySpace, refSpace));
        if (p && p.transform) ray = rayFromPose(p.transform.matrix);
        else how = 'no ray pose';
      }
    }
    const k = ray ? pickWindow(ray.origin, ray.dir, windows.map((w) => ({ pose: w.pose, axes: w.axes, w: w.width, h: w.width * 0.75 }))) : -1;
    const mode = e && e.inputSource ? e.inputSource.targetRayMode : '–';
    if (k >= 0) {
      D.lastTap = `#${D.taps} ${mode}: window ${k + 1}`;
      selectWindow(windows[k]);
    } else {
      D.lastTap = `#${D.taps} ${mode}: ${!windows.length ? 'no windows yet' : ray ? 'missed windows' : how} → pin`;
      pinRequested = true;
    }
    if (S.debug) refreshDebug(true);
  }

  // ---------------------------------------------------------------- per frame
  function currentTech() {
    const id = state ? state.techId : null;
    const t = id ? byId[id] : null;
    return { t, p: t && state.params ? state.params[t.id] || {} : {} };
  }

  function runTech(t, p, work, g) {
    if (!t || t.kind !== 'live' || typeof t.run !== 'function') return work;
    return guard(`technique ${t.id}`, () => t.run(g, work, p, { still: false, frame: g.frame }) || work) || work;
  }

  function onFrame(time, frame) {
    if (!session) return;
    session.requestAnimationFrame(onFrame);
    if (lastT) { const f = 1000 / Math.max(1, time - lastT); D.fps = D.fps ? D.fps * 0.9 + f * 0.1 : f; }
    lastT = time;
    D.frames++;
    const lay = session.renderState.baseLayer;
    if (!lay) return;
    const fb = lay.framebuffer;
    try {
      renderer.g.beginFrame();
      const pose = frame.getViewerPose(refSpace);
      renderer.clear(fb);
      if (!pose) { D.noPose++; renderer.endFrame(fb); return; }
      D.views = pose.views.length;
      if (hitSource) {
        const res = guard('getHitTestResults', () => frame.getHitTestResults(hitSource)) || [];
        const hp = res.length ? guard('hit pose', () => res[0].getPose(refSpace)) : null;
        lastHit = hp ? { result: res[0], matrix: Array.from(hp.transform.matrix) } : null;
        D.hit = !!lastHit;
      }
      updateAnchors(frame);
      const view = pose.views[0];
      const vp = lay.getViewport(view);
      D.viewport = vp ? { x: vp.x, y: vp.y, width: vp.width, height: vp.height } : null;
      if (pinRequested) { pinRequested = false; guard('pin', () => pin(view)); }
      renderView(frame, view, vp, fb, time);
      renderer.endFrame(fb);
    } catch (e) {
      recordError('frame', e);
      try { renderer.endFrame(fb); } catch { /* ignore */ }
    }
    if (S.debug && D.frames % 15 === 0) refreshDebug();
  }

  function renderView(frame, view, vp, fb, time) {
    const g = renderer.g;
    const q = (state && state.globals && state.globals.q) || 720;
    // camera image -> working image
    let work = null, camOK = false;
    const cam = binding ? guard('view.camera', () => view.camera) : null;
    D.camera = cam ? { width: cam.width, height: cam.height } : null;
    if (cam && binding) {
      const tex = guard('getCameraImage', () => binding.getCameraImage(cam));
      D.cameraTex = !!tex;
      if (tex) {
        const [ww, wh] = fitLongSide(cam.width, cam.height, q);
        work = guard('camera copy', () => renderer.cameraToWork(tex, cam.width, cam.height, ww, wh, { flip: S.camFlip, method: S.camMethod }));
        camOK = !!work;
      }
    }
    if (!work) {
      const [ww, wh] = fitLongSide(vp.width, vp.height, Math.min(q, 480));
      work = renderer.blankWork(ww, wh);
    }
    D.work = { width: work.width, height: work.height };

    // depth
    let depth = null, dwork = null;
    const depthOn = D.depthUsage === 'cpu-optimized' || (D.depthUsage == null && has('depth-sensing') === true);
    if (depthOn && frame.getDepthInformation) {
      const di = guard('getDepthInformation', () => frame.getDepthInformation(view));
      if (di) {
        depth = guard('depth decode', () => {
          const fmt = D.depthFormat || (di.data && di.data.byteLength === 4 * di.width * di.height ? 'float32' : 'luminance-alpha');
          const xf = di.normDepthBufferFromNormView || di.normTextureFromNormView;
          const M = xf ? Array.from(xf.matrix) : [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
          const metres = decodeDepth(di.data, fmt, di.width, di.height, di.rawValueToMeters);
          return { di, fmt, M, metres, width: di.width, height: di.height, raw: di.rawValueToMeters };
        });
        if (depth) {
          const dt = renderer.uploadDepth(depth.metres, depth.width, depth.height);
          dwork = guard('depth resample', () => renderer.depthWork(dt, depth.M, work.width, work.height, { flipIn: S.depthFlipIn, flipOut: S.depthFlipOut }));
          if (S.debug && D.frames % 15 === 0) depthDebug(depth);
          else if (!D.depth) depthDebug(depth);
        }
      }
    }

    // mode
    const { t, p } = currentTech();
    const live = t && t.kind === 'live';
    let proc = work, wipe = state && state.globals && state.globals.cmp ? state.wipeX : null;
    let wins = null, alpha = camOK ? 1 : 0, reticle = null;
    let needDepth = false, stillNote = false;
    switch (S.mode) {
      case 'filter':
        proc = runTech(t, p, work, g); stillNote = !live; break;
      case 'depth':
        if (dwork) { proc = renderer.depthView(work, dwork, S.depthMax); alpha = camOK ? 1 : 0.8; } else needDepth = true;
        break;
      case 'threshold':
        if (dwork) { proc = renderer.depthThreshold(work, dwork, S.near, S.far); alpha = camOK ? 1 : 0.6; } else needDepth = true;
        break;
      case 'gated':
        if (dwork) proc = renderer.depthGate(work, runTech(t, p, work, g), dwork, S.gateDist, S.gateNearer);
        else needDepth = true;
        stillNote = !live;
        break;
      case 'edges':
        if (dwork) {
          proc = renderer.edges(work, dwork, { gainI: S.gainI, gainD: S.gainD, split: S.edgeSplit, at: wipe == null ? 0.5 : wipe });
          wipe = null; alpha = camOK ? 1 : 0.8;
        } else needDepth = true;
        break;
      case 'windows': {
        wins = [];
        const cache = new Map();
        for (const w of windows) {
          const corners = windowCorners(w.pose, w.axes, w.width, w.width * 0.75);
          const uv = projectCorners(view.projectionMatrix, view.transform.matrix, corners);
          if (!uv) continue;
          // the selected window is live-bound to the shell's picker and sliders
          const { id, params } = winTech(w);
          const key = id + JSON.stringify(params);
          if (!cache.has(key)) cache.set(key, runTech(byId[id], params, work, g));
          wins.push({ uv, tex: cache.get(key), selected: w === selected });
        }
        stillNote = !!selected && !live;
        updateSelReadout();
        if (lastHit) {
          const r = projectToView(view.projectionMatrix, view.transform.matrix, [lastHit.matrix[12], lastHit.matrix[13], lastHit.matrix[14]]);
          if (!r.behind) reticle = r.uv;
        }
        wipe = null;
        break;
      }
      default: break;
    }
    // outlines: about 3 CSS px for the selected window, 1 CSS px for the others
    const cssW = (root && root.clientWidth) || (typeof window !== 'undefined' ? window.innerWidth : 0) || vp.width;
    const k = Math.max(0.5, vp.width / cssW);
    renderer.composite(fb, vp, { orig: work, proc, wipe, windows: wins, reticle, alpha, outline: [Math.max(0.75, 0.5 * k), 1.5 * k] });

    // capture
    if (captureReq) {
      const which = captureReq; captureReq = null;
      guard('capture', () => capture(which, view, vp, work, camOK, depth, cam, time));
    }
    // 2-D technique overlay (filter mode only)
    drawTechOverlay(S.mode === 'filter' && camOK && live ? t : null, p, work, wipe);
    setModeNote(needDepth, stillNote ? t : null, camOK);
  }

  function depthDebug(depth) {
    const { di, M, metres, width, height } = depth;
    let valid = 0;
    for (let i = 0; i < metres.length; i++) if (metres[i] > 0) valid++;
    D.depth = { width, height, format: depth.fmt, rawValueToMeters: depth.raw, M: fmtM(M), valid: valid / metres.length };
    // compare our decode + UV transform with the browser's getDepthInMeters at a few view points
    const fn = di.getDepthInMeters ? 'getDepthInMeters' : (di.getDepth ? 'getDepth' : null);
    if (fn) {
      const pts = [[0.5, 0.5], [0.25, 0.25], [0.75, 0.25], [0.25, 0.75]];
      D.depthCheck = pts.map(([u, v]) => {
        const ua = guard('getDepthInMeters', () => di[fn](u, v));
        const ours = depthAtViewUV(metres, width, height, M, u, v);
        return `(${u},${v}) UA ${ua == null ? '–' : ua.toFixed(3)} / ours ${ours.toFixed(3)}`;
      });
    }
  }

  function capture(which, view, vp, work, camOK, depth, cam, time) {
    const [cw, ch] = fitLongSide(work.width, work.height, CAPTURE_MAX);
    const img = renderer.read(work, cw, ch);
    const c = {
      image: { width: img.width, height: img.height, data: new Uint8ClampedArray(img.data.buffer) },
      projectionMatrix: Array.from(view.projectionMatrix),
      viewMatrix: Array.from(view.transform.matrix),
      timestamp: time,
      camera: cam ? { width: cam.width, height: cam.height } : null,
      viewport: vp ? { x: vp.x, y: vp.y, width: vp.width, height: vp.height } : null,
      hasCameraImage: camOK,
      depth: depth ? {
        width: depth.width, height: depth.height, format: depth.fmt,
        data: copyRawDepth(depth.di.data, depth.fmt, depth.width, depth.height),
        rawValueToMeters: depth.raw, normDepthBufferFromNormView: depth.M.slice(),
      } : null,
    };
    caps[which] = c;
    updateCaptureButtons();
    note(`Captured ${which}${c.depth ? ' with depth' : ' (no depth)'}${camOK ? '' : ' (no camera image)'}.` +
      (caps.A && caps.B ? ' Exit AR to compare A and B.' : ''), 3000);
  }

  // ---------------------------------------------------------------- lens windows
  const clone = (o) => JSON.parse(JSON.stringify(o || {}));

  /** Technique id + params a window renders with: the shell's live ones if selected, else its snapshot. */
  function winTech(w) {
    if (w === selected) { const { t, p } = currentTech(); return { id: t ? t.id : null, params: p }; }
    return { id: w.techId, params: w.params };
  }

  /** Copy the shell's current technique and params into a window. */
  function snapshot(w) {
    if (!w) return;
    const { t, p } = currentTech();
    w.techId = t ? t.id : null;
    w.params = clone(p);
  }

  /** Load a window's technique and params into the shell picker and sliders. */
  function loadIntoShell(w) {
    if (!w || !w.techId || !state) return;
    const L = typeof window !== 'undefined' ? window.__lens : null;
    if (L && L.setTechnique && L.setParam) {
      if (state.techId !== w.techId) guard('setTechnique', () => L.setTechnique(w.techId));
      if (state.techId !== w.techId) { recordError('select window', new Error(`shell refused technique ${w.techId}`)); return; }
      for (const [k, v] of Object.entries(w.params || {})) guard('setParam', () => L.setParam(k, clone({ v }).v));
    } else {
      // no shell API (test harness without __lens): write the state directly
      state.techId = w.techId;
      if (state.params) state.params[w.techId] = clone(w.params);
    }
  }

  /** Make w the selected window (null = none). The old selection keeps what it shows now. */
  function selectWindow(w, { load = true } = {}) {
    if (w === selected) { updateWindowUI(); return; }
    if (selected && windows.includes(selected)) snapshot(selected);
    selected = w || null;
    if (selected && load) loadIntoShell(selected);
    if (selected) S.winW = selected.width;
    updateWindowUI();
  }

  function cycleSelection(step) {
    if (!windows.length) return;
    const i = windows.indexOf(selected);
    const j = i < 0 ? (step > 0 ? 0 : windows.length - 1) : (i + step + windows.length) % windows.length;
    selectWindow(windows[j]);
  }

  function removeWindow(w) {
    const i = windows.indexOf(w);
    if (i < 0) return;
    if (w.anchor) guard('anchor delete', () => w.anchor.delete());
    windows.splice(i, 1);
    if (w === selected) {
      selected = null;   // already removed: nothing to snapshot
      const next = windows[Math.min(i, windows.length - 1)] || null;
      if (next) selectWindow(next); else updateWindowUI();
    } else updateWindowUI();
  }

  function pin(view) {
    if (!lastHit) { note('Point at a surface until the white ring appears, then tap.'); return; }
    if (windows.length >= MAX_WINDOWS) {
      const old = windows.shift();
      if (old.anchor) guard('anchor delete', () => old.anchor.delete());
      if (old === selected) selected = null;
    }
    // the new window starts with the shell's current technique (what the selected window showed)
    const { t, p } = currentTech();
    const camPos = [view.transform.position.x, view.transform.position.y, view.transform.position.z];
    const w = {
      techId: t ? t.id : null, params: clone(p), width: S.winW,
      axes: makeWindowAxes(lastHit.matrix, camPos, S.orient), pose: lastHit.matrix.slice(), anchor: null,
    };
    windows.push(w);
    selectWindow(w, { load: false });
    if (has('anchors') !== false && lastHit.result && lastHit.result.createAnchor) {
      lastHit.result.createAnchor().then((a) => {
        if (windows.includes(w)) w.anchor = a; else guard('anchor delete', () => a.delete());
      }).catch((e) => recordError('createAnchor', e));
    }
    updateWindowUI();
  }

  function updateAnchors(frame) {
    let n = 0;
    for (const w of windows) {
      if (!w.anchor) continue;
      const tracked = frame.trackedAnchors ? frame.trackedAnchors.has(w.anchor) : true;
      if (!tracked) continue;
      const p = guard('anchor pose', () => frame.getPose(w.anchor.anchorSpace, refSpace));
      if (p) { w.pose = Array.from(p.transform.matrix); n++; }
    }
    D.anchors = n;
  }

  function clearWindows() {
    for (const w of windows) if (w.anchor) guard('anchor delete', () => w.anchor.delete());
    windows = [];
    selected = null;
    updateWindowUI();
  }

  // ---------------------------------------------------------------- 2-D overlay of the technique
  function drawTechOverlay(t, p, work, wipe) {
    if (!ovCanvas) return;
    const c = ovCanvas.getContext('2d');
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.round(ovCanvas.clientWidth * dpr), H = Math.round(ovCanvas.clientHeight * dpr);
    if (ovCanvas.width !== W || ovCanvas.height !== H) { ovCanvas.width = W; ovCanvas.height = H; }
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.clearRect(0, 0, W, H);
    if (!t || !t.overlay) return;
    // the view fills the screen and the working image fills the view
    const k = W / work.width, oy = (H - work.height * k) / 2;
    const info = { canvasWidth: W, canvasHeight: H, dpr, width: work.width, height: work.height,
      scale: k, offsetX: 0, offsetY: oy, toCanvas: (x, y) => [x * k, oy + y * k], wipe };
    c.save();
    if (wipe != null) { c.beginPath(); c.rect(wipe * W, 0, W, H); c.clip(); }
    guard(`overlay ${t.id}`, () => t.overlay(c, info, p));
    c.restore();
  }

  // ---------------------------------------------------------------- AR panel (inside the DOM overlay)
  let modeBox, noteLine, capA, capB, winCount, selLine, widthSlider, winBtns, dbgPre, dbgBox, modeSeg;

  function buildPanel() {
    ovCanvas = el('canvas', { class: 'xr-ov', 'aria-hidden': 'true' });
    root.prepend(ovCanvas);
    const modeSel = el('select', { 'aria-label': 'AR mode' });
    for (const m of MODES) modeSel.append(el('option', { value: m.value, text: m.label }));
    modeSel.value = S.mode;
    modeSel.addEventListener('change', () => { S.mode = userMode = modeSel.value; buildModeControls(); });
    modeSeg = modeSel;
    const collapse = el('button', { type: 'button', class: 'xr-mini', 'aria-expanded': 'true', text: '–' });
    const head = el('div', { class: 'xr-head' }, el('span', { class: 'xr-tag', text: 'AR' }), modeSel, collapse);
    modeBox = el('div', { class: 'xr-mode' });
    noteLine = el('p', { class: 'xr-note', hidden: true });
    capA = el('button', { type: 'button', class: 'btn', text: 'Capture A' });
    capB = el('button', { type: 'button', class: 'btn', text: 'Capture B' });
    capA.addEventListener('click', () => { captureReq = 'A'; });
    capB.addEventListener('click', () => { captureReq = 'B'; });
    const exitB = el('button', { type: 'button', class: 'btn primary', text: 'Exit AR' });
    exitB.addEventListener('click', exit);
    const dbgT = el('button', { type: 'button', class: 'btn', 'aria-pressed': String(S.debug), text: 'Debug' });
    dbgT.addEventListener('click', () => { S.debug = !S.debug; dbgT.setAttribute('aria-pressed', String(S.debug)); dbgBox.hidden = !S.debug; refreshDebug(true); });
    const row = el('div', { class: 'xr-row' }, capA, capB, dbgT, exitB);
    dbgPre = el('pre', { class: 'xr-dbg-pre' });
    const tog = (label, key) => {
      const b = el('input', { type: 'checkbox' });
      b.checked = !!S[key];
      b.addEventListener('change', () => { S[key] = b.checked; });
      return el('label', { class: 'xr-check' }, b, el('span', { text: label }));
    };
    const method = seg([{ value: 'sample', label: 'sample' }, { value: 'blit', label: 'blit' }], S.camMethod, (v) => { S.camMethod = v; });
    const logB = el('button', { type: 'button', class: 'btn', text: 'Log report' });
    logB.addEventListener('click', () => { console.log('[vision-lens xr] report', JSON.stringify(report(), null, 1)); note('Report written to the console (chrome://inspect).'); });
    dbgBox = el('div', { class: 'xr-dbg', hidden: !S.debug },
      dbgPre,
      el('div', { class: 'xr-dbg-tools' },
        tog('flip camera image', 'camFlip'),
        el('span', { class: 'xr-lab', text: 'camera copy' }), method,
        tog('depth: flip view v', 'depthFlipIn'), tog('depth: flip buffer rows', 'depthFlipOut'), logB));
    const body = el('div', { class: 'xr-body' }, modeBox, noteLine, row, dbgBox);
    panel = el('section', { class: 'xr-panel panel', 'aria-label': 'AR controls' }, head, body);
    collapse.addEventListener('click', () => {
      const hide = !body.hidden;
      body.hidden = hide;
      collapse.textContent = hide ? '+' : '–';
      collapse.setAttribute('aria-expanded', String(!hide));
    });
    root.append(panel);
    // depth modes need depth
    const depthOk = D.depthUsage === 'cpu-optimized' || (D.depthUsage == null && has('depth-sensing') !== false);
    for (const o of modeSel.options) {
      const m = MODES.find((x) => x.value === o.value);
      if (m.depth && !depthOk) o.disabled = true;
      if (o.value === 'windows' && !hitSource) o.disabled = true;
    }
    buildModeControls();
    updateCaptureButtons();
    refreshDebug(true);
  }

  function buildModeControls() {
    if (!modeBox) return;
    modeBox.innerHTML = '';
    if (modeSeg) modeSeg.value = S.mode;
    const add = (...n) => modeBox.append(...n);
    switch (S.mode) {
      case 'filter':
        add(el('p', { class: 'xr-hint', text: 'The technique picked below runs on the camera image. Compare (View) shows the original on the left.' }));
        if (D.modeFallback) add(el('p', { class: 'xr-hint', text: D.modeFallback }));
        break;
      case 'depth': {
        const legend = el('div', { class: 'xr-legend' });
        const labels = el('div', { class: 'xr-legend-lab num' });
        const upd = () => { labels.innerHTML = ''; for (const f of [0, 0.25, 0.5, 0.75, 1]) labels.append(el('span', { text: `${(S.depthMax * f).toFixed(f === 0 ? 0 : 1)}` })); labels.append(el('span', { class: 'xr-unit', text: 'm' })); };
        upd();
        add(slider('colour scale up to', { min: 0.5, max: 8, step: 0.1, value: S.depthMax, dec: 1 }, (v) => { S.depthMax = v; upd(); }), legend, labels);
        break;
      }
      case 'threshold':
        add(slider('near', { min: 0, max: 8, step: 0.05, value: S.near }, (v) => { S.near = v; }),
          slider('far', { min: 0, max: 8, step: 0.05, value: S.far }, (v) => { S.far = v; }),
          el('p', { class: 'xr-hint', text: 'Red: pixels whose depth is between near and far.' }));
        break;
      case 'gated':
        add(seg([{ value: 'near', label: 'nearer than' }, { value: 'far', label: 'farther than' }], S.gateNearer ? 'near' : 'far', (v) => { S.gateNearer = v === 'near'; }),
          slider('distance', { min: 0.1, max: 6, step: 0.05, value: S.gateDist }, (v) => { S.gateDist = v; }),
          el('p', { class: 'xr-hint', text: 'The technique picked below is applied only on that side of the distance.' }));
        break;
      case 'edges':
        add(seg([{ value: 'overlay', label: 'overlay' }, { value: 'split', label: 'split' }], S.edgeSplit ? 'split' : 'overlay', (v) => { S.edgeSplit = v === 'split'; }),
          slider('intensity gain', { min: 0.2, max: 6, step: 0.1, value: S.gainI, unit: '×', dec: 1 }, (v) => { S.gainI = v; }),
          slider('depth gain', { min: 0.2, max: 20, step: 0.2, value: S.gainD, unit: '×', dec: 1 }, (v) => { S.gainD = v; }),
          el('p', { class: 'xr-hint', text: 'White: Sobel magnitude of the grey image. Red: Sobel magnitude of depth, divided by depth. Split: intensity left, depth right (at the compare line if on).' }));
        break;
      case 'windows': {
        winCount = el('span', { class: 'xr-lab num' });
        selLine = el('p', { class: 'xr-lab num xr-sel' });
        const b = (text, fn) => { const x = el('button', { type: 'button', class: 'btn', text }); x.addEventListener('click', fn); return x; };
        const pinB = b('Pin here', () => { pinRequested = true; });
        const prevB = b('Previous', () => cycleSelection(-1));
        const nextB = b('Next', () => cycleSelection(1));
        const remB = b('Remove selected', () => removeWindow(selected));
        const clr = b('Clear windows', clearWindows);
        winBtns = { prevB, nextB, remB, clr };
        widthSlider = slider('window width', { min: 0.1, max: 1.5, step: 0.05, value: S.winW }, (v) => {
          S.winW = v;
          if (selected) selected.width = v;
        });
        add(el('p', { class: 'xr-hint', text: 'Tap a surface to pin a window. Tap a window to select it; the picker and sliders then change that window.' }),
          el('div', { class: 'xr-row' }, pinB, prevB, nextB, winCount),
          selLine,
          el('div', { class: 'xr-row' }, remB, clr),
          widthSlider,
          seg([{ value: 'surface', label: 'on the surface' }, { value: 'camera', label: 'facing me' }], S.orient, (v) => { S.orient = v; }));
        updateWindowUI();
        break;
      }
      default: break;
    }
  }

  const techTitle = (id) => (id && byId[id] ? byId[id].title : 'none');
  let selKey = '';
  /** Window count, selection readout, button states and the width slider. */
  function updateWindowUI() {
    if (winCount) winCount.textContent = `${windows.length} / ${MAX_WINDOWS} windows${has('anchors') === false ? ' (no anchors: fixed)' : ''}`;
    if (winBtns) {
      winBtns.prevB.disabled = winBtns.nextB.disabled = !windows.length || (windows.length === 1 && !!selected);
      winBtns.remB.disabled = !selected;
      winBtns.clr.disabled = !windows.length;
    }
    if (widthSlider && selected) widthSlider.setValue(selected.width);
    selKey = '';
    updateSelReadout();
  }
  /** "selected: 2 of 3 · Canny"; cheap enough to call every frame (only touches the DOM on change). */
  function updateSelReadout() {
    if (!selLine) return;
    const i = windows.indexOf(selected);
    const s = !windows.length ? 'No windows yet.'
      : i < 0 ? `selected: none of ${windows.length} · tap a window or use Previous / Next`
      : `selected: ${i + 1} of ${windows.length} · ${techTitle(winTech(selected).id)}`;
    if (s !== selKey) { selKey = s; selLine.textContent = s; }
  }
  function updateCaptureButtons() {
    if (!capA) return;
    capA.textContent = caps.A ? 'Capture A ✓' : 'Capture A';
    capB.textContent = caps.B ? 'Capture B ✓' : 'Capture B';
  }

  let lastNote = '';
  function setModeNote(needDepth, stillTech, camOK) {
    if (!noteLine) return;
    let s = '';
    if (!camOK && (S.mode === 'filter' || S.mode === 'gated' || S.mode === 'windows')) s = 'No camera image (camera-access not granted): filters cannot run. Depth modes still work.';
    else if (needDepth) s = has('depth-sensing') === false ? 'Depth sensing was not granted on this phone.' : D.depthUsage === 'gpu-optimized' ? 'Only GPU depth was granted; this page reads CPU depth.' : 'Waiting for depth… move the phone slowly.';
    else if (stillTech && S.mode === 'windows') s = `“${stillTech.title}” works on a single still image, so the selected window shows the plain camera image. Pick a live technique for it.`;
    else if (stillTech) s = `“${stillTech.title}” works on a single still image, so it is not run live in AR. Pick a live technique, or use Capture A/B.`;
    if (s !== lastNote) { lastNote = s; noteLine.textContent = s; noteLine.hidden = !s; }
  }

  // ---------------------------------------------------------------- debug panel
  function report() {
    return {
      supported: D.supported, reason: D.reason, requested: D.requested, attempts: D.attempts,
      granted: D.granted || '(session.enabledFeatures not exposed)', domOverlay: D.overlay,
      binding: D.binding, camera: D.camera, cameraTexture: D.cameraTex, cameraCopy: { flip: S.camFlip, method: S.camMethod },
      viewport: D.viewport, framebuffer: D.fb, views: D.views, work: D.work, floatTargets: D.float,
      depth: { usage: D.depthUsage, format: D.depthFormat, ...(D.depth || {}), check: D.depthCheck, flipIn: S.depthFlipIn, flipOut: S.depthFlipOut },
      hitTest: { source: D.hitSource, hit: D.hit }, anchorsTracked: D.anchors, windows: windows.length,
      selected: windows.indexOf(selected), windowTechs: windows.map((w) => winTech(w).id),
      windowWidths: windows.map((w) => w.width), lastTap: D.lastTap, modeFallback: D.modeFallback || undefined,
      fps: +D.fps.toFixed(1), frames: D.frames, framesWithoutPose: D.noPose, mode: S.mode,
      technique: state ? state.techId : null,
      errors: Object.fromEntries([...D.errors].map(([k, v]) => [k, `${v.message} (×${v.count})`])),
      userAgent: D.ua,
    };
  }

  function refreshDebug(force) {
    if (!dbgPre || (!S.debug && !force)) return;
    const r = report();
    const lines = [
      `features  ${Array.isArray(r.granted) ? r.granted.join(', ') : r.granted}`,
      `overlay   ${r.domOverlay || '–'}   views ${r.views}   fps ${r.fps}   frames ${r.frames} (no pose ${r.framesWithoutPose})`,
      `camera    binding ${r.binding ? 'yes' : 'no'}   image ${r.camera ? `${r.camera.width}×${r.camera.height}` : '–'}   texture ${r.cameraTexture ? 'yes' : 'no'}`,
      `viewport  ${r.viewport ? `${r.viewport.width}×${r.viewport.height} @${r.viewport.x},${r.viewport.y}` : '–'}   fb ${r.framebuffer ? `${r.framebuffer.width}×${r.framebuffer.height}` : '–'}   work ${r.work ? `${r.work.width}×${r.work.height}` : '–'} ${r.floatTargets ? 'f16' : 'u8'}`,
      `depth     ${r.depth.usage || '–'} / ${r.depth.format || '–'}   ${r.depth.width ? `${r.depth.width}×${r.depth.height}` : '–'}   raw→m ${r.depth.rawValueToMeters ?? '–'}   valid ${r.depth.valid != null ? (100 * r.depth.valid).toFixed(0) + '%' : '–'}`,
      `M         ${r.depth.M || '–'}`,
      ...(r.depth.check || []).map((s) => `  ${s}`),
      `hit test  source ${r.hitTest.source ? 'yes' : 'no'}   hit ${r.hitTest.hit ? 'yes' : 'no'}   anchors ${r.anchorsTracked}   windows ${r.windows}`,
      `windows   ${r.windowTechs.length ? r.windowTechs.map((id, i) => `${i + 1}${i === r.selected ? '*' : ''} ${id || '–'}`).join('  ') : '–'}   (* = selected, live)`,
      `last tap  ${r.lastTap || '–'}`,
      'errors' + (Object.keys(r.errors).length ? '' : '    none'),
      ...Object.entries(r.errors).map(([k, v]) => `  ${k}: ${v}`),
    ];
    dbgPre.textContent = lines.join('\n');
  }

  // ---------------------------------------------------------------- demos
  function openEpipolarDemo() {
    const pair = makeSyntheticPair();
    return openResults(pair.A, pair.B, {
      title: 'Synthetic pair (demo)', start: 'epi',
      note: 'Two renders of a textured scene from known poses, packed like AR captures A and B. Matches that are consistent with the known relative pose are green; tap a point to see its epipolar line.',
    });
  }

  if (typeof location !== 'undefined' && new URLSearchParams(location.search).get('demo') === 'epipolar') {
    setTimeout(() => guard('demo', openEpipolarDemo), 0);
  }

  return {
    ready, enter, exit, openEpipolarDemo,
    openResults: (A, B, o) => openResults(A, B, o),
    get session() { return session; },
    get captures() { return caps; },
    settings: S, debug: D, report,
  };
}
