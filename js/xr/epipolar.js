// Pose-aware SIFT viewer: two captures with known intrinsics and relative pose.
// Matches (js/techniques/l4b_sift.js) are coloured by their distance to the epipolar lines
// from F = K_b^-T [t]x R K_a^-1 (js/cpu/twoview.js); tapping a point in one image draws its
// epipolar line in the other.
//
//   const v = mountEpipolarView(container, { A, B });   // A, B: captures (see js/xr/index.js)
//   await v.ready; v.state; v.select('A', x, y); v.set({ threshold, ratio }); v.destroy();

import { buildEpipolarModel, computePairFeatures, classify, lineFor } from './epimodel.js';
import { pairLayout } from '../techniques/l4b_sift.js';
import { clipLine } from './xrmath.js';

const OK = '#1a8a3a', BAD = '#e30613', LINE = '#ffd60a';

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

function slider(label, { min, max, step, value, fmt }) {
  const out = el('output', { class: 'xr-val' });
  const input = el('input', { type: 'range', min, max, step, value, 'aria-label': label });
  const row = el('label', { class: 'xr-slider' }, el('span', { class: 'xr-lab', text: label }), out, input);
  const show = () => { out.textContent = fmt(Number(input.value)); };
  show();
  input.addEventListener('input', show);
  return { row, input, get: () => Number(input.value), set: (v) => { input.value = v; show(); } };
}

function toCanvas(img) {
  const c = document.createElement('canvas');
  c.width = img.width; c.height = img.height;
  const data = img.data instanceof Uint8ClampedArray ? img.data : new Uint8ClampedArray(img.data.buffer, img.data.byteOffset, img.data.byteLength);
  c.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(data), img.width, img.height), 0, 0);
  return c;
}

export function mountEpipolarView(container, { A, B, intro = null } = {}) {
  const canvas = el('canvas', { class: 'xr-epi-canvas', 'aria-label': 'Images A and B with SIFT matches; tap a point to see its epipolar line' });
  const status = el('p', { class: 'xr-epi-status', text: 'Computing SIFT features…' });
  const sThr = slider('consistent if within', { min: 0.5, max: 20, step: 0.5, value: 3, fmt: (v) => `${v.toFixed(1)} px` });
  const sRatio = slider('ratio test', { min: 0.5, max: 1, step: 0.01, value: 0.75, fmt: (v) => v.toFixed(2) });
  const showBad = el('input', { type: 'checkbox' });
  showBad.checked = true;
  const badRow = el('label', { class: 'xr-check' }, showBad, el('span', { text: 'show inconsistent matches' }));
  const legend = el('div', { class: 'xr-epi-legend' },
    el('span', { class: 'xr-key', style: `background:${OK}` }), el('span', { text: 'consistent with the pose' }),
    el('span', { class: 'xr-key', style: `background:${BAD}` }), el('span', { text: 'not consistent' }),
    el('span', { class: 'xr-key', style: `background:${LINE}` }), el('span', { text: 'epipolar line of the tapped point' }));
  const info = el('p', { class: 'xr-epi-info' });
  const warn = el('p', { class: 'xr-epi-warn', hidden: '' });
  const panel = el('div', { class: 'xr-epi-panel' }, intro, status, warn, legend, sThr.row, sRatio.row, badRow, info);
  const root = el('div', { class: 'xr-epi' }, el('div', { class: 'xr-epi-stage' }, canvas), panel);
  container.append(root);

  const state = { model: null, features: null, classes: null, selected: null, error: null, ready: false };
  let destroyed = false;
  const imgA = toCanvas(A.image), imgB = toCanvas(B.image);

  try {
    state.model = buildEpipolarModel(A, B);
    const m = state.model;
    const k = (K) => `f ${K.fx.toFixed(1)} / ${K.fy.toFixed(1)} px, c (${K.cx.toFixed(1)}, ${K.cy.toFixed(1)})`;
    info.textContent = `A: ${A.image.width}×${A.image.height}, ${k(m.Ka)}. B: ${B.image.width}×${B.image.height}, ${k(m.Kb)}. ` +
      `B relative to A: ${m.summary.rotDeg.toFixed(1)}° rotation, ${(m.summary.baseline * 100).toFixed(1)} cm baseline.`;
    if (m.warnings.length) { warn.hidden = false; warn.textContent = m.warnings.join(' '); }
  } catch (e) {
    state.error = String(e.message || e);
    status.textContent = `Could not build the two-view geometry: ${state.error}`;
  }

  let dpr = 1, W = 1, H = 1, layout = null;
  function resize() {
    const r = canvas.getBoundingClientRect();
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    W = Math.max(1, Math.round(r.width * dpr)); H = Math.max(1, Math.round(r.height * dpr));
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    draw();
  }

  function reclassify() {
    if (!state.features || !state.model) return;
    state.classes = classify(state.features, state.model, sRatio.get(), sThr.get());
    const c = state.classes;
    status.textContent = `${c.total} matches after the ratio test: ${c.inliers.length} within ${sThr.get().toFixed(1)} px of their epipolar lines, ${c.outliers.length} not. Tap a point in either image.`;
  }

  function draw() {
    const ctx = canvas.getContext('2d');
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = '#f4f4f4';
    ctx.fillRect(0, 0, W, H);
    layout = pairLayout(W, H, A.image, B.image, 6 * dpr);
    const L = layout, s = L.s;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(imgA, L.a.x, L.a.y, A.image.width * s, A.image.height * s);
    ctx.drawImage(imgB, L.b.x, L.b.y, B.image.width * s, B.image.height * s);
    const font = `${Math.round(12 * dpr)}px "IBM Plex Mono", Menlo, monospace`;
    ctx.font = font; ctx.textBaseline = 'top';
    for (const [o, t] of [[L.a, 'A'], [L.b, 'B']]) {
      ctx.fillStyle = 'rgba(255,255,255,.85)'; ctx.fillRect(o.x, o.y, 18 * dpr, 18 * dpr);
      ctx.fillStyle = '#000'; ctx.fillText(t, o.x + 5 * dpr, o.y + 3 * dpr);
    }
    const P = (o, x, y) => [o.x + (x + 0.5) * s, o.y + (y + 0.5) * s];
    const c = state.classes;
    if (c) {
      const lw = Math.max(1, dpr);
      const drawSet = (set, col) => {
        ctx.strokeStyle = col; ctx.lineWidth = lw;
        for (const m of set) {
          const pa = c.kpA[m.a], pb = c.kpB[m.b];
          const [xa, ya] = P(L.a, pa.x, pa.y), [xb, yb] = P(L.b, pb.x, pb.y);
          ctx.globalAlpha = 0.75;
          ctx.beginPath(); ctx.moveTo(xa, ya); ctx.lineTo(xb, yb); ctx.stroke();
          ctx.globalAlpha = 1;
          ctx.beginPath(); ctx.arc(xa, ya, 2.5 * dpr, 0, 2 * Math.PI); ctx.moveTo(xb + 2.5 * dpr, yb); ctx.arc(xb, yb, 2.5 * dpr, 0, 2 * Math.PI); ctx.stroke();
        }
      };
      if (showBad.checked) drawSet(c.outliers, BAD);
      drawSet(c.inliers, OK);
    }
    const sel = state.selected;
    if (sel && state.model) {
      const to = sel.which === 'A' ? B.image : A.image;
      const oFrom = sel.which === 'A' ? L.a : L.b, oTo = sel.which === 'A' ? L.b : L.a;
      const [x, y] = P(oFrom, sel.x, sel.y);
      ctx.strokeStyle = '#000'; ctx.lineWidth = 4 * dpr;
      ctx.beginPath(); ctx.arc(x, y, 7 * dpr, 0, 2 * Math.PI); ctx.stroke();
      ctx.strokeStyle = LINE; ctx.lineWidth = 2 * dpr;
      ctx.beginPath(); ctx.arc(x, y, 7 * dpr, 0, 2 * Math.PI); ctx.stroke();
      // the line, in pixel-index coordinates of the other image; clip to its rectangle
      const [a, b, cc] = lineFor(state.model, sel.which, sel.x, sel.y);
      // shift so the clip rectangle is [0, W] x [0, H] in edge coordinates (pixel centre at +0.5)
      const seg = clipLine([a, b, cc - 0.5 * a - 0.5 * b], to.width, to.height);
      if (seg) {
        ctx.save();
        ctx.beginPath(); ctx.rect(oTo.x, oTo.y, to.width * s, to.height * s); ctx.clip();
        const [p0, p1] = seg.map(([u, v]) => [oTo.x + u * s, oTo.y + v * s]);
        ctx.strokeStyle = '#000'; ctx.lineWidth = 4 * dpr;
        ctx.beginPath(); ctx.moveTo(...p0); ctx.lineTo(...p1); ctx.stroke();
        ctx.strokeStyle = LINE; ctx.lineWidth = 2 * dpr;
        ctx.beginPath(); ctx.moveTo(...p0); ctx.lineTo(...p1); ctx.stroke();
        ctx.restore();
      }
      if (sel.partner) {
        const [px, py] = P(oTo, sel.partner.x, sel.partner.y);
        ctx.strokeStyle = sel.partnerOk ? OK : BAD; ctx.lineWidth = 3 * dpr;
        ctx.beginPath(); ctx.arc(px, py, 7 * dpr, 0, 2 * Math.PI); ctx.stroke();
      }
    }
  }

  function select(which, x, y) {
    const c = state.classes;
    let px = x, py = y, partner = null, partnerOk = false;
    if (c) {
      // snap to the nearest matched keypoint within 12 px
      const kps = which === 'A' ? c.kpA : c.kpB;
      let best = 12 * 12, bi = -1;
      const all = [...c.inliers, ...c.outliers];
      for (const m of all) {
        const k = kps[which === 'A' ? m.a : m.b];
        const d = (k.x - x) ** 2 + (k.y - y) ** 2;
        if (d < best) { best = d; bi = all.indexOf(m); }
      }
      if (bi >= 0) {
        const m = all[bi];
        const k = kps[which === 'A' ? m.a : m.b];
        px = k.x; py = k.y;
        partner = which === 'A' ? c.kpB[m.b] : c.kpA[m.a];
        partnerOk = bi < c.inliers.length;
      }
    }
    state.selected = { which, x: px, y: py, partner, partnerOk };
    draw();
    return state.selected;
  }

  canvas.addEventListener('pointerdown', (e) => {
    if (!layout) return;
    const r = canvas.getBoundingClientRect();
    const X = (e.clientX - r.left) * dpr, Y = (e.clientY - r.top) * dpr;
    for (const [which, o, img] of [['A', layout.a, A.image], ['B', layout.b, B.image]]) {
      const x = (X - o.x) / layout.s - 0.5, y = (Y - o.y) / layout.s - 0.5;
      if (x >= -0.5 && y >= -0.5 && x <= img.width - 0.5 && y <= img.height - 0.5) { select(which, x, y); return; }
    }
  });
  sThr.input.addEventListener('input', () => { reclassify(); draw(); });
  sRatio.input.addEventListener('input', () => { reclassify(); draw(); });
  showBad.addEventListener('change', draw);

  const ro = new ResizeObserver(resize);
  ro.observe(canvas);

  // SIFT on the main thread, after the first paint
  const ready = new Promise((res) => setTimeout(res, 30)).then(() => {
    if (destroyed || state.error) return state;
    try {
      const t0 = performance.now();
      state.features = computePairFeatures(A, B);
      state.siftMs = performance.now() - t0;
      reclassify();
    } catch (e) {
      state.error = String(e.message || e);
      status.textContent = `SIFT failed: ${state.error}`;
      console.error(e);
    }
    state.ready = true;
    draw();
    return state;
  });
  resize();

  return {
    root, canvas, state, ready, select,
    set(p) {
      if ('threshold' in p) sThr.set(p.threshold);
      if ('ratio' in p) sRatio.set(p.ratio);
      reclassify(); draw();
    },
    destroy() { destroyed = true; ro.disconnect(); root.remove(); },
  };
}
