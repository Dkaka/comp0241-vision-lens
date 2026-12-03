// DOM side: technique picker, parameter controls generated from technique params,
// view options, wipe compare, histogram panel, messages. No WebGL here.
import { QUALITIES } from './params.js';

const $ = (sel, root = document) => root.querySelector(sel);

function el(tag, attrs = {}, html) {
  const e = document.createElement(tag);
  for (const k in attrs) {
    if (k === 'class') e.className = attrs[k];
    else if (k === 'dataset') Object.assign(e.dataset, attrs[k]);
    else e.setAttribute(k, attrs[k]);
  }
  if (html != null) e.innerHTML = html;
  return e;
}

function decimals(step) {
  const s = String(step);
  const i = s.indexOf('.');
  return i < 0 ? 0 : s.length - i - 1;
}

function fmt(def, v) {
  if (def.type !== 'range') return String(v);
  const d = decimals(def.step || 1);
  const s = Number(v).toFixed(d).replace('-', '−');
  return def.unit ? `${s} ${def.unit}` : s;
}

/** Text from a <template data-msg="key"> in index.html. */
export function message(key) {
  const t = document.querySelector(`template[data-msg="${key}"]`);
  return t ? t.innerHTML.trim() : key;
}

/** Extra About text from a <template data-about="id"> in index.html ('' when absent). */
export function aboutText(id) {
  const t = document.querySelector(`template[data-about="${id}"]`);
  return t ? t.innerHTML.trim() : '';
}

const GLOBAL_DEFS = [
  { id: 'cmp', label: 'Compare', type: 'toggle' },
  { id: 'hist', label: 'Histogram', type: 'toggle' },
  { id: 'hm', label: 'Histogram of', type: 'select', options: [{ value: 'grey', label: 'Grey' }, { value: 'rgb', label: 'RGB' }] },
  { id: 'q', label: 'Quality', type: 'select', options: QUALITIES.map((q) => ({ value: String(q), label: String(q) })) },
  { id: 'fit', label: 'Fit', type: 'select', options: [{ value: 'cover', label: 'Fill' }, { value: 'contain', label: 'Whole image' }] },
  { id: 'sr', label: 'Slow techniques', type: 'select', options: [{ value: 'auto', label: 'Auto' }, { value: '2', label: '2 Hz' }, { value: '1', label: '1 Hz' }, { value: '0.5', label: '0.5 Hz' }] },
];

export function createUI(h) {
  const ui = {};
  const app = $('#app');
  const controls = $('#controls');
  const sheet = $('#sheet');
  const lecturesNav = $('#lectures');
  const techsRow = $('#techs');
  let current = null;       // technique
  let currentLecture = null;
  const ctlById = new Map();
  const globalCtl = new Map();

  // ---- generic controls ----------------------------------------------------
  function segmented(def, value, onChange) {
    const wrap = el('div', { class: 'seg', role: 'radiogroup', 'aria-label': def.label.replace(/<[^>]+>/g, '') });
    const opts = def.options.map((o) => (typeof o === 'object' ? o : { value: o, label: String(o) }));
    const buttons = opts.map((o) => {
      const b = el('button', { type: 'button', role: 'radio', 'data-value': String(o.value) }, o.label);
      b.addEventListener('click', () => onChange(String(o.value)));
      wrap.appendChild(b);
      return b;
    });
    wrap.set = (v) => buttons.forEach((b) => {
      const on = b.dataset.value === String(v);
      b.setAttribute('aria-checked', on ? 'true' : 'false');
    });
    wrap.set(value);
    return wrap;
  }

  function control(def, value, onChange) {
    const row = el('div', { class: 'ctl ctl-' + def.type });
    const lab = el('div', { class: 'ctl-lab' });
    lab.appendChild(el('span', { class: 'ctl-name' }, def.label));
    const out = el('output', { class: 'num' });
    lab.appendChild(out);
    row.appendChild(lab);
    let set;
    if (def.type === 'range') {
      const input = el('input', { type: 'range', min: def.min, max: def.max, step: def.step || 'any', 'aria-label': def.label.replace(/<[^>]+>/g, '') });
      input.value = value;
      input.addEventListener('input', () => { out.textContent = fmt(def, Number(input.value)); onChange(Number(input.value)); });
      row.appendChild(input);
      set = (v) => { input.value = v; out.textContent = fmt(def, v); };
    } else if (def.type === 'select') {
      const opts = def.options.map((o) => (typeof o === 'object' ? o : { value: o, label: String(o) }));
      if (opts.length <= 5) {
        const seg = segmented(def, value, onChange);
        row.appendChild(seg);
        set = (v) => seg.set(v);
      } else {
        const sel = el('select', { 'aria-label': def.label });
        for (const o of opts) sel.appendChild(el('option', { value: String(o.value) }, o.label));
        sel.addEventListener('change', () => onChange(sel.value));
        row.appendChild(sel);
        set = (v) => { sel.value = String(v); };
      }
      out.remove();
    } else if (def.type === 'toggle') {
      row.classList.add('inline');
      const b = el('button', { type: 'button', class: 'tog', 'aria-pressed': 'false', 'aria-label': def.label.replace(/<[^>]+>/g, '') }, '<span></span>');
      let state = !!value;
      b.addEventListener('click', () => onChange(!state));
      lab.appendChild(b);
      out.remove();
      set = (v) => { state = !!v; b.setAttribute('aria-pressed', state ? 'true' : 'false'); };
    } else if (def.type === 'point') {
      // not a control: the value is set by tapping the image (main.js)
      row.classList.add('inline');
      lab.querySelector('.ctl-name').innerHTML = def.hint || 'Tap the image to set the seed';
      lab.appendChild(out);
      set = (v) => { out.textContent = v ? `${Number(v.x).toFixed(2)}, ${Number(v.y).toFixed(2)}` : ''; };
    } else if (def.type === 'kernel3') {
      out.remove();
      let k = value.slice();
      if (def.presets) {
        const pre = el('div', { class: 'seg wrap' });
        for (const ps of def.presets) {
          const b = el('button', { type: 'button' }, ps.label);
          b.addEventListener('click', () => onChange(ps.value.slice()));
          pre.appendChild(b);
        }
        row.appendChild(pre);
        pre.mark = (v) => [...pre.children].forEach((b, i) => {
          const same = def.presets[i].value.every((x, j) => x === v[j]);
          b.setAttribute('aria-pressed', same ? 'true' : 'false');
        });
        row._pre = pre;
      }
      const grid = el('div', { class: 'k3' });
      const cells = [];
      for (let i = 0; i < 9; i++) {
        const c = el('input', { type: 'text', inputmode: 'text', autocomplete: 'off', spellcheck: 'false', 'aria-label': `Kernel row ${1 + Math.floor(i / 3)} column ${1 + (i % 3)}` });
        c.addEventListener('change', () => {
          const v = Number(c.value.replace('−', '-'));
          if (Number.isFinite(v)) { k = k.slice(); k[i] = v; onChange(k); } else c.value = k[i];
        });
        c.addEventListener('focus', () => c.select());
        grid.appendChild(c);
        cells.push(c);
      }
      row.appendChild(grid);
      set = (v) => {
        k = v.slice();
        cells.forEach((c, i) => { if (document.activeElement !== c) c.value = String(k[i]); });
        if (row._pre) row._pre.mark(k);
      };
    }
    set(value);
    row.set = set;
    return row;
  }

  // ---- picker ------------------------------------------------------------------
  function buildLectures() {
    lecturesNav.innerHTML = '';
    for (const L of h.groups) {
      const b = el('button', { type: 'button', class: 'lec', 'data-lecture': L.id }, `<span class="num">${L.id}</span> ${L.name}`);
      b.addEventListener('click', () => {
        if (current && current.lecture === L.id) { showLecture(L.id); return; }
        // a lecture whose first entry opens another page only shows its chips
        if (L.techniques[0].kind === 'page') { showLecture(L.id); markTech(); return; }
        h.onTechnique(L.techniques[0].id);
      });
      lecturesNav.appendChild(b);
    }
  }

  function showLecture(id) {
    currentLecture = id;
    [...lecturesNav.children].forEach((b) => b.setAttribute('aria-pressed', b.dataset.lecture === id ? 'true' : 'false'));
    const L = h.groups.find((x) => x.id === id);
    techsRow.innerHTML = '';
    if (!L) return;
    for (const t of L.techniques) {
      const mark = { still: 'still', pair: 'two photos', page: 'page' }[t.kind];
      const b = el('button', { type: 'button', class: 'tech', 'data-tech': t.id }, t.title + (mark ? ` <span class="still-mark">${mark}</span>` : ''));
      b.addEventListener('click', () => h.onTechnique(t.id));
      techsRow.appendChild(b);
    }
    const on = lecturesNav.querySelector(`[data-lecture="${id}"]`);
    if (on && on.scrollIntoView) on.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }

  function markTech() {
    [...techsRow.children].forEach((b) => b.setAttribute('aria-pressed', current && b.dataset.tech === current.id ? 'true' : 'false'));
  }

  ui.setTechnique = (t, params) => {
    current = t;
    if (currentLecture !== t.lecture) showLecture(t.lecture);
    markTech();
    $('#title').textContent = t.title;
    $('#chip').textContent = `${t.lecture} ${t.group}`;
    controls.innerHTML = '';
    ctlById.clear();
    for (const def of t.params || []) {
      const c = control(def, params[def.id], (v) => h.onParam(def.id, v));
      controls.appendChild(c);
      ctlById.set(def.id, c);
    }
    $('#about-body').innerHTML = `<p>${t.blurb || ''}</p>${aboutText(t.id)}`;
  };

  ui.setParam = (id, v) => { const c = ctlById.get(id); if (c) c.set(v); };

  // ---- view options ------------------------------------------------------------
  function buildGlobals() {
    const box = $('#view-opts');
    box.innerHTML = '';
    for (const def of GLOBAL_DEFS) {
      const c = control(def, def.type === 'toggle' ? false : String(def.options[0].value), (v) => h.onGlobal(def.id, def.id === 'q' ? Number(v) : v));
      c.classList.add('g-' + def.id);
      box.appendChild(c);
      globalCtl.set(def.id, c);
    }
  }

  ui.setGlobals = (gl) => {
    for (const [k, c] of globalCtl) c.set(k === 'q' ? String(gl[k]) : gl[k]);
    app.classList.toggle('hist-on', !!gl.hist);
    app.classList.toggle('cmp-on', !!gl.cmp);
    $('#hist').hidden = !gl.hist;
    $('#wipe').hidden = !gl.cmp;
    $('#wipe-labels').hidden = !gl.cmp;
    $('#hist-lab').textContent = gl.hm === 'rgb' ? 'R G B' : 'Grey';
  };

  // ---- wipe ----------------------------------------------------------------------
  const wipe = $('#wipe');
  const handle = $('#wipe-handle');
  ui.setWipe = (x) => {
    wipe.style.left = (x * 100).toFixed(3) + '%';
    handle.setAttribute('aria-valuenow', String(Math.round(x * 100)));
  };
  function wipeFromEvent(e) {
    const r = app.getBoundingClientRect();
    return Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
  }
  handle.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    handle.setPointerCapture(e.pointerId);
    wipe.classList.add('drag');
  });
  handle.addEventListener('pointermove', (e) => {
    if (!handle.hasPointerCapture(e.pointerId)) return;
    h.onWipe(wipeFromEvent(e));
  });
  const end = (e) => { wipe.classList.remove('drag'); if (handle.hasPointerCapture(e.pointerId)) handle.releasePointerCapture(e.pointerId); };
  handle.addEventListener('pointerup', end);
  handle.addEventListener('pointercancel', end);
  handle.addEventListener('keydown', (e) => {
    const now = Number(handle.getAttribute('aria-valuenow') || 50) / 100;
    if (e.key === 'ArrowLeft') { h.onWipe(Math.max(0, now - 0.05)); e.preventDefault(); }
    if (e.key === 'ArrowRight') { h.onWipe(Math.min(1, now + 0.05)); e.preventDefault(); }
  });

  // ---- sheet -------------------------------------------------------------------------
  // Tapping the handle row folds the sheet down to that row alone.
  const grip = $('#grip');
  ui.setCollapsed = (on) => {
    sheet.classList.toggle('collapsed', !!on);
    grip.setAttribute('aria-expanded', on ? 'false' : 'true');
  };
  grip.addEventListener('click', () => ui.setCollapsed(!sheet.classList.contains('collapsed')));

  // ---- two-photo techniques ------------------------------------------------------
  ui.setPairMode = (on) => {
    $('#pair').hidden = !on;
    app.classList.toggle('pair-mode', !!on);
  };
  /** Thumbnail of a captured photo ('A' or 'B'), or null to clear it. */
  ui.setPairThumb = (which, img) => {
    const c = $('#thumb-' + which);
    const slot = c.closest('.pair-slot');
    slot.classList.toggle('has', !!img);
    if (!img) { c.width = 1; c.height = 1; c.getContext('2d').clearRect(0, 0, 1, 1); return; }
    c.width = img.width; c.height = img.height;
    c.getContext('2d').putImageData(img instanceof ImageData ? img : new ImageData(img.data, img.width, img.height), 0, 0);
  };
  /** Photo B slot: 'manual' (Capture B), or with live video and photo A, 'live' / 'hold'. */
  ui.setPairB = (mode) => {
    const b = $('[data-action="capB"]');
    b.querySelector('span').textContent = mode === 'live' ? 'B: live' : mode === 'hold' ? 'B: hold' : 'Capture B';
    b.dataset.mode = mode;
    if (mode === 'manual') b.removeAttribute('aria-pressed');
    else b.setAttribute('aria-pressed', mode === 'hold' ? 'true' : 'false');
  };
  /** showing: the matches canvas is up; ready: both photos and a result exist. */
  ui.setPairView = (showing, ready) => {
    app.classList.toggle('pair-on', !!showing);
    $('#pair-view').hidden = !showing;
    const b = $('#btn-pairview');
    b.disabled = !ready;
    b.textContent = showing ? 'Recapture' : 'Matches';
  };

  // ---- actions ---------------------------------------------------------------------
  app.addEventListener('click', (e) => {
    const b = e.target.closest('[data-action]');
    if (!b || b.disabled) return;
    h.onAction(b.dataset.action, e);
  });

  // ---- status ------------------------------------------------------------------------
  ui.setStats = (text) => { $('#stats').textContent = text; };

  ui.setMode = ({ source, frozen, canSwitch }) => {
    const f = $('#btn-freeze');
    f.textContent = source === 'camera' && !frozen ? 'Freeze' : source === 'camera' ? 'Resume' : 'Camera';
    f.setAttribute('aria-pressed', frozen ? 'true' : 'false');
    $('#btn-switch').disabled = !canSwitch;
    app.dataset.source = frozen ? 'frozen' : source;
  };

  ui.showStart = (on) => { $('#start').hidden = !on; };
  ui.startMessage = (html) => {
    const m = $('#start-msg');
    m.hidden = !html;
    m.innerHTML = html || '';
  };

  let noteTimer = 0;
  ui.note = (html, ms = 5000) => {
    const n = $('#note');
    n.innerHTML = html;
    n.hidden = false;
    clearTimeout(noteTimer);
    if (ms) noteTimer = setTimeout(() => { n.hidden = true; }, ms);
  };
  ui.clearNote = () => { $('#note').hidden = true; };

  ui.setBusy = (on, frac) => {
    const b = $('#busy');
    b.hidden = !on;
    if (on) $('#busy-fill').style.width = Math.round(100 * (frac || 0)) + '%';
  };
  ui.setStillText = (text) => {
    const s = $('#still-text');
    s.hidden = !text;
    s.textContent = text || '';
  };

  // ---- histogram panel -----------------------------------------------------------
  const hc = $('#hist-canvas');
  ui.drawHist = (hist, mode, cdf) => {
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const W = hc.clientWidth || 200, H = hc.clientHeight || 96;
    if (hc.width !== Math.round(W * dpr)) { hc.width = Math.round(W * dpr); hc.height = Math.round(H * dpr); }
    const c = hc.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    const chans = mode === 'rgb' ? [['r', '#e30613'], ['g', '#1a8a3a'], ['b', '#1f4fd6']] : [['grey', '#000']];
    let max = 1;
    for (const [k] of chans) for (let i = 0; i < 256; i++) max = Math.max(max, hist[k][i]);
    const x = (i) => (i / 255) * (W - 1) + 0.5;
    for (const [k, col] of chans) {
      if (mode === 'rgb') {
        c.strokeStyle = col; c.lineWidth = 1; c.beginPath();
        for (let i = 0; i < 256; i++) { const y = H - (hist[k][i] / max) * (H - 4); i ? c.lineTo(x(i), y) : c.moveTo(x(i), y); }
        c.stroke();
      } else {
        c.fillStyle = col;
        const bw = W / 256;
        for (let i = 0; i < 256; i++) {
          const hh = (hist[k][i] / max) * (H - 4);
          c.fillRect(i * bw, H - hh, Math.max(bw, 1), hh);
        }
      }
    }
    if (cdf) {
      c.strokeStyle = '#e30613'; c.lineWidth = 1.5; c.beginPath();
      for (let i = 0; i < 256; i++) { const y = H - cdf[i] * (H - 2) - 1; i ? c.lineTo(x(i), y) : c.moveTo(x(i), y); }
      c.stroke();
    }
  };

  buildLectures();
  buildGlobals();
  return ui;
}

