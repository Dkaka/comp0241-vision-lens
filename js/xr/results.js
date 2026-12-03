// After AR: a full-screen sheet with the two captures, an ICP tab (mountIcpView on the two
// depth clouds, the tracked relative pose as the reference) and a pose-aware SIFT tab
// (mountEpipolarView). Also used by the desktop demo on the synthetic pair.

import { mountIcpView } from '../icp/view.js';
import { depthFrameToCloud, relativePoseFromXRViews, mat4Identity } from '../icp/icp.js';
import { mountEpipolarView } from './epipolar.js';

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

/** Load a stylesheet next to the page once (relative to this module, so it works on a sub-path). */
export function ensureStylesheet(rel) {
  const href = new URL(rel, import.meta.url).href;
  if ([...document.querySelectorAll('link[rel="stylesheet"]')].some((l) => l.href === href)) return;
  document.head.append(el('link', { rel: 'stylesheet', href }));
}

/** Point clouds and the reference pose for ICP from two captures with depth. */
export function cloudsFromCaptures(A, B, { step = 1, maxDepth = 6 } = {}) {
  const frame = (c) => depthFrameToCloud({
    width: c.depth.width, height: c.depth.height, data: c.depth.data,
    rawValueToMeters: c.depth.rawValueToMeters, projectionMatrix: c.projectionMatrix,
    normDepthBufferFromNormView: c.depth.normDepthBufferFromNormView,
  }, { step, maxDepth });
  return { cloudA: frame(A), cloudB: frame(B), reference: relativePoseFromXRViews(A.viewMatrix, B.viewMatrix) };
}

/** JSON-friendly copy of a capture (image as a PNG data URL). */
function serialise(c) {
  let png = null;
  try {
    const cv = document.createElement('canvas');
    cv.width = c.image.width; cv.height = c.image.height;
    cv.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(c.image.data), c.image.width, c.image.height), 0, 0);
    png = cv.toDataURL('image/png');
  } catch { png = null; }
  return {
    image: png, imageWidth: c.image.width, imageHeight: c.image.height,
    projectionMatrix: Array.from(c.projectionMatrix), viewMatrix: Array.from(c.viewMatrix),
    timestamp: c.timestamp, camera: c.camera, viewport: c.viewport,
    depth: c.depth ? { ...c.depth, data: Array.from(c.depth.data), normDepthBufferFromNormView: Array.from(c.depth.normDepthBufferFromNormView || []) } : null,
  };
}

/**
 * Open the results sheet. Returns { root, close(), icp, epi }.
 * opts: { title, note, onClose }
 */
export function openResults(A, B, opts = {}) {
  ensureStylesheet('../../icp.css');
  ensureStylesheet('../../xr.css');
  const hasDepth = !!(A.depth && B.depth);
  const close = el('button', { type: 'button', class: 'btn', text: 'Close' });
  const save = el('button', { type: 'button', class: 'btn', text: 'Save pair' });
  const tabIcp = el('button', { type: 'button', class: 'xr-tab', 'aria-pressed': 'false', text: 'ICP (depth)' });
  const tabEpi = el('button', { type: 'button', class: 'xr-tab', 'aria-pressed': 'false', text: 'SIFT + epipolar lines' });
  if (!hasDepth) { tabIcp.disabled = true; tabIcp.title = 'Both captures need a depth buffer'; }
  const head = el('header', { class: 'xr-res-bar' },
    el('span', { class: 'xr-res-tag', text: 'COMP0241 / Vision Lens' }),
    el('h2', { class: 'xr-res-title', text: opts.title || 'Captures A and B' }),
    el('div', { class: 'xr-res-tabs' }, tabIcp, tabEpi), el('div', { class: 'xr-res-actions' }, save, close));
  const note = opts.note ? el('p', { class: 'xr-res-note', text: opts.note }) : null;
  const body = el('main', { class: 'xr-res-body' });
  const root = el('div', { class: 'xr-results', role: 'dialog', 'aria-label': 'AR captures' }, head, note, body);
  document.body.append(root);

  const res = { root, icp: null, epi: null, tab: null };

  function showIcp() {
    if (!hasDepth) return;
    res.tab = 'icp';
    tabIcp.setAttribute('aria-pressed', 'true'); tabEpi.setAttribute('aria-pressed', 'false');
    if (res.epi) { res.epi.root.hidden = true; }
    if (res.icp) { res.icp.root.hidden = false; return; }
    try {
      const { cloudA, cloudB, reference } = cloudsFromCaptures(A, B);
      const useTracked = el('input', { type: 'checkbox' });
      const intro = el('div', { class: 'icp-intro' },
        el('p', { text: `Black: depth of capture A (${cloudA.length / 3} points); red: capture B (${cloudB.length / 3} points), both in their own camera frames. The error readout compares ICP with the pose the phone tracked between the two captures.` }),
        el('label', { class: 'icp-check' }, useTracked, el('span', { text: 'start from the tracked pose' })));
      useTracked.addEventListener('change', () => {
        res.icp.setClouds({ cloudA, cloudB, reference, initial: useTracked.checked ? reference : mat4Identity() });
      });
      res.icp = mountIcpView(body, { cloudA, cloudB, reference, intro });
    } catch (e) {
      console.error(e);
      body.append(el('p', { class: 'xr-res-note', text: `ICP view failed: ${e.message || e}` }));
    }
  }
  function showEpi() {
    res.tab = 'epi';
    tabEpi.setAttribute('aria-pressed', 'true'); tabIcp.setAttribute('aria-pressed', 'false');
    if (res.icp) res.icp.root.hidden = true;
    if (res.epi) { res.epi.root.hidden = false; return; }
    res.epi = mountEpipolarView(body, { A, B });
  }
  tabIcp.addEventListener('click', showIcp);
  tabEpi.addEventListener('click', showEpi);
  save.addEventListener('click', () => {
    const blob = new Blob([JSON.stringify({ format: 'vision-lens-xr-pair-1', A: serialise(A), B: serialise(B) })], { type: 'application/json' });
    const a = el('a', { href: URL.createObjectURL(blob), download: 'vision-lens-ar-pair.json' });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  });
  res.close = () => {
    if (res.icp) res.icp.destroy();
    if (res.epi) res.epi.destroy();
    root.remove();
    if (opts.onClose) opts.onClose();
  };
  close.addEventListener('click', res.close);
  if (opts.start === 'icp' && hasDepth) showIcp(); else showEpi();
  return res;
}
