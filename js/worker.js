// Module worker for CPU "still" techniques.
// Message in:  {id, techId, image: {width, height, data: Uint8ClampedArray}, params}
// Messages out: {id, progress} while running, then
//               {id, ok: true, result: {image?, text?, overlay?}} or {id, ok: false, error}
import { byId } from './techniques/index.js';
import { makeHelpers, makeImage } from './stillhelpers.js';

self.onmessage = async (e) => {
  const { id, techId, image, params } = e.data || {};
  try {
    const t = byId[techId];
    if (!t || typeof t.runStill !== 'function') throw new Error('Unknown still technique: ' + techId);
    const img = makeImage(image.width, image.height, new Uint8ClampedArray(image.data.buffer, image.data.byteOffset, image.data.byteLength));
    let last = 0;
    const helpers = makeHelpers((f) => {
      const now = Date.now();
      if (now - last > 80) { last = now; self.postMessage({ id, progress: Math.max(0, Math.min(1, +f || 0)) }); }
    });
    const res = (await t.runStill(img, params, helpers)) || {};
    const out = { text: res.text == null ? null : String(res.text), overlay: Array.isArray(res.overlay) ? res.overlay : null, image: null };
    const transfer = [];
    if (res.image) {
      const d = new Uint8ClampedArray(res.image.data);
      out.image = { width: res.image.width, height: res.image.height, data: d };
      transfer.push(d.buffer);
    }
    self.postMessage({ id, ok: true, result: out }, transfer);
  } catch (err) {
    self.postMessage({ id, ok: false, error: String((err && err.message) || err) });
  }
};
