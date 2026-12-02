// Module worker for CPU "still" and "pair" techniques.
// Message in:  {id, techId, image: {width, height, data: Uint8ClampedArray}, params}       (kind 'still')
//              {id, techId, pair: true, imageA, imageB, params}                            (kind 'pair')
// Messages out: {id, progress} while running, then
//               {id, ok: true, result: {image?, text?, overlay?, overlayData?}} or {id, ok: false, error}
// Only data crosses this boundary: drawOverlay / drawPair are looked up on the main thread.
import { byId } from './techniques/index.js';
import { makeHelpers, makeImage } from './stillhelpers.js';

const asImage = (im) => makeImage(im.width, im.height, new Uint8ClampedArray(im.data.buffer, im.data.byteOffset, im.data.byteLength));

self.onmessage = async (e) => {
  const { id, techId, image, imageA, imageB, pair, params } = e.data || {};
  try {
    const t = byId[techId];
    let last = 0;
    const helpers = makeHelpers((f) => {
      const now = Date.now();
      if (now - last > 80) { last = now; self.postMessage({ id, progress: Math.max(0, Math.min(1, +f || 0)) }); }
    });
    let res;
    if (pair) {
      if (!t || typeof t.runPair !== 'function') throw new Error('Unknown pair technique: ' + techId);
      res = (await t.runPair(asImage(imageA), asImage(imageB), params, helpers)) || {};
    } else {
      if (!t || typeof t.runStill !== 'function') throw new Error('Unknown still technique: ' + techId);
      res = (await t.runStill(asImage(image), params, helpers)) || {};
    }
    const out = {
      text: res.text == null ? null : String(res.text),
      overlay: Array.isArray(res.overlay) ? res.overlay : null,
      overlayData: res.overlayData == null ? null : res.overlayData,
      image: null,
    };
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
