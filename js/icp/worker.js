// Module worker: runs ICP iterations off the main thread.
// Messages in:  { id, type: 'ping' | 'source' | 'target' | 'step', cloud?, T?, opts? }
// Messages out: { id, ok: true, result? } or { id, ok: false, error }
import { createSession } from './icp.js';

const session = createSession();

self.onmessage = (ev) => {
  const { id, type } = ev.data;
  try {
    if (type === 'ping') {
      self.postMessage({ id, ok: true });
    } else if (type === 'source') {
      session.setSource(ev.data.cloud);
      self.postMessage({ id, ok: true });
    } else if (type === 'target') {
      session.setTarget(ev.data.cloud);
      self.postMessage({ id, ok: true });
    } else if (type === 'step') {
      const result = session.step(ev.data.T, ev.data.opts);
      self.postMessage({ id, ok: true, result }, result.pairs ? [result.pairs.buffer] : []);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err && err.message || err) });
  }
};
