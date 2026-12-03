// Pure helpers for "slow-live" jobs: still techniques on live video and SIFT matching with a live
// second photo. No DOM, no WebGL: used by main.js, js/worker.js and tools/test.mjs.

/** Shortest time between two slow-live jobs (ms) for each value of the `sr` page option. */
export const SLOW_CAP_MS = { auto: 100, 2: 500, 1: 1000, 0.5: 2000 };

export function capMs(sr) { return SLOW_CAP_MS[sr] ?? SLOW_CAP_MS.auto; }

/** Long side of the image handed to a still technique: live video uses liveMaxSize when given. */
export function jobMaxSize(t, live) {
  const full = t.maxSize || 640;
  return live && t.liveMaxSize ? Math.min(full, t.liveMaxSize) : full;
}

/** A fresh rate record for state.slow. */
export function newRate() { return { hz: 0, ms: 0, width: 0, height: 0, count: 0, lastDone: 0, techId: null }; }

/**
 * Update a rate record when a slow-live result arrives at time `now` (ms) for a job started at
 * `t0`. hz is a smoothed rate of results (1 / time between consecutive results); ms is the time
 * from grabbing the frame to its result.
 */
export function noteResult(r, techId, now, t0, width, height) {
  if (r.techId !== techId) Object.assign(r, newRate(), { techId });
  if (r.lastDone && now > r.lastDone) {
    const f = 1000 / (now - r.lastDone);
    r.hz = r.hz ? 0.7 * r.hz + 0.3 * f : f;
  }
  r.lastDone = now;
  r.ms = Math.max(0, now - t0);
  r.width = width; r.height = height;
  r.count++;
  return r;
}

/** '2.4 Hz' ('– Hz' until two results have arrived). */
export function rateLabel(r) {
  if (!r || r.count < 2 || !r.hz) return '– Hz';
  return `${r.hz < 10 ? r.hz.toFixed(1) : r.hz.toFixed(0)} Hz`;
}

/**
 * Run one pair job. When the technique has pairFeatures(image, p) and pairMatch(fA, fB, p), the
 * features of photo A are kept in `cache` under msg.aKey (photo version + parameters), so a live
 * photo B only costs its own features and the matching. Otherwise runPair(A, B, p) is called.
 * Returns {res, aComputed}.
 */
export async function runPairJob(t, msg, helpers, cache, asImage = (im) => im) {
  if (typeof t.pairFeatures === 'function' && typeof t.pairMatch === 'function') {
    const key = msg.aKey == null ? null : `${t.id}|${msg.aKey}`;
    let fA;
    let aComputed = false;
    if (key != null && cache.key === key) fA = cache.features;
    else {
      fA = await t.pairFeatures(asImage(msg.imageA), msg.params, helpers);
      aComputed = true;
      cache.key = key; cache.features = fA;
    }
    const fB = await t.pairFeatures(asImage(msg.imageB), msg.params, helpers);
    return { res: (await t.pairMatch(fA, fB, msg.params, helpers)) || {}, aComputed };
  }
  return { res: (await t.runPair(asImage(msg.imageA), asImage(msg.imageB), msg.params, helpers)) || {}, aComputed: true };
}
