// Pure parameter helpers: defaults, sanitising values read from the URL hash,
// and building the hash. No DOM, so tools/test.mjs can import it.

/** Hash keys used by the page itself; technique param ids must not use these. */
export const GLOBAL_KEYS = ['t', 'q', 'hist', 'hm', 'cmp', 'fit', 'sr'];

export const GLOBAL_DEFAULTS = { q: 960, hist: false, hm: 'grey', cmp: true, fit: 'cover', sr: 'auto' };
/** Values of `sr`, the rate cap for still techniques on live video (see js/slowlive.js). */
export const SLOW_RATE_VALUES = ['auto', '2', '1', '0.5'];
export const QUALITIES = [480, 720, 960, 1280];

const KERNEL_LIMIT = 32;

function decimals(step) {
  const s = String(step);
  if (s.includes('e-')) return Number(s.split('e-')[1]);
  const i = s.indexOf('.');
  return i < 0 ? 0 : s.length - i - 1;
}

export function optionValues(def) {
  return (def.options || []).map((o) => (typeof o === 'object' ? String(o.value) : String(o)));
}

/** Snap a number to a range param's grid and clamp it. */
export function snapRange(def, v) {
  const min = def.min ?? 0, max = def.max ?? 1, step = def.step || 0;
  let x = Math.min(max, Math.max(min, v));
  if (step > 0) {
    x = min + Math.round((x - min) / step) * step;
    x = Math.min(max, Math.max(min, x));
    x = Number(x.toFixed(decimals(step)));
  }
  return x;
}

function cloneValue(v) {
  if (Array.isArray(v)) return v.slice();
  if (v && typeof v === 'object') return { ...v };
  return v;
}

/** A coordinate in 0..1, rounded to 3 decimals; NaN when not a finite number. */
function unit(v) {
  const x = typeof v === 'number' ? v : Number(String(v).trim());
  if (v === '' || v == null || !Number.isFinite(x)) return NaN;
  return Number(Math.min(1, Math.max(0, x)).toFixed(3));
}

/** Default parameter values of a technique. */
export function paramDefaults(tech) {
  const o = {};
  for (const p of tech.params || []) o[p.id] = cloneValue(p.value);
  return o;
}

/**
 * Turn an untrusted value (string from the hash, or anything from code) into a valid value
 * for `def`. Invalid input returns the default.
 */
export function sanitise(def, raw) {
  switch (def.type) {
    case 'range': {
      const v = typeof raw === 'number' ? raw : Number(String(raw).trim());
      if (raw === '' || raw == null || !Number.isFinite(v)) return def.value;
      return snapRange(def, v);
    }
    case 'select': {
      const s = String(raw);
      return optionValues(def).includes(s) ? s : def.value;
    }
    case 'toggle': {
      if (raw === true || raw === false) return raw;
      const s = String(raw).toLowerCase();
      if (s === '1' || s === 'true' || s === 'on') return true;
      if (s === '0' || s === 'false' || s === 'off') return false;
      return def.value;
    }
    case 'kernel3': {
      const parts = Array.isArray(raw) ? raw : String(raw).split(',');
      if (parts.length !== 9) return cloneValue(def.value);
      const out = [];
      for (const p of parts) {
        const v = typeof p === 'number' ? p : Number(String(p).trim());
        if (String(p).trim() === '' || !Number.isFinite(v)) return cloneValue(def.value);
        out.push(Number(Math.max(-KERNEL_LIMIT, Math.min(KERNEL_LIMIT, v)).toFixed(3)));
      }
      return out;
    }
    case 'point': {
      // {x, y} or 'x,y', both in 0..1 image coordinates (x right, y down)
      let x, y;
      if (raw && typeof raw === 'object') { x = unit(raw.x); y = unit(raw.y); }
      else { const parts = String(raw).split(','); if (parts.length === 2) { x = unit(parts[0]); y = unit(parts[1]); } }
      if (!Number.isFinite(x) || !Number.isFinite(y)) return cloneValue(def.value);
      return { x, y };
    }
    default:
      return def.value;
  }
}

export function encodeValue(def, v) {
  if (def.type === 'toggle') return v ? '1' : '0';
  if (def.type === 'kernel3') return v.join(',');
  if (def.type === 'point') return `${v.x},${v.y}`;
  return String(v);
}

function sameValue(a, b) {
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((x, i) => x === b[i]);
  if (a && b && typeof a === 'object' && typeof b === 'object') return a.x === b.x && a.y === b.y;
  return a === b;
}

function sanitiseGlobal(key, raw) {
  switch (key) {
    case 'q': { const v = Number(raw); return QUALITIES.includes(v) ? v : GLOBAL_DEFAULTS.q; }
    case 'hist': case 'cmp': return sanitise({ type: 'toggle', value: GLOBAL_DEFAULTS[key] }, raw);
    case 'hm': return raw === 'rgb' || raw === 'grey' ? raw : GLOBAL_DEFAULTS.hm;
    case 'fit': return raw === 'contain' || raw === 'cover' ? raw : GLOBAL_DEFAULTS.fit;
    case 'sr': return SLOW_RATE_VALUES.includes(String(raw)) ? String(raw) : GLOBAL_DEFAULTS.sr;
    default: return undefined;
  }
}

/**
 * Parse '#t=canny&sigma=1.5&q=720'. `byId` maps technique id -> technique.
 * Returns {techId|null, params (full, sanitised; null when no valid technique), globals (full)}.
 */
export function parseHash(hash, byId) {
  const s = String(hash || '').replace(/^#/, '');
  const sp = new URLSearchParams(s);
  const globals = { ...GLOBAL_DEFAULTS };
  for (const k of Object.keys(GLOBAL_DEFAULTS)) if (sp.has(k)) globals[k] = sanitiseGlobal(k, sp.get(k));
  const id = sp.get('t');
  const tech = id && Object.prototype.hasOwnProperty.call(byId, id) ? byId[id] : null;
  if (!tech) return { techId: null, params: null, globals };
  const params = paramDefaults(tech);
  for (const def of tech.params || []) {
    if (sp.has(def.id)) params[def.id] = sanitise(def, sp.get(def.id));
  }
  return { techId: tech.id, params, globals };
}

/** Build a hash with the technique id, its non-default params and non-default globals. */
export function buildHash(tech, params, globals = {}) {
  const sp = new URLSearchParams();
  sp.set('t', tech.id);
  for (const def of tech.params || []) {
    const v = params[def.id];
    if (v !== undefined && !sameValue(v, def.value)) sp.set(def.id, encodeValue(def, v));
  }
  for (const k of Object.keys(GLOBAL_DEFAULTS)) {
    if (k in globals && !sameValue(globals[k], GLOBAL_DEFAULTS[k])) {
      const v = globals[k];
      sp.set(k, typeof v === 'boolean' ? (v ? '1' : '0') : String(v));
    }
  }
  return '#' + sp.toString();
}
