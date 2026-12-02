// Load the bundled depth pair (data/icp/) and turn both frames into point clouds.
// `base` is a relative URL to the data folder, e.g. 'data/icp/' (pages are served from a sub-path).
import { unproject } from './icp.js';

export async function loadDepthPair(base = 'data/icp/', { step = 1, maxDepth = 6 } = {}) {
  const dir = new URL(base, document.baseURI);
  const meta = await (await fetch(new URL('pair.json', dir))).json();
  const frame = async (name) => {
    const res = await fetch(new URL(name, dir));
    if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
    const buf = await res.arrayBuffer();
    const dv = new DataView(buf), n = meta.width * meta.height, depth = new Float32Array(n);
    for (let i = 0; i < n; i++) depth[i] = dv.getUint16(2 * i, true) / 1000; // little-endian mm -> m
    return unproject({ width: meta.width, height: meta.height, depth }, meta.intrinsics, { step, maxDepth });
  };
  const [cloudA, cloudB] = await Promise.all([frame(meta.files.a), frame(meta.files.b)]);
  return { cloudA, cloudB, reference: meta.T_A_B, meta };
}
