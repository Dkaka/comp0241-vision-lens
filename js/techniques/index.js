// Technique registry, ordered by lecture. To add a technique: export it from a lecture
// file's default array (or a new file imported here). See README.md, "Adding a technique".
import l2a from './l2a.js';
import l2b from './l2b.js';
import l3a from './l3a.js';
import l3b from './l3b.js';
import l4a from './l4a.js';
import l4b from './l4b.js';
import l6a from './l6a.js';
import { techniques as l3aRegion } from './l3a_region.js';
import { techniques as l4aHough } from './l4a_hough.js';
import { techniques as l4bSift } from './l4b_sift.js';

/** Entries that open a separate page instead of processing the camera image (kind 'page'). */
const pages = [
  {
    id: 'icp', lecture: '8A', group: 'Point clouds', title: 'ICP', kind: 'page', href: 'icp.html',
    blurb: 'Iterative closest point aligns two depth scans of the same room: pair each point with its nearest neighbour, ' +
           'find the rigid motion that best lines up the pairs, move the cloud and repeat.',
    params: [],
  },
];

/** Lecture order and the short name used on the lecture tabs. */
export const LECTURES = [
  { id: '2A', name: 'Camera' },
  { id: '2B', name: 'Histograms' },
  { id: '3A', name: 'Segmentation' },
  { id: '3B', name: 'Filters' },
  { id: '4A', name: 'Edges' },
  { id: '4B', name: 'Features' },
  { id: '6A', name: 'Pinhole' },
  { id: '8A', name: 'Point clouds' },
];

const all = [...l2a, ...l2b, ...l3a, ...l3aRegion, ...l3b, ...l4a, ...l4aHough, ...l4b, ...l4bSift, ...l6a, ...pages];
const order = (t) => {
  const i = LECTURES.findIndex((l) => l.id === t.lecture);
  return i < 0 ? LECTURES.length : i;
};

/** All techniques, stable-sorted by lecture. */
export const techniques = all
  .map((t, i) => ({ t, i }))
  .sort((a, b) => order(a.t) - order(b.t) || a.i - b.i)
  .map((x) => x.t);

/** id -> technique */
export const byId = Object.create(null);
for (const t of techniques) byId[t.id] = t;

/** Lectures that have at least one technique, each with its techniques. */
export function lectureGroups() {
  const seen = LECTURES.map((l) => ({ ...l, techniques: techniques.filter((t) => t.lecture === l.id) }));
  for (const t of techniques) {
    if (!LECTURES.some((l) => l.id === t.lecture) && !seen.some((l) => l.id === t.lecture)) {
      seen.push({ id: t.lecture, name: t.group, techniques: techniques.filter((x) => x.lecture === t.lecture) });
    }
  }
  return seen.filter((l) => l.techniques.length);
}
