// Lecture 4A, Edges: Hough transform for lines (CPU still).
// runStill runs in a module worker: no document/window here. Lines are rasterised
// into the returned ImageData, so no drawOverlay is needed.

import { sobelEdges, houghLines, accumulatorToImageData, lineEndpoints } from '../cpu/hough.js';
import { makeImageData } from '../cpu/region.js';

const ACCENT = [227, 6, 19]; // #e30613

/** Draw a line of the given width into RGBA data by stamping discs along it. */
function drawLine(out, w, h, x1, y1, x2, y2, width, col) {
  const len = Math.hypot(x2 - x1, y2 - y1);
  const steps = Math.max(1, Math.ceil(len * 2));
  const r = width / 2, r2 = r * r, ri = Math.ceil(r);
  for (let s = 0; s <= steps; s++) {
    const cx = x1 + (x2 - x1) * s / steps, cy = y1 + (y2 - y1) * s / steps;
    const px = Math.round(cx), py = Math.round(cy);
    for (let dy = -ri; dy <= ri; dy++) for (let dx = -ri; dx <= ri; dx++) {
      const x = px + dx, y = py + dy;
      if (x < 0 || y < 0 || x >= w || y >= h || (x - cx) ** 2 + (y - cy) ** 2 > r2 + 0.25) continue;
      const j = (y * w + x) * 4;
      out[j] = col[0]; out[j + 1] = col[1]; out[j + 2] = col[2]; out[j + 3] = 255;
    }
  }
}

function ring(out, w, h, cx, cy, r, col) {
  for (let a = 0; a < 64; a++) {
    const t0 = a * Math.PI / 32, t1 = (a + 1) * Math.PI / 32;
    drawLine(out, w, h, cx + r * Math.cos(t0), cy + r * Math.sin(t0), cx + r * Math.cos(t1), cy + r * Math.sin(t1), 2, col);
  }
}

export const techniques = [
  {
    id: 'hough-lines',
    lecture: '4A',
    group: 'Edges',
    title: 'Hough lines',
    blurb: 'Each Canny edge pixel (x, y) votes for every line through it, d = x cos &theta; + y sin &theta; (origin at the top-left corner, y pointing down). Peaks in the (d, &theta;) accumulator with at least the threshold number of votes are reported as lines.',
    kind: 'still',
    liveMaxSize: 480,
    params: [
      { id: 'sigma', label: 'Blur σ', type: 'range', min: 0, max: 4, step: 0.1, value: 1 },
      { id: 'low', label: 'Canny low', type: 'range', min: 0, max: 500, step: 5, value: 50 },
      { id: 'high', label: 'Canny high', type: 'range', min: 0, max: 800, step: 5, value: 150 },
      { id: 'thetaStep', label: 'θ bin', type: 'range', min: 1, max: 10, step: 1, value: 1, unit: '°' },
      { id: 'rhoStep', label: 'd bin', type: 'range', min: 1, max: 10, step: 1, value: 1, unit: 'px' },
      { id: 'votes', label: 'Votes threshold', type: 'range', min: 10, max: 500, step: 5, value: 110 },
      { id: 'maxLines', label: 'Max lines', type: 'range', min: 1, max: 100, step: 1, value: 50 },
      { id: 'view', label: 'View', type: 'select', value: 'lines',
        options: [
          { value: 'lines', label: 'Lines over image' },
          { value: 'edges', label: 'Edge map' },
          { value: 'accumulator', label: 'Accumulator (d, θ)' },
        ] },
    ],
    async runStill(img, p) {
      const { width: w, height: h, data } = img;
      const e = sobelEdges(img, { sigma: +(p.sigma ?? 1), low: +(p.low ?? 50), high: +(p.high ?? 150) });
      const rhoStep = +(p.rhoStep ?? 1), thetaStepDeg = +(p.thetaStep ?? 1);
      const H = houghLines(e.edges, w, h, {
        rhoStep, thetaStepDeg,
        threshold: +(p.votes ?? 110),
        maxLines: +(p.maxLines ?? 50),
        nmsRadius: { rho: Math.max(10, 2 * rhoStep), theta: Math.max(5, 2 * thetaStepDeg) },
      });
      const view = p.view ?? 'lines';
      let out;
      if (view === 'accumulator') {
        // Resampled to the image size: theta 0-180 deg left to right, d from -dmax (top) to +dmax (bottom).
        out = accumulatorToImageData(H.accumulator, H.nRho, H.nTheta, w, h).data;
        out = new Uint8ClampedArray(out);
        const ringR = Math.max(5, Math.round(Math.min(w, h) / 60));
        for (const L of H.lines) {
          const cx = (L.thetaDeg / 180) * w;
          const cy = ((L.rho + H.rhoMax) / (2 * H.rhoMax)) * h;
          ring(out, w, h, cx, cy, ringR, [80, 200, 255]);
        }
      } else {
        out = new Uint8ClampedArray(w * h * 4);
        if (view === 'edges') {
          for (let i = 0, j = 0; i < w * h; i++, j += 4) {
            const v = e.edges[i]; out[j] = v; out[j + 1] = v; out[j + 2] = v; out[j + 3] = 255;
          }
        } else {
          out.set(data);
        }
        const lw = Math.max(2, Math.round(Math.max(w, h) / 320));
        for (const L of H.lines) {
          const s = lineEndpoints(L.rho, L.theta, w, h);
          if (s) drawLine(out, w, h, s.x1, s.y1, s.x2, s.y2, lw, ACCENT);
        }
      }
      let nEdge = 0;
      for (let i = 0; i < e.edges.length; i++) if (e.edges[i]) nEdge++;
      const n = H.lines.length;
      const top = H.lines.slice(0, 3)
        .map((L) => `(d ${L.rho.toFixed(0)} px, θ ${L.thetaDeg.toFixed(0)}°, ${L.votes})`).join(', ');
      return {
        image: makeImageData(out, w, h),
        text: `${n} line${n === 1 ? '' : 's'} from ${nEdge.toLocaleString('en-GB')} edge pixels` +
          (n ? `; strongest ${top}.` : '.') +
          (view === 'accumulator' ? ` Accumulator ${H.nTheta} × ${H.nRho} bins, θ left to right, d top to bottom.` : ''),
      };
    },
  },
];
