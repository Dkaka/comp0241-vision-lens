// Pure part of the pose-aware matching viewer: intrinsics, relative pose and F from two
// captures, plus SIFT matching and classification. No DOM (tested in tools/test_xr.mjs).
//
// A capture is { image: {width, height, data}, projectionMatrix, viewMatrix, ... } (see index.js).
// Intrinsics: the camera image is aligned with its XRView (raw-camera-access spec), so the
// captured image's normalised coordinates are the view's; K follows from the projection matrix
// and the CAPTURED image size (intrinsicsForImage). The viewport size does not enter.

import { intrinsicsForImage, poseSummary } from './xrmath.js';
import { fundamentalFromPose, relativePoseFromGL, classifyMatches, epipolarLine, transpose3 } from '../cpu/twoview.js';
import { computeFeatures, pairData, ratioMatches } from '../techniques/l4b_sift.js';

export function buildEpipolarModel(A, B) {
  const Ka = intrinsicsForImage(A.projectionMatrix, A.image.width, A.image.height);
  const Kb = intrinsicsForImage(B.projectionMatrix, B.image.width, B.image.height);
  const { R, t } = relativePoseFromGL(Array.from(A.viewMatrix), Array.from(B.viewMatrix));
  const F = fundamentalFromPose(Ka.K, Kb.K, R, t);
  const summary = poseSummary(R, t);
  const warnings = [];
  if (summary.baseline < 0.02) warnings.push(`The phone moved only ${(summary.baseline * 100).toFixed(1)} cm between A and B; epipolar lines need a sideways move of 5 cm or more.`);
  const aspA = A.image.width / A.image.height, aspB = B.image.width / B.image.height;
  const pa = Math.abs(A.projectionMatrix[5] / A.projectionMatrix[0]);
  if (Math.abs(pa - aspA) / aspA > 0.02) warnings.push(`Capture A's image aspect (${aspA.toFixed(3)}) differs from its projection's (${pa.toFixed(3)}): the camera image may not be aligned with the view, so K may be off.`);
  if (Math.abs(aspA - aspB) > 0.01) warnings.push('A and B have different image sizes.');
  return { Ka, Kb, R, t, F, Ft: transpose3(F), summary, warnings };
}

const unpackKp = (k) => { const o = []; for (let i = 0; i < k.length; i += 4) o.push({ x: k[i], y: k[i + 1], sigma: k[i + 2], angle: k[i + 3] }); return o; };

/** SIFT features for both images (images must already be <= 480 px on the long side to keep coordinates). */
export function computePairFeatures(A, B, p = {}) {
  const fa = computeFeatures(A.image, p), fb = computeFeatures(B.image, p);
  const data = pairData(fa, fb);
  return { data, kpA: unpackKp(fa.keypoints), kpB: unpackKp(fb.keypoints), scaleA: A.image.width / fa.width, scaleB: B.image.width / fb.width };
}

/** Ratio-test matches classified against F with a pixel threshold. */
export function classify(features, model, ratio, threshold) {
  const idx = ratioMatches(features.data, ratio);
  const sA = features.scaleA, sB = features.scaleB;
  const kpA = sA === 1 ? features.kpA : features.kpA.map((k) => ({ ...k, x: (k.x + 0.5) * sA - 0.5, y: (k.y + 0.5) * sA - 0.5 }));
  const kpB = sB === 1 ? features.kpB : features.kpB.map((k) => ({ ...k, x: (k.x + 0.5) * sB - 0.5, y: (k.y + 0.5) * sB - 0.5 }));
  const matches = [];
  for (let i = 0; i < idx.length; i += 2) matches.push({ a: idx[i], b: idx[i + 1] });
  return { ...classifyMatches(matches, kpA, kpB, model.F, threshold), kpA, kpB, total: matches.length };
}

/** Epipolar line in B of pixel (x, y) in A (which = 'A'), or in A of a pixel in B. */
export function lineFor(model, which, x, y) {
  return which === 'A' ? epipolarLine(model.F, x, y) : epipolarLine(model.Ft, x, y);
}
