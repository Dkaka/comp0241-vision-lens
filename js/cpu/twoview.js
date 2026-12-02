// Two-view geometry helpers for a pose-aware matching mode.
//
// Conventions
//   Matrices are plain row-major arrays: a 3x3 matrix is [m00, m01, m02, m10, ..., m22].
//   Pixel coordinates: origin at the centre of the top-left pixel, x right, y down.
//   Camera frame (OpenCV / Hartley-Zisserman): x right, y down, z forward (into the scene),
//   so a point (X, Y, Z) with Z > 0 projects to u = fx X/Z + cx, v = fy Y/Z + cy.
//   Relative pose (R, t) maps camera-A coordinates to camera-B coordinates:
//     X_b = R X_a + t
//   Then E = [t]x R and F = K_b^-T E K_a^-1, so x_b^T F x_a = 0 for homogeneous
//   pixels x_a = [u_a, v_a, 1], x_b = [u_b, v_b, 1].
//
// From WebXR / OpenGL (camera frame x right, y up, -z forward):
//   a camera-frame vector converts with C = diag(1, -1, -1) (its own inverse):
//     X_cv = C X_gl.
//   For a relative pose given in GL camera frames (X_b,gl = R_gl X_a,gl + t_gl):
//     R = C R_gl C,  t = C t_gl.
//   relativePoseFromGL() does this starting from two WebXR view poses
//   (XRView.transform.matrix: column-major 4x4 camera-to-world), and
//   intrinsicsFromGLProjection() builds K from XRView.projectionMatrix.

export function matMul3(A, B) {
  const C = new Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
    C[r * 3 + c] = A[r * 3] * B[c] + A[r * 3 + 1] * B[3 + c] + A[r * 3 + 2] * B[6 + c];
  }
  return C;
}

export function transpose3(A) {
  return [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]];
}

export function invert3(A) {
  const [a, b, c, d, e, f, g, h, i] = A;
  const co0 = e * i - f * h, co1 = f * g - d * i, co2 = d * h - e * g;
  const det = a * co0 + b * co1 + c * co2;
  if (Math.abs(det) < 1e-15) throw new Error('singular 3x3 matrix');
  const s = 1 / det;
  return [co0 * s, (c * h - b * i) * s, (b * f - c * e) * s,
          co1 * s, (a * i - c * g) * s, (c * d - a * f) * s,
          co2 * s, (b * g - a * h) * s, (a * e - b * d) * s];
}

export function skew(t) {
  return [0, -t[2], t[1], t[2], 0, -t[0], -t[1], t[0], 0];
}

/** Essential matrix E = [t]x R for X_b = R X_a + t (OpenCV camera frames). */
export function essentialFromPose(R, t) {
  return matMul3(skew(t), R);
}

/**
 * Fundamental matrix F = K_b^-T [t]x R K_a^-1, so x_b^T F x_a = 0.
 * Scaled so its Frobenius norm is 1 (the scale of F is arbitrary).
 */
export function fundamentalFromPose(Ka, Kb, R, t) {
  const F = matMul3(matMul3(transpose3(invert3(Kb)), essentialFromPose(R, t)), invert3(Ka));
  const n = Math.hypot(...F) || 1;
  return F.map((v) => v / n);
}

/** Epipolar line l = F [x, y, 1] in image B (a x + b y + c = 0). Use transpose3(F) for the line in image A. */
export function epipolarLine(F, x, y) {
  return [F[0] * x + F[1] * y + F[2], F[3] * x + F[4] * y + F[5], F[6] * x + F[7] * y + F[8]];
}

/** Perpendicular distance in pixels from (x, y) to the line [a, b, c]. */
export function pointLineDistance(line, x, y) {
  const [a, b, c] = line;
  const n = Math.hypot(a, b);
  return n > 0 ? Math.abs(a * x + b * y + c) / n : Infinity;
}

/**
 * Split matches into those consistent with F and those not.
 * matches: [{a, b, ...}], kpA / kpB: arrays of {x, y}.
 * The error is the larger of the two point-to-epipolar-line distances (in A and in B).
 * Returns { inliers, outliers, errors: Float32Array } where each match is copied with
 * an extra field epiError (pixels).
 */
export function classifyMatches(matches, kpA, kpB, F, pxThreshold = 3) {
  const Ft = transpose3(F);
  const inliers = [], outliers = [];
  const errors = new Float32Array(matches.length);
  matches.forEach((m, i) => {
    const pa = kpA[m.a], pb = kpB[m.b];
    const dB = pointLineDistance(epipolarLine(F, pa.x, pa.y), pb.x, pb.y);
    const dA = pointLineDistance(epipolarLine(Ft, pb.x, pb.y), pa.x, pa.y);
    const e = Math.max(dA, dB);
    errors[i] = e;
    (e <= pxThreshold ? inliers : outliers).push({ ...m, epiError: e });
  });
  return { inliers, outliers, errors };
}

/** Project a 3D point in a camera's (OpenCV) frame to pixels with K. */
export function project(K, X) {
  const u = K[0] * X[0] + K[1] * X[1] + K[2] * X[2];
  const v = K[3] * X[0] + K[4] * X[1] + K[5] * X[2];
  const w = K[6] * X[0] + K[7] * X[1] + K[8] * X[2];
  return [u / w, v / w];
}

/**
 * K (row-major 3x3, OpenCV convention) from a WebGL/WebXR projection matrix
 * (column-major 4x4) for an image of width x height pixels.
 */
export function intrinsicsFromGLProjection(P, width, height) {
  const fx = P[0] * width / 2, fy = P[5] * height / 2;
  const cx = (1 - P[8]) * width / 2, cy = (1 + P[9]) * height / 2;
  return [fx, 0, cx, 0, fy, cy, 0, 0, 1];
}

/**
 * Relative pose (R, t), OpenCV camera frames, X_b = R X_a + t, from two
 * camera-to-world poses in GL convention given as column-major 4x4 arrays
 * (e.g. XRView.transform.matrix of the two shots).
 */
export function relativePoseFromGL(Ma, Mb) {
  // rotation (row-major) and translation of each camera-to-world transform
  const rot = (M) => [M[0], M[4], M[8], M[1], M[5], M[9], M[2], M[6], M[10]];
  const Ra = rot(Ma), Rb = rot(Mb), ta = [Ma[12], Ma[13], Ma[14]], tb = [Mb[12], Mb[13], Mb[14]];
  // X_b,gl = Rb^T (Ra X_a,gl + ta - tb)
  const RbT = transpose3(Rb);
  const Rgl = matMul3(RbT, Ra);
  const d = [ta[0] - tb[0], ta[1] - tb[1], ta[2] - tb[2]];
  const tgl = [RbT[0] * d[0] + RbT[1] * d[1] + RbT[2] * d[2],
               RbT[3] * d[0] + RbT[4] * d[1] + RbT[5] * d[2],
               RbT[6] * d[0] + RbT[7] * d[1] + RbT[8] * d[2]];
  const C = [1, 0, 0, 0, -1, 0, 0, 0, -1];
  return { R: matMul3(matMul3(C, Rgl), C), t: [tgl[0], -tgl[1], -tgl[2]] };
}
