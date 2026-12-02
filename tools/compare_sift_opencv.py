"""Compare js/cpu/sift.js keypoints with OpenCV's SIFT on the same procedural image.

Runs `node tools/test_sift.mjs --dump DIR`, which writes DIR/textured.bin (the
480x360 test scene as 8-bit grey) and DIR/ours.json (our uncapped keypoints),
saves the image as DIR/textured.png and runs cv2.SIFT_create with the same
thresholds.

OpenCV doubles the image before the first octave, so it also finds blobs
smaller than our octave 0 can see. Positions are compared both against all
OpenCV keypoints and against those with sigma >= 1.6 px (our smallest scale).
Exact agreement is not expected (different border handling, no upsampling,
float vs fixed-point details).

Usage: python tools/compare_sift_opencv.py [DIR]
"""
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="sift_cmp_")
    subprocess.run(["node", os.path.join(HERE, "test_sift.mjs"), "--dump", out], check=True,
                   stdout=subprocess.DEVNULL)
    raw = np.fromfile(os.path.join(out, "textured.bin"), dtype=np.uint8)
    w, h = (int(v) for v in raw[:8].view(np.uint32))
    img = raw[8:8 + w * h].reshape(h, w)
    cv2.imwrite(os.path.join(out, "textured.png"), img)

    ours = json.load(open(os.path.join(out, "ours.json")))
    ok = np.array(ours["keypoints"], dtype=np.float64).reshape(-1, 5)
    # one entry per location (orientation duplicates collapsed)
    ok_loc = np.unique(np.round(ok[:, :3], 2), axis=0)

    sift = cv2.SIFT_create(nfeatures=0, nOctaveLayers=3, contrastThreshold=0.04, edgeThreshold=10, sigma=1.6)
    kps = sift.detect(img, None)
    cv = np.array([[k.pt[0], k.pt[1], k.size / 2] for k in kps]) if kps else np.zeros((0, 3))
    cv_loc = np.unique(np.round(cv, 2), axis=0)
    cv_big = cv_loc[cv_loc[:, 2] >= 1.6]

    def agree(a, b, tol_px=2.0, tol_scale=1.5):
        if len(a) == 0 or len(b) == 0:
            return 0.0
        hit = 0
        for x, y, s in a:
            d = np.hypot(b[:, 0] - x, b[:, 1] - y)
            r = np.maximum(b[:, 2] / s, s / b[:, 2])
            if np.any((d <= tol_px) & (r <= tol_scale)):
                hit += 1
        return hit / len(a)

    print(f"image {w}x{h}, files in {out}")
    print(f"ours:   {len(ok)} keypoints, {len(ok_loc)} locations, stats {ours['stats']}")
    print(f"OpenCV: {len(cv)} keypoints, {len(cv_loc)} locations, {len(cv_big)} with sigma >= 1.6")
    print(f"ours matched by OpenCV (<=2 px, scale within 1.5x): {100 * agree(ok_loc, cv_loc):.1f}%")
    print(f"OpenCV (sigma >= 1.6) matched by ours:              {100 * agree(cv_big, ok_loc):.1f}%")
    print(f"OpenCV (all) matched by ours:                       {100 * agree(cv_loc, ok_loc):.1f}%")


if __name__ == "__main__":
    main()
