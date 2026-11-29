"""Calibrate the phone camera from a video of a checkerboard.

Why: DA3METRIC needs your focal length in pixels. A 10% focal error is a 10%
error on EVERY distance, so it's worth 15 minutes to measure it.

How to record:
  1. Print a checkerboard (e.g. 9x6 inner corners), tape it flat to cardboard,
     and measure one square with a ruler.
  2. Record ~30 s of VIDEO (not photos: phones crop differently in video mode)
     using the exact same settings you'll use for data: same lens (1x), same
     resolution/fps, stabilization OFF if your phone allows it.
  3. Move the board around: corners of the frame, tilted, near and far.

Usage:
  python scripts/calibrate_camera.py data/calib.mp4 --cols 9 --rows 6 --square_mm 25 \
      --out configs/camera_iphone.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdepth.io.video import iter_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--cols", type=int, default=9, help="inner corners per row")
    ap.add_argument("--rows", type=int, default=6, help="inner corners per column")
    ap.add_argument("--square_mm", type=float, required=True)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--max_views", type=int, default=40)
    ap.add_argument("--out", default="configs/camera.json")
    a = ap.parse_args()

    pattern = (a.cols, a.rows)
    objp = np.zeros((a.cols * a.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0 : a.cols, 0 : a.rows].T.reshape(-1, 2) * a.square_mm / 1000.0

    obj_pts, img_pts, hw = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for idx, rgb in iter_frames(a.video, stride=a.stride):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        hw = gray.shape
        ok, corners = cv2.findChessboardCorners(gray, pattern, None)
        if ok:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
            obj_pts.append(objp)
            img_pts.append(corners)
            print(f"frame {idx}: board found ({len(obj_pts)})")
        if len(obj_pts) >= a.max_views:
            break

    if len(obj_pts) < 10:
        sys.exit(f"only {len(obj_pts)} usable views; record more varied board poses")

    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, (hw[1], hw[0]), None, None)
    hfov = np.rad2deg(2 * np.arctan(hw[1] / (2 * K[0, 0])))
    print(f"\nRMS reprojection error: {rms:.3f} px  (aim for < 1.0)")
    print(f"fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}  HFOV={hfov:.1f} deg")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(
        {"K": K.tolist(), "dist": dist.ravel().tolist(), "image_hw": list(hw), "rms_px": rms}, indent=2))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
