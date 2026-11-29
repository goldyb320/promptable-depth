"""Load camera intrinsics written by scripts/calibrate_camera.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pdepth.depth.metric import scale_intrinsics


def load_camera(path: str | Path, frame_hw: tuple[int, int] | None = None):
    """Returns (K, dist). If frame_hw differs from the calibration resolution
    (e.g. calibrated at 4K, recorded at 1080p in the same mode), K is rescaled."""
    cam = json.loads(Path(path).read_text())
    K = np.array(cam["K"], dtype=np.float64)
    dist = np.array(cam.get("dist", [0, 0, 0, 0, 0]), dtype=np.float64)
    calib_hw = tuple(cam["image_hw"])
    if frame_hw is not None and tuple(frame_hw) != calib_hw:
        ar_c, ar_f = calib_hw[1] / calib_hw[0], frame_hw[1] / frame_hw[0]
        if abs(ar_c - ar_f) > 0.01:
            raise ValueError(
                f"aspect ratio changed ({calib_hw} -> {frame_hw}); the phone is cropping "
                "differently, so re-calibrate in this exact video mode"
            )
        K = scale_intrinsics(K, calib_hw, frame_hw)
    return K, dist
