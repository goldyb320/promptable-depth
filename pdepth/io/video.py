"""Read frames from a video with their original frame indices."""
from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np


def iter_frames(path: str, stride: int = 1, max_frames: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yields (frame_idx, rgb_uint8). frame_idx is the index in the ORIGINAL video.

    OpenCV applies phone rotation metadata by default (CAP_PROP_ORIENTATION_AUTO),
    so portrait videos come out upright. Check one frame visually anyway: SAM 3
    must see the same orientation, or masks and depth won't line up.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    idx, kept = 0, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            yield idx, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            kept += 1
            if max_frames is not None and kept >= max_frames:
                break
        idx += 1
    cap.release()


def video_fps(path: str) -> float:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps)
