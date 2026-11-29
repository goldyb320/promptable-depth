"""Pure-numpy helpers for turning DA3 output into meters.

Kept separate from the model wrapper so it can be unit-tested without a GPU.

Why this file exists
--------------------
DA3METRIC-LARGE does NOT output meters directly. Like Metric3D, it predicts depth
for a *canonical camera* with a focal length of 300 px. To get meters for your
real camera you rescale by your focal length:

    depth_m = f_px * net_output / 300

The catch: f_px must be the focal length *at the resolution the network actually
saw*. DA3 resizes every image (default: long side -> 504 px) before inference, so
a phone video at 1920x1080 with fx = 1500 px becomes ~504x284 with fx ~ 394 px.
Using the original 1500 px would make every distance ~3.8x too large.
"""
from __future__ import annotations

import numpy as np

CANONICAL_FOCAL_PX = 300.0


def scale_intrinsics(K: np.ndarray, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> np.ndarray:
    """Rescale a 3x3 intrinsic matrix from one image size to another.

    Resizing an image by (sx, sy) scales fx, cx by sx and fy, cy by sy.
    x and y are scaled separately because DA3 may round each side to a
    multiple of its 14-px patch size, so the aspect ratio can shift slightly.
    """
    sh, sw = src_hw
    dh, dw = dst_hw
    sx, sy = dw / sw, dh / sh
    K2 = K.astype(np.float64).copy()
    K2[0, 0] *= sx  # fx
    K2[0, 2] *= sx  # cx
    K2[1, 1] *= sy  # fy
    K2[1, 2] *= sy  # cy
    return K2


def focal_from_hfov(width_px: int, hfov_deg: float) -> float:
    """Fallback focal length if you have no calibration: f = (W/2) / tan(HFOV/2)."""
    return (width_px / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)


def raw_to_metric(raw: np.ndarray, K_proc: np.ndarray) -> np.ndarray:
    """Convert DA3METRIC raw output (canonical-focal depth) to meters.

    raw:    (H, W) or (N, H, W) network output at processed resolution
    K_proc: intrinsics already scaled to that processed resolution
    """
    f = 0.5 * (K_proc[0, 0] + K_proc[1, 1])
    return (f * raw / CANONICAL_FOCAL_PX).astype(np.float32)


def z_to_range(depth_z: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Convert z-depth (distance along the optical axis) to Euclidean range.

    DA3 predicts z-depth: how far a point is *in front of* the camera plane.
    A tape measure from the lens to an object measures straight-line range.
    For an object near the image edge these differ:

        range = z * sqrt( ((u-cx)/fx)^2 + ((v-cy)/fy)^2 + 1 )

    K must match depth_z's resolution.
    """
    h, w = depth_z.shape[-2:]
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    return (depth_z * np.sqrt(x * x + y * y + 1.0)).astype(np.float32)
