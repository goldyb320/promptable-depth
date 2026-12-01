"""Pure-numpy helpers for turning DA3 output into meters.

Kept separate from the model wrapper so it can be unit-tested without a GPU.

Why this file exists:

DA3METRIC-LARGE does NOT output meters directly, it predicts depth
for a *canonical camera* with a focal length of 300 px, used to get meters for your
real camera you rescale by your focal length:
"""
from __future__ import annotations

import numpy as np

CANONICAL_FOCAL_PX = 300.0


def scale_intrinsics(K: np.ndarray, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> np.ndarray:
    """Rescale a 3x3 intrinsic matrix from one image size to another.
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
    """Fallback focal length if no calibration"""
    return (width_px / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)


def raw_to_metric(raw: np.ndarray, K_proc: np.ndarray) -> np.ndarray:
    """Convert DA3METRIC raw output to meters.

    raw:    (H, W) or (N, H, W) network output at processed resolution
    K_proc: intrinsics already scaled to that processed resolution
    """
    f = 0.5 * (K_proc[0, 0] + K_proc[1, 1])
    return (f * raw / CANONICAL_FOCAL_PX).astype(np.float32)


def z_to_range(depth_z: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Convert z-depth (distance along the optical axis) to range.
    K must match depth_z's resolution.
    """
    h, w = depth_z.shape[-2:]
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    return (depth_z * np.sqrt(x * x + y * y + 1.0)).astype(np.float32)
