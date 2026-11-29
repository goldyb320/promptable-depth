"""Mask + depth map -> one distance per object.

This is the glue between SAM 3 (masks) and DA3 (depth). Every knob here is a
candidate for the ablation table:

  * aggregation: median (default), mean, trimmed mean, near percentile
  * erosion:     shrink the mask so boundary pixels (which pick up background
                 depth after upsampling / from mask slop) don't bias the result
  * conf_pct:    drop the least-confident X% of DA3 pixels inside the mask
  * range:       report Euclidean range (matches a tape measure) instead of z-depth
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .metric import z_to_range


@dataclass
class ObjectDistance:
    distance_m: float
    n_pixels: int          # pixels actually used after erosion/filtering
    spread_m: float        # IQR of depths used; large = mask straddles fg/bg
    eroded_fallback: bool  # True if erosion removed everything and we used the raw mask


def object_distance(
    depth_m: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray | None = None,
    conf: np.ndarray | None = None,
    agg: str = "median",
    erode_px: int = 3,
    conf_pct: float = 0.0,
    use_range: bool = True,
    near_pct: float = 10.0,
    min_pixels: int = 20,
) -> ObjectDistance | None:
    """depth_m, mask, conf must all be the same (H, W). K must match that size.

    Returns None if the mask is too small to trust.
    """
    if depth_m.shape != mask.shape:
        raise ValueError(f"depth {depth_m.shape} and mask {mask.shape} differ; use load_depth(out_hw=mask.shape)")
    m = mask.astype(bool)

    fallback = False
    if erode_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m_er = cv2.erode(m.astype(np.uint8), kernel).astype(bool)
        if m_er.sum() >= min_pixels:
            m = m_er
        else:
            fallback = True  # small/far object: erosion would erase it

    d = z_to_range(depth_m, K) if (use_range and K is not None) else depth_m
    vals = d[m]
    valid = np.isfinite(vals) & (vals > 0)

    if conf is not None and conf_pct > 0 and valid.any():
        c = conf[m]
        valid &= c >= np.percentile(c[valid], conf_pct)

    vals = vals[valid]
    if vals.size < min_pixels:
        return None

    if agg == "median":
        dist = np.median(vals)
    elif agg == "mean":
        dist = vals.mean()
    elif agg == "trimmed":
        lo, hi = np.percentile(vals, [10, 90])
        dist = vals[(vals >= lo) & (vals <= hi)].mean()
    elif agg == "near":
        # closest part of the object: conservative choice for braking
        dist = np.percentile(vals, near_pct)
    else:
        raise ValueError(f"unknown agg {agg!r}")

    q1, q3 = np.percentile(vals, [25, 75])
    return ObjectDistance(float(dist), int(vals.size), float(q3 - q1), fallback)
