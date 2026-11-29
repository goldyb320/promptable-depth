"""Save / load depth maps so SAM 3 and evaluation code can use them later.

Layout (the contract with the rest of the team):

    outputs/<video_name>/depth/<frame_idx:06d>.npz
        depth_m : float16 (Hp, Wp)  meters, z-depth, processed resolution
        conf    : float16 (Hp, Wp)  (if available)
        K_proc  : float64 (3, 3)
        orig_hw : int     (2,)
    outputs/<video_name>/depth/meta.json

frame_idx is the ORIGINAL video frame index, so it lines up with SAM 3's
frame indices even if we only process every k-th frame.

Stored at processed resolution (~504 px) in float16 to keep files small;
load_depth(..., out_hw=mask.shape) upsamples to match a SAM 3 mask.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .da3_estimator import DepthFrame
from .metric import scale_intrinsics


def save_depth(out_dir: str | Path, frame_idx: int, df: DepthFrame) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{frame_idx:06d}.npz"
    arrays = dict(
        depth_m=df.depth_m.astype(np.float16),
        K_proc=df.K_proc,
        orig_hw=np.array(df.orig_hw),
    )
    if df.conf is not None:
        arrays["conf"] = df.conf.astype(np.float16)
    np.savez_compressed(p, **arrays)
    return p


def write_meta(out_dir: str | Path, meta: dict) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "meta.json").write_text(json.dumps(meta, indent=2))


def load_depth(path: str | Path, out_hw: tuple[int, int] | None = None):
    """Returns (depth_m, conf_or_None, K) at out_hw (default: original frame size).

    Bilinear upsampling blurs depth across object boundaries, which is one
    reason object_distance.py erodes masks before taking the median.
    """
    z = np.load(path)
    depth = z["depth_m"].astype(np.float32)
    conf = z["conf"].astype(np.float32) if "conf" in z else None
    K = z["K_proc"]
    if out_hw is None:
        out_hw = tuple(int(v) for v in z["orig_hw"])
    if tuple(out_hw) != depth.shape:
        h, w = out_hw
        K = scale_intrinsics(K, depth.shape, out_hw)
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        if conf is not None:
            conf = cv2.resize(conf, (w, h), interpolation=cv2.INTER_LINEAR)
    return depth, conf, K
