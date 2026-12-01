"""Depth Anything 3 wrapper: RGB frames in, metric depth maps (meters) out.

Two modes (handy for the ablation the rubric asks for):

  * "metric"  -> DA3METRIC-LARGE, each frame on its own (monocular).
                 Raw output is canonical-focal depth; we rescale with YOUR
                 camera intrinsics (see metric.py).
  * "nested"  -> DA3NESTED-GIANT-LARGE-1.1, a chunk of frames treated as
                 multiple views of one scene. Output is already in meters and
                 should be more temporally consistent, but uses more memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .metric import raw_to_metric, scale_intrinsics

MODEL_IDS = {
    "metric": "depth-anything/DA3METRIC-LARGE",
    "nested": "depth-anything/DA3NESTED-GIANT-LARGE-1.1",
}


@dataclass
class DepthFrame:
    depth_m: np.ndarray          # (Hp, Wp) float32, meters, z-depth, at processed resolution
    conf: np.ndarray | None      # (Hp, Wp) float32 or None
    K_proc: np.ndarray           # 3x3 intrinsics at processed resolution
    orig_hw: tuple[int, int]     # (H, W) of the original frame
    meta: dict = field(default_factory=dict)


class DA3DepthEstimator:
    def __init__(
        self,
        mode: str = "metric",
        K_orig: np.ndarray | None = None,
        process_res: int = 504,
        device: str | None = None,
        chunk_size: int = 16,
    ):
        """
        mode:        "metric" or "nested"
        K_orig:      3x3 intrinsics at ORIGINAL video resolution (from calibrate_camera.py).
                     Required for "metric" mode.
        process_res: long side DA3 resizes to. Bigger = finer detail on small/far
                     objects (stop signs!) but slower. Try 504 vs 756 vs 1008.
        chunk_size:  frames per multi-view call in "nested" mode.
        """
        import torch
        from depth_anything_3.api import DepthAnything3

        if mode not in MODEL_IDS:
            raise ValueError(f"mode must be one of {list(MODEL_IDS)}")
        if mode == "metric" and K_orig is None:
            raise ValueError("metric mode needs camera intrinsics K_orig (run scripts/calibrate_camera.py)")

        self.mode = mode
        self.K_orig = None if K_orig is None else np.asarray(K_orig, dtype=np.float64)
        self.process_res = process_res
        self.chunk_size = chunk_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = DepthAnything3.from_pretrained(MODEL_IDS[mode]).to(device=self.device)
        self.model.eval()

    # ------------------------------------------------------------------ #
    def predict(self, frames: list[np.ndarray]) -> list[DepthFrame]:
        """frames: list of RGB uint8 arrays (H, W, 3), all the same size."""
        if self.mode == "metric":
            # One frame per call: the mono model should not mix information
            # across frames, and this keeps it a clean per-frame baseline.
            out = []
            for f in frames:
                out.extend(self._run([f]))
            return out
        out = []
        for i in range(0, len(frames), self.chunk_size):
            out.extend(self._run(frames[i : i + self.chunk_size]))
        return out

    # ------------------------------------------------------------------ #
    def _run(self, frames: list[np.ndarray]) -> list[DepthFrame]:
        import torch

        orig_hw = frames[0].shape[:2]
        with torch.inference_mode():
            pred = self.model.inference(
                frames,
                process_res=self.process_res,
                process_res_method="upper_bound_resize",
            )

        depth = np.asarray(pred.depth, dtype=np.float32)            # (N, Hp, Wp)
        conf = None if getattr(pred, "conf", None) is None else np.asarray(pred.conf, np.float32)
        proc_hw = depth.shape[-2:]

        results = []
        for n in range(depth.shape[0]):
            if self.mode == "metric":
                K_proc = scale_intrinsics(self.K_orig, orig_hw, proc_hw)
                d = raw_to_metric(depth[n], K_proc)
            else:
                # Nested output is already metric. Prefer your calibration if you
                # have it; otherwise use the intrinsics DA3 estimated (surprisingly good).
                K_proc = (
                    scale_intrinsics(self.K_orig, orig_hw, proc_hw)
                    if self.K_orig is not None
                    else np.asarray(pred.intrinsics[n], np.float64)
                )
                d = depth[n]
            results.append(
                DepthFrame(
                    depth_m=d,
                    conf=None if conf is None else conf[n],
                    K_proc=K_proc,
                    orig_hw=tuple(orig_hw),
                    meta={"mode": self.mode, "model": MODEL_IDS[self.mode], "process_res": self.process_res},
                )
            )
        return results
