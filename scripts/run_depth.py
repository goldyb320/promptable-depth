"""Run DA3 on a video and save one metric depth map per processed frame.

Usage (Colab / GPU machine):
  python scripts/run_depth.py data/walk_stopsign.mp4 --camera configs/camera_iphone.json \
      --mode metric --stride 3 --process_res 504

Writes outputs/<video_stem>/depth[_<tag>]/<frame_idx>.npz  (see pdepth/depth/storage.py)
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdepth.depth.da3_estimator import DA3DepthEstimator  # noqa: E402
from pdepth.depth.storage import save_depth, write_meta  # noqa: E402
from pdepth.io.camera import load_camera  # noqa: E402
from pdepth.io.video import iter_frames, video_fps  # noqa: E402


def colorize(depth_m, max_m=30.0):
    d = np.clip(depth_m / max_m, 0, 1)
    return cv2.applyColorMap((255 * (1 - d)).astype(np.uint8), cv2.COLORMAP_TURBO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--camera", help="calibration json (required for --mode metric)")
    ap.add_argument("--mode", default="metric", choices=["metric", "nested"])
    ap.add_argument("--stride", type=int, default=1, help="process every k-th frame (SAM 3 should use the same)")
    ap.add_argument("--process_res", type=int, default=504)
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=16, help="frames per call in nested mode")
    ap.add_argument("--out_root", default="outputs")
    ap.add_argument("--tag", default="", help="suffix for ablation runs, e.g. res756")
    ap.add_argument("--preview", action="store_true", help="also save a colorized depth mp4")
    a = ap.parse_args()

    frames = list(iter_frames(a.video, stride=a.stride, max_frames=a.max_frames))
    if not frames:
        sys.exit("no frames read")
    idxs, imgs = zip(*frames)
    hw = imgs[0].shape[:2]

    K = None
    if a.camera:
        K, _ = load_camera(a.camera, frame_hw=hw)

    est = DA3DepthEstimator(mode=a.mode, K_orig=K, process_res=a.process_res, chunk_size=a.chunk)

    name = Path(a.video).stem
    out_dir = Path(a.out_root) / name / ("depth" + (f"_{a.tag}" if a.tag else ""))
    t0 = time.time()
    results = est.predict(list(imgs))
    dt = time.time() - t0

    writer = None
    for fi, df in zip(idxs, results):
        save_depth(out_dir, fi, df)
        if a.preview:
            vis = colorize(df.depth_m)
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(str(out_dir / "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         video_fps(a.video) / a.stride, (w, h))
            writer.write(vis)
    if writer:
        writer.release()

    write_meta(out_dir, {
        "video": str(a.video), "frame_hw": list(hw), "stride": a.stride, "n_frames": len(idxs),
        "fps": video_fps(a.video), **results[0].meta, "camera": a.camera,
        "sec_per_frame": dt / len(idxs),
    })
    print(f"{len(idxs)} frames -> {out_dir}  ({dt/len(idxs):.3f} s/frame)")


if __name__ == "__main__":
    main()
