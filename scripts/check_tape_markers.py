"""Sanity-check DA3 scale before SAM 3 is ready.

Pause your walk-toward-the-stop-sign video at frames where you're standing on a
tape-measured marker, then click the stop sign in each frame. Prints predicted vs
true distance so you can catch a bad focal length or scale bug early.

Usage:
  python scripts/check_tape_markers.py outputs/walk_stopsign/depth markers.csv
markers.csv columns: frame_idx,true_m,u,v   (u,v = pixel on the object in the ORIGINAL frame)
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdepth.depth.metric import z_to_range  # noqa: E402
from pdepth.depth.storage import load_depth  # noqa: E402


def main(depth_dir, markers_csv, patch=5):
    rows = list(csv.DictReader(open(markers_csv)))
    errs = []
    print(f"{'frame':>6} {'true':>7} {'pred':>7} {'err':>7} {'rel':>6}")
    for r in rows:
        fi, true_m, u, v = int(r["frame_idx"]), float(r["true_m"]), int(r["u"]), int(r["v"])
        depth, _, K = load_depth(Path(depth_dir) / f"{fi:06d}.npz")
        rng = z_to_range(depth, K)
        pred = float(np.median(rng[max(v - patch, 0) : v + patch + 1, max(u - patch, 0) : u + patch + 1]))
        errs.append((pred, true_m))
        print(f"{fi:6d} {true_m:7.2f} {pred:7.2f} {pred-true_m:+7.2f} {abs(pred-true_m)/true_m:6.1%}")
    p, t = np.array(errs).T
    ratio = np.median(p / t)
    print(f"\nMAE {np.abs(p-t).mean():.2f} m | AbsRel {np.mean(np.abs(p-t)/t):.3f} | median pred/true {ratio:.2f}")
    if abs(ratio - 1) > 0.25:
        print("Consistent scale error: check the focal length / camera json resolution first.")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
