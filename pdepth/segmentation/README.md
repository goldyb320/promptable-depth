# SAM 3 (Juan / Justin)

Placeholder for the segmentation + tracking module.

Interface the depth side expects, per processed frame:

```python
# frame_idx -> list of objects
{ 1234: [ {"obj_id": 3, "label": "stop sign", "mask": np.ndarray(bool, H, W)} , ... ] }
```

- `frame_idx` = original video frame index (same `--stride` as `scripts/run_depth.py`)
- `mask` at original video resolution, same orientation as `pdepth/io/video.py` frames

Then:

```python
from pdepth.depth.storage import load_depth
from pdepth.depth.object_distance import object_distance

depth, conf, K = load_depth(f"outputs/{video}/depth/{frame_idx:06d}.npz", out_hw=mask.shape)
d = object_distance(depth, mask, K=K, conf=conf)   # d.distance_m
```
