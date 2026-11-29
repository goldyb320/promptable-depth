# Promptable Depth Estimation — EECS 442 FA26

Juan Millan (juanmill) · Ben Goldman (bmgold) · Justin Nascimento (jusnasci)

SAM 3 masks + Depth Anything 3 metric depth → distance (m) to each prompted object
(stop signs, pedestrians, cars), evaluated against LiDAR + tape-measured ground truth.

```
video ──► SAM 3 ──► per-object masks + IDs ─┐
   │                                         ├─► object_distance() ──► distance per object per frame
   └────► DA3 ────► metric depth map (m) ───┘                          (──► speed / TTC, stretch goal)
```

## Layout

| Path | Owner | What |
|---|---|---|
| `pdepth/depth/` | Ben | DA3 wrapper, depth→meters math, mask→distance, storage format |
| `pdepth/segmentation/` | Juan / Justin | SAM 3 prompting + tracking (interface in its README) |
| `pdepth/io/` | shared | video reading, camera intrinsics |
| `scripts/` | | CLI entry points |
| `tests/` | | CPU-only unit tests (`pytest`) |
| `configs/` | | camera calibration JSONs |
| `data/`, `outputs/` | | videos and results (git-ignored) |

## Setup (Colab or any CUDA machine)

```bash
git clone https://github.com/<you>/promptable-depth.git && cd promptable-depth
pip install -r requirements.txt
pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3.git
pytest -q            # math tests, no GPU needed
```

## Depth workflow

1. **Calibrate the phone once** (same lens, resolution, video mode you'll record in):
   `python scripts/calibrate_camera.py data/calib.mp4 --cols 9 --rows 6 --square_mm 25 --out configs/camera_iphone.json`
2. **Run DA3 on a video:**
   `python scripts/run_depth.py data/walk.mp4 --camera configs/camera_iphone.json --stride 3 --preview`
3. **Sanity-check scale on tape markers** (before SAM 3 is wired in):
   `python scripts/check_tape_markers.py outputs/walk/depth markers.csv`
4. **Combine with SAM 3 masks:** see `pdepth/segmentation/README.md`.

### Key details

* `DA3METRIC-LARGE` outputs depth for a canonical 300 px focal length:
  `depth_m = f_px * raw / 300`, with `f_px` **at DA3's processed resolution** (~504 px long side), not the original video.
* DA3 gives **z-depth**; tape measure and LiDAR range give **Euclidean range**. `object_distance(use_range=True)` converts.
* Masks are eroded and the **median** is taken so boundary pixels that bleed into the background don't bias distance.

## Ablations (depth side)

Each run writes to `outputs/<video>/depth_<tag>/`:

| Ablation | Flag / arg |
|---|---|
| Mono metric vs multi-view nested | `--mode metric` vs `--mode nested --tag nested` |
| Processing resolution | `--process_res 504 / 756 / 1008 --tag res756` |
| Calibrated focal vs FOV guess | different `--camera` JSON |
| Aggregation | `object_distance(agg="median"/"mean"/"trimmed"/"near")` |
| Mask erosion | `object_distance(erode_px=0/3/6)` |
| Confidence filtering | `object_distance(conf_pct=0/20/40)` |
| z-depth vs range | `object_distance(use_range=False/True)` |
