"""CPU-only tests for the math that turns DA3 output into object distances.
Just Tests for focal length -> metric conversions and such.
"""
import numpy as np
import pytest

from pdepth.depth.metric import focal_from_hfov, raw_to_metric, scale_intrinsics, z_to_range
from pdepth.depth.object_distance import object_distance

K_1080 = np.array([[1500.0, 0, 960], [0, 1500.0, 540], [0, 0, 1]])


def test_scale_intrinsics_to_da3_res():
    # 1920x1080 -> 504x284 (long side 504)
    K = scale_intrinsics(K_1080, (1080, 1920), (284, 504))
    assert K[0, 0] == pytest.approx(1500 * 504 / 1920)
    assert K[1, 1] == pytest.approx(1500 * 284 / 1080)
    assert K[0, 2] == pytest.approx(960 * 504 / 1920)


def test_raw_to_metric_round_trip():
    # If the true depth is 10 m and f_proc ~393.75, the canonical-300 network
    # would output 10 * 300 / f. Converting back must give 10 m.
    K = scale_intrinsics(K_1080, (1080, 1920), (284, 504))
    f = 0.5 * (K[0, 0] + K[1, 1])
    raw = np.full((284, 504), 10.0 * 300 / f, np.float32)
    assert np.allclose(raw_to_metric(raw, K), 10.0, atol=1e-4)


def test_using_original_focal_would_be_wrong():
    # Documents the main pitfall: forgetting to rescale K inflates depth ~3.8x.
    K_proc = scale_intrinsics(K_1080, (1080, 1920), (284, 504))
    f = 0.5 * (K_proc[0, 0] + K_proc[1, 1])
    raw = np.full((4, 4), 10.0 * 300 / f, np.float32)
    wrong = raw_to_metric(raw, K_1080).mean()
    assert wrong / 10.0 > 3.5


def test_z_to_range_center_and_edge():
    z = np.full((1080, 1920), 10.0, np.float32)
    r = z_to_range(z, K_1080)
    assert r[540, 960] == pytest.approx(10.0)
    # at the left edge, x = -960/1500 -> range = 10*sqrt(1+0.4096)
    assert r[540, 0] == pytest.approx(10 * np.sqrt(1 + (960 / 1500) ** 2), rel=1e-4)


def test_focal_from_hfov():
    assert focal_from_hfov(1920, 90.0) == pytest.approx(960.0)


def _scene():
    """Object at 8 m in front of a 30 m background."""
    depth = np.full((200, 300), 30.0, np.float32)
    mask = np.zeros((200, 300), bool)
    mask[80:120, 130:170] = True
    depth[mask] = 8.0
    return depth, mask


def test_median_ignores_sloppy_mask_edges():
    depth, mask = _scene()
    # SAM masks are rarely pixel-perfect: dilate the mask 3 px into background
    import cv2
    sloppy = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    mean_noerode = object_distance(depth, sloppy, agg="mean", erode_px=0, use_range=False)
    med_erode = object_distance(depth, sloppy, agg="median", erode_px=3, use_range=False)
    assert mean_noerode.distance_m > 10.0          # pulled toward background
    assert med_erode.distance_m == pytest.approx(8.0)


def test_tiny_mask_falls_back_instead_of_vanishing():
    depth = np.full((100, 100), 20.0, np.float32)
    mask = np.zeros((100, 100), bool)
    mask[50:55, 50:55] = True  # 25 px, far stop sign
    d = object_distance(depth, mask, erode_px=3, use_range=False)
    assert d is not None and d.eroded_fallback and d.distance_m == pytest.approx(20.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        object_distance(np.zeros((10, 10)), np.zeros((20, 20), bool))
