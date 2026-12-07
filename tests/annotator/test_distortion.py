"""Mapping polygon vertices from the undistorted pinhole camera to the original OPENCV camera."""

import numpy as np
import pycolmap
import pytest

from mltools.annotator.camera import Camera, RenderCam
from mltools.annotator.export import undistorted_to_original

ORIG = dict(model="OPENCV", width=4320, height=3240, params=[3500.0, 3510.0, 2170.0, 1610.0, -0.11, 0.045, 0.0012, -0.0009])
UND = (3400.0, 3400.0, 2100.0, 1580.0, 4200, 3160)


@pytest.mark.parametrize(
    "model,params",
    [
        ("OPENCV", ORIG["params"]),
        ("SIMPLE_RADIAL", [3500.0, 2170.0, 1610.0, -0.08]),
        ("RADIAL", [3500.0, 2170.0, 1610.0, -0.08, 0.02]),
        ("FULL_OPENCV", [3500.0, 3510.0, 2170.0, 1610.0, -0.11, 0.045, 0.0012, -0.0009, 0.001, 0.01, -0.002, 0.0005]),
    ],
)
def test_distortion_matches_pycolmap(model, params):
    rng = np.random.default_rng(0)
    cam = Camera(model, 4320, 3240, np.array(params))
    ref = pycolmap.Camera(model=model, width=4320, height=3240, params=params)
    xy = rng.uniform(-0.6, 0.6, size=(500, 2))
    pts = np.concatenate([xy, np.ones((500, 1))], 1)
    ours = cam.img_from_cam_normalized(xy)
    theirs = ref.img_from_cam(pts)
    assert np.abs(ours - theirs).max() < 1e-6


def test_polygon_vertices_undistorted_to_original():
    """A 3D point seen by both cameras: its undistorted pixel must map onto pycolmap's projection."""
    rng = np.random.default_rng(1)
    fx, fy, cx, cy, W, H = UND
    und = RenderCam(fx, fy, cx, cy, W, H, np.eye(3), np.zeros(3))
    orig = Camera(ORIG["model"], ORIG["width"], ORIG["height"], np.array(ORIG["params"]))
    ref = pycolmap.Camera(**ORIG)
    P = np.concatenate([rng.uniform(-0.5, 0.5, size=(300, 2)), np.ones((300, 1))], 1) * rng.uniform(1, 5, size=(300, 1))
    uv_und, _ = und.project(P)
    mapped = undistorted_to_original(uv_und, und, orig)
    expected = ref.img_from_cam(P)
    assert np.abs(mapped - expected).max() < 1e-6
    # scaling to a processed image of a different resolution
    half = undistorted_to_original(uv_und, und, orig, (2160, 1620))
    assert np.allclose(half, expected / 2)
