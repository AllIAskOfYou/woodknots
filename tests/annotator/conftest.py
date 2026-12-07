"""Shared fixtures: a GL context and a small synthetic COLMAP + OpenMVS project (a textured 'log')."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest

LOG_CENTER = np.array([0.23, -0.11, 0.31])  # off-origin so negative voxel indices occur
LOG_RADIUS = 0.15
LOG_LENGTH = 1.0
RING_RADIUS = 0.8
N_CAMS = 12
IMG_W, IMG_H = 640, 480
ORIG_PARAMS = [600.0, 605.0, 322.0, 238.0, -0.06, 0.012, 0.0008, -0.0006]  # OPENCV
UND_PARAMS = [600.0, 605.0, 320.0, 240.0]  # PINHOLE (dense/)


@pytest.fixture(scope="session")
def gl():
    try:
        from mltools.annotator.gl_context import create_hidden_context

        window, ctx, info = create_hidden_context()
    except Exception as e:  # no display / no suitable GL
        pytest.skip(f"no OpenGL context: {e}")
    return ctx, info


def cylinder_mesh(n_theta: int = 256, n_x: int = 64):
    """Vertices, uvs and triangle indices of an open cylinder along world x."""
    th = np.linspace(0, 2 * np.pi, n_theta + 1)
    xs = np.linspace(-LOG_LENGTH / 2, LOG_LENGTH / 2, n_x + 1)
    T, X = np.meshgrid(th, xs, indexing="ij")
    pos = np.stack([X, LOG_RADIUS * np.cos(T), LOG_RADIUS * np.sin(T)], -1).reshape(-1, 3) + LOG_CENTER
    uv = np.stack([T / (2 * np.pi), (X + LOG_LENGTH / 2) / LOG_LENGTH], -1).reshape(-1, 2)
    idx = []
    for i in range(n_theta):
        for j in range(n_x):
            a = i * (n_x + 1) + j
            b = (i + 1) * (n_x + 1) + j
            idx += [(a, b, a + 1), (a + 1, b, b + 1)]
    return pos, uv, np.array(idx)


def ring_poses():
    """World->camera (R, t) of cameras on a ring around the log axis, looking at the axis."""
    poses = []
    for k in range(N_CAMS):
        phi = 2 * np.pi * k / N_CAMS
        C = LOG_CENTER + RING_RADIUS * np.array([0.0, np.cos(phi), np.sin(phi)]) + np.array([0.05 * np.sin(3 * phi), 0, 0])
        z = LOG_CENTER - C
        z /= np.linalg.norm(z)
        x = np.array([1.0, 0, 0])
        x -= z * (x @ z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z])
        poses.append((R, -R @ C))
    return poses


def _qvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> COLMAP quaternion (w, x, y, z)."""
    K = np.array(
        [
            [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
            [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
            [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], 0],
            [R[1, 2] - R[2, 1], R[2, 0] - R[0, 2], R[0, 1] - R[1, 0], R[0, 0] + R[1, 1] + R[2, 2]],
        ]
    ) / 3.0
    w, V = np.linalg.eigh(K)
    x, y, z, qw = V[:, np.argmax(w)]
    q = np.array([qw, -x, -y, -z])  # Bar-Itzhack yields the conjugate for this convention
    q = q if q[0] >= 0 else -q
    from mltools.annotator.camera import Image

    assert np.allclose(Image.qvec_to_R(q), R, atol=1e-9)
    return q


def _write_colmap_txt(d: Path, model: str, params, poses, names) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "cameras.txt").write_text(f"1 {model} {IMG_W} {IMG_H} " + " ".join(f"{p:.10g}" for p in params) + "\n")
    lines = []
    for i, ((R, t), n) in enumerate(zip(poses, names), start=1):
        q = _qvec(R)
        lines.append(f"{i} " + " ".join(f"{v:.12g}" for v in [*q, *t]) + f" 1 {n}")
        lines.append("")
    (d / "images.txt").write_text("\n".join(lines) + "\n")
    (d / "points3D.txt").write_text("")


@dataclass
class SyntheticProject:
    root: Path
    obj: Path
    names: list[str]
    poses: list


@pytest.fixture(scope="session")
def synthetic_project(tmp_path_factory) -> SyntheticProject:
    root = tmp_path_factory.mktemp("project")
    (root / "mesh").mkdir()
    pos, uv, idx = cylinder_mesh()
    # procedural bark-like texture
    tex = np.zeros((512, 512, 3), np.uint8)
    yy, xx = np.mgrid[0:512, 0:512]
    tex[..., 0] = 90 + 40 * ((xx // 32 + yy // 32) % 2)
    tex[..., 1] = 60 + 30 * ((xx // 16) % 2)
    tex[..., 2] = 40
    cv2.imwrite(str(root / "mesh" / "textured_material_00_map_Kd.png"), tex)
    (root / "mesh" / "textured.mtl").write_text("newmtl material_00\nKd 1 1 1\nmap_Kd textured_material_00_map_Kd.png\n")
    with open(root / "mesh" / "textured.obj", "w") as f:
        f.write("mtllib textured.mtl\n")
        f.writelines(f"v {p[0]:.7f} {p[1]:.7f} {p[2]:.7f}\n" for p in pos)
        f.writelines(f"vt {t[0]:.7f} {t[1]:.7f}\n" for t in uv)
        f.write("usemtl material_00\n")
        f.writelines(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n" for a, b, c in idx)
    poses = ring_poses()
    names = [f"{k:04d}.jpg" for k in range(N_CAMS)]
    _write_colmap_txt(root / "sparse" / "0", "OPENCV", ORIG_PARAMS, poses, names)
    _write_colmap_txt(root / "dense" / "sparse", "PINHOLE", UND_PARAMS, poses, names)
    (root / "images").mkdir()
    (root / "dense" / "images").mkdir()
    blank = np.full((IMG_H, IMG_W, 3), 128, np.uint8)
    for n in names:
        cv2.imwrite(str(root / "images" / n), blank)
        cv2.imwrite(str(root / "dense" / "images" / n), blank)
    return SyntheticProject(root, root / "mesh" / "textured.obj", names, poses)


@pytest.fixture()
def no_mesh_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("ANNOTATOR_CACHE", str(tmp_path / "cache"))
