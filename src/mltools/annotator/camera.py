"""Cameras: COLMAP camera models (with forward distortion), pinhole render cameras and the orbit camera.

Conventions (COLMAP everywhere):
  x_cam = R @ x_world + t, camera looks along +z, x right, y down.
  Pixel (u, v): u to the right, v down; the centre of the top-left pixel is (0.5, 0.5).

Render cameras map pixel rows directly to framebuffer rows (NDC y = 2 v / H - 1), so a framebuffer
read back with moderngl is already an image with row 0 at the top: no flips anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

MODEL_ID_TO_NAME = {
    0: "SIMPLE_PINHOLE",
    1: "PINHOLE",
    2: "SIMPLE_RADIAL",
    3: "RADIAL",
    4: "OPENCV",
    5: "OPENCV_FISHEYE",
    6: "FULL_OPENCV",
    7: "FOV",
    8: "SIMPLE_RADIAL_FISHEYE",
    9: "RADIAL_FISHEYE",
    10: "THIN_PRISM_FISHEYE",
}
MODEL_NUM_PARAMS = {
    "SIMPLE_PINHOLE": 3,
    "PINHOLE": 4,
    "SIMPLE_RADIAL": 4,
    "RADIAL": 5,
    "OPENCV": 8,
    "OPENCV_FISHEYE": 8,
    "FULL_OPENCV": 12,
    "FOV": 5,
    "SIMPLE_RADIAL_FISHEYE": 4,
    "RADIAL_FISHEYE": 5,
    "THIN_PRISM_FISHEYE": 12,
}


@dataclass
class Camera:
    """A COLMAP camera (intrinsics + distortion)."""

    model: str
    width: int
    height: int
    params: np.ndarray
    camera_id: int = 0

    @property
    def focal(self) -> tuple[float, float]:
        p = self.params
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "FOV", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
            return float(p[0]), float(p[0])
        return float(p[0]), float(p[1])

    @property
    def principal(self) -> tuple[float, float]:
        p = self.params
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "FOV", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
            return float(p[1]), float(p[2])
        return float(p[2]), float(p[3])

    def distort(self, xy: np.ndarray) -> np.ndarray:
        """Forward distortion of normalised image coordinates (N, 2) -> distorted normalised coordinates."""
        x, y = xy[:, 0].astype(np.float64), xy[:, 1].astype(np.float64)
        p = self.params
        m = self.model
        if m in ("SIMPLE_PINHOLE", "PINHOLE"):
            return np.stack([x, y], 1)
        r2 = x * x + y * y
        if m == "SIMPLE_RADIAL":
            radial = 1 + p[3] * r2
            return np.stack([x * radial, y * radial], 1)
        if m == "RADIAL":
            radial = 1 + p[3] * r2 + p[4] * r2 * r2
            return np.stack([x * radial, y * radial], 1)
        if m in ("OPENCV", "FULL_OPENCV"):
            k1, k2, p1, p2 = p[4], p[5], p[6], p[7]
            if m == "FULL_OPENCV":
                k3, k4, k5, k6 = p[8], p[9], p[10], p[11]
                radial = (1 + k1 * r2 + k2 * r2**2 + k3 * r2**3) / (1 + k4 * r2 + k5 * r2**2 + k6 * r2**3)
            else:
                radial = 1 + k1 * r2 + k2 * r2 * r2
            xy2 = x * y
            dx = 2 * p1 * xy2 + p2 * (r2 + 2 * x * x)
            dy = p1 * (r2 + 2 * y * y) + 2 * p2 * xy2
            return np.stack([x * radial + dx, y * radial + dy], 1)
        raise NotImplementedError(f"distortion model {m} is not supported")

    def img_from_cam_normalized(self, xy: np.ndarray) -> np.ndarray:
        """Normalised undistorted coordinates -> pixel coordinates of this (distorted) camera."""
        d = self.distort(xy)
        fx, fy = self.focal
        cx, cy = self.principal
        return np.stack([fx * d[:, 0] + cx, fy * d[:, 1] + cy], 1)


@dataclass
class Image:
    """A registered COLMAP image: pose world -> camera."""

    image_id: int
    name: str
    camera_id: int
    R: np.ndarray  # (3, 3)
    t: np.ndarray  # (3,)

    @staticmethod
    def qvec_to_R(q: np.ndarray) -> np.ndarray:
        w, x, y, z = q / np.linalg.norm(q)
        return np.array(
            [
                [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
            ]
        )

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t


@dataclass
class RenderCam:
    """A pinhole camera for rendering: intrinsics in pixels of a width x height framebuffer."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    R: np.ndarray
    t: np.ndarray
    near: float = 0.01
    far: float = 1000.0

    @staticmethod
    def from_colmap(cam: Camera, img: Image, near: float = 0.01, far: float = 1000.0) -> "RenderCam":
        fx, fy = cam.focal
        cx, cy = cam.principal
        return RenderCam(fx, fy, cx, cy, cam.width, cam.height, img.R.astype(np.float64), img.t.astype(np.float64), near, far)

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    @property
    def forward(self) -> np.ndarray:
        return self.R[2]

    def view_matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = self.R
        m[:3, 3] = self.t
        return m

    def proj_matrix(self) -> np.ndarray:
        """Maps COLMAP camera coordinates to clip space; framebuffer row = pixel row."""
        n, f = self.near, self.far
        W, H = self.width, self.height
        return np.array(
            [
                [2 * self.fx / W, 0, 2 * self.cx / W - 1, 0],
                [0, 2 * self.fy / H, 2 * self.cy / H - 1, 0],
                [0, 0, (f + n) / (f - n), -2 * f * n / (f - n)],
                [0, 0, 1, 0],
            ]
        )

    def view_proj(self) -> np.ndarray:
        return self.proj_matrix() @ self.view_matrix()

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N, 3) -> (pixels (N, 2), depth z (N,))."""
        pc = pts @ self.R.T + self.t
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.fx * pc[:, 0] / z + self.cx
            v = self.fy * pc[:, 1] / z + self.cy
        return np.stack([u, v], 1), z

    def unproject_dir(self, u: float, v: float) -> np.ndarray:
        d = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        d = self.R.T @ d
        return d / np.linalg.norm(d)

    def region(self, x0: float, y0: float, w: int, h: int, scale: float = 1.0) -> "RenderCam":
        """Camera that renders the pixel rectangle [x0, x0 + w/scale) x [y0, y0 + h/scale) into a w x h buffer."""
        return replace(
            self,
            fx=self.fx * scale,
            fy=self.fy * scale,
            cx=(self.cx - x0) * scale,
            cy=(self.cy - y0) * scale,
            width=int(w),
            height=int(h),
        )

    def scaled(self, scale: float) -> "RenderCam":
        w = max(1, int(round(self.width * scale)))
        h = max(1, int(round(self.height * scale)))
        return self.region(0, 0, w, h, scale)


def _rot(axis: int, a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def orthonormalize(R: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(R)
    Rn = u @ vt
    if np.linalg.det(Rn) < 0:
        Rn[2] *= -1
    return Rn


def default_orientation(points: np.ndarray, down_hint: np.ndarray | None = None) -> np.ndarray:
    """World->camera rotation that shows a log from the side: long axis horizontal on screen."""
    pts = points[:: max(1, len(points) // 200000)].astype(np.float64)
    c = pts - pts.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    x_axis = vt[0]  # longest extent -> screen x
    if down_hint is not None and np.linalg.norm(down_hint) > 0:
        y_axis = down_hint - x_axis * np.dot(down_hint, x_axis)
        if np.linalg.norm(y_axis) < 1e-6:
            y_axis = vt[1]
        y_axis /= np.linalg.norm(y_axis)
    else:
        y_axis = vt[1]
    z_axis = np.cross(x_axis, y_axis)
    return np.stack([x_axis, y_axis, z_axis])


@dataclass
class OrbitCamera:
    center: np.ndarray
    distance: float
    R: np.ndarray  # world -> camera
    fov_y: float = np.radians(45.0)
    scene_diag: float = 1.0

    def position(self) -> np.ndarray:
        return self.center - self.distance * self.R[2]

    def render_cam(self, width: int, height: int) -> RenderCam:
        f = 0.5 * height / np.tan(self.fov_y / 2)
        C = self.position()
        t = -self.R @ C
        near = max(self.scene_diag * 1e-4, (self.distance - self.scene_diag) * 0.5, self.distance * 1e-3)
        far = self.distance + 2 * self.scene_diag
        return RenderCam(f, f, width / 2, height / 2, width, height, self.R.copy(), t, near, far)

    def rotate(self, dx: float, dy: float, speed: float = 0.005) -> None:
        """Right drag: the surface in front follows the mouse."""
        self.R = orthonormalize(_rot(0, dy * speed) @ _rot(1, -dx * speed) @ self.R)

    def pan(self, dx: float, dy: float, view_height: int) -> None:
        """Shift + right drag: move the orbit centre in the camera plane so the scene follows the mouse."""
        f = 0.5 * view_height / np.tan(self.fov_y / 2)
        s = self.distance / f
        self.center = self.center - self.R[0] * dx * s - self.R[1] * dy * s

    def zoom(self, wheel: float) -> None:
        self.distance = float(np.clip(self.distance * 0.85**wheel, self.scene_diag * 1e-4, self.scene_diag * 100))

    @staticmethod
    def fit(points_min: np.ndarray, points_max: np.ndarray, R: np.ndarray, fov_y: float = np.radians(45.0)) -> "OrbitCamera":
        center = (points_min + points_max) / 2
        diag = float(np.linalg.norm(points_max - points_min))
        dist = 0.5 * diag / np.tan(fov_y / 2) * 1.1
        return OrbitCamera(center.astype(np.float64), dist, R, fov_y, diag)
