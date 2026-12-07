"""Image panel: picks the 3 SfM images that best match the 3D view, loads them in the background,
keeps them in stable slots and overlays the annotations."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from mltools.annotator.camera import RenderCam

N_SLOTS = 3


# --------------------------------------------------------------------------- selection logic (pure)


def score_views(target: np.ndarray, view_center: np.ndarray, cams: list[RenderCam], distance_weight: float = 0.5) -> list[tuple[float, int]]:
    """Rank cameras that see `target` (inside the image, in front of the camera).

    score = cos(angle between the image ray and the current view ray at the target)
            - distance_weight * |log(image distance / view distance)|
    Returns [(score, camera index)] sorted best first. Vectorised over all cameras.
    """
    d_view = target - view_center
    dist_view = float(np.linalg.norm(d_view))
    if dist_view <= 0 or not cams:
        return []
    d_view = d_view / dist_view
    R = np.stack([c.R for c in cams])  # (N, 3, 3)
    t = np.stack([c.t for c in cams])  # (N, 3)
    k = np.array([[c.fx, c.fy, c.cx, c.cy, c.width, c.height] for c in cams], np.float64)
    pc = R @ target + t  # target in each camera frame
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = k[:, 0] * pc[:, 0] / z + k[:, 2]
        v = k[:, 1] * pc[:, 1] / z + k[:, 3]
    centers = -np.einsum("nji,nj->ni", R, t)  # -R^T t
    d_img = target - centers
    dist_img = np.linalg.norm(d_img, axis=1)
    ok = (z > 0) & (u >= 0) & (u < k[:, 4]) & (v >= 0) & (v < k[:, 5]) & (dist_img > 0)
    idx = np.nonzero(ok)[0]
    if idx.size == 0:
        return []
    cosang = (d_img[idx] / dist_img[idx, None]) @ d_view
    score = cosang - distance_weight * np.abs(np.log(dist_img[idx] / dist_view))
    order = np.argsort(-score, kind="stable")
    return [(float(score[j]), int(idx[j])) for j in order]


def update_slots(slots: list[int | None], ranked: list[int], k: int = N_SLOTS) -> list[int | None]:
    """Stable slot assignment.

    An image stays in its slot while it is among the top k candidates. Freed slots are filled, in slot
    order, with the best-ranked top-k images not already shown. Other slots don't move.
    """
    top = ranked[:k]
    top_set = set(top)
    new = [s if (s is not None and s in top_set) else None for s in slots[:k]]
    new += [None] * (k - len(new))
    shown = {s for s in new if s is not None}
    fill = [i for i in top if i not in shown]
    for j in range(k):
        if new[j] is None and fill:
            new[j] = fill.pop(0)
    return new


# --------------------------------------------------------------------------- background image loading


def load_image_rgb(path: Path, max_dim: int) -> np.ndarray:
    """Decode an image as RGB, downscaled so max(w, h) <= max_dim (0 = full resolution)."""
    flags = cv2.IMREAD_COLOR
    if max_dim > 0:
        try:
            from PIL import Image as PILImage

            with PILImage.open(path) as im:
                w, h = im.size
            ratio = max(w, h) / max_dim
            if ratio >= 8:
                flags = cv2.IMREAD_REDUCED_COLOR_8
            elif ratio >= 4:
                flags = cv2.IMREAD_REDUCED_COLOR_4
            elif ratio >= 2:
                flags = cv2.IMREAD_REDUCED_COLOR_2
        except Exception:
            pass
    img = cv2.imread(str(path), flags)
    if img is None:
        raise OSError(f"cannot read {path}")
    h, w = img.shape[:2]
    if max_dim > 0 and max(h, w) > max_dim:
        s = max_dim / max(h, w)
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class ImageCache:
    """Decodes images on worker threads; the main thread uploads them as textures (LRU by bytes)."""

    def __init__(self, ctx, budget_bytes: int = 1536 << 20, workers: int = 3, wake: Callable[[], None] | None = None):
        self.ctx = ctx
        self.budget = budget_bytes
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="img-load")
        self.pending: dict[tuple, Future] = {}
        self.textures: OrderedDict[tuple, object] = OrderedDict()
        self.errors: dict[tuple, str] = {}
        self.wake = wake or (lambda: None)
        self._lock = threading.Lock()

    def get(self, path: Path, max_dim: int):
        """Texture for (path, max_dim) if loaded; schedules loading otherwise and returns None."""
        key = (str(path), int(max_dim))
        tex = self.textures.get(key)
        if tex is not None:
            self.textures.move_to_end(key)
            return tex
        if key not in self.pending and key not in self.errors:
            fut = self.pool.submit(load_image_rgb, path, max_dim)
            fut.add_done_callback(lambda f: self.wake())
            self.pending[key] = fut
        return None

    def best_available(self, path: Path):
        """Any loaded texture of this image (largest first), for display while a better one loads."""
        cands = [(k[1] if k[1] > 0 else 1 << 30, t) for k, t in self.textures.items() if k[0] == str(path)]
        if not cands:
            return None
        return max(cands, key=lambda c: c[0])[1]

    def poll(self, max_uploads: int = 2, time_budget: float = 0.02) -> bool:
        """Upload finished decodes. Returns True if something new became available."""
        changed = False
        t0 = time.perf_counter()
        n = 0
        for key, fut in list(self.pending.items()):
            if not fut.done():
                continue
            del self.pending[key]
            try:
                rgb = fut.result()
            except Exception as e:  # unreadable file: remember, don't retry every frame
                self.errors[key] = str(e)
                changed = True
                continue
            from mltools.annotator.renderer import create_rgb_texture

            self.textures[key] = create_rgb_texture(self.ctx, rgb)
            self._evict()
            changed = True
            n += 1
            if n >= max_uploads or time.perf_counter() - t0 > time_budget:
                break
        return changed

    @property
    def busy(self) -> bool:
        return bool(self.pending)

    def _evict(self) -> None:
        def size(t):
            return t.width * t.height * 3 * 4 // 3  # RGB + mipmaps

        total = sum(size(t) for t in self.textures.values())
        while total > self.budget and len(self.textures) > N_SLOTS * 2:
            _, t = self.textures.popitem(last=False)
            total -= size(t)
            t.release()

    def clear(self) -> None:
        for t in self.textures.values():
            t.release()
        self.textures.clear()
        self.pending.clear()
        self.errors.clear()

    def shutdown(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


# --------------------------------------------------------------------------- panel state


@dataclass
class Slot:
    view: int | None = None
    overlay: object | None = None  # moderngl texture
    overlay_key: tuple | None = None


@dataclass
class PanelView:
    """One panel image: name, file and undistorted render camera."""

    name: str
    path: Path | None
    cam: RenderCam


@dataclass
class ImagePanel:
    views: list[PanelView] = field(default_factory=list)
    slots: list[Slot] = field(default_factory=lambda: [Slot() for _ in range(N_SLOTS)])
    target: np.ndarray | None = None
    zoom: bool = False
    zoom_factor: float = 4.0
    distance_weight: float = 0.5
    last_update: float = 0.0
    pending_update: bool = True
    min_interval: float = 0.1  # at most 10 selections per second

    def set_views(self, views: list[PanelView]) -> None:
        self.views = views
        for s in self.slots:
            s.view = None
            s.overlay_key = None
        self.pending_update = True

    def due(self) -> float:
        """Seconds until a pending selection update may run (0 = now, inf = nothing pending)."""
        if not self.pending_update:
            return math.inf
        return max(0.0, self.min_interval - (time.perf_counter() - self.last_update))

    def select(self, target: np.ndarray, view_center: np.ndarray) -> bool:
        """Recompute the slot assignment; returns True if any slot changed."""
        self.last_update = time.perf_counter()
        self.pending_update = False
        self.target = target
        ranked = [i for _, i in score_views(target, view_center, [v.cam for v in self.views], self.distance_weight)]
        old = [s.view for s in self.slots]
        new = update_slots(old, ranked)
        for s, v in zip(self.slots, new):
            if s.view != v:
                s.view = v
                s.overlay_key = None
        return new != old

    def crop_rect(self, view: PanelView, aspect: float) -> tuple[float, float, float, float]:
        """Crop (x0, y0, w, h) in image pixels around the projected target, with the slot's aspect ratio."""
        c = view.cam
        if self.target is None:
            return 0.0, 0.0, float(c.width), float(c.height)
        uv, _ = c.project(self.target[None])
        u, v = uv[0]
        w = c.width / self.zoom_factor
        h = w / aspect
        if h > c.height:
            h = c.height / self.zoom_factor
            w = h * aspect
        x0 = float(np.clip(u - w / 2, 0, max(0, c.width - w)))
        y0 = float(np.clip(v - h / 2, 0, max(0, c.height - h)))
        return x0, y0, w, h
