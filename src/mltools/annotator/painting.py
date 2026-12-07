"""Brush strokes: 2D stroke mask, position map -> voxels, and the per-session undo stack."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from mltools.annotator.camera import RenderCam
from mltools.annotator.voxels import VoxelStore, pack_keys, world_to_voxel

_SHIFT = 4  # fixed-point bits for sub-pixel cv2 drawing
_ONE = 1 << _SHIFT


class Stroke:
    """A brush stroke in view pixels, with a view-resolution mask for display."""

    def __init__(self, view_size: tuple[int, int], radius: float, erase: bool):
        w, h = view_size
        self.size = (w, h)
        self.radius = float(radius)
        self.erase = erase
        self.points: list[tuple[float, float]] = []
        self.mask = np.zeros((h, w), np.uint8)

    def add_point(self, x: float, y: float) -> tuple[int, int, int, int] | None:
        """Add a cursor position; returns the dirty rectangle (x0, y0, x1, y1) of the display mask."""
        if self.points and math.hypot(x - self.points[-1][0], y - self.points[-1][1]) < 0.5:
            return None
        prev = self.points[-1] if self.points else (x, y)
        self.points.append((x, y))
        _draw_segment(self.mask, prev, (x, y), self.radius, 1.0, (0.0, 0.0))
        r = self.radius + 2
        x0 = int(max(0, math.floor(min(prev[0], x) - r)))
        y0 = int(max(0, math.floor(min(prev[1], y) - r)))
        x1 = int(min(self.size[0], math.ceil(max(prev[0], x) + r)))
        y1 = int(min(self.size[1], math.ceil(max(prev[1], y) + r)))
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, x1, y1

    def bbox(self) -> tuple[int, int, int, int] | None:
        """Bounding box (x0, y0, x1, y1) of the stroke, clipped to the view."""
        if not self.points:
            return None
        p = np.array(self.points)
        r = self.radius + 1
        x0 = int(max(0, math.floor(p[:, 0].min() - r)))
        y0 = int(max(0, math.floor(p[:, 1].min() - r)))
        x1 = int(min(self.size[0], math.ceil(p[:, 0].max() + r)))
        y1 = int(min(self.size[1], math.ceil(p[:, 1].max() + r)))
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, x1, y1

    def raster(self, x0: float, y0: float, w: int, h: int, scale: float) -> np.ndarray:
        """Stroke mask for the region starting at view pixel (x0, y0) rendered at `scale` (w x h, bool)."""
        m = np.zeros((h, w), np.uint8)
        pts = [((px - x0) * scale, (py - y0) * scale) for px, py in self.points]
        prev = pts[0]
        for p in pts:
            _draw_segment(m, prev, p, self.radius * scale, 1.0, (0.0, 0.0))
            prev = p
        return m > 0


def _draw_segment(mask: np.ndarray, a, b, radius: float, scale: float, offset) -> None:
    """Capsule from a to b with the given radius (pixel coordinates, pixel centres at +0.5)."""
    # cv2 treats integer coordinates as pixel centres; ours are continuous with centres at +0.5.
    ax = int(round((a[0] * scale - offset[0] - 0.5) * _ONE))
    ay = int(round((a[1] * scale - offset[1] - 0.5) * _ONE))
    bx = int(round((b[0] * scale - offset[0] - 0.5) * _ONE))
    by = int(round((b[1] * scale - offset[1] - 0.5) * _ONE))
    r = max(1, int(round(radius * scale * _ONE)))
    cv2.circle(mask, (bx, by), r, 255, -1, cv2.LINE_8, _SHIFT)
    if (ax, ay) != (bx, by):
        cv2.circle(mask, (ax, ay), r, 255, -1, cv2.LINE_8, _SHIFT)
        d = np.array([bx - ax, by - ay], np.float64)
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d) * r
        poly = np.array([[ax + n[0], ay + n[1]], [bx + n[0], by + n[1]], [bx - n[0], by - n[1]], [ax - n[0], ay - n[1]]])
        cv2.fillConvexPoly(mask, np.round(poly).astype(np.int32), 255, cv2.LINE_8, _SHIFT)


def supersample_factor(
    depths: np.ndarray,
    focal: float,
    voxel_size: float,
    region_w: int,
    region_h: int,
    max_size: int,
    samples_per_voxel: float = 2.0,
    min_factor: float = 1.0,
) -> float:
    """Scale so a position-map pixel is smaller than a voxel on the painted surface.

    A view pixel at depth z covers z / focal world units; we want `samples_per_voxel` pixels per voxel
    at the farthest painted point (and at least min_factor). Capped so the region fits in max_size.
    """
    if depths.size == 0:
        return 1.0
    zmax = float(np.max(depths))
    footprint = zmax / focal
    s = max(min_factor, samples_per_voxel * footprint / voxel_size)
    cap = max_size / max(region_w, region_h, 1)
    return float(max(1.0, min(s, cap)))


def positions_to_voxel_keys(pos_map: np.ndarray, mask: np.ndarray, voxel_size: float, origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Valid position-map pixels inside the mask -> unique voxel keys."""
    sel = mask & (pos_map[..., 3] > 0.5)
    if not sel.any():
        return np.zeros(0, np.int64)
    pts = pos_map[sel][:, :3]
    return np.unique(pack_keys(world_to_voxel(pts, voxel_size, origin)))


def stroke_to_voxels(renderer, cam: RenderCam, stroke: Stroke, store: VoxelStore, max_size: int = 8192) -> tuple[np.ndarray, float]:
    """Render position maps for the stroke region and return (voxel keys, supersampling factor)."""
    bb = stroke.bbox()
    if bb is None:
        return np.zeros(0, np.int64), 1.0
    x0, y0, x1, y1 = bb
    w, h = x1 - x0, y1 - y0
    max_size = min(max_size, renderer.info.max_texture_size)
    # 1) view-resolution pass over the stroke region: depths at the painted surface
    base = cam.region(x0, y0, w, h, 1.0)
    pm = renderer.position_map(base)
    mask = stroke.mask[y0:y1, x0:x1] > 0
    sel = mask & (pm[..., 3] > 0.5)
    if not sel.any():
        return np.zeros(0, np.int64), 1.0
    z = (pm[sel][:, :3].astype(np.float64) - cam.center) @ cam.forward
    # >= 2x even when voxels look large: thin slivers where the surface clips a voxel are then caught too
    s = supersample_factor(z, cam.fy, store.voxel_size, w, h, max_size, samples_per_voxel=3.0, min_factor=2.0)
    if s <= 1.0:
        return positions_to_voxel_keys(pm, mask, store.voxel_size, store.origin), 1.0
    # 2) supersampled pass restricted to the stroke's bounding box
    sw, sh = max(1, int(math.ceil(w * s))), max(1, int(math.ceil(h * s)))
    hi = renderer.position_map(cam.region(x0, y0, sw, sh, s))
    hmask = stroke.raster(x0, y0, sw, sh, s)
    return positions_to_voxel_keys(hi, hmask, store.voxel_size, store.origin), s


@dataclass
class EditSession:
    """Annotation mode: one annotation being edited, with a per-session undo stack."""

    ann_id: int
    is_new: bool
    undo: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # (added, removed) per stroke
    erase: bool = False

    def apply(self, store: VoxelStore, keys: np.ndarray, erase: bool) -> int:
        if erase:
            removed = store.remove_voxels(self.ann_id, keys)
            added = np.zeros(0, np.int64)
        else:
            added = store.add_voxels(self.ann_id, keys)
            removed = np.zeros(0, np.int64)
        if added.size or removed.size:
            self.undo.append((added, removed))
        return int(added.size + removed.size)

    def undo_last(self, store: VoxelStore) -> bool:
        if not self.undo:
            return False
        added, removed = self.undo.pop()
        if added.size:
            store.remove_voxels(self.ann_id, added)
        if removed.size:
            store.add_voxels(self.ann_id, removed)
        return True

    def cancel(self, store: VoxelStore) -> None:
        while self.undo_last(store):
            pass
        if self.is_new:
            store.delete_annotation(self.ann_id)
