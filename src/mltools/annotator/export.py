"""COCO export of the voxel annotations as per-image polygons.

Output layout follows the CVAT COCO files of the dataset (see parse_coco_annotations in
mltools.matching.utils): categories primary_log (1) and wood_knot (2), the knot identity in
annotation["attributes"]["id"], CVAT-style image entries. If a template COCO file is given, its
licenses, info and categories are copied and image ids are kept for matching file names.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from mltools.annotator.camera import Camera, RenderCam
from mltools.annotator.data import SfmData, find_image_file, image_size
from mltools.annotator.voxels import VoxelStore, unpack_keys, voxel_centers

DEFAULT_CATEGORIES = [
    {"id": 1, "name": "primary_log", "supercategory": ""},
    {"id": 2, "name": "wood_knot", "supercategory": ""},
]
KNOT_CATEGORY_NAME = "wood_knot"
DEFAULT_INFO = {"contributor": "", "date_created": "", "description": "", "url": "", "version": "", "year": ""}
DEFAULT_LICENSES = [{"name": "", "id": 0, "url": ""}]


@dataclass
class ExportSettings:
    min_area: float = 20.0  # px^2 in the processed image; smaller components are dropped
    samples_per_voxel: float = 1.5  # ID-map pixels per voxel at the farthest annotated point
    template: Path | None = None


# --------------------------------------------------------------------------- geometry


def mask_polygons(mask: np.ndarray) -> list[np.ndarray]:
    """Outer contours of a binary mask as (N, 2) float arrays in continuous pixel coordinates."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).astype(np.float64) + 0.5 for c in contours if len(c) >= 3]


def undistorted_to_original(pts: np.ndarray, und: RenderCam, orig: Camera, out_size: tuple[int, int] | None = None) -> np.ndarray:
    """Undistorted pinhole pixels -> pixels of the original (distorted) image, scaled to out_size (w, h)."""
    xy = np.stack([(pts[:, 0] - und.cx) / und.fx, (pts[:, 1] - und.cy) / und.fy], 1)
    uv = orig.img_from_cam_normalized(xy)
    if out_size is not None:
        uv = uv * np.array([out_size[0] / orig.width, out_size[1] / orig.height])
    return uv


def polygon_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def id_map_scale(cam: RenderCam, centers: np.ndarray, voxel_size: float, samples_per_voxel: float, max_size: int) -> float:
    """Scale of the ID map so one pixel covers less than one voxel at the farthest visible annotated point."""
    if centers.size == 0:
        return 1.0
    uv, z = cam.project(centers)
    vis = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
    if not vis.any():
        return 1.0
    footprint = float(z[vis].max()) / min(cam.fx, cam.fy)
    s = max(1.0, samples_per_voxel * footprint / voxel_size)
    return min(s, max_size / max(cam.width, cam.height))


def overlapping_annotations(store: VoxelStore) -> set[int]:
    """Annotations sharing at least one voxel with another annotation."""
    ks, ids = [], []
    for a in store.annotations.values():
        ks.append(a.keys)
        ids.append(np.full(a.keys.size, a.ann_id))
    if not ks:
        return set()
    k = np.concatenate(ks)
    i = np.concatenate(ids)
    order = np.argsort(k, kind="stable")
    k, i = k[order], i[order]
    dup = np.zeros(len(k), bool)
    same = k[1:] == k[:-1]
    dup[1:] |= same
    dup[:-1] |= same
    return set(np.unique(i[dup]).tolist())


# --------------------------------------------------------------------------- export


def _template(path: Path | None) -> dict:
    if path is None or not Path(path).exists():
        return {}
    with open(path) as f:
        return json.load(f)


def export_coco(renderer, store: VoxelStore, sfm: SfmData, out_path: str | Path, settings: ExportSettings | None = None) -> Iterator[tuple[int, int, str]]:
    """Generator: renders one image per step (yields (done, total, image name)), writes the JSON at the end."""
    settings = settings or ExportSettings()
    tpl = _template(settings.template)
    categories = tpl.get("categories", DEFAULT_CATEGORIES)
    knot_cat = next((c["id"] for c in categories if c["name"] == KNOT_CATEGORY_NAME), categories[-1]["id"])
    tpl_image_ids = {im["file_name"]: im["id"] for im in tpl.get("images", [])}

    if sfm.original is not None and sfm.pairs:
        pairs = sfm.pairs
        orig_cams = sfm.original.cameras
    else:  # no distorted model: the undistorted model describes the images
        pairs = [(im, im) for im in sorted(sfm.undistorted.images.values(), key=lambda i: i.name)]
        orig_cams = sfm.undistorted.cameras

    all_ann = sorted(store.annotations)
    centers_by_ann = {a: voxel_centers(unpack_keys(store.annotations[a].keys), store.voxel_size, store.origin) for a in all_ann}
    all_centers = np.concatenate([c for c in centers_by_ann.values()]) if all_ann else np.zeros((0, 3))
    overlapping = overlapping_annotations(store)
    max_size = renderer.info.max_texture_size

    next_free_id = max(tpl_image_ids.values(), default=0) + 1
    images, annotations = [], []
    total = len(pairs)
    for n, (orig_img, und_img) in enumerate(pairs):
        orig_cam = orig_cams[orig_img.camera_id]
        und_cam_model = sfm.undistorted.cameras[und_img.camera_id]
        proc = find_image_file(sfm.images_dir, orig_img.name)
        out_w, out_h = image_size(proc) if proc is not None else (orig_cam.width, orig_cam.height)
        if orig_img.name in tpl_image_ids:
            image_id = tpl_image_ids[orig_img.name]
        else:
            image_id = next_free_id
            next_free_id += 1
        images.append(
            {"id": image_id, "width": out_w, "height": out_h, "file_name": orig_img.name, "license": 0, "flickr_url": "", "coco_url": "", "date_captured": 0}
        )

        cam = RenderCam.from_colmap(und_cam_model, und_img)
        _set_clip(cam, all_centers, renderer)
        # skip rendering if no annotation projects into this image
        if all_centers.size:
            uv, z = cam.project(all_centers)
            inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
        else:
            inside = np.zeros(0, bool)
        if inside.any():
            s = id_map_scale(cam, all_centers, store.voxel_size, settings.samples_per_voxel, max_size)
            cam_s = cam.scaled(s) if s > 1.0 else cam
            ids = renderer.id_map(cam_s, store)
            primary = ids[..., 0].astype(np.int32)
            counts = ids[..., 1].astype(np.int32)
            present = set(np.unique(primary[primary > 0]).tolist())
            if (counts > 1).any():
                present |= overlapping
            for ann_id in sorted(present):
                if ann_id not in store.annotations:
                    continue
                if ann_id in overlapping and (counts > 1).any():
                    mask = renderer.id_map(cam_s, store, only=ann_id)[..., 0].astype(np.int32) == ann_id
                else:
                    mask = primary == ann_id
                if not mask.any():
                    continue
                ann = _coco_annotation(mask, cam_s, orig_cam, (out_w, out_h), settings.min_area)
                if ann is None:
                    continue
                ann.update({"id": len(annotations) + 1, "image_id": image_id, "category_id": knot_cat, "iscrowd": 0, "attributes": {"id": int(ann_id)}})
                annotations.append(ann)
        yield n + 1, total, orig_img.name

    images.sort(key=lambda im: im["id"])
    coco = {
        "licenses": tpl.get("licenses", DEFAULT_LICENSES),
        "info": tpl.get("info", DEFAULT_INFO),
        "categories": categories,
        "images": images,
        "annotations": [_ordered(a) for a in annotations],
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(coco, f)


def _set_clip(cam: RenderCam, centers: np.ndarray, renderer) -> None:
    mesh = renderer.mesh
    if mesh is None:
        return
    lo, hi = mesh.bbox
    diag = float(np.linalg.norm(hi - lo))
    dist = float(np.linalg.norm(cam.center - (lo + hi) / 2))
    cam.near = max(diag * 1e-4, (dist - diag) * 0.5)
    cam.far = dist + 2 * diag


def _coco_annotation(mask: np.ndarray, cam_s: RenderCam, orig_cam: Camera, out_size: tuple[int, int], min_area: float) -> dict | None:
    polys, area = [], 0.0
    for p in mask_polygons(mask):
        q = undistorted_to_original(p, cam_s, orig_cam, out_size)
        a = polygon_area(q)
        if a < min_area:
            continue
        polys.append(q)
        area += a
    if not polys:
        return None
    pts = np.concatenate(polys)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    return {
        "segmentation": [[round(float(v), 2) for v in p.ravel()] for p in polys],
        "area": round(area, 2),
        "bbox": [round(float(x0), 2), round(float(y0), 2), round(float(x1 - x0), 2), round(float(y1 - y0), 2)],
    }


def _ordered(a: dict) -> dict:
    keys = ["id", "image_id", "category_id", "segmentation", "area", "bbox", "iscrowd", "attributes"]
    return {k: a[k] for k in keys}
