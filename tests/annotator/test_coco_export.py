"""COCO export round trip on the synthetic log: annotate voxels in 3D, export, compare with the ground truth
projection of the annotated surface into the original (distorted) images."""

import json

import cv2
import numpy as np
import pycolmap
import pytest
from conftest import IMG_H, IMG_W, LOG_CENTER, LOG_LENGTH, LOG_RADIUS, ORIG_PARAMS

from mltools.annotator.annotations_io import load_annotations, save_annotations
from mltools.annotator.data import load_obj, load_sfm
from mltools.annotator.export import ExportSettings, export_coco, overlapping_annotations
from mltools.annotator.renderer import Renderer
from mltools.annotator.voxels import VoxelStore, pack_keys, unpack_keys, world_to_voxel

VOXEL = 0.004
KNOTS = {  # annotation id -> (angle around the log, position along it, patch radius)
    1: (0.3, 0.10, 0.04),
    2: (2.4, -0.25, 0.05),
    3: (0.45, 0.13, 0.03),  # overlaps knot 1
}


def surface_points(n_theta=1400, n_x=1000):
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    xs = np.linspace(-LOG_LENGTH / 2, LOG_LENGTH / 2, n_x)
    T, X = np.meshgrid(th, xs, indexing="ij")
    p = np.stack([X, LOG_RADIUS * np.cos(T), LOG_RADIUS * np.sin(T)], -1).reshape(-1, 3) + LOG_CENTER
    n = np.stack([np.zeros_like(T), np.cos(T), np.sin(T)], -1).reshape(-1, 3)
    return p, n


def build_store(pts):
    store = VoxelStore(VOXEL)
    for ann_id, (angle, x, rad) in KNOTS.items():
        c = LOG_CENTER + np.array([x, LOG_RADIUS * np.cos(angle), LOG_RADIUS * np.sin(angle)])
        sel = np.linalg.norm(pts - c, axis=1) < rad
        store.new_annotation(ann_id)
        store.add_voxels(ann_id, pack_keys(world_to_voxel(pts[sel], VOXEL)))
    store.rebuild_table()
    store.lock()
    return store


def ground_truth_mask(store, ann_id, pts, normals, R, t):
    """Project the true surface samples whose voxel belongs to the annotation into the original image."""
    keys = pack_keys(world_to_voxel(pts, VOXEL))
    sel = np.isin(keys, store.annotations[ann_id].keys)
    p, n = pts[sel], normals[sel]
    C = -R.T @ t
    front = np.einsum("ij,ij->i", C - p, n) > 0
    pc = p[front] @ R.T + t
    cam = pycolmap.Camera(model="OPENCV", width=IMG_W, height=IMG_H, params=ORIG_PARAMS)
    uv = cam.img_from_cam(pc)
    mask = np.zeros((IMG_H, IMG_W), np.uint8)
    ij = np.floor(uv).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < IMG_W) & (ij[:, 1] >= 0) & (ij[:, 1] < IMG_H)
    mask[ij[ok, 1], ij[ok, 0]] = 1
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def coco_mask(ann):
    mask = np.zeros((IMG_H, IMG_W), np.uint8)
    for poly in ann["segmentation"]:
        p = np.array(poly).reshape(-1, 2) - 0.5  # continuous coords -> cv2 pixel-centre coords
        cv2.fillPoly(mask, [np.round(p * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    return mask


@pytest.fixture(scope="module")
def exported(gl, synthetic_project, tmp_path_factory):
    ctx, info = gl
    out = tmp_path_factory.mktemp("export")
    mesh = load_obj(synthetic_project.obj, use_cache=False)
    r = Renderer(ctx, info)
    r.upload_mesh(mesh)
    sfm = load_sfm(synthetic_project.root)
    pts, normals = surface_points()
    store = build_store(pts)
    r.sync_annotations(store, need_sprites=False)
    path = out / "coco.json"
    steps = list(export_coco(r, store, sfm, path, ExportSettings(min_area=5)))
    assert steps[-1][:2] == (len(synthetic_project.names), len(synthetic_project.names))
    with open(path) as f:
        coco = json.load(f)
    return coco, store, pts, normals, synthetic_project, r, sfm, out


def test_structure(exported):
    coco, *_ = exported
    assert set(coco) == {"licenses", "info", "categories", "images", "annotations"}
    assert [c["name"] for c in coco["categories"]] == ["primary_log", "wood_knot"]
    assert len(coco["images"]) == 12
    im = coco["images"][0]
    assert list(im) == ["id", "width", "height", "file_name", "license", "flickr_url", "coco_url", "date_captured"]
    assert (im["width"], im["height"]) == (IMG_W, IMG_H)
    for a in coco["annotations"]:
        assert list(a) == ["id", "image_id", "category_id", "segmentation", "area", "bbox", "iscrowd", "attributes"]
        assert a["category_id"] == 2
        assert a["attributes"]["id"] in KNOTS
    # one COCO annotation per (knot, image)
    pairs = [(a["image_id"], a["attributes"]["id"]) for a in coco["annotations"]]
    assert len(pairs) == len(set(pairs))


def test_roundtrip_masks_match_ground_truth(exported):
    coco, store, pts, normals, proj, *_ = exported
    by_pair = {(a["image_id"], a["attributes"]["id"]): a for a in coco["annotations"]}
    ids = {im["file_name"]: im["id"] for im in coco["images"]}
    checked = 0
    for name, (R, t) in zip(proj.names, proj.poses):
        for ann_id in KNOTS:
            gt = ground_truth_mask(store, ann_id, pts, normals, R, t)
            ann = by_pair.get((ids[name], ann_id))
            if gt.sum() < 150:  # grazing slivers: thinner than a polygon can represent
                continue
            assert ann is not None, f"knot {ann_id} missing in {name}"
            pred = coco_mask(ann)
            # boundaries agree within 2 px (thin grazing masks make IoU alone a poor measure)
            k = np.ones((5, 5), np.uint8)
            pred_out = (pred & (1 - cv2.dilate(gt, k))).sum()
            gt_out = (gt & (1 - cv2.dilate(pred, k))).sum()
            assert pred_out <= 0.02 * pred.sum(), f"knot {ann_id} in {name}: {pred_out} px outside the ground truth"
            assert gt_out <= 0.02 * gt.sum(), f"knot {ann_id} in {name}: {gt_out} ground-truth px not covered"
            if gt.sum() >= 1500:
                iou = (pred & gt).sum() / max((pred | gt).sum(), 1)
                assert iou > 0.93, f"knot {ann_id} in {name}: IoU {iou:.3f}"
            checked += 1
    assert checked >= 6


def test_overlapping_knots_both_complete(exported):
    """Knots 1 and 3 overlap: each COCO mask must contain the shared region."""
    coco, store, *_ = exported
    assert overlapping_annotations(store) == {1, 3}
    shared = np.intersect1d(store.annotations[1].keys, store.annotations[3].keys)
    assert shared.size > 0
    for im in coco["images"]:
        a1 = next((a for a in coco["annotations"] if a["image_id"] == im["id"] and a["attributes"]["id"] == 1), None)
        a3 = next((a for a in coco["annotations"] if a["image_id"] == im["id"] and a["attributes"]["id"] == 3), None)
        if a1 is None or a3 is None:
            continue
        m1, m3 = coco_mask(a1), coco_mask(a3)
        # knot 3 is small and mostly inside knot 1: their masks overlap substantially
        assert (m1 & m3).sum() > 0.3 * m3.sum()


def test_template_and_save_load(exported):
    coco, store, pts, normals, proj, r, sfm, out = exported
    # template: categories/info/licenses copied, image ids kept for matching names
    tpl = {
        "licenses": [{"name": "x", "id": 0, "url": ""}],
        "info": {"description": "template"},
        "categories": [{"id": 1, "name": "primary_log", "supercategory": ""}, {"id": 7, "name": "wood_knot", "supercategory": ""}],
        "images": [{"id": 40 + i, "file_name": n} for i, n in enumerate(proj.names)],
        "annotations": [],
    }
    (out / "tpl.json").write_text(json.dumps(tpl))
    # save + load the annotations, export again from the loaded store
    save_annotations(store, out / "ann.npz")
    loaded = load_annotations(out / "ann.npz")
    assert loaded.locked and loaded.voxel_size == store.voxel_size
    for k in store.annotations:
        assert np.array_equal(loaded.annotations[k].keys, store.annotations[k].keys)
        assert np.allclose(loaded.annotations[k].color, store.annotations[k].color)
    r.sync_annotations(loaded, need_sprites=False)
    list(export_coco(r, loaded, sfm, out / "coco2.json", ExportSettings(min_area=5, template=out / "tpl.json")))
    c2 = json.loads((out / "coco2.json").read_text())
    assert c2["info"] == {"description": "template"}
    assert {a["category_id"] for a in c2["annotations"]} == {7}
    assert sorted(im["id"] for im in c2["images"]) == list(range(40, 52))
    assert len(c2["annotations"]) == len(coco["annotations"])
    # loading restores the hash table too
    found, _ = loaded.table.lookup(unpack_keys(store.annotations[2].keys))
    assert np.all(found == 2)
