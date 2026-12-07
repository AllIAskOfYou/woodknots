"""Position map -> voxels: pure conversion and a rendered stroke on the synthetic log."""

import numpy as np

from mltools.annotator.camera import OrbitCamera
from mltools.annotator.data import load_obj
from mltools.annotator.painting import Stroke, positions_to_voxel_keys, stroke_to_voxels, supersample_factor
from mltools.annotator.renderer import Renderer
from mltools.annotator.voxels import VoxelStore, pack_keys, unpack_keys, voxel_centers, world_to_voxel


def test_positions_to_voxel_keys_basic():
    vs = 0.1
    pm = np.zeros((2, 3, 4), np.float32)
    pm[0, 0] = (0.05, 0.05, 0.05, 1)  # voxel (0, 0, 0)
    pm[0, 1] = (0.09, 0.01, 0.0, 1)  # same voxel
    pm[0, 2] = (-0.01, 0.25, 1.0, 1)  # voxel (-1, 2, 10)
    pm[1, 0] = (5, 5, 5, 0)  # invalid pixel
    pm[1, 1] = (0.15, 0, 0, 1)  # masked out
    mask = np.array([[1, 1, 1], [1, 0, 0]], bool)
    keys = positions_to_voxel_keys(pm, mask, vs)
    got = {tuple(v) for v in unpack_keys(keys)}
    assert got == {(0, 0, 0), (-1, 2, 10)}


def test_origin_and_negative_coordinates():
    pts = np.array([[-0.0001, 0.0, 0.2999], [1.0, -1.0, 0.0]])
    v = world_to_voxel(pts, 0.1, origin=(0.0, 0.0, 0.0))
    assert v.tolist() == [[-1, 0, 2], [10, -10, 0]]
    v2 = world_to_voxel(pts, 0.1, origin=(0.5, 0.5, 0.5))
    assert v2.tolist() == [[-6, -5, -3], [5, -15, -5]]


def test_supersample_factor():
    # pixel footprint at z=2 with f=1000: 2 mm; voxel 1 mm -> 4 samples per voxel side at 2x
    s = supersample_factor(np.array([1.0, 2.0]), 1000.0, 0.001, 100, 100, 8192)
    assert np.isclose(s, 4.0)
    assert supersample_factor(np.array([0.1]), 1000.0, 0.01, 100, 100, 8192) == 1.0
    assert supersample_factor(np.array([100.0]), 1000.0, 0.001, 1000, 500, 8192) == 8192 / 1000


def test_rendered_stroke_voxels(gl, synthetic_project, no_mesh_cache):
    """Paint a disc in the middle of the view; the voxels must be exactly those under the brush."""
    ctx, info = gl
    mesh = load_obj(synthetic_project.obj)
    r = Renderer(ctx, info)
    r.upload_mesh(mesh)
    lo, hi = mesh.bbox
    R = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # looking along +y... at the log side
    orbit = OrbitCamera.fit(lo, hi, R)
    orbit.distance *= 0.6
    W, H = 800, 600
    cam = orbit.render_cam(W, H)
    vs = mesh.diagonal / 1000 * 4  # coarse enough that the view needs supersampling? (checked below)
    store = VoxelStore(vs)
    store.rebuild_table()

    radius = 60.0
    stroke = Stroke((W, H), radius, erase=False)
    for x in np.linspace(W / 2 - 50, W / 2 + 50, 11):
        stroke.add_point(x, H / 2)
    keys, s = stroke_to_voxels(r, cam, stroke, store)
    assert keys.size > 0

    # Reference: densely sample the visible surface of the view (6x supersampled position map) and
    # keep samples whose pixel lies inside the stroke capsule.
    ref_s = 6
    pm = r.position_map(cam.scaled(ref_s))
    valid = pm[..., 3] > 0.5
    ys, xs = np.nonzero(valid)
    px = (xs + 0.5) / ref_s
    py = (ys + 0.5) / ref_s
    # distance to the stroke segment
    ax, bx, cy = W / 2 - 50, W / 2 + 50, H / 2
    t = np.clip((px - ax) / (bx - ax), 0, 1)
    d = np.hypot(px - (ax + t * (bx - ax)), py - cy)
    inner = valid.copy()
    inner[ys, xs] = d < radius - 1.5
    outer = valid.copy()
    outer[ys, xs] = d < radius + 1.5
    # voxels with at least ~1 view pixel of brushed surface must be painted (thinner slivers may be missed)
    inner_keys, cover = np.unique(pack_keys(world_to_voxel(pm[inner][:, :3], vs)), return_counts=True)
    must = set(inner_keys[cover >= ref_s * ref_s].tolist())
    may = set(pack_keys(world_to_voxel(pm[outer][:, :3], vs)).tolist())
    got = set(keys.tolist())
    missing = must - got
    extra = got - may
    assert s >= 2.0
    assert not missing, f"{len(missing)} of {len(must)} voxels under the brush missed"
    assert not extra, f"{len(extra)} voxels outside the brush"

    # every painted voxel centre lies near the surface (visible side only)
    centers = voxel_centers(unpack_keys(keys), vs)
    from conftest import LOG_CENTER, LOG_RADIUS

    rad = np.hypot(centers[:, 1] - LOG_CENTER[1], centers[:, 2] - LOG_CENTER[2])
    assert np.all(np.abs(rad - LOG_RADIUS) < vs)
    to_cam = cam.center - centers
    normal = np.stack([np.zeros(len(centers)), centers[:, 1] - LOG_CENTER[1], centers[:, 2] - LOG_CENTER[2]], 1)
    assert np.all(np.einsum("ij,ij->i", to_cam, normal) > -vs)


def test_supersampling_catches_small_voxels(gl, synthetic_project, no_mesh_cache):
    """With voxels much smaller than a pixel, the stroke must still produce a gap-free voxel patch."""
    ctx, info = gl
    mesh = load_obj(synthetic_project.obj)
    r = Renderer(ctx, info)
    r.upload_mesh(mesh)
    lo, hi = mesh.bbox
    R = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    orbit = OrbitCamera.fit(lo, hi, R)
    W, H = 400, 300
    cam = orbit.render_cam(W, H)
    footprint = orbit.distance / cam.fy
    vs = footprint / 3  # a view pixel covers ~3 voxels
    store = VoxelStore(vs)
    stroke = Stroke((W, H), 5.0, erase=False)
    stroke.add_point(W / 2, H / 2)
    keys, s = stroke_to_voxels(r, cam, stroke, store)
    assert s >= 5.0
    ijk = unpack_keys(keys)
    # the patch faces the camera (normal ~ -y in camera terms): x and z voxel extents form a filled disc
    occupied = {(i, k) for i, _, k in ijk}
    xs = np.array([i for i, _ in occupied])
    zs = np.array([k for _, k in occupied])
    ci, ck = np.median(xs), np.median(zs)
    rad = 5.0 * footprint / vs * 0.8
    for di in range(-int(rad / 2), int(rad / 2) + 1):
        for dk in range(-int(rad / 2), int(rad / 2) + 1):
            if di * di + dk * dk < (rad / 2) ** 2:
                assert (int(ci + di), int(ck + dk)) in occupied
