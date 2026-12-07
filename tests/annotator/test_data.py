"""Loaders: OBJ (+ cache) and COLMAP models (text and binary, compared with pycolmap)."""

import numpy as np
import pycolmap

from mltools.annotator.data import load_obj, load_sfm, read_colmap_model


def test_obj_loader(synthetic_project, no_mesh_cache):
    m = load_obj(synthetic_project.obj)
    assert m.n_faces == 256 * 64 * 2
    assert len(m.materials) == 1 and m.materials[0].texture_path is not None
    assert m.materials[0].texture_path.exists()
    assert m.indices.max() < len(m.positions)
    # cached load returns the same arrays
    m2 = load_obj(synthetic_project.obj)
    assert np.array_equal(m.positions, m2.positions) and np.array_equal(m.indices, m2.indices)
    assert m2.materials[0].texture_path == m.materials[0].texture_path


def test_obj_polygons_and_multiple_materials(tmp_path, no_mesh_cache):
    obj = tmp_path / "m.obj"
    obj.write_text(
        "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
        "usemtl a\nf 1/1 2/2 3/3 4/4\nusemtl b\nf 1/1 3/3 4/4\nusemtl a\nf -4/-4 -3/-3 -2/-2\n"
    )
    (tmp_path / "m.mtl").write_text("newmtl a\nmap_Kd a.png\nnewmtl b\nmap_Kd b.png\n")
    m = load_obj(obj)
    assert [x.name for x in m.materials] == ["a", "b"]
    assert [x.n_faces for x in m.materials] == [3, 1]  # quad -> 2 triangles + 1 (negative indices)
    tri = m.positions[m.indices]
    assert np.allclose(tri[2], [[0, 0, 0], [1, 0, 0], [1, 1, 0]])


def test_colmap_text_and_binary_match_pycolmap(synthetic_project, tmp_path):
    rec = pycolmap.Reconstruction(str(synthetic_project.root / "sparse" / "0"))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    rec.write_binary(str(bin_dir))
    for d in [synthetic_project.root / "sparse" / "0", bin_dir]:
        model = read_colmap_model(d)
        assert len(model.images) == len(rec.images)
        for iid, im in rec.images.items():
            ours = model.images[iid]
            pose = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
            assert ours.name == im.name
            assert np.allclose(ours.R, pose.rotation.matrix(), atol=1e-9)
            assert np.allclose(ours.t, pose.translation, atol=1e-9)
        cam = model.cameras[1]
        assert cam.model == "OPENCV" and np.allclose(cam.params, rec.cameras[1].params)


def test_load_sfm_layout(synthetic_project):
    sfm = load_sfm(synthetic_project.root)
    assert sfm.original is not None and len(sfm.pairs) == 12
    assert sfm.undistorted.cameras[1].model == "PINHOLE"
    assert sfm.undistorted_images_dir is not None and sfm.images_dir is not None
