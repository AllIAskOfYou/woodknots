# Reconstruction data used by the knot annotator

This describes exactly which COLMAP + OpenMVS outputs the knot annotator (`mltools.annotator`) reads, where it looks for them, and what they must satisfy. Use it to produce or check a reconstruction folder that the annotator can open. Anything not listed here is ignored.

## Folder layout

The annotator opens one project folder (`--project DIR` or **Open project folder...**):

```
DIR/
├── mesh/textured.obj         textured mesh (+ .mtl + texture images)          REQUIRED
├── sparse/  or sparse/0/     original COLMAP model (distorted cameras)         required for COCO export
├── dense/                    output of colmap image_undistorter
│   ├── sparse/               undistorted COLMAP model (PINHOLE cameras)         REQUIRED (see fallback)
│   └── images/               undistorted images                                 for the image panel
└── images/                   processed images (the images COLMAP was run on)   for COCO export sizes
```

The parts can also be given separately (`--mesh`, `--sfm`, `--images`, or the **Mesh...**, **SfM...** and **Images...** buttons). The search rules:

- **Mesh** (`--mesh` / Mesh...): an `.obj` file, or a folder. In a folder, the first match wins: `textured.obj`, `mesh/textured.obj`, the first `*.obj` (alphabetical), the first `mesh/*.obj`.
- **COLMAP model directory**: the first of `X/`, `X/sparse/`, `X/0/`, `X/sparse/0/` that contains `cameras.bin` or `cameras.txt`.
- **Undistorted model**: searched under `DIR/dense/` with the rule above. If `--sfm` points at the `dense/` folder itself, its parent is used as `DIR`.
- **Original model**: searched under `DIR/sparse/` if it exists, otherwise under `DIR/`.
- **Undistorted images**: `DIR/dense/images/`.
- **Processed images**: `DIR/images/`, or the folder given with `--images`.

## 1. Textured mesh (OpenMVS `TextureMesh` output)

What is read:

- `v` lines: the first 3 numbers (x, y, z). Extra values such as vertex colours are ignored.
- `vt` lines: the first 2 numbers (u, v). OBJ convention: v = 0 is the **bottom** row of the texture image.
- `f` lines: `v/vt`, `v/vt/vn`, `v//vn` or `v`. Indices are 1-based; negative (relative) indices work. Triangles take the fast path; polygons are fan-triangulated.
- `mtllib`, `usemtl`: faces are grouped by material. Several texture atlases are supported.
- `.mtl` file: `newmtl` and `map_Kd` only. The file name is the last token of the `map_Kd` line, resolved relative to the `.mtl` file. Paths containing spaces are not supported.
- Texture images: any format OpenCV reads (PNG, JPG, ...), 8 bit, RGB. Textures larger than the GPU's maximum texture size (16384 on the test machine) are downscaled.

Not used: `vn` normals, `o`/`g` groups, smoothing groups, all other MTL properties.

Requirements:

- Keywords at the start of the line, without leading whitespace (OpenMVS writes them this way). Indented lines are skipped.
- Faces without a material, or without `vt`, are drawn untextured (grey shading).
- **The mesh must be in the same world coordinate frame as the COLMAP models.** No transform is applied. OpenMVS run on the `dense/` workspace of `image_undistorter` satisfies this. Do not scale, recentre or rotate the mesh afterwards (e.g. no normalisation and no `--export-type` transforms).
- Size: tested with 4M triangles and an 8192² texture. The first load parses the OBJ (about 8 s for 4M faces) and writes a cache to `~/.cache/mltools_annotator`. The cache is keyed on path, size and mtime, so rewriting the OBJ invalidates it.

## 2. Undistorted COLMAP model (`dense/sparse/`)

What is read:

- `cameras.bin` / `cameras.txt`: camera id, model, width, height, parameters.
- `images.bin` / `images.txt`: image id, pose (qvec, tvec: world → camera), camera id, name.
- Binary and text formats are supported. Newer formats (rigs/frames) are read through pycolmap. Only registered images (images with a pose) are used.

Not used: `points3D`, `points2D` observations, `rigs`, `frames`, `database.db`, `fused.ply`, depth/normal maps, `stereo/`.

Requirements:

- Cameras must be **PINHOLE** (or SIMPLE_PINHOLE), which `image_undistorter` produces. Distortion parameters in this model would be ignored.
- Poses are world → camera with COLMAP conventions: x right, y down, z forward, pixel centre of the top-left pixel at (0.5, 0.5).

What it is used for:

- camera frustums in the 3D view (toggle in the menu);
- choosing the 3 images in the image panel that best match the 3D view;
- projecting annotations onto those images;
- rendering annotation masks for the COCO export.

Fallback: if no `dense/` model exists, the original model is used instead, with its distortion ignored. The panel overlays are then misaligned by the distortion. Exports then come out undistorted rather than in the original image geometry.

## 3. Undistorted images (`dense/images/`)

- Shown in the image panel; loaded and downscaled in a background thread.
- Looked up as `dense/images/<image name from the undistorted model>`. If that file doesn't exist, a file with the same stem and any of `.jpg .jpeg .png .tif .tiff .bmp .webp` directly in `dense/images/` is used.
- The content must match the undistorted camera: same field of view, no crop. A uniformly scaled copy is fine, because the panel maps the image to the camera's width and height.
- Missing images only affect the panel ("image file not found"); everything else works.

## 4. Original COLMAP model (`sparse/` or `sparse/0/`)

- Same files as above: cameras and images.
- Used **only by the COCO export**: polygons are mapped from the undistorted camera into the original images by normalising with the undistorted intrinsics, applying the forward distortion of the original camera, then applying the original intrinsics.
- Supported camera models: SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, **OPENCV**, FULL_OPENCV. Fisheye models (OPENCV_FISHEYE, ...) are **not** supported and the export fails.
- **Image names must match the undistorted model exactly** (same relative path string). The export covers exactly the images registered in both models. `image_undistorter` keeps the names, so its output satisfies this.
- Poses are taken from the undistorted model. The original model only provides the intrinsics and distortion of each image.

## 5. Processed images (`images/`)

- Used **only for their size**, read from the file header. Each exported image entry gets `width` and `height` from this file, and polygon coordinates are scaled by `(processed width / original camera width, processed height / original camera height)`.
- Looked up by the original model's image name, with the same stem fallback as in section 3.
- They must be the images COLMAP was run on, possibly uniformly rescaled: no crop, no rotation.
- EXIF orientation is **not** applied: sizes are the stored pixel dimensions, as COLMAP sees them. Portrait photos stored as landscape with an EXIF rotate flag therefore stay landscape.
- If an image is missing, the original camera's width and height are used.
- The COCO `file_name` is the COLMAP image name, which may include a relative path.

## 6. Scale and units

- Units are arbitrary (COLMAP scale). The default voxel size is the mesh bounding-box diagonal / 1000; the user can change it before the first annotation.
- Voxel indices must fit in ±2^20 per axis: |coordinate| / voxel size < 1,048,576. This fails only if the scene sits very far from the origin relative to the voxel size, e.g. georeferenced coordinates in metres with millimetre voxels. If the reconstruction is georeferenced, keep a local frame near the origin, applied identically to the mesh and both COLMAP models.

## Checklist for a reconstruction folder

1. `mesh/textured.obj` exists, its `mtllib` names an existing `.mtl`, and every `map_Kd` texture file exists next to it.
2. The mesh, `dense/sparse` and `sparse/` all share one world frame (no transform applied after COLMAP).
3. `dense/sparse/cameras.*` contains only PINHOLE / SIMPLE_PINHOLE cameras.
4. `sparse/` (or `sparse/0/`) has non-fisheye cameras; OPENCV is the expected model.
5. Image names in `sparse/images.*` and `dense/sparse/images.*` are identical for the same image.
6. `dense/images/<name>` and `images/<name>` exist for every registered image.
7. `images/` holds the images COLMAP used (uniform rescaling at most; no crop or rotation).

Quick self-check, run from the mltools repository:

```python
from mltools.annotator.data import load_sfm, find_obj, load_obj, find_image_file
sfm = load_sfm("DIR")
print("original images:", len(sfm.original.images) if sfm.original else None)
print("undistorted images:", len(sfm.undistorted.images), "| exportable pairs:", len(sfm.pairs))
print("camera models:", {c.model for c in sfm.undistorted.cameras.values()}, {c.model for c in sfm.original.cameras.values()} if sfm.original else None)
print("missing dense images:", [im.name for im in sfm.undistorted.images.values() if not find_image_file(sfm.undistorted_images_dir, im.name)][:5])
print("missing processed images:", [o.name for o, _ in sfm.pairs if not find_image_file(sfm.images_dir, o.name)][:5])
mesh = load_obj(find_obj("DIR"))
print("mesh:", mesh.n_faces, "faces, textures:", [str(m.texture_path) for m in mesh.materials])
```
